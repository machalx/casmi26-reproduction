"""Serve the rich RTE PubChem admission policy from its compact inference weights."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from src.common.content_hash import file_sha256
from src.public_stack.a_fingerprint_release import released_model
from src.public_stack.datamodels import QuerySpectrum
from src.public_stack.native_fingerprint_bank import native_fingerprint_directory
from src.public_stack.spectral_residual_model import MANIFEST_FILE
from src.round_trip_encoder.peak_channel import measured_bins
from src.round_trip_encoder.rich_release import RICH_FINGERPRINT, RichRelease, alternating, rich_release_directory
from src.round_trip_encoder.scorer import RoundTripScorer
from src.round_trip_encoder.sparse_peak_record import sparse_peak_pairs
from src.spectra.datamodels import Spectrum
from src.spectra.peak_arrays import spectrum_peak_arrays

DIRECT_ADDUCTS = frozenset(("[M+H]+", "[M-H]-"))
CANDIDATE_BATCH = 512


def rich_acquisitions(prepared, measured, supported_adducts):
    """Physical pairs used by the learned branch after the direct-ion gate."""
    if any(s.adduct in DIRECT_ADDUCTS for s in prepared):
        return []
    return [
        (clean, raw)
        for clean, raw in zip(prepared, measured or prepared, strict=True)
        if clean.adduct in supported_adducts
        and clean.mzs.size
        and np.isfinite(clean.precursor_mz)
        and round(clean.precursor_mz, 1) > 0
    ]


class RichRoundTripAdmission:
    """Interleave native and corrected orders at the same candidate budget for other-only queries."""

    def __init__(self, data: Path, name: str, native_name: str, native_weights: Path, native: RoundTripScorer):
        self.native = native
        self.release = RichRelease(rich_release_directory(data, name), native.device)
        manifest = self.release.manifest
        if (
            manifest["name"] != name
            or manifest["native"] != native_name
            or manifest["native_sha256"] != file_sha256(native_weights)
            or set(self.release.adducts) != native.adducts
            or native.network.config.embedding_size != 256
            or not native.has_leg
            or native.fragment_bonds != 1
        ):
            raise ValueError(f"{name} requires its fitted one-bond RTE parent")
        folder = native_fingerprint_directory(data, RICH_FINGERPRINT)
        if (
            manifest["fingerprint"] != RICH_FINGERPRINT
            or manifest["fingerprint_sha256"] != file_sha256(folder / MANIFEST_FILE)
            or manifest["positions_sha256"] != file_sha256(folder / "positions.npy")
        ):
            raise ValueError(f"{name} requires its fitted measured fingerprint and candidate axes")
        # Kaggle mounts the manifest and its sibling weights as separate file symlinks.
        self.fingerprint = released_model(folder.resolve() / MANIFEST_FILE, native.device)
        if self.fingerprint.fingerprint.bit_count != self.release.bounds[-1]:
            raise ValueError(f"{name} candidate fingerprint axes have changed")

    def measured_features(self, prepared: Sequence[Spectrum], measured: Sequence[Spectrum]):
        """Use native preprocessed peaks for sparse64 and raw physical peaks for FPCAP1."""
        keep = rich_acquisitions(prepared, measured, self.release.adducts)
        if not keep:
            return None
        clean, raw = zip(*keep, strict=True)
        native = self.native.spectrum_vectors(clean).cpu().numpy()
        arrays = spectrum_peak_arrays(clean, self.native.network.config.reader)
        pairs = sparse_peak_pairs(measured_bins(arrays.mzs, arrays.intensities, arrays.precursor_mzs))
        precursor = np.array([s.precursor_mz for s in raw], dtype=np.float64)
        delta = self.release.peak_delta(native, pairs, precursor, [s.adduct for s in raw])
        queries = [
            QuerySpectrum(
                molecule_id=s.spectrum_id,
                precursor_mz=s.precursor_mz,
                adduct=s.adduct,
                mzs=s.mzs,
                intensities=s.intensities,
                ionization_mode="positive" if s.adduct.endswith("+") else "negative",
                collision_energies=s.acquisition.collision_energies_ev or None,
                instrument_type=s.acquisition.instrument_text,
            )
            for s in raw
        ]
        empty_mz = np.zeros(0, dtype=np.float64)
        empty = [q.model_copy(update={"mzs": empty_mz, "intensities": empty_mz}) for q in queries]
        real_logits = self.fingerprint.predict_many([[q] for q in queries])
        empty_logits = self.fingerprint.predict_many([[q] for q in empty])
        if any(logits is None for logits in (*real_logits, *empty_logits)):
            raise ValueError("a rich RTE acquisition is outside its fitted fingerprint reader")
        contrast = (np.stack(real_logits) - np.stack(empty_logits)).mean(axis=0)
        return contrast, delta.mean(axis=0)

    def ranked(
        self,
        scores: np.ndarray,
        candidate_vectors: torch.Tensor,
        smiles: Sequence[str],
        keys: np.ndarray,
        rows: np.ndarray | None,
        count: int,
        features: tuple[np.ndarray, np.ndarray],
    ) -> list[int]:
        """Return deposited-key distinct admissions while leaving the supplied native scores untouched."""
        finite = np.flatnonzero(np.isfinite(scores))
        native = finite[np.argsort(-scores[finite], kind="stable")]
        corrected = scores.copy()
        fingerprint = self.fingerprint.fingerprint
        for start in range(0, len(finite), CANDIDATE_BATCH):
            indices = finite[start : start + CANDIDATE_BATCH]
            valid, packed = [], []
            for i in indices:
                bits = fingerprint.selected_bits(smiles[i])
                if bits is not None:
                    valid.append(i)
                    packed.append(fingerprint.packed(bits))
            if valid:
                corrected[valid] += self.release.score_offsets(
                    candidate_vectors[valid].cpu().numpy(), np.stack(packed), *features
                )
        ties = finite if rows is None else rows[finite]
        alternate = finite[np.lexsort((ties, -corrected[finite]))]
        return alternating(native, alternate, keys, count).tolist()
