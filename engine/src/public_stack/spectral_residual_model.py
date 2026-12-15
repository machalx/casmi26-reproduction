"""Inference for a portable native fingerprint release with one spectral residual head."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from src.chem.connectivity_key import ConnectivityKeyer
from src.common.content_hash import file_sha256
from src.public_stack.datamodels import QuerySpectrum
from src.public_stack.native_fingerprint import MODEL_FILE, NativeFingerprintFamily, apply_rounded_precursor_filter
from src.public_stack.selected_fingerprint import FIRST_BLOCK_BITS, SelectedFingerprint
from src.public_stack.spectral_fingerprint_residual import SpectralFingerprintResidual

MANIFEST_FILE = "spectral-residual.json"
HEAD_FILE = "spectral-residual.npz"
FEATURE_POLICY = "rounded-physical-single-morgan-residual-v1"
ALL_AXES_FEATURE_POLICY = "rounded-physical-single-all-bits-residual-v1"
MAX_ACQUISITIONS = 16


class SpectralResidualModel:
    """One native fingerprint model and a fitted structural residual on its original selected positions."""

    def __init__(
        self,
        base: NativeFingerprintFamily,
        head: SpectralFingerprintResidual,
        scale: float,
        feature_policy: str = FEATURE_POLICY,
    ):
        if not np.isfinite(scale) or scale <= 0 or base.metadata.get("context") is not None:
            raise ValueError("The spectral residual needs a positive scale and unconditioned native weights")
        expected_axes = {
            FEATURE_POLICY: np.flatnonzero(base.positions < FIRST_BLOCK_BITS),
            ALL_AXES_FEATURE_POLICY: np.arange(len(base.positions)),
        }.get(feature_policy)
        if expected_axes is None or not np.array_equal(head.axes, expected_axes):
            raise ValueError("The spectral residual axes differ from the declared feature policy")
        self.base = base
        self.head = head
        self.scale = scale
        self.positions = base.positions
        self.features = head.features
        self.fingerprint = SelectedFingerprint(self.positions)
        self.keyer = ConnectivityKeyer()

    @classmethod
    def load(cls, directory: Path, device: torch.device) -> "SpectralResidualModel":
        manifest = json.loads((directory / MANIFEST_FILE).read_text())
        parent = file_sha256(directory / MODEL_FILE)
        artifact = directory / HEAD_FILE
        input_policy = manifest.get("backbone_input_policy", "rounded-s0")
        if (
            manifest["feature_policy"] not in (FEATURE_POLICY, ALL_AXES_FEATURE_POLICY)
            or input_policy not in ("rounded-s0", "rounded-bin-filter")
            or manifest["base_manifest_sha256"] != parent
            or manifest["head_sha256"] != file_sha256(artifact)
        ):
            raise ValueError("The release does not match the fingerprint manifest or residual weights")
        base = NativeFingerprintFamily.load(directory, device)
        if input_policy == "rounded-bin-filter":
            apply_rounded_precursor_filter(base.network)
        head = SpectralFingerprintResidual.load(artifact, parent, base.positions)
        if head.encoding != manifest.get("residual_input_encoding", "original-v1"):
            raise ValueError("The manifest and spectral residual input encoding differ")
        return cls(
            base,
            head,
            manifest["scale"],
            manifest["feature_policy"],
        )

    def predict_many(self, acquisitions: Sequence[Sequence[QuerySpectrum]]) -> tuple[np.ndarray | None, ...]:
        """Return published-axis logits per molecule in order, or None without a supported acquisition."""
        _, updated = self.predict_components(acquisitions)
        return updated

    def predict_components(
        self, acquisitions: Sequence[Sequence[QuerySpectrum]]
    ) -> tuple[tuple[np.ndarray | None, ...], tuple[np.ndarray | None, ...]]:
        """Return the matched backbone and corrected logits from one pass over the supported acquisitions."""
        backbone = [None] * len(acquisitions)
        outputs = [None] * len(acquisitions)
        supported = frozenset(self.base.config.adducts)
        groups = []
        present = []
        for index, spectra in enumerate(acquisitions):
            keep = [
                s.model_copy(update={"precursor_mz": round(s.precursor_mz, 1)})
                for s in spectra
                if s.adduct in supported and np.isfinite(s.precursor_mz) and round(s.precursor_mz, 1) > 0
            ][:MAX_ACQUISITIONS]
            if keep:
                present.append(index)
                groups.append(self.base.view_reader.single_views(keep))
        if groups:
            views = [view for group in groups for view in group]
            counts = [len(group) for group in groups]
            bit_logits, _ = self.base.bank.view_outputs(views)
            mean = np.stack([part.mean(0) for part in np.split(bit_logits, np.cumsum(counts)[:-1])])
            predictions = self.head.attach(mean, self.features.molecule_means(views, counts), self.scale)
            for index, original, logits in zip(present, mean, predictions, strict=True):
                backbone[index] = original
                outputs[index] = logits
        return tuple(backbone), tuple(outputs)

    def predict(self, spectra: Sequence[QuerySpectrum]) -> np.ndarray | None:
        """Return published-axis logits from one molecule's spectra."""
        return self.predict_many([spectra])[0]

    def rank_candidates(
        self,
        candidates: Sequence[str],
        logits: np.ndarray | None,
        *,
        top_k: int = 25,
        key: Callable[[str], str | None] | None = None,
        bits: Callable[[str], np.ndarray | None] | None = None,
    ) -> list[str]:
        """Rank supplied candidate structures by set-bit logits, keeping one per connectivity key."""
        if logits is None or top_k <= 0:
            return []
        if logits.shape != self.positions.shape or not np.isfinite(logits).all():
            raise ValueError("Candidate ranking requires one finite logit per published position")
        key = self.keyer.key if key is None else key
        bits = self.fingerprint.selected_bits if bits is None else bits
        scored = []
        for index, smiles in enumerate(candidates):
            identity = key(smiles)
            row = bits(smiles) if identity else None
            if row is not None:
                if row.shape != logits.shape:
                    raise ValueError("Candidate bits must use the model's selected axes")
                # The canonical fixed-gallery reader accumulates float32 set-bit logits in
                # axis order. A vectorized single-row dot can reverse nearly tied candidates.
                active = logits[np.flatnonzero(row)]
                score = np.cumsum(active, dtype=np.float32)[-1] if active.size else 0.0
                scored.append((-score, identity, index))
        seen = set()
        ranked = []
        for _, identity, index in sorted(scored):
            if identity not in seen:
                ranked.append(candidates[index])
                seen.add(identity)
                if len(ranked) == top_k:
                    break
        return ranked
