"""Use project-fit weights and their owned layout in the native fingerprint channel."""

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from src.public_stack.datamodels import ChannelConfig, MoleculeLogits, QuerySpectrum, SpectrumView
from src.public_stack.fingerprint_bank import FingerprintNetworkBank, card_precision
from src.public_stack.fitted_bit_selection import pack_structures
from src.public_stack.native_fingerprint import (
    FULL_CONTEXT_FALLBACK,
    MODEL_FILE,
    POSITIONS_FILE,
    WEIGHTS_FILE,
    NativeFingerprintFamily,
)
from src.public_stack.rte_fingerprint_scorer import score_selected_bits
from src.public_stack.spectrum_views import ABOVE_PRECURSOR
from src.round_trip_encoder.fingerprint_reader import measured_rte_records
from src.round_trip_encoder.peak_reader import NAME as PEAK_MODEL_NAME
from src.round_trip_encoder.peak_reader import PEAK_CHANNEL_MODELS, RoundTripPeakReader
from src.round_trip_encoder.repository.round_trip_encoder_repository import DESCRIPTION_FILE, RoundTripEncoderRepository
from src.round_trip_encoder.sparse_peak_record import NATIVE_VALUES, RECORD_VALUES
from src.spectra.datamodels import Spectrum
from src.spectra.peak_arrays import spectrum_peak_arrays

NATIVE_FINGERPRINT_DIRECTORY = Path("models") / "native_fingerprint"
NATIVE_FINGERPRINT_FILES = (MODEL_FILE, POSITIONS_FILE, WEIGHTS_FILE)


def native_fingerprint_directory(data: Path, name: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", name):
        raise ValueError(f"Invalid native fingerprint release name {name!r}")
    return data / NATIVE_FINGERPRINT_DIRECTORY / name


def native_fingerprint_context_files(data: Path, channel: str) -> list[Path]:
    """The measured PCA release and the parent weights and spectrum settings that produce its input."""
    if not PEAK_MODEL_NAME.fullmatch(channel):
        raise ValueError(f"Invalid native fingerprint peak channel {channel!r}")
    folder = data / PEAK_CHANNEL_MODELS / channel
    description = folder / MODEL_FILE
    files = [description, folder / "peak-channel.npz"]
    if description.is_file():
        parent = json.loads(description.read_text(encoding="utf-8"))["parent"]
        if not PEAK_MODEL_NAME.fullmatch(parent):
            raise ValueError(f"Invalid native fingerprint peak channel parent {parent!r}")
        weights = RoundTripEncoderRepository(data).weights_path(parent)
        files.extend((weights, weights.with_name(DESCRIPTION_FILE)))
    return files


def prepare_native_context(peak: RoundTripPeakReader, measured: Sequence[Spectrum]) -> tuple[list[int], list[Spectrum]]:
    """Use measured precursor and peaks for cleaning, then encode only supported physical acquisitions."""
    positions, cleaned = [], []
    for i, raw in enumerate(measured):
        precursor = np.round(np.float32(raw.precursor_mz), decimals=1)
        if raw.adduct not in peak.config.adducts or not np.isfinite(precursor) or precursor <= 0:
            continue
        measurement = peak.cleaner.preprocess(raw)
        if np.any(measurement.intensities > 0):
            cleaned.append(measurement)
            positions.append(i)
    return positions, cleaned


def full_native_context(peak: RoundTripPeakReader, measured: Sequence[Spectrum]) -> np.ndarray:
    """Zero context is the fitted raw-only pathway, including missing measured adduct support."""
    records = np.zeros((len(measured), RECORD_VALUES), np.float32)
    positions, cleaned = prepare_native_context(peak, measured)
    if positions:
        records[positions], _ = measured_rte_records(peak, spectrum_peak_arrays(cleaned, peak.config))
    return records


class NativeFingerprintBank:
    """Keep the average of compatible fitted logits coupled to their actual selected positions."""

    def __init__(
        self,
        families: Sequence[NativeFingerprintFamily],
        device: torch.device,
        views: Literal["single-and-merged", "single"] = "single-and-merged",
        peak: RoundTripPeakReader | None = None,
    ):
        if not families:
            raise ValueError("A native fingerprint bank needs at least one fitted release")
        first = families[0]
        for family in families[1:]:
            if (
                not np.array_equal(family.positions, first.positions)
                or family.metadata["reader"] != first.metadata["reader"]
                or family.config.adducts != first.config.adducts
            ):
                raise ValueError("Native fingerprint bank releases require identical selected positions and views")
        self.positions = first.positions
        self.adducts = frozenset(first.config.adducts)
        self.families = families
        self.views = views
        self.peak = peak
        policies = {family.metadata.get("context", {}).get("fallback") for family in families}
        if policies not in ({None}, {FULL_CONTEXT_FALLBACK}):
            raise ValueError("All conditioned fingerprint releases need the same fitted fallback policy")
        self._raw_fallback = policies == {FULL_CONTEXT_FALLBACK}
        self._network = None
        if peak is None:
            self._network = (
                first.bank
                if len(families) == 1
                else FingerprintNetworkBank(
                    first.view_reader, [family.network for family in families], device, card_precision(device)
                )
            )
        else:
            if (
                (views != "single" and not self._raw_fallback)
                or peak.channel_sha256 is None
                or peak.retrieval_width != NATIVE_VALUES
                or peak.width != RECORD_VALUES
            ):
                raise ValueError("A conditioned fingerprint needs measured PCA384 single views")
            supported = self.adducts.intersection(peak.config.adducts)
            if not supported:
                raise ValueError("The fingerprint and its measured peak channel share no supported adduct")
            if not self._raw_fallback:
                self.adducts = supported

    @property
    def network(self) -> FingerprintNetworkBank:
        if self._network is None:
            raise ValueError("A conditioned fingerprint needs its physical acquisitions and their PCA records")
        return self._network

    @classmethod
    def load(
        cls,
        data: Path,
        names: Sequence[str],
        device: torch.device,
        *,
        views: Literal["single-and-merged", "single"] = "single-and-merged",
        peak_channel: str | None = None,
    ) -> "NativeFingerprintBank":
        if len(set(names)) != len(names):
            raise ValueError("Each native fingerprint release appears in the bank once")
        directories = [native_fingerprint_directory(data, name) for name in names]
        peak = None if peak_channel is None else RoundTripPeakReader(data, peak_channel, device)
        if peak is None:
            families = [NativeFingerprintFamily.load(folder, device) for folder in directories]
        else:
            if peak.channel_sha256 is None:
                raise ValueError("A conditioned fingerprint needs measured PCA384")
            families = [
                NativeFingerprintFamily.load(folder, device, channel_sha256=peak.channel_sha256)
                for folder in directories
            ]
            if any(family.metadata["context"]["channel"] != peak_channel for family in families):
                raise ValueError("The conditioned fingerprint names a different peak channel")
        return cls(families, device, views, peak)

    def acquisition_records(self, measured: Sequence[Spectrum]) -> np.ndarray:
        """The aligned measured PCA384 context for each original physical scan in `measured`."""
        if self.peak is None:
            raise ValueError("An unconditioned fingerprint has no measured PCA384 context")
        if self._raw_fallback:
            return full_native_context(self.peak, measured)
        cleaned = [self.peak.cleaner.preprocess(spectrum) for spectrum in measured]
        records, _ = measured_rte_records(self.peak, spectrum_peak_arrays(cleaned, self.peak.config))
        return records

    def _context_outputs(self, views: Sequence[SpectrumView], records: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        outputs = [family.view_outputs_with_context(views, records) for family in self.families]
        logits, elements = zip(*outputs, strict=True)
        return np.stack(logits).mean(0), np.stack(elements).mean(0)

    def _conditioned_weights(
        self, read: Sequence[QuerySpectrum], measured: Sequence[Spectrum] | None, scale: float
    ) -> np.ndarray:
        assert self.peak is not None
        reader = self.families[0].view_reader
        views = reader.single_views(read)
        if measured is None:
            if not self._raw_fallback:
                raise ValueError("Each conditioned view needs its own physical acquisition")
            records = np.zeros((len(read), RECORD_VALUES), np.float32)
        else:
            if self._raw_fallback and any(
                view.adduct != raw.adduct or view.precursor_mz not in (raw.precursor_mz, round(raw.precursor_mz, 1))
                for view, raw in zip(read, measured, strict=True)
            ):
                raise ValueError("Measured context and fingerprint views must use the same acquisitions")
            records = self.acquisition_records(measured)
        single, single_elements = self._context_outputs(views, records)
        if self.views == "single":
            return single.mean(0) * scale
        merged_views = reader.merged_views(read)
        absent = np.zeros((len(merged_views), RECORD_VALUES), np.float32)
        merged, merged_elements = self._context_outputs(merged_views, absent)
        return MoleculeLogits(
            single=single.mean(0),
            merged=merged.mean(0),
            single_elements=single_elements.mean(0),
            merged_elements=merged_elements.mean(0),
        ).scaled_mean(scale)

    def molecule_weights(
        self,
        spectra: Sequence[QuerySpectrum],
        config: ChannelConfig,
        *,
        measured: Sequence[Spectrum] | None = None,
    ) -> np.ndarray | None:
        """The molecule's logit a selected position, as the channel weighs a candidate's set bits by them: the views of
        its first `config.spectra_read` spectra, by the bank's view policy, times `config.logit_scale`. None without a
        spectrum. What a run may keep and hand to another scorer of the same release and spectra (`scores_of`)."""
        read = spectra[: config.spectra_read]
        if not read:
            return None
        if self.peak is not None:
            if measured is not None and len(measured) != len(spectra):
                raise ValueError("Each conditioned view needs its own physical acquisition")
            weights = self._conditioned_weights(
                read, None if measured is None else measured[: len(read)], config.logit_scale
            )
        elif self.views == "single":
            views = self.families[0].view_reader.single_views(read)
            bits, _ = self.network.view_outputs(views)
            weights = bits.mean(0) * config.logit_scale
        else:
            logits = self.network.molecule_logits(read)
            weights = logits.scaled_mean(config.logit_scale)
        if not np.isfinite(weights).all():
            raise ValueError("Native fingerprint logits are nonfinite")
        return weights

    def scores_of(
        self,
        weights: np.ndarray,
        candidates: Sequence[str],
        packed: Callable[[Sequence[str]], np.ndarray] = pack_structures,
    ) -> np.ndarray:
        """Each candidate's sum of `weights` (`molecule_weights`) over its set bits among the bank's positions."""
        return score_selected_bits(candidates, self.positions, weights, packed)

    def scores(
        self,
        spectra: Sequence[QuerySpectrum],
        candidates: Sequence[str],
        config: ChannelConfig,
        packed: Callable[[Sequence[str]], np.ndarray] = pack_structures,
        *,
        measured: Sequence[Spectrum] | None = None,
    ) -> np.ndarray | None:
        weights = self.molecule_weights(spectra, config, measured=measured)
        return None if weights is None else self.scores_of(weights, candidates, packed)


def measured_query_views(
    molecule_id: str, measured: Sequence[Spectrum], charges: Sequence[int], supported: frozenset[str], maximum: int
) -> tuple[list[QuerySpectrum], list[Spectrum]]:
    """The channel's query spectra of a molecule's first `maximum` spectra as measured, `charges` their adducts'
    charges, and the physical spectra they came from: a spectrum of an adduct outside `supported`, of no finite
    precursor or with no positive peak at or under 2 Da over its precursor is left out, and every other keeps only
    such peaks. A's shared PubChem view and B's native separation score read a molecule this one way."""
    result, physical = [], []
    for spectrum, charge in zip(measured[:maximum], charges[:maximum], strict=True):
        mzs, heights = spectrum.mzs, spectrum.intensities
        if spectrum.adduct not in supported or not np.isfinite(spectrum.precursor_mz):
            continue
        usable = np.isfinite(mzs) & np.isfinite(heights) & (mzs > 0) & (mzs <= spectrum.precursor_mz + ABOVE_PRECURSOR)
        if not (heights[usable] > 0).any():
            continue
        physical.append(spectrum)
        result.append(
            QuerySpectrum(
                molecule_id=molecule_id,
                mzs=mzs[usable],
                intensities=heights[usable],
                precursor_mz=spectrum.precursor_mz,
                adduct=spectrum.adduct,
                ionization_mode="positive" if charge > 0 else "negative",
                collision_energies=spectrum.acquisition.collision_energies_ev or None,
                instrument_type=spectrum.acquisition.instrument_text,
            )
        )
    return result, physical
