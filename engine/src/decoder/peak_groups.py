
from collections.abc import Mapping, Sequence

import numpy as np
import torch
from pydantic import ConfigDict

from src.chem.adduct import TEST_ADDUCTS
from src.common.datamodels import FrozenModel
from src.decoder.base import BaseAnalogRetriever
from src.decoder.bit_corruption import likeliest_bits
from src.decoder.conditioning import ENCODER_STREAMS, ConditioningReader
from src.decoder.datamodels import AnalogBatch, CatalogAnalogOverride, FormulaHypothesis, StructureDecoderConfig
from src.decoder.peak_names import PeakNamer
from src.spectra.datamodels import PeakArrays, Spectrum
from src.spectra.fragment_peaks import FULL_WEIGHT_PEAKS, PRECURSOR_MARGIN, peak_weights
from src.spectra.peak_arrays import spectrum_peak_arrays


class GroupPeaks(FrozenModel):
    """Groups of spectra as the reader reads them: one row a group, its kept peaks most intense first."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mzs: torch.Tensor
    intensities: torch.Tensor
    # Each kept peak's spectrum, as its place in the group; and that spectrum's conditions (None when not given).
    peak_spectra: torch.Tensor
    peak_conditions: torch.Tensor | None
    # Each kept peak's own numbers (its name), when given.
    peak_features: torch.Tensor | None = None


def _group_peak_selection(
    mzs: torch.Tensor, intensities: torch.Tensor, kept: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return `(order, padded)` selecting the `kept` most intense peaks per adduct group (ties by lower m/z)."""
    groups, spectra, peaks = intensities.shape
    flat_mzs = mzs.reshape(groups, spectra * peaks)
    flat_intensities = intensities.reshape(groups, spectra * peaks)
    # The lower m/z first, then the higher intensity first: a stable sort keeps the m/z order within a tie.
    by_mz = flat_mzs.argsort(dim=1, stable=True)
    by_intensity = torch.gather(-flat_intensities, 1, by_mz).argsort(dim=1, stable=True)
    order = torch.gather(by_mz, 1, by_intensity)[:, :kept]
    if order.shape[1] < kept:
        order = torch.cat([order, order.new_zeros((groups, kept - order.shape[1]))], dim=1)
        padded = torch.arange(kept, device=mzs.device)[None, :] >= spectra * peaks
    else:
        padded = None
    return order, padded


def _gather_group_features(
    peak_features: torch.Tensor, order: torch.Tensor, padded: torch.Tensor | None
) -> torch.Tensor:
    groups, spectra, peaks, width = peak_features.shape
    flat_features = peak_features.reshape(groups, spectra * peaks, width)
    kept_features = torch.gather(flat_features, 1, order[..., None].expand(-1, -1, width))
    if padded is not None:
        kept_features = kept_features.masked_fill(padded[..., None], 0.0)
    return kept_features


def merged_group_peaks(
    mzs: torch.Tensor,
    intensities: torch.Tensor,
    conditions: torch.Tensor | None,
    kept: int,
    peak_features: torch.Tensor | None = None,
) -> GroupPeaks:
    """The `kept` most intense peaks of each group of `mzs` and `intensities` (groups, spectra, peaks; a peak of
    intensity 0 is padding, as a spectrum that isn't there is), a tie going to the lower m/z. `conditions` (groups,
    spectra, features) become each kept peak's own spectrum's; `peak_features` (groups, spectra, peaks, features)
    follow their peak."""
    groups, spectra, peaks = intensities.shape
    flat_mzs = mzs.reshape(groups, spectra * peaks)
    flat_intensities = intensities.reshape(groups, spectra * peaks)
    owners = torch.arange(spectra, device=mzs.device).repeat_interleave(peaks).expand(groups, -1)
    order, padded = _group_peak_selection(mzs, intensities, kept)
    kept_mzs = torch.gather(flat_mzs, 1, order)
    kept_intensities = torch.gather(flat_intensities, 1, order)
    if padded is not None:
        kept_intensities = kept_intensities.masked_fill(padded, 0.0)
        kept_mzs = kept_mzs.masked_fill(padded, 0.0)
    peak_spectra = torch.gather(owners, 1, order)
    peak_conditions = None
    if conditions is not None:
        peak_conditions = torch.gather(conditions, 1, peak_spectra[..., None].expand(-1, -1, conditions.shape[2]))
    kept_features = None if peak_features is None else _gather_group_features(peak_features, order, padded)
    return GroupPeaks(
        mzs=kept_mzs,
        intensities=kept_intensities,
        peak_spectra=peak_spectra,
        peak_conditions=peak_conditions,
        peak_features=kept_features,
    )


class ReaderInputs(FrozenModel):
    """What `StructureDecoderNetwork.read` is given for one molecule's readings: one row a reading, a spectrum (a
    decoder of `spectra_per_reading` 1) or an adduct group's merged peaks."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mzs: torch.Tensor
    intensities: torch.Tensor
    precursor_mzs: torch.Tensor
    adduct_codes: torch.Tensor
    # Each peak's own spectrum's conditions, and each reading's origin (0: measured); None where the decoder has no
    # layer for them.
    peak_conditions: torch.Tensor | None = None
    origins: torch.Tensor | None = None
    # Each peak's name under the formula written for, and each reading's share of its intensity that is named.
    peak_names: torch.Tensor | None = None
    named_shares: torch.Tensor | None = None
    # Each reading's ion of the formula written for (a decoder with `formula_ion_loss`), and each conditioning
    # stream's tokens (rows, tokens, features) from its frozen network; None for a decoder without them.
    formula_ion_mzs: torch.Tensor | None = None
    streams: dict[str, torch.Tensor] | None = None

    analogs: AnalogBatch | None = None
    target_heavy_atoms: torch.Tensor | None = None
    target_hydrogens: torch.Tensor | None = None
    # Per-reading fragment-peak weights summing to 1 (None unless `peak_weight_readings=True`).
    reading_weights: torch.Tensor | None = None

    def slice_rows(self, indices: torch.Tensor) -> "ReaderInputs":
        """The rows of `self` selected by `indices`."""

        def sliced(value):
            if isinstance(value, dict):
                return {name: found[indices] for name, found in value.items()}
            if isinstance(value, AnalogBatch):
                return value.slice_rows(indices)
            return None if value is None else value[indices]

        return ReaderInputs(**{field: sliced(getattr(self, field)) for field in type(self).model_fields})

    def with_first_repeated(self) -> "ReaderInputs":
        """The readings and one more row, a copy of the first: the row read with its peaks switched off."""

        def repeated(value):
            if isinstance(value, dict):
                return {name: torch.cat([found, found[:1]]) for name, found in value.items()}
            if isinstance(value, AnalogBatch):
                return value.with_first_repeated()
            return None if value is None else torch.cat([value, value[:1]])

        return ReaderInputs(**{field: repeated(getattr(self, field)) for field in type(self).model_fields})

    def read_arguments(self) -> dict[str, torch.Tensor | None]:
        """The keyword arguments of `StructureDecoderNetwork.read`, beside `hidden`."""
        analog_args = (
            {}
            if self.analogs is None
            else {
                "analog_vectors": self.analogs.vectors,
                "analog_similarities": self.analogs.similarities,
                "analog_masses": self.analogs.masses,
                "analog_mass_deltas": self.analogs.mass_deltas,
                "analog_present": self.analogs.present,
                "analog_heavy_atoms": self.analogs.heavy_atoms,
                "analog_hydrogens": self.analogs.hydrogens,
                "analog_sources": self.analogs.sources,
            }
        )
        formula_args = (
            {}
            if self.target_heavy_atoms is None and self.target_hydrogens is None
            else {
                "target_heavy_atoms": self.target_heavy_atoms,
                "target_hydrogens": self.target_hydrogens,
            }
        )
        return {
            "mzs": self.mzs,
            "intensities": self.intensities,
            "precursor_mzs": self.precursor_mzs,
            "adduct_codes": self.adduct_codes,
            "peak_conditions": self.peak_conditions,
            "origins": self.origins,
            "peak_names": self.peak_names,
            "named_shares": self.named_shares,
            "formula_ion_mzs": self.formula_ion_mzs,
            "streams": self.streams,
            **analog_args,
            **formula_args,
        }


def adduct_groups(spectra: Sequence[Spectrum], most: int) -> list[list[int]]:
    """The places of `spectra` grouped by adduct, the groups in the order their adducts first appear, each the `most`
    spectra of its adduct with the most peaks (a tie to the earlier spectrum). Example: spectra of `[M+H]+`,
    `[M+Na]+`, `[M+H]+` give `[[0, 2], [1]]`."""
    places: dict[str, list[int]] = {}
    for place, spectrum in enumerate(spectra):
        places.setdefault(spectrum.adduct, []).append(place)
    return [
        sorted(group, key=lambda place: (-int(np.count_nonzero(spectra[place].intensities)), place))[:most]
        for group in places.values()
    ]


def reading_slots(spectra: Sequence[Spectrum], config: StructureDecoderConfig) -> list[list[int]]:
    if config.spectra_per_reading == 1:
        return [[place] for place in range(len(spectra))]
    return adduct_groups(spectra, config.spectra_per_reading)


def reading_stream(
    config: StructureDecoderConfig, readings: np.ndarray | torch.Tensor | None, rows: int, device: torch.device
) -> dict[str, torch.Tensor]:
    """The keyword arguments of `StructureDecoderNetwork.read` that show `readings` (one row of bit probabilities a
    reading of `reading_slots`) as stream G: its likeliest bits and their probabilities. Empty without readings: the
    decoder then reads no stream. Raises ValueError for readings given to a decoder without stream G, or of another
    number of rows or bits than it reads."""
    if readings is None:
        return {}
    stream = config.bit_stream
    if stream is None:
        raise ValueError("a reading is shown as stream G: this decoder has none")
    probabilities = torch.as_tensor(readings, device=device, dtype=torch.float32)
    if probabilities.shape != (rows, stream.bits):
        raise ValueError(f"readings of shape {tuple(probabilities.shape)}; the decoder reads {rows} of {stream.bits}")
    indices, shown = likeliest_bits(probabilities, stream.tokens)
    return {"bit_indices": indices, "bit_probabilities": shown}


def reads_under_formula(config: StructureDecoderConfig, *, include_analogs: bool = True) -> bool:
    return bool(
        config.name_features
        or config.reads_formula_ion
        or (include_analogs and config.analog_stream is not None and config.analog_stream.formula_deltas)
        or config.cortex is not None
    )


class BaseReaderInputs(FrozenModel):
    """Formula-independent reader inputs computed once per molecule and reused across formula hypotheses (e.g.
    frozen fp/rte/nat conditioners and analog-RAG retrieval)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    arrays: PeakArrays
    mzs: torch.Tensor
    intensities: torch.Tensor
    precursor_mzs: torch.Tensor
    adduct_codes: torch.Tensor
    peak_conditions: torch.Tensor | None = None
    origins: torch.Tensor | None = None
    streams: dict[str, torch.Tensor] | None = None
    analogs: AnalogBatch | None = None
    # Group peak selection state kept only when `config.name_features` and `config.spectra_per_reading > 1`.
    group_taken: torch.Tensor | None = None
    group_order: torch.Tensor | None = None
    group_padded: torch.Tensor | None = None
    # Per-reading fragment-peak weights summing to 1 (None unless `peak_weight_readings=True`).
    reading_weights: torch.Tensor | None = None


def reading_fragment_counts(mzs: torch.Tensor, intensities: torch.Tensor, precursor_mzs: torch.Tensor) -> list[int]:
    """Number of nonzero peaks at least `PRECURSOR_MARGIN` Da below precursor m/z for each reading row."""
    if len(mzs) == 0:
        return []
    is_fragment = (intensities > 0) & (mzs <= precursor_mzs[:, None] - PRECURSOR_MARGIN)
    return [int(count) for count in is_fragment.sum(dim=-1).tolist()]


def reading_fragment_weights(
    mzs: torch.Tensor,
    intensities: torch.Tensor,
    precursor_mzs: torch.Tensor,
    *,
    full_weight_peaks: int | None = FULL_WEIGHT_PEAKS,
) -> torch.Tensor:
    """Per-reading weights summing to 1 via `peak_weights` (`min(n_r, 5)` normalized, uniform fallback when all 0)."""
    counts = reading_fragment_counts(mzs, intensities, precursor_mzs)
    if not counts:
        return torch.empty(0, dtype=torch.float32, device=mzs.device)
    return torch.as_tensor(peak_weights(counts, full_weight_peaks), dtype=torch.float32, device=mzs.device)


def base_reader_inputs(
    spectra: Sequence[Spectrum],
    config: StructureDecoderConfig,
    device: torch.device,
    conditioners: Mapping[str, ConditioningReader] | None = None,
    analog_retriever: BaseAnalogRetriever | None = None,
    *,
    pool_conditioning: bool = False,
    fp_temperature: float | None = None,
    catalog_override: CatalogAnalogOverride | None = None,
    include_analogs: bool = True,
    include_analog_keys: bool = False,
    peak_weight_readings: bool = False,
) -> BaseReaderInputs:
    """Compute the formula-independent part of `reader_inputs` (peaks, frozen conditioners, analog retrieval) once per     molecule."""
    arrays = spectrum_peak_arrays(spectra, config.peak_reading)
    conditions = torch.as_tensor(arrays.conditions, device=device) if config.peak_condition_features else None
    as_tensors = [
        torch.as_tensor(array, device=device)
        for array in (arrays.mzs, arrays.intensities, arrays.precursor_mzs, arrays.adduct_codes)
    ]
    group_taken = group_order = group_padded = None
    if config.spectra_per_reading == 1:
        mzs, intensities, precursor_mzs, adduct_codes = as_tensors
        peak_conditions = None
        if conditions is not None:
            peak_conditions = conditions[:, None, :].expand(-1, mzs.shape[1], -1)
    else:
        groups = adduct_groups(spectra, config.spectra_per_reading)
        slots = torch.full((len(groups), config.spectra_per_reading), -1, dtype=torch.long)
        for row, group in enumerate(groups):
            slots[row, : len(group)] = torch.as_tensor(group)
        slots = slots.to(device)
        present = slots >= 0
        taken = slots.clamp_min(0)
        grouped_mzs = as_tensors[0][taken]
        grouped_intensities = as_tensors[1][taken] * present[..., None]
        if config.name_features:
            group_taken = taken
            group_order, group_padded = _group_peak_selection(grouped_mzs, grouped_intensities, config.group_peaks)
        merged = merged_group_peaks(
            grouped_mzs,
            grouped_intensities,
            None if conditions is None else conditions[taken],
            config.group_peaks,
        )
        mzs, intensities, peak_conditions = merged.mzs, merged.intensities, merged.peak_conditions
        precursor_mzs, adduct_codes = as_tensors[2][taken[:, 0]], as_tensors[3][taken[:, 0]]
    origins = torch.zeros(len(mzs), dtype=torch.long, device=device) if config.reads_origin else None
    reading_weights = reading_fragment_weights(mzs, intensities, precursor_mzs) if peak_weight_readings else None
    streams = None
    if config.streams:
        missing = [stream.name for stream in config.streams if stream.name not in (conditioners or {})]
        if missing:
            raise ValueError(f"a decoder that reads the stream {missing[0]!r} needs its frozen network")
        frag_counts = (
            reading_fragment_counts(mzs, intensities, precursor_mzs)
            if pool_conditioning and reading_weights is None and len(mzs) > 1
            else None
        )
        non_empty_mask = (
            torch.as_tensor([c > 0 for c in frag_counts], device=device)
            if frag_counts is not None and any(c > 0 for c in frag_counts) and any(c == 0 for c in frag_counts)
            else None
        )
        streams = {}
        for stream in config.streams:
            vec = conditioners[stream.name].read(mzs, intensities, precursor_mzs, adduct_codes).float()
            if pool_conditioning and len(vec) > 1:
                if reading_weights is not None:
                    w = reading_weights.to(dtype=vec.dtype, device=vec.device)
                    pooled = (vec * w[:, None]).sum(dim=0, keepdim=True)
                elif non_empty_mask is not None:
                    pooled = vec[non_empty_mask].mean(dim=0, keepdim=True)
                else:
                    pooled = vec.mean(dim=0, keepdim=True)
                if stream.name in ENCODER_STREAMS:
                    pooled = torch.nn.functional.normalize(pooled, dim=-1)
                vec = pooled.expand_as(vec)
            if fp_temperature is not None and stream.name == "fp":
                vec = torch.sigmoid(torch.logit(vec.clamp(1e-6, 1.0 - 1e-6)) / fp_temperature)
            streams[stream.name] = vec[:, None, :].expand(-1, stream.tokens, -1)
    analogs = None
    if config.analog_stream is not None and include_analogs:
        if analog_retriever is None:
            raise ValueError("a decoder with analog_stream needs an analog retriever")
        raw_rte = streams["rte"][:, 0] if streams is not None and "rte" in streams else None
        retrieve_kwargs: dict = {"query_vectors": raw_rte}
        if catalog_override is not None:
            retrieve_kwargs["catalog_override"] = catalog_override
        if include_analog_keys:
            retrieve_kwargs["include_connectivity_keys"] = True
        analogs = analog_retriever.retrieve(mzs, intensities, precursor_mzs, adduct_codes, **retrieve_kwargs)
    return BaseReaderInputs(
        arrays=arrays,
        mzs=mzs,
        intensities=intensities,
        precursor_mzs=precursor_mzs,
        adduct_codes=adduct_codes,
        peak_conditions=peak_conditions,
        origins=origins,
        streams=streams,
        analogs=analogs,
        group_taken=group_taken,
        group_order=group_order,
        group_padded=group_padded,
        reading_weights=reading_weights,
    )


def reader_inputs_for_formula(
    base: BaseReaderInputs,
    spectra: Sequence[Spectrum],
    config: StructureDecoderConfig,
    device: torch.device,
    formula: FormulaHypothesis | None = None,
    peak_namer: PeakNamer | None = None,
) -> ReaderInputs:
    """Attach formula-dependent fields (`peak_names`, `formula_ion_mzs`, `target_heavy_atoms`/`target_hydrogens`)
    onto precomputed `base` inputs without re-running conditioners or analog retrieval."""
    peak_names = None
    if config.name_features:
        if formula is None or peak_namer is None:
            raise ValueError("a decoder that reads the peaks' names reads them under a formula")
        names = torch.as_tensor(
            np.stack(
                [
                    peak_namer.features(
                        base.arrays.mzs[place], base.arrays.intensities[place], formula, spectrum.adduct
                    )[0]
                    for place, spectrum in enumerate(spectra)
                ]
            ),
            device=device,
        )
        if config.spectra_per_reading == 1:
            peak_names = names
        else:
            peak_names = _gather_group_features(names[base.group_taken], base.group_order, base.group_padded)
    named_shares = None if peak_names is None else named_intensity_share(peak_names, base.intensities)
    formula_ion_mzs = None
    if config.reads_formula_ion:
        if formula is None:
            raise ValueError("a decoder that reads the formula's ion reads it under a formula")
        mass = formula.exact_mass
        formula_ion_mzs = torch.as_tensor(
            [TEST_ADDUCTS[config.adducts[int(code)]].precursor_mz(mass) for code in base.adduct_codes.tolist()],
            dtype=torch.float32,
            device=device,
        )
    target_heavy_atoms = None
    target_hydrogens = None
    needs_target_formula = (
        base.analogs is not None and config.analog_stream is not None and config.analog_stream.formula_deltas
    ) or config.cortex is not None
    if needs_target_formula:
        if formula is None:
            raise ValueError("a decoder reading target formula deltas or cortex budget reads under a formula")
        target_heavy_atoms = torch.as_tensor(formula.heavy_atoms, device=device, dtype=torch.long)[None].expand(
            len(base.mzs), -1
        )
        target_hydrogens = torch.full((len(base.mzs),), formula.hydrogens, dtype=torch.long, device=device)
    return ReaderInputs(
        mzs=base.mzs,
        intensities=base.intensities,
        precursor_mzs=base.precursor_mzs,
        adduct_codes=base.adduct_codes,
        peak_conditions=base.peak_conditions,
        origins=base.origins,
        peak_names=peak_names,
        named_shares=named_shares,
        formula_ion_mzs=formula_ion_mzs,
        streams=base.streams,
        analogs=base.analogs,
        target_heavy_atoms=target_heavy_atoms,
        target_hydrogens=target_hydrogens,
        reading_weights=base.reading_weights,
    )


def reader_inputs(
    spectra: Sequence[Spectrum],
    config: StructureDecoderConfig,
    device: torch.device,
    formula: FormulaHypothesis | None = None,
    peak_namer: PeakNamer | None = None,
    conditioners: Mapping[str, ConditioningReader] | None = None,
    analog_retriever: BaseAnalogRetriever | None = None,
    *,
    pool_conditioning: bool = False,
    fp_temperature: float | None = None,
    catalog_override: CatalogAnalogOverride | None = None,
    include_analogs: bool = True,
    include_analog_keys: bool = False,
    peak_weight_readings: bool = False,
) -> ReaderInputs:
    base = base_reader_inputs(
        spectra,
        config,
        device,
        conditioners,
        analog_retriever,
        pool_conditioning=pool_conditioning,
        fp_temperature=fp_temperature,
        catalog_override=catalog_override,
        include_analogs=include_analogs,
        include_analog_keys=include_analog_keys,
        peak_weight_readings=peak_weight_readings,
    )
    return reader_inputs_for_formula(base, spectra, config, device, formula, peak_namer)


def named_intensity_share(peak_names: torch.Tensor, intensities: torch.Tensor) -> torch.Tensor:
    """Each reading's share of its intensity whose peak is named (the first of a name's numbers); 0 for none."""
    total = intensities.float().sum(dim=-1)
    named = (intensities.float() * (peak_names[..., 0] > 0)).sum(dim=-1)
    return torch.where(total > 0, named / total.clamp_min(1e-12), torch.zeros_like(total))
