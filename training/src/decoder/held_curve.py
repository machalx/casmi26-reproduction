
from collections.abc import Callable

import numpy as np
import torch
from pydantic import ConfigDict

from src.common.datamodels import FrozenModel
from src.decoder.base import BaseAnalogRetriever
from src.decoder.conditioning import ConditioningReader
from src.decoder.network import StructureDecoderNetwork
from src.decoder.structure_tokens import PADDING_TOKEN

# Spectra (or structures from the formula alone) read at a time.
CURVE_BATCH = 256


class HeldRows(FrozenModel):
    """The held spectra a curve reads, one row a spectrum (cleaned as the decoder's arrays are), and their
    structures, one row a structure: its tokens and budget, and the cells it counts in."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mzs: np.ndarray
    intensities: np.ndarray
    precursor_mzs: np.ndarray
    adduct_codes: np.ndarray
    # The ion of the spectrum's true structure's formula under its adduct (`formula_ion_loss`).
    formula_ion_mzs: np.ndarray
    # Each spectrum's structure, as its row of the structures' arrays.
    structure_of_spectrum: np.ndarray
    tokens: np.ndarray
    heavy_atoms: np.ndarray
    hydrogens: np.ndarray
    keys: np.ndarray
    cells: tuple[tuple[str, ...], ...]
    connectivity_keys: np.ndarray | None = None
    # Each spectrum's acquisition numbers (`condition_matrix`), for a decoder that tags its peaks with them
    # (`peak_condition_features`); None where they were not read.
    conditions: np.ndarray | None = None

    def kept(self, structures: np.ndarray) -> "HeldRows":
        """The rows of the structures at `structures` (their places) and of their spectra, renumbered."""
        structures = np.asarray(structures, dtype=np.int64)
        renumber = np.full(len(self.keys), -1, dtype=np.int64)
        renumber[structures] = np.arange(len(structures))
        spectra = np.flatnonzero(renumber[self.structure_of_spectrum] >= 0)
        return HeldRows(
            mzs=self.mzs[spectra],
            intensities=self.intensities[spectra],
            precursor_mzs=self.precursor_mzs[spectra],
            adduct_codes=self.adduct_codes[spectra],
            formula_ion_mzs=self.formula_ion_mzs[spectra],
            structure_of_spectrum=renumber[self.structure_of_spectrum[spectra]],
            tokens=self.tokens[structures],
            heavy_atoms=self.heavy_atoms[structures],
            hydrogens=self.hydrogens[structures],
            keys=self.keys[structures],
            cells=tuple(self.cells[int(place)] for place in structures),
            connectivity_keys=None if self.connectivity_keys is None else self.connectivity_keys[structures],
            conditions=None if self.conditions is None else self.conditions[spectra],
        )


def _log_probabilities(
    network: StructureDecoderNetwork,
    rows: HeldRows,
    device: torch.device,
    structures: np.ndarray,
    read: Callable[[np.ndarray], tuple[torch.Tensor, torch.Tensor]],
) -> np.ndarray:
    """The log-probability of each of `structures` (rows of the structures' arrays) under the memory `read(places)`
    gives for the places of a batch, in batches of structures of similar length."""
    found = np.zeros(len(structures), dtype=np.float64)
    lengths = (rows.tokens[structures] != PADDING_TOKEN).sum(axis=1)
    order = np.argsort(lengths, kind="stable")
    for start in range(0, len(order), CURVE_BATCH):
        places = order[start : start + CURVE_BATCH]
        chosen = structures[places]
        sequences = torch.as_tensor(rows.tokens[chosen], device=device).long()
        sequences = sequences[:, : int((sequences != PADDING_TOKEN).sum(dim=1).max())]
        memory, padding = read(places)
        found[places] = (
            network.log_probabilities(
                sequences,
                torch.as_tensor(rows.heavy_atoms[chosen], device=device),
                torch.as_tensor(rows.hydrogens[chosen], device=device),
                memory,
                padding,
            )
            .double()
            .cpu()
            .numpy()
        )
    return found


def held_nats(
    network: StructureDecoderNetwork,
    rows: HeldRows,
    device: torch.device,
    conditioners: dict[str, ConditioningReader] | None = None,
    analog_retriever: BaseAnalogRetriever | None = None,
    *,
    cortex_steps: int | None = None,
    cortex_exit_threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Each held structure's nats with the peaks (the mean over its spectra) and from its formula alone, in float32
    with no gradient, `network` in evaluation mode and given back in the mode it was in. The conditioning streams
    are read by their frozen networks from each spectrum, never hidden (as at the test)."""
    training = network.training
    network.eval()
    config = network.config
    if config.analog_stream is not None and analog_retriever is None:
        raise ValueError("held_nats for a decoder with analog_stream needs an analog_retriever")
    spectra = np.arange(len(rows.structure_of_spectrum))

    def with_peaks(places: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        chosen = spectra[places]
        mzs = torch.as_tensor(rows.mzs[chosen], device=device)
        intensities = torch.as_tensor(rows.intensities[chosen], device=device)
        precursors = torch.as_tensor(rows.precursor_mzs[chosen], device=device)
        adducts = torch.as_tensor(rows.adduct_codes[chosen], device=device).long()
        streams = {}
        raw_rte = None
        for stream in config.streams:
            vectors = conditioners[stream.name].read(mzs, intensities, precursors, adducts).float()
            if stream.name == "rte":
                raw_rte = vectors
            streams[stream.name] = vectors[:, None, :].expand(-1, stream.tokens, -1)
        analog_args = {}
        struct_ids = rows.structure_of_spectrum[chosen]
        if config.analog_stream is not None:
            excl_keys = [str(rows.keys[int(s)]) for s in struct_ids]
            excl_conns = (
                [str(rows.connectivity_keys[int(s)]) for s in struct_ids]
                if rows.connectivity_keys is not None
                else None
            )
            analogs = analog_retriever.retrieve(
                mzs,
                intensities,
                precursors,
                adducts,
                excluded_connectivity_keys=excl_conns,
                excluded_structure_keys=excl_keys,
                query_vectors=raw_rte,
            )
            analog_args = {
                "analog_vectors": analogs.vectors,
                "analog_similarities": analogs.similarities,
                "analog_masses": analogs.masses,
                "analog_mass_deltas": analogs.mass_deltas,
                "analog_present": analogs.present,
                "analog_heavy_atoms": analogs.heavy_atoms,
                "analog_hydrogens": analogs.hydrogens,
                "analog_sources": analogs.sources,
            }
        needs_target_formula = (
            config.analog_stream is not None and config.analog_stream.formula_deltas
        ) or config.cortex is not None
        formula_args = (
            {
                "target_heavy_atoms": torch.as_tensor(rows.heavy_atoms[struct_ids], device=device, dtype=torch.long),
                "target_hydrogens": torch.as_tensor(rows.hydrogens[struct_ids], device=device, dtype=torch.long),
            }
            if needs_target_formula
            else {}
        )
        peak_conditions = None
        if config.peak_condition_features:
            if rows.conditions is None:
                raise ValueError(
                    "a decoder that tags peaks with their conditions is read with the spectra's conditions"
                )
            conditions = torch.as_tensor(rows.conditions[chosen], device=device)
            peak_conditions = conditions[:, None, :].expand(-1, mzs.shape[1], -1)
        return network.read(
            mzs,
            intensities,
            precursors,
            adducts,
            peak_conditions=peak_conditions,
            streams=streams or None,
            origins=torch.zeros(len(chosen), dtype=torch.long, device=device) if config.reads_origin else None,
            formula_ion_mzs=(
                torch.as_tensor(rows.formula_ion_mzs[chosen], device=device) if config.reads_formula_ion else None
            ),
            cortex_steps=cortex_steps,
            cortex_exit_threshold=cortex_exit_threshold,
            **analog_args,
            **formula_args,
        )

    def alone(places: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return network.prior_memory(len(places))

    try:
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            if not config.prior_skips_reader:
                raise ValueError("the curve reads the formula alone as the prior's memory (`prior_skips_reader`)")
            by_spectrum = _log_probabilities(network, _spectra_as_structures(rows), device, spectra, with_peaks)
            from_formula = _log_probabilities(network, rows, device, np.arange(len(rows.keys)), alone)
    finally:
        network.train(training)
    counts = np.bincount(rows.structure_of_spectrum, minlength=len(rows.keys))
    sums = np.bincount(rows.structure_of_spectrum, weights=by_spectrum, minlength=len(rows.keys))
    mean = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return -mean, -from_formula


def _spectra_as_structures(rows: HeldRows) -> HeldRows:
    """The rows with one structure a spectrum (its own structure's tokens and budget), for `_log_probabilities`."""
    structure = rows.structure_of_spectrum
    return rows.model_copy(
        update={
            "tokens": rows.tokens[structure],
            "heavy_atoms": rows.heavy_atoms[structure],
            "hydrogens": rows.hydrogens[structure],
        }
    )


def cell_readings(with_peaks: np.ndarray, alone: np.ndarray, rows: HeldRows) -> dict[str, dict[str, float]]:
    """Each cell's mean nats with the peaks and alone, the worth, the standard error of the first over its structures
    and their count; a structure without a spectrum read is left out."""
    readings: dict[str, dict[str, float]] = {}
    names = sorted({cell for cells in rows.cells for cell in cells})
    for name in names:
        members = np.array([name in cells for cells in rows.cells]) & np.isfinite(with_peaks)
        count = int(members.sum())
        if not count:
            continue
        found = with_peaks[members]
        readings[name] = {
            "with_peaks": float(found.mean()),
            "alone": float(alone[members].mean()),
            "worth": float((alone[members] - found).mean()),
            "error": float(found.std(ddof=1) / np.sqrt(count)) if count > 1 else 0.0,
            "structures": count,
        }
    return readings
