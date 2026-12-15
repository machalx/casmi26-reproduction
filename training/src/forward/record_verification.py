
from collections import Counter
from collections.abc import Sequence

import numpy as np

from src.chem.fingerprint import StructureFingerprinter
from src.forward.condition_grid import ConditionGrid
from src.forward.datamodels import Exposure, GeneratedSpectrum, RecordState, SyntheticRecord
from src.forward.predictor import FragmentGeneratorPredictor
from src.forward.record_maker import SHARE_SCALE

# How far a stored root may be from the direct one: the byte's rounding (1/510) and float noise.
ROOT_TOLERANCE = 0.003
# The m/z of a stored ion (float32) against the direct one (float64, five decimals).
MZ_TOLERANCE = 1e-4


def record_problems(
    records: Sequence[SyntheticRecord],
    predictor: FragmentGeneratorPredictor,
    grid: ConditionGrid,
    fingerprinter: StructureFingerprinter,
) -> list[str]:
    """What disagrees between each record and the generator's direct output (`predictor.generated` at the grid's
    conditions): for each kept ion `|sqrt(share) - stored / 255|` over `ROOT_TOLERANCE`; a dropped ion taller at some
    setting than the smallest kept one (by more than a byte); bits other than `fingerprinter`'s; a state that does
    not match whether the generator gives a spectrum. Empty when all agree."""
    conditions = grid.conditions
    settings = len(grid.settings)
    direct = predictor.generated([record.smiles for record in records], conditions)
    problems = []
    for record, generated in zip(records, direct, strict=True):
        name = f"{record.structure_key} ({record.smiles})"
        fingerprint = fingerprinter.fingerprint(record.smiles)
        bits = [] if fingerprint is None else sorted(fingerprint.GetOnBits())
        if record.bits.tolist() != bits:
            problems.append(f"{name}: its bits are not the fingerprinter's")
        has_spectrum = generated[0] is not None
        if has_spectrum != (record.state == RecordState.OK):
            problems.append(f"{name}: state {record.state.name}, but the generator gives a spectrum: {has_spectrum}")
            continue
        if not has_spectrum:
            continue
        for adduct in range(len(grid.adducts)):
            spectra = generated[adduct * settings : (adduct + 1) * settings]
            problems += _adduct_problems(name, grid.adducts[adduct], record, adduct, spectra)
    return problems


def _adduct_problems(
    name: str, adduct_name: str, record: SyntheticRecord, adduct: int, spectra: list[GeneratedSpectrum | None]
) -> list[str]:
    # One m/z axis for every setting: a share that underflows to 0 drops an ion from one setting's spectrum only.
    mzs = np.unique(np.concatenate([spectrum.mzs for spectrum in spectra]))
    shares = np.zeros((len(spectra), len(mzs)))  # [settings, ions]
    for setting, spectrum in enumerate(spectra):
        shares[setting, np.searchsorted(mzs, spectrum.mzs)] = spectrum.shares
    stored_mzs, stored = record.mzs[adduct].astype(np.float64), record.shares[adduct].astype(np.float64)
    if not len(stored_mzs):
        return [f"{name} {adduct_name}: no ion kept"]
    places = np.clip(np.searchsorted(mzs, stored_mzs), 1, len(mzs) - 1)
    places = np.where(np.abs(mzs[places - 1] - stored_mzs) <= np.abs(mzs[places] - stored_mzs), places - 1, places)
    if (np.abs(mzs[places] - stored_mzs) > MZ_TOLERANCE).any():
        return [f"{name} {adduct_name}: a kept ion is not among the generated ions"]
    found = []
    error = np.abs(np.sqrt(shares[:, places]).T - stored / SHARE_SCALE).max()
    if error > ROOT_TOLERANCE:
        found.append(f"{name} {adduct_name}: a stored root is {error:.4f} from the direct one")
    dropped = np.ones(len(mzs), dtype=bool)
    dropped[places] = False
    if dropped.any():
        tallest_dropped = SHARE_SCALE * np.sqrt(shares[:, dropped].max())
        smallest_kept = stored.max(axis=1).min()
        if tallest_dropped > smallest_kept + 1.0:
            found.append(
                f"{name} {adduct_name}: a dropped ion ({tallest_dropped:.1f}) is taller than the smallest kept one "
                f"({smallest_kept:.0f})"
            )
    return found


def table_census(counts: dict, sources: dict[str, int]) -> dict:
    """The census of a table from its shards' columns (`counts`, gathered by `census_counts`) and its plan's
    structures by source."""
    structures = counts["structures"]
    return {
        "structures": structures,
        "by_source": sources,
        "with_spectrum": counts["states"].get(RecordState.OK.name, 0),
        "without_spectrum_by_state": {k: v for k, v in counts["states"].items() if k != RecordState.OK.name},
        "by_exposure": counts["exposures"],
        "ions_kept_mean_by_adduct": [
            round(total / max(counts["states"].get(RecordState.OK.name, 0), 1), 2) for total in counts["ions"]
        ],
    }


def census_counts(batches) -> dict:
    """States, exposures and kept ions of the records in `batches` (an iterable of `RecordBatch`)."""
    states: Counter = Counter()
    exposures: Counter = Counter()
    ions: list[int] = []
    structures = 0
    for batch in batches:
        structures += len(batch)
        states.update(RecordState(int(state)).name for state in batch.states)
        exposures.update(Exposure(int(exposure)).name for exposure in batch.exposures)
        totals = [len(mzs) for mzs in batch.mzs]
        ions = [a + b for a, b in zip(ions, totals, strict=True)] if ions else totals
    return {"structures": structures, "states": dict(states), "exposures": dict(exposures), "ions": ions}
