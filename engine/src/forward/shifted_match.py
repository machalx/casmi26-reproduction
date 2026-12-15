
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from src.forward.condition_grid import ConditionGrid
from src.forward.datamodels import MatchConfig
from src.forward.forward_scorer import spectrum_condition
from src.forward.match_score import MeasuredPeaks, peak_assignment
from src.forward.record_batch import RecordBatch
from src.spectra.datamodels import Spectrum


def shifted_match_scores(
    records: RecordBatch,
    measured: MeasuredPeaks,
    place: tuple[int, int],
    mass_changes: np.ndarray | float,
    config: MatchConfig,
) -> np.ndarray:
    """Each record's shifted match with one measured spectrum, read at the grid's `place` (adduct, energy setting)
    of the spectrum's condition; `mass_changes` is one mass change in Da for every record, or a single one. In one
    pass of numpy over every record's ions: no network runs. A record without ions scores 0."""
    rows = len(records)
    if not rows or measured.empty:
        return np.zeros(rows)
    adduct, setting = place
    mzs = records.mzs[adduct].astype(np.float64)
    if not len(mzs):
        return np.zeros(rows)
    shares = records.generated_shares(adduct)[:, setting]
    owners = records.owners[adduct]
    changes = np.broadcast_to(np.asarray(mass_changes, dtype=np.float64), (rows,))
    unmoved = peak_assignment(mzs, measured.mzs, config)
    moved = peak_assignment(mzs + changes[owners], measured.mzs, config)
    assignment = np.where(unmoved >= 0, unmoved, moved)
    landed = assignment >= 0
    peaks = len(measured.mzs)
    reached = np.bincount(
        owners[landed] * peaks + assignment[landed], weights=shares[landed], minlength=rows * peaks
    ).reshape(rows, peaks)
    return np.sqrt(measured.shares[None, :] * reached).sum(axis=1)


def molecule_shifted_match(
    records: RecordBatch,
    spectra: Sequence[Spectrum],
    grid: ConditionGrid,
    mass_changes: np.ndarray | float,
    config: MatchConfig,
) -> np.ndarray | None:
    """Each record's shifted match with a molecule's spectra, averaged as the match score is: over the spectra of
    one grid place, then over the places. None when no spectrum can vote (an adduct outside the grid, or no peak
    left after the cleaning)."""
    by_place: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    for spectrum in spectra:
        place = grid.place(spectrum_condition(spectrum))
        measured = MeasuredPeaks.of(spectrum, config)
        if place is not None and not measured.empty:
            by_place[place].append(shifted_match_scores(records, measured, place, mass_changes, config))
    if not by_place:
        return None
    return np.mean([np.mean(scores, axis=0) for scores in by_place.values()], axis=0)
