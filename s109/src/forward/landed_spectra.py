
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from src.forward.datamodels import LandedSpectrum, PeakEvidence, SpectrumCondition

# The tallest peaks of a spectrum whose landed shares are kept one by one (section 15's reader reads 16).
PEAKS = 16


def landed_spectra(molecule_id: str, evidence: PeakEvidence, peaks: int = PEAKS) -> list[LandedSpectrum]:
    """The rows a molecule's peak evidence is kept as."""
    rows = []
    for place, spectrum in enumerate(evidence.spectra):
        landed = evidence.landed[place]
        kept = np.sort(np.argsort(-spectrum.shares, kind="stable")[:peaks])
        others = np.setdiff1d(np.arange(len(spectrum.shares)), kept)
        rest = np.sqrt(spectrum.shares[others][None, :] * landed[:, others]).sum(axis=1)
        rows.append(
            LandedSpectrum(
                molecule_id=molecule_id,
                spectrum_id=spectrum.spectrum_id,
                condition=spectrum.condition,
                precursor_mz=spectrum.precursor_mz,
                peak_mzs=spectrum.mzs[kept],
                peak_shares=spectrum.shares[kept],
                landed=landed[:, kept],
                rest=rest,
                lost=evidence.lost(place),
                generated=evidence.generated,
            )
        )
    return rows


def recomputed_match(rows: Sequence[LandedSpectrum]) -> np.ndarray:
    """Each candidate's match from one molecule's kept rows, as `ForwardMatchScorer.explained` computes it."""
    by_condition: dict[SpectrumCondition, list[np.ndarray]] = defaultdict(list)
    for row in rows:
        by_condition[row.condition].append(np.sqrt(row.peak_shares[None, :] * row.landed).sum(axis=1) + row.rest)
    return np.mean([np.mean(values, axis=0) for values in by_condition.values()], axis=0)
