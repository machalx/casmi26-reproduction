
from collections.abc import Sequence

from src.forward.datamodels import LandedSpectrum
from src.forward.forward_scorer import ForwardMatchScorer
from src.forward.landed_spectra import PEAKS, landed_spectra, recomputed_match
from src.spectra.datamodels import Spectrum

__all__ = ["PEAKS", "LandedShares", "landed_spectra", "recomputed_match"]


class LandedShares:

    def __init__(self, fragment_scorer: ForwardMatchScorer, peaks: int = PEAKS):
        self.fragment_scorer = fragment_scorer
        self.peaks = peaks

    def of(self, molecule_id: str, spectra: Sequence[Spectrum], smiles: Sequence[str]) -> list[LandedSpectrum]:
        """The rows of one molecule; none when no spectrum can vote or the pool is empty."""
        if not smiles:
            return []
        _, evidence = self.fragment_scorer.explained_by_peak(spectra, smiles)
        return [] if evidence is None else landed_spectra(molecule_id, evidence, self.peaks)
