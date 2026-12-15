
from collections.abc import Sequence

import numpy as np

from src.chem.fingerprint import StructureFingerprinter
from src.fingerprint.base import BaseFingerprintPredictor
from src.fingerprint.datamodels import FingerprintSimilarity
from src.fingerprint.predictor import EnsembleFingerprintPredictor, NetworkFingerprintPredictor
from src.fingerprint.separation import separation_scores_of_one
from src.fingerprint.similarity import fingerprint_similarities
from src.spectra.datamodels import Spectrum
from src.spectra.fragment_peaks import fragment_peak_count, peak_weights
from src.towers.base import BaseStructureScorer


class FingerprintTanimotoScorer(BaseStructureScorer):
    """Scores a structure by the Tanimoto of its bits to the molecule's mean predicted fingerprint."""

    def __init__(
        self,
        structure_fingerprinter: StructureFingerprinter,
        fingerprint_predictor: BaseFingerprintPredictor,
        adducts: Sequence[str],
        full_weight_peaks: int | None = None,
    ):
        """`adducts`: the adducts the predictor reads; a spectrum of another is left out. `full_weight_peaks`: None
        for the plain mean over the spectra; otherwise each spectrum's probabilities weigh min(its fragment peaks,
        `full_weight_peaks`) over their sum (`peak_weights`)."""
        self.structure_fingerprinter = structure_fingerprinter
        self.fingerprint_predictor = fingerprint_predictor
        self.adducts = frozenset(adducts)
        self.full_weight_peaks = full_weight_peaks

    def prediction(self, spectra: Sequence[Spectrum]) -> np.ndarray | None:
        """The mean predicted probability of each bit over the spectra it reads (the plain mean, or the peak weight's
        with `full_weight_peaks`); None when it reads none."""
        readable = [spectrum for spectrum in spectra if spectrum.adduct in self.adducts]
        if not readable:
            return None
        predicted = self.fingerprint_predictor.predict(readable)
        if self.full_weight_peaks is None:
            return predicted.mean(axis=0)
        counts = [fragment_peak_count(spectrum.precursor_mz, spectrum.mzs) for spectrum in readable]
        return peak_weights(counts, self.full_weight_peaks) @ predicted

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        prediction = self.prediction(spectra)
        if prediction is None or not structures:
            return np.zeros(len(structures))
        bits = self.structure_fingerprinter.bits(list(structures))
        return fingerprint_similarities(prediction, bits, FingerprintSimilarity.TANIMOTO)


class FingerprintSeparationScorer(BaseStructureScorer):

    def __init__(
        self,
        structure_fingerprinter: StructureFingerprinter,
        fingerprint_predictor: NetworkFingerprintPredictor | EnsembleFingerprintPredictor,
        adducts: Sequence[str],
    ):
        if not fingerprint_predictor.has_separation_head:
            raise ValueError("a separation score is read from a network with the separation head")
        self.structure_fingerprinter = structure_fingerprinter
        self.fingerprint_predictor = fingerprint_predictor
        self.adducts = frozenset(adducts)

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        """NaN for every structure when no spectrum is of the network's adducts."""
        readable = [spectrum for spectrum in spectra if spectrum.adduct in self.adducts]
        if not readable:
            return np.full(len(structures), np.nan)
        if not structures:
            return np.zeros(0)
        bits = self.structure_fingerprinter.bits(list(structures)).astype(bool)
        return separation_scores_of_one(self.fingerprint_predictor.separation_logits(readable), bits)

    def logits(self, spectra: Sequence[Spectrum]) -> np.ndarray | None:
        """The separation logits averaged over the molecule's spectra of the network's adducts, one a bit; None when
        it reads none. What `FixedSeparationScorer` is made of."""
        readable = [spectrum for spectrum in spectra if spectrum.adduct in self.adducts]
        return self.fingerprint_predictor.separation_logits(readable) if readable else None

    def dense_features(self, spectra: Sequence[Spectrum]) -> tuple[np.ndarray, np.ndarray] | None:
        """Return `(h_mean, q_mean)` over readable scans (`adduct in self.adducts`), or `None` when none match.

        `h_mean` is the mean shared hidden vector across supported scans and `q_mean` is the mean per-scan
        sigmoid bit probability vector. Neither alters `scores` or `logits`.
        """
        readable = [spectrum for spectrum in spectra if spectrum.adduct in self.adducts]
        if not readable:
            return None
        hidden, bit_probs, _ = self.fingerprint_predictor.hidden_bits_and_separation(readable)
        return hidden.mean(axis=0), bit_probs.mean(axis=0)


class FixedSeparationScorer(BaseStructureScorer):
    """One molecule's separation score from logits read once (`FingerprintSeparationScorer.logits`), so that a
    process without the network scores its structures: the spectra it is given are not read again. NaN for every
    structure when the logits are None (no spectrum of the network's adducts).

    Example: logits (0.5, -1.0, 2.0, 0.0) and a structure of bits 0 and 2 score 2.5, as the network's scorer does."""

    def __init__(self, structure_fingerprinter: StructureFingerprinter, logits: np.ndarray | None):
        self.structure_fingerprinter = structure_fingerprinter
        self.separation_logits = logits

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        if self.separation_logits is None:
            return np.full(len(structures), np.nan)
        if not structures:
            return np.zeros(0)
        bits = self.structure_fingerprinter.bits(list(structures)).astype(bool)
        return separation_scores_of_one(self.separation_logits, bits)
