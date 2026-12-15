
from collections.abc import Sequence
from enum import StrEnum

import numpy as np

from src.chem.adduct import TEST_ADDUCTS
from src.fingerprint.base import BaseFingerprintPredictor
from src.fingerprint.datamodels import FingerprintSimilarity
from src.fingerprint.predictor import NetworkFingerprintPredictor
from src.fingerprint.separation import separation_scores_of_one
from src.fingerprint.similarity import fingerprint_similarities
from src.spectra.datamodels import Spectrum


class FormulaMode(StrEnum):
    TRUE = "true"
    FIRST = "first"
    HIDDEN = "hidden"
    OWN = "own"


class IonMode(StrEnum):

    ALL = "all"
    POSITIVE = "positive"
    NEGATIVE = "negative"


def mode_adducts(adducts: Sequence[str], ion_mode: IonMode) -> tuple[str, ...]:
    """The adducts of `adducts` whose charge `ion_mode` reads. Example: `[M+H]+` and `[M-H]-` under `negative`
    leave `[M-H]-`."""
    if ion_mode == IonMode.ALL:
        return tuple(adducts)
    positive = ion_mode == IonMode.POSITIVE
    return tuple(adduct for adduct in adducts if (TEST_ADDUCTS[adduct].charge > 0) == positive)


class SpectrumControl(StrEnum):

    SHUFFLED = "shuffled"
    CELL_MEAN = "cell-mean"


def spectrum_controls(readings: dict[str, np.ndarray], seed: int = 0) -> dict[str, dict[SpectrumControl, np.ndarray]]:
    """Each molecule's two control readings, from the readings of the molecules of one cell (molecule id to reading)."""
    names = list(readings)
    if not names:
        return {}
    mean = np.mean([readings[name] for name in names], axis=0)
    found = {name: {SpectrumControl.CELL_MEAN: mean} for name in names}
    if len(names) > 1:
        order = np.random.default_rng(seed).permutation(len(names))
        for position, index in enumerate(order):
            following = order[(position + 1) % len(names)]
            found[names[index]][SpectrumControl.SHUFFLED] = readings[names[following]]
    return found


class FormulaReader:
    """Readings of one molecule's spectra under formulas, with a fingerprint predictor. A predictor that reads no
    formula gives one reading whatever the formula, made once."""

    def __init__(self, fingerprint_predictor: BaseFingerprintPredictor, adducts: Sequence[str]):
        self.fingerprint_predictor = fingerprint_predictor
        self.adducts = frozenset(adducts)

    def reading(self, spectra: Sequence[Spectrum], formula: np.ndarray | None) -> np.ndarray | None:
        """The mean bit probabilities of the spectra of the predictor's adducts under `formula` (a formula vector);
        None when no spectrum is of one."""
        readable = [spectrum for spectrum in spectra if spectrum.adduct in self.adducts]
        if not readable:
            return None
        shown = formula if self.fingerprint_predictor.reads_formula else None
        return self.fingerprint_predictor.predict(readable, shown).mean(axis=0)

    def scores(self, spectra: Sequence[Spectrum], bits: np.ndarray, formula: np.ndarray | None) -> np.ndarray:
        """Each row of `bits`' Tanimoto to the reading under `formula`; NaN without a reading."""
        reading = self.reading(spectra, formula)
        if reading is None:
            return np.full(len(bits), np.nan)
        return self.scores_of_reading(reading, bits)

    @staticmethod
    def scores_of_reading(reading: np.ndarray, bits: np.ndarray) -> np.ndarray:
        """Each row of `bits`' Tanimoto to `reading`, a reading made by `reading` (or a control of one)."""
        return fingerprint_similarities(reading, bits, FingerprintSimilarity.TANIMOTO)

    def own_scores(
        self, spectra: Sequence[Spectrum], bits: np.ndarray, formulas: Sequence[np.ndarray | None]
    ) -> np.ndarray:
        """Each row of `bits` against the reading under its own formula (`formulas`, one a row; None reads without
        one): one reading for each distinct formula."""
        if not self.fingerprint_predictor.reads_formula:
            return self.scores(spectra, bits, None)
        found = np.full(len(bits), np.nan)
        rows_of: dict[tuple[int, ...] | None, list[int]] = {}
        for row, formula in enumerate(formulas):
            rows_of.setdefault(None if formula is None else tuple(int(count) for count in formula), []).append(row)
        for formula, rows in rows_of.items():
            reading = self.reading(spectra, None if formula is None else np.array(formula))
            if reading is not None:
                found[rows] = fingerprint_similarities(reading, bits[rows], FingerprintSimilarity.TANIMOTO)
        return found


class SeparationReader:

    def __init__(self, fingerprint_predictor: NetworkFingerprintPredictor, adducts: Sequence[str]):
        if not fingerprint_predictor.has_separation_head:
            raise ValueError("a separation reader reads a network with the separation head")
        self.fingerprint_predictor = fingerprint_predictor
        self.adducts = frozenset(adducts)
        # The last reading, kept with the very spectra it was made of: a molecule is scored under several modes.
        self._last: tuple[list[Spectrum], bytes | None, np.ndarray] | None = None

    def reading(self, spectra: Sequence[Spectrum], formula: np.ndarray | None) -> np.ndarray | None:
        """The molecule's separation logits under `formula` (the mean over its spectra of the network's adducts);
        None when no spectrum is of one."""
        readable = [spectrum for spectrum in spectra if spectrum.adduct in self.adducts]
        if not readable:
            return None
        shown = formula if self.fingerprint_predictor.reads_formula else None
        return self._logits(readable, shown)

    def scores(self, spectra: Sequence[Spectrum], bits: np.ndarray, formula: np.ndarray | None) -> np.ndarray:
        """Each row of `bits`' separation score under `formula`; NaN when no spectrum is of the network's adducts."""
        reading = self.reading(spectra, formula)
        if reading is None:
            return np.full(len(bits), np.nan)
        return self.scores_of_reading(reading, bits)

    @staticmethod
    def scores_of_reading(reading: np.ndarray, bits: np.ndarray) -> np.ndarray:
        """Each row of `bits`' separation score under `reading`, logits made by `reading` (or a control of them)."""
        return separation_scores_of_one(reading, bits)

    def _logits(self, readable: list[Spectrum], shown: np.ndarray | None) -> np.ndarray:
        """The separation logits of `readable` under `shown`, made again only for other spectra or another formula."""
        formula_key = None if shown is None else np.asarray(shown, dtype=np.int64).tobytes()
        if self._last is not None:
            last_spectra, last_formula, last_logits = self._last
            same = len(last_spectra) == len(readable) and all(
                a is b for a, b in zip(last_spectra, readable, strict=True)
            )
            if same and last_formula == formula_key:
                return last_logits
        logits = self.fingerprint_predictor.separation_logits(readable, shown)
        self._last = (readable, formula_key, logits)
        return logits

    def own_scores(
        self, spectra: Sequence[Spectrum], bits: np.ndarray, formulas: Sequence[np.ndarray | None]
    ) -> np.ndarray:
        """Each row of `bits` scored under its own formula (`formulas`, one a row)."""
        if not self.fingerprint_predictor.reads_formula:
            return self.scores(spectra, bits, None)
        found = np.full(len(bits), np.nan)
        rows_of: dict[tuple[int, ...] | None, list[int]] = {}
        for row, formula in enumerate(formulas):
            rows_of.setdefault(None if formula is None else tuple(int(count) for count in formula), []).append(row)
        for formula, rows in rows_of.items():
            found[rows] = self.scores(spectra, bits[rows], None if formula is None else np.array(formula))
        return found
