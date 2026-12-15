
from collections.abc import Sequence

import numpy as np

from src.candidates.datamodels import MassEvidence
from src.candidates.written_generator import hypothesis_formula
from src.decoder.datamodels import FormulaHypothesis
from src.fingerprint.formula_bit_fit import bit_log_likelihoods
from src.fingerprint.formula_reading import FormulaReader
from src.fingerprint.repository.formula_bit_share_repository import FormulaBitShares


class FormulaBitFitScorer:
    """Fits a molecule's reading by `formula_reader` (no formula shown) to the formulas' profiles in `shares`."""

    def __init__(self, formula_reader: FormulaReader, shares: FormulaBitShares):
        self.formula_reader = formula_reader
        self.shares = shares
        self._read_evidence: MassEvidence | None = None
        self._reading: np.ndarray | None = None

    def fits(self, evidence: MassEvidence, formulas: Sequence[FormulaHypothesis]) -> tuple[np.ndarray, np.ndarray]:
        """Each formula's fit and its rows in the table; NaN and 0 without a reading or for a formula not held."""
        if evidence is not self._read_evidence:
            self._read_evidence = evidence
            self._reading = self.formula_reader.reading(evidence.measured_spectra or evidence.spectra, None)
        if self._reading is None:
            return np.full(len(formulas), np.nan), np.zeros(len(formulas), dtype=np.int64)
        return bit_log_likelihoods(self._reading, self.shares, [hypothesis_formula(f) for f in formulas])
