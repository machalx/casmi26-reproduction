from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.candidates.candidate_rule_set import CandidateRuleSet
from src.candidates.datamodels import AbsentStructures
from src.pipeline.datamodels import PipelineResult
from src.spectra.datamodels import Molecule


class BasePipeline(ABC):
    """A run from molecules to rankings, against a candidate database and a spectral library."""


    candidate_rule_set: CandidateRuleSet

    @abstractmethod
    def run(
        self,
        molecules: Sequence[Molecule],
        training_structures: pd.DataFrame,
        library_rows: np.ndarray,
        candidate_database: pd.DataFrame,
        absent_from_pubchem: AbsentStructures | None = None,
    ) -> PipelineResult:
        pass
