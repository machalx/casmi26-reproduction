
from collections.abc import Collection

import numpy as np

from src.candidates.base import BaseCandidateGenerator, BaseCandidateGeneratorFactory
from src.candidates.datamodels import Candidate, DocumentedGeneratorConfig, MassEvidence, PoolContext
from src.candidates.documented_structures import DocumentedStructures
from src.candidates.mass_match import mass_matched_positions
from src.candidates.stage_recorder import NULL_GROUP_RECORDER, GroupStageRecorder
from src.candidates.structure_index import StructureIndex
from src.towers.base import BaseStructureScorer


class DocumentedCandidateGenerator(BaseCandidateGenerator):
    """Proposes the documented structures that match the molecule's mass and are not database structures, the one
    the structure scorer rates highest first."""

    def __init__(
        self,
        documented_structures: DocumentedStructures,
        structure_scorer: BaseStructureScorer | None,
        structure_index: StructureIndex,
        config: DocumentedGeneratorConfig,
        absent_structure_keys: Collection[str] = (),
        stage_recorder: GroupStageRecorder = NULL_GROUP_RECORDER,
    ):
        """`structure_index` is the structure database: a structure it holds is its candidate, not this group's.
        `structure_scorer` gives each proposed structure its towers' score; without one (a profile without
        networks) it has none. `absent_structure_keys` are structures to treat as in no database: a validation
        run's true structures, when it stands for molecules new to science."""
        self.documented_structures = documented_structures
        self.structure_scorer = structure_scorer
        self.structure_index = structure_index
        self.config = config
        self.absent_structure_keys = frozenset(absent_structure_keys)

        self.stage_recorder = stage_recorder

    def generate(self, evidence: MassEvidence) -> list[Candidate]:
        if not evidence.spectra:
            return []
        documented_index = self.documented_structures.structure_index
        known = set(
            self.structure_index.keys[
                self.structure_index.within(evidence.neutral_mass, self.config.search_tolerance_ppm)
            ]
        )
        matched = [
            (position, error)
            for position, error in mass_matched_positions(
                documented_index, evidence, self.config.search_tolerance_ppm, self.config.mass_tolerance_ppm
            )
            if documented_index.keys[position] not in known
            and documented_index.keys[position] not in self.absent_structure_keys
        ]
        if not matched:
            return []
        # The most documented first, when a mass has more than the limit.
        matched.sort(key=lambda item: -self.documented_structures.documentation[item[0]])
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id,
                "selected",
                [str(documented_index.keys[position]) for position, _ in matched],
                [float(self.documented_structures.documentation[position]) for position, _ in matched],
                [str(documented_index.smiles[position]) for position, _ in matched],
            )
        matched = matched[: self.config.proposed]
        smiles = [str(documented_index.smiles[position]) for position, _ in matched]
        scores = (
            self.structure_scorer.scores(evidence.spectra, smiles)
            if self.structure_scorer is not None
            else np.zeros(len(smiles))
        )
        pool = [
            Candidate(
                structure_key=str(documented_index.keys[position]),
                smiles=structure_smiles,
                score=float(score),
                mass_error_ppm=error,
            )
            for (position, error), structure_smiles, score in zip(matched, smiles, scores, strict=True)
        ]
        pool.sort(key=lambda candidate: (-candidate.score, abs(candidate.mass_error_ppm), candidate.smiles))
        return pool


class DocumentedGeneratorFactory(BaseCandidateGeneratorFactory):

    def __init__(
        self,
        documented_structures: DocumentedStructures,
        structure_scorer: BaseStructureScorer | None,
        config: DocumentedGeneratorConfig,
    ):
        self.documented_structures = documented_structures
        self.structure_scorer = structure_scorer
        self.config = config

    def generator(self, context: PoolContext) -> DocumentedCandidateGenerator:
        return DocumentedCandidateGenerator(
            self.documented_structures,
            self.structure_scorer,
            context.structure_index,
            self.config,
            context.absent_structures.structure_keys,
            context.stage_recorder,
        )
