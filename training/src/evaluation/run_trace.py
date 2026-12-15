
from collections.abc import Mapping, Sequence
from enum import StrEnum

import numpy as np
import pandas as pd

from src.candidates.datamodels import PoolGroupName
from src.candidates.documented_structures import DocumentedStructures
from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.candidates.stage_recorder import FORMULA_WATCH, SEED_WATCH, STRUCTURE_WATCH
from src.candidates.structure_database import IN_TRAINING
from src.chem.connectivity_key import ConnectivityKeyer, heavy_atom_signature
from src.chem.formula import smiles_formula
from src.chem.mass import exact_mass
from src.common.datamodels import FrozenModel
from src.evaluation.funnel_recorder import FunnelStageRecorder
from src.evaluation.landed_shares import LandedShares
from src.evaluation.repository.kept_pool_repository import KeptMolecule, KeptPoolRepository, KeptPools
from src.evaluation.repository.run_trace_repository import RunTraceRepository
from src.evaluation.validation_split import ValidationSplit, mass_sorted_structures, structures_keyed_as
from src.spectra.datamodels import Molecule
from src.spectra.preprocessing import SpectrumPreprocessor
from src.spectra.repository.competition_data_repository import STRUCTURE_KEY

LIBRARY_SOURCE, DATABASE_SOURCE = "library", "database"
PUBCHEM_SOURCE, DOCUMENTED_SOURCE = PoolGroupName.PUBCHEM.value, PoolGroupName.DOCUMENTED.value
# The group whose stages a source's structure goes through first.
SOURCE_GROUPS = {
    LIBRARY_SOURCE: DATABASE_SOURCE,
    DATABASE_SOURCE: DATABASE_SOURCE,
    PUBCHEM_SOURCE: PUBCHEM_SOURCE,
    DOCUMENTED_SOURCE: DOCUMENTED_SOURCE,
}
PUBCHEM_TOLERANCE_PPM = 1.0

ANSWER_LACKS = ("fingerprint_score", "catalog_fingerprint_similarity")


class SourceState(StrEnum):
    HOLDS = "holds"
    HELD_OUT = "held out"
    ABSENT = "absent"
    NOT_READ = "not read"


class SourceRow(FrozenModel):
    """Whether a source holds a molecule's true structure."""

    molecule_id: str
    source: str
    state: SourceState
    # The database's part that holds it (`training`, `external`); the library's reference spectra are `count`.
    part: str = ""
    count: int = 0


class SplitTracer:
    """Watches a traced run's splits and keeps what they leave."""

    def __init__(
        self,
        kept_pool_repository: KeptPoolRepository,
        run_trace_repository: RunTraceRepository,
        connectivity_keyer: ConnectivityKeyer,
        spectrum_preprocessor: SpectrumPreprocessor,
        reference_structures: pd.DataFrame,
        external_structure_keys: frozenset[str],
        pubchem_structure_repository: PubchemStructureRepository | None,
        documented_structures: DocumentedStructures | None,
        run_id: str,
        proposals_kept: int,
        trace_fields: Mapping,
        landed_shares: LandedShares | None = None,
    ):
        self.kept_pool_repository = kept_pool_repository
        self.run_trace_repository = run_trace_repository
        self.connectivity_keyer = connectivity_keyer
        self.spectrum_preprocessor = spectrum_preprocessor
        # Every reference spectrum's structure, in the rows a split's `library_rows` and `molecule_rows` number: the
        # training file's, then a run's supplements' (MassSpecGym's, the public libraries of `--references`).
        self.reference_structures = reference_structures
        self.external_structure_keys = external_structure_keys
        self.pubchem_structure_repository = pubchem_structure_repository
        self.documented_structures = documented_structures
        self.run_id = run_id
        self.proposals_kept = proposals_kept
        # The profile, its fingerprints and the versions, written into each split's trace.json.
        self.trace_fields = dict(trace_fields)
        # With the fragment generator as the judge: each pool candidate's landed shares, kept for part 2 of the

        self.landed_shares = landed_shares

    def watched(self, split: ValidationSplit) -> dict[str, dict[str, frozenset[str]]]:
        seeds = self.run_trace_repository.load_seeds(split.name)
        sorted_db = mass_sorted_structures(split.candidate_database)
        watched = {}
        for molecule_id, smiles in split.solution.items():
            keys = {split.true_structure_keys[molecule_id]}
            connectivity_key = self.connectivity_keyer.key(smiles)
            mass = exact_mass(smiles)
            if connectivity_key is not None and mass is not None:
                sig = heavy_atom_signature(smiles)
                keys |= structures_keyed_as(
                    self.connectivity_keyer,
                    split.candidate_database,
                    {connectivity_key},
                    [mass],
                    sorted_index=sorted_db,
                    target_signatures=({sig} if sig is not None else None),
                )
            watched[molecule_id] = {
                STRUCTURE_WATCH: frozenset(keys),
                FORMULA_WATCH: frozenset({smiles_formula(smiles) or ""}),
                SEED_WATCH: frozenset(seeds.get(molecule_id, ())),
            }
        return watched

    def recorder(self, split: ValidationSplit) -> FunnelStageRecorder:
        return FunnelStageRecorder(self.watched(split), self.proposals_kept)

    def sources(self, split: ValidationSplit, recorder: FunnelStageRecorder) -> list[SourceRow]:
        library = self.reference_structures[STRUCTURE_KEY].to_numpy()
        library_rows = np.asarray(split.library_rows)
        if len(library_rows) and library_rows.max() >= len(library):
            raise ValueError(
                f"split {split.name} reads reference row {library_rows.max()}, but the tracer holds {len(library)}: "
                "give it the run's references (the training file's rows and its supplements'), not the training file's"
            )
        in_library = pd.Series(library[library_rows]).value_counts()
        rows_of: dict[str, list[int]] = {}
        for row, key in enumerate(library):
            rows_of.setdefault(key, []).append(row)
        database = split.candidate_database
        parts_of = (
            np.where(database[IN_TRAINING].to_numpy(), "training", "external")
            if IN_TRAINING in database
            else np.full(len(database), "training")
        )
        database_part = dict(zip(database[STRUCTURE_KEY], parts_of, strict=True))
        training_keys = set(rows_of)
        rows = []
        for molecule_id, smiles in split.solution.items():
            keys = recorder.watched(molecule_id)
            own_rows = set(split.molecule_rows.get(molecule_id, ()))
            count = int(sum(in_library.get(key, 0) for key in keys))
            others = [row for key in keys for row in rows_of.get(key, ()) if row not in own_rows]
            rows.append(
                SourceRow(
                    molecule_id=molecule_id,
                    source=LIBRARY_SOURCE,
                    state=SourceState.HOLDS if count else SourceState.HELD_OUT if others else SourceState.ABSENT,
                    count=count,
                )
            )
            parts = sorted({database_part[key] for key in keys if key in database_part})
            rows.append(
                SourceRow(
                    molecule_id=molecule_id,
                    source=DATABASE_SOURCE,
                    state=SourceState.HOLDS
                    if parts
                    else SourceState.HELD_OUT
                    if keys & (training_keys | self.external_structure_keys)
                    else SourceState.ABSENT,
                    part="+".join(parts),
                )
            )
            rows.append(self._pubchem_row(molecule_id, smiles, keys, split.pubchem_holds_solutions))
            rows.append(self._documented_row(molecule_id, keys, split.pubchem_holds_solutions))
        return rows

    def _pubchem_row(self, molecule_id: str, smiles: str, keys: frozenset[str], holds_solutions: bool) -> SourceRow:
        if self.pubchem_structure_repository is None:
            return SourceRow(molecule_id=molecule_id, source=PUBCHEM_SOURCE, state=SourceState.NOT_READ)
        mass = exact_mass(smiles) or 0.0
        margin = mass * PUBCHEM_TOLERANCE_PPM * 1e-6
        found = set(self.pubchem_structure_repository.structures_between(mass - margin, mass + margin)[STRUCTURE_KEY])
        state = SourceState.ABSENT
        if found & keys:
            state = SourceState.HOLDS if holds_solutions else SourceState.HELD_OUT
        return SourceRow(molecule_id=molecule_id, source=PUBCHEM_SOURCE, state=state)

    def _documented_row(self, molecule_id: str, keys: frozenset[str], holds_solutions: bool) -> SourceRow:
        if self.documented_structures is None:
            return SourceRow(molecule_id=molecule_id, source=DOCUMENTED_SOURCE, state=SourceState.NOT_READ)
        state = SourceState.ABSENT
        if any(self.documented_structures.documentation_of(key) is not None for key in keys):
            state = SourceState.HOLDS if holds_solutions else SourceState.HELD_OUT
        return SourceRow(molecule_id=molecule_id, source=DOCUMENTED_SOURCE, state=state)

    def save(
        self,
        split: ValidationSplit,
        molecules: Sequence[Molecule],
        result,
        reciprocal_ranks: Mapping[str, float],
        recorder: FunnelStageRecorder,
    ) -> None:
        """Keep the split's pools, scored answers and trace beside its scores."""
        by_id = {molecule.molecule_id: molecule for molecule in molecules}
        kept_molecules = tuple(
            KeptMolecule(
                molecule_id=molecule_id,
                true_smiles=smiles,
                true_structure_key=split.true_structure_keys[molecule_id],
                pool=tuple(result.scored_pools.get(molecule_id, ())),
                padding=tuple(result.padding.get(molecule_id, ())),
                spectra=tuple(self.spectrum_preprocessor.preprocess(s) for s in by_id[molecule_id].spectra),
                spectrum_rows=tuple(split.molecule_rows[molecule_id]),
                stored_reciprocal_rank=reciprocal_ranks.get(molecule_id),
                answer=result.scored_beside.get(molecule_id),
            )
            for molecule_id, smiles in split.solution.items()
        )
        self.kept_pool_repository.save(
            KeptPools(
                run_id=self.run_id,
                split=split.name,
                pubchem_holds_solutions=split.pubchem_holds_solutions,
                molecules=kept_molecules,
            )
        )
        if self.landed_shares is not None:
            # The judge's own pass kept them (`PipelineResult.landed`); a molecule whose pool changed after the judge
            # (or a run that kept none) has its shares made again from the spectra as the judge read them.
            kept_by_judge = getattr(result, "landed", {}) or {}
            rows, again = [], 0
            for molecule in kept_molecules:
                judged = kept_by_judge.get(molecule.molecule_id)
                if judged is not None and all(row.landed.shape[0] == len(molecule.pool) for row in judged):
                    rows += judged
                    continue
                again += 1
                rows += self.landed_shares.of(
                    molecule.molecule_id, molecule.spectra, [candidate.smiles for candidate in molecule.pool]
                )
            source = "run" if not again else f"run; {again} molecules made again"
            self.kept_pool_repository.save_landed(self.run_id, split.name, rows, source)
        self.run_trace_repository.save_trace(
            self.run_id,
            split.name,
            recorder.watches,
            recorder.proposals,
            self.sources(split, recorder),
            {
                **self.trace_fields,
                "run_id": self.run_id,
                "split": split.name,
                "molecules": len(split.solution),
                "proposals_kept": self.proposals_kept,
                "pubchem_holds_solutions": split.pubchem_holds_solutions,
                "answer_lacks": list(ANSWER_LACKS),
            },
        )
