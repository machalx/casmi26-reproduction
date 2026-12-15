
from collections.abc import Collection, Mapping, Sequence

from src.candidates.base import BasePoolOrderer
from src.candidates.candidate_union import submitted_candidates
from src.candidates.datamodels import Candidate, PooledCandidate, PoolGroupName, World
from src.candidates.documentation_rerank import documentation_reranked
from src.candidates.documented_structures import DocumentationReader, DocumentedStructures
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.datamodels import FrozenModel
from src.evaluation.selector_reading import ReadMolecule


class DocumentationRerankSettings(FrozenModel):
    """The numbers of the documentation in rank form, as the profile block `DocumentationRerankBlock` names them:
    a candidate's number is `-rank_weight * ln(rank) + weight * documentation` over the first `depth` ranks."""

    weight: float
    rank_weight: float = 1.5
    depth: int = 25
    lock_first: bool = False
    # The table of documented structures: `pubchem`, or None for PubChemLite's.
    table: str | None = "pubchem"

    def described(self) -> str:
        return (
            f"documentation in rank form (weight {self.weight:g}, rank weight {self.rank_weight:g}, depth "
            f"{self.depth}, table {self.table or 'pubchemlite'}" + (", first locked" if self.lock_first else "") + ")"
        )


def true_structures_undocumented(world: World, pubchem_holds_solutions: bool) -> bool:
    return world == World.NOWHERE or not pubchem_holds_solutions


def undocumented_structure_keys(molecules: Sequence[ReadMolecule]) -> frozenset[str]:
    """The structure keys a split's reading treats as having no documentation: every molecule's true structure key,
    and the key of every pool candidate that is its molecule's true structure by connectivity key."""
    keys = {molecule.molecule.true_structure_key for molecule in molecules} - {""}
    for molecule in molecules:
        pool = molecule.molecule.pool
        keys.update(candidate.structure_key for candidate in pool if candidate.smiles in molecule.truth)
    return frozenset(keys)


def split_documentation_readers(
    documented_structures: DocumentedStructures,
    molecules: Sequence[ReadMolecule],
    undocumented_splits: Collection[str],
) -> dict[str, DocumentationReader]:
    """One `DocumentationReader` a split of `molecules`, as the pipeline builds one a run: with the split's true
    structures absent when the split is in `undocumented_splits`, with none otherwise."""
    readers = {}
    for split in dict.fromkeys(molecule.split for molecule in molecules):
        absent = (
            undocumented_structure_keys([molecule for molecule in molecules if molecule.split == split])
            if split in undocumented_splits
            else frozenset()
        )
        readers[split] = DocumentationReader(documented_structures, absent)
    return readers


def documented_read_molecules(
    molecules: Sequence[ReadMolecule], readers: Mapping[str, DocumentationReader]
) -> list[ReadMolecule]:

    def documented(candidate: PooledCandidate, reader: DocumentationReader) -> PooledCandidate:
        # A candidate whose number does not change is kept as it is: most are in no table, and pools are large.
        documentation = reader.documentation_of(candidate.structure_key)
        if documentation == candidate.documentation:
            return candidate
        return candidate.model_copy(update={"documentation": documentation})

    read = []
    for molecule in molecules:
        reader = readers[molecule.split]
        kept = molecule.molecule
        pool = tuple(documented(candidate, reader) for candidate in kept.pool)
        answer = documented(kept.answer, reader) if kept.answer is not None else None
        read.append(molecule.model_copy(update={"molecule": kept.model_copy(update={"pool": pool, "answer": answer})}))
    return read


class DocumentationRerankedOrderer(BasePoolOrderer):
    """One read molecule's order with the documentation in rank form after it. It wraps the order the reading
    would score (the selector of the molecule's fold) and is made a molecule at a time, because the rank skips that
    molecule's masked copies."""

    def __init__(
        self,
        orderer: BasePoolOrderer,
        documentation_reader: DocumentationReader,
        connectivity_keyer: ConnectivityKeyer,
        molecule: ReadMolecule,
        submitted_groups: Sequence[PoolGroupName] | None,
        settings: DocumentationRerankSettings,
    ):
        self.orderer = orderer
        self.documentation_reader = documentation_reader
        self.connectivity_keyer = connectivity_keyer
        self.molecule = molecule
        self.submitted_groups = submitted_groups
        self.settings = settings

    def ordered(self, pool: Sequence[PooledCandidate]) -> list[Candidate]:
        ordered_pool = self.orderer.ordered(pool)
        reachable = {id(candidate) for candidate in submitted_candidates(ordered_pool, pool, self.submitted_groups)}
        molecule = self.molecule

        def masked(candidate: Candidate) -> bool:
            # As `PoolFunnel.true_rank` drops a class 3 split's PubChem, documented and catalog copies of a true key.
            return bool(
                molecule.absent
                and (candidate.structure_key, candidate.smiles) in molecule.masked
                and self.connectivity_keyer.key(candidate.smiles) in molecule.absent
            )

        def ranking_key(candidate: Candidate) -> str | None:
            if id(candidate) not in reachable or masked(candidate):
                return None
            return self.connectivity_keyer.key(candidate.smiles)

        return documentation_reranked(
            ordered_pool,
            lambda candidate: self.documentation_reader.documentation_of(candidate.structure_key),
            weight=self.settings.weight,
            rank_weight=self.settings.rank_weight,
            depth=self.settings.depth,
            lock_first=self.settings.lock_first,
            ranking_key=ranking_key,
        )
