
from collections.abc import Callable, Sequence

from src.candidates.base import BasePoolOrderer
from src.candidates.datamodels import (
    Candidate,
    PooledCandidate,
    PoolGroupName,
    PubchemLeader,
    PubchemLeaderGateConfig,
)
from src.candidates.documented_structures import DocumentationReader
from src.candidates.pubchem_leader_gate import leader_first, pubchem_leader
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.datamodels import FrozenModel
from src.evaluation.selector_reading import ReadMolecule, reciprocal_rank


class PubchemGateSettings(PubchemLeaderGateConfig):
    """The gate's numbers as `selector validate`'s options give them, as the profile block names them."""

    # The table of documented structures: `pubchem`, or None for PubChemLite's.
    table: str | None = "pubchem"

    def described(self) -> str:
        library = f"library under {self.library_ceiling:g}" if self.library_ceiling is not None else "no library cap"
        return (
            f"PubChem's leader first ({self.fit.value}, S = z + {self.documentation_weight:g} x documentation > "
            f"{self.threshold:g}, documentation >= {self.documentation_minimum:g}, {library}, table "
            f"{self.table or 'pubchemlite'})"
        )

    def fit_alone(self) -> "PubchemGateSettings":
        """The same gate without the documentation: the leader by its standardised fit alone, no documentation
        asked of it."""
        return self.model_copy(update={"documentation_weight": 0.0, "documentation_minimum": 0.0})


class PubchemGatedOrderer(BasePoolOrderer):
    """A read molecule's order with a given candidate moved first: the gate's leader when it fires, or, for the
    table, the leader whatever the gate says. None leaves the order as it is."""

    def __init__(self, orderer: BasePoolOrderer, leader: PooledCandidate | None):
        self.orderer = orderer
        self.leader = leader

    def ordered(self, pool: Sequence[PooledCandidate]) -> list[Candidate]:
        return leader_first(self.orderer.ordered(pool), self.leader)


def read_molecule_live(
    molecule: ReadMolecule,
    connectivity_keyer: ConnectivityKeyer,
    submitted_groups: Sequence[PoolGroupName] | None,
) -> Callable[[PooledCandidate], bool]:
    """Whether a candidate of `molecule`'s pool can reach the ranking: inside `submitted_groups` (the database's for
    a candidate of no group) and not a masked copy of an absent true structure."""
    submitted = set(submitted_groups) if submitted_groups is not None else None

    def live(candidate: PooledCandidate) -> bool:
        if submitted is not None and not ((candidate.groups or {PoolGroupName.DATABASE}) & submitted):
            return False
        return not (
            molecule.absent
            and (candidate.structure_key, candidate.smiles) in molecule.masked
            and connectivity_keyer.key(candidate.smiles) in molecule.absent
        )

    return live


def read_molecule_leaders(
    molecules: Sequence[ReadMolecule],
    readers: dict[str, DocumentationReader],
    connectivity_keyer: ConnectivityKeyer,
    submitted_groups: Sequence[PoolGroupName] | None,
    config: PubchemLeaderGateConfig,
) -> list[PubchemLeader | None]:
    """Each molecule's PubChem leader under `config`, its documentation read by its split's reader."""
    leaders = []
    for molecule in molecules:
        reader = readers[molecule.split]
        leaders.append(
            pubchem_leader(
                molecule.molecule.pool,
                lambda candidate, reader=reader: reader.documentation_of(candidate.structure_key),
                config,
                read_molecule_live(molecule, connectivity_keyer, submitted_groups),
            )
        )
    return leaders


def firing_candidate(leader: PubchemLeader | None) -> PooledCandidate | None:
    """The candidate the gate moves first: the leader when the gate fires, else none."""
    return leader.candidate if leader is not None and leader.fires else None


class GateCount(FrozenModel):
    """How often the gate fires on a split and how often its leader is the true structure."""

    split: str
    molecules: int
    with_leader: int
    fires: int
    right: int
    # Of the molecules it fires for, those whose reciprocal rank it raises and those it lowers.
    up: int
    down: int


def gate_counts(
    molecules: Sequence[ReadMolecule],
    leaders: Sequence[PubchemLeader | None],
    gated_ranks: Sequence[int | None],
    selector_ranks: Sequence[int | None],
) -> list[GateCount]:
    """A `GateCount` a split, in the molecules' order of splits. Right: the leader is one of the molecule's true
    SMILES (by connectivity key)."""
    counts = []
    for split in dict.fromkeys(molecule.split for molecule in molecules):
        positions = [i for i, molecule in enumerate(molecules) if molecule.split == split]
        fired = [i for i in positions if leaders[i] is not None and leaders[i].fires]
        changes = [reciprocal_rank(gated_ranks[i]) - reciprocal_rank(selector_ranks[i]) for i in fired]
        counts.append(
            GateCount(
                split=split,
                molecules=len(positions),
                with_leader=sum(leaders[i] is not None for i in positions),
                fires=len(fired),
                right=sum(leaders[i].candidate.smiles in molecules[i].truth for i in fired),
                up=sum(change > 1e-12 for change in changes),
                down=sum(change < -1e-12 for change in changes),
            )
        )
    return counts


def gate_table_rows(
    seed: int,
    molecules: Sequence[ReadMolecule],
    leaders: Sequence[PubchemLeader | None],
    fit_leaders: Sequence[PubchemLeader | None],
    selector_ranks: Sequence[int | None],
    leader_first_ranks: Sequence[int | None],
    fit_leader_first_ranks: Sequence[int | None],
) -> list[dict]:
    """One row a molecule of a seed for the table (`--pubchem-gate-table`): the three ranks and each leader's
    numbers (empty when the molecule's group has no leader)."""

    def numbers(prefix: str, leader: PubchemLeader | None, truth: frozenset[str]) -> dict:
        if leader is None:
            return {
                f"{prefix}_score": None,
                f"{prefix}_z": None,
                f"{prefix}_documentation": None,
                f"{prefix}_true": None,
            }
        return {
            f"{prefix}_score": leader.score,
            f"{prefix}_z": leader.fit_z,
            f"{prefix}_documentation": leader.documentation,
            f"{prefix}_true": leader.candidate.smiles in truth,
        }

    rows = []
    for i, molecule in enumerate(molecules):
        leader, fit_leader = leaders[i], fit_leaders[i]
        known = leader or fit_leader
        rows.append(
            {
                "seed": seed,
                "split": molecule.split,
                "molecule_id": molecule.molecule_id,
                "selector_rank": selector_ranks[i],
                "leader_first_rank": leader_first_ranks[i],
                "fit_leader_first_rank": fit_leader_first_ranks[i],
                "best_library": known.best_library if known is not None else None,
                "group_size": known.group_size if known is not None else 0,
                **numbers("leader", leader, molecule.truth),
                **numbers("fit_leader", fit_leader, molecule.truth),
            }
        )
    return rows
