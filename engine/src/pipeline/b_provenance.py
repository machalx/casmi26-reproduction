"""Source evidence for the actual representatives of B's emitted, scorer-distinct list."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import ValidationError

from src.candidates.datamodels import Candidate, PooledCandidate, PoolGroupName, StageContext
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.content_hash import content_sha256
from src.common.datamodels import FrozenModel
from src.evaluation.submission import FILLER_SMILES


class BSeat(FrozenModel):
    smiles: str
    scorer_key: str | None
    deposited_key: str | None = None
    source: Literal["judged", "padding", "unmatched", "filler"]
    groups: tuple[PoolGroupName, ...] = ()
    support_groups: tuple[PoolGroupName, ...] = ()
    library_score: float | None = None
    support_max_library_score: float | None = None

    @property
    def exclusively_written(self) -> bool:
        return (
            self.source == "judged"
            and self.groups == (PoolGroupName.WRITTEN,)
            and self.support_groups == (PoolGroupName.WRITTEN,)
            and (self.support_max_library_score or 0.0) <= 0.0
        )


class BRankProvenance(FrozenModel):
    molecule_id: str
    ranking_sha256: str
    available: bool
    seats: tuple[BSeat, ...] = ()

    def matches(self, ranking: Sequence[str]) -> bool:
        return (
            self.available
            and self.ranking_sha256 == content_sha256(list(ranking))
            and [seat.smiles for seat in self.seats] == list(ranking)
        )


def b_rank_provenance(
    ranking: Sequence[str], submitted: Sequence[Candidate], context: StageContext, keyer: ConnectivityKeyer
) -> BRankProvenance:
    """Keep the exact emitted row's evidence and all eligible judged sources for its scorer key.

    The scorer key can join different deposited tautomers. A padding row has no judged source of its own.
    """
    ranked_keys = {smiles: keyer.key(smiles) for smiles in ranking}
    keys = set(ranked_keys.values()) - {None}
    representatives: dict[str, Candidate] = {}
    for candidate in submitted:
        if candidate.smiles in ranked_keys and not context.masked(candidate):
            representatives.setdefault(candidate.smiles, candidate)
    support: dict[str, set[PoolGroupName]] = defaultdict(set)
    library_by_key: dict[str, float] = {}
    judged: dict[tuple[str, str], PooledCandidate] = {}
    for row in context.pool:
        groups = row.groups or {PoolGroupName.DATABASE}
        if context.masked(row) or (context.submitted_groups and not groups.intersection(context.submitted_groups)):
            continue
        key = keyer.key(row.smiles)
        if key is not None and key in keys:
            support[key].update(groups)
            if row.library_score is not None:
                library_by_key[key] = max(row.library_score, library_by_key.get(key, row.library_score))
            judged[row.structure_key, row.smiles] = row
    seats = []
    for smiles in ranking:
        key = ranked_keys[smiles]
        candidate = representatives.get(smiles)
        row = judged.get((candidate.structure_key, smiles)) if candidate is not None and candidate.in_pool else None
        source = "unmatched"
        if row is not None:
            source = "judged"
        elif candidate is not None and not candidate.in_pool:
            source = "padding"
        seats.append(
            BSeat(
                smiles=smiles,
                scorer_key=key,
                deposited_key=candidate.structure_key if candidate is not None else None,
                source=source,
                groups=tuple(sorted(row.groups or {PoolGroupName.DATABASE})) if row is not None else (),
                support_groups=tuple(sorted(support.get(key, ()))) if key is not None else (),
                library_score=row.library_score if row is not None else None,
                support_max_library_score=library_by_key.get(key),
            )
        )
    return BRankProvenance(
        molecule_id=context.evidence.molecule_id,
        ranking_sha256=content_sha256(list(ranking)),
        available=True,
        seats=tuple(seats),
    )


BRankListener = Callable[[BRankProvenance], None]


class BRankCapture:
    """Checkpoint each part's evidence before its ranking, or keep it in memory for a single process."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.rows: dict[str, BRankProvenance] = {}

    def add(self, row: BRankProvenance) -> None:
        if self.path is None:
            self.rows[row.molecule_id] = row
        else:
            with self.path.open("a", encoding="utf-8") as file:
                file.write(row.model_dump_json() + "\n")


def read_b_provenance(paths: Iterable[Path]) -> dict[str, BRankProvenance]:
    """Read the joined archive or the current run's successive worker checkpoints."""
    rows = {}
    for path in paths:
        if path.exists():
            with path.open(encoding="utf-8", errors="replace") as file:
                for line in file:
                    try:
                        row = BRankProvenance.model_validate_json(line)
                    except ValidationError:
                        continue  # A killed worker can leave one partial checkpoint line.
                    rows[row.molecule_id] = row
    return rows


def write_b_provenance(path: Path, rankings: Mapping[str, Sequence[str]], rows: Mapping[str, BRankProvenance]) -> int:
    """Bind the final archive to each emitted B order. An untraced row is unavailable for a later writer vote."""
    path.parent.mkdir(parents=True, exist_ok=True)
    captured = 0
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "provenance.jsonl"
        with temporary.open("w", encoding="utf-8") as handle:
            for molecule_id, order in rankings.items():
                digest = content_sha256(list(order))
                row = rows.get(molecule_id)
                if row is not None and not row.seats and row.available and list(order) == [FILLER_SMILES]:
                    row = row.model_copy(
                        update={
                            "ranking_sha256": digest,
                            "seats": (BSeat(smiles=FILLER_SMILES, scorer_key=None, source="filler"),),
                        }
                    )
                if row is None or not row.matches(order):
                    row = BRankProvenance(molecule_id=molecule_id, ranking_sha256=digest, available=False)
                captured += row.available
                handle.write(row.model_dump_json() + "\n")
        temporary.replace(path)
    return captured
