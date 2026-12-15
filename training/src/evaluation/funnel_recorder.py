
from collections.abc import Mapping, Sequence

from src.candidates.stage_recorder import STRUCTURE_WATCH, BaseStageRecorder
from src.common.datamodels import FrozenModel


class StageWatch(FrozenModel):
    """What one report said about the watched identities: the list's size, whether it is ordered, and the place,
    identity and score of the best-placed watched identity (None when none is there)."""

    molecule_id: str
    group: str
    stage: str
    # The order stages were first reported in, over the run.
    sequence: int
    watch: str
    ordered: bool
    size: int
    place: int | None
    identity: str | None
    score: float | None


# One row of a group's wider list, an ordered stage's first rows: molecule id, group, stage, place, identity, SMILES (at
# an identity's first row of the stage, None after) and score. Plain tuples: a run keeps millions.
PROPOSAL_COLUMNS = ("molecule_id", "group", "stage", "place", "identity", "smiles", "score")
StageProposal = tuple[str, str, str, int, str, str | None, float]


class FunnelStageRecorder(BaseStageRecorder):
    """Keeps a stage watch for every report, and with `proposals_kept` the first rows of each ordered stage."""

    recording = True

    def __init__(self, watched: Mapping[str, Mapping[str, frozenset[str]]], proposals_kept: int = 0):
        self._watched = watched
        self.proposals_kept = proposals_kept
        self.watches: list[StageWatch] = []
        self.proposals: list[StageProposal] = []
        self._sequence: dict[tuple[str, str], int] = {}

    def watched(self, molecule_id: str, watch: str = STRUCTURE_WATCH) -> frozenset[str]:
        return self._watched.get(molecule_id, {}).get(watch, frozenset())

    def record(
        self,
        molecule_id: str,
        group: str,
        stage: str,
        identities: Sequence[str],
        scores: Sequence[float] | None = None,
        smiles: Sequence[str] | None = None,
        watch: str = STRUCTURE_WATCH,
    ) -> None:
        wanted = self.watched(molecule_id, watch)
        place = next((position for position, identity in enumerate(identities) if identity in wanted), None)
        self.watches.append(
            StageWatch(
                molecule_id=molecule_id,
                group=group,
                stage=stage,
                sequence=self._sequence_of(group, stage),
                watch=watch,
                ordered=scores is not None,
                size=len(identities),
                place=place,
                identity=None if place is None else identities[place],
                score=None if place is None or scores is None else float(scores[place]),
            )
        )
        if scores is None or not self.proposals_kept:
            return
        seen: set[str] = set()
        for position, identity in enumerate(identities[: self.proposals_kept]):
            first = identity not in seen
            seen.add(identity)
            self.proposals.append(
                (
                    molecule_id,
                    group,
                    stage,
                    position,
                    identity,
                    smiles[position] if smiles is not None and first else None,
                    float(scores[position]),
                )
            )

    def record_place(
        self,
        molecule_id: str,
        group: str,
        stage: str,
        size: int,
        place: int | None,
        score: float | None = None,
        watch: str = STRUCTURE_WATCH,
    ) -> None:
        self.watches.append(
            StageWatch(
                molecule_id=molecule_id,
                group=group,
                stage=stage,
                sequence=self._sequence_of(group, stage),
                watch=watch,
                ordered=True,
                size=size,
                place=place,
                identity=None,
                score=score,
            )
        )

    def _sequence_of(self, group: str, stage: str) -> int:
        return self._sequence.setdefault((group, stage), len(self._sequence))
