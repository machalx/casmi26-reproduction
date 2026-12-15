
from abc import ABC, abstractmethod
from collections.abc import Sequence

# What a stage's identities are watched for: the true structure's key, its formula, or the keys of its seeds.
STRUCTURE_WATCH, FORMULA_WATCH, SEED_WATCH = "structure", "formula", "seed"


# the separation score's order of the matched window and its list, the window's documented structures by their
# documentation and their list. The group is the lists' union, so a structure missing from one list may be on
# another: nothing is lost at such a stage, and `lost_at` never names one.
CHOOSER_LIST, SEPARATION_ORDER, SEPARATION_LIST = "chooser-list", "separation", "separation-list"
DOCUMENTATION_ORDER, DOCUMENTATION_LIST = "documentation", "documentation-list"

ROUND_TRIP_ORDER, ROUND_TRIP_LIST = "round-trip", "round-trip-list"
# The lists, in the order a report counts them: the chooser's first.
GROUP_LISTS = (CHOOSER_LIST, SEPARATION_LIST, DOCUMENTATION_LIST, ROUND_TRIP_LIST)
LIST_STAGES = frozenset(
    {
        CHOOSER_LIST,
        SEPARATION_ORDER,
        SEPARATION_LIST,
        DOCUMENTATION_ORDER,
        DOCUMENTATION_LIST,
        ROUND_TRIP_ORDER,
        ROUND_TRIP_LIST,
    }
)

# runs"): each writer's own list, what it alone would have selected, reported beside the group's `selected` as
# `writer-list:RELEASE`. The group pools them, so nothing is lost at such a stage either.
WRITER_LIST_PREFIX = "writer-list:"


def is_list_stage(stage: str) -> bool:
    """Whether `stage` is one of the lists a group is the union of, where nothing is lost."""
    return stage in LIST_STAGES or stage.startswith(WRITER_LIST_PREFIX)


class BaseStageRecorder(ABC):

    # False for a recorder that keeps nothing: a caller then skips building what it would report.
    recording: bool = True

    @abstractmethod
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
        """The list `stage` leaves for the molecule, best first when it has an order (then with `scores`)."""

    @abstractmethod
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
        """For a list too long to hand over (a search of millions): its size and the watched identity's place."""

    @abstractmethod
    def watched(self, molecule_id: str, watch: str = STRUCTURE_WATCH) -> frozenset[str]:
        """The identities watched for the molecule. Read only to compute what `record_place` reports."""


class NullStageRecorder(BaseStageRecorder):
    """Keeps nothing: the default of every run."""

    recording = False

    def record(self, molecule_id, group, stage, identities, scores=None, smiles=None, watch=STRUCTURE_WATCH) -> None:
        return None

    def record_place(self, molecule_id, group, stage, size, place, score=None, watch=STRUCTURE_WATCH) -> None:
        return None

    def watched(self, molecule_id: str, watch: str = STRUCTURE_WATCH) -> frozenset[str]:
        return frozenset()


class GroupStageRecorder:
    """A recorder bound to one pool group, so that a generator reports `record(molecule_id, stage, ...)` without
    knowing its group's name."""

    def __init__(self, stage_recorder: BaseStageRecorder, group: str):
        self.stage_recorder = stage_recorder
        self.group = group

    @property
    def recording(self) -> bool:
        return self.stage_recorder.recording

    def record(
        self,
        molecule_id: str,
        stage: str,
        identities: Sequence[str],
        scores: Sequence[float] | None = None,
        smiles: Sequence[str] | None = None,
        watch: str = STRUCTURE_WATCH,
    ) -> None:
        self.stage_recorder.record(molecule_id, self.group, stage, identities, scores, smiles, watch)

    def record_place(
        self,
        molecule_id: str,
        stage: str,
        size: int,
        place: int | None,
        score: float | None = None,
        watch: str = STRUCTURE_WATCH,
    ) -> None:
        self.stage_recorder.record_place(molecule_id, self.group, stage, size, place, score, watch)

    def watched(self, molecule_id: str, watch: str = STRUCTURE_WATCH) -> frozenset[str]:
        return self.stage_recorder.watched(molecule_id, watch)


# The recorder of a generator made without one.
NULL_GROUP_RECORDER = GroupStageRecorder(NullStageRecorder(), "")
