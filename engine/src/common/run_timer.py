
import math
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from enum import StrEnum
from pathlib import Path
from statistics import stdev
from time import perf_counter

from pydantic import Field

from src.common.datamodels import FrozenModel

# The hidden test's molecules, about (the competition's Data tab), and the hours a submission's notebook may run.
HIDDEN_TEST_MOLECULES = 400
RUN_LIMIT_HOURS = 9

# 10: five reruns from S30 to S35 took 1.55 to 1.72 times it; the largest is kept). Read again at every scored
# submission, from the submission log's `scored_seen_utc`, and corrected here and in the spec.
RERUN_FACTOR = 1.7

# 900 s once and 40 s a molecule.
RUN_BUDGET_HOURS = 8
# Over this share of a molecule's seconds in no stage, the table says that a stage is not timed.
UNTIMED_SHARE = 0.02
PART = ":"
NO_STAGE = "no stage"


class StageScope(StrEnum):
    ONCE = "once"
    MOLECULE = "molecule"


class StageTime(FrozenModel):
    """One timed stage of a run: how often it ran and its seconds; for a molecule's stage, the slowest molecule's."""

    name: str
    scope: StageScope
    calls: int
    seconds: float
    slowest_seconds: float | None = None
    slowest_molecule: str | None = None


class RunTimes(FrozenModel):
    """What a run timer kept: every timed stage in the order it first ran, each molecule's wall seconds, the seconds
    no stage claimed (once and in molecules), the run's wall seconds and the notes for the table's head."""

    stages: tuple[StageTime, ...] = ()
    wall_seconds: float = 0.0
    molecule_seconds: dict[str, float] = Field(default_factory=dict)
    once_unclaimed_seconds: float = 0.0
    molecule_unclaimed_seconds: float = 0.0
    notes: dict[str, str | int | float] = Field(default_factory=dict)
    # Kaggle's rerun for 400 molecules at this run's rate, in hours (`projected_rerun_seconds`), as the file keeps it.
    projected_rerun_hours: float = 0.0

    # wall seconds they spent ranking: in each round of parts, the part that ranked longest. None for one process,
    # whose molecules' seconds follow one another.
    parts: int = Field(default=1, ge=1)
    ranking_wall_seconds: float | None = None

    @property
    def molecules(self) -> int:
        return len(self.molecule_seconds)

    @property
    def once_seconds(self) -> float:
        """The run's wall seconds outside every molecule: with parts, outside the parts' ranking."""
        ranking = self.ranking_wall_seconds
        return self.wall_seconds - (sum(self.molecule_seconds.values()) if ranking is None else ranking)

    @property
    def mean_molecule_seconds(self) -> float:
        """A molecule's own seconds, in the mean: with parts, as its part took it beside the others."""
        return sum(self.molecule_seconds.values()) / self.molecules if self.molecules else 0.0

    @property
    def wall_molecule_seconds(self) -> float:
        """The wall seconds a molecule adds to the run: its own seconds shared by the parts that run at once.

        Example: two parts at 42 s a molecule each rank two molecules every 42 s, 21 s a molecule of wall time."""
        return self.mean_molecule_seconds / self.parts

    @property
    def mean_standard_error(self) -> float | None:
        """The standard error of the mean seconds a molecule; None under two molecules."""
        if self.molecules < 2:
            return None
        return stdev(self.molecule_seconds.values()) / math.sqrt(self.molecules)

    def projected_seconds(self, molecules: int = HIDDEN_TEST_MOLECULES) -> float:
        """The seconds once plus the wall seconds a molecule times `molecules`."""
        return self.once_seconds + self.wall_molecule_seconds * molecules

    def projected_rerun_seconds(self, molecules: int = HIDDEN_TEST_MOLECULES) -> float:
        """Kaggle's rerun for the score: the arithmetic for `molecules` times `RERUN_FACTOR`."""
        return self.projected_seconds(molecules) * RERUN_FACTOR


class RunTimer:
    """Keeps the seconds of each timed stage of a run. Built once by a CLI and handed to what it times; a class given
    none has `NO_TIMER`, which runs each block and keeps nothing.

    `clock` gives seconds; `settle` (`torch.cuda.synchronize` on a GPU) is called at the start and the end of a
    stage marked `on_gpu`, so that the card's queued work is counted in the stage that queued it. Nothing it does can
    fail a run: a part opened outside any stage is kept under its own name."""

    def __init__(
        self,
        clock: Callable[[], float] = perf_counter,
        settle: Callable[[], None] | None = None,
        keeps: bool = True,
    ):
        self.clock = clock
        self.settle = settle
        self.keeps = keeps
        self.restart()

    def restart(self) -> None:
        """Forget every stage kept, and count the run's wall seconds from now: what `retrieve validate` does between
        two splits, so that each split has its own table."""
        self._started = self.clock()
        self._open: list[str] = []
        self._molecule: str | None = None
        self._claimed = 0.0
        self._seconds: dict[str, float] = {}
        self._calls: Counter[str] = Counter()
        self._scopes: dict[str, StageScope] = {}
        self._by_molecule: dict[str, Counter[str]] = {}
        self._molecule_seconds: Counter[str] = Counter()
        self._once_claimed = 0.0
        self._molecule_unclaimed = 0.0
        self._notes: dict[str, str | int | float] = {}

    def stage(self, name: str, on_gpu: bool = False) -> AbstractContextManager[None]:
        """Times the block it wraps as the stage `name` (a part of the innermost open stage when it starts with a
        colon). Stages may nest."""
        if not self.keeps:
            return nullcontext()
        return self._timed(name, on_gpu)

    def add(self, name: str, seconds: float) -> None:
        """Seconds a part measured itself, as if a stage `name` had run them here."""
        if self.keeps:
            self._count(self._full_name(name), seconds, claims=self._claims(name))

    def molecule(self, molecule_id: str) -> AbstractContextManager[None]:
        """Times the block it wraps as one molecule's: the stages inside it are a molecule's stages."""
        if not self.keeps:
            return nullcontext()
        return self._timed_molecule(molecule_id)

    def note(self, name: str, value: str | int | float) -> None:
        """A fact for the table's head: the cores, the GPUs, the peak memory."""
        if self.keeps:
            self._notes[name] = value

    def stages_by_molecule(self) -> dict[str, dict[str, float]]:
        """A snapshot of each ranked molecule's seconds by timed stage."""
        return {stage: dict(molecules) for stage, molecules in self._by_molecule.items()}

    def times(self) -> RunTimes:
        """What was kept so far, with the run's wall seconds until now."""
        stages = []
        for name, seconds in self._seconds.items():
            scope = self._scopes[name]
            slowest_seconds = slowest_molecule = None
            if scope == StageScope.MOLECULE:
                slowest_molecule, slowest_seconds = max(self._by_molecule[name].items(), key=lambda item: item[1])
            stages.append(
                StageTime(
                    name=name,
                    scope=scope,
                    calls=self._calls[name],
                    seconds=seconds,
                    slowest_seconds=slowest_seconds,
                    slowest_molecule=slowest_molecule,
                )
            )
        wall_seconds = self.clock() - self._started
        molecule_seconds = dict(self._molecule_seconds)
        times = RunTimes(
            stages=tuple(stages),
            wall_seconds=wall_seconds,
            molecule_seconds=molecule_seconds,
            once_unclaimed_seconds=wall_seconds - sum(molecule_seconds.values()) - self._once_claimed,
            molecule_unclaimed_seconds=self._molecule_unclaimed,
            notes=dict(self._notes),
        )
        return times.model_copy(update={"projected_rerun_hours": times.projected_rerun_seconds() / 3600})

    @contextmanager
    def _timed(self, name: str, on_gpu: bool) -> Iterator[None]:
        full_name, claims = self._full_name(name), self._claims(name)
        self._open.append(full_name)
        if on_gpu and self.settle is not None:
            self.settle()
        started = self.clock()
        try:
            yield
        finally:
            if on_gpu and self.settle is not None:
                self.settle()
            seconds = self.clock() - started
            self._open.pop()
            self._count(full_name, seconds, claims)

    @contextmanager
    def _timed_molecule(self, molecule_id: str) -> Iterator[None]:
        if self._molecule is not None:
            raise ValueError(f"molecule {molecule_id} timed inside molecule {self._molecule}")
        self._molecule, self._claimed = molecule_id, 0.0
        started = self.clock()
        try:
            yield
        finally:
            seconds = self.clock() - started
            self._molecule_seconds[molecule_id] += seconds
            self._molecule_unclaimed += seconds - self._claimed
            self._molecule = None

    def _claims(self, name: str) -> bool:
        """Whether a stage of `name` opened now claims its seconds: a whole stage, at the top level."""
        return not self._open and PART not in name

    def _full_name(self, name: str) -> str:
        """`name`, or for a part given as `:network` the innermost open stage's name before it."""
        if not name.startswith(PART):
            return name
        if not self._open:
            return name.removeprefix(PART)
        return self._open[-1].split(PART)[0] + name

    def _count(self, name: str, seconds: float, claims: bool) -> None:
        if name not in self._seconds:
            self._seconds[name] = 0.0
            self._scopes[name] = StageScope.MOLECULE if self._molecule is not None else StageScope.ONCE
        self._seconds[name] += seconds
        self._calls[name] += 1
        if self._molecule is not None:
            self._by_molecule.setdefault(name, Counter())[self._molecule] += seconds
            if claims:
                self._claimed += seconds
        elif claims:
            self._once_claimed += seconds


# What a class times with when it is given no timer: it runs each block and keeps nothing.
NO_TIMER = RunTimer(keeps=False)


def time_table(times: RunTimes, molecules: int = HIDDEN_TEST_MOLECULES, projection: bool = True) -> str:
    wall = times.wall_seconds
    notes = "".join(f"; {name} {_note(value)}" for name, value in times.notes.items())
    at_once = f" by {times.parts} parts at once" if times.parts > 1 else ""
    lines = [f"Where the time went: {times.molecules} molecules{at_once} in {wall:,.1f} s{notes}"]
    parts_wall = wall * times.parts
    once = [stage for stage in times.stages if stage.scope == StageScope.ONCE]
    if once:
        lines.append(f"{'Once':<40}{'seconds':>10}{'share of the run':>20}")
        for stage in _with_parts_under(once):
            lines.append(f"{_label(stage.name):<40}{stage.seconds:>10.1f}{_share(stage.seconds, wall):>20}")
        unclaimed_once = times.once_unclaimed_seconds
        lines.append(f"{'  ' + NO_STAGE:<40}{unclaimed_once:>10.1f}{_share(unclaimed_once, wall):>20}")
    count = times.molecules
    if count:
        lines.append(f"{'A molecule':<40}{'mean s':>10}{'slowest (molecule)':>30}{'share of the run':>20}")
        for stage in _with_parts_under([stage for stage in times.stages if stage.scope == StageScope.MOLECULE]):
            slowest = f"{stage.slowest_seconds:.2f} ({stage.slowest_molecule})"
            share = _share(stage.seconds, parts_wall)
            lines.append(f"{_label(stage.name):<40}{stage.seconds / count:>10.2f}{slowest:>30}{share:>20}")
        unclaimed = times.molecule_unclaimed_seconds
        lines.append(f"{'  ' + NO_STAGE:<40}{unclaimed / count:>10.2f}{'':>30}{_share(unclaimed, parts_wall):>20}")
        in_molecules = sum(times.molecule_seconds.values())
        if in_molecules > 0 and unclaimed / in_molecules > UNTIMED_SHARE:
            lines.append(
                f"A stage is not timed: {unclaimed / in_molecules:.1%} of a molecule's seconds are in no stage "
                f"(over {UNTIMED_SHARE:.0%})."
            )
        if projection:
            lines.append(_projection(times, molecules))
    return "\n".join(lines)


def _projection(times: RunTimes, molecules: int) -> str:
    """The line that projects the run for `molecules`, in wall seconds: with parts, a molecule's seconds shared by
    the parts. `submit check` reads its "N s once and M s a molecule" and its "Kaggle's rerun about H h"."""
    error = times.mean_standard_error
    hours = times.projected_seconds(molecules) / 3600
    rerun_hours = times.projected_rerun_seconds(molecules) / 3600
    over = rerun_hours > RUN_BUDGET_HOURS
    parts = times.parts
    error_text = f", standard error {error / parts:.1f}" if error is not None else ""
    if parts > 1:
        rate = (
            f"{times.wall_molecule_seconds:.1f} s a molecule of wall time{error_text}: "
            f"{times.mean_molecule_seconds:.1f} s a molecule in each of {parts} parts at once"
        )
    else:
        rate = f"{times.mean_molecule_seconds:.1f} s a molecule{error_text}"
    return (
        ("OVER THE BUDGET: " if over else "")
        + f"At this rate {molecules} molecules take {hours:.1f} h of arithmetic ({times.once_seconds:,.0f} s once "
        f"and {rate}), and Kaggle's rerun about {rerun_hours:.1f} h (x {RERUN_FACTOR}) of the {RUN_BUDGET_HOURS} h "
        f"budget ({RUN_LIMIT_HOURS} h allowed)."
    )


def joined_run_times(
    rounds: Sequence[Sequence[RunTimes]], wall_seconds: float, notes: Mapping[str, str | int | float]
) -> RunTimes:
    parts = [part for round_parts in rounds for part in round_parts]
    seconds: dict[str, float] = {}
    scopes: dict[str, StageScope] = {}
    calls: Counter[str] = Counter()
    slowest: dict[str, tuple[float, str | None]] = {}
    for round_parts in rounds:
        once_this_round: dict[str, float] = {}
        for part in round_parts:
            for stage in part.stages:
                scopes.setdefault(stage.name, stage.scope)
                seconds.setdefault(stage.name, 0.0)
                calls[stage.name] += stage.calls
                if stage.scope == StageScope.ONCE:
                    once_this_round[stage.name] = max(once_this_round.get(stage.name, 0.0), stage.seconds)
                    continue
                seconds[stage.name] += stage.seconds
                if stage.slowest_seconds is not None and stage.slowest_seconds > slowest.get(stage.name, (-1.0,))[0]:
                    slowest[stage.name] = (stage.slowest_seconds, stage.slowest_molecule)
        for name, value in once_this_round.items():
            seconds[name] += value
    stages = tuple(
        StageTime(
            name=name,
            scope=scopes[name],
            calls=calls[name],
            seconds=value,
            slowest_seconds=slowest[name][0] if name in slowest else None,
            slowest_molecule=slowest[name][1] if name in slowest else None,
        )
        for name, value in seconds.items()
    )
    molecule_seconds = {molecule_id: value for part in parts for molecule_id, value in part.molecule_seconds.items()}
    ranking_wall = sum(
        max((sum(part.molecule_seconds.values()) for part in round_parts), default=0.0) for round_parts in rounds
    )
    claimed_once = sum(stage.seconds for stage in stages if stage.scope == StageScope.ONCE and PART not in stage.name)
    joined = RunTimes(
        stages=stages,
        wall_seconds=wall_seconds,
        molecule_seconds=molecule_seconds,
        # Each stage once is its slowest part's, so their sum may pass any one part's set-up: then none is unclaimed.
        once_unclaimed_seconds=max(0.0, wall_seconds - ranking_wall - claimed_once),
        molecule_unclaimed_seconds=sum(part.molecule_unclaimed_seconds for part in parts),
        notes=_with_part_notes(notes, _joined_notes([part.notes for part in parts])),
        parts=max((len(round_parts) for round_parts in rounds), default=1),
        ranking_wall_seconds=ranking_wall,
    )
    return joined.model_copy(update={"projected_rerun_hours": joined.projected_rerun_seconds() / 3600})


def _with_part_notes(
    notes: Mapping[str, str | int | float], part_notes: Mapping[str, str | int | float]
) -> dict[str, str | int | float]:
    joined = dict(notes)
    for name, value in part_notes.items():
        joined[f"{name} of each part" if name in notes else name] = value
    return joined


def _joined_notes(notes: Sequence[Mapping[str, str | int | float]]) -> dict[str, str | int | float]:
    joined: dict[str, str | int | float] = {}
    for name in dict.fromkeys(name for part_notes in notes for name in part_notes):
        values = [part_notes[name] for part_notes in notes if name in part_notes]
        joined[name] = values[0] if len(set(values)) == 1 else " / ".join(_note(value) for value in values)
    return joined


def write_run_times(times: RunTimes, path: Path) -> None:
    """The times as a JSON file beside the run's output (`submission.times.json`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(times.model_dump_json(indent=1) + "\n", encoding="utf-8")


def _with_parts_under(stages: list[StageTime]) -> list[StageTime]:
    """`stages` in the order they first ran, each stage's parts right after it."""
    names = {stage.name for stage in stages}
    parts: dict[str, list[StageTime]] = {}
    ordered: list[StageTime] = []
    for stage in stages:
        owner = stage.name.split(PART)[0]
        if PART in stage.name and owner in names:
            parts.setdefault(owner, []).append(stage)
    for stage in stages:
        owner = stage.name.split(PART)[0]
        if PART in stage.name and owner in names:
            continue
        ordered.append(stage)
        ordered.extend(parts.get(stage.name, []))
    return ordered


def _label(name: str) -> str:
    """A stage's name in the table: a part indented under its stage, as `:network`."""
    return f"    {PART}{name.split(PART, 1)[1]}" if PART in name else f"  {name}"


def _share(seconds: float, wall: float) -> str:
    return f"{seconds / wall:.1%}" if wall > 0 else "-"


def _note(value: str | int | float) -> str:
    return f"{value:.1f}" if isinstance(value, float) else str(value)
