
from pydantic import Field

from src.common.datamodels import FrozenModel
from src.common.run_timer import RunTimes


class PartMachine(FrozenModel):
    """What the parts of a run share: the cores this process may use, the GPUs it may give out (the values of
    `CUDA_VISIBLE_DEVICES`, none on a machine without one) and its Morgan workers (`CASMI_MORGAN_WORKERS`).

    Example: Kaggle's notebook has cores 0 to 3, GPUs "0" and "1", and 3 Morgan workers."""

    cores: tuple[int, ...]
    devices: tuple[str, ...] = ()
    morgan_workers: int = Field(default=1, ge=1)


class PartPlan(FrozenModel):
    """One process of a run: its name (`round1-part2`), the label its log lines carry (`2/2`), the molecules it
    ranks in its order, the GPU it sees (None: the parent's own `CUDA_VISIBLE_DEVICES`), the cores it may use (none:
    the parent's) and its Morgan workers."""

    name: str
    label: str
    molecule_ids: tuple[str, ...]
    device: str | None = None
    cores: tuple[int, ...] = ()
    morgan_workers: int = Field(default=1, ge=1)


class PartOutcome(FrozenModel):
    """How one part ended: its exit code, the molecules it ranked and the times it wrote (None when it failed)."""

    plan: PartPlan
    exit_code: int
    ranked: int
    times: RunTimes | None = None

    @property
    def failed(self) -> bool:
        return self.exit_code != 0 or self.ranked < len(self.plan.molecule_ids)


class PartedRun(FrozenModel):
    """What the parts ranked: the rankings in the test's order, the molecules no part ranked, each round's parts and
    the run's wall seconds from the first part's start to the last part's end."""

    rankings: dict[str, list[str]]
    arm_rankings: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    unranked: tuple[str, ...]
    rounds: tuple[tuple[PartOutcome, ...], ...]
    wall_seconds: float

    @property
    def failed_parts(self) -> list[PartOutcome]:
        return [outcome for round_outcomes in self.rounds for outcome in round_outcomes if outcome.failed]
