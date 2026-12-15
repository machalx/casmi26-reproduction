
import logging
import time
from collections.abc import Callable, Sequence

from src.pipeline.parts.base import BasePartLauncher
from src.pipeline.parts.datamodels import PartedRun, PartMachine, PartOutcome, PartPlan
from src.pipeline.repository.part_repository import PartRanking, PartRepository, part_name

logger = logging.getLogger(__name__)

# The label of the second round's one process in the log.
RETRY_LABEL = "again"
# Minimum wall-clock budget (0.1 h) given to a round-2 retry when round 1 fails just before the limit.
MIN_RETRY_WALL_SECONDS = 0.1 * 3600.0


def dealt(molecule_ids: Sequence[str], parts: int) -> list[list[str]]:
    """`molecule_ids` dealt into `parts` lists, molecule i to list i modulo `parts`; empty lists dropped.

    Example: m1..m5 in 2 parts: [m1, m3, m5] and [m2, m4]."""
    if parts < 1:
        raise ValueError(f"the parts are at least 1, not {parts}")
    return [list(molecule_ids[part::parts]) for part in range(parts) if molecule_ids[part::parts]]


def core_shares(cores: Sequence[int], parts: int) -> list[tuple[int, ...]]:
    """`cores` divided into `parts` runs of neighbours, as even as can be; with fewer cores than parts, every part
    shares them all.

    Example: cores 0..3 in 2 parts: (0, 1) and (2, 3)."""
    ordered = sorted(cores)
    if len(ordered) < parts:
        return [tuple(ordered)] * parts
    return [tuple(ordered[part * len(ordered) // parts : (part + 1) * len(ordered) // parts]) for part in range(parts)]


class PartedPrediction:
    """Deals the test's molecules to parts, runs them at once through `part_launcher`, ranks again alone what a
    failed part left, and joins what every part ranked, its files kept by `part_repository`."""

    def __init__(
        self,
        part_launcher: BasePartLauncher,
        part_repository: PartRepository,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.part_launcher = part_launcher
        self.part_repository = part_repository
        self.clock = clock

    def run(
        self,
        molecule_ids: Sequence[str],
        parts: int,
        machine: PartMachine,
        *,
        max_wall_seconds: float | None = None,
        retry_launcher: Callable[[float], BasePartLauncher] | None = None,
    ) -> PartedRun:
        """Rank `molecule_ids` (the test's order) in `parts` processes on `machine`.

        When `max_wall_seconds` is set and exceeded after round 1, skips round-2 retry recovery to protect the
        hard wall-clock budget while keeping all completed round-1 rankings intact. When round 2 runs under
        `max_wall_seconds` and `retry_launcher` is provided, passes the remaining wall budget
        `max(MIN_RETRY_WALL_SECONDS, max_wall_seconds - elapsed)` so round 2 cannot start a fresh full clock.
        """
        started = self.clock()
        shares = dealt(molecule_ids, parts)
        cores = core_shares(machine.cores, len(shares))
        first_round = [
            PartPlan(
                name=part_name(1, number),
                label=f"{number}/{len(shares)}",
                molecule_ids=tuple(share),
                device=machine.devices[(number - 1) % len(machine.devices)] if machine.devices else None,
                cores=cores[number - 1],
                morgan_workers=max(1, min(machine.morgan_workers, len(cores[number - 1]))),
            )
            for number, share in enumerate(shares, start=1)
        ]
        rounds = [self._round(first_round)]
        rankings = self._rankings(rounds[0])
        failed = [outcome for outcome in rounds[0] if outcome.failed]
        left = self._left_by(failed, rankings)
        elapsed = self.clock() - started
        if left and max_wall_seconds is not None and elapsed >= max_wall_seconds:
            logger.warning(
                "Wall-clock circuit breaker triggered at %.1fs (limit %.1fs); skipping round-2 retry of %d molecules",
                elapsed,
                max_wall_seconds,
                len(left),
            )
        elif left:
            remaining_seconds = (
                max(MIN_RETRY_WALL_SECONDS, max_wall_seconds - elapsed) if max_wall_seconds is not None else None
            )
            budget_note = (
                f" with remaining wall budget {remaining_seconds / 3600.0:.2f}h"
                if remaining_seconds is not None
                else ""
            )
            logger.warning(
                "%d of %d parts failed (%s); the %d molecules they did not rank are ranked once more, alone%s",
                len(failed),
                len(rounds[0]),
                ", ".join(f"part {outcome.plan.label}: exit code {outcome.exit_code}" for outcome in failed),
                len(left),
                budget_note,
            )
            second_round = PartPlan(
                name=part_name(2, 1),
                label=RETRY_LABEL,
                molecule_ids=tuple(left),
                device=machine.devices[0] if machine.devices else None,
                cores=tuple(sorted(machine.cores)),
                morgan_workers=machine.morgan_workers,
            )
            round2_launcher = (
                retry_launcher(remaining_seconds)
                if (remaining_seconds is not None and retry_launcher is not None)
                else self.part_launcher
            )
            rounds.append(self._round([second_round], launcher=round2_launcher))
            rankings.update(self._rankings(rounds[1]))
        kept = {molecule_id: rankings[molecule_id] for molecule_id in molecule_ids if molecule_id in rankings}
        arms = {
            arm: {molecule_id: row.arms[arm] for molecule_id, row in kept.items() if arm in row.arms}
            for arm in ("A", "B")
        }
        if arms["B"]:
            arms["B"] = {molecule_id: arms["B"].get(molecule_id, []) for molecule_id in molecule_ids}
        return PartedRun(
            rankings={molecule_id: row.smiles for molecule_id, row in kept.items()},
            arm_rankings=arms if arms["B"] else {},
            unranked=tuple(molecule_id for molecule_id in molecule_ids if molecule_id not in rankings),
            rounds=tuple(tuple(outcomes) for outcomes in rounds),
            wall_seconds=self.clock() - started,
        )

    def _round(self, plans: list[PartPlan], *, launcher: BasePartLauncher | None = None) -> list[PartOutcome]:
        for plan in plans:
            self.part_repository.write_molecules(plan.name, plan.molecule_ids)
        active_launcher = launcher if launcher is not None else self.part_launcher
        exit_codes = active_launcher.run(plans)
        outcomes = []
        for plan, exit_code in zip(plans, exit_codes, strict=True):
            ranked = self.part_repository.read_rankings(plan.name)
            outcomes.append(
                PartOutcome(
                    plan=plan,
                    exit_code=exit_code,
                    ranked=sum(1 for molecule_id in plan.molecule_ids if molecule_id in ranked),
                    times=self.part_repository.read_times(plan.name) if exit_code == 0 else None,
                )
            )
        return outcomes

    def _rankings(self, outcomes: list[PartOutcome]) -> dict[str, PartRanking]:
        rankings: dict[str, PartRanking] = {}
        for outcome in outcomes:
            ranked = self.part_repository.ranking_rows(outcome.plan.name)
            rankings.update({key: value for key, value in ranked.items() if key in outcome.plan.molecule_ids})
        return rankings

    @staticmethod
    def _left_by(failed: list[PartOutcome], rankings: dict[str, PartRanking]) -> list[str]:
        """The molecules the failed parts did not rank, each part's in its order, with the molecule each was ranking
        when it stopped (its first unranked) moved to the end."""
        left: list[str] = []
        stopped_at: list[str] = []
        for outcome in failed:
            unranked = [molecule_id for molecule_id in outcome.plan.molecule_ids if molecule_id not in rankings]
            if unranked:
                stopped_at.append(unranked[0])
                left.extend(unranked[1:])
        return left + stopped_at
