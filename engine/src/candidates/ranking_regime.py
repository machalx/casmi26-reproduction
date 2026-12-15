
import logging
from collections import Counter
from collections.abc import Mapping, Sequence

from src.candidates.base import BaseListEngine, BaseListFuser, BaseRankingStage
from src.candidates.datamodels import MassEvidence, PooledCandidate, RankedCandidate, RankedList, StageContext
from src.candidates.ranked_lists import OUR_ARM, PUBLIC_ARM

logger = logging.getLogger(__name__)

# What a regime counts of its own: the molecules whose public arm or arm fuser raised, left our arm's order.
REGIME_FAILED = "failed, our arm's order kept"


class RankingRegime:

    def __init__(
        self,
        list_engines: Sequence[BaseListEngine] = (),
        list_fusers: Sequence[BaseListFuser] = (),
        arm_stages: Sequence[BaseRankingStage] = (),
        arm_fuser: BaseListFuser | None = None,
        final_stages: Sequence[BaseRankingStage] = (),
        list_stages: Mapping[str, Sequence[BaseRankingStage]] | None = None,
    ):
        self.list_engines = tuple(list_engines)
        self.list_fusers = tuple(list_fusers)
        self.arm_stages = tuple(arm_stages)
        self.arm_fuser = arm_fuser
        self.final_stages = tuple(final_stages)

        # score inside formula groups on the channel's list before the merge).
        self.list_stages = {name: tuple(stages) for name, stages in (list_stages or {}).items()}
        # The molecules the public arm or the arm fuser raised on (`REGIME_FAILED`), over the run.
        self.counts: Counter[str] = Counter()

    @property
    def stages(self) -> tuple[BaseRankingStage, ...]:
        return (
            tuple(stage for stages in self.list_stages.values() for stage in stages)
            + self.arm_stages
            + (self.final_stages)
        )

    def named_stages(self) -> list[tuple[str, BaseRankingStage]]:
        """Every stage with the name a replay counts it under: a list's stage as `LIST:KIND`, the others by their
        kind, a second stage of the same name with `#2`."""
        named: list[tuple[str, BaseRankingStage]] = []
        taken: set[str] = set()
        candidates = [(f"{name}:{stage.name}", stage) for name, stages in self.list_stages.items() for stage in stages]
        for base, stage in [*candidates, *((stage.name, stage) for stage in (*self.arm_stages, *self.final_stages))]:
            name, number = base, 1
            while name in taken:
                number += 1
                name = f"{base}#{number}"
            taken.add(name)
            named.append((name, stage))
        return named

    def start_run(self) -> None:
        """Forget what the engines, the fusers and the stages counted in a run before."""
        for part in (*self.list_engines, *self.list_fusers):
            part.start_run()
        for stage in self.stages:
            stage.counts.clear()
        self.counts.clear()

    def ranked(
        self, ours: RankedList, evidence: MassEvidence, pool: Sequence[PooledCandidate], context: StageContext
    ) -> RankedList:
        """The order a molecule's ranking reads: the public arm (when the profile has lists), the arm fuser, then the         final stages."""
        try:
            public, listed = self.public_arm(evidence, pool, context)
            merged = self.arm_fused(ours, public, listed)
        except Exception:
            self.counts[REGIME_FAILED] += 1
            logger.exception(
                "The ranking regime failed on molecule %s: its ranking is our arm's order", evidence.molecule_id
            )
            return self.staged(ours, context)
        return self.staged(merged, listed)

    def public_arm(
        self, evidence: MassEvidence, pool: Sequence[PooledCandidate], context: StageContext
    ) -> tuple[RankedList | None, StageContext]:
        """The public arm's list for the molecule of `evidence` (None without list engines), and `context` with the
        views' lists, which the arm's and the final stages read."""
        if not self.list_engines:
            return None, context
        lists = self.engine_lists(evidence, pool, context)
        context = context.model_copy(update={"lists": lists})
        return self.fused(lists, evidence, context), context

    def lists_ranked(
        self, evidence: MassEvidence, pool: Sequence[PooledCandidate], context: StageContext
    ) -> RankedList | None:
        """The public arm's list for the molecule of `evidence`; None without list engines."""
        return self.public_arm(evidence, pool, context)[0]

    def engine_lists(
        self, evidence: MassEvidence, pool: Sequence[PooledCandidate], context: StageContext
    ) -> dict[str, RankedList]:
        """Each engine's list by its name, from the pool without the masked candidates, after the list's own
        stages."""
        live = [candidate for candidate in pool if not context.masked(candidate)]
        # As `MassIndependentOrderer` does for our arm: the engines' orders read every mass error as 0, and their
        # lists keep the measured ones.
        read = _mass_errors_hidden(live) if context.mass_independent else live
        lists = {}
        for engine in self.list_engines:
            ranked = engine.ranked(evidence, read)
            if context.mass_independent:
                ranked = _mass_errors_restored(ranked, live)
            for stage in self.list_stages.get(ranked.name, ()):
                ranked = stage.applied(ranked, context)
            lists[ranked.name] = ranked
        return lists

    def fused(self, lists: Mapping[str, RankedList], evidence: MassEvidence, context: StageContext) -> RankedList:
        """The one list the fusers make of the engines' `lists`, through the arm's stages."""
        lists = dict(lists)
        for fuser in self.list_fusers:
            fused = fuser.fused(lists, evidence)
            for name in fuser.reads:
                lists.pop(name)
            lists[fused.name] = fused
        if len(lists) != 1:
            raise ValueError(f"the public arm's fusers leave {len(lists)} lists: {', '.join(lists)}")
        (public,) = lists.values()
        for stage in self.arm_stages:
            public = stage.applied(public, context)
        return public

    def arm_fused(self, ours: RankedList, public: RankedList | None, context: StageContext) -> RankedList:
        """One order of the two arms: the arm fuser's, `public` without one, `ours` without the public arm."""
        if public is None:
            return ours
        if self.arm_fuser is None:
            return public
        unmasked = ours.model_copy(
            update={"candidates": tuple(ranked for ranked in ours.candidates if not context.masked(ranked.candidate))}
        )
        return self.arm_fuser.fused({OUR_ARM: unmasked, PUBLIC_ARM: public}, context.evidence)

    def staged(self, ranking: RankedList, context: StageContext) -> RankedList:
        """`ranking` through the final stages, in their order."""
        for stage in self.final_stages:
            ranking = stage.applied(ranking, context)
        return ranking

    def log_summary(self) -> None:
        """Log what each engine, fuser and stage did over the run, and the molecules the regime failed on."""
        for part in (*self.list_engines, *self.list_fusers):
            part.log_summary()
        for stage in self.stages:
            stage.log_summary()
        if self.counts[REGIME_FAILED]:
            logger.warning(
                "The ranking regime failed on %d molecules: each kept our arm's order", self.counts[REGIME_FAILED]
            )


# The regime of a pipeline built without one: our arm's order as it is.
ORDER_AS_IT_IS = RankingRegime()


def _mass_errors_hidden(pool: Sequence[PooledCandidate]) -> list[PooledCandidate]:
    """`pool` with every mass error read as 0, for a molecule whose precursor's mass error may not be read."""
    return [candidate.model_copy(update={"mass_error_ppm": 0.0}) for candidate in pool]


def _mass_errors_restored(ranked: RankedList, pool: Sequence[PooledCandidate]) -> RankedList:
    """`ranked` with each candidate's measured mass error and its own columns from `pool` again."""
    pooled = {(candidate.structure_key, candidate.smiles): candidate for candidate in pool}

    def restored(candidates: Sequence[RankedCandidate]) -> tuple[RankedCandidate, ...]:
        return tuple(
            ranked_candidate.model_copy(
                update={
                    "candidate": ranked_candidate.candidate.model_copy(
                        update={"mass_error_ppm": pooled[ranked_candidate.identity].mass_error_ppm}
                    ),
                    "pooled": pooled[ranked_candidate.identity],
                }
            )
            for ranked_candidate in candidates
        )

    return ranked.model_copy(update={"candidates": restored(ranked.candidates), "tail": restored(ranked.tail)})
