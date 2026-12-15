"""Small fixed-list writer promotions for S111astra. All positions below are zero-based."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

from src.candidates.astra_duel import SERVING_DUEL, writer_wins
from src.candidates.datamodels import PoolGroupName
from src.candidates.dual_arm_fusion import (
    DEFAULT_FALSIFY_DELTA_FG,
    DEFAULT_TIER0_GV5_THRESHOLD,
    DEFAULT_TIER0_MAX_LIB_THRESHOLD,
)
from src.candidates.dual_arm_promotion import compute_three_action_gains
from src.common.datamodels import FrozenModel

if TYPE_CHECKING:
    from src.candidates.wide_v6_arbitrator import WideV6ArbitratorResult


class AstraHeadConfig(FrozenModel):
    """Cumulative S111astra policies, selected explicitly by the serving profile."""

    batch: Literal[1, 2, 3, 4, 5] = 1
    duel: tuple[float, ...] = SERVING_DUEL


def _tier1_target(result: WideV6ArbitratorResult, batch: int, index: int, direct: bool, both: bool) -> int | None:
    # Tier 1 pins the top five retrieval candidates. Reconsider the pin only when
    # the writer explains more fragments than even the best retrieval candidate.
    gap = result.falsification.delta_fg
    if index < 5 or not math.isfinite(gap) or gap <= 0:
        return None
    probs = result.ranked_probabilities
    second_gain, _ = compute_three_action_gains(probs, index + 1, probs[index])
    if gap <= DEFAULT_FALSIFY_DELTA_FG and not (direct and second_gain > 0):
        return None

    # A large fragment advantage can stand alone. For a smaller advantage,
    # demand support from a writer and a competitive joint probability.
    # Batch 5 drops only net-negative `R_T1_D1_1_B` (`probs[index] > 0.40 * probs[0]`)
    # while keeping `R_T1_CROSS_1_C` and `R_T1_DUEL_1_C` (refined Batch-1 ablation).
    if batch >= 3 and not direct and gap > 0.10:
        return 0
    if batch in (2, 3, 4) and direct and (both or gap > 0.01) and probs[index] > 0.40 * probs[0]:
        return 0
    return 1


def apply_astra_head(
    result: WideV6ArbitratorResult, config: AstraHeadConfig, *, selector_leader: str | None = None
) -> WideV6ArbitratorResult:
    """Promote up to two already emitted D keys. Keep the union and the within-arm orders intact."""
    gate = result.falsification
    if (
        result.tier == 0
        or not result.max_lib < DEFAULT_TIER0_MAX_LIB_THRESHOLD
        or not result.g_v5 < DEFAULT_TIER0_GV5_THRESHOLD
        or gate.is_cbw_echo
        or not result.union.arm_d
        or not result.union.arm_r
    ):
        return result

    keys = result.ranked_keys
    flags = result.ranked_is_arm_d
    positions = [i for i, is_d in enumerate(flags[:25]) if is_d]
    if not positions or len(set(keys)) != len(keys):
        return result
    first = positions[0]
    d_start = len(result.union.arm_r)
    if keys[first] != result.union.connectivity_keys[d_start]:
        return result
    if not all(math.isfinite(p) and 0 <= p <= 1 for p in result.ranked_probabilities):
        return result

    leader = result.ranked_candidates[first]
    if leader.is_cbw_echo or leader.in_wr1 is None or leader.in_fp4 is None:
        return result
    direct = leader.in_wr1 or leader.in_fp4
    both = leader.in_wr1 and leader.in_fp4
    if (
        leader.in_wr1
        and not leader.in_fp4
        and (leader.is_cbw_echo is None or leader.cbw_max_tan is None or not math.isfinite(leader.cbw_max_tan))
    ):
        return result

    if result.tier == 2:
        # A crossover can carry an RTE score on a different scale. Batches 1-4 require
        # direct beam support; Batch 5 requires both writers (`in_wr1 and in_fp4`) for
        # blind Tier-2 rank-1 promotion so single-beam leaders go to the two-classifier judge.
        tier2_ok = both if config.batch == 5 else direct
        if not gate.passed or not tier2_ok:
            return result
        target = 0
        promote_next = config.batch >= 2 and both
        next_target = 1
    else:
        target = _tier1_target(result, config.batch, first, direct, both)
        if target is None:
            return result
        if config.batch >= 3 and target == 1 and direct and writer_wins(result, config.duel):
            target = 0
        # Protect a PubChem consensus when both posterior and encoder also favor retrieval.
        if (
            target == 0
            and selector_leader == result.ranked_candidates[0].smiles
            and PoolGroupName.PUBCHEM in result.ranked_candidates[0].groups
            and not (gate.delta_rte > 0)
            and result.ranked_probabilities[first] < result.ranked_probabilities[0]
        ):
            target = 1
        promote_next = config.batch >= 3 and both and gate.delta_fg > DEFAULT_FALSIFY_DELTA_FG
        next_target = 2

    order = list(range(len(keys)))
    order.insert(target, order.pop(first))
    # Moving the first writer earlier leaves the second writer's index intact.
    if promote_next and len(positions) > 1:
        second = positions[1]
        if (
            second > next_target
            and keys[second] == result.union.connectivity_keys[d_start + 1]
            and not result.ranked_candidates[second].is_cbw_echo
        ):
            order.insert(next_target, order.pop(second))
    if order == list(range(len(keys))):
        return result

    new_flags = tuple(flags[i] for i in order)
    return result.model_copy(
        update={
            "ranked_candidates": tuple(result.ranked_candidates[i] for i in order),
            "ranked_keys": tuple(keys[i] for i in order),
            "ranked_is_arm_d": new_flags,
            "ranked_probabilities": tuple(result.ranked_probabilities[i] for i in order),
            "arm_d_in_top5": sum(new_flags[:5]),
            "arm_d_in_top20": sum(new_flags[:20]),
            "arm_d_in_top25": sum(new_flags[:25]),
            "tier_reason": f"{result.tier_reason},astra_head={config.batch}",
        }
    )
