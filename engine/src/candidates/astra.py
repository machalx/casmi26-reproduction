"""Final ordering of the wide-v6 union for the three S111astra profiles."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from src.candidates.astra_duel import SERVING_DUEL
from src.candidates.astra_head import AstraHeadConfig, apply_astra_head
from src.candidates.astra_retrieval import recover_retrieval_order
from src.candidates.dual_arm_fusion import DEFAULT_FALSIFY_DELTA_FG

if TYPE_CHECKING:
    from src.candidates.wide_v6_arbitrator import WideV6ArbitratorResult


def _protected_challenger(result: WideV6ArbitratorResult, batch: int) -> WideV6ArbitratorResult:
    """Let one independently written structure challenge a catalog lock behind rank one."""
    gate = result.falsification
    union = result.union
    if (
        not union.arm_d
        or not result.ranked_keys
        or any(result.ranked_is_arm_d)
        or gate.is_cbw_echo
        or not math.isfinite(gate.delta_fg)
        or gate.delta_fg <= 0
    ):
        return result
    candidate = union.arm_d[0]
    offset = len(union.arm_r)
    key = union.connectivity_keys[offset]
    if candidate.is_cbw_echo or not (candidate.in_wr1 or candidate.in_fp4) or key in result.ranked_keys:
        return result
    index = 1
    if gate.delta_fg <= DEFAULT_FALSIFY_DELTA_FG:
        # Keep both catalog leaders for a narrow fragment win. Require the two
        # writers to agree on the exact candidate before spending third place.
        if batch < 2 or not (candidate.in_wr1 and candidate.in_fp4) or len(result.ranked_keys) < 2:
            return result
        index = 2
    probability = result.union_probabilities[offset]
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        return result

    def insert(values, value):
        return (*values[:index], value, *values[index:24])

    return result.model_copy(
        update={
            "ranked_candidates": insert(result.ranked_candidates, candidate),
            "ranked_keys": insert(result.ranked_keys, key),
            "ranked_probabilities": insert(result.ranked_probabilities, probability),
            "ranked_is_arm_d": insert(result.ranked_is_arm_d, True),
            "arm_d_in_top5": 1,
            "arm_d_in_top20": 1,
            "arm_d_in_top25": 1,
            "tier_reason": f"{result.tier_reason},astra_challenger",
        }
    )


def apply_astra(
    result: WideV6ArbitratorResult,
    selector_smiles: Sequence[str],
    *,
    batch: Literal[1, 2, 3, 4, 5],
    duel: tuple[float, ...] = SERVING_DUEL,
) -> WideV6ArbitratorResult:
    if result.tier == 0:
        result = _protected_challenger(result, batch)
    else:
        result = apply_astra_head(
            result,
            AstraHeadConfig(batch=batch, duel=duel),
            selector_leader=selector_smiles[0] if selector_smiles else None,
        )
    return recover_retrieval_order(result, selector_smiles, batch=batch)
