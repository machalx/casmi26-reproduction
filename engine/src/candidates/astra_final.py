"""Constrained late judge comparisons for S118. Leave B12's candidate set and arm seats intact."""

from __future__ import annotations

import math
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from src.candidates.neon_fusion import _lookup_extra_judge_net, _zscore_finite, hill_formula

if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.candidates.neon_fusion import NeonArmDSignals, NeonRetrievalSignals
    from src.candidates.wide_v6_arbitrator import WideV6ArbitratorResult


def needs_judges(result: WideV6ArbitratorResult, r_signals: Mapping[str, NeonRetrievalSignals]) -> bool:
    """Abstain before running the extra decoders whenever the S118 incumbent cannot move."""
    if len(result.ranked_keys) < 2 or result.ranked_is_arm_d[0] or not (result.max_lib < 0.3 and result.g_v5 < 0.15):
        return False
    top = r_signals.get(result.ranked_candidates[0].smiles)
    return bool(
        top is not None
        and not top.is_database
        and not top.library_score >= 0.05
        and result.ranked_is_arm_d.count(False) >= 2
    )


def rerank(
    result: WideV6ArbitratorResult,
    r_signals: Mapping[str, NeonRetrievalSignals],
    d_signals: Mapping[str, NeonArmDSignals],
    scores: Mapping[str, Mapping[str, tuple[float, float]]],
    *,
    aliases: tuple[str, ...],
    mode: str,
) -> WideV6ArbitratorResult:
    """Compare only emitted same-arm candidates using formula-subtracted decoder scores."""
    if mode == "r_nodb" and not needs_judges(result, r_signals):
        return result
    if len(result.ranked_keys) < 2 or not aliases or not all(scores.get(a) for a in aliases):
        return result
    is_d = mode.startswith("d_")
    arm = result.union.arm_d if is_d else result.union.arm_r
    if len(arm) < 2 or (not is_d and not (result.max_lib < 0.3 and result.g_v5 < 0.15)):
        return result
    start = len(result.union.arm_r) if is_d else 0
    arm_idx = {k: j for j, k in enumerate(result.union.connectivity_keys[start : start + len(arm)])}
    seats = [i for i, k in enumerate(result.ranked_keys) if k in arm_idx]
    if len(seats) < 2:
        return result
    signals = d_signals if is_d else r_signals
    if not is_d:
        top = r_signals.get(result.ranked_candidates[seats[0]].smiles)
        if top is None or top.library_score >= 0.05:
            return result
    net = np.asarray([[_lookup_extra_judge_net(scores[a], c, signals.get(c.smiles)) for c in arm] for a in aliases])
    z = np.stack([_zscore_finite(v) for v in net])
    residual = z.mean(0) if is_d else z.min(0)
    # Anchor to the final B12 order, not to the identities before its earlier recoveries.
    old = np.asarray(result.s_d if is_d else result.s_r, dtype=float)
    if len(old) != len(arm) or not np.isfinite(old).all():
        return result
    prior = np.sort(old)[::-1]
    strength = 0.25 if is_d else (0.35 if len(aliases) == 1 else 0.45)
    ids = [arm_idx[result.ranked_keys[s]] for s in seats]
    evidence = prior[: len(ids)] + strength * residual[ids]
    frozen = 1 if is_d or mode == "r_tail" or seats[0] != 0 else 0
    groups: dict[str, list[int]] = {}
    for pos, j in enumerate(ids):
        c = arm[j]
        sig = signals.get(c.smiles)
        if pos < frozen or not np.isfinite(net[:, j]).all() or sig is None:
            continue
        if is_d and c.is_cbw_echo is not False:
            continue
        if not is_d and r_signals[c.smiles].library_score >= 0.95:
            continue
        group = hill_formula(sig.smiles or c.smiles) if mode in ("r_formula", "d_formula") else "all"
        if group:
            groups.setdefault(group, []).append(pos)
    order = list(range(len(result.ranked_keys)))
    for group in groups.values():
        if len(group) < 2:
            continue
        ranking = sorted(group, key=lambda pos: -evidence[pos])
        if mode in ("r_head", "r_agree", "r_nodb", "r_nocat", "r_isomer", "r_fp4"):
            if group[0] != 0 or ranking[0] == 0 or ranking[0] >= 5:
                continue
            j = ranking[0]
            a_signal = r_signals[arm[ids[0]].smiles]
            b_signal = r_signals[arm[ids[j]].smiles]
            if mode in ("r_nodb", "r_nocat") and a_signal.is_database:
                continue
            if mode == "r_nocat" and a_signal.is_pubchem:
                continue
            if mode == "r_isomer":
                f0 = hill_formula(a_signal.smiles)
                if not f0 or f0 != hill_formula(b_signal.smiles):
                    continue
            if mode == "r_fp4" and not b_signal.dec_net > a_signal.dec_net:
                continue
            if mode == "r_agree" and not np.all(net[:, ids[j]] > net[:, ids[0]]):
                continue
            ranking = [j, *[i for i in group if i != j]]
        elif mode in ("r_pair", "d_pair"):
            # One adjacent swap, only with unanimous support and better fragment evidence.
            pairs = []
            for a, b in pairwise(group):
                u, v = ids[a], ids[b]
                fg_a = arm[u].fragment_explanation
                fg_b = arm[v].fragment_explanation
                if (
                    b == a + 1
                    and evidence[b] > evidence[a]
                    and np.all(net[:, v] > net[:, u])
                    and fg_a is not None
                    and fg_b is not None
                    and math.isfinite(fg_b)
                    and fg_b > fg_a
                ):
                    pairs.append((evidence[b] - evidence[a], a, b))
            if not pairs:
                continue
            _, a, b = max(pairs)
            ranking = [b if i == a else a if i == b else i for i in group]
        for a, b in zip(group, ranking, strict=True):
            order[seats[a]] = seats[b]
    if all(i == j for i, j in enumerate(order)):
        return result
    updates = {
        field: tuple(getattr(result, field)[i] for i in order)
        for field in ("ranked_keys", "ranked_candidates", "ranked_probabilities", "ranked_is_arm_d")
    }
    updates["tier_reason"] = result.tier_reason + ",s118_" + mode
    return result.model_copy(update=updates)
