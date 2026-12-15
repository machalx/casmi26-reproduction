"""One conditional logistic comparison for Tier 1 in S111astra C.

The classifier only breaks a tie between the top two candidates after the writer
earned second. Cases where neither leader was right have zero first-versus-second
MRR cost and contribute no gradient. See cli.s111astra_replay for the grouped fit.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from src.candidates.datamodels import PooledCandidate, PoolGroupName

if TYPE_CHECKING:
    from src.candidates.wide_v6_arbitrator import WideV6ArbitratorResult

# Intercept followed by the coefficients in duel_features order, raw units after
# undoing training-time standardization. The fitted release contains no row IDs.
SERVING_DUEL = (
    -4.2492051854,
    0.4722976244,
    0.4033554645,
    0.3585544690,
    11.8229411028,
    4.0764161996,
    0.0179542413,
    11.1028911739,
    5.8506168062,
    0.5190948314,
    0.5145040325,
    -1.7702065640,
    5.2847549635,
    0.3703696118,
    -0.8931719705,
    0.2385087406,
    0.4173683945,
    2.8840971816,
    -0.0004401998,
    -0.0237511143,
    -0.0132778548,
)


def _net(candidate: PooledCandidate) -> float:
    if candidate.decoder_score is None or candidate.decoder_formula_score is None:
        return math.nan
    return candidate.decoder_score - candidate.decoder_formula_score


def _value(value: float | None, bound: float = math.inf) -> float:
    if value is None or not math.isfinite(value):
        return 0.0
    return min(bound, max(-bound, value))


def duel_features(result: WideV6ArbitratorResult) -> tuple[float, ...]:
    """The two independent arm leaders before any Astra moves."""
    r, d = result.union.arm_r[0], result.union.arm_d[0]
    gate = result.falsification
    pr = result.union_probabilities[0]
    pd = result.union_probabilities[len(result.union.arm_r)]
    return (
        float(bool(d.in_wr1 and d.in_fp4)),
        float(bool(d.in_wr1)),
        float(bool(d.in_fp4)),
        _value(gate.delta_fg, 0.15),
        _value(gate.delta_rte, 0.30),
        _value(gate.delta_dec_net, 8),
        _value(result.pi_d),
        _value(result.g_v5),
        _value(result.max_lib),
        math.log((pd + 1e-6) / (pr + 1e-6)),
        pr,
        pd,
        float(PoolGroupName.PUBCHEM in r.groups),
        float(not r.groups or PoolGroupName.DATABASE in r.groups),
        _value(r.fragment_explanation),
        _value(r.tower_score),
        _value(r.library_score),
        _value(r.fingerprint_separation_score),
        _value(_net(r)),
        _value(_net(d), 10),
    )


def writer_wins(result: WideV6ArbitratorResult, coefficients: tuple[float, ...]) -> bool:
    # A threshold selected on development disagreements. Keep the existing rules
    # when either source lacks its ordinary fragment or round-trip evidence.
    gate = result.falsification
    if not math.isfinite(gate.delta_fg) or not math.isfinite(gate.delta_rte):
        return False
    features = duel_features(result)
    logit = coefficients[0] + sum(x * b for x, b in zip(features, coefficients[1:], strict=True))
    return logit > math.log(0.40 / 0.60)
