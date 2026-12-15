"""One optional post-C writer promotion, using the two frozen ASTRA-D-VOTE fits."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import lightgbm as lgb
import numpy as np
from pydantic import model_validator

from src.common.datamodels import FrozenModel

if TYPE_CHECKING:
    from src.candidates.datamodels import PooledCandidate
    from src.candidates.wide_v6_arbitrator import WideV6ArbitratorResult

SCORE_COLUMNS = ("decoder_score", "dec_net", "fragment_explanation", "tower_score", "fingerprint_separation_score")
VOTE_COLUMNS = (
    *(name for col in SCORE_COLUMNS for name in (col, col + "_delta")),
    "library",
    "database",
    "pubchem",
    "incumbent_probability",
    "challenger_probability",
    "log_ratio",
    "gate",
    "max_library",
    "writer_prior",
    "selector_position",
    "wr1",
    "fp4",
    "beam_support",
    "tanimoto",
    "fg",
    "rte",
    "decoder",
    "d_gap",
    "r_gap",
)


class AstraVoteSpec(FrozenModel):
    columns: tuple[str, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    intercept: float
    coefficients: tuple[float, ...]
    booster: str

    @model_validator(mode="after")
    def check_schema(self) -> AstraVoteSpec:
        if self.columns != VOTE_COLUMNS:
            raise ValueError("Unexpected Astra vote feature order")
        for values in (self.center, self.scale, self.coefficients):
            if len(values) != len(VOTE_COLUMNS) or not all(map(math.isfinite, values)):
                raise ValueError("Invalid Astra vote coefficients")
        if min(self.scale) <= 0 or not math.isfinite(self.intercept):
            raise ValueError("Invalid Astra vote standardization")
        return self


class RetrievalSignals(FrozenModel):
    """Values from the actual wide-v6 R matrix and the scan-wise judge before correction."""

    position: int
    decoder_score: float
    dec_net: float
    fragment_explanation: float
    tower_score: float
    fingerprint_separation_score: float
    library_score: float
    is_database: float
    is_pubchem: float


def _number(value: float | None) -> float:
    return math.nan if value is None else float(value)


def retrieval_signals(
    candidates: Sequence[PooledCandidate],
    matrix: np.ndarray,
    indices: Mapping[str, int],
    scans: np.ndarray | None,
    formulas: np.ndarray | None,
) -> dict[str, RetrievalSignals]:
    """The training dump separated the pooled decoder score from mean scan minus formula."""
    out = {}
    for i, c in enumerate(candidates):
        spec = _number(c.decoder_score)
        formula = _number(c.decoder_formula_score)
        if scans is not None:
            v = np.atleast_1d(scans[..., i])
            if np.isfinite(v).any():
                spec = float(np.nanmean(v))
        if formulas is not None and math.isfinite(formulas[i]):
            formula = float(formulas[i])
        out[c.smiles] = RetrievalSignals(
            position=i + 1,
            decoder_score=float(matrix[i, indices["decoder_score"]]),
            dec_net=spec - formula,
            fragment_explanation=float(matrix[i, indices["fragment_explanation"]]),
            tower_score=float(matrix[i, indices["tower_score"]]),
            fingerprint_separation_score=float(matrix[i, indices["fingerprint_separation_score"]]),
            library_score=float(matrix[i, indices["library_score"]]),
            is_database=float(matrix[i, indices["is_database"]]),
            is_pubchem=float(matrix[i, indices["is_pubchem"]]),
        )
    return out


def restore_selector_positions(
    signals: Mapping[str, RetrievalSignals], selector: Sequence[PooledCandidate]
) -> dict[str, RetrievalSignals]:
    """On a cache miss the new scores follow corrected order. Zero means no selector seat."""
    positions = {c.smiles: i + 1 for i, c in enumerate(selector)}
    return {s: v.model_copy(update={"position": positions.get(s, 0)}) for s, v in signals.items()}


def _gap(a: float, b: float) -> float:
    return float(np.clip(np.log((a + 1e-8) / (b + 1e-8)), -8, 8))


def vote_features(result: WideV6ArbitratorResult, signals: Mapping[str, RetrievalSignals]) -> np.ndarray:
    """Return one row in the training column order. Impute only after computing differences."""
    retrieval, generated = result.union.arm_r, result.union.arm_d
    r, d = signals[retrieval[0].smiles], generated[0]
    n = len(retrieval)
    probs = result.union_probabilities
    pr, pd = probs[0], probs[n]
    d_score = _number(d.decoder_score)
    d_fg = _number(d.fragment_explanation)
    # The replay gate used the effective R matrix, which may contain the member mean.
    # Do not change the original arbitrator or C's decision.
    fg = [signals[c.smiles].fragment_explanation for c in retrieval]
    max_fg = max((v for v in fg if math.isfinite(v)), default=math.nan)
    r_tower = float(np.clip(r.tower_score, -1, 1.2))
    d_tower = float(np.clip(_number(d.tower_score), -1, 1.2))
    values = [
        r.decoder_score,
        d_score - r.decoder_score,
        r.dec_net,
        d_score - _number(d.decoder_formula_score) - r.dec_net,
        r.fragment_explanation,
        d_fg - r.fragment_explanation,
        r_tower,
        d_tower - r_tower,
        r.fingerprint_separation_score,
        _number(d.fingerprint_separation_score) - r.fingerprint_separation_score,
        r.library_score,
        r.is_database,
        r.is_pubchem,
        pr,
        pd,
        _gap(pd, pr),
        result.g_v5,
        result.max_lib,
        result.pi_d,
        np.log1p(r.position),
        float(bool(d.in_wr1)),
        float(bool(d.in_fp4)),
        _number(d.writer_zipf_weight),
        _number(d.cbw_max_tan),
        np.clip(d_fg - max_fg, -0.15, 0.15),
        np.clip(result.falsification.delta_rte, -0.30, 0.30),
        np.clip(result.falsification.delta_dec_net, -8, 8),
        _gap(pd, probs[n + 1]) if len(generated) > 1 else 0.0,
        _gap(pr, probs[1]) if n > 1 else 0.0,
    ]
    return np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def eligible(result: WideV6ArbitratorResult, signals: Mapping[str, RetrievalSignals]) -> bool:
    union = result.union
    if not union.arm_r or not union.arm_d or not result.ranked_keys:
        return False
    d = union.arm_d[0]
    return bool(
        result.ranked_keys[0] == union.connectivity_keys[0]
        and d.in_wr1
        and d.in_fp4
        and d.is_cbw_echo is False
        and not result.falsification.is_cbw_echo
        and all(c.smiles in signals for c in union.arm_r)
        and signals[union.arm_r[0].smiles].position > 0
        and not signals[union.arm_r[0].smiles].library_score >= 0.95
    )


def promote_generated(result: WideV6ArbitratorResult) -> WideV6ArbitratorResult:
    """A stable move, or a new admission with the 25th place evicted."""
    n = len(result.union.arm_r)
    key = result.union.connectivity_keys[n]
    keep = [i for i, k in enumerate(result.ranked_keys) if k != key][:24]
    flags = (True, *(result.ranked_is_arm_d[i] for i in keep))
    return result.model_copy(
        update={
            "ranked_candidates": (result.union.arm_d[0], *(result.ranked_candidates[i] for i in keep)),
            "ranked_keys": (key, *(result.ranked_keys[i] for i in keep)),
            "ranked_probabilities": (result.union_probabilities[n], *(result.ranked_probabilities[i] for i in keep)),
            "ranked_is_arm_d": flags,
            "arm_d_in_top5": sum(flags[:5]),
            "arm_d_in_top20": sum(flags[:20]),
            "arm_d_in_top25": sum(flags),
            "tier_reason": result.tier_reason + ",astra_vote",
        }
    )


class AstraVote:
    def __init__(self, spec: AstraVoteSpec):
        self.center = np.array(spec.center)
        self.scale = np.array(spec.scale)
        self.beta = np.array(spec.coefficients)
        self.intercept = spec.intercept
        self.model = lgb.Booster(model_str=spec.booster)
        if self.model.num_feature() != len(VOTE_COLUMNS):
            raise ValueError("Wrong number of Astra vote tree features")

    def accepts(self, row: np.ndarray) -> bool:
        logit = self.intercept + ((row - self.center) / self.scale) @ self.beta
        return bool(logit > 0 and self.model.predict(row[None, :], num_threads=1)[0] > 0.5)

    def apply(self, result: WideV6ArbitratorResult, signals: Mapping[str, RetrievalSignals]) -> WideV6ArbitratorResult:
        if eligible(result, signals) and self.accepts(vote_features(result, signals)):
            return promote_generated(result)
        return result
