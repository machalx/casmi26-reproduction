
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import ConfigDict, field_validator

from src.common.datamodels import FrozenModel

MAX_ARBITRATOR_PRIOR_SHIFT_NATS = 0.30
PromotionAction = Literal["keep", "second", "first"]


def clip_logit(p: float) -> float:
    """Numerically safe logit clipping `[1e-6, 1 - 1e-6]` matching `wide_v6_arbitrator._logit`."""
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return math.log(pc / (1.0 - pc))


def sigmoid(x: float) -> float:
    """Overflow-safe scalar logistic sigmoid matching `wide_v6_arbitrator._sigmoid`."""
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def softmax_over_tau(scores: Sequence[float] | np.ndarray, tau: float) -> np.ndarray:
    """Overflow-safe softmax(scores / tau) matching `wide_v6_arbitrator._softmax_over_tau`."""
    arr = np.asarray(scores, dtype=np.float64)
    if len(arr) == 0:
        return np.empty(0, dtype=np.float64)
    scaled = arr / max(float(tau), 1e-9)
    scaled = np.where(np.isfinite(scaled), scaled, -1e9)
    shift = scaled - float(np.max(scaled))
    ex = np.exp(np.clip(shift, -80.0, 0.0))
    total = float(ex.sum())
    if total <= 0.0 or not math.isfinite(total):
        return np.full(len(arr), 1.0 / len(arr), dtype=np.float64)
    return ex / total


def union_bayes_probabilities_np(
    s_c1: Sequence[float] | np.ndarray,
    s_r: Sequence[float] | np.ndarray,
    s_d: Sequence[float] | np.ndarray,
    *,
    g_v5: float,
    pi_d: float,
    tau_c1: float,
    tau_r: float,
    tau_d: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact disjoint-arm union Bayes probabilities `(probs_r, probs_d)` matching `wide_v6_arbitrator`."""
    c1 = np.asarray(s_c1, dtype=np.float64)
    r = np.asarray(s_r, dtype=np.float64)
    d = np.asarray(s_d, dtype=np.float64)
    n_r = len(r)
    n_d = len(d)
    if len(c1) != n_r:
        raise ValueError(f"s_c1 length {len(c1)} != s_r length {n_r}")
    if n_r == 0 and n_d == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    g = float(np.clip(g_v5 if math.isfinite(g_v5) else 0.0, 0.0, 1.0))
    pi = float(np.clip(pi_d if math.isfinite(pi_d) else 0.0, 0.0, 1.0))

    if n_r == 0:
        return np.empty(0, dtype=np.float64), softmax_over_tau(d, tau_d)
    if n_d == 0:
        p_c1 = softmax_over_tau(c1, tau_c1)
        p_r = softmax_over_tau(r, tau_r)
        return g * p_c1 + (1.0 - g) * p_r, np.empty(0, dtype=np.float64)

    p_c1 = softmax_over_tau(c1, tau_c1)
    p_r = softmax_over_tau(r, tau_r)
    p_d = softmax_over_tau(d, tau_d)
    probs_r = g * p_c1 + (1.0 - g) * (1.0 - pi) * p_r
    probs_d = (1.0 - g) * pi * p_d
    return probs_r, probs_d


def conservative_pi_d(
    pi_d: float,
    prior_offset: float,
    *,
    arb_logit_pre_offset: float | None = None,
    has_arm_d: bool = True,
    lower_endpoint_nats: float = -MAX_ARBITRATOR_PRIOR_SHIFT_NATS,
) -> float:
    """Compute conservative prior probability `pi_low = sigmoid(logit_pre + lower_endpoint_nats)`.

    Replaces the fitted `prior_offset` (`b`) with `-0.30` log-odds (`lower_endpoint_nats`).
    """
    if not has_arm_d:
        return 0.0
    if arb_logit_pre_offset is not None and math.isfinite(arb_logit_pre_offset):
        logit_pre = float(arb_logit_pre_offset)
    else:
        if not math.isfinite(pi_d) or not math.isfinite(prior_offset):
            return 0.0
        if 1e-12 < pi_d < 1.0 - 1e-12:
            logit_pre = math.log(pi_d / (1.0 - pi_d)) - float(prior_offset)
        else:
            logit_pre = clip_logit(pi_d) - float(prior_offset)
    return sigmoid(logit_pre + float(lower_endpoint_nats))


def conservative_union_probabilities(rec: CapturedQueryRecord) -> tuple[float, np.ndarray]:
    """Recompute `(pi_low, union_probs_low)` for `rec` at unchanged `g_v5` and temperatures."""
    n_r = len(rec.s_r)
    n_d = len(rec.s_d)
    pi_low = conservative_pi_d(
        rec.pi_d,
        rec.prior_offset,
        arb_logit_pre_offset=rec.arb_logit_pre_offset,
        has_arm_d=(n_d > 0),
    )
    p_r, p_d = union_bayes_probabilities_np(
        rec.s_c1,
        rec.s_r,
        rec.s_d,
        g_v5=rec.g_v5,
        pi_d=pi_low,
        tau_c1=rec.tau_c1,
        tau_r=rec.tau_r,
        tau_d=rec.tau_d,
    )
    if n_r == 0 and n_d == 0:
        return pi_low, np.empty(0, dtype=np.float64)
    return pi_low, np.concatenate([p_r, p_d])


class CapturedQueryRecord(FrozenModel):
    """Per-query frozen S111 inference capture (zero answer/truth columns)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    run_id: str
    profile_name: str
    settings_fingerprint: str
    run_fingerprint: str
    fold_spec_sha256: str
    split: str
    world: str
    molecule_id: str
    outer_fold: int
    is_class3: bool
    is_fresh250: bool
    is_eval_only: bool

    union_connectivity_keys: tuple[str, ...]
    union_smiles: tuple[str, ...]
    union_arm_d_mask: tuple[bool, ...]
    union_probabilities: tuple[float, ...]
    arm_d0_key: str | None = None
    arm_d0_smiles: str | None = None

    s_c1: tuple[float, ...]
    s_r: tuple[float, ...]
    s_d: tuple[float, ...]
    g_v5: float
    pi_d: float
    arb_logit_pre_offset: float | None = None
    prior_offset: float
    tau_c1: float
    tau_r: float
    tau_d: float

    tier: int
    tier_reason: str
    max_lib_full_pool: float
    gate_passed: bool
    gate_reason: str
    gate_delta_fg: float = math.nan
    gate_delta_rte: float = math.nan
    gate_delta_dec_net: float = math.nan
    gate_is_cbw_echo: bool = False

    d0_is_crossover: bool | None = None
    d0_cross_pair_type: str | None = None
    d0_in_wr1: bool | None = None
    d0_in_fp4: bool | None = None
    d0_is_cbw_echo: bool | None = None
    d0_cbw_max_tan: float = math.nan
    d0_cbw_seed_covered: bool = False
    d0_dec_net: float = math.nan

    @field_validator(
        "gate_delta_fg",
        "gate_delta_rte",
        "gate_delta_dec_net",
        "d0_cbw_max_tan",
        "d0_dec_net",
        mode="before",
    )
    @classmethod
    def _none_to_nan(cls, value: Any) -> float:
        if value is None:
            return math.nan
        return float(value)

    arbitrator_ranked_keys: tuple[str, ...]
    arbitrator_ranked_smiles: tuple[str, ...] = ()
    arbitrator_ranked_is_arm_d: tuple[bool, ...] = ()
    arbitrator_ranked_probabilities: tuple[float, ...] = ()
    padding_cks: tuple[str, ...] = ()
    final_emitted_keys: tuple[str, ...]
    bypass_or_cutoff: bool = False

    @property
    def query_key(self) -> tuple[str, str]:
        return (self.split, self.molecule_id)

    @property
    def arm_r_keys(self) -> frozenset[str]:
        return frozenset(
            k for k, is_d in zip(self.union_connectivity_keys, self.union_arm_d_mask, strict=True) if not is_d
        )

    @property
    def arm_d_keys(self) -> frozenset[str]:
        return frozenset(k for k, is_d in zip(self.union_connectivity_keys, self.union_arm_d_mask, strict=True) if is_d)


def _as_tuple_str(val: Any) -> tuple[str, ...]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ()
    return tuple(str(x) for x in list(val))


def _as_tuple_float(val: Any) -> tuple[float, ...]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ()
    return tuple(float(x) for x in list(val))


def _as_tuple_bool(val: Any) -> tuple[bool, ...]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ()
    return tuple(bool(x) for x in list(val))


def _opt_bool(val: Any) -> bool | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if pd.isna(val):
        return None
    return bool(val)


def _opt_str(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if pd.isna(val):
        return None
    s = str(val)
    return s if s else None


def _opt_float(val: Any, default: float = math.nan) -> float:
    if val is None:
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def load_promotion_capture(path: Path) -> list[CapturedQueryRecord]:
    """Load `s111_oof_promotion_capture.{parquet,jsonl}` without truth fields."""
    if path.suffix.lower() == ".jsonl":
        records: list[CapturedQueryRecord] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                text = line.strip()
                if not text:
                    continue
                records.append(CapturedQueryRecord.model_validate_json(text))
        return records

    df = pd.read_parquet(path)
    out: list[CapturedQueryRecord] = []
    for row in df.to_dict(orient="records"):
        out.append(
            CapturedQueryRecord(
                run_id=str(row["run_id"]),
                profile_name=str(row["profile_name"]),
                settings_fingerprint=str(row["settings_fingerprint"]),
                run_fingerprint=str(row["run_fingerprint"]),
                fold_spec_sha256=str(row["fold_spec_sha256"]),
                split=str(row["split"]),
                world=str(row["world"]),
                molecule_id=str(row["molecule_id"]),
                outer_fold=int(row["outer_fold"]),
                is_class3=bool(row["is_class3"]),
                is_fresh250=bool(row["is_fresh250"]),
                is_eval_only=bool(row["is_eval_only"]),
                union_connectivity_keys=_as_tuple_str(row["union_connectivity_keys"]),
                union_smiles=_as_tuple_str(row["union_smiles"]),
                union_arm_d_mask=_as_tuple_bool(row["union_arm_d_mask"]),
                union_probabilities=_as_tuple_float(row["union_probabilities"]),
                arm_d0_key=_opt_str(row.get("arm_d0_key")),
                arm_d0_smiles=_opt_str(row.get("arm_d0_smiles")),
                s_c1=_as_tuple_float(row["s_c1"]),
                s_r=_as_tuple_float(row["s_r"]),
                s_d=_as_tuple_float(row["s_d"]),
                g_v5=float(row["g_v5"]),
                pi_d=float(row["pi_d"]),
                arb_logit_pre_offset=(
                    float(row["arb_logit_pre_offset"])
                    if row.get("arb_logit_pre_offset") is not None and pd.notna(row.get("arb_logit_pre_offset"))
                    else None
                ),
                prior_offset=float(row["prior_offset"]),
                tau_c1=float(row["tau_c1"]),
                tau_r=float(row["tau_r"]),
                tau_d=float(row["tau_d"]),
                tier=int(row["tier"]),
                tier_reason=str(row["tier_reason"]),
                max_lib_full_pool=float(row["max_lib_full_pool"]),
                gate_passed=bool(row["gate_passed"]),
                gate_reason=str(row["gate_reason"]),
                gate_delta_fg=_opt_float(row.get("gate_delta_fg")),
                gate_delta_rte=_opt_float(row.get("gate_delta_rte")),
                gate_delta_dec_net=_opt_float(row.get("gate_delta_dec_net")),
                gate_is_cbw_echo=bool(row.get("gate_is_cbw_echo", False)),
                d0_is_crossover=_opt_bool(row.get("d0_is_crossover")),
                d0_cross_pair_type=_opt_str(row.get("d0_cross_pair_type")),
                d0_in_wr1=_opt_bool(row.get("d0_in_wr1")),
                d0_in_fp4=_opt_bool(row.get("d0_in_fp4")),
                d0_is_cbw_echo=_opt_bool(row.get("d0_is_cbw_echo")),
                d0_cbw_max_tan=_opt_float(row.get("d0_cbw_max_tan")),
                d0_cbw_seed_covered=bool(row.get("d0_cbw_seed_covered", False)),
                d0_dec_net=_opt_float(row.get("d0_dec_net")),
                arbitrator_ranked_keys=_as_tuple_str(row["arbitrator_ranked_keys"]),
                arbitrator_ranked_smiles=_as_tuple_str(row.get("arbitrator_ranked_smiles")),
                arbitrator_ranked_is_arm_d=_as_tuple_bool(row.get("arbitrator_ranked_is_arm_d")),
                arbitrator_ranked_probabilities=_as_tuple_float(row.get("arbitrator_ranked_probabilities")),
                padding_cks=_as_tuple_str(row.get("padding_cks")),
                final_emitted_keys=_as_tuple_str(row["final_emitted_keys"]),
                bypass_or_cutoff=bool(row.get("bypass_or_cutoff", False)),
            )
        )
    return out


def save_promotion_capture(records: Sequence[CapturedQueryRecord], path: Path) -> Path:
    """Save `CapturedQueryRecord` sequence to Parquet or JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".jsonl":
        with path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(rec.model_dump_json() + "\n")
        return path
    rows = [
        {
            **rec.model_dump(mode="python"),
            "union_connectivity_keys": list(rec.union_connectivity_keys),
            "union_smiles": list(rec.union_smiles),
            "union_arm_d_mask": list(rec.union_arm_d_mask),
            "union_probabilities": list(rec.union_probabilities),
            "s_c1": list(rec.s_c1),
            "s_r": list(rec.s_r),
            "s_d": list(rec.s_d),
            "arbitrator_ranked_keys": list(rec.arbitrator_ranked_keys),
            "arbitrator_ranked_smiles": list(rec.arbitrator_ranked_smiles),
            "arbitrator_ranked_is_arm_d": list(rec.arbitrator_ranked_is_arm_d),
            "arbitrator_ranked_probabilities": list(rec.arbitrator_ranked_probabilities),
            "padding_cks": list(rec.padding_cks),
            "final_emitted_keys": list(rec.final_emitted_keys),
        }
        for rec in records
    ]
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def reciprocal_rank_of_keys(keys: Sequence[str], true_ck: str, *, top_k: int = 25) -> float:
    """Score exact `RR@top_k` of `true_ck` inside `keys[:top_k]`."""
    for rk, ck in enumerate(keys[:top_k], start=1):
        if ck == true_ck:
            return 1.0 / rk
    return 0.0


def rank_of_key(keys: Sequence[str], target_ck: str) -> int | None:
    """Return 1-based position of `target_ck` in `keys`, or None if absent."""
    for rk, ck in enumerate(keys, start=1):
        if ck == target_ck:
            return rk
    return None


class EligibilityResult(FrozenModel):
    """Result of checking Tier-1 one-promotion eligibility on a single query."""

    eligible_primary: bool
    eligible_admission_pos26: bool
    reason: str
    d0_key: str | None = None
    d0_emitted_rank: int | None = None  # 6..25 for primary, 26 for admission_pos26


def evaluate_tier1_eligibility(
    rec: CapturedQueryRecord,
    *,
    require_seed_score_coverage: bool = True,
    max_lib_guard: float = 0.70,
) -> EligibilityResult:
    if rec.bypass_or_cutoff:
        return EligibilityResult(eligible_primary=False, eligible_admission_pos26=False, reason="bypass_or_cutoff")
    if rec.tier != 1:
        return EligibilityResult(
            eligible_primary=False,
            eligible_admission_pos26=False,
            reason=f"tier_{rec.tier}",
        )
    if not math.isfinite(rec.max_lib_full_pool) or rec.max_lib_full_pool >= max_lib_guard:
        return EligibilityResult(eligible_primary=False, eligible_admission_pos26=False, reason="high_library_match")

    n_u = len(rec.union_connectivity_keys)
    n_r = sum(not m for m in rec.union_arm_d_mask)
    n_d = n_u - n_r
    if n_d <= 0 or rec.arm_d0_key is None:
        return EligibilityResult(eligible_primary=False, eligible_admission_pos26=False, reason="no_arm_d_candidate")
    if rec.union_connectivity_keys[n_r] != rec.arm_d0_key:
        return EligibilityResult(
            eligible_primary=False,
            eligible_admission_pos26=False,
            reason="misaligned_d0_identity",
        )

    if rec.gate_is_cbw_echo or rec.d0_is_cbw_echo:
        return EligibilityResult(
            eligible_primary=False,
            eligible_admission_pos26=False,
            reason="cbw_echo",
            d0_key=rec.arm_d0_key,
        )
    if rec.d0_is_crossover is None or rec.d0_in_wr1 is None or rec.d0_in_fp4 is None:
        return EligibilityResult(
            eligible_primary=False,
            eligible_admission_pos26=False,
            reason="unresolved_echo_metadata",
            d0_key=rec.arm_d0_key,
        )
    echo_applicable = (not rec.d0_is_crossover) and bool(rec.d0_in_wr1) and (not bool(rec.d0_in_fp4))
    if echo_applicable:
        if rec.d0_is_cbw_echo is None:
            return EligibilityResult(
                eligible_primary=False,
                eligible_admission_pos26=False,
                reason="unresolved_echo_flag",
                d0_key=rec.arm_d0_key,
            )
        if require_seed_score_coverage and (
            not rec.d0_cbw_seed_covered or not math.isfinite(rec.d0_cbw_max_tan) or not math.isfinite(rec.d0_dec_net)
        ):
            return EligibilityResult(
                eligible_primary=False,
                eligible_admission_pos26=False,
                reason="unresolved_echo_seed_coverage",
                d0_key=rec.arm_d0_key,
            )

    emitted = rec.final_emitted_keys
    if len(set(emitted)) != len(emitted):
        return EligibilityResult(
            eligible_primary=False,
            eligible_admission_pos26=False,
            reason="duplicate_emitted_keys",
            d0_key=rec.arm_d0_key,
        )
    if len(emitted) < 6:
        return EligibilityResult(
            eligible_primary=False,
            eligible_admission_pos26=False,
            reason="short_emitted_list",
            d0_key=rec.arm_d0_key,
        )

    r_keys = rec.arm_r_keys
    d_keys = rec.arm_d_keys
    if any((ck not in r_keys or ck in d_keys) for ck in emitted[:5]):
        return EligibilityResult(
            eligible_primary=False,
            eligible_admission_pos26=False,
            reason="top5_not_pure_r_prefix",
            d0_key=rec.arm_d0_key,
        )
    if len(rec.arbitrator_ranked_keys) >= 5 and emitted[:5] != rec.arbitrator_ranked_keys[:5]:
        return EligibilityResult(
            eligible_primary=False,
            eligible_admission_pos26=False,
            reason="downstream_top5_conflict",
            d0_key=rec.arm_d0_key,
        )

    prob_by_key = dict(zip(rec.union_connectivity_keys, rec.union_probabilities, strict=True))
    if any(
        (ck in prob_by_key and not math.isfinite(prob_by_key[ck])) or (ck not in r_keys and ck not in d_keys)
        for ck in emitted
    ):
        return EligibilityResult(
            eligible_primary=False,
            eligible_admission_pos26=False,
            reason="missing_or_nonfinite_scores",
            d0_key=rec.arm_d0_key,
        )

    d_rank = rank_of_key(emitted, rec.arm_d0_key)
    if d_rank is None:
        if (
            len(emitted) == 25
            and math.isfinite(prob_by_key.get(rec.arm_d0_key, math.nan))
            and all((ck in r_keys and ck not in d_keys) for ck in emitted)
        ):
            return EligibilityResult(
                eligible_primary=False,
                eligible_admission_pos26=True,
                reason="d0_absent_top25_admission_diag",
                d0_key=rec.arm_d0_key,
                d0_emitted_rank=26,
            )
        return EligibilityResult(
            eligible_primary=False,
            eligible_admission_pos26=False,
            reason="d0_absent_top25",
            d0_key=rec.arm_d0_key,
        )

    if d_rank <= 5:
        return EligibilityResult(
            eligible_primary=False,
            eligible_admission_pos26=False,
            reason="d0_already_top5",
            d0_key=rec.arm_d0_key,
            d0_emitted_rank=d_rank,
        )

    if any((ck not in r_keys or ck in d_keys) for ck in emitted[: d_rank - 1]):
        return EligibilityResult(
            eligible_primary=False,
            eligible_admission_pos26=False,
            reason="non_r_ahead_of_d0",
            d0_key=rec.arm_d0_key,
            d0_emitted_rank=d_rank,
        )

    if not math.isfinite(prob_by_key.get(rec.arm_d0_key, math.nan)):
        return EligibilityResult(
            eligible_primary=False,
            eligible_admission_pos26=False,
            reason="missing_d0_probability",
            d0_key=rec.arm_d0_key,
            d0_emitted_rank=d_rank,
        )

    return EligibilityResult(
        eligible_primary=True,
        eligible_admission_pos26=False,
        reason="eligible",
        d0_key=rec.arm_d0_key,
        d0_emitted_rank=d_rank,
    )


def _reward_u(rank_1based: int) -> float:
    return (1.0 / rank_1based) if 1 <= rank_1based <= 25 else 0.0


def compute_three_action_gains(
    emitted_probs: Sequence[float],
    d_rank: int,
    p_d: float,
) -> tuple[float, float]:
    """Compute exact `(gain_2, gain_1)` for pulling D1 from 1-based rank `d_rank` (`6..25` or `26`)."""
    if not (6 <= d_rank <= 26):
        raise ValueError(f"d_rank must lie in 6..26, got {d_rank}")
    needed = min(25, d_rank)
    if len(emitted_probs) < needed:
        raise ValueError(f"Need at least {needed} emitted probabilities, got {len(emitted_probs)}")
    displaced_cost = 0.0
    for rk in range(2, d_rank):
        p_i = float(emitted_probs[rk - 1])
        displaced_cost += p_i * (_reward_u(rk) - _reward_u(rk + 1))
    gain_2 = float(p_d) * (_reward_u(2) - _reward_u(d_rank)) - displaced_cost
    p_1 = float(emitted_probs[0])
    gain_1 = gain_2 + (float(p_d) - p_1) / 2.0
    return gain_2, gain_1


def select_three_action(
    gain_2: float,
    gain_1: float,
    *,
    allow_first: bool = True,
) -> PromotionAction:
    """Apply exact tie rules: keep ties with parent; prefer second on positive tie; compare jointly."""
    if not math.isfinite(gain_2) or not math.isfinite(gain_1):
        return "keep"
    if not allow_first:
        return "second" if gain_2 > 0.0 else "keep"
    if gain_2 <= 0.0 and gain_1 <= 0.0:
        return "keep"
    if gain_1 > gain_2 and gain_1 > 0.0:
        return "first"
    if gain_2 > 0.0:
        return "second"
    return "keep"


def apply_promotion_action(
    emitted_keys: Sequence[str],
    d0_key: str,
    d_rank: int,
    action: PromotionAction,
) -> tuple[str, ...]:
    """Return new Top-25 key tuple after moving `d0_key` from `d_rank` (`6..25` or `26`) to `1` or `2`."""
    keys = list(emitted_keys[:25])
    if action == "keep":
        return tuple(keys)
    target_idx = 0 if action == "first" else 1
    if 6 <= d_rank <= 25:
        if keys[d_rank - 1] != d0_key:
            raise ValueError(f"Expected d0_key {d0_key!r} at 1-based rank {d_rank}, got {keys[d_rank - 1]!r}")
        item = keys.pop(d_rank - 1)
        keys.insert(target_idx, item)
        return tuple(keys)
    if d_rank == 26:
        if d0_key in keys:
            raise ValueError(f"d0_key {d0_key!r} already in Top-25 for admission d_rank=26")
        keys.insert(target_idx, d0_key)
        return tuple(keys[:25])
    raise ValueError(f"Unsupported d_rank={d_rank}")


def decide_query_action(
    rec: CapturedQueryRecord,
    *,
    use_conservative: bool = True,
    allow_first: bool = True,
    allow_admission_pos26: bool = False,
    custom_probs_by_key: Mapping[str, float] | None = None,
    require_seed_score_coverage: bool = True,
) -> tuple[EligibilityResult, PromotionAction, float, float]:
    """Evaluate eligibility and pick `(elig, action, gain_2, gain_1)` using ONLY serving fields."""
    elig = evaluate_tier1_eligibility(rec, require_seed_score_coverage=require_seed_score_coverage)
    is_elig = elig.eligible_primary or (allow_admission_pos26 and elig.eligible_admission_pos26)
    if not is_elig or elig.d0_key is None or elig.d0_emitted_rank is None:
        return elig, "keep", 0.0, 0.0

    if custom_probs_by_key is not None:
        prob_by_key = custom_probs_by_key
    elif use_conservative:
        _, probs_low = conservative_union_probabilities(rec)
        prob_by_key = dict(zip(rec.union_connectivity_keys, probs_low.tolist(), strict=True))
    else:
        prob_by_key = dict(zip(rec.union_connectivity_keys, rec.union_probabilities, strict=True))

    emitted_probs = [float(prob_by_key.get(ck, 0.0)) for ck in rec.final_emitted_keys]
    p_d = float(prob_by_key.get(elig.d0_key, 0.0))
    if not math.isfinite(p_d) or any(not math.isfinite(x) for x in emitted_probs):
        return elig, "keep", 0.0, 0.0

    g2, g1 = compute_three_action_gains(emitted_probs, elig.d0_emitted_rank, p_d)
    action = select_three_action(g2, g1, allow_first=allow_first)
    return elig, action, g2, g1
