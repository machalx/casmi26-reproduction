"""CASMI neon fusion fit."""

from __future__ import annotations

import argparse
import inspect
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ConfigDict, Field

from cli import neon_astra_replay as replay
from cli.s111astra_inputs import CORRECTION, SERVED_CORRECTION_SHA256
from cli.s111astra_replay import DEV
from src.candidates import neon_fusion as neon_fusion_mod
from src.candidates.neon_fusion import (
    ARM_R_SEL1_COLUMNS,
    FALSE_LIB_GATE_COLUMNS,
    PI_D_CAL_COLUMNS,
    NeonFusionRuntime,
    NeonFusionSpec,
    arm_r_sel_features,
    false_lib_gate_features,
    neon_vote_features,
    pi_d_cal_features,
    within_arm_d_pair_features,
)
from src.candidates.repository.selector_rank_correction_repository import SelectorRankCorrectionRepository
from src.candidates.wide_v6_arbitrator import WideV6ArbitratorRuntime
from src.common.content_hash import file_sha256
from src.common.datamodels import FrozenModel
from src.common.settings import AppSettings
from src.evaluation.b_panel import panel_fold


from src.pipeline.submission.privacy_check import check_text_privacy
from src.pipeline.factory import named_profile

PROFILE = named_profile("s111astra-e")
PROFILE_F = named_profile("s111astra-f")
PROFILE_S117 = named_profile("s117-super-engine")

EXPECTED_DEV_ROWS = 4538
FEATURE_ATOL = 1e-10
FEATURE_RTOL = 1e-10
DEFAULT_BATCH = 6
DEFAULT_OUTPUT_NAME = PROFILE.selector_rank_correction
DEFAULT_OUTPUT_NAME_T3 = PROFILE_F.selector_rank_correction
DEFAULT_OUTPUT_NAME_S117 = PROFILE_S117.selector_rank_correction
SUPPORTED_BATCHES = tuple(range(1, 19))
DEFAULT_RUN_BY_BATCH: Mapping[int, str] = {i: f"NEON-ASTRA-B{i}" for i in SUPPORTED_BATCHES}
_KNOWN_FEATURE_MATRIX_KEYS = frozenset(
    {
        "vote_feature_matrix",
        "pi_d_feature_matrix",
        "arm_r_feature_matrix",
        "false_lib_gate_feature_matrix",
        "arm_d_rerank_feature_matrix",
        "arm_r_cons_feature_matrix",
    }
)


def default_output_name_for_batch(batch: int) -> str:
    """Return default serving correction name (`s111astra-e` B1..6, `s111astra-f` B7..12, `s117` B13..18)."""
    if batch >= 13:
        return DEFAULT_OUTPUT_NAME_S117
    return DEFAULT_OUTPUT_NAME_T3 if batch >= 7 else DEFAULT_OUTPUT_NAME


class BatchFitArtifacts(FrozenModel):
    """Fold OOF specs (for full-dev replay verification) + full non-eval `{0, 1, 2}` serving spec."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    oof_specs: dict[int, NeonFusionSpec]
    serving_spec: NeonFusionSpec
    vote_feature_matrix: np.ndarray | None = None
    pi_d_feature_matrix: np.ndarray | None = None
    arm_r_feature_matrix: np.ndarray | None = None
    false_lib_gate_feature_matrix: np.ndarray | None = None
    arm_d_rerank_feature_matrix: np.ndarray | None = None
    arm_r_cons_feature_matrix: np.ndarray | None = None
    extra_feature_matrices: Mapping[str, np.ndarray] = Field(default_factory=dict)


def assert_dev_bundle_hygiene(df: pd.DataFrame, *, expected_rows: int = EXPECTED_DEV_ROWS) -> None:
    """Verify frozen dev-fold roster `{0, 1, 2}`, exact answer-key folds, and zero eval-only overlap."""
    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} dev rows, found {len(df)}")
    if not set(df["panel_fold"].unique()).issubset(set(DEV)):
        raise ValueError(f"Unexpected folds outside DEV {DEV}: {sorted(df['panel_fold'].unique())}")
    if "outer_fold" in df.columns and not (df["outer_fold"] == df["panel_fold"]).all():
        raise ValueError("outer_fold and panel_fold disagree on dev roster")
    if not (df["true_ck"].map(panel_fold) == df["panel_fold"]).all():
        raise ValueError("true_ck connectivity fold disagrees with panel_fold")
    if "is_fresh250" in df.columns and bool(df["is_fresh250"].any()):
        raise ValueError("HYGIENE VIOLATION: fresh250 row present in dev roster")
    eval_keys = set(df.loc[df["is_eval_only"], "true_ck"])
    train_keys = set(df.loc[~df["is_eval_only"], "true_ck"])
    if eval_keys & train_keys:
        raise ValueError("HYGIENE VIOLATION: evaluation-only connectivity key present in training")
    if "t1" in replay.TRAIN_SPLITS:
        raise ValueError("HYGIENE VIOLATION: duplicate t1 split present in TRAIN_SPLITS")


def assert_serving_train_hygiene(df: pd.DataFrame, train_mask: np.ndarray) -> None:
    """Assert full `{0, 1, 2}` serving fit strictly excludes `is_eval_only`, duplicate `t1`, and sealed folds."""
    if not bool(train_mask.any()):
        raise ValueError("Serving training mask is empty")
    if bool((train_mask & df["is_eval_only"].to_numpy()).any()):
        raise ValueError("HYGIENE VIOLATION: is_eval_only row present in serving fit")
    if bool((train_mask & df["split"].eq("t1").to_numpy()).any()):
        raise ValueError("HYGIENE VIOLATION: duplicate t1 row present in serving fit")
    if not set(df.loc[train_mask, "panel_fold"].unique()).issubset(set(DEV)):
        raise ValueError("HYGIENE VIOLATION: non-dev fold present in serving fit")
    if set(df.loc[train_mask, "true_ck"]) & set(df.loc[df["is_eval_only"], "true_ck"]):
        raise ValueError("HYGIENE VIOLATION: serving training connectivity key overlaps is_eval_only")


def _call_vote_features(
    res: Any,
    sig: Mapping[str, Any],
    d1s: Any,
    spec: NeonFusionSpec,
) -> np.ndarray:
    """Extract live vote feature row matching `spec.vote_model.columns` (compatible across Batches 1-3)."""
    kwargs: dict[str, Any] = {"use_unified_fg2_mean": spec.vote_config.use_unified_fg2_mean}
    sig_params = inspect.signature(neon_vote_features).parameters
    if "columns" in sig_params:
        kwargs["columns"] = spec.vote_model.columns
    return np.asarray(neon_vote_features(res, sig, d1s, **kwargs), dtype=np.float64)


def _call_pi_d_features(
    res: Any,
    sig: Mapping[str, Any],
    d1s: Any,
    spec: NeonFusionSpec,
) -> np.ndarray:
    """Extract live `pi_D` feature row matching `spec.pi_d_cal.columns` (12-col B1 or 40-col B2/B3)."""
    assert spec.pi_d_cal is not None
    cols = spec.pi_d_cal.columns
    if cols == PI_D_CAL_COLUMNS:
        return np.asarray(
            pi_d_cal_features(res, sig, d1s, use_unified_fg2_mean=spec.vote_config.use_unified_fg2_mean),
            dtype=np.float64,
        )
    if cols == spec.vote_model.columns:
        return _call_vote_features(res, sig, d1s, spec)
    sig_params = inspect.signature(neon_vote_features).parameters
    if "columns" in sig_params:
        return np.asarray(
            neon_vote_features(
                res,
                sig,
                d1s,
                use_unified_fg2_mean=spec.vote_config.use_unified_fg2_mean,
                columns=cols,
            ),
            dtype=np.float64,
        )
    raise ValueError(f"Unsupported CalibratedPiDSpec columns: {cols[:4]}")


def _call_arm_r_features(
    res: Any,
    sig: Mapping[str, Any],
    r1_cand: Any,
    sel_cand: Any,
    spec: NeonFusionSpec,
) -> np.ndarray | None:
    """Extract live Arm-R SelR1 feature row matching `spec.arm_r_leg.model.columns` (Batches 3-6)."""
    assert spec.arm_r_leg is not None
    cols = spec.arm_r_leg.model.columns
    sig_params = inspect.signature(arm_r_sel_features).parameters
    if "columns" in sig_params:
        return np.asarray(arm_r_sel_features(res, sig, r1_cand, sel_cand, columns=cols), dtype=np.float64)
    if cols == ARM_R_SEL1_COLUMNS:
        return np.asarray(arm_r_sel_features(res, sig, r1_cand, sel_cand), dtype=np.float64)
    return None


def _call_arm_d_rerank_features(
    res: Any,
    challenger_index: int,
    arm_d_map: Mapping[str, Any],
    spec: NeonFusionSpec,
) -> np.ndarray:
    """Extract live within-Arm-D pairwise feature row matching `spec.arm_d_rerank.model.columns`."""
    assert spec.arm_d_rerank is not None
    kwargs: dict[str, Any] = {"use_unified_fg2_mean": spec.arm_d_rerank.use_unified_fg2_mean}
    sig_params = inspect.signature(within_arm_d_pair_features).parameters
    if "columns" in sig_params:
        kwargs["columns"] = spec.arm_d_rerank.model.columns
    return np.asarray(within_arm_d_pair_features(res, challenger_index, arm_d_map, **kwargs), dtype=np.float64)


def _call_arm_r_cons_features(
    res: Any,
    sig: Mapping[str, Any],
    arm_d_map: Mapping[str, Any] | None,
    spec: NeonFusionSpec,
) -> np.ndarray | None:
    """Extract live Batch 7+ Arm-R consensus features if `arm_r_cons_features` is defined on `neon_fusion`."""
    fn = getattr(neon_fusion_mod, "arm_r_cons_features", None)
    if fn is None:
        return None
    sig_params = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {}
    if "arm_d_signals" in sig_params:
        kwargs["arm_d_signals"] = arm_d_map
    if "spec" in sig_params:
        kwargs["spec"] = spec
    return np.asarray(fn(res, sig, **kwargs), dtype=np.float64)


def build_batch_artifacts(
    bundle: dict[str, Any],
    *,
    batch: int,
    extra_judge_reorder: Any | None = None,
    extra_judge_scores: Sequence[Mapping[str, Mapping[str, tuple[float, float]]]] | None = None,
) -> BatchFitArtifacts:
    """Delegate batch OOF + full-dev serving fit directly to `cli.neon_astra_replay.build_export_artifacts`."""
    assert_dev_bundle_hygiene(bundle["df"])
    kwargs: dict[str, Any] = {"batch": batch}
    if extra_judge_reorder is not None:
        kwargs["extra_judge_reorder"] = extra_judge_reorder
    if extra_judge_scores is not None:
        kwargs["extra_judge_scores"] = extra_judge_scores
    raw = replay.build_export_artifacts(bundle, **kwargs)
    if isinstance(raw, BatchFitArtifacts):
        return raw
    extra_matrices = {
        k: np.asarray(v)
        for k, v in raw.items()
        if k.endswith("_feature_matrix") and k not in _KNOWN_FEATURE_MATRIX_KEYS and v is not None
    }
    return BatchFitArtifacts(
        oof_specs=raw["oof_specs"],
        serving_spec=raw["serving_spec"],
        vote_feature_matrix=raw.get("vote_feature_matrix"),
        pi_d_feature_matrix=raw.get("pi_d_feature_matrix"),
        arm_r_feature_matrix=raw.get("arm_r_feature_matrix"),
        false_lib_gate_feature_matrix=raw.get("false_lib_gate_feature_matrix"),
        arm_d_rerank_feature_matrix=raw.get("arm_d_rerank_feature_matrix"),
        arm_r_cons_feature_matrix=raw.get("arm_r_cons_feature_matrix"),
        extra_feature_matrices=extra_matrices,
    )


def load_expected_rankings(runs_dir: Path, expected_run: str, panels: pd.Series) -> pd.DataFrame:
    """Load and validate unique `(panel, ck)` saved rankings from a kept validation run."""
    frames: list[pd.DataFrame] = []
    for panel in sorted(panels.unique()):
        order_path = runs_dir / expected_run / panel / "connectivity_order.parquet"
        if not order_path.exists():
            raise FileNotFoundError(f"Missing saved rankings for {expected_run}/{panel}: {order_path}")
        frames.append(pd.read_parquet(order_path).assign(panel=panel))
    expected = pd.concat(frames, ignore_index=True).set_index(["panel", "ck"])
    if not expected.index.is_unique:
        raise ValueError(f"Duplicate (panel, ck) entries in saved run {expected_run!r}")
    return expected


def _resolve_arm_d_map(
    res: Any,
    arm_d_item: Mapping[str, Any] | Any | None,
) -> Mapping[str, Any] | None:
    """Normalize either a per-candidate Arm-D signal mapping or a single leader signal into a mapping."""
    if arm_d_item is None:
        return None
    if isinstance(arm_d_item, Mapping):
        return arm_d_item
    if res.union.arm_d:
        return {res.union.arm_d[0].smiles: arm_d_item}
    return None


def _resolve_d1_from_item(res: Any, arm_d_item: Mapping[str, Any] | Any | None) -> Any | None:
    if arm_d_item is None:
        return None
    if isinstance(arm_d_item, Mapping):
        if res.union.arm_d:
            return arm_d_item.get(res.union.arm_d[0].smiles)
        return None
    return arm_d_item


def verify_oof_replay(
    bundle: dict[str, Any],
    oof_specs: Mapping[int, NeonFusionSpec],
    *,
    expected_run: str,
    runs_dir: Path,
    vote_feature_matrix: np.ndarray | None = None,
    pi_d_feature_matrix: np.ndarray | None = None,
    arm_r_feature_matrix: np.ndarray | None = None,
    false_lib_gate_feature_matrix: np.ndarray | None = None,
    arm_d_rerank_feature_matrix: np.ndarray | None = None,
    arm_r_cons_feature_matrix: np.ndarray | None = None,
    extra_feature_matrices: Mapping[str, np.ndarray] | None = None,
    extra_judge_scores: Sequence[Mapping[str, Mapping[str, tuple[float, float]]]] | None = None,
    atol: float = FEATURE_ATOL,
    rtol: float = FEATURE_RTOL,
) -> dict[str, int]:
    """Run JSON-round-tripped `NeonFusionRuntime.apply` on every dev row and assert exact parity."""
    df = bundle["df"]
    results = bundle["results"]
    selectors = bundle["selectors"]
    signals = bundle["signals"]
    arm_d_items = bundle["arm_d_signals"] if "arm_d_signals" in bundle else bundle["d1_signals"]
    tails = bundle["tails"]

    expected = load_expected_rankings(runs_dir, expected_run, df["panel"])
    if len(expected) != len(df):
        raise ValueError(f"Saved run {expected_run!r} has {len(expected)} rows, expected {len(df)}")

    for name, mat in (
        ("arm_d_rerank_feature_matrix", arm_d_rerank_feature_matrix),
        ("arm_r_cons_feature_matrix", arm_r_cons_feature_matrix),
        *((extra_feature_matrices or {}).items()),
    ):
        if mat is not None and len(mat) != len(df):
            raise ValueError(f"Optional feature matrix {name!r} has {len(mat)} rows, expected {len(df)}")

    runtimes: dict[int, NeonFusionRuntime] = {}
    round_tripped_specs: dict[int, NeonFusionSpec] = {}
    for fold in DEV:
        if fold not in oof_specs:
            raise ValueError(f"Missing OOF NeonFusionSpec for fold {fold}")
        spec_rt = NeonFusionSpec.model_validate(oof_specs[fold].model_dump(mode="json"))
        if spec_rt != oof_specs[fold]:
            raise ValueError(f"Fold {fold} NeonFusionSpec did not survive JSON round-trip")
        round_tripped_specs[fold] = spec_rt
        runtimes[fold] = NeonFusionRuntime(spec_rt)

    matched = 0
    feature_checked = 0
    pi_d_checked = 0
    arm_r_checked = 0
    false_lib_checked = 0
    false_lib_live_checked = 0
    arm_d_rerank_checked = 0
    arm_r_cons_checked = 0
    rank1_changed = 0
    admitted = 0
    folds = df["panel_fold"].to_numpy()
    panels = df["panel"].to_numpy()
    true_cks = df["true_ck"].to_numpy()
    mids = df["molecule_id"].to_numpy()
    has_mh_arr = df["has_mh"].to_numpy().astype(bool) if "has_mh" in df.columns else np.ones(len(df), dtype=bool)

    for i, (res, sel, sig, d_item, tail) in enumerate(
        zip(results, selectors, signals, arm_d_items, tails, strict=True)
    ):
        fold = int(folds[i])
        spec = round_tripped_specs[fold]
        arm_d_map = _resolve_arm_d_map(res, d_item)
        d1s = _resolve_d1_from_item(res, d_item)
        if spec.false_lib_gate is not None:
            live_fl_row, live_has_lib = false_lib_gate_features(
                res,
                sig,
                min_library_score=spec.false_lib_gate.min_library_score,
            )
            if live_fl_row.shape != (len(FALSE_LIB_GATE_COLUMNS),) or not bool(np.all(np.isfinite(live_fl_row))):
                raise ValueError(f"Invalid false-lib gate features at row {i} ({panels[i]}/{mids[i]})")
            if live_has_lib:
                false_lib_live_checked += 1
                if false_lib_gate_feature_matrix is not None:
                    np.testing.assert_allclose(
                        live_fl_row,
                        false_lib_gate_feature_matrix[i],
                        atol=atol,
                        rtol=rtol,
                        err_msg=f"False-lib gate feature parity failed at row {i} ({panels[i]}/{mids[i]})",
                    )
                    false_lib_checked += 1
        elif false_lib_gate_feature_matrix is not None:
            live_fl_row, live_has_lib = false_lib_gate_features(res, sig)
            if live_has_lib:
                np.testing.assert_allclose(
                    live_fl_row,
                    false_lib_gate_feature_matrix[i],
                    atol=atol,
                    rtol=rtol,
                    err_msg=f"False-lib gate feature parity failed at row {i} ({panels[i]}/{mids[i]})",
                )
                false_lib_checked += 1

        has_valid_vote_inputs = bool(
            res.union.arm_r and res.union.arm_d and all(c.smiles in sig for c in res.union.arm_r)
        )
        if vote_feature_matrix is not None and has_valid_vote_inputs:
            live_vote_row = _call_vote_features(res, sig, d1s, spec)
            np.testing.assert_allclose(
                live_vote_row,
                vote_feature_matrix[i],
                atol=atol,
                rtol=rtol,
                err_msg=f"Vote feature parity failed at row {i} ({panels[i]}/{mids[i]})",
            )
            feature_checked += 1
        if (
            pi_d_feature_matrix is not None
            and spec.pi_d_cal is not None
            and res.union.arm_r
            and res.union.arm_d
            and (spec.pi_d_cal.columns == PI_D_CAL_COLUMNS or has_valid_vote_inputs)
        ):
            live_pi_row = _call_pi_d_features(res, sig, d1s, spec)
            np.testing.assert_allclose(
                live_pi_row,
                pi_d_feature_matrix[i],
                atol=atol,
                rtol=rtol,
                err_msg=f"pi_D feature parity failed at row {i} ({panels[i]}/{mids[i]})",
            )
            pi_d_checked += 1
        if (
            arm_r_feature_matrix is not None
            and spec.arm_r_leg is not None
            and res.union.arm_r
            and sel
            and res.union.arm_r[0].smiles != sel[0]
            and res.union.arm_r[0].smiles in sig
            and sel[0] in sig
        ):
            sel_cand = next((c for c in res.union.arm_r[1:] if c.smiles == sel[0]), None)
            if sel_cand is not None:
                live_arm_r_row = _call_arm_r_features(res, sig, res.union.arm_r[0], sel_cand, spec)
                if live_arm_r_row is not None:
                    np.testing.assert_allclose(
                        live_arm_r_row,
                        arm_r_feature_matrix[i],
                        atol=atol,
                        rtol=rtol,
                        err_msg=f"Arm-R feature parity failed at row {i} ({panels[i]}/{mids[i]})",
                    )
                    arm_r_checked += 1

        if (
            arm_d_rerank_feature_matrix is not None
            and spec.arm_d_rerank is not None
            and arm_d_map is not None
            and len(res.union.arm_d) >= 2
        ):
            expected_ad = np.asarray(arm_d_rerank_feature_matrix[i], dtype=np.float64)
            if bool(np.all(np.isfinite(expected_ad))):
                live_ad_row = _call_arm_d_rerank_features(res, 1, arm_d_map, spec)
                np.testing.assert_allclose(
                    live_ad_row,
                    expected_ad,
                    atol=atol,
                    rtol=rtol,
                    err_msg=f"Arm-D rerank feature parity failed at row {i} ({panels[i]}/{mids[i]})",
                )
                arm_d_rerank_checked += 1

        if arm_r_cons_feature_matrix is not None:
            expected_arc = np.asarray(arm_r_cons_feature_matrix[i], dtype=np.float64)
            if bool(np.all(np.isfinite(expected_arc))):
                live_arc_row = _call_arm_r_cons_features(res, sig, arm_d_map, spec)
                if live_arc_row is not None:
                    np.testing.assert_allclose(
                        live_arc_row,
                        expected_arc,
                        atol=atol,
                        rtol=rtol,
                        err_msg=f"Arm-R consensus feature parity failed at row {i} ({panels[i]}/{mids[i]})",
                    )
                arm_r_cons_checked += 1

        ej_i = extra_judge_scores[i] if extra_judge_scores is not None else None
        if spec.uses_adduct_flag:
            after = runtimes[fold].apply(
                res, sig, sel, arm_d_signals=arm_d_map, extra_judge_scores=ej_i, has_mh=bool(has_mh_arr[i])
            )
        else:
            after = runtimes[fold].apply(res, sig, sel, arm_d_signals=arm_d_map, extra_judge_scores=ej_i)
        final = list(dict.fromkeys((*after.ranked_keys, *tail)))[:25]
        if len(final) != len(set(final)):
            raise ValueError(f"Duplicate connectivity key in output at row {i} ({panels[i]}/{mids[i]})")

        kept = expected.loc[(str(panels[i]), str(true_cks[i]))]
        expected_keys = list(kept.ordered_keys)
        if final != expected_keys:
            raise ValueError(
                f"Ordered-keys mismatch at row {i} ({panels[i]}/{mids[i]}): "
                f"got[:5]={final[:5]} != expected[:5]={expected_keys[:5]}"
            )
        matched += 1
        if res.ranked_keys and final and final[0] != res.ranked_keys[0]:
            rank1_changed += 1
            if final[0] not in res.ranked_keys:
                admitted += 1

    print(
        f"[Replay Parity] Matched {expected_run}: {matched}/{len(df)} exact top-25 orders "
        f"(vote_features<={atol:.0e}: {feature_checked}, pi_d_features<={atol:.0e}: {pi_d_checked}, "
        f"arm_r_features<={atol:.0e}: {arm_r_checked}, false_lib_features<={atol:.0e}: {false_lib_checked} "
        f"[live_has_lib={false_lib_live_checked}], arm_d_rerank_features<={atol:.0e}: {arm_d_rerank_checked}, "
        f"arm_r_cons_features<={atol:.0e}: {arm_r_cons_checked}, "
        f"rank1_changed={rank1_changed}, admitted={admitted})"
    )
    return {
        "matched": matched,
        "feature_checked": feature_checked,
        "pi_d_checked": pi_d_checked,
        "arm_r_checked": arm_r_checked,
        "false_lib_checked": false_lib_checked,
        "false_lib_live_checked": false_lib_live_checked,
        "arm_d_rerank_checked": arm_d_rerank_checked,
        "arm_r_cons_checked": arm_r_cons_checked,
        "rank1_changed": rank1_changed,
        "admitted": admitted,
    }


def export_sanitized_correction(
    view: Path,
    spec: NeonFusionSpec,
    *,
    output_name: str = PROFILE.selector_rank_correction,
    parent_correction: Path = CORRECTION,
    expected_parent_sha256: str = SERVED_CORRECTION_SHA256,
) -> tuple[Path, str, int]:
    """Embed `NeonFusionSpec` into the sanitized S113 serving correction and verify cold reload."""
    parent_path = view / parent_correction
    if not parent_path.exists():
        raise FileNotFoundError(f"Missing parent serving correction: {parent_path}")
    actual_sha = file_sha256(parent_path)
    if actual_sha != expected_parent_sha256:
        raise ValueError(
            f"Expected frozen S113 serving correction SHA-256 {expected_parent_sha256}, got {actual_sha}"
        )

    fields = json.loads(parent_path.read_bytes())
    if fields.get("training_keys") != [] or fields.get("serving_only") is not True:
        raise ValueError("Unsafe serving correction: expected training_keys == [] and serving_only is True")
    wide_v6 = fields.get("wide_v6")
    if not isinstance(wide_v6, dict):
        raise ValueError("Parent serving correction is missing wide_v6 section")

    clean_spec = NeonFusionSpec.model_validate(spec.model_dump(mode="json"))
    wide_v6["neon_fusion"] = clean_spec.model_dump(mode="json")

    repository = SelectorRankCorrectionRepository(view)
    path = repository.path(output_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    content_str = json.dumps(fields, indent=1) + "\n"
    privacy_findings = check_text_privacy(path.name, content_str)
    if privacy_findings:
        raise ValueError(f"Privacy audit failed on {path.name}: {privacy_findings[:3]}")
    content = content_str.encode("utf-8")
    if not path.exists():
        with path.open("xb") as target:
            target.write(content)
    elif path.read_bytes() != content:
        raise ValueError(f"Refusing to overwrite an existing different correction at {path}")

    parent_has_astra_vote = "astra_vote" in wide_v6 and wide_v6["astra_vote"] is not None
    try:
        repository.load(output_name, allow_serving_only=False)
    except ValueError:
        pass
    else:
        raise ValueError("Exported serving correction failed serving_only=True privacy lock on reload")

    fitted = repository.load(output_name, allow_serving_only=True)
    if fitted.training_keys:
        raise ValueError("Exported serving correction leaked non-empty training_keys")
    if fitted.wide_v6 is None:
        raise ValueError("Exported serving correction lost wide_v6 section on reload")
    if (fitted.wide_v6.astra_vote is not None) != parent_has_astra_vote:
        raise ValueError("Exported serving correction unexpectedly altered wide_v6.astra_vote")
    reloaded_neon = getattr(fitted.wide_v6, "neon_fusion", None)
    if reloaded_neon != clean_spec:
        raise ValueError("Serving NeonFusionSpec did not survive cold reload")
    arb_runtime = WideV6ArbitratorRuntime(fitted.wide_v6)
    if arb_runtime.neon_fusion is None or arb_runtime.neon_fusion.spec != clean_spec:
        raise ValueError("WideV6ArbitratorRuntime did not instantiate matching NeonFusionRuntime on cold reload")
    if clean_spec.false_lib_gate is not None and arb_runtime.neon_fusion.false_lib_gate_classifier is None:
        raise ValueError("WideV6ArbitratorRuntime did not instantiate false_lib_gate_classifier on cold reload")

    out_sha = file_sha256(path)
    size_bytes = path.stat().st_size
    print(
        f"Serving correction {path.name} ({size_bytes:,} bytes, {size_bytes / 1_048_576:.2f} MiB) "
        f"sha256={out_sha} privacy_findings=0 "
        f"[vote_cols={len(clean_spec.vote_model.columns)}, "
        f"pi_d={len(clean_spec.pi_d_cal.columns) if clean_spec.pi_d_cal else 0}f, "
        f"false_lib_gate={clean_spec.false_lib_gate is not None}, "
        f"arm_d_rerank={clean_spec.arm_d_rerank is not None}, "
        f"emrr={bool(clean_spec.emrr and clean_spec.emrr.enabled)}, "
        f"arm_r_leg={clean_spec.arm_r_leg is not None}, "
        f"extra_judge={clean_spec.extra_judge_reorder.aliases if clean_spec.extra_judge_reorder else None}, "
        f"duel_veto={clean_spec.tier1_duel_veto_threshold}, "
        f"head_veto={clean_spec.tier1_head_veto_threshold}]"
    )
    return path, out_sha, size_bytes


def export_twin_dev_correction(
    source_data_dir: Path,
    dest_data_dir: Path,
    spec: NeonFusionSpec,
    dev_training_keys: Sequence[str],
    *,
    output_name: str,
    parent_correction: Path = CORRECTION,
) -> tuple[Path, str, int]:
    """Export held-out dev `{0,1,2}` twin correction preserving dev `training_keys` for sealed `{3,4}` confirmation."""
    parent_path = source_data_dir / parent_correction
    if not parent_path.exists():
        raise FileNotFoundError(f"Missing parent twin-dev correction: {parent_path}")
    fields = json.loads(parent_path.read_bytes())
    if "serving_only" in fields:
        raise ValueError("Parent twin-dev correction must NOT carry a serving_only marker")
    parent_keys = list(fields.get("training_keys", []))
    if not parent_keys:
        raise ValueError("Parent twin-dev correction is missing dev training_keys")
    merged_keys = sorted(set(parent_keys) | set(dev_training_keys))
    non_dev = [k for k in merged_keys if panel_fold(k) not in DEV]
    if non_dev:
        raise ValueError(f"HYGIENE VIOLATION: {len(non_dev)} non-dev training_keys in twin-dev export")
    fields["training_keys"] = merged_keys
    wide_v6 = fields.get("wide_v6")
    if not isinstance(wide_v6, dict):
        raise ValueError("Parent twin-dev correction is missing wide_v6 section")

    clean_spec = NeonFusionSpec.model_validate(spec.model_dump(mode="json"))
    wide_v6["neon_fusion"] = clean_spec.model_dump(mode="json")

    repository = SelectorRankCorrectionRepository(dest_data_dir)
    path = repository.path(output_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(fields, indent=1) + "\n").encode("utf-8")
    if not path.exists():
        with path.open("xb") as target:
            target.write(content)
    elif path.read_bytes() != content:
        raise ValueError(f"Refusing to overwrite an existing different twin-dev correction at {path}")

    fitted = repository.load(output_name, allow_serving_only=False)
    if set(fitted.training_keys) != set(merged_keys):
        raise ValueError("Twin-dev training_keys did not survive cold reload")
    if fitted.wide_v6 is None or getattr(fitted.wide_v6, "neon_fusion", None) != clean_spec:
        raise ValueError("Twin-dev NeonFusionSpec did not survive cold reload")
    arb_runtime = WideV6ArbitratorRuntime(fitted.wide_v6)
    if arb_runtime.neon_fusion is None or arb_runtime.neon_fusion.spec != clean_spec:
        raise ValueError("WideV6ArbitratorRuntime failed to load twin-dev NeonFusionRuntime")

    out_sha = file_sha256(path)
    size_bytes = path.stat().st_size
    print(
        f"Twin-dev correction {path.name} ({size_bytes:,} bytes, {size_bytes / 1_048_576:.2f} MiB) "
        f"sha256={out_sha} training_keys={len(merged_keys)} (all folds in {DEV})"
    )
    return path, out_sha, size_bytes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Wide-v6 capture root (contains s111_oof_promotion_capture.parquet)"
    )
    parser.add_argument("view", type=Path, help="Sanitized S113 data view directory")
    parser.add_argument(
        "--batch",
        type=int,
        choices=SUPPORTED_BATCHES,
        default=DEFAULT_BATCH,
        help=f"Neon-Astra batch to verify and export (default: {DEFAULT_BATCH})",
    )
    parser.add_argument(
        "--expected-run",
        type=str,
        default=None,
        help="Saved validation run ID to match bit-identically (default: NEON-ASTRA-B<batch>)",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=None,
        help=(
            f"Output selector rank correction name "
            f"(default: {DEFAULT_OUTPUT_NAME} for batches 1-6, {DEFAULT_OUTPUT_NAME_T3} for batches 7-12)"
        ),
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Validation runs root (default: $CASMI_DATA_DIR/validation/runs)",
    )
    parser.add_argument(
        "--judges-parquet",
        type=Path,
        default=None,
        help="Optional full-union dev judges parquet (`dev_union_judges.parquet`) for 3-judge reorder",
    )
    parser.add_argument(
        "--judge-aliases",
        nargs="+",
        default=["disc", "rtr10"],
        help="Extra judge aliases when `--judges-parquet` is given (default: disc rtr10)",
    )
    parser.add_argument(
        "--twin-dev-output",
        type=str,
        default=None,
        help="Optional twin-dev output name (e.g. b-wide-v6-super-engine-s116-twin-dev)",
    )
    parser.add_argument(
        "--twin-dev-dest",
        type=Path,
        default=None,
        help="Optional destination data_dir for twin-dev output (default: $CASMI_DATA_DIR)",
    )
    args = parser.parse_args(argv)
    if args.output_name is None:
        args.output_name = default_output_name_for_batch(args.batch)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    expected_run = args.expected_run or DEFAULT_RUN_BY_BATCH[args.batch]
    data_dir = AppSettings().data_dir
    runs_dir = args.runs_dir if args.runs_dir is not None else data_dir / "validation/runs"

    load_params = inspect.signature(replay.load_dev_bundle).parameters
    if "load_b2_donors" in load_params:
        bundle = replay.load_dev_bundle(args.root, runs_dir, load_b2_donors=(args.batch >= 2))
    else:
        bundle = replay.load_dev_bundle(args.root, runs_dir)
    assert_dev_bundle_hygiene(bundle["df"])
    replay.verify_dvote_parity(bundle)

    extra_judge_scores = None
    ej_spec = None
    if args.judges_parquet is not None:
        if not args.judges_parquet.exists():
            raise ValueError(f"--judges-parquet not found: {args.judges_parquet}")
        aliases = tuple(args.judge_aliases)
        extra_judge_scores = replay.load_extra_judge_scores(bundle["df"], args.judges_parquet, aliases=aliases)
        ej_spec = replay._default_extra_judge_s116(aliases)

    artifacts = build_batch_artifacts(
        bundle, batch=args.batch, extra_judge_reorder=ej_spec, extra_judge_scores=extra_judge_scores
    )
    verify_oof_replay(
        bundle,
        artifacts.oof_specs,
        expected_run=expected_run,
        runs_dir=runs_dir,
        vote_feature_matrix=artifacts.vote_feature_matrix,
        pi_d_feature_matrix=artifacts.pi_d_feature_matrix,
        arm_r_feature_matrix=artifacts.arm_r_feature_matrix,
        false_lib_gate_feature_matrix=artifacts.false_lib_gate_feature_matrix,
        arm_d_rerank_feature_matrix=artifacts.arm_d_rerank_feature_matrix,
        arm_r_cons_feature_matrix=artifacts.arm_r_cons_feature_matrix,
        extra_feature_matrices=artifacts.extra_feature_matrices,
        extra_judge_scores=extra_judge_scores,
    )
    export_sanitized_correction(args.view, artifacts.serving_spec, output_name=args.output_name)
    if args.twin_dev_output:
        df = bundle["df"]
        tr_mask = (~df["is_eval_only"].to_numpy()) & df["split"].isin(replay.TRAIN_SPLITS).to_numpy()
        assert_serving_train_hygiene(df, tr_mask)
        dev_keys = sorted(set(df.loc[tr_mask, "true_ck"].astype(str).tolist()))
        export_twin_dev_correction(
            data_dir,
            args.twin_dev_dest if args.twin_dev_dest is not None else data_dir,
            artifacts.serving_spec,
            dev_keys,
            output_name=args.twin_dev_output,
        )


if __name__ == "__main__":
    main()
