
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import pandas as pd

from src.candidates.datamodels import PooledCandidate, PoolGroupName
from src.chem.formula import smiles_formula


@lru_cache(maxsize=250_000)
def _cached_smiles_formula(smiles: str) -> str | None:
    return smiles_formula(smiles)


EVIDENCE = ("library_score", "analog_score", "fingerprint_separation_score", "decoder_score")

# pool candidate: the term `towers` (the round-trip encoder's score there), the fragment generator's match, and the
# decoder's score from the formula alone.
WIDE_EVIDENCE = (*EVIDENCE, "tower_score", "fragment_explanation", "decoder_formula_score")
WIDE_NOLIB_EVIDENCE = tuple(score for score in WIDE_EVIDENCE if score != "library_score")
# A fitted correction names the scores it reads by one of these; `s61` is the row S61's model was fitted on.
EVIDENCE_SETS = {
    "s61": EVIDENCE,
    "wide": WIDE_EVIDENCE,
    "wide-v2": WIDE_EVIDENCE,
    "wide-v2-nolib": WIDE_NOLIB_EVIDENCE,
    "wide-v3": WIDE_EVIDENCE,
    "wide-v4": WIDE_EVIDENCE,
    "wide-v4.5": WIDE_EVIDENCE,
    "wide-v5": WIDE_EVIDENCE,
    "wide-v6": WIDE_EVIDENCE,
}
WIDE_V2_SETS = frozenset(("wide-v2", "wide-v2-nolib"))
WIDE_V3_SETS = frozenset(("wide-v3",))
WIDE_V4_SETS = frozenset(("wide-v4",))
WIDE_V4_5_SETS = frozenset(("wide-v4.5",))
WIDE_V5_SETS = frozenset(("wide-v5",))
WIDE_V6_SETS = frozenset(("wide-v6",))
WIDE_V4_FAMILY_SETS = WIDE_V4_SETS | WIDE_V4_5_SETS
WIDE_COMPOSITE_SETS = WIDE_V4_FAMILY_SETS | WIDE_V5_SETS | WIDE_V6_SETS
# `SelectorOrderer` adds `LEAD = 1000.0` to `guard_led` candidates; unguarded scores lie far below 500.0.
GUARD_SCORE_CUTOFF = 500.0
GROUPS = (PoolGroupName.PUBCHEM, PoolGroupName.WRITTEN, PoolGroupName.EDITS)
_EDIT_FALLBACK_GROUPS = frozenset({PoolGroupName.REGIOISOMERS, PoolGroupName.PUBCHEM_EDITS})
_NON_EDIT_GROUPS = frozenset({PoolGroupName.PUBCHEM, PoolGroupName.WRITTEN, PoolGroupName.DATABASE})


def _group_flags(candidates: Sequence[PooledCandidate]) -> np.ndarray:
    """Boolean `[N, len(GROUPS)]` flags; purely generated regioisomer / PubChem-edit candidates map to `EDITS`
    instead of falling through to `DATABASE` (`primary = len(GROUPS)`)."""
    rows = []
    for candidate in candidates:
        groups = candidate.groups
        edit_fallback = bool(groups & _EDIT_FALLBACK_GROUPS) and not (groups & _NON_EDIT_GROUPS)
        rows.append([(group in groups) or (edit_fallback and group == PoolGroupName.EDITS) for group in GROUPS])
    return np.array(rows, dtype=bool)


FORMULA_SIGNALS = (
    "fragment_explanation",
    "tower_score",
    "fingerprint_separation_score",
    "decoder_net",
    "analog_score",
)


def feature_columns(evidence: Sequence[str] = EVIDENCE) -> tuple[str, ...]:
    """The row's columns for the scores of `evidence`: the place, the place inside its group, the group's size and
    flags, then each score raw, standardized over the row's candidates and less its group's best."""
    return (
        "log_place",
        "within_group_log_place",
        "group_count",
        *(group.value for group in GROUPS),
        *(name for score in evidence for name in (score, score + "_z", score + "_group_lead")),
    )


def wide_v2_extra_columns() -> tuple[str, ...]:
    return (
        "decoder_net",
        "decoder_net_z",
        "decoder_net_group_lead",
        "has_fg",
        "formula_count",
        "within_formula_log_place",
        *(f"{signal}_formula_lead" for signal in FORMULA_SIGNALS),
        *(f"{signal}_formula_z" for signal in FORMULA_SIGNALS),
        "formula_best_fg",
        "formula_best_tower",
        "formula_best_fg_z",
        "formula_best_tower_z",
    )


def wide_v3_extra_columns() -> tuple[str, ...]:
    return (
        "selector_score",
        "selector_score_z",
        "selector_score_gap",
        "selector_score_formula_lead",
        "documentation",
        "documentation_z",
        "documentation_formula_lead",
        "is_guard_led",
    )


def feature_columns_for(evidence_set: str) -> tuple[str, ...]:
    """The exact LightGBM feature columns for a named `evidence_set` (`s61`, `wide`, `wide-v2`, `wide-v2-nolib`,
    `wide-v3`, `wide-v4`, `wide-v4.5`, `wide-v5`, `wide-v6`)."""
    if evidence_set in WIDE_V6_SETS:
        from src.candidates.wide_v6_arbitrator import WIDE_V6_R_COLS

        return WIDE_V6_R_COLS
    if evidence_set in WIDE_V5_SETS:
        from src.candidates.wide_v5_features import WIDE_V5_FULL_COLS

        return WIDE_V5_FULL_COLS
    if evidence_set in WIDE_V4_5_SETS:
        from src.candidates.wide_v4_features import WIDE_V4_5_FULL_COLS

        return WIDE_V4_5_FULL_COLS
    if evidence_set in WIDE_V4_SETS:
        from src.candidates.wide_v4_features import WIDE_V4_FULL_COLS

        return WIDE_V4_FULL_COLS
    base = feature_columns(EVIDENCE_SETS[evidence_set])
    if evidence_set in WIDE_V3_SETS:
        return (*base, *wide_v2_extra_columns(), *wide_v3_extra_columns())
    if evidence_set in WIDE_V2_SETS:
        return (*base, *wide_v2_extra_columns())
    return base


COLUMNS = feature_columns(EVIDENCE)
WIDE_COLUMNS = feature_columns(WIDE_EVIDENCE)


def _group_primary(flags: np.ndarray) -> np.ndarray:
    return np.where(flags.any(axis=1), flags.argmax(axis=1), len(GROUPS))


def _formula_group_arrays(smiles_list: Sequence[str | None]) -> list[np.ndarray]:
    formulas = [_cached_smiles_formula(s) if isinstance(s, str) and s else None for s in smiles_list]
    formula_groups: dict[str, list[int]] = {}
    for idx, formula in enumerate(formulas):
        key = formula if formula is not None else f"__unknown_{idx}"
        formula_groups.setdefault(key, []).append(idx)
    return [np.asarray(idxs, dtype=np.int64) for idxs in formula_groups.values()]


def _wide_v2_extra_matrix(
    smiles_list: Sequence[str | None],
    primary: np.ndarray,
    raw_scores: dict[str, np.ndarray],
    group_arrays: Sequence[np.ndarray] | None = None,
) -> np.ndarray:
    """Compute the 20 `wide-v2` extra columns for one molecule's shortlisted candidates in selector order."""
    count = len(smiles_list)
    extra = np.full((count, len(wide_v2_extra_columns())), np.nan, dtype=np.float64)
    if not count:
        return extra
    by_group = [np.flatnonzero(primary == group) for group in np.unique(primary)]

    # 1. decoder_net = decoder_score - decoder_formula_score (raw, z, group_lead)
    dec = raw_scores["decoder_score"]
    dec_f = raw_scores["decoder_formula_score"]
    decoder_net = np.where(np.isfinite(dec) & np.isfinite(dec_f), dec - dec_f, np.nan)
    valid_dn = np.isfinite(decoder_net)
    if valid_dn.any():
        extra[valid_dn, 0] = decoder_net[valid_dn]
        spread_dn = max(float(decoder_net[valid_dn].std()), 1e-9)
        extra[valid_dn, 1] = (decoder_net[valid_dn] - decoder_net[valid_dn].mean()) / spread_dn
        for places in by_group:
            known = places[valid_dn[places]]
            if len(known):
                extra[known, 2] = (decoder_net[known] - decoder_net[known].max()) / spread_dn

    # 2. has_fg indicator
    fg = raw_scores["fragment_explanation"]
    extra[:, 3] = np.isfinite(fg).astype(np.float64)

    # 3. Within-formula grouping from neutral molecular formula of SMILES
    resolved_groups = list(group_arrays) if group_arrays is not None else _formula_group_arrays(smiles_list)
    for places in resolved_groups:
        extra[places, 4] = float(len(places))
        extra[places, 5] = np.log(np.arange(1, len(places) + 1, dtype=np.float64))

    # 4. Within-formula lead and z-score for each isomer-discriminating signal
    signals = {**raw_scores, "decoder_net": decoder_net}
    lead_offset = 6
    z_offset = lead_offset + len(FORMULA_SIGNALS)
    for s_idx, name in enumerate(FORMULA_SIGNALS):
        arr = signals[name]
        valid = np.isfinite(arr)
        if not valid.any():
            continue
        global_spread = max(float(arr[valid].std()), 1e-9)
        for places in resolved_groups:
            known = places[valid[places]]
            if not len(known):
                continue
            vals = arr[known]
            extra[known, lead_offset + s_idx] = (vals - vals.max()) / global_spread
            if len(known) > 1:
                f_std = float(vals.std())
                extra[known, z_offset + s_idx] = (vals - vals.mean()) / max(f_std, 1e-6) if f_std > 1e-9 else 0.0
            else:
                extra[known, z_offset + s_idx] = 0.0

    # 5. Best FG and best tower score achieved by each formula, plus standardized across shortlist
    best_offset = z_offset + len(FORMULA_SIGNALS)
    tower = raw_scores["tower_score"]
    for col_offset, arr in ((0, fg), (1, tower)):
        valid = np.isfinite(arr)
        for places in resolved_groups:
            known = places[valid[places]]
            if len(known):
                extra[places, best_offset + col_offset] = float(arr[known].max())
        col_vals = extra[:, best_offset + col_offset]
        c_valid = np.isfinite(col_vals)
        if c_valid.any():
            spread = max(float(col_vals[c_valid].std()), 1e-9)
            extra[c_valid, best_offset + 2 + col_offset] = (col_vals[c_valid] - col_vals[c_valid].mean()) / spread

    return extra


def _wide_v3_extra_matrix(
    group_arrays: Sequence[np.ndarray],
    selector_scores: np.ndarray,
    guard_led: np.ndarray,
    documentation: np.ndarray,
) -> np.ndarray:
    """Compute the 8 `wide-v3` extra columns (unguarded `selector_score*`, `documentation*`, `is_guard_led`)."""
    count = len(selector_scores)
    extra = np.full((count, len(wide_v3_extra_columns())), np.nan, dtype=np.float64)
    if not count:
        return extra

    sel_arr = np.asarray(selector_scores, dtype=np.float64)
    guard_mask = np.asarray(guard_led, dtype=bool)
    is_guard = guard_mask | (np.isfinite(sel_arr) & (sel_arr >= GUARD_SCORE_CUTOFF))

    unguarded = sel_arr.copy()
    unguarded[is_guard] = np.nan
    valid_s = np.isfinite(unguarded)
    if valid_s.any():
        s_max = float(unguarded[valid_s].max())
        s_spread = max(float(unguarded[valid_s].std()), 1e-9)
        extra[valid_s, 0] = unguarded[valid_s]
        extra[valid_s, 1] = (unguarded[valid_s] - unguarded[valid_s].mean()) / s_spread
        extra[valid_s, 2] = unguarded[valid_s] - s_max
        for places in group_arrays:
            known = places[valid_s[places]]
            if len(known):
                vals = unguarded[known]
                extra[known, 3] = (vals - vals.max()) / s_spread

    doc_arr = np.asarray(documentation, dtype=np.float64)
    docs = np.where(np.isfinite(doc_arr), doc_arr, 0.0)
    d_std = float(docs.std())
    d_spread = max(d_std, 1e-9)
    extra[:, 4] = docs
    extra[:, 5] = (docs - docs.mean()) / d_spread if d_std > 1e-9 else 0.0
    for places in group_arrays:
        vals = docs[places]
        extra[places, 6] = (vals - vals.max()) / d_spread if d_std > 1e-9 else 0.0

    extra[:, 7] = is_guard.astype(np.float64)
    return extra


def rank_features(candidates: Sequence[PooledCandidate], evidence: Sequence[str] = EVIDENCE) -> np.ndarray:
    """One row per distinct reachable candidate, in the unchanged selector order, in `feature_columns(evidence)`.
    Missing evidence stays missing. A score's three columns do not depend on which other scores are read, so the
    wide row's first columns are S61's row."""
    count = len(candidates)
    values = np.full((count, len(feature_columns(evidence))), np.nan)
    if not count:
        return values
    flags = _group_flags(candidates)
    primary = _group_primary(flags)
    values[:, 0] = np.log(np.arange(1, count + 1))
    values[:, 3 : 3 + len(GROUPS)] = flags
    by_group = [np.flatnonzero(primary == group) for group in np.unique(primary)]
    for places in by_group:
        values[places, 1] = np.log(np.arange(1, len(places) + 1))
        values[places, 2] = len(places)
    for i, name in enumerate(evidence):
        col = 3 + len(GROUPS) + 3 * i
        scores = np.array([getattr(candidate, name) for candidate in candidates], dtype=float)
        valid = np.isfinite(scores)
        if not valid.any():
            continue
        values[valid, col] = scores[valid]
        spread = max(float(scores[valid].std()), 1e-9)
        values[valid, col + 1] = (scores[valid] - scores[valid].mean()) / spread
        for places in by_group:
            known = places[valid[places]]
            if len(known):
                values[known, col + 2] = (scores[known] - scores[known].max()) / spread
    return values


def rank_features_for(
    candidates: Sequence[PooledCandidate],
    evidence_set: str,
    *,
    selector_scores: Sequence[float | None] | None = None,
    guard_led: Sequence[bool] | None = None,
) -> np.ndarray:
    """Feature matrix for `evidence_set` (`s61`, `wide`, `wide-v2`, `wide-v2-nolib`, `wide-v3`), matching
    `feature_columns_for(evidence_set)` bit-for-bit."""
    base = rank_features(candidates, EVIDENCE_SETS[evidence_set])
    if evidence_set not in WIDE_V2_SETS and evidence_set not in WIDE_V3_SETS:
        return base
    if not len(candidates):
        return np.full((0, len(feature_columns_for(evidence_set))), np.nan)
    flags = _group_flags(candidates)
    primary = _group_primary(flags)
    raw_names = (
        "decoder_score",
        "decoder_formula_score",
        "fragment_explanation",
        "tower_score",
        "fingerprint_separation_score",
        "analog_score",
    )
    raw_scores = {
        name: np.array([getattr(candidate, name) for candidate in candidates], dtype=np.float64) for name in raw_names
    }
    smiles_list = [candidate.smiles for candidate in candidates]
    group_arrays = _formula_group_arrays(smiles_list)
    extra_v2 = _wide_v2_extra_matrix(smiles_list, primary, raw_scores, group_arrays=group_arrays)
    if evidence_set not in WIDE_V3_SETS:
        return np.hstack([base, extra_v2])
    if selector_scores is None:
        raise ValueError("wide-v3 features require `selector_scores` for each shortlisted candidate")
    sel_arr = np.array(
        [np.nan if score is None else float(score) for score in selector_scores],
        dtype=np.float64,
    )
    guard_arr = (
        np.array([bool(g) for g in guard_led], dtype=bool)
        if guard_led is not None
        else (np.isfinite(sel_arr) & (sel_arr >= GUARD_SCORE_CUTOFF))
    )
    doc_arr = np.array(
        [0.0 if candidate.documentation is None else float(candidate.documentation) for candidate in candidates],
        dtype=np.float64,
    )
    extra_v3 = _wide_v3_extra_matrix(group_arrays, sel_arr, guard_arr, doc_arr)
    return np.hstack([base, extra_v2, extra_v3])


def augment_wide_v2_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Augment an existing `wide` correction table (with `smiles` column) with exact `wide-v2` columns, matching
    `rank_features_for(candidates, 'wide-v2')` bit-for-bit."""
    extra_cols = wide_v2_extra_columns()
    if all(col in frame.columns for col in extra_cols):
        return frame
    if "smiles" not in frame.columns:
        raise ValueError("wide-v2 features require `smiles` column in the correction tables (collect --structures)")
    out = frame.copy()
    n = len(out)
    extra_data = np.full((n, len(extra_cols)), np.nan, dtype=np.float64)
    if n == 0:
        for i, col in enumerate(extra_cols):
            out[col] = extra_data[:, i]
        return out
    group_cols = [col for col in ("panel", "split", "molecule_id") if col in out.columns]
    raw_names = (
        "decoder_score",
        "decoder_formula_score",
        "fragment_explanation",
        "tower_score",
        "fingerprint_separation_score",
        "analog_score",
    )
    flag_cols = [group.value for group in GROUPS]
    # Pre-extract arrays once to avoid per-molecule DataFrame slicing overhead.
    flags_all = out[flag_cols].fillna(0).to_numpy(dtype=bool)
    raw_all = {name: out[name].to_numpy(dtype=np.float64) for name in raw_names}
    smiles_all = out["smiles"].tolist()
    place_all = out["place"].to_numpy() if "place" in out.columns else None
    for idx in out.groupby(group_cols, sort=False).indices.values():
        if place_all is not None:
            real_mask = place_all[idx] > 0
            if not real_mask.any():
                continue
            real_idx = idx[real_mask]
        else:
            real_idx = idx
        primary = _group_primary(flags_all[real_idx])
        raw_scores = {name: arr[real_idx] for name, arr in raw_all.items()}
        sub_smiles = [smiles_all[i] for i in real_idx]
        extra_data[real_idx] = _wide_v2_extra_matrix(sub_smiles, primary, raw_scores)
    for i, col in enumerate(extra_cols):
        out[col] = extra_data[:, i]
    return out


def augment_wide_v3_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Augment a correction table with exact `wide-v3` columns (`wide-v2` + `selector_score*` + `documentation*` +
    `is_guard_led`), matching `rank_features_for(candidates, 'wide-v3', ...)` bit-for-bit."""
    out = augment_wide_v2_frame(frame)
    extra_cols = wide_v3_extra_columns()
    if all(col in out.columns for col in extra_cols):
        return out
    missing = [col for col in ("selector_score", "documentation", "smiles") if col not in out.columns]
    if missing:
        raise ValueError(
            f"wide-v3 features require columns {missing} in the correction tables "
            f"(collect --evidence wide-v3 --documentation-table pubchem)"
        )
    if out is frame:
        out = frame.copy()
    n = len(out)
    extra_data = np.full((n, len(extra_cols)), np.nan, dtype=np.float64)
    if n == 0:
        for i, col in enumerate(extra_cols):
            out[col] = extra_data[:, i]
        return out
    group_cols = [col for col in ("panel", "split", "molecule_id") if col in out.columns]
    sel_all = out["selector_score"].to_numpy(dtype=np.float64)
    guard_all = (
        out["guard_led"].fillna(False).to_numpy(dtype=bool)
        if "guard_led" in out.columns
        else (np.isfinite(sel_all) & (sel_all >= GUARD_SCORE_CUTOFF))
    )
    doc_all = out["documentation"].to_numpy(dtype=np.float64)
    smiles_all = out["smiles"].tolist()
    place_all = out["place"].to_numpy() if "place" in out.columns else None
    for idx in out.groupby(group_cols, sort=False).indices.values():
        if place_all is not None:
            real_mask = place_all[idx] > 0
            if not real_mask.any():
                continue
            real_idx = idx[real_mask]
        else:
            real_idx = idx
        group_arrays = _formula_group_arrays([smiles_all[i] for i in real_idx])
        extra_data[real_idx] = _wide_v3_extra_matrix(
            group_arrays, sel_all[real_idx], guard_all[real_idx], doc_all[real_idx]
        )
    for i, col in enumerate(extra_cols):
        out[col] = extra_data[:, i]
    return out
