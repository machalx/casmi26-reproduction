
import json
import logging
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import lightgbm as lgb
import numpy as np

from src.candidates.listwise_bagging import subsample_query_groups
from src.common.datamodels import FrozenModel
from src.common.run_timer import NO_TIMER, RunTimer
from src.forward.condition_grid import ConditionGrid
from src.forward.datamodels import MatchConfig
from src.forward.forward_scorer import spectrum_condition
from src.forward.match_score import MeasuredPeaks, peak_assignment
from src.forward.record_batch import RecordBatch, record_table
from src.forward.record_predictor import SyntheticRecordSource
from src.forward.shifted_match import molecule_shifted_match
from src.spectra.datamodels import Spectrum

logger = logging.getLogger(__name__)

DIRECT_ADDUCTS = frozenset(("[M+H]+", "[M-H]-"))
PUBCHEM_CHOOSER_DIRECTORY = Path("models") / "pubchem_chooser"

# Strictly pre-pool, anti-leak feature set (NO `error_ppm` / `error_z`, NO unconstrained `NaturalLikeness` per Probe 4).
GBDT_CHOOSER_FEATURES: tuple[str, ...] = (
    "rte_score",
    "rte_cosine",
    "rte_leg",
    "rte_gap",
    "rte_z",
    "rte_log_rank",
    "fg_record_match",
    "fg_record_gap",
    "fg_record_z",
    "fg_record_precision",
    "fg_record_prec_gap",
    "documentation",
    "documentation_gap",
    "analog_score",
    "fp_separation",
    "fp_sep_gap",
    "fp_sep_z",
    "fp_sep_log_rank",
    "has_direct_ion",
    "few_peaks",
    "neutral_mass",
)
DOC_CHOOSER_FEATURES: frozenset[str] = frozenset(("documentation", "documentation_gap"))
FP_SEP_CHOOSER_FEATURES: tuple[str, ...] = ("fp_separation", "fp_sep_gap", "fp_sep_z", "fp_sep_log_rank")
DOCFREE_CHOOSER_FEATURES: tuple[str, ...] = tuple(c for c in GBDT_CHOOSER_FEATURES if c not in DOC_CHOOSER_FEATURES)


def _shifted_match_and_precision_scores(
    records: RecordBatch,
    measured: MeasuredPeaks,
    place: tuple[int, int],
    mass_changes: np.ndarray | float,
    config: MatchConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute both shifted cosine match and matched predicted-intensity share (`fg_record_precision` = sum_k P_k)."""
    rows = len(records)
    if not rows or measured.empty:
        zeros = np.zeros(rows, dtype=np.float64)
        return zeros, zeros.copy()
    adduct, setting = place
    mzs = records.mzs[adduct].astype(np.float64)
    if not len(mzs):
        zeros = np.zeros(rows, dtype=np.float64)
        return zeros, zeros.copy()
    shares = records.generated_shares(adduct)[:, setting]
    owners = records.owners[adduct]
    changes = np.broadcast_to(np.asarray(mass_changes, dtype=np.float64), (rows,))
    unmoved = peak_assignment(mzs, measured.mzs, config)
    moved = peak_assignment(mzs + changes[owners], measured.mzs, config)
    assignment = np.where(unmoved >= 0, unmoved, moved)
    landed = assignment >= 0
    peaks = len(measured.mzs)
    reached = np.bincount(
        owners[landed] * peaks + assignment[landed], weights=shares[landed], minlength=rows * peaks
    ).reshape(rows, peaks)
    match = np.sqrt(measured.shares[None, :] * reached).sum(axis=1)
    precision = reached.sum(axis=1)
    return match, precision


def molecule_shifted_match_and_precision(
    records: RecordBatch,
    spectra: Sequence[Spectrum],
    grid: ConditionGrid,
    mass_changes: np.ndarray | float,
    config: MatchConfig,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Average shifted match and predicted-intensity precision across grid places."""
    match_by_place: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    prec_by_place: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    for spectrum in spectra:
        place = grid.place(spectrum_condition(spectrum))
        measured = MeasuredPeaks.of(spectrum, config)
        if place is not None and not measured.empty:
            match, prec = _shifted_match_and_precision_scores(records, measured, place, mass_changes, config)
            match_by_place[place].append(match)
            prec_by_place[place].append(prec)
    if not match_by_place:
        return None
    mean_match = np.mean([np.mean(scores, axis=0) for scores in match_by_place.values()], axis=0)
    mean_prec = np.mean([np.mean(scores, axis=0) for scores in prec_by_place.values()], axis=0)
    return np.asarray(mean_match, dtype=np.float64), np.asarray(mean_prec, dtype=np.float64)


def _gap_and_z(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    gap = np.full(len(arr), np.nan, dtype=np.float64)
    z = np.full(len(arr), np.nan, dtype=np.float64)
    if not finite.any():
        return gap, z
    valid = arr[finite]
    gap[finite] = valid - float(np.max(valid))
    std = float(np.std(valid))
    mean = float(np.mean(valid))
    z[finite] = (valid - mean) / std if std > 1e-12 else 0.0
    return gap, z


def build_chooser_features(
    rte_score: np.ndarray,
    *,
    fg_record_match: np.ndarray | None = None,
    fg_record_precision: np.ndarray | None = None,
    rte_cosine: np.ndarray | None = None,
    rte_leg: np.ndarray | None = None,
    documentation: np.ndarray | None = None,
    analog_score: np.ndarray | None = None,
    fp_separation: np.ndarray | None = None,
    has_direct_ion: float = 1.0,
    few_peaks: float = 0.0,
    neutral_mass: float = np.nan,
) -> np.ndarray:
    """Build the `[N, len(GBDT_CHOOSER_FEATURES)]` pre-pool feature matrix for one molecule's `proposed` window."""
    n = len(rte_score)
    rte_arr = np.asarray(rte_score, dtype=np.float64)
    rte_gap, rte_z = _gap_and_z(rte_arr)
    order = np.argsort(-np.nan_to_num(rte_arr, nan=-np.inf), kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    rte_log_rank = np.log1p(ranks)

    def _opt(arr: np.ndarray | None) -> np.ndarray:
        return np.full(n, np.nan, dtype=np.float64) if arr is None else np.asarray(arr, dtype=np.float64)

    fg_arr = _opt(fg_record_match)
    fg_gap, fg_z = _gap_and_z(fg_arr)
    prec_arr = _opt(fg_record_precision)
    prec_gap, _ = _gap_and_z(prec_arr)
    doc_arr = np.zeros(n, dtype=np.float64) if documentation is None else np.nan_to_num(documentation, nan=0.0)
    doc_gap, _ = _gap_and_z(doc_arr)
    fp_arr = _opt(fp_separation)
    fp_gap, fp_z = _gap_and_z(fp_arr)
    fp_finite = np.isfinite(fp_arr)
    if fp_finite.any():
        fp_order = np.argsort(-np.nan_to_num(fp_arr, nan=-np.inf), kind="stable")
        fp_ranks = np.empty(n, dtype=np.float64)
        fp_ranks[fp_order] = np.arange(n, dtype=np.float64)
        fp_log_rank = np.where(fp_finite, np.log1p(fp_ranks), np.nan)
    else:
        fp_log_rank = np.full(n, np.nan, dtype=np.float64)

    return np.column_stack(
        [
            rte_arr,
            _opt(rte_cosine),
            _opt(rte_leg),
            rte_gap,
            rte_z,
            rte_log_rank,
            fg_arr,
            fg_gap,
            fg_z,
            prec_arr,
            prec_gap,
            doc_arr,
            doc_gap,
            _opt(analog_score),
            fp_arr,
            fp_gap,
            fp_z,
            fp_log_rank,
            np.full(n, float(has_direct_ion), dtype=np.float64),
            np.full(n, float(few_peaks), dtype=np.float64),
            np.full(n, float(neutral_mass), dtype=np.float64),
        ]
    ).astype(np.float32, copy=False)


def _listwise_softmax_fobj(
    group_sizes: Sequence[int],
    query_weights: np.ndarray,
) -> Callable[[np.ndarray, lgb.Dataset], tuple[np.ndarray, np.ndarray]]:
    """Listwise softmax cross-entropy objective over active positive-containing PubChem windows."""
    sizes = np.asarray(group_sizes, dtype=np.int64)
    starts = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=starts[1:])
    q_weights = np.asarray(query_weights, dtype=np.float64)

    def _fobj(preds: np.ndarray, train_data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        labels = train_data.get_label()
        grad = np.zeros_like(preds, dtype=np.float64)
        hess = np.zeros_like(preds, dtype=np.float64)
        for q_idx in range(len(sizes)):
            lo, hi = int(starts[q_idx]), int(starts[q_idx + 1])
            y = labels[lo:hi]
            pos = float(y.sum())
            if pos <= 0.0:
                continue
            target = y / pos
            s = preds[lo:hi]
            s_shift = s - float(np.max(s))
            exp_s = np.exp(s_shift)
            probs = exp_s / float(exp_s.sum())
            w = float(q_weights[q_idx])
            grad[lo:hi] = w * (probs - target)
            hess[lo:hi] = np.maximum(w * probs * (1.0 - probs), 1e-6)
        return grad, hess

    return _fobj


def precut_pubchem_indices(
    rte_scores: np.ndarray,
    fp_separation: np.ndarray | None,
    limit: int,
    *,
    sep_weight: float = 0.35,
    rte_floor: int = 0,
    sep_floor: int = 0,
    keys: Sequence[str] | None = None,
) -> np.ndarray:
    """Cheap `RTE + pt-fp-sep-all` Stage-1 pre-cut (`proposed -> limit`, e.g."""
    if limit < 1:
        raise ValueError(f"precut limit must be >= 1, got {limit}")
    if rte_floor < 0 or sep_floor < 0 or rte_floor + sep_floor > limit:
        raise ValueError(f"invalid precut floors rte_floor={rte_floor}, sep_floor={sep_floor} for limit={limit}")
    if not math.isfinite(sep_weight) or sep_weight < 0.0:
        raise ValueError(f"precut sep_weight must be finite and >= 0, got {sep_weight!r}")
    rte = np.asarray(rte_scores, dtype=np.float64)
    n = len(rte)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if n <= limit:
        return np.arange(n, dtype=np.int64)

    key_strs = [str(k) for k in keys] if keys is not None else None
    if key_strs is not None and len(key_strs) != n:
        raise ValueError(f"keys length {len(key_strs)} does not match rte_scores length {n}")

    rte_order = np.argsort(-np.nan_to_num(rte, nan=-np.inf), kind="stable")
    selected: list[int] = []
    selected_set: set[int] = set()
    seen_keys: set[str] = set()

    def _admit_from(order: np.ndarray, *, max_total: int, max_from_list: int | None = None) -> None:
        list_seen_keys: set[str] = set()
        list_count = 0
        for idx_raw in order:
            if len(selected) >= max_total:
                break
            idx = int(idx_raw)
            key = key_strs[idx] if key_strs is not None else None
            if max_from_list is not None:
                if key is not None:
                    if key in list_seen_keys:
                        continue
                    list_seen_keys.add(key)
                list_count += 1
                if list_count > max_from_list:
                    break
            if idx in selected_set:
                continue
            if key is not None and key in seen_keys:
                continue
            selected.append(idx)
            selected_set.add(idx)
            if key is not None:
                seen_keys.add(key)

    fp_arr = None if fp_separation is None else np.asarray(fp_separation, dtype=np.float64)
    if fp_arr is not None and len(fp_arr) != n:
        raise ValueError(f"fp_separation length {len(fp_arr)} does not match rte_scores length {n}")

    if fp_arr is None or not np.isfinite(fp_arr).any():
        _admit_from(rte_order, max_total=limit)
    else:
        _, z_rte = _gap_and_z(rte)
        _, z_sep = _gap_and_z(fp_arr)
        blend = np.nan_to_num(z_rte, nan=0.0) + float(sep_weight) * np.nan_to_num(z_sep, nan=0.0)
        sep_order = np.argsort(-np.nan_to_num(fp_arr, nan=-np.inf), kind="stable")
        blend_order = np.argsort(-blend, kind="stable")
        if rte_floor > 0:
            _admit_from(rte_order, max_total=min(rte_floor, limit))
        if sep_floor > 0:
            _admit_from(sep_order, max_total=limit, max_from_list=sep_floor)
        _admit_from(blend_order, max_total=limit)

    selected.sort(
        key=lambda i: (
            0 if math.isfinite(float(rte[i])) else 1,
            -float(rte[i]) if math.isfinite(float(rte[i])) else 0.0,
            i,
        )
    )
    return np.asarray(selected, dtype=np.int64)


def quota_union_order(
    docfree_scores: np.ndarray,
    docaware_scores: np.ndarray,
    *,
    pooled: int,
    doc_quota: int,
    keys: Sequence[str] | None = None,
) -> np.ndarray:
    """Doc-protected quota union (`top-(K - q) doc-free + top-q doc-aware`, e.g. `175 + 75 = 250`).

    Admits up to `pooled - doc_quota` distinct keys in descending `docfree_scores` order, then appends unseen distinct
    keys in descending `docaware_scores` order until `min(pooled, n_unique)` seats are filled (eliminating overlap
    under-fill), and appends any remaining unselected indices in descending `docaware_scores` order so the output is a
    complete permutation of `range(len(docfree_scores))`.
    """
    df = np.asarray(docfree_scores, dtype=np.float64)
    da = np.asarray(docaware_scores, dtype=np.float64)
    n = len(df)
    if len(da) != n:
        raise ValueError(f"docfree_scores length {n} does not match docaware_scores length {len(da)}")
    if pooled < 0:
        raise ValueError(f"pooled must be >= 0, got {pooled}")
    if doc_quota < 0 or doc_quota > pooled:
        raise ValueError(f"doc_quota ({doc_quota}) must lie in [0, pooled={pooled}]")
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    key_strs = [str(k) for k in keys] if keys is not None else None
    if key_strs is not None and len(key_strs) != n:
        raise ValueError(f"keys length {len(key_strs)} does not match scores length {n}")

    order_df = np.argsort(-np.nan_to_num(df, nan=-np.inf), kind="stable")
    order_da = np.argsort(-np.nan_to_num(da, nan=-np.inf), kind="stable")

    selected: list[int] = []
    selected_set: set[int] = set()
    seen_keys: set[str] = set()

    docfree_target = min(pooled - doc_quota, n)
    for idx_raw in order_df:
        if len(selected) >= docfree_target:
            break
        idx = int(idx_raw)
        key = key_strs[idx] if key_strs is not None else None
        if key is not None and key in seen_keys:
            continue
        selected.append(idx)
        selected_set.add(idx)
        if key is not None:
            seen_keys.add(key)

    total_target = min(pooled, n)
    for idx_raw in order_da:
        if len(selected) >= total_target:
            break
        idx = int(idx_raw)
        if idx in selected_set:
            continue
        key = key_strs[idx] if key_strs is not None else None
        if key is not None and key in seen_keys:
            continue
        selected.append(idx)
        selected_set.add(idx)
        if key is not None:
            seen_keys.add(key)

    for idx_raw in order_da:
        idx = int(idx_raw)
        if idx not in selected_set:
            selected.append(idx)
            selected_set.add(idx)

    return np.asarray(selected, dtype=np.int64)


def _walk_leaf_features(node: dict[str, Any], indices: set[int]) -> None:
    leaf_feats = node.get("leaf_features")
    if leaf_feats:
        indices.update(int(i) for i in leaf_feats)
    if "left_child" in node:
        _walk_leaf_features(node["left_child"], indices)
    if "right_child" in node:
        _walk_leaf_features(node["right_child"], indices)


def _booster_used_features(boosters: Sequence[lgb.Booster], features: tuple[str, ...]) -> frozenset[str]:
    used: set[str] = set()
    for booster in boosters:
        splits = booster.feature_importance(importance_type="split")
        if len(splits) != len(features):
            return frozenset(features)
        for fname, count in zip(features, splits, strict=True):
            if int(count) > 0:
                used.add(fname)
        # Guard against `linear_tree=True` boosters where a feature can carry leaf weight with 0 split count.
        if booster.params.get("linear_tree"):
            leaf_idx: set[int] = set()
            for tree in booster.dump_model().get("tree_info", ()):
                _walk_leaf_features(tree["tree_structure"], leaf_idx)
            for idx in leaf_idx:
                if 0 <= idx < len(features):
                    used.add(features[idx])
    return frozenset(used)


def _project_matrix(
    matrix: np.ndarray,
    target_features: tuple[str, ...],
    source_features: Sequence[str] | None,
) -> np.ndarray:
    x = np.asarray(matrix, dtype=np.float32)
    if source_features is None:
        if x.shape[1] != len(target_features):
            raise ValueError(
                f"feature matrix has {x.shape[1]} columns, expected {len(target_features)} for {target_features[:3]}..."
            )
        return x
    src = tuple(source_features)
    if src == target_features:
        return x
    src_index = {name: i for i, name in enumerate(src)}
    missing = [f for f in target_features if f not in src_index]
    if missing:
        raise ValueError(f"source feature matrix is missing required chooser columns: {missing}")
    col_idx = [src_index[f] for f in target_features]
    return np.ascontiguousarray(x[:, col_idx], dtype=np.float32)


class GbdtChooserMetadata(FrozenModel):
    """Serialized descriptor for a saved GBDT PubChem first-stage chooser."""

    features: tuple[str, ...] = GBDT_CHOOSER_FEATURES
    num_boost_round: int = 150
    num_leaves: int = 15
    seeds: tuple[int, ...] = (0,)
    notes: str = ""
    trained_on_everything: bool | None = None


def pubchem_chooser_trained_on_everything(path: Path) -> bool:
    """Whether a saved GBDT PubChem chooser was fitted across all validation folds `{0..4}`."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    meta = payload.get("metadata")
    if isinstance(meta, dict):
        flag = meta.get("trained_on_everything")
        if isinstance(flag, bool):
            return flag
        everything = meta.get("everything")
        if isinstance(everything, bool):
            return everything
        notes = str(meta.get("notes", "")).lower()
        if "all-folds {0..4}" in notes:
            return True
    return path.stem.endswith("-everything")


class GbdtPubchemChooser:
    """Fast 150-tree `listwise-softmax` / `lambdarank` LightGBM PubChem first-stage chooser (`600-1500 -> 250`,
    `< 1-7 ms/mol` single-threaded CPU). Optionally carries a true doc-free booster twin (`docfree_boosters`) for
    doc-protected quota union (`top-(K - q) doc-free + top-q doc-aware`)."""

    def __init__(
        self,
        boosters: Sequence[lgb.Booster],
        features: tuple[str, ...] = GBDT_CHOOSER_FEATURES,
        *,
        docfree_boosters: Sequence[lgb.Booster] | None = None,
        docfree_features: tuple[str, ...] | None = None,
    ):
        if not boosters:
            raise ValueError("GbdtPubchemChooser requires at least one LightGBM booster")
        self.boosters = tuple(boosters)
        self.features = tuple(features)
        if docfree_boosters:
            df_feats = tuple(
                (f for f in self.features if f not in DOC_CHOOSER_FEATURES)
                if docfree_features is None
                else docfree_features
            )
            leaked = [f for f in df_feats if f in DOC_CHOOSER_FEATURES]
            if leaked:
                raise ValueError(f"GbdtPubchemChooser docfree_features cannot contain documentation columns: {leaked}")
            self.docfree_boosters: tuple[lgb.Booster, ...] = tuple(docfree_boosters)
            self.docfree_features: tuple[str, ...] = df_feats
        else:
            self.docfree_boosters = ()
            self.docfree_features = ()

        used = set(_booster_used_features(self.boosters, self.features))
        if self.docfree_boosters:
            used.update(_booster_used_features(self.docfree_boosters, self.docfree_features))
        self.used_features: frozenset[str] = frozenset(used)

    @property
    def has_docfree(self) -> bool:
        """Whether this chooser carries a dedicated true doc-free booster twin for quota union."""
        return bool(self.docfree_boosters)

    def uses_feature(self, name: str) -> bool:
        """Whether at least one tree across the doc-aware or doc-free booster ensembles uses `name`."""
        return name in self.used_features

    def uses_any_feature(self, names: Sequence[str]) -> bool:
        """Whether any feature in `names` is used by the doc-aware or doc-free booster ensembles."""
        return any(name in self.used_features for name in names)

    def score_matrix(self, matrix: np.ndarray, *, feature_names: Sequence[str] | None = None) -> np.ndarray:
        """Predict doc-aware chooser scores for a `[N, F]` feature matrix (`num_threads=1` fork-safe)."""
        if not len(matrix):
            return np.zeros(0, dtype=np.float64)
        src_names = (
            GBDT_CHOOSER_FEATURES
            if (
                feature_names is None
                and matrix.shape[1] == len(GBDT_CHOOSER_FEATURES)
                and self.features != GBDT_CHOOSER_FEATURES
            )
            else feature_names
        )
        x = _project_matrix(matrix, self.features, src_names)
        preds = [b.predict(x, raw_score=True, num_threads=1) for b in self.boosters]
        return np.mean(preds, axis=0, dtype=np.float64)

    def score_docfree_matrix(
        self, matrix: np.ndarray, *, feature_names: Sequence[str] | None = None
    ) -> np.ndarray | None:
        """Predict strictly doc-free chooser scores using the dedicated doc-free twin (`None` if absent)."""
        if not self.docfree_boosters:
            return None
        if not len(matrix):
            return np.zeros(0, dtype=np.float64)
        src_names = (
            GBDT_CHOOSER_FEATURES
            if (feature_names is None and matrix.shape[1] == len(GBDT_CHOOSER_FEATURES))
            else feature_names
        )
        x = _project_matrix(matrix, self.docfree_features, src_names)
        preds = [b.predict(x, raw_score=True, num_threads=1) for b in self.docfree_boosters]
        return np.mean(preds, axis=0, dtype=np.float64)

    def save(self, path: Path, metadata: GbdtChooserMetadata | None = None) -> Path:
        meta = metadata or GbdtChooserMetadata(features=self.features)
        payload: dict[str, Any] = {
            "metadata": meta.model_dump(mode="json"),
            "boosters": [b.model_to_string() for b in self.boosters],
        }
        if self.docfree_boosters:
            payload["docfree_features"] = list(self.docfree_features)
            payload["docfree_boosters"] = [b.model_to_string() for b in self.docfree_boosters]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path, *, local_scoring: bool = False) -> "GbdtPubchemChooser":
        if local_scoring and pubchem_chooser_trained_on_everything(path):
            raise ValueError(
                f"the PubChem chooser {path.stem} was trained on every validation fold: score it on Kaggle only"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        features = tuple(payload["metadata"]["features"])
        boosters = [lgb.Booster(model_str=s) for s in payload["boosters"]]
        raw_df_boosters = payload.get("docfree_boosters")
        df_boosters = [lgb.Booster(model_str=s) for s in raw_df_boosters] if raw_df_boosters else None
        raw_df_features = payload.get("docfree_features")
        df_features = tuple(raw_df_features) if raw_df_features is not None else None
        return cls(boosters, features=features, docfree_boosters=df_boosters, docfree_features=df_features)


def _fit_chooser_boosters(
    X_act: np.ndarray,
    y_act: np.ndarray,
    act_sizes: np.ndarray,
    act_weights: np.ndarray,
    feature_names: tuple[str, ...],
    *,
    objective: Literal["listwise", "lambdarank"],
    truncation_level: int,
    seeds: Sequence[int],
    num_boost_round: int,
    num_leaves: int,
    min_data_in_leaf: int,
    learning_rate: float,
    lambda_l2: float,
    num_threads: int,
    deterministic: bool,
) -> list[lgb.Booster]:
    boosters: list[lgb.Booster] = []
    for seed in seeds:
        q_idx, r_idx = subsample_query_groups(act_sizes, fraction=0.8, seed=int(seed))
        m_sizes = act_sizes[q_idx]
        m_weights = act_weights[q_idx]
        m_x = X_act[r_idx]
        m_y = y_act[r_idx]
        params: dict[str, Any] = {
            "num_leaves": num_leaves,
            "min_data_in_leaf": min_data_in_leaf,
            "learning_rate": learning_rate,
            "lambda_l2": lambda_l2,
            "feature_fraction": 0.85,
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "verbosity": -1,
            "num_threads": num_threads,
            "seed": int(seed),
            "feature_fraction_seed": int(seed),
            "bagging_seed": int(seed),
        }
        if deterministic:
            params["deterministic"] = True
            params["force_col_wise"] = True
        if objective == "listwise":
            dataset = lgb.Dataset(
                m_x,
                label=m_y,
                group=m_sizes,
                feature_name=list(feature_names),
                free_raw_data=False,
            )
            params["objective"] = _listwise_softmax_fobj(m_sizes, m_weights)
        elif objective == "lambdarank":
            dataset = lgb.Dataset(
                m_x,
                label=(m_y > 0.0).astype(np.int32),
                group=m_sizes,
                weight=np.repeat(m_weights, m_sizes),
                feature_name=list(feature_names),
                free_raw_data=False,
            )
            params.update(
                {
                    "objective": "lambdarank",
                    "metric": "ndcg",
                    "eval_at": [25, 100, truncation_level],
                    "lambdarank_truncation_level": truncation_level,
                    "lambdarank_norm": True,
                    "label_gain": [0.0, 1.0],
                }
            )
        else:
            raise ValueError(f"unsupported chooser objective: {objective!r}")
        boosters.append(lgb.train(params, dataset, num_boost_round=num_boost_round))
    return boosters


def train_gbdt_chooser(
    X: np.ndarray,
    y: np.ndarray,
    group_sizes: Sequence[int],
    *,
    query_weights: np.ndarray | None = None,
    features: tuple[str, ...] = GBDT_CHOOSER_FEATURES,
    train_docfree_twin: bool = False,
    objective: Literal["listwise", "lambdarank"] = "listwise",
    lambdarank_truncation_level: int = 250,
    docfree_truncation_level: int = 175,
    seeds: Sequence[int] = (0, 1, 2),
    num_boost_round: int = 150,
    num_leaves: int = 15,
    min_data_in_leaf: int = 100,
    learning_rate: float = 0.04,
    lambda_l2: float = 10.0,
    num_threads: int = 2,
    deterministic: bool = True,
) -> GbdtPubchemChooser:
    """Fit a ghost-row-filtered, Python whole-query-bagged LightGBM PubChem chooser supporting all 21
    `GBDT_CHOOSER_FEATURES` (including `fp_separation`, `fp_sep_gap`, `fp_sep_z`, `fp_sep_log_rank`,
    `fg_record_precision`, `fg_record_prec_gap`, `rte_cosine`, `rte_leg`, `analog_score`) and an optional dedicated
    true doc-free twin (`train_docfree_twin=True`)."""
    feature_tuple = tuple(features)
    if X.shape[1] != len(feature_tuple):
        raise ValueError(f"X has {X.shape[1]} columns, expected {len(feature_tuple)} matching features")
    sizes = np.asarray(group_sizes, dtype=np.int64)
    starts = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=starts[1:])
    q_weights = (
        np.ones(len(sizes), dtype=np.float64) if query_weights is None else np.asarray(query_weights, dtype=np.float64)
    )

    # Filter out unreachable all-zero and trivial all-positive ghost lists AFTER world weighting!
    keep_rows: list[np.ndarray] = []
    keep_sizes: list[int] = []
    keep_weights: list[float] = []
    for q_idx in range(len(sizes)):
        lo, hi = int(starts[q_idx]), int(starts[q_idx + 1])
        yq = y[lo:hi]
        n_pos = float((yq > 0.0).sum())
        if n_pos > 0.0 and n_pos < (hi - lo):
            keep_rows.append(np.arange(lo, hi, dtype=np.int64))
            keep_sizes.append(hi - lo)
            keep_weights.append(float(q_weights[q_idx]))
    if not keep_rows:
        raise ValueError("train_gbdt_chooser requires at least one query list with both positives and negatives")

    idx = np.concatenate(keep_rows)
    X_act = np.ascontiguousarray(X[idx], dtype=np.float32)
    y_act = np.asarray(y[idx], dtype=np.float32)
    act_sizes = np.asarray(keep_sizes, dtype=np.int64)
    act_weights = np.asarray(keep_weights, dtype=np.float64)
    mean_w = float(act_weights.mean())
    if mean_w > 0.0:
        act_weights = act_weights / mean_w

    boosters = _fit_chooser_boosters(
        X_act,
        y_act,
        act_sizes,
        act_weights,
        feature_tuple,
        objective=objective,
        truncation_level=lambdarank_truncation_level,
        seeds=seeds,
        num_boost_round=num_boost_round,
        num_leaves=num_leaves,
        min_data_in_leaf=min_data_in_leaf,
        learning_rate=learning_rate,
        lambda_l2=lambda_l2,
        num_threads=num_threads,
        deterministic=deterministic,
    )

    docfree_boosters: list[lgb.Booster] | None = None
    docfree_features: tuple[str, ...] | None = None
    if train_docfree_twin:
        docfree_features = tuple(f for f in feature_tuple if f not in DOC_CHOOSER_FEATURES)
        if not docfree_features:
            raise ValueError("train_docfree_twin=True requires at least one non-documentation feature")
        df_col_idx = [i for i, f in enumerate(feature_tuple) if f not in DOC_CHOOSER_FEATURES]
        X_df = np.ascontiguousarray(X_act[:, df_col_idx], dtype=np.float32)
        docfree_boosters = _fit_chooser_boosters(
            X_df,
            y_act,
            act_sizes,
            act_weights,
            docfree_features,
            objective=objective,
            truncation_level=docfree_truncation_level,
            seeds=seeds,
            num_boost_round=num_boost_round,
            num_leaves=num_leaves,
            min_data_in_leaf=min_data_in_leaf,
            learning_rate=learning_rate,
            lambda_l2=lambda_l2,
            num_threads=num_threads,
            deterministic=deterministic,
        )

    return GbdtPubchemChooser(
        boosters,
        features=feature_tuple,
        docfree_boosters=docfree_boosters,
        docfree_features=docfree_features,
    )


class ChooserMatches:
    """What the chooser computed for a list in the towers' order: the match of each of its first `recorded`
    structures (0 for one without a record that reads), and how many of those had to be made now."""

    def __init__(
        self,
        matches: np.ndarray,
        made: int,
        *,
        precisions: np.ndarray | None = None,
        gbdt_chooser: GbdtPubchemChooser | None = None,
        context_features: dict[str, Any] | None = None,
    ):
        self.matches = matches
        self.made = made
        self.precisions = precisions
        self.gbdt_chooser = gbdt_chooser
        self.context_features = context_features

    @property
    def recorded(self) -> int:
        return len(self.matches)


class RecordMatchChooser:
    """Each structure's match with a molecule's spectra, read from its synthetic record: the store's where it holds
    one, made now otherwise (`SyntheticRecordSource`). With mass changes it is the shifted match."""

    def __init__(
        self,
        record_source: SyntheticRecordSource,
        match_config: MatchConfig,
        run_timer: RunTimer = NO_TIMER,
        *,
        gbdt_chooser: GbdtPubchemChooser | None = None,
        documentation_of: Callable[[str], float | None] | None = None,
        separation_scorer: Any | None = None,
        analog_scorer: Any | None = None,
    ):
        self.record_source = record_source
        self.grid = record_source.maker.grid
        self.match_config = match_config

        # `:prepare`, `:network` and `:records` (the maker's own count, `RecordTiming`) and `:match`.
        self.run_timer = run_timer
        self.gbdt_chooser = gbdt_chooser
        self.documentation_of = documentation_of
        self.separation_scorer = separation_scorer
        self.analog_scorer = analog_scorer

    def matches(
        self,
        spectra: Sequence[Spectrum],
        structures: Sequence[str],
        mass_changes: np.ndarray | None = None,
        made_at_most: int | None = None,
        keys: Sequence[str] | None = None,
        masses: Sequence[float] | None = None,
        *,
        precomputed_fp_separation: np.ndarray | None = None,
        precomputed_rte_cosine: np.ndarray | None = None,
        precomputed_rte_leg: np.ndarray | None = None,
    ) -> ChooserMatches | None:
        """The match of the leading structures of `structures` (SMILES, in the towers' order) whose records cost at
        most `made_at_most` made now; `mass_changes` is each structure's shift (None: the plain match). None when no
        spectrum of the molecule can vote: an adduct outside the grid, or no peak left after the cleaning."""
        use_gbdt = self.gbdt_chooser is not None and mass_changes is None
        can_vote = self._can_vote(spectra)
        if not can_vote and not use_gbdt:
            return None

        matches = np.full(len(structures), np.nan, dtype=np.float64)
        precisions: np.ndarray | None = None
        made = 0
        if can_vote:
            made_before = self.record_source.made_now
            maker_before = self._maker_seconds()
            started = perf_counter()
            records, length = self.record_source.leading_records(structures, made_at_most, keys, masses)
            read_seconds = perf_counter() - started
            made = self.record_source.made_now - made_before
            if self.run_timer.keeps:
                maker_seconds = [
                    after - before for after, before in zip(self._maker_seconds(), maker_before, strict=True)
                ]
                self.run_timer.add(":store", read_seconds - sum(maker_seconds))
                for part, seconds in zip((":prepare", ":network", ":records"), maker_seconds, strict=True):
                    self.run_timer.add(part, seconds)
            readable = [place for place, record in enumerate(records) if record is not None]
            matches = np.zeros(length, dtype=np.float64)
            if use_gbdt:
                precisions = np.zeros(length, dtype=np.float64)
            if readable:
                with self.run_timer.stage(":match"):
                    adducts, settings = len(self.grid.adducts), len(self.grid.settings)
                    batch = RecordBatch(
                        record_table([records[place] for place in readable], adducts), adducts, settings
                    )
                    changes = 0.0 if mass_changes is None else np.asarray(mass_changes, dtype=np.float64)[readable]
                    if use_gbdt:
                        pair = molecule_shifted_match_and_precision(
                            batch, spectra, self.grid, changes, self.match_config
                        )
                        if pair is None:
                            matches = np.full(length, np.nan, dtype=np.float64)
                            precisions = np.full(length, np.nan, dtype=np.float64)
                        else:
                            matches[readable] = pair[0]
                            precisions[readable] = pair[1]
                    else:
                        found = molecule_shifted_match(batch, spectra, self.grid, changes, self.match_config)
                        if found is None:
                            return None
                        matches[readable] = found
        elif use_gbdt:
            precisions = np.full(len(structures), np.nan, dtype=np.float64)

        if not use_gbdt:
            return ChooserMatches(matches, made)

        n = len(matches)
        docs = (
            np.array(
                [0.0 if (v := self.documentation_of(str(k))) is None else float(v) for k in keys[:n]],
                dtype=np.float64,
            )
            if (self.documentation_of is not None and keys is not None)
            else None
        )
        fp_sep = None
        if precomputed_fp_separation is not None and n:
            fp_sep = np.asarray(precomputed_fp_separation[:n], dtype=np.float64)
        elif self.separation_scorer is not None and n and self.gbdt_chooser.uses_any_feature(FP_SEP_CHOOSER_FEATURES):
            try:
                fp_sep = np.asarray(self.separation_scorer.scores(spectra, list(structures[:n])), dtype=np.float64)
            except Exception:
                fp_sep = None
        analog = None
        if self.analog_scorer is not None and n and self.gbdt_chooser.uses_feature("analog_score"):
            try:
                analog = np.asarray(self.analog_scorer.scores(spectra, list(structures[:n])), dtype=np.float64)
            except Exception:
                analog = None
        rte_cosine = (
            np.asarray(precomputed_rte_cosine[:n], dtype=np.float64)
            if (precomputed_rte_cosine is not None and n)
            else None
        )
        rte_leg = (
            np.asarray(precomputed_rte_leg[:n], dtype=np.float64) if (precomputed_rte_leg is not None and n) else None
        )
        has_direct = 1.0 if any(s.adduct in DIRECT_ADDUCTS for s in spectra) else 0.0
        few_peaks = float(np.mean([1.0 if len(s.mzs) < 5 else 0.0 for s in spectra])) if spectra else 0.0
        neutral_mass = float(np.median(masses[:n])) if (masses is not None and len(masses) > 0) else np.nan
        return ChooserMatches(
            matches,
            made,
            precisions=precisions,
            gbdt_chooser=self.gbdt_chooser,
            context_features={
                "rte_cosine": rte_cosine,
                "rte_leg": rte_leg,
                "documentation": docs,
                "fp_separation": fp_sep,
                "analog_score": analog,
                "has_direct_ion": has_direct,
                "few_peaks": few_peaks,
                "neutral_mass": neutral_mass,
            },
        )

    def _maker_seconds(self) -> tuple[float, float, float]:
        """The record maker's own count of its seconds so far: reading structures, the network, making records. Read
        only when a timer keeps them."""
        if not self.run_timer.keeps:
            return (0.0, 0.0, 0.0)
        timing = self.record_source.maker.timing
        return timing.preparing, timing.network, timing.records

    def _can_vote(self, spectra: Sequence[Spectrum]) -> bool:
        empty = RecordBatch(record_table([], len(self.grid.adducts)), len(self.grid.adducts), len(self.grid.settings))
        return molecule_shifted_match(empty, spectra, self.grid, 0.0, self.match_config) is not None


def _gbdt_feature_matrix(tower_scores: np.ndarray, chooser_matches: ChooserMatches) -> np.ndarray:
    recorded = chooser_matches.recorded
    ctx = chooser_matches.context_features or {}
    return build_chooser_features(
        np.asarray(tower_scores[:recorded], dtype=np.float64),
        fg_record_match=chooser_matches.matches,
        fg_record_precision=chooser_matches.precisions,
        rte_cosine=ctx.get("rte_cosine"),
        rte_leg=ctx.get("rte_leg"),
        documentation=ctx.get("documentation"),
        analog_score=ctx.get("analog_score"),
        fp_separation=ctx.get("fp_separation"),
        has_direct_ion=float(ctx.get("has_direct_ion", 1.0)),
        few_peaks=float(ctx.get("few_peaks", 0.0)),
        neutral_mass=float(ctx.get("neutral_mass", np.nan)),
    )


def _gbdt_scores_for(tower_scores: np.ndarray, chooser_matches: ChooserMatches) -> np.ndarray:
    matrix = _gbdt_feature_matrix(tower_scores, chooser_matches)
    return chooser_matches.gbdt_chooser.score_matrix(matrix, feature_names=GBDT_CHOOSER_FEATURES)


def chosen_order(
    tower_scores: np.ndarray,
    chooser_matches: ChooserMatches | None,
    weight: float,
    *,
    pooled: int | None = None,
    doc_quota: int | None = None,
    keys: Sequence[str] | None = None,
) -> np.ndarray:
    """The places of a list already in the towers' order (`tower_scores`, best first), ordered again: its first
    `recorded` by `GbdtPubchemChooser` (when attached; with optional doc-protected quota union `top-(K - q) doc-free +
    top-q doc-aware` when `doc_quota` is set) or `tower score + weight x match`, best first, ties in the towers' order;
    the rest after them, as they were. Without matches the towers' order stays."""
    count = len(tower_scores)
    if chooser_matches is None or not chooser_matches.recorded:
        return np.arange(count)
    recorded = chooser_matches.recorded
    if doc_quota is not None:
        gbdt = chooser_matches.gbdt_chooser
        if gbdt is None or not gbdt.has_docfree:
            raise ValueError(
                "doc-protected quota union requires a GbdtPubchemChooser carrying a dedicated true doc-free twin "
                "(never fake doc-free by zeroing documentation in a doc-aware booster)"
            )
        matrix = _gbdt_feature_matrix(tower_scores, chooser_matches)
        da_scores = gbdt.score_matrix(matrix, feature_names=GBDT_CHOOSER_FEATURES)
        df_scores = gbdt.score_docfree_matrix(matrix, feature_names=GBDT_CHOOSER_FEATURES)
        assert df_scores is not None
        head = quota_union_order(
            df_scores,
            da_scores,
            pooled=recorded if pooled is None else int(pooled),
            doc_quota=int(doc_quota),
            keys=None if keys is None else keys[:recorded],
        )
        return np.concatenate([head, np.arange(recorded, count)])
    if chooser_matches.gbdt_chooser is not None:
        combined = _gbdt_scores_for(tower_scores, chooser_matches)
    else:
        combined = np.asarray(tower_scores[:recorded], dtype=np.float64) + weight * chooser_matches.matches
    return np.concatenate([np.argsort(-combined, kind="stable"), np.arange(recorded, count)])


def combined_scores(tower_scores: np.ndarray, chooser_matches: ChooserMatches | None, weight: float) -> np.ndarray:
    """Each place's score in the chooser's sense: GBDT chooser score or `tower score + weight x match` where a match
    was read, the tower score elsewhere. What the funnel is told beside `chosen_order`."""
    scores = np.asarray(tower_scores, dtype=np.float64).copy()
    if chooser_matches is not None and chooser_matches.recorded:
        if chooser_matches.gbdt_chooser is not None:
            scores[: chooser_matches.recorded] = _gbdt_scores_for(tower_scores, chooser_matches)
        else:
            scores[: chooser_matches.recorded] += weight * chooser_matches.matches
    return scores
