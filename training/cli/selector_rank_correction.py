"""CASMI selector rank correction."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from pydantic import ConfigDict

from cli.fit_pubchem_vote import SHARES
from src.candidates.datamodels import PooledCandidate
from src.candidates.documented_structures import DocumentationReader
from src.candidates.repository.documented_structure_repository import PUBCHEM_TABLE, DocumentedStructureRepository
from src.candidates.selector_features import candidate_kind
from src.candidates.selector_rank_correction import (
    EVIDENCE_SETS,
    WIDE_V3_SETS,
    feature_columns_for,
    rank_features_for,
)
from src.common.datamodels import FrozenModel
from src.common.settings import AppSettings
from src.evaluation.repository.kept_pool_repository import MANIFEST_FILE, KeptPoolRepository
from src.evaluation.repository.run_trace_repository import RunTraceRepository
from src.evaluation.repository.selector_score_repository import SelectorScoreRepository
from src.evaluation.selector_documentation import true_structures_undocumented
from src.evaluation.selector_reading import RememberingKeyer, read_world
from src.evaluation.separation_provenance import SEPARATION_FIELD, separation_kind_of_run
from src.evaluation.submission import TOP_K
from src.evaluation.tuning_exam import IN_NO_DATABASE

app = typer.Typer(no_args_is_help=True)


@app.callback()
def commands() -> None:
    """Training subcommands."""


FOLDS = 5
# A table's column naming the separation score its `fingerprint_separation_score` holds: "" or `native`.
SEPARATION_KIND_COLUMN = "separation_kind"


def _evidence(name: str) -> tuple[str, ...]:
    if name not in EVIDENCE_SETS:
        raise typer.BadParameter(f"Choose --evidence from {', '.join(EVIDENCE_SETS)}")
    return EVIDENCE_SETS[name]


def _pubchem_holds_solutions(pools: KeptPoolRepository, run: str, split: str) -> bool:
    manifest_path = pools.split_dir(run, split) / MANIFEST_FILE
    if manifest_path.exists():
        return bool(json.loads(manifest_path.read_text(encoding="utf-8"))["pubchem_holds_solutions"])
    return split not in IN_NO_DATABASE


def _documentation_reader(
    data: Path,
    pools: KeptPoolRepository,
    run: str,
    split: str,
    truth_df: pd.DataFrame,
    documentation_table: str | None,
) -> tuple[DocumentationReader, bool]:
    """Build the split's anti-leak `DocumentationReader` (`src/evaluation/selector_documentation.py`): on class 3
    and `*.nowhere` splits, mask the split's true structure keys (and caller masks `label == 1` candidates)."""
    docs = DocumentedStructureRepository(data).load(documentation_table)
    undocumented = true_structures_undocumented(read_world(split), _pubchem_holds_solutions(pools, run, split))
    if undocumented:
        absent = frozenset(set(truth_df["true_structure_key"].dropna().astype(str)) - {""})
        return DocumentationReader(docs, absent), True
    return DocumentationReader(docs, frozenset()), False


@app.command()
def collect(
    run: str,
    scores: str,
    split: str,
    output: Path,
    evidence: str = "s61",
    source_choices: bool = False,
    structures: bool = False,
    depth: int = TOP_K,
    documentation_table: str | None = None,
):
    """One split's first `depth` (default 25; 50 for `wide-v3`) distinct eligible candidates of the kept selector     scores, each with its row."""
    if depth < TOP_K:
        raise typer.BadParameter(f"--depth must be at least {TOP_K}")
    read = _evidence(evidence)
    is_wide_v3 = evidence in WIDE_V3_SETS
    columns = feature_columns_for(evidence)
    data = AppSettings().data_dir
    trace, pools = RunTraceRepository(data), KeptPoolRepository(data)
    keyer = RememberingKeyer(trace.load_ranking_keys(run))
    keyer.known.update(trace.load_pool_keys(run))
    for by_smiles in (trace.load_connectivity_keys(run, split) or {}).values():
        keyer.known.update(by_smiles)
    score_columns = ["run_id", "molecule_id", "place", "smiles", "structure_key", "score", "dropped", "rank"]
    if source_choices or is_wide_v3:
        score_columns.append("guard_led")
    table = SelectorScoreRepository(data).load_split(scores, split, score_columns)
    if set(table.run_id) != {run}:
        raise ValueError(f"{scores}/{split} does not belong to {run}")
    truth_df = pools.load_true_structures(run, split)
    truth = truth_df.set_index("molecule_id").true_smiles
    doc_reader: DocumentationReader | None = None
    true_undocumented = False
    if is_wide_v3 or documentation_table is not None:
        resolved_table = documentation_table if documentation_table is not None else PUBCHEM_TABLE
        doc_reader, true_undocumented = _documentation_reader(data, pools, run, split, truth_df, resolved_table)
    joined = ["molecule_id", "structure_key", "smiles"]
    kept = pools.load_pool_columns(run, split, [*joined, "place", "in_pool", "groups", *read])
    eligible = table[~table.dropped].sort_values(["score", "place"], ascending=[False, True], kind="stable")
    rows = eligible.merge(kept[kept.in_pool].drop(columns="place"), on=joined, how="left", validate="one_to_one")
    if rows.in_pool.isna().any():
        raise ValueError("A scored candidate has no row in its source pool")
    expected = table.groupby("molecule_id")["rank"].first().to_dict()
    # Pre-split eligible rows and padding smiles by molecule_id using integer index arrays (avoids groupby.get_group).
    eligible_indices = rows.groupby("molecule_id", sort=False).indices
    pad_df = kept[~kept.in_pool].sort_values("place")
    pad_smiles_all = pad_df["smiles"].tolist()
    pad_indices = pad_df.groupby("molecule_id", sort=False).indices

    skeys_all = rows["structure_key"].tolist()
    smiles_all = rows["smiles"].tolist()
    groups_all = rows["groups"].tolist()
    scores_all = rows["score"].to_numpy() if (source_choices or is_wide_v3) else None
    guards_all = rows["guard_led"].to_numpy() if (source_choices or is_wide_v3) else None
    read_cols_all = {name: rows[name].tolist() for name in read}

    feat_chunks: list[np.ndarray] = []
    mol_ids_col: list[str] = []
    labels_col: list[int] = []
    places_col: list[int] = []
    padding_rr_col: list[float] = []
    fold_keys_col: list[str | None] = []
    smiles_col: list[str | None] = []
    kinds_col: list[int | None] = []
    sel_scores_col: list[float] = []
    guard_led_col: list[bool] = []
    doc_col: list[float | None] = []
    n_cols = len(columns)

    for mid, answer in truth.items():
        correct = keyer.key(answer)
        ranked, seen, labels = [], set(), []
        source_scores = []
        mol_sel_scores: list[float] = []
        mol_guard_led: list[bool] = []
        mol_docs: list[float | None] = []
        idxs = eligible_indices.get(mid)
        if idxs is not None:
            for r_i in idxs:
                smi = smiles_all[r_i]
                key = keyer.key(smi)
                if not key or key in seen:
                    continue
                seen.add(key)
                is_answer = int(key == correct)
                skey = skeys_all[r_i]
                doc_val: float | None = None
                if doc_reader is not None:
                    doc_val = None if (true_undocumented and is_answer) else doc_reader.documentation_of(skey)
                grp_text = groups_all[r_i]
                cand = PooledCandidate(
                    structure_key=skey,
                    smiles=smi,
                    mass_error_ppm=0.0,
                    groups=(grp_text or "").split("+") if grp_text else (),
                    documentation=doc_val,
                    **{name: read_cols_all[name][r_i] for name in read},
                )
                ranked.append(cand)
                labels.append(is_answer)
                if doc_reader is not None:
                    mol_docs.append(doc_val)
                if is_wide_v3 or source_choices:
                    s_val = float(scores_all[r_i])
                    g_val = bool(guards_all[r_i])
                    mol_sel_scores.append(s_val)
                    mol_guard_led.append(g_val)
                    if source_choices:
                        source_scores.append((candidate_kind(cand), s_val, g_val))
                if len(ranked) == depth:
                    break
        labels_25 = labels[:TOP_K]
        rank_25 = labels_25.index(1) + 1 if 1 in labels_25 else 0
        padding_rr = 0.0
        p_idxs = pad_indices.get(mid)
        if not rank_25 and len(ranked) < TOP_K and p_idxs is not None:
            for p_i in p_idxs:
                key = keyer.key(pad_smiles_all[p_i])
                if key is None or key in seen:
                    continue
                seen.add(key)
                if key == correct:
                    rank_25 = len(seen)
                    padding_rr = 1 / rank_25
                    break
                if len(seen) == TOP_K:
                    break
        if mid in expected:
            saved = expected[mid]
            if rank_25 != (saved if 0 < saved <= TOP_K else 0):
                raise ValueError(f"{split}/{mid} gives rank {rank_25}, saved {saved}")
        # Mark an empty list with a placeholder so that its zero still enters each evaluation denominator.
        if is_wide_v3:
            feats = rank_features_for(ranked, evidence, selector_scores=mol_sel_scores, guard_led=mol_guard_led)
        else:
            feats = rank_features_for(ranked, evidence)
        if len(feats) == 0:
            feats = np.full((1, n_cols), np.nan, dtype=np.float64)
            labels = [0]
            places = [0]
            m_smiles = [None]
            m_src = [(None, np.nan, False)]
            m_docs = [None]
        else:
            places = list(range(1, len(feats) + 1))
            m_smiles = [candidate.smiles for candidate in ranked]
            m_src = source_scores
            m_docs = mol_docs
        m_len = len(feats)
        feat_chunks.append(feats)
        mol_ids_col.extend([mid] * m_len)
        labels_col.extend(labels)
        places_col.extend(places)
        padding_rr_col.extend([padding_rr] * m_len)
        fold_keys_col.extend([correct] * m_len)
        if structures:
            smiles_col.extend(m_smiles)
        if source_choices:
            for k_val, s_val, g_val in m_src:
                kinds_col.append(k_val)
                sel_scores_col.append(s_val)
                guard_led_col.append(g_val)
        if doc_reader is not None and not is_wide_v3:
            doc_col.extend(m_docs)

    all_feats = np.vstack(feat_chunks) if feat_chunks else np.empty((0, n_cols), dtype=np.float64)
    table = pd.DataFrame(all_feats, columns=columns)
    if structures:
        table["smiles"] = smiles_col
    table["split"] = split
    table["molecule_id"] = mol_ids_col
    table["label"] = labels_col
    table["place"] = places_col
    table["padding_rr"] = padding_rr_col
    table["fold_key"] = fold_keys_col
    if source_choices:
        table["kind"] = kinds_col
        if "selector_score" not in table.columns:
            table["selector_score"] = sel_scores_col
        table["guard_led"] = guard_led_col
    if doc_reader is not None and not is_wide_v3:
        table["documentation"] = doc_col
    if SEPARATION_FIELD in read:
        kind = separation_kind_of_run(pools.runs_dir, run)
        table[SEPARATION_KIND_COLUMN] = kind.value if kind else ""
    table.to_parquet(output, index=False)


def world_weights(train: pd.DataFrame, rows: pd.DataFrame, cal_weight: float = 1.0) -> list[float]:
    """Each of `rows`' weight in a fit to `train`: its world's share of the mixture (`SHARES`) over the molecules of
    its world and panel in `train`, those without their true structure among the shortlisted candidates counted too,
    a world's panels alike; times the molecules of `train`, so that the weights are near 1. When `cal_weight != 1.0`,
    scales rows of `panel == "calibration"` by `cal_weight` and renormalizes total weight sum."""
    molecules = train.drop_duplicates(["panel", "split", "molecule_id"])
    group_counts = molecules.groupby(["world", "panel"]).size().to_dict()
    sources = molecules.groupby("world").panel.nunique().to_dict()
    base = [
        SHARES[w] / (group_counts[w, s] * sources[w]) * len(molecules)
        for w, s in zip(rows.world, rows.panel, strict=True)
    ]
    if cal_weight == 1.0 or not len(base):
        return base
    arr = np.asarray(base, dtype=np.float64)
    scaled = np.where(rows["panel"].to_numpy() == "calibration", arr * cal_weight, arr)
    total = float(scaled.sum())
    if total > 0.0:
        scaled *= float(arr.sum()) / total
    return scaled.tolist()


class CorrectionPanels(FrozenModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # What the whole fit is fitted to: the four cells, with `mixed` 500 organizer molecules, with `near` the near
    # worlds too.
    training: pd.DataFrame
    # In no fit: the organizer's held 250, and with `mixed` its reserved 250.
    validation: pd.DataFrame
    # The four cells: read out of fold as `public-oof`.
    public: pd.DataFrame
    # The other panels of the fit that are read out of fold, by name (`calibration`, `near`).
    folded: dict[str, pd.DataFrame]
    # `s-public`'s three near worlds, in the fit (`near`) or only read (`read_near`).
    near: pd.DataFrame | None = None
    # `t1-own`, in no fit: read by the cells' fold models as `t1-own-oof`.
    own: pd.DataFrame | None = None


if __name__ == "__main__":
    app()
