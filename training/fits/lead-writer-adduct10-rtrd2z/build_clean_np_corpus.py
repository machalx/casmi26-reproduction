"""CASMI build clean np corpus."""

from __future__ import annotations

import json
import os
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

from cli.forward import _allowed_rows
from src.chem.structure_fragments import CHARGE_CARRIER
from src.evaluation.b_panel import PANEL_NAME
from src.evaluation.held_out_records import FORMULA, SMILES, STRUCTURE_KEY, HeldOutRows, _formula
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE
from src.forward.repository.fragment_generator_repository import selection_keys
from src.spectra.repository.competition_data_repository import (
    SMILES as TR_SMILES,
    SOURCE as TR_SOURCE,
    STRUCTURE_KEY as TR_KEY,
    CompetitionDataRepository,
)

DATA_DIR = Path(os.environ.get("CASMI_DATA_DIR", "data"))
OUT_PATH = Path("data/scratch/clean_np_corpus_nondirect.parquet")


def main() -> None:
    c = pd.read_parquet(
        DATA_DIR / "decoder/corpora/all-2026-11/structures.parquet",
        columns=[STRUCTURE_KEY, SMILES, "group"],
    )
    np_c = c[c["group"] == "natural products"].drop_duplicates(STRUCTURE_KEY).reset_index(drop=True)
    print(f"all-2026-11 natural products: {len(np_c)}")

    repo = CompetitionDataRepository(DATA_DIR)
    tr = repo.read_training_structures()
    tr_distinct = tr.drop_duplicates(TR_KEY)[[TR_KEY, TR_SMILES]].rename(
        columns={TR_KEY: STRUCTURE_KEY, TR_SMILES: SMILES}
    )

    roster = pd.read_parquet(DATA_DIR / "validation" / PANEL_NAME / "roster.parquet")
    roster_df = (
        roster[["answer_inchikey14", "answer_smiles"]]
        .rename(columns={"answer_inchikey14": STRUCTURE_KEY, "answer_smiles": SMILES})
        .drop_duplicates(STRUCTURE_KEY)
    )

    ex250_df = (
        tr[tr[TR_SOURCE] == DEFAULT_HELD_OUT_SOURCE]
        .drop_duplicates(TR_KEY)[[TR_KEY, TR_SMILES]]
        .rename(columns={TR_KEY: STRUCTURE_KEY, TR_SMILES: SMILES})
    )

    fit_mols = pd.read_parquet(DATA_DIR / "validation/runs/FF-NP-ORG/s-timstof-fit.nowhere/kept_molecules.parquet")
    fit_df = (
        fit_mols[["true_structure_key", "true_smiles"]]
        .rename(columns={"true_structure_key": STRUCTURE_KEY, "true_smiles": SMILES})
        .drop_duplicates(STRUCTURE_KEY)
    )

    fg_desc = json.loads((DATA_DIR / "models/forward/fg-all-adducts/model.json").read_text())
    fg_sel_keys = selection_keys(fg_desc)
    rows, tuning, validation = _allowed_rows(repo, tuple(CHARGE_CARRIER))
    fg_gen = (
        tr.iloc[rows]
        .drop_duplicates(TR_KEY)[[TR_KEY, TR_SMILES]]
        .rename(columns={TR_KEY: STRUCTURE_KEY, TR_SMILES: SMILES})
    )
    fg_sel_df = fg_gen[fg_gen[STRUCTURE_KEY].isin(fg_sel_keys)]
    fg_trained_df = fg_gen[~fg_gen[STRUCTURE_KEY].isin(fg_sel_keys)]
    tuning_df = tr_distinct[tr_distinct[STRUCTURE_KEY].isin(tuning)]
    val_df = tr_distinct[tr_distinct[STRUCTURE_KEY].isin(validation)]

    # Union all exclusions, including ALL distinct train.parquet structures so no tautomer of any measured
    # structure can enter the simulated store.
    all_excl = pd.concat(
        [roster_df, ex250_df, fit_df, tuning_df, val_df, fg_sel_df, fg_trained_df, tr_distinct],
        ignore_index=True,
    ).drop_duplicates(STRUCTURE_KEY)
    print(f"Combined exclusion structures: {len(all_excl)}")

    with get_context("spawn").Pool(16) as pool:
        formulas = pool.map(_formula, np_c[SMILES].astype(str).tolist(), chunksize=2048)
        np_table = np_c[[STRUCTURE_KEY, SMILES]].assign(**{FORMULA: formulas})

        finder_all = HeldOutRows(all_excl, pool.map)
        by_key_all, by_conn_all = finder_all.rows(np_table)
        excluded = by_key_all | by_conn_all
        clean_df = np_c.loc[~excluded, [STRUCTURE_KEY, SMILES]].reset_index(drop=True)
        print(
            f"Clean NP structures: {len(clean_df)} / {len(np_table)} "
            f"(excluded by_key={int(by_key_all.sum())}, by_conn_tautomer={int(by_conn_all.sum())}, total={int(excluded.sum())})"
        )

        # Re-verify zero overlap of clean_df against each exclusion group individually.
        clean_table = clean_df.assign(**{FORMULA: np_table.loc[~excluded, FORMULA].to_numpy()})
        for label, hdf in [
            ("b-panel-v1 (incl o-new-held & held-250)", roster_df),
            ("enveda-np-examples (held-250)", ex250_df),
            ("s-timstof-fit", fit_df),
            ("tuning", tuning_df),
            ("validation", val_df),
            ("fg-all-adducts selection", fg_sel_df),
            ("fg-all-adducts trained", fg_trained_df),
            ("all train.parquet structures", tr_distinct),
        ]:
            bk, bc = HeldOutRows(hdf, pool.map).rows(clean_table)
            assert int(bk.sum()) == 0 and int(bc.sum()) == 0, (
                f"Leak found vs {label}: key={bk.sum()}, conn={bc.sum()}"
            )
            print(f"  verified 0 overlap vs {label}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} ({len(clean_df)} rows, columns={list(clean_df.columns)})")


if __name__ == "__main__":
    main()
