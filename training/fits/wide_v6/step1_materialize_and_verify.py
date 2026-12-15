"""CASMI step1 materialize and verify."""

from __future__ import annotations

import argparse
import sys
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.candidates.candidate_union import heavy_atom_signature
from src.evaluation.b_panel import DEVELOPMENT_FOLDS, panel_fold
from src.evaluation.metric import RankingScorer
from src.evaluation.repository.kept_pool_repository import LANDED_MANIFEST_FILE, POOL_FILE, KeptPoolRepository
from src.evaluation.repository.run_trace_repository import RunTraceRepository
from src.evaluation.selector_reading import RememberingKeyer


EXPECTED_MATERIALIZED_SPLITS = (
    "s-timstof.database",
    "s-timstof.pubchem",
    "s-timstof-held.database",
    "s-timstof-held.pubchem",
    "s-timstof-held.nowhere",
    "s-timstof-fit.database",
    "s-timstof-fit.pubchem",
    "s-timstof-fit.nowhere",
    "s-public.database",
    "s-public.pubchem",
    "s-public.nowhere",
    "t3-far",
    "t2-far-pubchem",
    "t1",
    "t1-own",
    "t2-coconut",
    "o-new-held.pubchem",
    "o-new-held.nowhere",
)


def _run_cli(cmd: list[str], cwd: Path) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def materialize_missing_worlds(data_dir: Path, run_id: str, repo_root: Path) -> None:
    """Materialize world pools from directly traced base splits without clobbering `*.nowhere`."""
    kept_repo = KeptPoolRepository(data_dir)
    if (kept_repo.split_dir(run_id, "s-timstof") / POOL_FILE).is_file() and not (
        kept_repo.split_dir(run_id, "s-timstof-fit.database") / POOL_FILE
    ).is_file():
        _run_cli(
            [
                "env",
                "-u",
                "VIRTUAL_ENV",
                f"CASMI_DATA_DIR={data_dir}",
                sys.executable,
                "-m",
                "cli.selector",
                "pools",
                run_id,
                "--splits",
                "s-timstof",
                "--held-out",
                "250",
                "--worlds",
                "database,pubchem",
                "--workers",
                "1",
            ],
            repo_root,
        )
    if (kept_repo.split_dir(run_id, "s-public") / POOL_FILE).is_file() and not (
        kept_repo.split_dir(run_id, "s-public.database") / POOL_FILE
    ).is_file():
        _run_cli(
            [
                "env",
                "-u",
                "VIRTUAL_ENV",
                f"CASMI_DATA_DIR={data_dir}",
                sys.executable,
                "-m",
                "cli.selector",
                "pools",
                run_id,
                "--splits",
                "s-public",
                "--worlds",
                "database,pubchem",
                "--workers",
                "1",
            ],
            repo_root,
        )
    if (kept_repo.split_dir(run_id, "o-new-held") / POOL_FILE).is_file() and not (
        kept_repo.split_dir(run_id, "o-new-held.nowhere") / POOL_FILE
    ).is_file():
        _run_cli(
            [
                "env",
                "-u",
                "VIRTUAL_ENV",
                f"CASMI_DATA_DIR={data_dir}",
                sys.executable,
                "-m",
                "cli.selector",
                "o-new-worlds",
                run_id,
                "--splits",
                "o-new-held",
                "--workers",
                "1",
            ],
            repo_root,
        )


def verify_split(
    data_dir: Path,
    run_id: str,
    split: str,
    keyer: RememberingKeyer,
    sig_cache: dict[str, object] | None = None,
) -> dict:
    """Run strict anti-poison, dev-only fold hygiene, schema, and reach diagnostics on one split."""
    repo = KeptPoolRepository(data_dir)
    ck_map = RunTraceRepository(data_dir).load_connectivity_keys(run_id, split)
    if ck_map:
        for by_mol in ck_map.values():
            keyer.known.update(by_mol)
    split_dir = repo.split_dir(run_id, split)
    pool_path = split_dir / POOL_FILE
    table = pq.read_table(pool_path)
    schema = table.schema

    # 1. Zero NaN/Inf in floating columns
    nan_cols: dict[str, int] = {}
    for field in schema:
        if pa.types.is_floating(field.type):
            col = table[field.name]
            valid = ~col.is_null().to_numpy(zero_copy_only=False)
            vals = col.to_numpy(zero_copy_only=False)[valid]
            bad = int((~np.isfinite(vals)).sum())
            if bad:
                nan_cols[field.name] = bad
    if nan_cols:
        raise AssertionError(f"{run_id}/{split}: non-finite float values in {nan_cols}")

    # 2. Required boolean & writer columns
    for bcol in ("in_wr1", "in_fp4", "is_cbw_echo", "top1_in_cat"):
        if bcol not in schema.names:
            raise AssertionError(f"{run_id}/{split}: missing column {bcol}")
        if schema.field(bcol).type != pa.bool_():
            raise AssertionError(f"{run_id}/{split}: expected pa.bool_() for {bcol}, got {schema.field(bcol).type}")

    landed_source = None
    landed_manifest = split_dir / LANDED_MANIFEST_FILE
    if landed_manifest.is_file():
        landed_source = json.loads(landed_manifest.read_text(encoding="utf-8")).get("source")

    mol_df = pd.read_parquet(
        split_dir / "kept_molecules.parquet", columns=["molecule_id", "true_smiles", "true_structure_key"]
    )
    pool_df = table.select(
        [
            "molecule_id",
            "in_pool",
            "smiles",
            "structure_key",
            "groups",
            "writer_beam_rank",
            "arm_d_rank",
            "rho_novel_cat",
            "n_raw_beam",
            "top1_in_cat",
        ]
    ).to_pandas()
    pool_df = pool_df[pool_df["in_pool"].astype(bool)]
    pool_groups = pool_df.groupby("molecule_id", sort=False).indices

    n_mols = len(mol_df)
    non_dev = 0
    beam25 = 0
    written25 = 0
    written30 = 0
    arm_r_reach = 0
    full_reach = 0
    missing_query_meta = 0
    written_in_arm_r = 0
    total_arm_d = 0

    if sig_cache is None:
        sig_cache = {}

    def _sig(smi: str) -> object:
        if smi not in sig_cache:
            sig_cache[smi] = heavy_atom_signature(smi)
        return sig_cache[smi]

    for mol_row in mol_df.itertuples(index=False):
        mid = str(mol_row.molecule_id)
        tsmi = str(mol_row.true_smiles)
        tskey = str(mol_row.true_structure_key)
        true_ck = keyer.key(tsmi) or tskey
        if panel_fold(true_ck) not in DEVELOPMENT_FOLDS:
            non_dev += 1

        idx_rows = pool_groups.get(mid)
        if idx_rows is None or len(idx_rows) == 0:
            continue
        sub = pool_df.iloc[idx_rows]
        groups_col = sub["groups"].fillna("").astype(str).tolist()
        is_wr = ["written" in g.split("+") for g in groups_col]
        arm_r_idx = [i for i, f in enumerate(is_wr) if not f]
        arm_d_idx = sorted(
            [i for i, f in enumerate(is_wr) if f],
            key=lambda i: (int(v) if pd.notna(v := sub["arm_d_rank"].iloc[i]) else 10**9),
        )
        total_arm_d += len(arm_d_idx)
        if any("written" in groups_col[i].split("+") for i in arm_r_idx):
            written_in_arm_r += 1
        if len(sub) > 1 and (
            sub["rho_novel_cat"].isna().all() or sub["n_raw_beam"].isna().all() or sub["top1_in_cat"].isna().all()
        ):
            missing_query_meta += 1

        tsig = _sig(tsmi)
        smis = sub["smiles"].astype(str).tolist()
        skeys = sub["structure_key"].astype(str).tolist()
        wb_ranks = sub["writer_beam_rank"].tolist()
        matched_rows: list[bool] = [
            (
                (tsig is None or (cs := _sig(smis[i])) is None or cs == tsig)
                and (keyer.key(smis[i]) or skeys[i]) == true_ck
            )
            for i in range(len(sub))
        ]

        in_b25 = any(matched_rows[i] and pd.notna(wb_ranks[i]) and int(wb_ranks[i]) <= 25 for i in range(len(sub)))
        in_d25 = any(matched_rows[i] for i in arm_d_idx[:25])
        in_d30 = in_d25 or any(matched_rows[i] for i in arm_d_idx[25:30])
        in_r = any(matched_rows[i] for i in arm_r_idx)
        if in_b25:
            beam25 += 1
        if in_d25:
            written25 += 1
        if in_d30:
            written30 += 1
        if in_r:
            arm_r_reach += 1
        if in_r or any(matched_rows[i] for i in arm_d_idx):
            full_reach += 1

    if non_dev:
        raise AssertionError(f"{run_id}/{split}: LEAK — found {non_dev} confirmation-fold {{3,4}} molecules!")
    if written_in_arm_r:
        raise AssertionError(f"{run_id}/{split}: WRITTEN leaked into Arm R groups in {written_in_arm_r} mols!")
    if missing_query_meta:
        raise AssertionError(
            f"{run_id}/{split}: missing rho_novel_cat/n_raw_beam/top1_in_cat on {missing_query_meta} mols!"
        )

    mrr25 = float("nan")
    ms_path = split_dir / "molecule_scores.csv"
    sub_path = split_dir / "submission.csv"
    sol_path = split_dir / "solution.csv"
    if ms_path.is_file():
        mrr25 = float(pd.read_csv(ms_path)["reciprocal_rank"].mean())
    elif sub_path.is_file() and sol_path.is_file():
        sub_df = pd.read_csv(sub_path)
        sol_df = pd.read_csv(sol_path)
        rankings = {str(r.molecule_id): str(r.smiles).split(";") for r in sub_df.itertuples(index=False)}
        truth = {str(r.molecule_id): str(r.smiles) for r in sol_df.itertuples(index=False)}
        res = RankingScorer(keyer).score(truth, rankings)
        mrr25 = float(res.mean_reciprocal_rank)

    return {
        "split": split,
        "molecules": n_mols,
        "non_dev_leaks": non_dev,
        "beam25_pct": round(100.0 * beam25 / max(n_mols, 1), 2),
        "written25_pct": round(100.0 * written25 / max(n_mols, 1), 2),
        "written30_pct": round(100.0 * written30 / max(n_mols, 1), 2),
        "arm_r_reach_pct": round(100.0 * arm_r_reach / max(n_mols, 1), 2),
        "full_reach_pct": round(100.0 * full_reach / max(n_mols, 1), 2),
        "mean_arm_d": round(total_arm_d / max(n_mols, 1), 2),
        "mrr25": None if np.isnan(mrr25) else round(mrr25, 4),
        "landed_source": landed_source,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--run-id", default="W6-DEV-TWIN")
    parser.add_argument("--splits", default=",".join(EXPECTED_MATERIALIZED_SPLITS))
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--out-json", type=Path, default=Path("data/scratch/wide_v6/step1_trace_audit.json"))
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    if args.materialize:
        materialize_missing_worlds(args.data_dir, args.run_id, repo_root)

    rkeys = RunTraceRepository(args.data_dir).load_ranking_keys(args.run_id)
    keyer = RememberingKeyer(rkeys or {})
    sig_cache: dict[str, object] = {}
    kept_repo = KeptPoolRepository(args.data_dir)
    rows: list[dict] = []
    for sp in [s.strip() for s in args.splits.split(",") if s.strip()]:
        if not (kept_repo.split_dir(args.run_id, sp) / POOL_FILE).is_file():
            if args.allow_missing:
                print(f"  [SKIP MISSING] {args.run_id}/{sp}")
                continue
            raise FileNotFoundError(f"Missing traced split {args.run_id}/{sp}")
        row = verify_split(args.data_dir, args.run_id, sp, keyer, sig_cache)
        rows.append(row)
        print(
            f"  [OK] {sp:24s} n={row['molecules']:4d} | beam25={row['beam25_pct']:5.1f}% "
            f"wr30={row['written30_pct']:5.1f}% R_reach={row['arm_r_reach_pct']:5.1f}% "
            f"MRR={row['mrr25']} landed={row['landed_source']}",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"run_id": args.run_id, "splits": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved audit report to {args.out_json}")


if __name__ == "__main__":
    main()
