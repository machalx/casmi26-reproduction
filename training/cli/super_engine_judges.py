"""CASMI super engine judges."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from src.common.content_hash import file_sha256
from src.common.settings import AppSettings
from src.decoder.datamodels import AnalogJudgeMode, DecoderPrecision
from src.decoder.judge import DecoderStructureJudge
from src.decoder.repository.structure_decoder_repository import StructureDecoderRepository
from src.spectra.datamodels import Spectrum

JUDGES: dict[str, str] = {
    "disc": "ws-fp4-judge-disc",
    "rtr10": "ws-rtrd2z-10add",
}
EXPECTED_DEV_ROWS = 4538
DEV_FOLDS = (0, 1, 2)


def _spectra_fingerprint(items: list[tuple[int, Spectrum]]) -> str:
    """Lossless SHA-256 of the exact ordered spectra sequence passed to `DecoderStructureJudge`."""
    h = hashlib.sha256()
    for _, spec in items:
        h.update(spec.spectrum_id.encode("utf-8"))
        h.update(b"\x00")
        h.update(spec.adduct.encode("utf-8"))
        h.update(b"\x00")
        h.update(np.float64(spec.precursor_mz).tobytes())
        h.update(np.int64(len(spec.mzs)).tobytes())
        h.update(np.ascontiguousarray(spec.mzs, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(spec.intensities, dtype=np.float64).tobytes())
    return h.hexdigest()


def load_dev_union_roster(root: Path) -> pd.DataFrame:
    """Load all 4,538 dev `{0, 1, 2}` rows (`is_fresh250 == False`) from the promotion capture."""
    cols = [
        "split",
        "molecule_id",
        "outer_fold",
        "is_fresh250",
        "spectrum_rows",
        "union_smiles",
        "union_connectivity_keys",
        "union_arm_d_mask",
    ]
    df = pq.read_table(
        root / "s111_oof_promotion_capture.parquet",
        columns=cols,
        filters=[("outer_fold", "in", list(DEV_FOLDS)), ("is_fresh250", "=", False)],
        use_threads=False,
    ).to_pandas()
    if len(df) != EXPECTED_DEV_ROWS or df.duplicated(["split", "molecule_id"]).any():
        raise ValueError(f"Unexpected development roster: rows={len(df)}")
    if not set(df["outer_fold"].unique()).issubset(set(DEV_FOLDS)):
        raise ValueError(f"HYGIENE VIOLATION: folds outside {DEV_FOLDS}")
    if bool(df["is_fresh250"].any()):
        raise ValueError("HYGIENE VIOLATION: fresh250 present in development roster")
    return df


def spectra_for(path: Path, mids) -> dict[str, list[tuple[int, Spectrum]]]:
    """Load kept spectra for `mids` preserving original spectrum row order."""
    spectra: dict[str, list[tuple[int, Spectrum]]] = {}
    table = pq.read_table(
        path / "kept_spectra.parquet",
        filters=[("molecule_id", "in", list(mids))],
        use_threads=False,
    )
    for row in table.to_pylist():
        obj = Spectrum(
            spectrum_id=row["spectrum_id"],
            adduct=row["adduct"],
            precursor_mz=row["precursor_mz"],
            mzs=np.asarray(row["mzs"], dtype=np.float64),
            intensities=np.asarray(row["intensities"], dtype=np.float64),
        )
        spectra.setdefault(row["molecule_id"], []).append((row["row"], obj))
    return spectra


def run(root: Path, output: Path, *, judge_aliases: tuple[str, ...] = ("disc", "rtr10")) -> None:
    t0 = time.monotonic()
    data = AppSettings().data_dir
    trace = data / "validation/runs/W6-DEV-TWIN"
    precision = DecoderPrecision(json.loads((trace / "profile.json").read_text())["profile"]["decoder_precision"])
    device = torch.device("cuda")
    repo = StructureDecoderRepository(data)

    judges: dict[str, DecoderStructureJudge] = {}
    for alias in judge_aliases:
        name = JUDGES[alias]
        digest = file_sha256(repo.weights_path(name))
        if repo.trained_on_everything(name) or repo.weights_hash(name) != digest:
            raise ValueError(f"HYGIENE VIOLATION: refuse full training fit or changed weights for {name}")
        print(f"[judge] alias={alias} model={name} precision={precision.value} sha256={digest[:16]}", flush=True)
        network = repo.load(name, device, load_analog_retriever=False)
        judges[alias] = DecoderStructureJudge(network, device, precision, analog_mode=AnalogJudgeMode.OFF)

    df = load_dev_union_roster(root)
    print(f"[roster] loaded {len(df)} dev rows in {time.monotonic() - t0:.1f}s", flush=True)

    # Deduplicate across splits by exact spectra_fingerprint -> ordered union of unique SMILES.
    unique_specs: dict[str, list[Spectrum]] = {}
    unique_smiles: dict[str, list[str]] = {}
    unique_smiles_set: dict[str, set[str]] = {}
    row_records: list[tuple[str, str, str, list[tuple[str, str, int, int]]]] = []

    for split, split_df in df.groupby("split", sort=True):
        mids = split_df["molecule_id"].tolist()
        spec_map = spectra_for(trace / str(split), mids)
        for row in split_df.itertuples(index=False):
            items = spec_map[row.molecule_id]
            indices = tuple(row.spectrum_rows)
            if tuple(i for i, _ in items) != indices:
                raise ValueError(f"Mismatched spectrum rows on {split}/{row.molecule_id}")
            fp = _spectra_fingerprint(items)
            if fp not in unique_specs:
                unique_specs[fp] = [s for _, s in items]
                unique_smiles[fp] = []
                unique_smiles_set[fp] = set()
            seen_arm = [0, 0]
            slate: list[tuple[str, str, int, int]] = []
            fp_list = unique_smiles[fp]
            fp_set = unique_smiles_set[fp]
            for smi, key, arm in zip(
                row.union_smiles, row.union_connectivity_keys, row.union_arm_d_mask, strict=True
            ):
                arm_i = int(arm)
                seen_arm[arm_i] += 1
                slate.append((str(key), str(smi), arm_i, seen_arm[arm_i]))
                if smi not in fp_set:
                    fp_set.add(smi)
                    fp_list.append(str(smi))
            row_records.append((str(split), str(row.molecule_id), fp, slate))

    total_unique_pairs = sum(len(v) for v in unique_smiles.values())
    total_expanded_pairs = sum(len(s) for _, _, _, s in row_records)
    print(
        f"[dedup] unique_spectra_groups={len(unique_specs)} "
        f"unique_pairs={total_unique_pairs} expanded_rows={total_expanded_pairs} "
        f"prep_elapsed={time.monotonic() - t0:.1f}s",
        flush=True,
    )

    # Score every unique (spectra_fingerprint, smiles) once per judge.

    scores: dict[str, dict[str, dict[str, tuple[float, float]]]] = {alias: {} for alias in judge_aliases}
    fp_keys = list(unique_specs.keys())
    for alias in judge_aliases:
        t_j = time.monotonic()
        judge = judges[alias]
        alias_cache = scores[alias]
        none_count = 0
        for idx, fp in enumerate(fp_keys, start=1):
            specs = unique_specs[fp]
            smiles_list = unique_smiles[fp]
            lp = judge.log_probabilities(specs, smiles_list)
            fp_scores: dict[str, tuple[float, float]] = {}
            for smi, gs, gf in zip(smiles_list, lp.given_spectra, lp.given_formula, strict=True):
                if gs is None or gf is None:
                    none_count += 1
                    fp_scores[smi] = (float("nan"), float("nan"))
                else:
                    fp_scores[smi] = (float(gs), float(gf))
            alias_cache[fp] = fp_scores
            if idx % 250 == 0 or idx == len(fp_keys):
                print(
                    f"[score:{alias}] {idx}/{len(fp_keys)} groups "
                    f"elapsed={time.monotonic() - t_j:.1f}s none={none_count}",
                    flush=True,
                )

    # Expand back to all 4,538 queries x full union candidates.
    out_split: list[str] = []
    out_mid: list[str] = []
    out_ck: list[str] = []
    out_smiles: list[str] = []
    out_arm: list[int] = []
    out_rank: list[int] = []
    out_cols: dict[str, list[float]] = {}
    for alias in judge_aliases:
        out_cols[f"{alias}_spec"] = []
        out_cols[f"{alias}_formula"] = []
        out_cols[f"{alias}_net"] = []

    for split, mid, fp, slate in row_records:
        for key, smi, arm_i, rank_i in slate:
            out_split.append(split)
            out_mid.append(mid)
            out_ck.append(key)
            out_smiles.append(smi)
            out_arm.append(arm_i)
            out_rank.append(rank_i)
            for alias in judge_aliases:
                gs, gf = scores[alias][fp][smi]
                out_cols[f"{alias}_spec"].append(gs)
                out_cols[f"{alias}_formula"].append(gf)
                out_cols[f"{alias}_net"].append(gs - gf if (np.isfinite(gs) and np.isfinite(gf)) else float("nan"))

    out_df = pd.DataFrame(
        {
            "split": out_split,
            "molecule_id": out_mid,
            "ck": out_ck,
            "smiles": out_smiles,
            "arm": np.asarray(out_arm, dtype=np.int8),
            "rank": np.asarray(out_rank, dtype=np.int16),
            **{k: np.asarray(v, dtype=np.float64) for k, v in out_cols.items()},
        }
    )

    expected_non_empty = sum(1 for _, _, _, slate in row_records if slate)
    n_queries = out_df.groupby(["split", "molecule_id"]).ngroups
    nan_summary = {k: int(out_df[k].isna().sum()) for k in out_cols}
    print(
        f"[verify] rows={len(out_df)} queries={n_queries}/{expected_non_empty} "
        f"(total_roster={len(row_records)}/{EXPECTED_DEV_ROWS}, empty_union={len(row_records) - expected_non_empty}) "
        f"nans={nan_summary} total_elapsed={time.monotonic() - t0:.1f}s",
        flush=True,
    )
    if len(row_records) != EXPECTED_DEV_ROWS or n_queries != expected_non_empty:
        raise ValueError(
            f"Unexpected coverage: total_roster={len(row_records)}/{EXPECTED_DEV_ROWS}, "
            f"non_empty_queries={n_queries}/{expected_non_empty}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(output, index=False)
    print(f"[done] wrote {output} ({output.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        type=Path,
        help="Capture folder containing s111_oof_promotion_capture.parquet",
    )
    parser.add_argument(
        "output",
        type=Path,
        help="Output parquet path for full-union dev judge scores",
    )
    parser.add_argument(
        "--judges",
        nargs="+",
        default=["disc", "rtr10"],
        choices=sorted(JUDGES.keys()),
        help="Judge aliases to score (default: disc rtr10)",
    )
    args = parser.parse_args()
    run(args.root, args.output, judge_aliases=tuple(args.judges))
