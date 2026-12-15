"""Measure formula-order agreement on the calibration partition of a regenerated row set."""

import argparse
import json
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import reproduce

MODEL = "models/formula_ranker/fr-f12x-v2-everything.json"
ROWS = "models/formula_ranker/rows/f72-50k-f12-rte-everything.parquet"


def selected_rows(path, features):
    keys = np.sort(pd.read_parquet(path, columns=["connectivity"]).connectivity.unique())
    chosen = set(np.random.default_rng(11).permutation(keys)[: len(keys) // 10])
    fields = list(dict.fromkeys(["molecule", "connectivity", "formula", "window", *features]))
    selected = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16384, columns=fields):
        frame = batch.to_pandas()
        selected.append(frame[(frame.window == 5) & frame.connectivity.isin(chosen)].copy())
    return pd.concat(selected, ignore_index=True).sort_values(["molecule", "formula"]).reset_index(drop=True)


def ranking(model, rows):
    values = rows[model["features"]].to_numpy(dtype=np.float64)
    score = np.zeros(len(rows), dtype=np.float64)
    for text in model["model_texts"]:
        booster = lightgbm.Booster(model_str=text)
        score += booster.predict(values, num_threads=2)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite model scores")
    ordered = rows.assign(score=score / len(model["model_texts"])).sort_values(
        ["molecule", "score", "formula"], ascending=[True, False, True]
    )
    return ordered.groupby("molecule", sort=True)["formula"].agg(tuple)


def compare(original, refit, rows_path):
    if original["features"] != refit["features"] or original["vote"] != refit["vote"]:
        raise ValueError("The formula inputs differ")
    rows = selected_rows(rows_path, original["features"])
    a, b = ranking(original, rows), ranking(refit, rows)
    if a.empty or not a.index.equals(b.index):
        raise ValueError("Mismatched or empty query sets")
    return {
        "role": "Formula calibration partition, no answer labels read",
        "molecules": len(a),
        "formula_candidates": len(rows),
        "same_first": sum(x[0] == y[0] for x, y in zip(a, b, strict=True)),
        "same_five_in_order": sum(x[:5] == y[:5] for x, y in zip(a, b, strict=True)),
        "same_complete_order": int((a == b).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    args = parser.parse_args()
    control = reproduce.checked_asset(args.assets, reproduce.manifest("S109")["inputs"][MODEL])
    report = compare(
        json.loads(control.read_bytes()), json.loads((args.training / MODEL).read_bytes()), args.training / ROWS
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
