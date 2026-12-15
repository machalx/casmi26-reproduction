"""Reproduce the two CASMI pipelines with isolated inputs and audited CSV outputs."""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq

import reproduce
import train

FORMULA = Path("models/formula_ranker/fr-f12x-v2-everything.json")
CORPUS = Path("decoder/corpora/all-2026-11-everything/structures.parquet")
CORPUS_SHA = "e71ef3465ac52eeb15f490d4986f209ce234ce59bf2ef1f1af155ce6a194f2d9"
FORMULA_INPUTS = (
    "external/formula_counts__all-2026-11-everything.parquet",
    "external/structure_database.parquet",
    "models/round_trip_encoder/rte-1b-all-everything/model.json",
    "models/round_trip_encoder/rte-1b-all-everything/weights.pt",
)


def check_csv(path, expected_ids):
    expected = set(expected_ids)
    if not expected:
        raise ValueError("Empty evaluation set")
    seen = set()
    counts = []
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != ["molecule_id", "smiles"]:
            raise ValueError("Incorrect CSV header")
        for index, row in enumerate(rows, 1):
            key = row["molecule_id"]
            if None in row or not key or key in seen or key not in expected:
                raise ValueError(f"Unknown, duplicate or malformed prediction at row {index}")
            choices = [s.strip() for s in (row["smiles"] or "").split(";")]
            if not all(choices) or len(choices) > 25 or len(set(choices)) != len(choices):
                raise ValueError(f"Empty, duplicate or excess guesses at row {index}")
            if choices == ["C"]:
                raise ValueError(f"Fallback row detected at row {index}")
            counts.append(len(choices))
            seen.add(key)
    if seen != expected:
        raise ValueError(f"Missing predictions for {len(expected - seen)} molecules")
    return {
        "molecules": len(seen),
        "guesses": sum(counts),
        "min_guesses": min(counts),
        "max_guesses": max(counts),
        "sha256": reproduce.digest(path),
    }


def test_ids(path):
    ids = pq.read_table(path, columns=["molecule_id"]).column(0).to_pylist()
    if None in ids:
        raise ValueError("The test file contains a missing molecule identifier")
    return set(map(str, ids))


def new_folder(path):
    if path.resolve().is_relative_to(train.ROOT) or path.is_symlink() or path.exists():
        raise ValueError("Choose a new output directory outside this checkout")
    path.mkdir(parents=True, mode=0o700)


def collect(releases, competition, assets, test, rebuild_formula):
    """Deduplicate shared inputs by logical path. A refit never reads the deployed formula model."""
    plans = {k: reproduce.manifest(k) for k in releases}
    files = {}
    for plan in plans.values():
        for key, spec in plan["inputs"].items():
            if key in files and files[key]["sha256"] != spec["sha256"]:
                raise ValueError(f"Conflicting releases for {key}")
            files[key] = spec
    if rebuild_formula:
        del files[str(FORMULA)]
    sources = reproduce.inputs({"inputs": files}, assets, competition, test)
    return plans, sources


def prediction_fingerprint(plan, model_sha):
    """Update just the refitted file in a copy of the release's file digests."""
    layer = "s109" if plan["release"] == "S109" else "engine"
    config = json.loads((train.ROOT / layer / "src/pipeline/release.json").read_bytes())
    files = {f["hashed"]: f["sha256"] for f in config["files"] if f["exists"]}

    def fingerprint():
        payload = {"settings": config["settings_fingerprint"], "files": files}
        data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(data).hexdigest()[:10]

    if fingerprint() != plan["run"] or files[str(FORMULA)] != plan["inputs"][str(FORMULA)]["sha256"]:
        raise ValueError("Inconsistent original formula model or release fingerprint")
    files[str(FORMULA)] = model_sha
    return fingerprint()


def fit_formula(sources, corpus, folder, expected, *, rows=None, require_exact=True):
    if FORMULA in sources:
        raise ValueError("An existing formula model is not a training input")
    if (corpus is None) == (rows is None):
        raise ValueError("Choose the prepared corpus or verified derived rows")
    if corpus is not None and reproduce.digest(corpus) != CORPUS_SHA:
        raise ValueError("The corpus differs from the original all-data snapshot")
    folder.mkdir(mode=0o700)
    if rows is not None:
        checks = json.loads((train.ROOT / "manifests/formula-rows.json").read_bytes())
        train.attach(rows, folder, ["derived-rows"], manifest=checks)
        train.run_stage(folder, "formula", start=2)
    else:
        for name in (Path("train.parquet"), CORPUS, *map(Path, FORMULA_INPUTS)):
            dest = folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(corpus.resolve() if name == CORPUS else sources[name])
        train.run_stage(folder, "formula")
    model = folder / FORMULA
    observed = reproduce.digest(model)
    (folder / "comparison.json").write_text(
        json.dumps({"observed": observed, "expected": expected}, indent=2) + "\n"
    )
    if require_exact and observed != expected:
        raise ValueError(
            "Formula refit differs from the submitted model. Inspect comparison.json. No original weights were substituted."
        )
    return model


def save_report(report, path):
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["replay", "formula", "scratch", "check"])
    parser.add_argument("--release", choices=(*reproduce.RELEASES, "both"), default="both")
    parser.add_argument(
        "--data", type=Path, required=True, help="Competition directory or complete input tree for scratch"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New run directory, or existing predictions for check"
    )
    parser.add_argument("--assets", type=Path, help="Authorized frozen pack for replay and formula")
    parser.add_argument("--test", type=Path, help="Explicit alternate test file for organizers")
    parser.add_argument("--corpus", type=Path, help="Structure corpus for formula training")
    parser.add_argument("--parts", type=int, choices=(1, 2), default=1)
    parser.add_argument("--rows", type=Path, help="Reuse a training root with the verified formula rows")
    parser.add_argument("--require-exact", action="store_true", help="Stop if the retrained formula file differs")
    args = parser.parse_args()
    if args.mode != "formula" and (args.corpus or args.rows or args.require_exact):
        parser.error("--corpus, --rows and --require-exact are specific to formula training")
    releases = reproduce.RELEASES if args.release == "both" else (args.release,)
    out = args.out.absolute()
    if args.mode == "check":
        expected = test_ids(args.test or args.data / "test.parquet")
        for release in releases:
            print(release, json.dumps(check_csv(out / f"{release}.csv", expected)))
        return
    if args.mode == "scratch" and (args.assets or args.corpus or args.test or args.parts != 1):
        parser.error(
            "Scratch rebuild uses the input tree's test file and a single GPU. Supply only --release, --data and --out."
        )
    if args.mode in ("replay", "formula") and not args.assets:
        parser.error("This mode requires --assets")
    if args.mode == "formula" and (args.corpus is None) == (args.rows is None):
        parser.error("Choose either --corpus or --rows for formula training")
    new_folder(out)
    start = time.monotonic()
    report = {"mode": args.mode, "parts": args.parts, "results": {}}
    if args.mode == "scratch":
        root = out / "training"
        train.initialize(args.data, root, None)
        for stage in train.sequence(args.release):
            train.run_stage(root, stage)
        test = root / "test.parquet"
    else:
        plans, sources = collect(releases, args.data, args.assets, args.test, args.mode == "formula")
        test = sources[Path("test.parquet")]
        if args.mode == "formula":
            expected = plans[releases[0]]["inputs"][str(FORMULA)]["sha256"]
            sources[FORMULA] = fit_formula(
                sources, args.corpus, out / "training", expected, rows=args.rows, require_exact=args.require_exact
            )
            observed = reproduce.digest(sources[FORMULA])
            report["formula"] = {
                "from": "rows" if args.rows else "corpus",
                "trained": observed,
                "submitted": expected,
                "exact": observed == expected,
            }
            report["runs"] = {k: prediction_fingerprint(v, observed) for k, v in plans.items()}
            if observed != expected:
                print(
                    "Newly fitted formula model differs. Predictions will use the fitted model and new run fingerprints.",
                    flush=True,
                )
            save_report(report, out / "report.json")
    expected_ids = test_ids(test)
    report["test_sha256"] = reproduce.digest(test)
    for release in releases:
        output = out / f"{release}.csv"
        if args.mode == "scratch":
            output.hardlink_to(root / f"{release}-refit.csv")
        else:
            plan = plans[release]
            if args.mode == "formula":
                plan = dict(plan, run=report["runs"][release])
            selected = {
                path: sources[path]
                for path in (Path("train.parquet"), Path("test.parquet"), *map(Path, plan["inputs"]))
            }
            options = SimpleNamespace(output=output, parts=args.parts, limit=None, test=args.test, release=release)
            reproduce.predict(options, plan, selected)
        report["results"][release] = check_csv(output, expected_ids)
        report["elapsed_seconds"] = round(time.monotonic() - start, 2)
        save_report(report, out / "report.json")
        print(release, json.dumps(report["results"][release]), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
