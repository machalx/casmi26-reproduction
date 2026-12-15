"""Rebuild CASMI components in a separate training directory."""

import argparse
import datetime
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAINING = ROOT / "training"
RECIPES = json.loads((TRAINING / "recipes.json").read_text())
RAW = json.loads((TRAINING / "inputs.json").read_text())
CHECKS = json.loads((TRAINING / "comparisons.json").read_text())
SELECTOR = "models/selector/pch-st-r450w-n10-doc-sep-rt-tte-fg-r1-np.json"


def rel(path):
    item = Path(path)
    if not item.parts or item.is_absolute() or ".." in item.parts:
        raise ValueError(f"Unsafe input path {item}")
    return item


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_inputs(source, groups, manifest=None):
    checked = {}
    failed = []
    for key, spec in (RAW if manifest is None else manifest).items():
        if groups and spec["group"] not in groups:
            continue
        path = source / rel(key)
        if not path.is_file():
            failed.append(f"missing {key}")
        elif path.stat().st_size != spec["bytes"] or sha(path) != spec["sha256"]:
            failed.append(f"wrong bytes for {key}")
        else:
            checked[rel(key)] = path.resolve(strict=True)
    if failed:
        raise ValueError("Input validation failed\n" + "\n".join(failed))
    print(f"{len(checked)} source files verified", flush=True)
    return checked


def initialize(source, data, groups):
    """Populate an empty training area from the allowlist. No fitted weight files are imported."""
    if data.exists() or data.is_symlink() or data.resolve().is_relative_to(ROOT):
        raise ValueError("Use a new training directory outside the repository")
    verified = check_inputs(source, groups)
    data.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data.parent) as tmp:
        base = Path(tmp) / "data"
        base.mkdir(mode=0o700)
        for key, source_file in verified.items():
            dest = base / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(source_file)
        base.rename(data)


def attach(source, data, groups, *, manifest=None):
    """Attach an optional holdout roster or verification files to an existing training run."""
    data = data.resolve(strict=True)
    if not data.is_dir() or data.is_relative_to(ROOT):
        raise ValueError("Use a training area outside the repository")
    verified = check_inputs(source, groups, CHECKS if manifest is None else manifest)
    for key in verified:
        dest = data / key
        if not dest.resolve().is_relative_to(data) or dest.exists() or dest.is_symlink():
            raise ValueError(f"Refusing to overwrite or follow a link at {key}")
    for key, path in verified.items():
        dest = data / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst)


def materialize(work):
    """Overlay full training commands and repositories on the shared model code."""
    for layer in (ROOT / "engine", TRAINING):
        for file in layer.rglob("*"):
            if file.suffix not in {".py", ".json"} or not file.is_file():
                continue
            key = file.relative_to(layer)
            if key.parts[0] not in {"cli", "src", "fits", "audits"}:
                continue
            dest = work / key
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(file, dest)


def argv(tokens, work, data):
    entry, *args = tokens
    if "{prior}" in args:
        prior = json.loads((data / SELECTOR).read_text())["fitted_prior"]
        value = ",".join(repr(prior[k]) for k in ("references", "database", "pubchem", "nowhere"))
        args = [value if arg == "{prior}" else arg for arg in args]
    key = rel(entry)
    if key.parts[0] == "fits":
        if key.suffix != ".py" or not (work / key).is_file():
            raise ValueError(f"Missing fitting script {key}")
        command = [str(key)]
    else:
        if not entry.isidentifier() or not (work / "cli" / f"{entry}.py").is_file():
            raise ValueError(f"Unknown training module {entry}")
        command = ["-m", f"cli.{entry}"]
    return [sys.executable, "-Bs", *command, *args]


def environment_for_step(env, tokens):
    """Forked formula workers must use the CPU even on a training host with CUDA."""
    result = env.copy()
    if tokens[:2] == ["formula_ranker", "rows"]:
        result.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return result


def execute(data, name, steps, subroot=None, required=()):
    data = data.resolve(strict=True)
    if not data.is_dir() or data.is_relative_to(ROOT):
        raise ValueError("Use a training area outside the repository")
    missing = [key for key in required if not (data / rel(key)).exists()]
    if missing:
        raise ValueError(f"{name} needs " + ", ".join(missing))
    (data / "scratch").mkdir(exist_ok=True)
    (data / "models").mkdir(exist_ok=True)
    (data / "validation/fg-retrain-v1/full-form/tables").mkdir(parents=True, exist_ok=True)
    run_data = data / rel(subroot) if subroot else data
    run_data.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="casmi-train-") as tmp:
        work = Path(tmp)
        materialize(work)
        (work / "data").symlink_to(data, target_is_directory=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CASMI_", "PYTHON")) and k != "VIRTUAL_ENV"}
        paths = [work, *sorted(p for p in (work / "fits").iterdir() if p.is_dir())]
        env.update(
            CASMI_DATA_DIR=str(run_data),
            CASMI_TREE_FRAGMENTS="1",
            PYTHONPATH=os.pathsep.join(map(str, paths)),
            PYTHONDONTWRITEBYTECODE="1",
        )
        for idx, tokens in steps:
            command = argv(tokens, work, data)
            print(f"[{name} / {idx}] {shlex.join(tokens)}", flush=True)
            child_env = environment_for_step(env, tokens)
            rc = subprocess.run(command, cwd=work, env=child_env, check=False).returncode
            stamp = datetime.datetime.now(datetime.UTC).isoformat()
            if name != "custom":
                with (data / "training-runs.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(
                            dict(
                                stage=name,
                                step=idx,
                                argv=tokens,
                                exit=rc,
                                finished=stamp,
                            )
                        )
                        + "\n"
                    )
            if rc:
                raise SystemExit(rc)


SHARED = (
    "structure catalog pubchem reference panel exclusions corpus prior fingerprint fingerprint-dev "
    "rte-rows-dev rte-dev rte-rows rte forward-dev forward simulated-dev simulated r4-dev r4 formula-dev "
    "formula sim-encoder fp4-dev fp4 tower-dev pools columns selector selector-scores "
    "edits chooser"
).split()
RELEASES = {
    "S109": ["s109-rank", "s109-predict"],
    "S119": "wr1-dev wr1 clean-np specialists-dev specialists rollouts judge-dev judge s119-pools s119-rank s119-judges s119-refit s119-predict".split(),
}


def sequence(release, start=None, through=None):
    stages = SHARED + [stage for name, tail in RELEASES.items() if release in (name, "both") for stage in tail]
    for boundary in (start, through):
        if boundary is not None and boundary not in stages:
            raise ValueError(f"{boundary} is not part of {release}")
    first = stages.index(start) if start else 0
    last = stages.index(through) if through else len(stages) - 1
    if first > last:
        raise ValueError("The first stage must precede or equal the last stage")
    return stages[first : last + 1]


def run_stage(data, name, start=1, stop=None):
    stage = RECIPES[name]
    steps = stage["steps"]
    last = stop if stop is not None else len(steps)
    if not 1 <= start <= last <= len(steps):
        raise ValueError(f"Choose steps in 1..{len(steps)}")
    selected = [(i, shlex.split(steps[i - 1])) for i in range(start, last + 1)]
    execute(data, name, selected, stage.get("subroot"), stage.get("requires", []))


# Match each deployed input to its producer in the reconstructed training sequence.
PRODUCERS = {
    "external/structure_database.parquet": "structure",
    "external/derivative_fragments/": "pubchem",
    "external/documented_structures_pubchem.parquet": "pubchem",
    "external/pubchem_structures.parquet": "pubchem",
    "external/formula_counts": "corpus",
    "external/": "reference",
    "decoder/analog-banks/": "wr1",
    "models/decoder/wr1-": "wr1",
    "models/decoder/wr-adduct": "specialists",
    "models/decoder/ws-rtrd2z": "specialists",
    "models/decoder/ws-fp4-judge": "judge",
    "models/decoder/ws-fp4-rte": "fp4",
    "models/decoder/r4-": "r4",
    "models/edit_parent_ranker/": "edits",
    "models/fingerprint/": "fingerprint",
    "models/formula_ranker/": "formula",
    "models/forward/": "forward",
    "models/pubchem_chooser/": "chooser",
    "models/rank_correction/b-wide-v5": "s109-rank",
    "models/rank_correction/b-wide-v6-dual-arm": "s119-rank",
    "models/rank_correction/b-wide-v6-super-engine": "s119-refit",
    "models/round_trip_encoder/": "rte",
    "models/selector/pch-": "selector",
    "models/selector/w6-": "s119-rank",
}


def compare_assets(release, data):
    """Report differences in the training directory without loading model binaries."""
    manifest = json.loads((ROOT / "manifests" / f"{release}.json").read_text())
    for name, spec in sorted(manifest["inputs"].items()):
        stage = next(stage for prefix, stage in PRODUCERS.items() if name.startswith(prefix))
        path = data / rel(name)
        digest = sha(path) if path.is_file() else None
        status = "missing" if digest is None else "exact" if digest == spec["sha256"] else "different"
        yield dict(
            file=name,
            stage=stage,
            status=status,
            observed=digest,
            expected=spec["sha256"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    plan = actions.add_parser("plan")
    plan.add_argument("stage", choices=RECIPES, nargs="?")
    for mode in ("inputs", "init"):
        sub = actions.add_parser(mode)
        sub.add_argument("--source", type=Path, required=True)
        sub.add_argument(
            "--group",
            action="append",
            choices=sorted({x["group"] for x in RAW.values()}),
        )
        if mode == "init":
            sub.add_argument("--data", type=Path, required=True)
    checks = actions.add_parser("attach")
    checks.add_argument("--data", type=Path, required=True)
    checks.add_argument("--source", type=Path, required=True)
    checks.add_argument(
        "--group",
        action="append",
        required=True,
        choices=sorted({x["group"] for x in CHECKS.values()}),
    )
    rebuild = actions.add_parser(
        "rebuild",
        help="Run the reconstructed training sequence in a prepared directory",
    )
    rebuild.add_argument("release", choices=(*RELEASES, "both"))
    rebuild.add_argument("--data", type=Path)
    rebuild.add_argument("--from-stage")
    rebuild.add_argument("--through")
    rebuild.add_argument("--dry-run", action="store_true")
    compare = actions.add_parser(
        "compare",
        help="Compare rebuilt assets with frozen digests and name their training stages",
    )
    compare.add_argument("release", choices=RELEASES)
    compare.add_argument("--data", type=Path, required=True)
    run = actions.add_parser("run")
    run.add_argument("stage", choices=RECIPES)
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--start", type=int, default=1)
    run.add_argument("--stop", type=int)
    cli = actions.add_parser("command")
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("tokens", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "inputs":
        check_inputs(args.source, args.group)
    elif args.action == "init":
        initialize(args.source, args.data, args.group)
    elif args.action == "attach":
        attach(args.source, args.data, args.group)
    elif args.action == "run":
        run_stage(args.data, args.stage, args.start, args.stop)
    elif args.action == "rebuild":
        order = sequence(args.release, args.from_stage, args.through)
        if args.dry_run:
            for name in order:
                print(f"{name:<19} {RECIPES[name]['purpose']}")
        else:
            if args.data is None:
                parser.error("Provide --data or use --dry-run to list the training stages")
            for name in order:
                run_stage(args.data, name)
    elif args.action == "compare":
        rows = list(compare_assets(args.release, args.data.resolve(strict=True)))
        print(json.dumps(rows, indent=2))
        if any(row["status"] != "exact" for row in rows):
            raise SystemExit(1)
    elif args.action == "command":
        if not args.tokens:
            parser.error("Provide a training module or fit script")
        execute(args.data, "custom", [(1, args.tokens)])
    else:
        for name, stage in RECIPES.items():
            if args.action == "plan" and args.stage and args.stage != name:
                continue
            print(f"{name:<19} {stage['purpose']}")
            if args.action == "plan":
                for i, line in enumerate(stage["steps"], 1):
                    print(f"  {i:2}  {line}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
