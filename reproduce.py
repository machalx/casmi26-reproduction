"""Reproduce the two frozen CASMI inference runs using separately supplied assets."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RELEASES = ("S109", "S119")
TRAIN = "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98"
VISIBLE = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
PREVIEWS = {
    "S109": "3ba94e45614c23375d32f06a44042405277bcae6753f8e9932cdbaf841d91556",
    "S119": "91b17b986f1ea2b64d48715f1321d40ae49d4f8f201dec146743acb6680a2a3f",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid manifest path {name!r}")
    return path


def manifest(release: str) -> dict:
    if release not in RELEASES:
        raise ValueError("Unknown release")
    plan = json.loads((ROOT / "manifests" / f"{release}.json").read_bytes())
    if plan["release"] != release:
        raise ValueError("Unexpected release manifest")
    for name, spec in plan["inputs"].items():
        if relative(name).parts[0] not in {"models", "external", "decoder"}:
            raise ValueError(f"Unexpected asset {name}")
        relative(spec["source"])
        if len(spec["sha256"]) != 64 or len(bytes.fromhex(spec["sha256"])) != 32:
            raise ValueError(f"Bad digest for {name}")
    return plan


def checked_asset(root: Path, spec: dict) -> Path:
    """Accept the portable flat pack or an original dataset directory."""
    expected = spec["sha256"]
    path = root / expected
    if not path.is_file():
        path = root / relative(spec["source"])
    if not path.is_file():
        raise FileNotFoundError(f"Missing asset {spec['source']} (SHA-256 {expected})")
    if path.stat().st_size != spec["size"] or digest(path) != expected:
        raise ValueError(f"Asset checksum failed for {spec['source']}")
    return path.resolve(strict=True)


def pack(assets: Path, output: Path, releases: tuple[str, ...], link: bool = False) -> None:
    """Export only manifest assets. Never copy a checkout or competition inputs."""
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(ROOT):
        raise ValueError("Choose a new pack directory outside the source tree")
    output.parent.mkdir(parents=True, exist_ok=True)
    total = count = 0
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "pack"
        target.mkdir(mode=0o700)
        for release in releases:
            for spec in manifest(release)["inputs"].values():
                dest = target / spec["sha256"]
                if dest.exists():
                    continue
                source = checked_asset(assets, spec)
                if link:
                    os.link(source, dest)
                else:
                    shutil.copyfile(source, dest)
                    if digest(dest) != spec["sha256"]:
                        raise ValueError(f"Copy failed for {spec['source']}")
                total += spec["size"]
                count += 1
        target.rename(output)
    print(f"Prepared {count} unique files ({total:,} bytes) for {', '.join(releases)}")


def inputs(plan: dict, assets: Path, competition: Path, alternate: Path | None) -> dict[Path, Path]:
    train = competition / "train.parquet"
    test = alternate or competition / "test.parquet"
    if digest(train) != TRAIN:
        raise ValueError("train.parquet does not match the competition release")
    if alternate is None and digest(test) != VISIBLE:
        raise ValueError("Unexpected visible test file. Supply --test explicitly to score another test set.")
    sources = {Path("train.parquet"): train.resolve(), Path("test.parquet"): test.resolve(strict=True)}
    for name, spec in plan["inputs"].items():
        sources[relative(name)] = checked_asset(assets, spec)
    return sources


def prepare_source(release: str, work: Path) -> None:
    """Create an isolated source tree. No archived code wheels are imported."""
    layers = [ROOT / "engine"]
    if release == "S109":
        layers.append(ROOT / "s109")
    for layer in layers:
        for path in layer.rglob("*"):
            if path.suffix not in {".py", ".json"} or not path.is_file():
                continue
            dst = work / path.relative_to(layer)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dst)


def predict(args: argparse.Namespace, plan: dict, sources: dict[Path, Path]) -> None:
    output = args.output.absolute()
    timings = output.with_suffix(".times.json")
    if output.suffix != ".csv" or any(p.exists() or p.is_symlink() for p in (output, timings)):
        raise ValueError("Choose a new CSV path with no existing timings sidecar")
    output.parent.mkdir(parents=True, exist_ok=True)
    parts = args.parts or plan["parts"]
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        prepare_source(args.release, work)
        for name, src in sources.items():
            dest = work / "data" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(src)
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("CASMI_", "PYTHON")) and k != "VIRTUAL_ENV"
        }
        env.update(CASMI_DATA_DIR=str(work / "data"), CASMI_TREE_FRAGMENTS="1", CASMI_MORGAN_WORKERS="3")
        cmd = [
            sys.executable,
            "-Bs",
            "-m",
            "cli.retrieve",
            "predict",
            "--output",
            str(work / "submission.csv"),
            "--profile",
            plan["profile"],
            *plan["flags"],
        ]
        if plan["max_hours"] is not None:
            cmd += ["--max-wall-hours", str(plan["max_hours"])]
        cmd += ["--parts", str(parts), "--run-fingerprint", plan["run"]]
        if args.limit:
            cmd += ["--molecules", str(args.limit)]
        subprocess.run(cmd, check=True, cwd=work, env=env)
        os.link(work / "submission.times.json", timings)
        os.link(work / "submission.csv", output)
    sha = digest(output)
    print(f"Wrote {output} (SHA-256 {sha})")
    if args.test is None and parts == 1 and args.limit == 2:
        print(
            "Exact local two-query reference match"
            if sha == PREVIEWS[args.release]
            else "Prediction bytes differ from the local two-query reference"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    build = subs.add_parser("pack", help="Make a private deduplicated asset pack")
    build.add_argument("--assets", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--release", choices=RELEASES, help="Defaults to both")
    build.add_argument("--link", action="store_true", help="Use hard links for local read-only storage")
    for action in ("verify", "predict"):
        sub = subs.add_parser(action)
        sub.add_argument("release", choices=RELEASES)
        sub.add_argument("--assets", type=Path, required=True)
        sub.add_argument("--competition", type=Path, required=True)
        sub.add_argument(
            "--test", type=Path, help="Explicit alternate test file, including an organizer rerun"
        )
        if action == "predict":
            sub.add_argument("--parts", type=int, choices=[1, 2], help="GPU workers, default 2")
            sub.add_argument("--limit", type=int, help="Only the first N molecules in sorted ID order")
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.assets, args.output, (args.release,) if args.release else RELEASES, args.link)
        return
    if getattr(args, "limit", None) is not None and args.limit < 1:
        parser.error("--limit must be positive")
    plan = manifest(args.release)
    sources = inputs(plan, args.assets, args.competition, args.test)
    print(f"{args.release} / {plan['run']} / {len(sources) - 2} verified assets", flush=True)
    if args.action == "predict":
        predict(args, plan, sources)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
