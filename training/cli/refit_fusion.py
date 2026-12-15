"""CASMI refit fusion."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from cli import neon_astra_replay as replay
from cli import neon_fusion_fit as fusion
from cli.s111astra_inputs import CORRECTION
from src.common.content_hash import file_sha256
from src.common.settings import AppSettings
from src.pipeline.submission.model_assets import export_serving_model

ORIGINAL = "d5af9d539219567d696db8ee21a61994d4e7dfa217138e693c69f4fcc461e201"
NAME = fusion.DEFAULT_OUTPUT_NAME_S117
OUTPUT = CORRECTION.with_name(f"{NAME}.json")


def install(data: Path, source: Path, digest: str) -> None:
    if file_sha256(source) != digest:
        raise ValueError("Fusion correction digest mismatch")
    dst = data / OUTPUT
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("xb") as writer:
        writer.write(source.read_bytes())
    print(f"Installed {OUTPUT} ({digest})")


def fit(data: Path) -> None:
    root = data / "scratch/wide_v6"
    runs = data / "validation/runs"
    bundle = replay.load_training_capture(root, runs, load_b2_donors=True)
    fusion.assert_dev_bundle_hygiene(bundle["df"])
    aliases = ("disc", "rtr10")
    scores = replay.load_extra_judge_scores(bundle["df"], root / "dev_union_judges.parquet", aliases=aliases)
    artifacts = fusion.build_batch_artifacts(
        bundle,
        batch=18,
        extra_judge_reorder=replay._default_extra_judge_s116(aliases),
        extra_judge_scores=scores,
    )
    if set(artifacts.oof_specs) != set(fusion.DEV):
        raise ValueError("Incomplete out-of-fold fusion fit")
    with TemporaryDirectory(dir=root) as folder:
        view = Path(folder)
        if not export_serving_model(data, view, CORRECTION):
            raise ValueError("Expected a newly trained correction with its training roster")
        parent = file_sha256(view / CORRECTION)
        path, digest, _ = fusion.export_sanitized_correction(
            view,
            artifacts.serving_spec,
            output_name=NAME,
            expected_parent_sha256=parent,
        )
        install(data, path, digest)
    receipt = {
        "mode": "refit",
        "batch": 18,
        "parent": parent,
        "output": digest,
        "historical_replay": False,
    }
    (root / "refit.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "install-verified"))
    args = parser.parse_args()
    data = AppSettings().data_dir
    if args.action == "fit":
        fit(data)
    else:
        install(data, data / "scratch/serving" / OUTPUT, ORIGINAL)


if __name__ == "__main__":
    main()
