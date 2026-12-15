"""Apply the held GLMR vote once after all S70 workers have finished and keep their original rankings."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from cli.glmr import query_input
from src.common.content_hash import content_sha256, file_sha256
from src.common.run_timer import HIDDEN_TEST_MOLECULES, RERUN_FACTOR, RunTimes, write_run_times
from src.evaluation.submission import read_rankings, write_rankings
from src.glmr.submission_bundle import BUNDLE, unpack
from src.pipeline.b_provenance import read_b_provenance, write_b_provenance
from src.spectra.repository.competition_data_repository import CompetitionDataRepository


def glmr_predictions(profile, data: Path, output: Path, times_path: Path, provenance: Path | None = None):
    started = time.monotonic()
    base = read_rankings(output)
    molecules = {m.molecule_id: m for m in CompetitionDataRepository(data).read_test_molecules()}
    if not base or not base.keys() <= molecules.keys():
        raise ValueError("the joined B predictions have an incomplete test identity")
    rows = []
    for mid, candidates in base.items():
        scans = molecules[mid].spectra
        if scans:
            physical = pd.DataFrame([s.model_dump(exclude={"acquisition"}) for s in scans])
            rows.append(query_input(mid, physical, candidates))
    parent = output.with_suffix(".b-parent.csv")
    shutil.copyfile(output, parent)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        release = work / "release"
        unpack(data / BUNDLE, profile.glmr_isomer_bundle_sha256, release)
        frame = pd.DataFrame(
            rows, columns=["molecule_id", "spectrum_id", "adduct", "precursor_mz", "mzs", "intensities", "candidates"]
        )
        packed = work / "queries.parquet"
        frame.to_parquet(packed, index=False)
        scored = work / "vote"
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(release / "upstream/src"), *sys.path])
        subprocess.run(
            [
                sys.executable,
                "-m",
                "cli.glmr_isomer_vote",
                "--queries",
                str(packed),
                "--checkpoints",
                str(release / "checkpoints"),
                "--adapter",
                str(release / "adapter.pt"),
                "--model",
                str(release / "model.pt"),
                "--device",
                device,
                "--workers",
                "2",
                "--output",
                str(scored),
            ],
            env=env,
            check=True,
        )
        ranked = pd.read_parquet(scored / "ranked.parquet")
        groups = json.loads((scored / "receipt.json").read_text())["groups"]
        if set(ranked.molecule_id) != set(frame.molecule_id) or not ranked.molecule_id.is_unique:
            raise ValueError("the scorer returned different query IDs")
        updated = dict(base)
        for row in ranked.itertuples():
            if sorted(row.reranked) != sorted(base[row.molecule_id]):
                raise ValueError("the GLMR vote changed the finalist identities")
            updated[row.molecule_id] = list(row.reranked)
        staged = work / output.name
        write_rankings(updated, staged)
        if provenance is not None:
            rows_by_id = read_b_provenance([provenance])
            for mid, parent_ranking in base.items():
                row = rows_by_id.get(mid)
                if row is not None and row.matches(parent_ranking):
                    seats = {seat.smiles: seat for seat in row.seats}
                    rows_by_id[mid] = row.model_copy(
                        update={
                            "ranking_sha256": content_sha256(updated[mid]),
                            "seats": tuple(seats[s] for s in updated[mid]),
                        }
                    )
            final_sidecar = work / "final-provenance.jsonl"
            write_b_provenance(final_sidecar, updated, rows_by_id)
            final_sidecar.replace(provenance)
        staged.replace(output)
    seconds = time.monotonic() - started
    changed = sum(base[k] != updated[k] for k in base)
    report = {
        "profile": profile.name,
        "settings_fingerprint": profile.settings_fingerprint,
        "bundle": profile.glmr_isomer_bundle_sha256,
        "parent_sha256": file_sha256(parent),
        "output_sha256": file_sha256(output),
        "rankings_sha256": content_sha256(updated),
        "device": device,
        "groups": groups,
        "rows": len(base),
        "changed": changed,
        "elapsed_seconds": seconds,
    }
    output.with_suffix(".glmr.json").write_text(json.dumps(report, indent=2) + "\n")
    times = RunTimes.model_validate_json(times_path.read_text())
    extra_hours = RERUN_FACTOR * seconds * HIDDEN_TEST_MOLECULES / len(base) / 3600
    final = times.model_copy(
        update={
            "wall_seconds": times.wall_seconds + seconds,
            "ranking_wall_seconds": (
                times.wall_seconds - times.once_seconds
                if times.ranking_wall_seconds is None
                else times.ranking_wall_seconds
            )
            + seconds,
            "projected_rerun_hours": times.projected_rerun_hours + extra_hours,
            "notes": {**times.notes, "GLMR final vote seconds": seconds, "GLMR final rankings changed": changed},
        }
    )
    write_run_times(final, times_path)
    print(
        f"GLMR changed {changed}/{len(base)} rankings in {groups} formula groups; "
        f"including GLMR, Kaggle's rerun about {final.projected_rerun_hours:.1f} h",
        flush=True,
    )
