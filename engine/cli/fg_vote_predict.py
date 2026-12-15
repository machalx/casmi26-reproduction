
import json
import logging
import os
import shutil
import time
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import torch
import typer

from src.chem.formula import smiles_formula
from src.common.content_hash import content_sha256, file_sha256
from src.common.log import configure_logging
from src.common.run_timer import HIDDEN_TEST_MOLECULES, RERUN_FACTOR, RunTimes, write_run_times
from src.common.settings import AppSettings
from src.evaluation.submission import read_rankings, write_rankings
from src.forward.formula_seat_vote import GeneratorVote, query_scans
from src.forward.predictor import generator_scorer
from src.pipeline.b_provenance import read_b_provenance, write_b_provenance
from src.pipeline.factory import named_profile
from src.spectra.repository.competition_data_repository import CompetitionDataRepository

logger = logging.getLogger(__name__)
app = typer.Typer(add_completion=False, no_args_is_help=True)

RECEIPT_SUFFIX = ".fg-vote.json"
PARENT_SUFFIX = ".b-parent.csv"


def _kept_positions(base: dict, updated: dict) -> list[str]:
    """The molecules whose voted list lost a candidate or moved one to a position of another formula."""
    formula = lru_cache(maxsize=20_000)(smiles_formula)
    broken = []
    for molecule, listed in base.items():
        voted = updated[molecule]
        if sorted(voted) != sorted(listed) or any(
            formula(old) != formula(new) for old, new in zip(listed, voted, strict=True) if old != new
        ):
            broken.append(molecule)
    return broken


def fragment_vote_predictions(profile, data: Path, output: Path, times_path: Path, provenance: Path | None = None):
    """Vote on `output`'s lists in place and write `<output>.fg-vote.json`; the parent list is kept beside as
    `<output>.b-parent.csv`. Returns the receipt."""
    started = time.monotonic()
    block = profile.fragment_vote
    base = read_rankings(output)
    parent = output.with_suffix(PARENT_SUFFIX)
    shutil.copyfile(output, parent)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    updated, vote_receipt, error = dict(base), None, None
    try:
        molecules = {m.molecule_id: m for m in CompetitionDataRepository(data).read_test_molecules()}
        scans = {mid: query_scans(molecules[mid].spectra) for mid in base if mid in molecules}
        scorers = [
            generator_scorer(data, name, local_scoring=False, device=torch.device(device)) for name in block.networks
        ]
        vote = GeneratorVote(scorers, workers=max(1, min(4, os.cpu_count() or 1)), judge_weight=block.judge_weight)
        updated, vote_receipt = vote.vote(base, scans)
        if broken := _kept_positions(base, updated):
            raise ValueError(f"the vote changed a candidate or a formula position in {len(broken)} lists")
    except Exception as failure:  # A failure keeps S70's file: the vote never fails a run.
        logger.exception("the fragment vote failed: S70's lists are kept")
        updated, error = dict(base), f"{type(failure).__name__}: {failure}"
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        write_rankings(updated, staged)
        if provenance is not None and provenance.exists():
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
            sidecar = Path(tmp) / "final-provenance.jsonl"
            write_b_provenance(sidecar, updated, rows_by_id)
            sidecar.replace(provenance)
        staged.replace(output)
    seconds = time.monotonic() - started
    changed = sum(base[mid] != updated[mid] for mid in base)
    receipt = {
        "profile": profile.name,
        "settings_fingerprint": profile.settings_fingerprint,
        "networks": list(block.networks),
        "judge_weight": block.judge_weight,
        "parent_sha256": file_sha256(parent),
        "output_sha256": file_sha256(output),
        "rankings_sha256": content_sha256(updated),
        "device": device,
        "rows": len(base),
        "changed": changed,
        "vote": vote_receipt.model_dump() if vote_receipt is not None else None,
        "error": error,
        "elapsed_seconds": seconds,
    }
    output.with_suffix(RECEIPT_SUFFIX).write_text(json.dumps(receipt, indent=2) + "\n")
    if times_path.exists():
        times = RunTimes.model_validate_json(times_path.read_text())
        extra_hours = RERUN_FACTOR * seconds * HIDDEN_TEST_MOLECULES / max(len(base), 1) / 3600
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
                "notes": {**times.notes, "fragment vote seconds": seconds, "fragment vote rankings changed": changed},
            }
        )
        write_run_times(final, times_path)
    print(
        f"The fragment vote changed {changed}/{len(base)} rankings on {device} in {seconds:.1f} s"
        + (f"; it failed and kept S70's lists: {error}" if error else ""),
        flush=True,
    )
    return receipt


@app.command()
def replay(
    profile: Annotated[str, typer.Option(help="A profile with a `fragment_vote` block.")],
    rankings: Annotated[Path, typer.Option(help="An archived submission file of the parent (S70's quick run).")],
    out: Annotated[Path, typer.Option(help="A new folder for the replay.")],
    molecules: Annotated[int, typer.Option(min=1, help="The genuine lists: the first N molecules by sorted id.")] = 24,
    times: Annotated[Path | None, typer.Option(help="The archived run times beside the rankings.")] = None,
    also: Annotated[
        list[str],
        typer.Option(
            help="Molecules added from the archive's other lists (filler), e.g. ones without a direct-ion scan."
        ),
    ] = [],  # noqa: B006
    edge_cases: Annotated[
        bool,
        typer.Option(
            help="Four more molecules after the genuine ones: an empty list, a list led by an unreadable candidate, "
            "a list holding one candidate of each formula and the archive's filler (a candidate repeated)."
        ),
    ] = False,
) -> None:
    """The local end-to-end check of the served vote: the archived parent's genuine lists of the visible test, voted
    by the served function, then checked (every candidate and formula position kept, the added and edge lists as the
    rule says). Nothing is read for a score."""
    chosen = named_profile(profile)
    if chosen.fragment_vote is None:
        raise typer.BadParameter(f"{profile} has no fragment vote")
    out.mkdir(parents=True)
    archived = read_rankings(rankings)
    genuine = sorted(archived)[:molecules]
    kept = {mid: archived[mid] for mid in [*genuine, *also]}
    edges: dict[str, str] = {}
    if edge_cases:
        # Molecules after the genuine ones, with their own scans: an empty list; a genuine list of another molecule
        # led by an unreadable candidate; one candidate of each formula of another genuine list; the archive's
        # filler (one candidate repeated), which the vote refuses and keeps.
        spare = [mid for mid in sorted(archived) if mid not in kept][:4]
        kept[spare[0]], edges[spare[0]] = [], "empty"
        kept[spare[1]], edges[spare[1]] = ["not a structure", *archived[genuine[0]]], "unreadable first"
        firsts = {}
        for smiles in archived[genuine[1]]:
            firsts.setdefault(smiles_formula(smiles), smiles)
        kept[spare[2]], edges[spare[2]] = list(firsts.values()), "one candidate of each formula"
        kept[spare[3]], edges[spare[3]] = archived[spare[3]], "a candidate repeated"
    output = out / "submission.csv"
    write_rankings(kept, output)
    times_path = out / "submission.times.json"
    if times is not None:
        shutil.copyfile(times, times_path)
    receipt = fragment_vote_predictions(chosen, AppSettings().data_dir, output, times_path)
    voted = read_rankings(output)
    if broken := _kept_positions(kept, voted):
        raise typer.Exit(f"the vote changed a candidate or a formula position: {broken}")
    untouched = [mid for mid in also if voted[mid] == kept[mid]]
    edge_outcomes = {
        kind: (voted.get(mid, []) == kept[mid])
        if kind != "unreadable first"
        else (voted[mid][0] == "not a structure" and sorted(voted[mid]) == sorted(kept[mid]))
        for mid, kind in edges.items()
    }
    if not all(edge_outcomes.values()):
        raise typer.Exit(f"an edge case was not left as the rule says: {edge_outcomes}")
    typer.echo(
        json.dumps(
            {
                "changed": receipt["changed"],
                "rows": receipt["rows"],
                "seconds": round(receipt["elapsed_seconds"], 2),
                "device": receipt["device"],
                "error": receipt["error"],
                "vote": receipt["vote"],
                "added_untouched": f"{len(untouched)}/{len(also)}",
                "edge_cases_as_the_rule_says": edge_outcomes,
            }
        )
    )


@app.callback()
def fg_vote_predict() -> None:
    pass


if __name__ == "__main__":
    configure_logging()
    app()
