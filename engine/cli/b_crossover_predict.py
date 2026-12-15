"""One strict, same-formula exchange in genuine generated seats after B writes its ordinary ranking."""

import json
import logging
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.common.content_hash import content_sha256, file_sha256
from src.common.run_timer import HIDDEN_TEST_MOLECULES, RERUN_FACTOR, RunTimes, write_run_times
from src.evaluation.submission import read_rankings, write_rankings
from src.forward.predictor import generator_scorer
from src.pipeline import crossover_seats
from src.pipeline.b_provenance import read_b_provenance
from src.pipeline.builder import retrieval_config
from src.pipeline.library_reading import prepared_evidences
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.scorer import RoundTripScorer
from src.spectra.preprocessing import SpectrumPreprocessor
from src.spectra.repository.competition_data_repository import CompetitionDataRepository

logger = logging.getLogger(__name__)


def crossover_order(parent, row, spectra, keyer, rte, forward):
    if row is None or not row.matches(parent):
        return parent, {"status": "no matching provenance"}
    sources = [
        seat.support_groups if seat.source == "judged" and (seat.support_max_library_score or 0) <= 0 else ()
        for seat in row.seats
    ]
    slots, products = crossover_seats.crossover_offers(parent, sources, keyer)
    event = {"eligible_places": [place + 1 for place, _ in slots], "products": len(products)}
    action = crossover_seats.supported_crossover(
        parent, slots, crossover_seats.products_by_formula(products), spectra, rte, forward
    )
    if action is None:
        return parent, {**event, "status": "unchanged"}
    place, smiles = action
    changed = list(parent)
    changed[place] = smiles
    return changed, {**event, "status": "changed", "place": place + 1, "new_key": keyer.key(smiles)}


def crossover_predictions(profile, data: Path, output: Path, sidecar: Path, times_path: Path):
    """Keep the original file and atomically replace it only when a judge-approved exchange is available."""
    if file_sha256(Path(crossover_seats.__file__)) != profile.b_crossover_sha256:
        raise ValueError("the crossover algorithm differs from its named profile")
    base = read_rankings(output)
    original_path = output.with_suffix(".b-parent.csv")
    shutil.copyfile(output, original_path)
    rows = read_b_provenance([sidecar])
    started = time.monotonic()
    device = torch.device("cpu")
    query_seconds = {}
    events = {}
    updated = dict(base)
    # The blind packet used CPU for both extra scores. Keep the same device even when B ran on two T4s.
    network = RoundTripEncoderRepository(data).load(profile.round_trip.network, device, local_scoring=False)
    rte = RoundTripScorer(StructureFingerprinter(2, network.config.fingerprint_size), network, device)
    forward = generator_scorer(data, profile.fragment_judge.network, local_scoring=False, device=device)
    config = retrieval_config(profile)
    evidence, _, _ = prepared_evidences(
        CompetitionDataRepository(data).read_test_molecules(),
        SpectrumPreprocessor(config.preprocessing),
        profile.library.generator.mass_tolerance_ppm,
    )
    queries = {item.molecule_id: item.spectra for item in evidence}
    keyer = ConnectivityKeyer()
    for mid, parent in base.items():
        begin = time.monotonic()
        try:
            updated[mid], event = crossover_order(parent, rows.get(mid), queries.get(mid, ()), keyer, rte, forward)
        except Exception:
            logger.exception("B crossover failed for %s; retaining its parent", mid)
            event = {"status": "failed"}
        query_seconds[mid] = time.monotonic() - begin
        events[mid] = {**event, "parent_sha256": content_sha256(parent), "output_sha256": content_sha256(updated[mid])}
    changed = sum(row["status"] == "changed" for row in events.values())
    if changed:
        with TemporaryDirectory(dir=output.parent) as temp:
            path = Path(temp) / output.name
            write_rankings(updated, path)
            path.replace(output)
    seconds = time.monotonic() - started
    report = {
        "profile": profile.name,
        "settings_fingerprint": profile.settings_fingerprint,
        "algorithm_sha256": profile.b_crossover_sha256,
        "round_trip": profile.round_trip.network,
        "forward": profile.fragment_judge.network,
        "rows": len(base),
        "changed": changed,
        "failed": sum(row["status"] == "failed" for row in events.values()),
        "parent_sha256": file_sha256(original_path),
        "output_sha256": file_sha256(output),
        "elapsed_seconds": seconds,
        "queries": events,
    }
    output.with_suffix(".b-crossover.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    times = RunTimes.model_validate_json(times_path.read_text())
    scoring = sum(query_seconds.values())
    extra_projection = (
        RERUN_FACTOR * (max(seconds - scoring, 0.0) + HIDDEN_TEST_MOLECULES * scoring / max(1, len(base))) / 3600
    )
    with_post = times.model_copy(
        update={
            "wall_seconds": times.wall_seconds + seconds,
            "ranking_wall_seconds": times.wall_seconds - times.once_seconds + scoring,
            "molecule_seconds": {
                mid: elapsed + query_seconds.get(mid, 0.0) for mid, elapsed in times.molecule_seconds.items()
            },
            "projected_rerun_hours": times.projected_rerun_hours + extra_projection,
            "notes": {**times.notes, "crossover wall seconds": seconds, "crossover queries changed": changed},
        }
    )
    write_run_times(with_post, times_path)
    print(
        f"B crossover changed {changed}/{len(base)} rankings; "
        f"including the crossover, Kaggle's rerun about {with_post.projected_rerun_hours:.1f} h",
        flush=True,
    )
