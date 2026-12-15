"""Record the verified panel fit view used by an existing trainer."""

import json
from pathlib import Path

from src.candidates.repository.structure_database_repository import STRUCTURE_DATABASE_FILE
from src.common.content_hash import file_sha256
from src.evaluation.local_panel import store_json
from src.spectra.repository.competition_data_repository import TRAIN_FILE

EXPOSURE_FILE = "fit-exposure.json"


def fit_inputs(data: Path, source: str, initialized_from: Path | None = None) -> dict | None:
    manifest = data / "fit-manifest.json"
    if not manifest.exists():
        return None
    info = json.loads(manifest.read_text())
    if info["historical_source"] != source:
        raise ValueError("the fit view requires the declared legacy validation source")
    if info["training_sha256"] != file_sha256(data / TRAIN_FILE):
        raise ValueError("fit spectra have changed")
    if info["structure_table_sha256"] != file_sha256(data / STRUCTURE_DATABASE_FILE):
        raise ValueError("fit structure database has changed")
    result = {
        "panel_sha256": info["panel_sha256"],
        "fit_manifest_sha256": file_sha256(manifest),
        "training_sha256": info["training_sha256"],
        "structure_table_sha256": info["structure_table_sha256"],
    }
    if initialized_from is not None:
        result["parent_weights_sha256"] = verified_exposure(initialized_from, info["panel_sha256"])["weights_sha256"]
    return result


def save_exposure(model: Path, inputs: dict | None) -> None:
    if inputs is not None:
        store_json(model / EXPOSURE_FILE, {**inputs, "weights_sha256": file_sha256(model / "weights.pt")})


def verified_exposure(model: Path, panel_hash: str) -> dict:
    path = model / EXPOSURE_FILE
    if not path.is_file():
        raise ValueError(f"unverified training exposure for {model}")
    evidence = json.loads(path.read_text())
    if evidence["panel_sha256"] != panel_hash or evidence["weights_sha256"] != file_sha256(model / "weights.pt"):
        raise ValueError(f"panel or checkpoint identity mismatch for {model}")
    description = model / "model.json"
    if description.is_file():
        evidence["model_description_sha256"] = file_sha256(description)
    return evidence


def record_connections(path: Path, inputs: dict | None) -> None:
    if inputs:
        store_json(path.with_suffix(".fit.json"), {**inputs, "connections_sha256": file_sha256(path)})


def verify_connections(path: Path, panel_hash: str) -> None:
    sidecar = path.with_suffix(".fit.json")
    if not sidecar.is_file():
        raise ValueError(f"unverified connection table exposure for {path}")
    evidence = json.loads(sidecar.read_text())
    if evidence["panel_sha256"] != panel_hash or evidence["connections_sha256"] != file_sha256(path):
        raise ValueError(f"panel or connection table identity mismatch for {path}")
