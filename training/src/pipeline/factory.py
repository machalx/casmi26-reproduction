"""Resolved configurations required by the training commands."""

import json
from pathlib import Path

from src.pipeline.datamodels import PipelineProfile

_SETTINGS = json.loads(Path(__file__).with_name("model_settings.json").read_text())


def profile_names() -> list[str]:
    return sorted(_SETTINGS)


def named_profile(name: str) -> PipelineProfile:
    if name not in _SETTINGS:
        raise ValueError(f"Unknown training profile {name}")
    return PipelineProfile.model_validate_json(json.dumps(_SETTINGS[name]))
