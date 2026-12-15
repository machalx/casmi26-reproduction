"""Read the one frozen profile copied into this run."""
from pathlib import Path
from functools import lru_cache

from src.pipeline.datamodels import PipelineProfile
from src.pipeline.repository.stored_profile_repository import StoredProfileRepository


@lru_cache(maxsize=1)
def _load() -> PipelineProfile:
    return StoredProfileRepository().load(Path(__file__).with_name("release.json")).profile


def profile_names() -> list[str]:
    return [_load().name]


def named_profile(name: str) -> PipelineProfile:
    if name != _load().name:
        raise ValueError(f"Unknown profile {name!r}")
    return _load()
