"""CASMI pool funnel."""

from pathlib import Path

import typer

from src.common.settings import AppSettings
from src.evaluation.repository.run_trace_repository import PROFILE_FILE as RUN_PROFILE_FILE
from src.pipeline.datamodels import PipelineProfile, StoredProfile
from src.pipeline.factory import named_profile, profile_names
from src.pipeline.repository.stored_profile_repository import StoredProfileRepository


def _profile(app_settings: AppSettings, run_id: str, chosen: str | None) -> tuple[PipelineProfile, str | None]:
    """The profile the run ordered its pools by, and its settings' fingerprint; the run's own stored one by
    default."""
    if chosen is None:
        stored_path = app_settings.data_dir / "validation" / "runs" / run_id / RUN_PROFILE_FILE
        if not stored_path.is_file():
            raise typer.BadParameter(
                f"run {run_id} kept no profile at {stored_path}: name the one it ran with --profile"
            )
        chosen = str(stored_path)
    if chosen in profile_names():
        profile = named_profile(chosen)
        return profile, profile.settings_fingerprint
    stored: StoredProfile = StoredProfileRepository().load(Path(chosen))
    return stored.profile, stored.settings_fingerprint
