
from pathlib import Path

from src.pipeline.datamodels import StoredProfile


class StoredProfileRepository:
    """Reads and writes stored profiles."""

    def save(self, stored_profile: StoredProfile, path: Path) -> None:
        """Write `stored_profile` to `path`, replacing a file there."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(stored_profile.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def load(self, path: Path) -> StoredProfile:
        """The stored profile at `path`. Raises FileNotFoundError without a file there, and ValueError for a file
        this code no longer reads as it was written: one with a setting the code doesn't know, or one whose
        settings' fingerprint is no longer the stored one because a default changed under it."""
        if not path.is_file():
            raise FileNotFoundError(f"no stored profile at {path}")
        stored_profile = StoredProfile.model_validate_json(path.read_text(encoding="utf-8"))
        computed = stored_profile.profile.settings_fingerprint
        if computed != stored_profile.settings_fingerprint:
            raise ValueError(
                f"the profile stored at {path} had the settings' fingerprint {stored_profile.settings_fingerprint}, "
                f"and this code reads it as {computed}: a setting was added or a default changed since it was written"
            )
        return stored_profile
