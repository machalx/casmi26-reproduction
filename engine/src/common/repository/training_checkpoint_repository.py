
from pathlib import Path
from typing import Any

import torch

CHECKPOINT_PREFIX = "checkpoint-"
CHECKPOINT_SUFFIX = ".pt"
KEPT_FILE = "kept.pt"
STOP_FILE = "STOP"
# The checkpoints kept on disk: the last and the one before it.
CHECKPOINTS_KEPT = 2


class TrainingCheckpointRepository:
    """Saves and reads one training run's checkpoints and its kept-best weights, in `directory`."""

    def __init__(self, directory: Path):
        self.directory = directory

    @property
    def stop_path(self) -> Path:
        return self.directory / STOP_FILE

    def stop_requested(self) -> bool:
        """Whether a file `STOP` has appeared in the run's folder."""
        return self.stop_path.exists()

    def clear_stop(self) -> None:
        """Remove the `STOP` file, so that a resumed run does not stop at once."""
        self.stop_path.unlink(missing_ok=True)

    def checkpoint_paths(self) -> list[Path]:
        """The checkpoints on disk, the oldest first."""
        if not self.directory.exists():
            return []
        return sorted(self.directory.glob(f"{CHECKPOINT_PREFIX}*{CHECKPOINT_SUFFIX}"))

    def exists(self) -> bool:
        """Whether the run's folder holds a checkpoint."""
        return bool(self.checkpoint_paths())

    def save(self, checkpoint: dict[str, Any], step: int) -> Path:
        """Write `checkpoint`, taken after `step` steps, then remove all but the last two."""
        path = self.directory / f"{CHECKPOINT_PREFIX}{step:08d}{CHECKPOINT_SUFFIX}"
        self._write(checkpoint, path)
        for old in self.checkpoint_paths()[:-CHECKPOINTS_KEPT]:
            old.unlink()
        return path

    def latest(self) -> dict[str, Any] | None:
        """The last checkpoint written, None when there is none."""
        paths = self.checkpoint_paths()
        return self._read(paths[-1]) if paths else None

    def at_step(self, step: int) -> dict[str, Any] | None:
        """The checkpoint taken after exactly `step` steps, None when it is not on disk (only the last two are)."""
        path = self.directory / f"{CHECKPOINT_PREFIX}{step:08d}{CHECKPOINT_SUFFIX}"
        return self._read(path) if path.exists() else None

    def save_kept(self, kept: dict[str, Any]) -> Path:
        """Write the kept-best weights with their step and measure."""
        path = self.directory / KEPT_FILE
        self._write(kept, path)
        return path

    def kept(self) -> dict[str, Any] | None:
        """The kept-best weights, None before any were kept."""
        path = self.directory / KEPT_FILE
        return self._read(path) if path.exists() else None

    def _write(self, content: dict[str, Any], path: Path) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.name}.partial")
        torch.save(content, partial)
        partial.replace(path)

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        return torch.load(path, map_location="cpu", weights_only=True)
