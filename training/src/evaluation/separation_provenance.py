
import json
from collections.abc import Iterable
from pathlib import Path

from src.candidates.datamodels import SeparationKind
from src.evaluation.repository.run_trace_repository import PROFILE_FILE
from src.public_stack.native_separation_scorer import NATIVE_SEPARATION_SCALE

SEPARATION_FIELD = "fingerprint_separation_score"
# What a column command keeps beside the pools it writes (`joint fingerprint-column` and the like): the scorer's
# inputs and whether the column is the swap.
UNTRAINED_COLUMN_FILE = "untrained_column.json"
# `joint fingerprint-column --fingerprint native:NAME`: a native release's fit in the separation column.
NATIVE_PREFIX = "native:"


def _column_kind(written: dict) -> tuple[bool, SeparationKind | None]:
    """Whether a column record (or the record it was written on, `on`) wrote the separation column, and its kind.
    Raises ValueError for a native column of another scale than `NATIVE_SEPARATION_SCALE`: a selector fitted on it
    would read today's column on another scale."""
    fields = written.get("fields") or [written.get("field")]
    if SEPARATION_FIELD in fields:
        native = str(written.get("fingerprint", "")).startswith(NATIVE_PREFIX)
        if native and written.get("scale") != NATIVE_SEPARATION_SCALE:
            raise ValueError(
                f"a native separation column written at scale {written.get('scale', 1.0)}, and today's scorer writes "
                f"{NATIVE_SEPARATION_SCALE}"
            )
        return True, SeparationKind.NATIVE if native else None
    if "on" in written:
        return _column_kind(written["on"])
    return False, None


def separation_kind_of_run(runs_dir: Path, run_id: str) -> SeparationKind | None:
    """The kind of `run_id`'s separation column: the last column command that wrote it, else its profile's block."""
    column = runs_dir / run_id / UNTRAINED_COLUMN_FILE
    if column.is_file():
        wrote, kind = _column_kind(json.loads(column.read_text(encoding="utf-8")))
        if wrote:
            return kind
    profile = runs_dir / run_id / PROFILE_FILE
    if profile.is_file():
        stored = json.loads(profile.read_text(encoding="utf-8"))
        block = stored.get("profile", stored).get("fingerprint_separation") or {}
        kind = block.get("kind")
        return SeparationKind(kind) if kind else None
    return None


def separation_kind_of_runs(runs_dir: Path, run_ids: Iterable[str]) -> SeparationKind | None:
    """The one kind of every run's separation column. Raises ValueError when the runs carry different kinds: a fit
    on both would learn one weight for two scales."""
    kinds = {run_id: separation_kind_of_run(runs_dir, run_id) for run_id in dict.fromkeys(run_ids)}
    if len(set(kinds.values())) > 1:
        shown = ", ".join(f"{run_id} {kind.value if kind else 'pt-fp'}" for run_id, kind in kinds.items())
        raise ValueError(f"the pools carry separation scores of different kinds: {shown}")
    return next(iter(kinds.values()), None)
