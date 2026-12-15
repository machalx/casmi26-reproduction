
import logging
from collections.abc import Mapping
from pathlib import Path

from src.common.code_version import code_version
from src.common.content_hash import file_sha256
from src.common.paths import ROOT_DIR

logger = logging.getLogger(__name__)

# The description key of a network's provenance, in every trainer's `model.json`.
TRAINED_FROM_KEY = "trained_from"
DIRTY_SUFFIX = "-dirty"
# The description key under which a trainer says which of the review's fixes its network was trained with (the

# Example: `{"tuning_tautomers": {"left_out_structures": 58, "left_out_spectra": 1095}, "keep_step": 3000}`.
TRAINING_REVIEW_KEY = "training_review"
# One option name in every trainer (review B7), on by default, with no effect under --everything.
TUNING_TAUTOMERS_HELP = (
    "Review B7, the default: the training structures that are a tuning structure's tautomer (the same connectivity "
    "key under another inchikey14; 58 structures, 1,095 spectra) are not trained on. --train-on-tuning-tautomers "
    "trains as before 2026-11-26. With --everything nothing is set aside and nothing is left out."
)
# Review C10, the same option in the trainers that read padded peak arrays.
EMPTY_SPECTRA_HELP = (
    "Draw the training spectra that have no valid peak after cleaning (10,429 rows, nearly all riken's), as before "
    "2026-11-26 (review C10). By default they are not drawn: the tuning spectra stay as they were."
)
# Review B2, the same option in the trainers that keep a step by a held-out reading.
KEEP_STEP_HELP = (
    "Keep the weights of this step and end the training there, under the schedule of --steps (review B2): a network "
    "trained with --everything keeps the step its held-out twin kept. Example: the twin kept step 3,000 of 5,000, so "
    "the everything twin runs --steps 5000 --keep-step 3000."
)


def trained_from(
    training_file: Path | None, supplements: Mapping[str, Path] | None = None, checkout: Path = ROOT_DIR
) -> dict:
    """The code's commit of `checkout` (this checkout by default), and the content hash of `training_file` and of
    each supplement file (by its name: `mona`, `massspecgym`). A dirty tree is named dirty here and warned about in
    the log."""
    code = code_version(checkout)
    if code.endswith(DIRTY_SUFFIX):
        logger.warning("the code is %s: a tracked file differs from the commit, and the network will say so", code)
    found: dict = {"code": code}
    if training_file is not None:
        found["training_file"] = {"name": training_file.name, "sha256": file_sha256(training_file)}
    found["supplements"] = {
        name: {"file": path.name, "sha256": file_sha256(path)} for name, path in sorted((supplements or {}).items())
    }
    return found
