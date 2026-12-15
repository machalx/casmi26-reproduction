
import hashlib
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path

import numpy as np

from src.spectra.datamodels import PeakBatch
from src.spectra.repository.competition_data_repository import CompetitionDataRepository

# A peak list shorter than this is too common to call a copy.
MIN_COPY_PEAKS = 5
# Decimals of an m/z and an intensity a copy agrees to.
COPY_DECIMALS = 4
# `--leave-out-training-copies`, the same option in the four trainers (fingerprint, towers, decoder, forward).
TRAINING_COPIES_HELP = (
    "Review B13, with --supplement: leave out a supplement's spectrum whose exact peak list (5 peaks or more, to four "
    "decimals) is a training file's spectrum under any structure, a held-out structure's included."
)


def peak_list_signature(mzs: np.ndarray, intensities: np.ndarray) -> int:
    """A 64-bit signature of the exact peak list (m/z and intensity rounded to four decimals, in their stored order);
    0 for fewer than five peaks. Two spectra of one signature are one measurement."""
    if len(mzs) < MIN_COPY_PEAKS:
        return 0
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(np.ascontiguousarray(np.round(np.asarray(mzs, dtype=np.float64), COPY_DECIMALS)).tobytes())
    hasher.update(np.ascontiguousarray(np.round(np.asarray(intensities, dtype=np.float64), COPY_DECIMALS)).tobytes())
    return int.from_bytes(hasher.digest(), "little", signed=True) or 1


def peak_list_signatures(batches: Iterable[PeakBatch]) -> np.ndarray:
    """Each spectrum's `peak_list_signature`, in file order (`CompetitionDataRepository.iter_training_peak_batches`)."""
    found: list[np.ndarray] = []
    for batch in batches:
        starts = np.concatenate([[0], np.cumsum(batch.peak_counts)])
        found.append(
            np.array(
                [
                    peak_list_signature(batch.mzs[start:stop], batch.intensities[start:stop])
                    for start, stop in pairwise(starts)
                ],
                dtype=np.int64,
            )
        )
    return np.concatenate(found) if found else np.zeros(0, dtype=np.int64)


def training_file_signatures(data_dir: Path) -> np.ndarray:
    """The training file's `peak_list_signatures`, every row (`--leave-out-training-copies`)."""
    return peak_list_signatures(CompetitionDataRepository(data_dir).iter_training_peak_batches())
