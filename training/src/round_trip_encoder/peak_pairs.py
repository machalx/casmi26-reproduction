"""Use the vetted paired-scan bijection as optional training-only peak targets."""

import json
from pathlib import Path

import numpy as np

from src.common.content_hash import file_sha256
from src.round_trip_encoder.datamodels import TrainingRows
from src.round_trip_encoder.peak_objective import FRAGMENT_BINS, PRECURSOR_GAP_DA
from src.spectra.datamodels import PeakArrays


def checked_partner_indices(
    partners: np.ndarray, structures: np.ndarray, adducts: np.ndarray, true_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Refuse arbitrary target indices, including tuning and structure-only catalogue places."""
    if partners.shape != structures.shape or partners.dtype.kind not in "iu":
        raise ValueError("peak partner indices must be one integer per training spectrum")
    if (partners < -1).any() or (partners >= len(structures)).any():
        raise ValueError("peak partner index outside the spectrum arrays")
    source = np.flatnonzero(partners >= 0)
    target = partners[source]
    if (
        (source == target).any()
        or not np.isin(structures[source], true_ids).all()
        or not np.array_equal(structures[source], structures[target])
        or not np.array_equal(adducts[source], adducts[target])
    ):
        raise ValueError("peak partners must be distinct scans of the same training structure and adduct")
    return source, target


def read_peak_pairs(
    path: Path, train_path: Path, arrays: PeakArrays, structures: np.ndarray, rows: TrainingRows
) -> tuple[np.ndarray, dict]:
    """Read only the fit role's physical scan IDs from a checksummed paired-scan archive.

    The archived vectors and peak bins are never read. Both scans must be available in the current training role,
    with matching structure and adduct. Unpaired scans use their own observed targets.
    """
    manifest_path = path.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    checksum = file_sha256(path)
    if manifest["output"]["sha256"] != checksum:
        raise ValueError("peak pair archive differs from its manifest")
    if manifest["parents"]["train"]["sha256"] != file_sha256(train_path):
        raise ValueError("peak pairs refer to a different training spectra file")
    with np.load(path, allow_pickle=False) as archive:
        fit = archive["role"] == "fit"
        if not fit.any():
            raise ValueError("no fit pairs in the peak pair archive")
        row20, row40, raw_keys = (archive[name][fit] for name in ("row20", "row40", "inchikey14"))
    row_ids = np.r_[row20, row40]
    if row_ids.dtype.kind not in "iu" or len(np.unique(row_ids)) != len(row_ids):
        raise ValueError("peak pairs must identify distinct physical spectrum rows")
    if not len(arrays.rows) or np.any(arrays.rows[1:] <= arrays.rows[:-1]):
        raise ValueError("peak pairs require increasing physical IDs in the training spectrum arrays")
    positions = np.searchsorted(arrays.rows, row_ids)
    if (positions >= len(arrays.rows)).any() or not np.array_equal(arrays.rows[positions], row_ids):
        raise ValueError("fit peak pairs refer to unavailable spectra")
    source, target = np.split(positions, 2)
    partners = np.full(len(arrays.rows), -1, dtype=np.int64)
    partners[source] = target
    checked_partner_indices(partners, structures, arrays.adduct_codes, rows.true_ids)
    if not np.array_equal(rows.catalogue["inchikey14"].to_numpy()[structures[source]], raw_keys):
        raise ValueError("fit peak-pair keys differ from the current training labels")

    mzs, heights = arrays.mzs[target], arrays.intensities[target]
    usable = (
        np.isfinite(mzs)
        & np.isfinite(heights)
        & np.isfinite(arrays.precursor_mzs[target, None])
        & (heights > 0)
        & (mzs > 0)
        & (mzs < arrays.precursor_mzs[target, None] - PRECURSOR_GAP_DA)
        & (mzs < FRAGMENT_BINS - 0.5)
    ).any(axis=1)
    distinct = (mzs != arrays.mzs[source]).any(axis=1) | (heights != arrays.intensities[source]).any(axis=1)
    kept = usable & distinct
    partners[source[~kept]] = -1
    if not kept.any():
        raise ValueError("no independent fit peak pairs have readable fragment targets")
    return partners, {
        "archive_sha256": checksum,
        "manifest_sha256": file_sha256(manifest_path),
        "fit_pairs": len(source),
        "used_pairs": int(kept.sum()),
        "empty_targets": int((~usable).sum()),
        "duplicate_preprocessed_scans": int((~distinct).sum()),
    }
