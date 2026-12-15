
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.candidates.datamodels import ReferenceRows
from src.candidates.reference_hit_index import scans_of
from src.candidates.structure_table import EXACT_MASS
from src.common.content_hash import file_sha256
from src.evaluation.label_conflicts import LIBRARY_NAME, LIBRARY_ROW
from src.evaluation.public_references import HELD_OUT_AS, PUBLIC_REFERENCE_FILES, readable_spectrum_mask
from src.evaluation.repository.label_conflict_repository import LabelConflictRepository
from src.spectra.repository.competition_data_repository import (
    ADDUCT,
    INTENSITIES,
    MZS,
    PRECURSOR_MZ,
    SMILES,
    STRUCTURE_KEY,
)
from src.spectra.repository.prediction_reference_repository import is_prediction_reference_export

# What `rows` counts, by library: the rows of its file, those it leaves out and why, and what is kept.
ROWS_READ = "rows"
LEFT_OUT_LICENCE = "left out: licence or a library named after NIST"
LEFT_OUT_LABEL = "left out: label conflict"
LEFT_OUT_HELD = "left out: a scan that names a held structure"
HELD_SCANS = "scans that name a held structure"
ROWS_KEPT = "rows kept"


class ReferenceHitIndexRepository:
    """Reads the rows of the public reference files under one data directory, as a run or a local reading may read
    them."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.label_conflict_repository = LabelConflictRepository(data_dir)

    def path(self, library: str) -> Path:
        """Where the library `library` is built; ValueError for a name that is no public library."""
        if library not in PUBLIC_REFERENCE_FILES:
            raise ValueError(f"unknown library {library!r}: the libraries are {', '.join(PUBLIC_REFERENCE_FILES)}")
        return self.data_dir / PUBLIC_REFERENCE_FILES[library]

    def rows(
        self, references: Sequence[str], label_conflicts: str | None, leave_out_held: bool
    ) -> tuple[ReferenceRows, dict[str, dict[str, int]]]:
        """The rows of the libraries `references` a reading may read, and each library's counts. Raises
        FileNotFoundError, naming the command that builds it, for a library or a table that was never built, and
        ValueError for a table of label conflicts built from another file of a library."""
        parts, counts = [], {}
        for library in references:
            part, counted = self._library_rows(library, label_conflicts, leave_out_held)
            parts.append(part)
            counts[library] = counted
        return _joined(parts), counts

    def _library_rows(
        self, library: str, label_conflicts: str | None, leave_out_held: bool
    ) -> tuple[ReferenceRows, dict[str, int]]:
        path = self.path(library)
        if not path.is_file():
            raise FileNotFoundError(f"no reference spectra at {path}: `build_public_sources references {library}`")
        if is_prediction_reference_export(path):
            raise ValueError(f"{path} is for the prediction library; reference-hit needs its original file")
        table = pq.read_table(
            path, columns=[ADDUCT, PRECURSOR_MZ, MZS, INTENSITIES, STRUCTURE_KEY, SMILES, EXACT_MASS, HELD_OUT_AS]
        )
        everything = _reference_rows(table)
        readable = readable_spectrum_mask(path)
        conflict = np.zeros(len(everything), dtype=bool)
        if label_conflicts is not None:
            conflict[self._conflict_rows(library, label_conflicts, path)] = True
        held_scan = np.zeros(len(everything), dtype=bool)
        held_scans = 0
        if leave_out_held:
            scans = scans_of(everything)
            held = table.column(HELD_OUT_AS).is_valid().to_numpy(zero_copy_only=False)
            named = np.unique(scans[held])
            held_scan = np.isin(scans, named)
            held_scans = len(named)
        kept = readable & ~conflict & ~held_scan
        counts = {
            ROWS_READ: len(everything),
            LEFT_OUT_LICENCE: int((~readable).sum()),
            LEFT_OUT_LABEL: int((readable & conflict).sum()),
            LEFT_OUT_HELD: int((readable & ~conflict & held_scan).sum()),
            HELD_SCANS: held_scans,
            ROWS_KEPT: int(kept.sum()),
        }
        return _taken(everything, kept), counts

    def _conflict_rows(self, library: str, label_conflicts: str, path: Path) -> np.ndarray:
        """The rows of `library`'s file that the table `label_conflicts` names. A table built from another file of the
        library would name other rows, so it is refused, as a run refuses it."""
        conflicts = self.label_conflict_repository.load(label_conflicts)
        built_from = self.label_conflict_repository.library_hashes(label_conflicts).get(library)
        if built_from != file_sha256(path):
            raise ValueError(
                f"label conflicts {label_conflicts} were not built from {path.name}: build a new table "
                f"(`build_public_sources label-conflicts NEW-NAME --library {library}`)"
            )
        return np.unique(conflicts.loc[conflicts[LIBRARY_NAME] == library, LIBRARY_ROW].to_numpy(dtype=np.int64))


def _reference_rows(table: pa.Table) -> ReferenceRows:
    """A built reference file's columns as `ReferenceRows`, its peaks read from Arrow's buffers: no Python list a
    spectrum. The texts stay Python strings: numpy's fixed-width text would give every SMILES the room of the
    longest (0.8 GB for the synthesis library)."""
    mzs = table.column(MZS).combine_chunks()
    intensities = table.column(INTENSITIES).combine_chunks()
    offsets = mzs.offsets.to_numpy().astype(np.int64)
    return ReferenceRows(
        adducts=table.column(ADDUCT).to_numpy(zero_copy_only=False),
        precursor_mzs=table.column(PRECURSOR_MZ).to_numpy(zero_copy_only=False).astype(np.float64),
        # `flatten` starts at the first offset, which a sliced list need not have at 0.
        peak_offsets=offsets - offsets[0] if len(offsets) else np.zeros(1, dtype=np.int64),
        mzs=mzs.flatten().to_numpy(zero_copy_only=False).astype(np.float64, copy=False),
        intensities=intensities.flatten().to_numpy(zero_copy_only=False).astype(np.float64, copy=False),
        structure_keys=table.column(STRUCTURE_KEY).to_numpy(zero_copy_only=False),
        smiles=table.column(SMILES).to_numpy(zero_copy_only=False),
        exact_masses=table.column(EXACT_MASS).to_numpy(zero_copy_only=False).astype(np.float64),
    )


def _taken(rows: ReferenceRows, kept: np.ndarray) -> ReferenceRows:
    """The rows of `rows` that `kept` marks, with their peaks."""
    counts = np.diff(rows.peak_offsets)
    kept_peaks = np.repeat(kept, counts)
    return ReferenceRows(
        adducts=rows.adducts[kept],
        precursor_mzs=rows.precursor_mzs[kept],
        peak_offsets=np.concatenate([[0], np.cumsum(counts[kept])]).astype(np.int64),
        mzs=rows.mzs[kept_peaks],
        intensities=rows.intensities[kept_peaks],
        structure_keys=rows.structure_keys[kept],
        smiles=rows.smiles[kept],
        exact_masses=rows.exact_masses[kept],
    )


def _joined(parts: Sequence[ReferenceRows]) -> ReferenceRows:
    """Several libraries' rows as one table, in the order given."""
    if len(parts) == 1:
        return parts[0]
    counts = np.concatenate([np.diff(part.peak_offsets) for part in parts])
    return ReferenceRows(
        adducts=np.concatenate([part.adducts for part in parts]),
        precursor_mzs=np.concatenate([part.precursor_mzs for part in parts]),
        peak_offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
        mzs=np.concatenate([part.mzs for part in parts]),
        intensities=np.concatenate([part.intensities for part in parts]),
        structure_keys=np.concatenate([part.structure_keys for part in parts]),
        smiles=np.concatenate([part.smiles for part in parts]),
        exact_masses=np.concatenate([part.exact_masses for part in parts]),
    )
