
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.chem.connectivity_key import ConnectivityKeyer
from src.evaluation.public_references import ACCESSION
from src.spectra.peak_list_copies import peak_list_signatures
from src.spectra.repository.competition_data_repository import (
    ADDUCT,
    MZS,
    PRECURSOR_MZ,
    SMILES,
    SOURCE,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)
from src.spectra.repository.prediction_reference_repository import PredictionReferenceRepository

# The largest difference of the two spectra's precursor m/z, in Da.
PRECURSOR_TOLERANCE = 0.01

# The table's columns, a row a (library spectrum, training spectrum) pair.
LIBRARY_NAME = "library_name"  # the public library's name in PUBLIC_REFERENCE_FILES: "msnlib"
LIBRARY_ROW = "library_row"  # the spectrum's row in that library's built file
LIBRARY_STRUCTURE_KEY = "library_structure_key"
LIBRARY_CONNECTIVITY_KEY = "library_connectivity_key"
LIBRARY_PRECURSOR_MZ = "library_precursor_mz"
TRAINING_ROW = "training_row"  # the training file's row
TRAINING_SOURCE = "training_source"
TRAINING_STRUCTURE_KEY = "training_structure_key"
TRAINING_CONNECTIVITY_KEY = "training_connectivity_key"
TRAINING_PRECURSOR_MZ = "training_precursor_mz"
PEAKS = "peaks"
CONFLICT_COLUMNS = [
    LIBRARY_NAME,
    LIBRARY_ROW,
    ACCESSION,
    ADDUCT,
    PEAKS,
    LIBRARY_STRUCTURE_KEY,
    LIBRARY_CONNECTIVITY_KEY,
    LIBRARY_PRECURSOR_MZ,
    TRAINING_ROW,
    TRAINING_SOURCE,
    TRAINING_STRUCTURE_KEY,
    TRAINING_CONNECTIVITY_KEY,
    TRAINING_PRECURSOR_MZ,
]
_SIGNATURE = "signature"


def find_label_conflicts(
    competition: CompetitionDataRepository,
    libraries: Mapping[str, Path],
    connectivity_keyer: ConnectivityKeyer,
    progress: Callable[[str], None] = lambda message: None,
) -> pd.DataFrame:
    """Every label conflict between the spectra of `libraries` (name: built file) and the training file's, a row a
    pair (`CONFLICT_COLUMNS`), sorted by library, library row and training row. A library spectrum that copies two
    training spectra under other structures has two rows."""
    library_frames = {name: _library_frame(path) for name, path in libraries.items()}
    wanted = np.unique(np.concatenate([[0], *(frame[_SIGNATURE].to_numpy() for frame in library_frames.values())]))
    progress(f"Signatures of {sum(map(len, library_frames.values()))} library spectra of 5 peaks or more")
    training_signatures = peak_list_signatures(competition.iter_training_peak_batches())
    rows = np.flatnonzero((training_signatures != 0) & np.isin(training_signatures, wanted))
    progress(f"{len(rows)} of {len(training_signatures)} training spectra share a library spectrum's peaks")
    training = (
        pq.read_table(competition.train_path, columns=[STRUCTURE_KEY, SMILES, SOURCE, ADDUCT, PRECURSOR_MZ])
        .take(rows)
        .to_pandas()
        .assign(**{TRAINING_ROW: rows, _SIGNATURE: training_signatures[rows]})
    )
    pairs = pd.concat(
        [
            frame.merge(training, on=[_SIGNATURE, ADDUCT], suffixes=("_library", "_training")).assign(
                **{LIBRARY_NAME: name}
            )
            for name, frame in library_frames.items()
        ],
        ignore_index=True,
    )
    pairs = pairs[(pairs[f"{PRECURSOR_MZ}_library"] - pairs[f"{PRECURSOR_MZ}_training"]).abs() <= PRECURSOR_TOLERANCE]
    smiles = pd.unique(pairs[[f"{SMILES}_library", f"{SMILES}_training"]].to_numpy().ravel())
    keys = {value: connectivity_keyer.key(value) for value in smiles if isinstance(value, str) and value}
    pairs = pairs.assign(
        **{
            LIBRARY_CONNECTIVITY_KEY: pairs[f"{SMILES}_library"].map(keys),
            TRAINING_CONNECTIVITY_KEY: pairs[f"{SMILES}_training"].map(keys),
        }
    )
    conflicting = (
        pairs[LIBRARY_CONNECTIVITY_KEY].notna()
        & pairs[TRAINING_CONNECTIVITY_KEY].notna()
        & (pairs[LIBRARY_CONNECTIVITY_KEY] != pairs[TRAINING_CONNECTIVITY_KEY])
    )
    conflicts = pairs[conflicting].rename(
        columns={
            f"{STRUCTURE_KEY}_library": LIBRARY_STRUCTURE_KEY,
            f"{PRECURSOR_MZ}_library": LIBRARY_PRECURSOR_MZ,
            f"{STRUCTURE_KEY}_training": TRAINING_STRUCTURE_KEY,
            f"{PRECURSOR_MZ}_training": TRAINING_PRECURSOR_MZ,
            SOURCE: TRAINING_SOURCE,
        }
    )
    return conflicts[CONFLICT_COLUMNS].sort_values([LIBRARY_NAME, LIBRARY_ROW, TRAINING_ROW], ignore_index=True)


def _library_frame(path: Path) -> pd.DataFrame:
    """A built library's spectra of five peaks or more: key, SMILES, adduct, precursor, accession, peak count, row and
    `peak_list_signature`."""
    table = pq.read_table(path, columns=[STRUCTURE_KEY, SMILES, ADDUCT, PRECURSOR_MZ, ACCESSION, MZS])
    signatures = peak_list_signatures(
        CompetitionDataRepository(path.parent, training_file=path).iter_training_peak_batches()
    )
    frame = table.drop([MZS]).to_pandas()
    frame[PEAKS] = pc.list_value_length(table.column(MZS)).to_numpy(zero_copy_only=False)
    frame[LIBRARY_ROW] = np.arange(len(frame))
    frame[_SIGNATURE] = signatures
    return frame[frame[_SIGNATURE] != 0]


class LabelScreen:
    """A run's label conflicts in its own rows (`PredictionReferenceRepository`): for each conflict the library
    spectrum's run row, the training row it copies and the library's name."""

    def __init__(self, run_rows: np.ndarray, training_rows: np.ndarray | None, library_names: np.ndarray):
        self.run_rows = np.asarray(run_rows, dtype=np.int64)
        self.training_rows = None if training_rows is None else np.asarray(training_rows, dtype=np.int64)
        self.library_names = np.asarray(library_names, dtype=object)

    @classmethod
    def for_run(
        cls,
        conflicts: pd.DataFrame,
        repository: PredictionReferenceRepository,
        libraries: Mapping[str, int],
        *,
        prediction_only: bool = False,
    ) -> "LabelScreen":
        """The conflicts of the run's public libraries (`libraries`: each one's supplement number in `repository`);
        a library row the run does not read (`supplement_rows` leaves it out) has none."""
        run_rows, training_rows, names = [], [], []
        for name, supplement in libraries.items():
            rows = conflicts[conflicts[LIBRARY_NAME] == name]
            file_rows = rows[LIBRARY_ROW].to_numpy()
            if prediction_only and (
                file_rows.dtype.kind not in "iu"
                or np.any(file_rows < 0)
                or np.any(file_rows >= repository.supplement_row_counts[supplement])
            ):
                raise ValueError(f"{name} has an invalid prediction reference row")
            positions = repository.run_positions(supplement, file_rows)
            read = positions >= 0
            run_rows.append(positions[read])
            if not prediction_only:
                training_rows.append(rows[TRAINING_ROW].to_numpy()[read])
            names.append(np.full(int(read.sum()), name, dtype=object))
        if not run_rows:
            return cls(np.zeros(0), np.zeros(0), np.zeros(0))
        return cls(
            np.concatenate(run_rows),
            None if prediction_only else np.concatenate(training_rows),
            np.concatenate(names),
        )

    def screened(self, library_rows: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
        """`library_rows` without each library spectrum that copies a training spectrum among them under another
        structure, and how many spectra left, by library. A conflict with a training spectrum outside `library_rows`
        (one a validation split hides) leaves its library spectrum in."""
        library_rows = np.asarray(library_rows)
        seen = np.isin(self.run_rows, library_rows)
        if self.training_rows is not None:
            seen &= np.isin(self.training_rows, library_rows)
        flagged, first = np.unique(self.run_rows[seen], return_index=True)
        names, counts = np.unique(self.library_names[seen][first], return_counts=True)
        return library_rows[~np.isin(library_rows, flagged)], {
            str(name): int(count) for name, count in zip(names, counts, strict=True)
        }
