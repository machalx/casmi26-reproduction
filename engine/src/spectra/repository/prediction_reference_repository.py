"""The competition file and measured supplements in one prediction row space.

The supplements' rows follow the competition's, one supplement after another in the order given. Example: with
MassBank's 5,203 references and MassSpecGym's after them, row 2,539,608 is MassBank's first and row 2,544,811
MassSpecGym's first. `supplement_rows`, when given, keeps only those positions of the supplements taken together.
"""

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.spectra.datamodels import PeakBatch, Spectrum
from src.spectra.repository.competition_data_repository import CompetitionDataRepository

MASSBANK_FILE = Path("external") / "massbank_references.parquet"
MASSSPECGYM_FILE = Path("external") / "massspecgym_references.parquet"
# What a supplement's spectra are named by, by its file's name: `massbank_12` is the 13th spectrum of MassBank's
# file. Another file's spectra are named by its stem.
SUPPLEMENT_NAMES = {MASSBANK_FILE.name: "massbank", MASSSPECGYM_FILE.name: "massspecgym"}
# A prediction export keeps source-file row labels while its admitted rows are stored compactly.
REFERENCE_SOURCE_ROW = "reference_source_row"
PREDICTION_REFERENCE_EXPORT = b"prediction_reference_export"


def is_prediction_reference_export(path: Path) -> bool:
    """Whether a file's rows were prepared for the prediction library alone."""
    return PREDICTION_REFERENCE_EXPORT in (pq.read_schema(path).metadata or {})


class PredictionReferenceRepository(CompetitionDataRepository):
    """Supplement row IDs follow the competition rows in the library and spectrum indexes."""

    def __init__(self, data_dir: Path, *supplements: Path, supplement_rows: np.ndarray | None = None):
        super().__init__(data_dir)
        if not supplements:
            raise ValueError("a prediction reference repository needs a supplement")
        self.supplements = tuple(CompetitionDataRepository(data_dir, training_file=path) for path in supplements)
        self.supplement_names = tuple(SUPPLEMENT_NAMES.get(Path(path).name, Path(path).stem) for path in supplements)
        self.supplement_row_counts = np.array(
            [pq.ParquetFile(repository.train_path).metadata.num_rows for repository in self.supplements],
            dtype=np.int64,
        )
        self.source_rows = tuple(self._source_rows(repository.train_path) for repository in self.supplements)
        self.supplement_rows = supplement_rows
        self.competition_row_count = pq.ParquetFile(self.train_path).metadata.num_rows

    @staticmethod
    def _source_rows(path: Path) -> np.ndarray | None:
        if REFERENCE_SOURCE_ROW not in pq.read_schema(path).names:
            return None
        column = pq.read_table(path, columns=[REFERENCE_SOURCE_ROW]).column(REFERENCE_SOURCE_ROW)
        if column.null_count or not pa.types.is_integer(column.type):
            raise ValueError(f"{path}: invalid reference source row identifiers")
        rows = column.to_numpy().astype(np.int64)
        if np.any(rows < 0) or np.any(rows[1:] <= rows[:-1]):
            raise ValueError(f"{path}: reference source rows must be nonnegative and strictly increasing")
        return rows

    @property
    def kept_row_counts(self) -> np.ndarray:
        """How many rows of each supplement are kept: all of them, or those `supplement_rows` names."""
        if self.supplement_rows is None:
            return self.supplement_row_counts
        ends = np.cumsum(self.supplement_row_counts)
        return np.diff(np.searchsorted(self.supplement_rows, ends, side="left"), prepend=0)

    @property
    def supplement(self) -> CompetitionDataRepository:
        """The first supplement."""
        return self.supplements[0]

    def read_training_structures(self) -> pd.DataFrame:
        supplement = pd.concat(
            [repository.read_training_structures() for repository in self.supplements], ignore_index=True
        )
        if self.supplement_rows is not None:
            supplement = supplement.iloc[self.supplement_rows]
        return pd.concat([super().read_training_structures(), supplement], ignore_index=True)

    def run_positions(self, supplement: int, file_rows: np.ndarray) -> np.ndarray:
        """Where rows of the `supplement`-th supplement's own file stand in this run's rows (after the competition's),
        -1 for a row `supplement_rows` leaves out. Example: with MassBank's 5,203 references first and every row
        kept, row 3 of the second supplement's file is run row 2,539,608 + 5,203 + 3."""
        start = int(np.sum(self.supplement_row_counts[:supplement]))
        positions = start + np.asarray(file_rows, dtype=np.int64)
        if self.supplement_rows is None:
            return self.competition_row_count + positions
        found = np.searchsorted(self.supplement_rows, positions)
        kept = found < len(self.supplement_rows)
        kept[kept] = self.supplement_rows[found[kept]] == positions[kept]
        return np.where(kept, self.competition_row_count + found, -1)

    def _physical(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each supplement position's supplement and its row in that supplement's file."""
        if self.supplement_rows is not None:
            positions = self.supplement_rows[positions]
        starts = np.concatenate([[0], np.cumsum(self.supplement_row_counts)[:-1]])
        which = np.searchsorted(starts, positions, side="right") - 1
        return which, positions - starts[which]

    def read_training_spectra(self, rows: Sequence[int] | np.ndarray) -> list[Spectrum]:
        requested = np.asarray(rows, dtype=np.int64)
        supplemental = requested >= self.competition_row_count
        competition_spectra = iter(super().read_training_spectra(requested[~supplemental]))
        which, physical = self._physical(requested[supplemental] - self.competition_row_count)
        supplement_spectra: dict[tuple[int, int], Spectrum] = {}
        for number, repository in enumerate(self.supplements):
            wanted = physical[which == number]
            for row, spectrum in zip(wanted, repository.read_training_spectra(wanted), strict=True):
                source_rows = self.source_rows[number]
                source_row = row if source_rows is None else source_rows[row]
                name = f"{self.supplement_names[number]}_{source_row}"
                supplement_spectra[(number, int(row))] = spectrum.model_copy(update={"spectrum_id": name})
        supplemental_order = iter(zip(which, physical, strict=True))
        return [
            supplement_spectra[tuple(int(value) for value in next(supplemental_order))]
            if is_supplemental
            else next(competition_spectra)
            for is_supplemental in supplemental
        ]

    def iter_training_peak_batches(self) -> Iterator[PeakBatch]:
        yield from super().iter_training_peak_batches()
        first_row = self.competition_row_count
        starts = np.concatenate([[0], np.cumsum(self.supplement_row_counts)[:-1]])
        for number, repository in enumerate(self.supplements):
            if self.supplement_rows is None:
                batches = repository.iter_training_peak_batches()
                count = int(self.supplement_row_counts[number])
            else:
                end = starts[number] + self.supplement_row_counts[number]
                selected = self.supplement_rows[(self.supplement_rows >= starts[number]) & (self.supplement_rows < end)]
                batches = repository.iter_selected_training_peak_batches(selected - starts[number])
                count = len(selected)
            for batch in batches:
                yield batch.model_copy(update={"first_row": batch.first_row + first_row})
            first_row += count
