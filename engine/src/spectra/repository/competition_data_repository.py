
import csv
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.spectra.datamodels import AcquisitionConditions, Molecule, PeakBatch, Spectrum

TRAIN_FILE = "train.parquet"
TEST_FILE = "test.parquet"
SAMPLE_SUBMISSION_FILE = "sample_submission.csv"

MOLECULE_ID = "molecule_id"
SPECTRUM_ID = "spectrum_id"
ADDUCT = "adduct"
PRECURSOR_MZ = "precursor_mz"
MZS = "ms2_mzs"
INTENSITIES = "ms2_normalized_intensities"
# The columns of a spectrum both files have. `train.parquet` has no `spectrum_id` (unlike the Data tab says), so a
# training spectrum is named by its row.
SPECTRUM_COLUMNS = [ADDUCT, PRECURSOR_MZ, MZS, INTENSITIES]

COLLISION_ENERGIES = "collision_energy_ev"
ENERGY_UNIT = "collision_energy_orig_units"
INSTRUMENT = "instrument_type"
ACQUISITION_COLUMNS = [COLLISION_ENERGIES, ENERGY_UNIT, INSTRUMENT]

# The training label and its source, one row per spectrum.
STRUCTURE_KEY = "inchikey14"
SMILES = "normalized_smiles"
SOURCE = "ingest_lib"
STRUCTURE_COLUMNS = [STRUCTURE_KEY, SMILES, SOURCE]

# Rows decoded at a time when reading peaks; bounds the memory of one step.
BATCH_ROWS = 65_536


class CompetitionDataRepository:
    """Reads the competition's files in `data_dir`."""

    def __init__(self, data_dir: Path, *, training_file: str | Path = TRAIN_FILE, test_file: str | Path = TEST_FILE):
        """`test_file` (or `training_file`): another file's name, or an absolute path, which `data_dir` does not
        prefix (stream C's serving command reads the test spectra its notebook names)."""
        self.data_dir = data_dir
        self.training_file = training_file
        self.test_file = test_file

    @property
    def train_path(self) -> Path:
        return self.data_dir / self.training_file

    @property
    def test_path(self) -> Path:
        return self.data_dir / self.test_file

    def read_test_molecules(self) -> list[Molecule]:
        """The test molecules with their spectra, in the order the file first names them."""
        names = pq.ParquetFile(self.test_path).schema_arrow.names
        acquisition = [name for name in ACQUISITION_COLUMNS if name in names]
        table = pq.read_table(self.test_path, columns=[MOLECULE_ID, SPECTRUM_ID, *SPECTRUM_COLUMNS, *acquisition])
        spectra = spectra_from_table(table, [str(spectrum_id) for spectrum_id in table.column(SPECTRUM_ID).to_pylist()])
        spectra_by_molecule: dict[str, list[Spectrum]] = {}
        for molecule_id, spectrum in zip(table.column(MOLECULE_ID).to_pylist(), spectra, strict=True):
            spectra_by_molecule.setdefault(str(molecule_id), []).append(spectrum)
        return [
            Molecule(molecule_id=molecule_id, spectra=tuple(molecule_spectra))
            for molecule_id, molecule_spectra in spectra_by_molecule.items()
        ]

    def read_training_structures(self) -> pd.DataFrame:
        """One row per training spectrum, in file order (the index is the row's position): `inchikey14`,
        `normalized_smiles` and `ingest_lib`."""
        return pq.read_table(self.train_path, columns=STRUCTURE_COLUMNS).to_pandas()

    def read_training_adducts(self) -> np.ndarray:
        """The adduct of every training spectrum, in file order."""
        return pq.read_table(self.train_path, columns=[ADDUCT]).column(ADDUCT).to_numpy(zero_copy_only=False)

    def read_training_precursors(self) -> np.ndarray:
        """The precursor m/z of every training spectrum, in file order."""
        return pq.read_table(self.train_path, columns=[PRECURSOR_MZ]).column(PRECURSOR_MZ).to_numpy().astype(np.float64)

    def read_training_acquisition(self, columns: Sequence[str]) -> pd.DataFrame:
        """Read acquisition metadata in file order, keeping absent fields as missing."""
        file = pq.ParquetFile(self.train_path)
        return (
            file.read(columns=[name for name in columns if name in file.schema_arrow.names])
            .to_pandas()
            .reindex(columns=columns)
        )

    def read_training_conditions(self, rows: Sequence[int] | np.ndarray) -> list[AcquisitionConditions]:
        """The acquisition conditions of the training spectra at file positions `rows`, in the order given; unknown
        where the file has no value."""
        file = pq.ParquetFile(self.train_path)
        table = file.read(columns=[name for name in ACQUISITION_COLUMNS if name in file.schema_arrow.names])
        return acquisition_conditions(table.take(pa.array(np.asarray(rows, dtype=np.int64))))

    def read_training_spectra(
        self, rows: Sequence[int] | np.ndarray, *, batch_size: int = BATCH_ROWS, use_threads: bool = True
    ) -> list[Spectrum]:
        """The training spectra at file positions `rows`, in the order given. Reads only the row groups holding one."""
        parquet = pq.ParquetFile(self.train_path)
        columns = SPECTRUM_COLUMNS + [name for name in ACQUISITION_COLUMNS if name in parquet.schema_arrow.names]
        return self._selected_rows(
            rows,
            columns,
            lambda table, numbers: spectra_from_table(table, [f"train_{row}" for row in numbers]),
            batch_size=batch_size,
            use_threads=use_threads,
        )

    def read_training_records(
        self, rows: Sequence[int] | np.ndarray, columns: Sequence[str], *, batch_size: int = 4_096
    ) -> list[dict]:
        """The training file's rows at file positions `rows` as written, one dict of `columns` each, in the order
        given. Reads only the row groups holding one, in small batches without threads: a caller that holds kept
        pools beside it stays within a few GB."""
        return self._selected_rows(
            rows, list(columns), lambda table, _: table.to_pylist(), batch_size=batch_size, use_threads=False
        )

    def _selected_rows(self, rows, columns, convert, *, batch_size: int = BATCH_ROWS, use_threads: bool = True):
        rows = np.asarray(rows, dtype=np.int64)
        if len(rows) == 0:
            return []
        order = np.argsort(rows, kind="stable")
        sorted_rows = rows[order]
        parquet = pq.ParquetFile(self.train_path)
        found: list = []
        group_start = 0
        for group in range(parquet.num_row_groups):
            group_end = group_start + parquet.metadata.row_group(group).num_rows
            first, last = np.searchsorted(sorted_rows, [group_start, group_end])
            batch_start = group_start
            if last > first:
                for batch in parquet.iter_batches(
                    batch_size=batch_size, row_groups=[group], columns=columns, use_threads=use_threads
                ):
                    batch_end = batch_start + batch.num_rows
                    lo, hi = np.searchsorted(sorted_rows, [batch_start, batch_end])
                    if hi > lo:
                        batch_rows = sorted_rows[lo:hi]
                        table = pa.Table.from_batches([batch]).take(pa.array(batch_rows - batch_start))
                        found.extend(convert(table, batch_rows))
                    batch_start = batch_end
            group_start = group_end
        if len(found) != len(rows):
            raise ValueError(f"{self.train_path} has {group_start} rows; asked for rows up to {rows.max()}")
        # Back to the order asked for.
        selected: list = [found[0]] * len(rows)
        for position, item in zip(order, found, strict=True):
            selected[position] = item
        return selected

    def iter_training_peak_batches(self) -> Iterator[PeakBatch]:
        """Every training spectrum, in file order, as batches of flat arrays: for work on all 2.5 million spectra."""
        yield from self._peak_batches()

    def iter_selected_training_peak_batches(self, rows: np.ndarray) -> Iterator[PeakBatch]:
        """Selected physical rows in file order, numbered consecutively in the resulting view."""
        if rows.size and (rows[0] < 0 or np.any(rows[1:] <= rows[:-1])):
            raise ValueError("selected spectrum rows must be nonnegative, unique and increasing")
        yield from self._peak_batches(rows)

    def iter_training_spectra_by_row_group(self, rows: np.ndarray) -> Iterator[PeakBatch]:
        """The training spectra at the increasing file positions `rows`, one batch a row group that holds one."""
        if rows.size and (rows[0] < 0 or np.any(rows[1:] <= rows[:-1])):
            raise ValueError("selected spectrum rows must be nonnegative, unique and increasing")
        parquet = pq.ParquetFile(self.train_path)
        if rows.size and rows[-1] >= parquet.metadata.num_rows:
            raise ValueError(f"a selected spectrum row is outside {self.train_path}")
        group_start = selected = 0
        for group in range(parquet.num_row_groups):
            group_end = group_start + parquet.metadata.row_group(group).num_rows
            first, last = np.searchsorted(rows, [group_start, group_end])
            if last > first:
                table = parquet.read_row_group(group, columns=SPECTRUM_COLUMNS, use_threads=False)
                table = table.take(pa.array(rows[first:last] - group_start))
                mzs, peak_counts = _flat_list(table.column(MZS).combine_chunks())
                intensities, _ = _flat_list(table.column(INTENSITIES).combine_chunks())
                yield PeakBatch(
                    first_row=selected,
                    adducts=tuple(str(adduct) for adduct in table.column(ADDUCT).to_pylist()),
                    precursor_mzs=table.column(PRECURSOR_MZ).to_numpy().astype(np.float64),
                    peak_counts=peak_counts,
                    mzs=mzs,
                    intensities=intensities,
                )
                selected += last - first
                del table
            group_start = group_end

    def _peak_batches(self, rows: np.ndarray | None = None) -> Iterator[PeakBatch]:
        parquet = pq.ParquetFile(self.train_path)
        if rows is not None and (not rows.size or rows[-1] >= parquet.metadata.num_rows):
            if rows.size:
                raise ValueError(f"a selected spectrum row is outside {self.train_path}")
            return
        first_row = 0
        physical_row = 0
        for batch in parquet.iter_batches(batch_size=BATCH_ROWS, columns=SPECTRUM_COLUMNS):
            if rows is not None:
                begin, end = np.searchsorted(rows, [physical_row, physical_row + len(batch)])
                previous_row, physical_row = physical_row, physical_row + len(batch)
                if begin == end:
                    continue
                if end - begin != len(batch):
                    batch = batch.take(pa.array(rows[begin:end] - previous_row))
            mzs, peak_counts = _flat_list(batch.column(MZS))
            intensities, intensity_counts = _flat_list(batch.column(INTENSITIES))
            if not np.array_equal(peak_counts, intensity_counts):
                raise ValueError(f"{self.train_path}: m/z and intensity lists differ in length near row {first_row}")
            yield PeakBatch(
                first_row=first_row,
                adducts=tuple(str(adduct) for adduct in batch.column(ADDUCT).to_pylist()),
                precursor_mzs=batch.column(PRECURSOR_MZ).to_numpy(zero_copy_only=False).astype(np.float64),
                peak_counts=peak_counts,
                mzs=mzs,
                intensities=intensities,
            )
            first_row += batch.num_rows

    def read_sample_submission_molecule_ids(self) -> list[str]:
        with (self.data_dir / SAMPLE_SUBMISSION_FILE).open(newline="", encoding="utf-8") as file:
            return [row[MOLECULE_ID] for row in csv.DictReader(file)]


def spectra_from_table(table: pa.Table, spectrum_ids: Sequence[str]) -> list[Spectrum]:
    """The spectra of `table`'s rows (the `SPECTRUM_COLUMNS`), named `spectrum_ids`, peaks as float64 arrays, with
    their acquisition conditions where the table has the `ACQUISITION_COLUMNS`."""
    mzs = _list_slices(table.column(MZS))
    intensities = _list_slices(table.column(INTENSITIES))
    return [
        Spectrum(
            spectrum_id=spectrum_id,
            adduct=str(adduct),
            precursor_mz=float(precursor_mz),
            mzs=spectrum_mzs,
            intensities=spectrum_intensities,
            acquisition=acquisition,
        )
        for spectrum_id, adduct, precursor_mz, spectrum_mzs, spectrum_intensities, acquisition in zip(
            spectrum_ids,
            table.column(ADDUCT).to_pylist(),
            table.column(PRECURSOR_MZ).to_pylist(),
            mzs,
            intensities,
            acquisition_conditions(table),
            strict=True,
        )
    ]


def acquisition_conditions(table: pa.Table) -> list[AcquisitionConditions]:
    """Each row's acquisition conditions; unknown where the table lacks a column or a row a value."""

    def column(name: str) -> list:
        return table.column(name).to_pylist() if name in table.column_names else [None] * table.num_rows

    return [
        AcquisitionConditions(
            collision_energies_ev=tuple(float(value) for value in energies or () if value is not None),
            collision_energy_unit_text=None if unit is None else str(unit),
            instrument_text=None if instrument is None else str(instrument),
        )
        for energies, unit, instrument in zip(
            column(COLLISION_ENERGIES), column(ENERGY_UNIT), column(INSTRUMENT), strict=True
        )
    ]


def _list_slices(column: pa.ChunkedArray) -> list[np.ndarray]:
    """Each row of a list column as a float64 array, without a Python list per value. A null list is empty."""
    arrays: list[np.ndarray] = []
    for chunk in column.chunks:
        # A list array's offsets index into its child values, also when the array is a slice of a larger one.
        offsets = chunk.offsets.to_numpy()
        values = chunk.values.to_numpy(zero_copy_only=False).astype(np.float64)  # noqa: PD011 (pyarrow, not pandas)
        arrays.extend(values[offsets[i] : offsets[i + 1]] for i in range(len(chunk)))
    return arrays


def _flat_list(column: pa.Array) -> tuple[np.ndarray, np.ndarray]:
    """A list column's values as one float64 array, and each row's number of values. A null list has none."""
    offsets = column.offsets.to_numpy()
    values = column.values.to_numpy(zero_copy_only=False)[offsets[0] : offsets[-1]]  # noqa: PD011 (pyarrow, not pandas)
    return values.astype(np.float64), np.diff(offsets)
