
from collections.abc import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from src.forward.datamodels import Exposure, GeneratedSpectrum, RecordState, SyntheticRecord

STRUCTURE_KEY = "inchikey14"
SMILES = "normalized_smiles"
EXACT_MASS = "exact_mass"
FORMULA = "formula"
STATE = "state"
EXPOSURE = "exposure"
ATOM_COUNT = "atom_count"
FRAGMENT_COUNT = "fragment_count"
BITS = "bits"


def record_schema(adducts: int) -> pa.Schema:
    fields = [
        (STRUCTURE_KEY, pa.string()),
        (SMILES, pa.string()),
        (EXACT_MASS, pa.float64()),
        (FORMULA, pa.string()),
        (STATE, pa.uint8()),
        (EXPOSURE, pa.uint8()),
        (ATOM_COUNT, pa.uint16()),
        (FRAGMENT_COUNT, pa.uint32()),
        (BITS, pa.list_(pa.uint16())),
    ]
    for adduct in range(adducts):
        fields += [
            (f"mz_{adduct}", pa.list_(pa.float32())),
            (f"shares_{adduct}", pa.list_(pa.uint8())),
            (f"channels_{adduct}", pa.list_(pa.uint8())),
        ]
    return pa.schema(fields)


def _list_array(parts: Sequence[np.ndarray], dtype: np.dtype, arrow_type: pa.DataType) -> pa.ListArray:
    lengths = np.array([len(part) for part in parts], dtype=np.int64)
    offsets = np.zeros(len(parts) + 1, dtype=np.int32)
    np.cumsum(lengths, out=offsets[1:])
    values = np.concatenate(parts).astype(dtype) if len(parts) and offsets[-1] else np.zeros(0, dtype=dtype)
    return pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), pa.array(values, type=arrow_type))


def record_table(records: Sequence[SyntheticRecord], adducts: int) -> pa.Table:
    """`records` as a shard's table, in their order."""
    empty_float = np.zeros(0, dtype=np.float32)
    empty_byte = np.zeros(0, dtype=np.uint8)
    columns = {
        STRUCTURE_KEY: pa.array([record.structure_key for record in records], type=pa.string()),
        SMILES: pa.array([record.smiles for record in records], type=pa.string()),
        EXACT_MASS: pa.array(np.array([record.exact_mass for record in records], dtype=np.float64)),
        FORMULA: pa.array([record.formula for record in records], type=pa.string()),
        STATE: pa.array(np.array([int(record.state) for record in records], dtype=np.uint8)),
        EXPOSURE: pa.array(np.array([int(record.exposure) for record in records], dtype=np.uint8)),
        ATOM_COUNT: pa.array(np.array([record.atom_count for record in records], dtype=np.uint16)),
        FRAGMENT_COUNT: pa.array(np.array([record.fragment_count for record in records], dtype=np.uint32)),
        BITS: _list_array([record.bits for record in records], np.uint16, pa.uint16()),
    }
    for adduct in range(adducts):

        def part(record: SyntheticRecord, values: tuple, empty: np.ndarray, position: int = adduct) -> np.ndarray:
            return values[position].ravel() if position < len(values) else empty

        mzs = [part(record, record.mzs, empty_float) for record in records]
        shares = [part(record, record.shares, empty_byte) for record in records]
        channels = [part(record, record.channels, empty_byte) for record in records]
        columns[f"mz_{adduct}"] = _list_array(mzs, np.float32, pa.float32())
        columns[f"shares_{adduct}"] = _list_array(shares, np.uint8, pa.uint8())
        columns[f"channels_{adduct}"] = _list_array(channels, np.uint8, pa.uint8())
    return pa.table(columns, schema=record_schema(adducts))


def _flat(column: pa.ChunkedArray | pa.Array) -> tuple[np.ndarray, np.ndarray]:
    """A list column's values and its offsets from 0."""
    array = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    offsets = array.offsets.to_numpy().astype(np.int64)
    values = pc.list_flatten(array).to_numpy(zero_copy_only=False)
    return values, offsets - offsets[0]


class RecordBatch:

    def __init__(self, table: pa.Table, adducts: int, settings: int):
        self.adducts = adducts
        self.settings = settings
        self.structure_keys = np.asarray(table.column(STRUCTURE_KEY).to_pylist(), dtype=object)
        self.smiles = np.asarray(table.column(SMILES).to_pylist(), dtype=object)
        self.exact_masses = table.column(EXACT_MASS).to_numpy()
        self.formulas = np.asarray(table.column(FORMULA).to_pylist(), dtype=object)
        self.states = table.column(STATE).to_numpy()
        self.exposures = (
            table.column(EXPOSURE).to_numpy()
            if EXPOSURE in table.column_names
            else np.full(table.num_rows, Exposure.UNRECORDED, dtype=np.uint8)
        )
        self.atom_counts = table.column(ATOM_COUNT).to_numpy()
        self.fragment_counts = table.column(FRAGMENT_COUNT).to_numpy()
        self.bits, self.bit_offsets = _flat(table.column(BITS))
        self.mzs, self.shares, self.channels, self.ion_offsets, self.owners = [], [], [], [], []
        for adduct in range(adducts):
            mzs, offsets = _flat(table.column(f"mz_{adduct}"))
            shares, _ = _flat(table.column(f"shares_{adduct}"))
            channels, _ = _flat(table.column(f"channels_{adduct}"))
            self.mzs.append(mzs.astype(np.float32))
            self.shares.append(shares.astype(np.uint8).reshape(-1, settings))
            self.channels.append(channels.astype(np.uint8))
            self.ion_offsets.append(offsets)
            self.owners.append(np.repeat(np.arange(len(offsets) - 1), np.diff(offsets)))

    def __len__(self) -> int:
        return len(self.structure_keys)

    def generated_shares(self, adduct: int) -> np.ndarray:
        """The shares of every ion of `adduct` under each energy setting [ions, settings], read back from the stored
        bytes as `(stored / 255)^2`."""
        return (self.shares[adduct] / 255.0) ** 2

    def row_of(self) -> dict[str, int]:
        """Each structure key's row."""
        return {str(key): row for row, key in enumerate(self.structure_keys)}

    def spectrum(self, row: int, adduct: int, setting: int) -> GeneratedSpectrum | None:
        """One record's generated spectrum under the grid's adduct and setting, as the match score takes it; None
        when the record holds none."""
        if self.states[row] != RecordState.OK:
            return None
        start, end = self.ion_offsets[adduct][row], self.ion_offsets[adduct][row + 1]
        return GeneratedSpectrum(
            mzs=self.mzs[adduct][start:end].astype(np.float64),
            shares=(self.shares[adduct][start:end, setting] / 255.0) ** 2,
        )

    def record(self, row: int) -> SyntheticRecord:
        def ions(values: list[np.ndarray], adduct: int) -> np.ndarray:
            return values[adduct][self.ion_offsets[adduct][row] : self.ion_offsets[adduct][row + 1]]

        ok = self.states[row] == RecordState.OK
        return SyntheticRecord(
            structure_key=str(self.structure_keys[row]),
            smiles=str(self.smiles[row]),
            exact_mass=float(self.exact_masses[row]),
            formula=str(self.formulas[row]),
            state=RecordState(int(self.states[row])),
            exposure=Exposure(int(self.exposures[row])),
            atom_count=int(self.atom_counts[row]),
            fragment_count=int(self.fragment_counts[row]),
            bits=self.bits[self.bit_offsets[row] : self.bit_offsets[row + 1]].astype(np.uint16),
            mzs=tuple(ions(self.mzs, a) for a in range(self.adducts)) if ok else (),
            shares=tuple(ions(self.shares, a) for a in range(self.adducts)) if ok else (),
            channels=tuple(ions(self.channels, a) for a in range(self.adducts)) if ok else (),
        )
