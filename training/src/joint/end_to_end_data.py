
from collections.abc import Sequence

import numpy as np
from pydantic import ConfigDict, Field

from src.chem.adduct import adduct_named
from src.common.datamodels import FrozenModel
from src.forward.condition_grid import ConditionGrid
from src.forward.datamodels import RecordState, SyntheticRecord
from src.joint.datamodels import HeadsArm
from src.spectra.acquisition import condition_features


RECORD_IONS = 32


class EndToEndConfig(FrozenModel):

    arm: HeadsArm
    steps: int = Field(default=30_000, ge=1)
    # Adduct groups a step: measured groups and generated queries.
    batch_size: int = Field(default=256, ge=2)
    # The share of a step's groups that are generated queries (the arm `je-s-50` draws half).
    query_share: float = Field(default=0.25, ge=0.0, lt=1.0)
    # The share of measured groups whose narrow softmax reads every structure without its generated leg.
    legs_dropped: float = Field(default=0.25, ge=0.0, le=1.0)
    max_group_spectra: int = Field(default=4, ge=1)
    # The wide softmax, bits only: the step's other true structures, these many of the mass and of the close rivals.
    mass_rivals: int = Field(default=15, ge=0)
    close_rivals: int = Field(default=16, ge=0)
    # The narrow softmax, fused: the true structure against these many close rivals and structures of the mass (with
    # no close rivals, the arm `je-c`, all of the mass).
    narrow_close: int = Field(default=8, ge=0)
    narrow_mass: int = Field(default=7, ge=0)
    # A generated query's ions are dropped with a mean chance of this, the weaker the likelier.
    query_ion_drop: float = Field(default=0.3, ge=0.0, lt=0.5)
    temperature: float = Field(default=0.05, gt=0.0)
    learning_rate: float = Field(default=3e-4, gt=0.0)
    # The rate of the weights started from the towers (the reader and the structure tower).
    tower_learning_rate: float = Field(default=1e-4, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    gradient_clip: float = Field(default=1.0, gt=0.0)
    warmup_share: float = Field(default=0.05, ge=0.0, lt=1.0)
    final_share: float = Field(default=0.1, ge=0.0, le=1.0)
    evaluate_every: int = Field(default=2_000, ge=1)
    checkpoint_minutes: float = Field(default=20.0, gt=0.0)
    keep_margin: float = Field(default=0.002, ge=0.0)
    seed: int = 0

    @property
    def uses_close_rivals(self) -> bool:
        return self.arm in (HeadsArm.JE_H, HeadsArm.JE_S)

    @property
    def uses_embedding_head(self) -> bool:
        return self.arm != HeadsArm.JE_AE

    @property
    def uses_selector(self) -> bool:
        return self.arm == HeadsArm.JE_S

    @property
    def query_groups(self) -> int:
        return round(self.query_share * self.batch_size)

    @property
    def narrow_size(self) -> int:
        return self.narrow_close + self.narrow_mass


class MeasuredSpectra(FrozenModel):
    """Spectra as the reader takes them, one row each."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mzs: np.ndarray
    intensities: np.ndarray
    precursor_mzs: np.ndarray
    adduct_codes: np.ndarray
    conditions: np.ndarray

    def __len__(self) -> int:
        return len(self.precursor_mzs)

    def take(self, rows: np.ndarray) -> "MeasuredSpectra":
        return MeasuredSpectra(
            mzs=np.asarray(self.mzs[rows], dtype=np.float32),
            intensities=np.asarray(self.intensities[rows], dtype=np.float32),
            precursor_mzs=np.asarray(self.precursor_mzs[rows], dtype=np.float32),
            adduct_codes=np.asarray(self.adduct_codes[rows], dtype=np.int64),
            conditions=np.asarray(self.conditions[rows], dtype=np.float32),
        )


class GroupLayout(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    group_spectra: np.ndarray
    group_offsets: np.ndarray
    adducts: np.ndarray
    neutral_masses: np.ndarray
    owners: np.ndarray

    def __len__(self) -> int:
        return len(self.adducts)


class StructureRows(FrozenModel):
    """Structures, one row each: set bits (`bits[bit_offsets[r]:bit_offsets[r + 1]]`), the mass and formula features,
    and the row of the structure's record in `RecordArrays` (-1 without one)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    bits: np.ndarray
    bit_offsets: np.ndarray
    features: np.ndarray
    record_rows: np.ndarray

    def __len__(self) -> int:
        return len(self.features)

    def bit_lists(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The set bits of `rows` end to end, and the offsets (one more than rows)."""
        starts, ends = self.bit_offsets[rows], self.bit_offsets[rows + 1]
        lengths = (ends - starts).astype(np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        if not len(rows):
            return np.zeros(0, dtype=np.int64), offsets
        index = np.repeat(starts - offsets[:-1], lengths) + np.arange(offsets[-1])
        return np.asarray(self.bits[index], dtype=np.int64), offsets

    def dense_bits(self, rows: np.ndarray, size: int) -> np.ndarray:
        """The bits of `rows` as a [rows, size] array of 0 and 1."""
        flat, offsets = self.bit_lists(rows)
        dense = np.zeros((len(rows), size), dtype=np.float32)
        dense[np.repeat(np.arange(len(rows)), np.diff(offsets)), flat] = 1.0
        return dense


class RecordArrays(FrozenModel):
    """Synthetic records, one row each: the neutral mass, and for each grid adduct the kept ions' m/z (`mzs` [rows,
    adducts, ions], 0 pads) and their stored roots (`roots` [rows, adducts, ions, settings], `round(255 sqrt(share))`,
    0 pads)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    neutral_masses: np.ndarray
    mzs: np.ndarray
    roots: np.ndarray

    def __len__(self) -> int:
        return len(self.neutral_masses)

    def has_leg(self, rows: np.ndarray, adduct: np.ndarray | int) -> np.ndarray:
        """Whether each of `rows` (-1 none) has a generated spectrum of `adduct` (a grid adduct's index, -1 none)."""
        rows = np.asarray(rows)
        adduct = np.broadcast_to(np.asarray(adduct), rows.shape)
        valid = (rows >= 0) & (adduct >= 0)
        found = np.zeros(rows.shape, dtype=bool)
        if valid.any():
            found[valid] = self.roots[rows[valid], adduct[valid]].any(axis=(1, 2))
        return found


def record_arrays(records: Sequence[SyntheticRecord | None], adducts: int, settings: int) -> RecordArrays:
    """`records` as arrays, a row each; a missing record, or one without spectra, has no ion."""
    count = len(records)
    mzs = np.zeros((count, adducts, RECORD_IONS), dtype=np.float32)
    roots = np.zeros((count, adducts, RECORD_IONS, settings), dtype=np.uint8)
    masses = np.zeros(count, dtype=np.float64)
    for row, record in enumerate(records):
        if record is None:
            continue
        masses[row] = record.exact_mass
        if record.state != RecordState.OK:
            continue
        for adduct in range(min(adducts, len(record.mzs))):
            ions = min(RECORD_IONS, len(record.mzs[adduct]))
            mzs[row, adduct, :ions] = record.mzs[adduct][:ions]
            roots[row, adduct, :ions] = np.asarray(record.shares[adduct][:ions]).reshape(ions, settings)
    return RecordArrays(neutral_masses=masses, mzs=mzs, roots=roots)


class GridReading(FrozenModel):
    """How the grid's generated spectra are read: for each grid adduct its code among the reader's adducts and its
    mass shift, and each setting's condition features [settings, 15]."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    adduct_codes: tuple[int, ...]
    shifts: tuple[float, ...]
    conditions: np.ndarray

    @classmethod
    def of(cls, grid: ConditionGrid, reader_adducts: Sequence[str]) -> "GridReading":
        conditions = np.stack(
            [condition_features(list(energies), "eV", grid.instrument) for energies in grid.settings]
        ).astype(np.float32)
        return cls(
            adduct_codes=tuple(list(reader_adducts).index(adduct) for adduct in grid.adducts),
            shifts=tuple(adduct_named(adduct).mass_shift for adduct in grid.adducts),
            conditions=conditions,
        )


def generated_spectra(
    records: RecordArrays,
    rows: np.ndarray,
    adducts: np.ndarray,
    grid: GridReading,
    drop: tuple[np.random.Generator, float] | None = None,
) -> tuple[MeasuredSpectra, np.ndarray]:
    """The generated spectra of records `rows` under grid adducts `adducts` (one each), four settings a row, as the
    reader takes them, and the slots [rows, settings] of each row's spectra among them (-1 where a setting holds no
    ion). With `drop` (a generator and a mean chance), each ion is dropped with a chance that falls from twice the mean
    for the weakest ion to 0 for the strongest, so a spectrum is never left empty."""
    count = len(rows)
    settings = grid.conditions.shape[0]
    mzs = records.mzs[rows, adducts]  # [n, ions]
    roots = records.roots[rows, adducts].astype(np.float32).transpose(0, 2, 1)  # [n, settings, ions]
    if drop is not None and count:
        rng, chance = drop
        present = roots > 0
        ranks = np.argsort(np.argsort(roots, axis=2, kind="stable"), axis=2, kind="stable")
        held = present.sum(axis=2, keepdims=True)
        weakest_rank = roots.shape[2] - held
        strength = (ranks - weakest_rank) / np.maximum(held - 1, 1)
        dropped = present & (rng.random(roots.shape) < 2 * chance * (1.0 - strength))
        roots = np.where(dropped, 0.0, roots)
    norms = np.linalg.norm(roots, axis=2, keepdims=True)
    intensities = np.where(norms > 0, roots / np.maximum(norms, 1e-12), 0.0)
    has = norms[:, :, 0] > 0
    slots = np.full((count, settings), -1, dtype=np.int64)
    slots[has] = np.arange(int(has.sum()))
    owner, setting = np.nonzero(has)
    precursors = records.neutral_masses[rows] + np.asarray(grid.shifts)[adducts]
    peak_mzs = np.where(intensities[owner, setting] > 0, mzs[owner], 0.0)
    return (
        MeasuredSpectra(
            mzs=peak_mzs.astype(np.float32),
            intensities=intensities[owner, setting].astype(np.float32),
            precursor_mzs=precursors[owner].astype(np.float32),
            adduct_codes=np.asarray(grid.adduct_codes, dtype=np.int64)[adducts[owner]],
            conditions=grid.conditions[setting],
        ),
        slots,
    )


class EndToEndTrainingData(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spectra: MeasuredSpectra
    groups: GroupLayout
    structures: StructureRows
    records: RecordArrays
    true_rows: np.ndarray
    mass_rows: np.ndarray
    mass_offsets: np.ndarray
    close_rows: np.ndarray
    close_offsets: np.ndarray
    trained: np.ndarray
    query_rows: np.ndarray
    query_mass_rows: np.ndarray
    query_mass_offsets: np.ndarray


class EndToEndTuningData(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spectra: MeasuredSpectra
    groups: GroupLayout
    structures: StructureRows
    records: RecordArrays
    candidate_rows: np.ndarray
    candidate_offsets: np.ndarray
    cells: tuple[str, ...]
    window_molecules: np.ndarray
    window_structures: StructureRows
    window_rows: np.ndarray
    window_offsets: np.ndarray


class EndToEndBatch(FrozenModel):
    """One step's draw. Measured groups first: their spectra rows [groups, k] (-1 pads), adduct codes, neutral
    masses, grid adducts (-1 outside the grid) and whether their structures read their generated legs. Then the
    generated queries: their spectra (made from their records with ions dropped) and slots. For every group (measured
    then queries): the true structure's row, its own rivals of the wide softmax (rows, -1 pads); for the measured
    groups the rivals of the narrow softmax (rows, -1 pads)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spectra: np.ndarray
    adducts: np.ndarray
    neutral_masses: np.ndarray
    grid_adducts: np.ndarray
    legs_on: np.ndarray
    query_spectra: MeasuredSpectra
    query_slots: np.ndarray
    query_adducts: np.ndarray
    query_neutral_masses: np.ndarray
    true_rows: np.ndarray
    wide_rows: np.ndarray
    narrow_rows: np.ndarray

    @property
    def measured_groups(self) -> int:
        return len(self.adducts)


def _drawn(rows: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    return rows if len(rows) <= count else rows[np.sort(rng.choice(len(rows), size=count, replace=False))]


def grid_adduct_of(reader_codes: np.ndarray, grid: GridReading) -> np.ndarray:
    """Each reader adduct code's grid adduct (-1 outside the grid)."""
    found = np.full(len(reader_codes), -1, dtype=np.int64)
    for index, code in enumerate(grid.adduct_codes):
        found[np.asarray(reader_codes) == code] = index
    return found


def draw_batch(data: EndToEndTrainingData, config: EndToEndConfig, grid: GridReading, step: int) -> EndToEndBatch:
    """The batch of `step`: a function of the seed and the step number alone."""
    rng = np.random.default_rng([config.seed, step])
    queries = min(config.query_groups, len(data.query_rows))
    size = min(config.batch_size - queries, len(data.trained))
    structures = data.trained[rng.choice(len(data.trained), size=size, replace=False)]
    groups = data.groups
    starts = np.searchsorted(groups.owners, structures, side="left")
    ends = np.searchsorted(groups.owners, structures, side="right")
    chosen = starts + (rng.random(size) * (ends - starts)).astype(np.int64)
    spectra = np.full((size, config.max_group_spectra), -1, dtype=np.int64)
    for position, group in enumerate(chosen):
        own = groups.group_spectra[groups.group_offsets[group] : groups.group_offsets[group + 1]]
        count = int(rng.integers(1, min(config.max_group_spectra, len(own)) + 1))
        spectra[position, :count] = own[np.sort(rng.choice(len(own), size=count, replace=False))]
    adducts = groups.adducts[chosen]
    grid_adducts = grid_adduct_of(adducts, grid)
    true_rows = data.true_rows[structures]
    true_records = data.structures.record_rows[true_rows]
    legs_on = (
        (grid_adducts >= 0)
        & data.records.has_leg(true_records, grid_adducts)
        & (rng.random(size) >= config.legs_dropped)
    )
    # The wide softmax: the mass, then the close rivals.
    close = config.close_rivals if config.uses_close_rivals else 0
    wide = np.full((size + queries, config.mass_rivals + close), -1, dtype=np.int64)
    narrow = np.full((size, config.narrow_size), -1, dtype=np.int64)
    for position, structure in enumerate(structures):
        mass = data.mass_rows[data.mass_offsets[structure] : data.mass_offsets[structure + 1]]
        easy = _drawn(mass, config.mass_rivals, rng)
        wide[position, : len(easy)] = easy
        own_close = data.close_rows[data.close_offsets[structure] : data.close_offsets[structure + 1]]
        if close:
            hard = _drawn(own_close, close, rng)
            wide[position, config.mass_rivals : config.mass_rivals + len(hard)] = hard
        # The narrow softmax: with legs on, only structures with a generated spectrum of the group's adduct.
        if legs_on[position]:
            mass = mass[data.records.has_leg(data.structures.record_rows[mass], grid_adducts[position])]
            own_close = own_close[data.records.has_leg(data.structures.record_rows[own_close], grid_adducts[position])]
        picked_close = _drawn(own_close, config.narrow_close, rng) if config.uses_close_rivals else own_close[:0]
        picked_mass = _drawn(mass, config.narrow_size - len(picked_close), rng)
        picked = np.concatenate([picked_close, picked_mass])
        narrow[position, : len(picked)] = picked
    # The generated queries: a structure without a measured spectrum, read by its own record.
    query_positions = rng.choice(len(data.query_rows), size=queries, replace=False) if queries else np.zeros(0, int)
    query_rows = data.query_rows[query_positions]
    query_records = data.structures.record_rows[query_rows]
    # An adduct of the record: [M+H]+ four times in five when it has both.
    has_positive = data.records.has_leg(query_records, 0)
    has_negative = data.records.has_leg(query_records, 1) if len(grid.adduct_codes) > 1 else np.zeros(queries, bool)
    query_adducts = np.where(has_positive & (~has_negative | (rng.random(queries) < 0.8)), 0, 1).astype(np.int64)
    query_spectra, query_slots = generated_spectra(
        data.records, query_records, query_adducts, grid, (rng, config.query_ion_drop)
    )
    # k of the record's four settings, as a measured group's k of its spectra.
    for position in range(queries):
        own = np.flatnonzero(query_slots[position] >= 0)
        count = int(rng.integers(1, min(config.max_group_spectra, len(own)) + 1)) if len(own) else 0
        keep = own[np.sort(rng.choice(len(own), size=count, replace=False))] if count else own
        query_slots[position, np.setdiff1d(np.arange(query_slots.shape[1]), keep)] = -1
    for offset, position in enumerate(query_positions):
        mass = data.query_mass_rows[data.query_mass_offsets[position] : data.query_mass_offsets[position + 1]]
        easy = _drawn(mass, config.mass_rivals, rng)
        wide[size + offset, : len(easy)] = easy
    return EndToEndBatch(
        spectra=spectra,
        adducts=adducts,
        neutral_masses=groups.neutral_masses[chosen],
        grid_adducts=grid_adducts,
        legs_on=legs_on,
        query_spectra=query_spectra,
        query_slots=query_slots,
        query_adducts=np.asarray(grid.adduct_codes, dtype=np.int64)[query_adducts],
        query_neutral_masses=data.records.neutral_masses[query_records],
        true_rows=np.concatenate([true_rows, query_rows]),
        wide_rows=wide,
        narrow_rows=narrow,
    )
