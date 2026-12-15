"""CASMI fingerprint synthetic."""

import json
import multiprocessing
import time
from pathlib import Path
from typing import Annotated

import numpy as np
import pyarrow as pa
import typer
from rdkit import rdBase

from src.candidates.derivative_fragments import MASS_UNIT, sparse_fragments
from src.candidates.derivative_fragments import UNREADABLE as FRAGMENTS_UNREADABLE
from src.candidates.derivative_table import DERIVATIVE_ROW, FORMULA, IN_PUBCHEM, MOVES, identity_columns
from src.candidates.repository.derivative_fragments_repository import DerivativeFragmentsRepository
from src.candidates.repository.derivative_table_repository import DerivativeTableRepository
from src.candidates.structure_table import EXACT_MASS
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.content_hash import file_sha256
from src.common.settings import AppSettings
from src.evaluation.datamodels import TuningExamConfig
from src.evaluation.tuning_exam import TuningExamSplitter
from src.fingerprint.datamodels import FingerprintNetworkConfig, FingerprintTrainingConfig
from src.fingerprint.synthetic_pairs import SyntheticPairs
from src.fingerprint.trainer import structures_of_roles
from src.pipeline.submission.privacy_check import relative_source_path
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY, CompetitionDataRepository

# The round trip's two scores, named after the network as the readings name a network's others.


def _seconds(started: float) -> str:
    return f"{time.perf_counter() - started:.0f} s"


# read with numpy alone and never as a pickle. Untrusted data: nothing in its folder is run or imported.
DERIVATIVE_MASSES = "vt_mass.npy"
DERIVATIVE_OFFSETS = "vt_off.npy"
DERIVATIVE_SMILES = "vt_smiles.npy"
DERIVATIVE_PUBCHEM = "vt_pc.npy"
DERIVATIVE_MOVES = "vt_tfmask.npy"
DERIVATIVE_MOVE_NAMES = "vt_tf_names.json"
# Structures a process reads at a time (key and skeleton, or connectivity key).


# Rows a worker fingerprints at a time, and the table a forked worker reads them from (set before the pool forks).
BITS_AT_A_TIME = 5_000
# Rows a worker cuts into fragments at a time: about 6 ms a row, so about 3 s a task.
FRAGMENTS_AT_A_TIME = 500
_BITS_TABLE: dict = {}

LOCAL_LEAK_WARNING = (
    "The public table was made from a pool that holds every training structure as a parent, the tuning and validation "
    "structures included, and it removed its own parents: a search of it on a local cell can return products of a "
    "held answer's relatives and miss those of a parent the split permits, so a local reading through it is "
    "flattered. For a Kaggle-time index, where nothing is held out."
)


def derivative_table(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The table's name (`data/external/derivative_table/NAME/`).")],
    derivatives: Annotated[
        Path,
        typer.Option(
            help="The folder of the derivative table's arrays (vt_mass, vt_off, vt_smiles, vt_pc, vt_tfmask)."
        ),
    ],
    shard_rows: Annotated[int, typer.Option(min=1, help="Rows a part holds.")] = 1_000_000,
    rows: Annotated[int | None, typer.Option(min=1, help="Only the first this many rows: a check.")] = None,
    workers: Annotated[int, typer.Option(min=1, help="Processes.")] = 8,
) -> None:
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    repository = DerivativeTableRepository(app_settings.data_dir)
    if repository.has_manifest(name):
        raise typer.BadParameter(f"the derivative table {name!r} is finished: a table is written once")
    masses, offsets, smiles_bytes, in_pubchem = _derivative_arrays(derivatives)
    moves = np.load(derivatives / DERIVATIVE_MOVES, mmap_mode="r", allow_pickle=False)
    if len(moves) != len(masses):
        raise typer.BadParameter(f"{derivatives}: the moves do not fit the masses")
    move_names = json.loads((derivatives / DERIVATIVE_MOVE_NAMES).read_text())
    total = min(len(masses), rows) if rows is not None else len(masses)
    firsts = range(0, total, shard_rows)
    parts = [(number, first, min(first + shard_rows, total)) for number, first in enumerate(firsts)]
    waiting = [part for part in parts if not repository.has_part(name, part[0])]
    typer.echo(
        f"{total} of {len(masses)} rows of {derivatives} in {len(parts)} parts, {len(parts) - len(waiting)} written "
        f"before; RDKit {rdBase.rdkitVersion}, {workers} processes"
    )
    _BITS_TABLE.update(offsets=offsets, smiles=smiles_bytes)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for number, first, end in waiting:
            chunks = [(start, min(start + BITS_AT_A_TIME, end)) for start in range(first, end, BITS_AT_A_TIME)]
            found = pool.map(_identities_of_rows, chunks, chunksize=1)
            smiles = [text for part in found for text in part[0]]
            keys = [key for part in found for key in part[1]]
            formulas = [formula for part in found for formula in part[2]]
            table = pa.table(
                {
                    DERIVATIVE_ROW: pa.array(np.arange(first, end, dtype=np.int64)),
                    STRUCTURE_KEY: pa.array(keys, type=pa.string()),
                    SMILES: pa.array(smiles, type=pa.string()),
                    EXACT_MASS: pa.array(np.asarray(masses[first:end], dtype=np.float64)),
                    FORMULA: pa.array(formulas, type=pa.string()),
                    IN_PUBCHEM: pa.array(np.asarray(in_pubchem[first:end], dtype=bool)),
                    MOVES: pa.array(np.asarray(moves[first:end], dtype=np.uint64)),
                }
            )
            repository.save_part(name, number, table)
            typer.echo(
                f"part {number + 1} of {len(parts)}: rows {first} to {end - 1}, "
                f"{sum(1 for key in keys if not key)} unreadable ({_seconds(started)})"
            )
    described, unreadable = [], 0
    for number, first, end in parts:
        part = repository.load_part(name, number, [DERIVATIVE_ROW, STRUCTURE_KEY])
        if len(part) != end - first or int(part[DERIVATIVE_ROW].iloc[0]) != first:
            raise typer.BadParameter(f"part {number} of {name} holds other rows: written with another --shard-rows")
        unreadable += int(part[STRUCTURE_KEY].eq("").sum())
        described.append(
            {
                "number": number,
                "first_row": first,
                "rows": end - first,
                "sha256": file_sha256(repository.part_path(name, number)),
            }
        )
    manifest = {
        "name": name,
        "source": relative_source_path(derivatives, app_settings.data_dir),
        "source_files": {
            file: {"bytes": (derivatives / file).stat().st_size, "sha256": file_sha256(derivatives / file)}
            for file in (
                DERIVATIVE_OFFSETS,
                DERIVATIVE_SMILES,
                DERIVATIVE_MASSES,
                DERIVATIVE_PUBCHEM,
                DERIVATIVE_MOVES,
            )
        },
        "table_rows": len(masses),
        "rows": total,
        "columns": [DERIVATIVE_ROW, STRUCTURE_KEY, SMILES, EXACT_MASS, FORMULA, IN_PUBCHEM, MOVES],
        "move_names": move_names,
        "structure_key": "the InChIKey's first 14 characters of the SMILES as written, not the scorer's key",
        "rdkit": rdBase.rdkitVersion,
        "shard_rows": shard_rows,
        "unreadable": unreadable,
        "parts": described,
        "warning": LOCAL_LEAK_WARNING,
    }
    path = repository.save_manifest(name, manifest)
    typer.echo(f"{total} rows, {unreadable} unreadable: {path} ({_seconds(started)})")


def derivative_fragments(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The fragments' name (`data/external/derivative_fragments/NAME/`).")],
    derivatives: Annotated[
        Path,
        typer.Option(help="The folder of the derivative table's arrays (vt_mass.npy, vt_off.npy, vt_smiles.npy)."),
    ],
    max_bonds: Annotated[int, typer.Option(min=1, max=2, help="The most bonds broken to cut a fragment out.")] = 2,
    shard_rows: Annotated[int, typer.Option(min=1, help="Rows a part holds.")] = 1_000_000,
    rows: Annotated[int | None, typer.Option(min=1, help="Only the first this many rows: a check.")] = None,
    workers: Annotated[int, typer.Option(min=1, help="Processes.")] = 8,
    warning: Annotated[
        str,
        typer.Option(help="The manifest's warning: empty for the public table's, `pubchem` or `union`, or a text."),
    ] = "",
) -> None:
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    repository = DerivativeFragmentsRepository(app_settings.data_dir)
    if repository.has_manifest(name):
        raise typer.BadParameter(f"the derivative fragments {name!r} are finished: they are written once")
    masses, offsets, smiles_bytes, _ = _derivative_arrays(derivatives)
    total = min(len(masses), rows) if rows is not None else len(masses)
    firsts = range(0, total, shard_rows)
    parts = [(number, first, min(first + shard_rows, total)) for number, first in enumerate(firsts)]
    waiting = [part for part in parts if not repository.has_part(name, part[0])]
    typer.echo(
        f"{total} of {len(masses)} rows of {derivatives} in {len(parts)} parts, {len(parts) - len(waiting)} written "
        f"before; up to {max_bonds} bonds broken, RDKit {rdBase.rdkitVersion}, {workers} processes"
    )
    _BITS_TABLE.update(offsets=offsets, smiles=smiles_bytes, max_bonds=max_bonds)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for number, first, end in waiting:
            chunks = [
                (start, min(start + FRAGMENTS_AT_A_TIME, end)) for start in range(first, end, FRAGMENTS_AT_A_TIME)
            ]
            found = pool.map(_fragments_of_rows, chunks, chunksize=1)
            counts = np.concatenate([part[0] for part in found])
            fragment_masses = np.concatenate([part[2] for part in found])
            fragment_costs = np.concatenate([part[3] for part in found])
            part_offsets = np.zeros(len(counts) + 1, dtype=np.int64)
            np.cumsum(np.maximum(counts, 0), out=part_offsets[1:])
            repository.save_part(name, number, first, counts, part_offsets, fragment_masses, fragment_costs)
            readable = max(int((counts >= 0).sum()), 1)
            typer.echo(
                f"part {number + 1} of {len(parts)}: rows {first} to {end - 1}, "
                f"{int((counts == FRAGMENTS_UNREADABLE).sum())} unreadable, {len(fragment_masses) / readable:.1f} "
                f"fragment masses a row ({_seconds(started)})"
            )
    described, unreadable, fragment_count = [], 0, 0
    for number, first, end in parts:
        part = repository.load_part(name, number)
        if int(part["first_row"][0]) != first or len(part["counts"]) != end - first:
            raise typer.BadParameter(f"part {number} of {name} holds other rows: written with another --shard-rows")
        unreadable += int((part["counts"] == FRAGMENTS_UNREADABLE).sum())
        fragment_count += len(part["masses"])
        described.append(
            {
                "number": number,
                "first_row": first,
                "rows": end - first,
                "sha256": file_sha256(repository.part_path(name, number)),
            }
        )
    manifest = {
        "name": name,
        "source": relative_source_path(derivatives, app_settings.data_dir),
        "source_files": {
            file: {"bytes": (derivatives / file).stat().st_size, "sha256": file_sha256(derivatives / file)}
            for file in (DERIVATIVE_OFFSETS, DERIVATIVE_SMILES)
        },
        "table_rows": len(masses),
        "rows": total,
        "max_bonds": max_bonds,
        "mass_unit_da": MASS_UNIT,
        "whole_structure": "left out (0 bonds): it is the row's own mass",
        "rdkit": rdBase.rdkitVersion,
        "shard_rows": shard_rows,
        "unreadable": unreadable,
        "fragment_masses": fragment_count,
        "parts": described,
        "warning": _manifest_warning(warning),
    }
    path = repository.save_manifest(name, manifest)
    typer.echo(
        f"{total} rows, {unreadable} unreadable, {fragment_count / max(total - unreadable, 1):.1f} fragment masses a "
        f"row: {path} ({_seconds(started)})"
    )


# A structure table written as the derivative table's arrays (`structure-arrays`), so `derivative-bits` and
# `derivative-fragments` read it unchanged: its keys and a manifest beside them.
STRUCTURE_KEYS = "vt_keys.npy"
ARRAYS_MANIFEST = "arrays.json"
# The warning PubChem's bits and fragments carry (`--warning`), in place of the public table's.
PUBCHEM_WARNING = (
    "PubChem's structures, every held structure among them: a local reading through them must leave out what the "
    "split leaves out of PubChem (spec 0015: a class 3 split's true structures), as `PubchemStructureRepository` does "
    "when it reads a window."
)


def structure_arrays(
    table: Annotated[Path, typer.Argument(help="A structure table sorted by mass (`pubchem_structures.parquet`).")],
    out: Annotated[Path, typer.Argument(help="The folder the arrays are written to.")],
    smiles_column: Annotated[str, typer.Option(help="The SMILES column.")] = "normalized_smiles",
    mass_column: Annotated[str, typer.Option(help="The exact mass column, ascending.")] = "exact_mass",
    key_column: Annotated[str, typer.Option(help="The structure key column (14 characters).")] = "inchikey14",
) -> None:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if (out / ARRAYS_MANIFEST).exists():
        raise typer.BadParameter(f"{out} holds finished arrays: they are written once")
    parquet = pq.ParquetFile(table)
    rows = parquet.metadata.num_rows
    total_bytes, last_mass = 0, -np.inf
    for group in range(parquet.num_row_groups):
        found = parquet.read_row_group(group, columns=[smiles_column, mass_column])
        smiles, masses = found.column(smiles_column), found.column(mass_column).to_numpy()
        if smiles.null_count or np.isnan(masses).any():
            raise typer.BadParameter(f"{table}: row group {group} holds a null")
        if not pc.all(pc.string_is_ascii(smiles)).as_py():
            raise typer.BadParameter(f"{table}: row group {group} holds a SMILES that is not ASCII")
        if masses[0] < last_mass or not bool(np.all(np.diff(masses) >= 0)):
            raise typer.BadParameter(f"{table}: the masses are not ascending (row group {group})")
        last_mass = float(masses[-1])
        total_bytes += int(pc.sum(pc.binary_length(smiles)).as_py() or 0)
    out.mkdir(parents=True, exist_ok=True)
    mass_out = np.lib.format.open_memmap(out / DERIVATIVE_MASSES, mode="w+", dtype=np.float64, shape=(rows,))
    offset_out = np.lib.format.open_memmap(out / DERIVATIVE_OFFSETS, mode="w+", dtype=np.uint64, shape=(rows + 1,))
    smiles_out = np.lib.format.open_memmap(out / DERIVATIVE_SMILES, mode="w+", dtype=np.uint8, shape=(total_bytes,))
    key_out = np.lib.format.open_memmap(out / STRUCTURE_KEYS, mode="w+", dtype="S14", shape=(rows,))
    row, written = 0, 0
    offset_out[0] = 0
    for group in range(parquet.num_row_groups):
        found = parquet.read_row_group(group, columns=[smiles_column, mass_column, key_column])
        count = found.num_rows
        mass_out[row : row + count] = found.column(mass_column).to_numpy()
        key_out[row : row + count] = np.asarray(found.column(key_column).to_pylist(), dtype="S14")
        for chunk in found.column(smiles_column).cast(pa.large_string()).chunks:
            chunk_offsets = np.frombuffer(chunk.buffers()[1], dtype=np.int64)[
                chunk.offset : chunk.offset + len(chunk) + 1
            ]
            data = np.frombuffer(chunk.buffers()[2], dtype=np.uint8)[chunk_offsets[0] : chunk_offsets[-1]]
            smiles_out[written : written + len(data)] = data
            offset_out[row + 1 : row + 1 + len(chunk)] = written + (chunk_offsets[1:] - chunk_offsets[0])
            written += len(data)
            row += len(chunk)
    if row != rows or written != total_bytes:
        raise typer.BadParameter(f"{table}: read {row} rows and {written} bytes, expected {rows} and {total_bytes}")
    for array in (mass_out, offset_out, smiles_out, key_out):
        array.flush()
    np.save(out / DERIVATIVE_PUBCHEM, np.ones(rows, dtype=np.uint8), allow_pickle=False)
    manifest = {
        "source": relative_source_path(table),
        "source_sha256": file_sha256(table),
        "columns": {"smiles": smiles_column, "mass": mass_column, "key": key_column},
        "rows": rows,
        "smiles_bytes": total_bytes,
        "masses": [float(mass_out[0]), float(mass_out[-1])] if rows else [],
    }
    (out / ARRAYS_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    typer.echo(f"{rows} rows, {total_bytes} bytes of SMILES, masses {manifest['masses']}: {out}")


# The warning the union's bits and fragments carry (`--warning union`).
UNION_WARNING = (
    "Every structure table of the project together, the training file's structures and every held structure among "
    "them: a local reading through them must leave out what its split holds out (validation and tuning structures, "
    "their tautomer twins, and a class 3 split's true structures in every database)."
)
# The union's columns, in a structure table's form.


def _manifest_warning(warning: str) -> str:
    """The warning a manifest carries: the public table's for "", PubChem's for "pubchem", else the text given."""
    if warning == "pubchem":
        return PUBCHEM_WARNING
    if warning == "union":
        return UNION_WARNING
    return warning or LOCAL_LEAK_WARNING


def _fragments_of_rows(bounds: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The sparse fragments of the table's rows from `bounds[0]` to `bounds[1]`, made in a forked worker."""
    return sparse_fragments(_smiles_of_rows(bounds), _BITS_TABLE["max_bonds"])


def _identities_of_rows(bounds: tuple[int, int]) -> tuple[list[str], list[str], list[str]]:
    """The SMILES, structure keys and formulas of the table's rows from `bounds[0]` to `bounds[1]`, in a forked
    worker."""
    smiles = _smiles_of_rows(bounds)
    keys, formulas = identity_columns(smiles)
    return smiles, keys, formulas


def _smiles_of_rows(bounds: tuple[int, int]) -> list[str]:
    """The SMILES of the table's rows from `bounds[0]` to `bounds[1]`, read in a forked worker."""
    start, end = bounds
    offsets = np.asarray(_BITS_TABLE["offsets"][start : end + 1], dtype=np.int64)
    block = bytes(_BITS_TABLE["smiles"][offsets[0] : offsets[-1]])
    relative = offsets - offsets[0]
    return [block[relative[row] : relative[row + 1]].decode("ascii") for row in range(end - start)]


def _derivative_arrays(derivatives: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The derivative table's masses (float64, sorted), SMILES offsets (uint64, one more), SMILES bytes (uint8) and
    PubChem flags (uint8), memory-mapped and never read as a pickle. Refused when they do not fit together."""
    masses = np.load(derivatives / DERIVATIVE_MASSES, mmap_mode="r", allow_pickle=False)
    offsets = np.load(derivatives / DERIVATIVE_OFFSETS, mmap_mode="r", allow_pickle=False)
    smiles_bytes = np.load(derivatives / DERIVATIVE_SMILES, mmap_mode="r", allow_pickle=False)
    in_pubchem = np.load(derivatives / DERIVATIVE_PUBCHEM, mmap_mode="r", allow_pickle=False)
    if masses.dtype != np.float64 or smiles_bytes.dtype != np.uint8 or offsets.dtype.kind not in "ui":
        raise typer.BadParameter(f"{derivatives}: the arrays are not of the derivative table's types")
    if len(offsets) != len(masses) + 1 or len(in_pubchem) != len(masses) or int(offsets[-1]) > len(smiles_bytes):
        raise typer.BadParameter(f"{derivatives}: the arrays' lengths do not fit together")
    if not bool(np.all(np.diff(masses) >= 0)):
        raise typer.BadParameter(f"{derivatives}: the masses are not sorted")
    return masses, offsets, smiles_bytes, in_pubchem


# Processes that make the forbidden structures' one-move products.


def _forbidden_structures(
    data_repository: CompetitionDataRepository, training_structures, split
) -> tuple[set[str], list[str]]:
    """The structure keys no pair may hold: the validation structures, the network's tuning structures and the tuning
    exam's (the sample left out their tautomers too, by connectivity key); and their SMILES with the validation
    solutions', whose one-move products are left out."""
    adducts = data_repository.read_training_adducts()
    library_rows = np.asarray(sorted(split.library_rows), dtype=np.int64)
    rows = library_rows[np.isin(adducts[library_rows], list(FingerprintNetworkConfig().adducts))]
    spectrum_keys = training_structures[STRUCTURE_KEY].to_numpy()[rows].astype(str)
    _, tuning = structures_of_roles(spectrum_keys, FingerprintTrainingConfig())
    exam = TuningExamSplitter(ConnectivityKeyer(), TuningExamConfig()).tuning_structure_keys(
        training_structures, adducts, split.library_rows
    )
    keys = set(split.true_structure_keys.values()) | tuning | {str(key) for key in exam}
    smiles_of = dict(
        zip(training_structures[STRUCTURE_KEY].astype(str), training_structures[SMILES].astype(str), strict=True)
    )
    smiles = sorted({smiles_of[key] for key in keys if key in smiles_of} | set(split.solution.values()))
    return keys, smiles


def _joined_pairs(parts: list[tuple], adducts: tuple[str, ...], weights: np.ndarray) -> SyntheticPairs:
    """The shards' kept pairs as one set, the bit starts moved past the shards before."""
    keys, mzs, roots, precursors, starts, bits = zip(*parts, strict=True)
    moved, offset = [np.zeros(1, dtype=np.int64)], 0
    for found in starts:
        moved.append(found[1:] + offset)
        offset += int(found[-1])
    return SyntheticPairs(
        keys=np.concatenate(keys),
        mzs=np.concatenate(mzs),
        roots=np.concatenate(roots),
        precursor_mzs=np.concatenate(precursors),
        bit_starts=np.concatenate(moved),
        bit_indices=np.concatenate(bits).astype(np.int16),
        adducts=tuple(adducts),
        condition_weights=weights,
    )
