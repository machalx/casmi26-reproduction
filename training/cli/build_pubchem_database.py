"""CASMI build pubchem database."""

import logging
import multiprocessing
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import typer
from pyarrow import csv

from src.candidates.pubchem_database import FirstOfEachKey, PubchemDatabaseConfig, structure_keys
from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.candidates.structure_table import EXACT_MASS
from src.chem.structure_admission import default_structure_admission
from src.common.log import configure_logging
from src.common.settings import AppSettings
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY

logger = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

# Text read from a file at a time, structures keyed between two writes, and structures handed to one worker process.
BLOCK_SIZE = 128 << 20
BATCH_SIZE = 1 << 20
CHUNK_SIZE = 4000


def _keys(smiles: list[str]) -> list[str]:
    return structure_keys(smiles, default_structure_admission())


def wanted_compounds(mass_file: Path, config: PubchemDatabaseConfig) -> tuple[np.ndarray, np.ndarray, int]:
    """The CIDs and monoisotopic masses of the compounds of `mass_file` (CID, formula, monoisotopic mass, exact mass,
    separated by tabs) whose formula and mass `config` wants, and the number of compounds read."""
    reader = csv.open_csv(
        mass_file,
        read_options=csv.ReadOptions(column_names=["cid", "formula", "mass", "exact_mass"], block_size=BLOCK_SIZE),
        parse_options=csv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=csv.ConvertOptions(
            column_types={"cid": pa.int32(), "formula": pa.string(), "mass": pa.float64()},
            include_columns=["cid", "formula", "mass"],
        ),
    )
    cids, masses, read = [np.zeros(0, dtype=np.int32)], [np.zeros(0)], 0
    for batch in reader:
        read += batch.num_rows
        wanted = pc.and_(
            pc.and_(
                pc.greater_equal(batch["mass"], config.lowest_mass),
                pc.less_equal(batch["mass"], config.highest_mass),
            ),
            pc.match_substring_regex(batch["formula"], config.formula_pattern),
        )
        batch = batch.filter(pc.fill_null(wanted, False))
        cids.append(batch["cid"].to_numpy())
        masses.append(batch["mass"].to_numpy())
    return np.concatenate(cids), np.concatenate(masses), read


def smiles_of(smiles_file: Path, cids: np.ndarray) -> tuple[np.ndarray, pa.Array]:
    """For the compounds `cids` that `smiles_file` (CID, SMILES, separated by a tab) has: each one's place in `cids`,
    and its SMILES."""
    if not len(cids):
        return np.zeros(0, dtype=np.int64), pa.array([], pa.large_string())
    place_of_cid = np.full(int(cids.max()) + 1, -1, dtype=np.int32)
    place_of_cid[cids] = np.arange(len(cids), dtype=np.int32)
    reader = csv.open_csv(
        smiles_file,
        read_options=csv.ReadOptions(column_names=["cid", "smiles"], block_size=BLOCK_SIZE),
        parse_options=csv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=csv.ConvertOptions(column_types={"cid": pa.int32(), "smiles": pa.string()}),
    )
    places, smiles = [np.zeros(0, dtype=np.int64)], []
    for batch in reader:
        batch_cids = batch["cid"].to_numpy()
        known = batch_cids < len(place_of_cid)
        batch_places = np.where(known, place_of_cid[np.where(known, batch_cids, 0)], -1)
        places.append(batch_places[batch_places >= 0].astype(np.int64))
        smiles.append(batch["smiles"].filter(pa.array(batch_places >= 0)))
    # More than 2 GB of text in all: the wide string type, in one piece.
    return np.concatenate(places), pa.chunked_array(smiles, pa.string()).cast(pa.large_string()).combine_chunks()


def keyed_batches(
    smiles: pa.Array,
    masses: np.ndarray,
    workers: int,
    previous: PubchemStructureRepository | None = None,
) -> Iterator[pd.DataFrame]:
    """The structures of `smiles`, sorted by `masses`, as batches of one row a structure key: key, SMILES, mass."""
    first_of_each_key = FirstOfEachKey()
    # Spawned, not forked: a fork of a process with threads can deadlock.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        for first in range(0, len(masses), BATCH_SIZE):
            batch = smiles.slice(first, BATCH_SIZE)
            batch_smiles = batch.to_pylist()
            batch_masses = masses[first : first + BATCH_SIZE]
            keys = [None] * len(batch)
            if previous is not None:
                # A key depends only on the SMILES and the admission rules. Use the new dump's order, masses and rows.
                old = previous.structures_between(float(batch_masses[0]), float(batch_masses[-1]))
                positions = pc.index_in(batch, value_set=pa.array(old[SMILES], type=batch.type))
                keys = pc.take(pa.array(old[STRUCTURE_KEY], type=pa.string()), positions).to_pylist()
            missing = [position for position, key in enumerate(keys) if key is None]
            chunks = (
                [batch_smiles[position] for position in missing[start : start + CHUNK_SIZE]]
                for start in range(0, len(missing), CHUNK_SIZE)
            )
            fresh = (key for chunk in executor.map(_keys, chunks) for key in chunk)
            for position, key in zip(missing, fresh, strict=True):
                keys[position] = key
            kept = first_of_each_key.places(keys, batch_masses)
            logger.info(
                "%d of %d compounds keyed (%d reused in batch)",
                first + len(batch),
                len(masses),
                len(batch) - len(missing),
            )
            yield pd.DataFrame(
                {
                    STRUCTURE_KEY: [keys[place] for place in kept],
                    SMILES: [batch_smiles[place] for place in kept],
                    EXACT_MASS: batch_masses[kept],
                }
            )


@app.command()
def build_pubchem_database(
    ctx: typer.Context,
    smiles_file: Annotated[
        Path,
        typer.Argument(help="PubChem's CID-SMILES.gz: a CID and its SMILES a line.", exists=True, dir_okay=False),
    ],
    mass_file: Annotated[
        Path,
        typer.Argument(
            help="PubChem's CID-Mass.gz: a CID, its formula and its monoisotopic mass a line.",
            exists=True,
            dir_okay=False,
        ),
    ],
    workers: Annotated[int, typer.Option(help="Worker processes.")] = 12,
    reuse_keys_from: Annotated[
        Path | None,
        typer.Option(
            help="Prior data directory built with the same RDKit and admission rules.", exists=True, file_okay=False
        ),
    ] = None,
) -> None:
    app_settings: AppSettings = ctx.obj
    repository = PubchemStructureRepository(app_settings.data_dir)
    previous = PubchemStructureRepository(reuse_keys_from) if reuse_keys_from is not None else None
    if previous is not None and (not previous.exists() or previous.path.resolve() == repository.path.resolve()):
        raise typer.BadParameter("--reuse-keys-from requires a separate existing PubChem structure table")
    started = time.perf_counter()
    cids, masses, read = wanted_compounds(mass_file, PubchemDatabaseConfig())
    typer.echo(
        f"Read {read} compounds from {mass_file}: {len(cids)} neutral ones of the wanted elements and masses"
    )
    places, smiles = smiles_of(smiles_file, cids)
    masses = masses[places]
    del cids, places
    order = np.argsort(masses, kind="stable")
    smiles, masses = smiles.take(pa.array(order)), masses[order]
    del order
    typer.echo(f"{len(masses)} of them have a SMILES in {smiles_file}; sorted by mass in {_seconds(started)}")

    written = repository.save_batches(keyed_batches(smiles, masses, workers, previous))
    typer.echo(f"Wrote {written} structures to {repository.path} in {_seconds(started)}")


def _seconds(started: float) -> str:
    return f"{time.perf_counter() - started:.0f} s"


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
