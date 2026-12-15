"""CASMI build documented structures."""

import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer

from src.candidates.documented_structures import documented_structure_table
from src.candidates.pubchem_database import NOT_ADMITTED, structure_keys
from src.candidates.repository.documented_structure_repository import DocumentedStructureRepository
from src.chem.mass import exact_mass
from src.chem.structure_admission import default_structure_admission
from src.common.log import configure_logging
from src.common.settings import AppSettings

logger = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

# SMILES handed to one worker process at a time.
CHUNK_SIZE = 20_000


def _keys_and_masses(smiles: list[str]) -> tuple[list[str], list[float]]:
    """Each structure's key ("" for one the structure database wouldn't admit) and its exact mass."""
    keys = structure_keys(smiles, default_structure_admission())
    masses = [
        (exact_mass(structure) or np.nan) if key != NOT_ADMITTED else np.nan
        for structure, key in zip(smiles, keys, strict=True)
    ]
    return keys, masses


@app.command()
def build_documented_structures(
    ctx: typer.Context,
    source: Annotated[
        Path, typer.Argument(help="PubChemLite's CSV, one annotated structure a row.", exists=True, dir_okay=False)
    ],
    smiles_column: Annotated[str, typer.Option(help="The CSV column that holds the SMILES.")] = "SMILES",
    articles_column: Annotated[str, typer.Option(help="The column that counts PubMed articles.")] = "PubMed_Count",
    patents_column: Annotated[str, typer.Option(help="The column that counts patents.")] = "Patent_Count",
    workers: Annotated[int, typer.Option(help="Worker processes.")] = 8,
) -> None:
    app_settings: AppSettings = ctx.obj
    rows = pd.read_csv(source, usecols=[smiles_column, articles_column, patents_column])
    rows = rows[rows[smiles_column].notna()]
    smiles = rows[smiles_column].astype(str).tolist()
    chunks = [smiles[start : start + CHUNK_SIZE] for start in range(0, len(smiles), CHUNK_SIZE)]
    logger.info("%d structures in %s, in %d chunks", len(smiles), source, len(chunks))
    # Spawned, not forked: a fork of a process with threads can deadlock.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        results = list(executor.map(_keys_and_masses, chunks))
    keys = [key for chunk_keys, _ in results for key in chunk_keys]
    masses = np.array([mass for _, chunk_masses in results for mass in chunk_masses], dtype=np.float64)
    table = documented_structure_table(
        keys,
        smiles,
        masses,
        rows[articles_column].fillna(0).to_numpy(),
        rows[patents_column].fillna(0).to_numpy(),
    )
    repository = DocumentedStructureRepository(app_settings.data_dir)
    repository.save(table)
    not_admitted = sum(key == NOT_ADMITTED for key in keys)
    typer.echo(f"Read {len(smiles)} structures from {source}")
    typer.echo(f"  not admitted: {not_admitted}")
    typer.echo(f"  rows of a key already kept: {len(smiles) - not_admitted - len(table)}")
    typer.echo(f"Wrote {len(table)} structures to {repository.path()} ({repository.content_hash()[:16]})")


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
