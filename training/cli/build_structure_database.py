"""CASMI build structure database."""

import csv
import logging
import multiprocessing
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_database import ADMITTED, DUPLICATE, external_structures
from src.chem.structure_admission import default_structure_admission
from src.common.log import configure_logging
from src.common.settings import AppSettings
from src.spectra.repository.competition_data_repository import STRUCTURE_KEY

logger = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

# SMILES handed to one worker process at a time.
CHUNK_SIZE = 20_000


def _admitted(smiles: list[str]) -> tuple[pd.DataFrame, Counter]:
    return external_structures(smiles, default_structure_admission())


@app.command()
def build_structure_database(
    ctx: typer.Context,
    source: Annotated[
        Path,
        typer.Argument(help="A CSV with one structure a row, for example COCONUT's.", exists=True, dir_okay=False),
    ],
    smiles_column: Annotated[str, typer.Option(help="The CSV column that holds the SMILES.")] = "canonical_smiles",
    workers: Annotated[int, typer.Option(help="Worker processes.")] = 8,
) -> None:
    app_settings: AppSettings = ctx.obj
    # COCONUT's metadata fields can be larger than the CSV module's default limit.
    previous_field_limit = csv.field_size_limit(sys.maxsize)
    try:
        with source.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if smiles_column not in (reader.fieldnames or []):
                raise typer.BadParameter(f"{source} has no column {smiles_column!r}; it has {reader.fieldnames}")
            smiles = [row[smiles_column] for row in reader]
    finally:
        csv.field_size_limit(previous_field_limit)
    chunks = [smiles[start : start + CHUNK_SIZE] for start in range(0, len(smiles), CHUNK_SIZE)]
    logger.info("%d structures in %s, in %d chunks", len(smiles), source, len(chunks))

    # Spawned, not forked: a fork of a process with threads can deadlock.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        results = list(executor.map(_admitted, chunks))
    counts: Counter[str] = Counter()
    for _, chunk_counts in results:
        counts.update(chunk_counts)
    structures = pd.concat([table for table, _ in results], ignore_index=True)
    # A structure admitted in two chunks is one structure.
    distinct = structures.drop_duplicates(STRUCTURE_KEY)
    counts[DUPLICATE] += len(structures) - len(distinct)
    counts[ADMITTED] = len(distinct)

    repository = StructureDatabaseRepository(app_settings.data_dir)
    repository.save(distinct)
    typer.echo(f"Read {len(smiles)} structures from {source}")
    for reason, count in counts.most_common():
        typer.echo(f"  {reason}: {count}")
    typer.echo(f"Wrote {len(distinct)} structures to {repository.path}")


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
