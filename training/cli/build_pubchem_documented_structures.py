"""CASMI build pubchem documented structures."""

import json
import logging
import resource
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer
from pyarrow import csv
from pydantic import ValidationError

from src.candidates.datamodels import ChannelPriorConfig, ChannelPriorSources
from src.candidates.documented_structures import (
    ARTICLES,
    DOCUMENTATION,
    LIBRARY_DEPOSITED,
    LOTUS_REFERENCES,
    SUBSTANCES,
    SYNONYMS,
    channel_priors,
    natural_column,
)
from src.candidates.pubchem_documentation import (
    BLOCK_DTYPE,
    NO_PLACE,
    add_compound_counts,
    counts_by_compound,
    counts_of_keys,
    fixed_blocks,
    flag_compounds,
    lotus_reference_counts,
    places_of_keys,
    sorted_structure_keys,
    structure_places,
    substance_documentation,
    sums_by_block,
)
from src.candidates.repository.documented_structure_repository import (
    CHANNEL_TABLE,
    PUBCHEM_TABLE,
    DocumentedStructureRepository,
)
from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.candidates.repository.public_structure_repository import PublicStructureRepository
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_table import EXACT_MASS
from src.common.log import configure_logging
from src.common.settings import AppSettings
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY

logger = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

# Text read from a file at a time, by one thread. A line of CID-InChI-Key.gz holds an InChI, which can be very long.
# Several threads would each hold blocks ahead: the channel's build was killed at 8 GB reading CID-InChI-Key.gz with
# 16 threads and blocks of 256 MB, and one thread reads as fast, since the gzip stream is read by one anyway.
BLOCK_SIZE = 64 << 20
# A substance record of this type is the compound itself; the other types are its components and neutral forms.
SAME_COMPOUND = 1
STRUCTURE_BATCH = 1 << 20
# A character no line of SID-Map.gz holds: the file is read a whole line a value, its columns vary from three to four.
WHOLE_LINE = "\x1f"
# The prior's histogram in the table's description: bins of a half up to 40.
PRIOR_BINS = np.arange(0.0, 40.5, 0.5)

PUBCHEM_SOURCE = {
    "url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/",
    "licence": "public domain (NCBI's data policy); some depositors' records carry their own terms, "
    "https://pubchem.ncbi.nlm.nih.gov/docs/downloads",
}
LOTUS_SOURCE = {
    "release": "LOTUS frozen dataset union Wikidata, export 260413 (2026-04-13)",
    "url": "https://zenodo.org/records/19360665",
    "licence": "CC BY 4.0 (the Zenodo record); LOTUS's Wikidata statements are CC0",
    "citation": "Rutz A., Sorokina M., Galgonek J. et al., The LOTUS initiative for open knowledge management in "
    "natural products research, eLife 11:e70780 (2022), doi:10.7554/eLife.70780",
}
COCONUT_SOURCE = {
    "release": "COCONUT 2.0, complete database of 2024-10-04 (coconut-10-2024.csv), as the structure database",
    "url": "https://zenodo.org/records/13897048",
    "licence": "CC BY 4.0 (the Zenodo record); COCONUT's site says CC0",
    "citation": "Chandrasekhar V. et al., COCONUT 2.0, Nucleic Acids Research 2025, doi:10.1093/nar/gkae1063",
}


def _compound_batches(path: Path, wanted_type: int | None) -> Iterator[np.ndarray]:
    """The compound ids of the rows of `path` (CID, another id, a type, separated by tabs), a batch at a time; only
    the rows of `wanted_type` when one is given."""
    reader = csv.open_csv(
        path,
        read_options=csv.ReadOptions(
            column_names=["cid", "other", "type"], block_size=BLOCK_SIZE, use_threads=False
        ),
        parse_options=csv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=csv.ConvertOptions(
            column_types={"cid": pa.int64(), "type": pa.int8()}, include_columns=["cid", "type"]
        ),
    )
    for batch in reader:
        compounds = batch["cid"].to_numpy()
        yield compounds if wanted_type is None else compounds[batch["type"].to_numpy() == wanted_type]


def _compound_blocks(path: Path) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The compounds of `path` (CID, InChI, InChIKey, separated by tabs) and the first blocks of their InChIKeys, a
    batch at a time."""
    reader = csv.open_csv(
        path,
        read_options=csv.ReadOptions(
            column_names=["cid", "inchi", "key"], block_size=BLOCK_SIZE, use_threads=False
        ),
        parse_options=csv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=csv.ConvertOptions(
            column_types={"cid": pa.int32(), "key": pa.string()}, include_columns=["cid", "key"]
        ),
    )
    for batch in reader:
        yield batch["cid"].to_numpy().copy(), fixed_blocks(batch["key"])


def _first_blocks(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Each compound of `path` (CID, InChI, InChIKey, separated by tabs) and the first block of its InChIKey."""
    compounds, blocks = [], []
    for batch_compounds, batch_blocks in _compound_blocks(path):
        compounds.append(batch_compounds)
        blocks.append(batch_blocks)
    all_compounds = np.concatenate(compounds)
    del compounds
    all_blocks = np.concatenate(blocks)
    return all_compounds, all_blocks


def _synonym_compounds(path: Path) -> Iterator[np.ndarray]:
    """The compound id of each line of `path` (CID, a tab, one of its names), a batch at a time. A line whose name
    holds a tab is counted too."""
    stray: list[int] = []

    def compound_of(row: csv.InvalidRow) -> str:
        head = row.text.split("\t", 1)[0]
        if head.isdigit():
            stray.append(int(head))
        return "skip"

    reader = csv.open_csv(
        path,
        read_options=csv.ReadOptions(column_names=["cid", "name"], block_size=BLOCK_SIZE, use_threads=False),
        parse_options=csv.ParseOptions(delimiter="\t", quote_char=False, invalid_row_handler=compound_of),
        convert_options=csv.ConvertOptions(column_types={"cid": pa.int64()}, include_columns=["cid"]),
    )
    for batch in reader:
        yield batch["cid"].to_numpy().copy()
    logger.info("%d synonym lines with a tab in the name", len(stray))
    yield np.asarray(stray, dtype=np.int64)


def _deposits_of(lines: list[str], depositors: frozenset[str]) -> np.ndarray:
    """The standardised compound of each of `lines` of SID-Map (SID, source, registry id, and the CID when there is
    one) that one of `depositors` deposited."""
    compounds = []
    for line in lines:
        fields = line.split("\t")
        if len(fields) > 3 and fields[1] in depositors and fields[3].strip().isdigit():
            compounds.append(int(fields[3]))
    return np.asarray(compounds, dtype=np.int64)


def _deposited_compounds(path: Path, depositors: tuple[str, ...]) -> Iterator[np.ndarray]:
    """The compounds `depositors` deposited, from SID-Map (a line a substance record), a batch at a time. Only the
    lines that name one of them are split in Python: a few million of SID-Map's 400 million."""
    wanted = frozenset(depositors)
    marks = [f"\t{depositor}\t" for depositor in depositors]
    stray: list[str] = []

    def kept_line(row: csv.InvalidRow) -> str:
        stray.append(row.text)
        return "skip"

    reader = csv.open_csv(
        path,
        read_options=csv.ReadOptions(column_names=["line"], block_size=BLOCK_SIZE, use_threads=False),
        parse_options=csv.ParseOptions(delimiter=WHOLE_LINE, quote_char=False, invalid_row_handler=kept_line),
        # Bytes, not text: a registry id of another depositor may not be UTF-8.
        convert_options=csv.ConvertOptions(column_types={"line": pa.binary()}),
    )
    for batch in reader:
        lines = batch["line"]
        named = pc.match_substring(lines, marks[0])
        for mark in marks[1:]:
            named = pc.or_(named, pc.match_substring(lines, mark))
        yield _deposits_of([line.decode(errors="replace") for line in pc.filter(lines, named).to_pylist()], wanted)
    yield _deposits_of(stray, wanted)


def _input_file(path: Path) -> dict:
    """A source file's name, size, date and the MD5 PubChem published beside it, for the table's description."""
    described = {
        "file": path.name,
        "bytes": path.stat().st_size,
        "fetched": datetime.fromtimestamp(path.stat().st_mtime, UTC).date().isoformat(),
    }
    checksum = path.with_name(path.name + ".md5")
    if checksum.exists():
        described["md5"] = checksum.read_text().split()[0]
    return described


def _natural_table_keys(data_dir: Path, table: str) -> tuple[np.ndarray, dict]:
    """The structure keys of a natural-product table, and its source as the table's description names it."""
    if table == "coconut":
        database = StructureDatabaseRepository(data_dir)
        return database.load()[STRUCTURE_KEY].to_numpy(), {**COCONUT_SOURCE, "sha256": database.content_hash()}
    public = PublicStructureRepository(data_dir, table)
    described = public.description()
    source = {field: described.get(field) for field in ("release", "url", "licence", "citation", "sha256")}
    return public.load()[STRUCTURE_KEY].to_numpy(), source


def _structures_with(values: np.ndarray) -> int:
    return int(np.count_nonzero(values))


def _build_channel_table(
    data_dir: Path,
    pubchem: PubchemStructureRepository,
    inchi_keys: Path,
    substances: Path,
    articles: Path,
    synonyms: Path,
    sid_map: Path,
    lotus: Path,
    sources: ChannelPriorSources,
) -> None:
    """Count the six terms for every structure of PubChem's table and write those with any as `pubchem-channel`."""
    started = time.monotonic()
    row_count = pubchem.structure_count()
    sorted_keys = sorted_structure_keys(
        (batch.column(0) for batch in pubchem.batches([STRUCTURE_KEY], STRUCTURE_BATCH)), row_count
    )
    structure_count = len(sorted_keys)
    logger.info(
        "%d structure keys of %d rows, sorted (%.0f s)", structure_count, row_count, time.monotonic() - started
    )
    places = structure_places(sorted_keys, _compound_blocks(inchi_keys))
    placed = _structures_with(places != NO_PLACE)
    logger.info("%d compounds placed at a structure (%.0f s)", placed, time.monotonic() - started)

    terms: dict[str, np.ndarray] = {
        SUBSTANCES: np.zeros(structure_count, dtype=np.int32),
        ARTICLES: np.zeros(structure_count, dtype=np.int32),
        SYNONYMS: np.zeros(structure_count, dtype=np.int32),
        LOTUS_REFERENCES: np.zeros(structure_count, dtype=np.int32),
        LIBRARY_DEPOSITED: np.zeros(structure_count, dtype=bool),
    }
    rows_read = {}
    for column, batches in (
        (SUBSTANCES, _compound_batches(substances, SAME_COMPOUND)),
        (ARTICLES, _compound_batches(articles, None)),
        (SYNONYMS, _synonym_compounds(synonyms)),
    ):
        rows_read[column] = 0
        for compounds in batches:
            rows_read[column] += len(compounds)
            add_compound_counts(terms[column], places, compounds)
        logger.info("%d rows of %s counted (%.0f s)", rows_read[column], column, time.monotonic() - started)
    deposits = 0
    for compounds in _deposited_compounds(sid_map, sources.depositors):
        deposits += len(compounds)
        flag_compounds(terms[LIBRARY_DEPOSITED], places, compounds)
    logger.info(
        "%d deposits of %s read (%.0f s)", deposits, ", ".join(sources.depositors), time.monotonic() - started
    )
    del places

    lotus_rows = pd.read_csv(
        lotus, usecols=["structure_inchikey", "reference_wikidata", "reference_doi"], dtype=str
    )
    references = lotus_rows["reference_wikidata"].fillna(lotus_rows["reference_doi"])
    lotus_blocks, lotus_counts = lotus_reference_counts(
        lotus_rows["structure_inchikey"][references.notna()].tolist(), references[references.notna()].tolist()
    )
    lotus_places = places_of_keys(sorted_keys, lotus_blocks)
    terms[LOTUS_REFERENCES][lotus_places[lotus_places != NO_PLACE]] = lotus_counts[lotus_places != NO_PLACE]
    natural_sources, natural_report = {}, {}
    for table in sources.natural_tables:
        keys, natural_sources[table] = _natural_table_keys(data_dir, table)
        flags = np.zeros(structure_count, dtype=bool)
        table_places = places_of_keys(sorted_keys, np.asarray(keys, dtype=BLOCK_DTYPE))
        flags[table_places[table_places != NO_PLACE]] = True
        terms[natural_column(table)] = flags
        natural_report[table] = {
            "structures of the table": len(keys),
            "structures flagged": _structures_with(flags),
        }
    recorded = np.zeros(structure_count, dtype=bool)
    for values in terms.values():
        recorded |= values != 0
    logger.info("%d structures with a term (%.0f s)", _structures_with(recorded), time.monotonic() - started)

    def counted(column: str, read: int) -> dict:
        return {
            "rows read": read,
            "summed over the table's structures": int(terms[column].sum(dtype=np.int64)),
            "structures with any": _structures_with(terms[column]),
        }

    report = {
        "rows of PubChem's table": row_count,
        "structures of PubChem's table": structure_count,
        "compounds placed at a structure": placed,
        "structures with a term": _structures_with(recorded),
        "substance records (CID-SID, type 1)": counted(SUBSTANCES, rows_read[SUBSTANCES]),
        "articles (CID-PMID)": counted(ARTICLES, rows_read[ARTICLES]),
        "synonyms (CID-Synonym-filtered)": counted(SYNONYMS, rows_read[SYNONYMS]),
        "spectral library deposits (SID-Map)": {
            "rows read of the depositors with a compound": deposits,
            "structures with any": _structures_with(terms[LIBRARY_DEPOSITED]),
        },
        "LOTUS references (frozen metadata)": {
            "rows read": len(lotus_rows),
            "rows with a reference": int(references.notna().sum()),
            "first blocks": len(lotus_blocks),
            "references a first block, summed": int(lotus_counts.sum(dtype=np.int64)),
            "summed over the table's structures": int(terms[LOTUS_REFERENCES].sum(dtype=np.int64)),
            "structures with any": _structures_with(terms[LOTUS_REFERENCES]),
        },
        "natural-product tables": natural_report,
    }
    # The prior of every structure with a term, by the default weights (NPAtlas left out, question 25).
    histogram = np.zeros(len(PRIOR_BINS) - 1, dtype=np.int64)
    recorded_places = np.flatnonzero(recorded)
    for first in range(0, len(recorded_places), STRUCTURE_BATCH * 8):
        chosen = recorded_places[first : first + STRUCTURE_BATCH * 8]
        priors = channel_priors({column: values[chosen] for column, values in terms.items()}, ChannelPriorConfig())
        histogram += np.histogram(np.minimum(priors, PRIOR_BINS[-1] - 1e-9), bins=PRIOR_BINS)[0]
    del recorded_places
    report["prior by the default weights"] = {
        "bins": PRIOR_BINS.tolist(),
        "structures": histogram.tolist(),
        "structures of 5 or more": int(histogram[PRIOR_BINS[:-1] >= 5].sum()),
    }

    def written_batches() -> Iterator[pa.Table]:
        for batch in pubchem.batches([STRUCTURE_KEY, EXACT_MASS], STRUCTURE_BATCH):
            batch_places = places_of_keys(sorted_keys, fixed_blocks(batch.column(0)))
            kept = np.flatnonzero(recorded[batch_places])
            kept_terms = {column: values[batch_places[kept]] for column, values in terms.items()}
            columns = {
                STRUCTURE_KEY: batch.column(0).take(pa.array(kept)),
                EXACT_MASS: batch.column(1).take(pa.array(kept)),
                DOCUMENTATION: substance_documentation(kept_terms[SUBSTANCES], kept_terms[ARTICLES]),
                **kept_terms,
            }
            yield pa.table(columns)

    description = {
        "table": CHANNEL_TABLE,
        "spec": "0067, section 6",
        "built": datetime.now(UTC).date().isoformat(),
        "depositors": list(sources.depositors),
        "natural_tables": list(sources.natural_tables),
        "sources": {
            "PubChem": {
                **PUBCHEM_SOURCE,
                "files": [_input_file(path) for path in (inchi_keys, substances, articles, synonyms, sid_map)],
                "structure table": {"file": pubchem.path.name, "sha256": pubchem.content_hash()},
            },
            "LOTUS": {**LOTUS_SOURCE, "files": [_input_file(lotus)]},
            **natural_sources,
        },
        "report": report,
    }
    repository = DocumentedStructureRepository(data_dir)
    written = repository.save_batches(written_batches(), CHANNEL_TABLE, description)
    seconds = time.monotonic() - started
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)
    # The rows written and the build's cost are known only now: added to the JSON beside the table.
    described = repository.description(CHANNEL_TABLE)
    described["report"]["rows written"] = written
    described["build"] = {"seconds": round(seconds), "peak_memory_gb": round(peak_gb, 2)}
    repository.description_path(CHANNEL_TABLE).write_text(json.dumps(described, indent=2, sort_keys=True))
    typer.echo(
        json.dumps({key: value for key, value in report.items() if key != "prior by the default weights"}, indent=2)
    )
    typer.echo(f"Wrote {written} rows, the structures with a term of the channel prior, to")
    typer.echo(f"  {repository.path(CHANNEL_TABLE)} ({repository.content_hash(CHANNEL_TABLE)[:16]})")
    size_gb = repository.path(CHANNEL_TABLE).stat().st_size / 1e9
    typer.echo(f"  {size_gb:.2f} GB, in {seconds:.0f} s and {peak_gb:.1f} GB of memory at most")


@app.command()
def build_pubchem_documented_structures(
    ctx: typer.Context,
    inchi_keys: Annotated[Path, typer.Argument(help="PubChem's CID-InChI-Key.gz.", exists=True, dir_okay=False)],
    substances: Annotated[Path, typer.Argument(help="PubChem's CID-SID.gz.", exists=True, dir_okay=False)],
    articles: Annotated[Path, typer.Argument(help="PubChem's CID-PMID.gz.", exists=True, dir_okay=False)],
    minimum_documentation: Annotated[
        float,
        typer.Option(
            min=0.0,
            help="A structure is kept when ln(1 + substance records) + ln(1 + articles) is at least this. 2.4 is "
            "ten records and no article: 6 million of PubChem's 91 million structures, about 350 within 10 ppm of a "
            "mass. The table `pubchem` only: the channel's keeps every structure with any term.",
        ),
    ] = 2.4,
    synonyms: Annotated[
        Path | None,
        typer.Option(help="PubChem's CID-Synonym-filtered.gz: builds the channel prior's table.", exists=True),
    ] = None,
    sid_map: Annotated[
        Path | None, typer.Option(help="PubChem's SID-Map.gz, for the spectral libraries' deposits.", exists=True)
    ] = None,
    lotus: Annotated[
        Path | None,
        typer.Option(help="LOTUS's frozen export's metadata (260413_frozen_metadata.csv.gz).", exists=True),
    ] = None,
    natural_tables: Annotated[
        str,
        typer.Option(
            help="The natural-product tables a flag each, by name: coconut (the structure database) and the "
            "public structure tables (lotus-2026, npatlas, mibig, streptomedb)."
        ),
    ] = "coconut,lotus-2026,npatlas",
) -> None:
    app_settings: AppSettings = ctx.obj
    pubchem = PubchemStructureRepository(app_settings.data_dir)
    if not pubchem.exists():
        raise typer.BadParameter(f"no PubChem structures at {pubchem.path}: run build-pubchem-database first")
    channel_files = (synonyms, sid_map, lotus)
    if any(path is not None for path in channel_files):
        if any(path is None for path in channel_files):
            raise typer.BadParameter("--synonyms, --sid-map and --lotus build the channel prior's table together")
        try:
            sources = ChannelPriorSources(natural_tables=tuple(natural_tables.split(",")))
        except ValidationError as error:
            raise typer.BadParameter(str(error)) from error
        _build_channel_table(
            app_settings.data_dir, pubchem, inchi_keys, substances, articles, synonyms, sid_map, lotus, sources
        )
        return
    substance_counts = counts_by_compound(_compound_batches(substances, SAME_COMPOUND))
    article_counts = counts_by_compound(_compound_batches(articles, None))
    logger.info(
        "%d compounds with a substance record, %d with an article",
        (substance_counts > 0).sum(),
        (article_counts > 0).sum(),
    )
    compounds, blocks = _first_blocks(inchi_keys)
    blocks, (substance_sums, article_sums) = sums_by_block(blocks, compounds, [substance_counts, article_counts])
    del compounds, substance_counts, article_counts
    logger.info("%d first blocks of PubChem's InChIKeys", len(blocks))

    kept, read = [], 0
    for batch in pq.ParquetFile(pubchem.path).iter_batches(
        batch_size=STRUCTURE_BATCH, columns=[STRUCTURE_KEY, SMILES, EXACT_MASS]
    ):
        structures = batch.to_pandas()
        read += len(structures)
        keys = structures[STRUCTURE_KEY].tolist()
        structures[SUBSTANCES] = counts_of_keys(keys, blocks, substance_sums)
        structures[ARTICLES] = counts_of_keys(keys, blocks, article_sums)
        structures[DOCUMENTATION] = substance_documentation(
            structures[SUBSTANCES].to_numpy(), structures[ARTICLES].to_numpy()
        )
        kept.append(structures[structures[DOCUMENTATION] >= minimum_documentation])
    table = pd.concat(kept, ignore_index=True)
    repository = DocumentedStructureRepository(app_settings.data_dir)
    repository.save(table, PUBCHEM_TABLE)
    typer.echo(f"Read {read} structures from {pubchem.path}")
    typer.echo(f"Wrote {len(table)} structures with a documentation of {minimum_documentation:g} or more to")
    typer.echo(f"  {repository.path(PUBCHEM_TABLE)} ({repository.content_hash(PUBCHEM_TABLE)[:16]})")


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
