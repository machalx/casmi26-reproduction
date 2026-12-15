"""CASMI build public sources."""

import json
from pathlib import Path
from typing import Annotated

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_table import EXACT_MASS, structure_table
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.common.content_hash import file_sha256
from src.common.log import configure_logging
from src.common.settings import AppSettings
from src.evaluation import foodb
from src.evaluation.added_catalog import held_out_structures
from src.evaluation.datamodels import TuningExamConfig
from src.evaluation.label_conflicts import LIBRARY_NAME, LIBRARY_ROW, find_label_conflicts
from src.evaluation.public_references import (
    EARLIER_REFERENCE_FILES,
    HELD_OUT_FILE,
    HELD_OUT_REASON,
    PHENOLICSDB_CITATION,
    PHENOLICSDB_FILES,
    PHENOLICSDB_LICENCE,
    PHENOLICSDB_REVISION,
    PHENOLICSDB_URL,
    PUBLIC_REFERENCE_FILES,
    build_public_references,
    enveda_records,
    gnps_records,
    gnps_synthesis_records,
    held_out_frames,
    mona_records,
    msdial_records,
    msnlib_records,
    phenolicsdb_files,
    phenolicsdb_intake,
)
from src.evaluation.repository.label_conflict_repository import LabelConflictRepository
from src.evaluation.tuning_exam import TuningExamSplitter
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE, NoveltyProtocol, NoveltySplitter
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY, CompetitionDataRepository

app = typer.Typer(add_completion=False, no_args_is_help=True)


FOODB_RELEASE = {
    "release": "FooDB 2020-04-07 compound CSV and 2022-10-13 experimental MS/MS",
    "url": foodb.DOWNLOADS,
    "licence": foodb.LICENCE,
    "citation": foodb.CITATION,
}
PHENOLICSDB_RELEASE = {
    "release": f"PhenolicsDB experimental MSP files at {PHENOLICSDB_REVISION}",
    "url": PHENOLICSDB_URL,
    "licence": PHENOLICSDB_LICENCE,
    "citation": PHENOLICSDB_CITATION,
    "input_sha256": PHENOLICSDB_FILES,
}
NEW_NATURAL_SOURCES = ("foodb", "phenolicsdb")


@app.callback()
def _commands() -> None:
    pass


# Each library's release, licence and citation, kept in the built file's metadata.
REFERENCE_RELEASES = {
    "foodb": FOODB_RELEASE,
    "phenolicsdb": PHENOLICSDB_RELEASE,
    "enveda-zenodo": {
        "release": "Enveda-180 v3, Zenodo record 21346580 (2026-07-13), enveda-180-filtered.parquet",
        "url": "https://zenodo.org/records/21346580",
        "licence": "CC BY 4.0",
        "citation": "Krettler C. A., Kind T., ..., Healey D., Enveda-180: generation of a large open multimodal MS/MS "
        "and ion mobility spectral library for drug-like small molecules, Zenodo 2026, doi:10.5281/zenodo.20436850",
    },
    "msnlib": {
        "release": "MSnLib, Zenodo record 21105617 (2026-07-01), the *_ms2.mgf files",
        "url": "https://zenodo.org/records/21105617",
        "licence": "CC BY 4.0",
        "citation": "Brungs C., Schmid R., Heuckeroth S. et al., MSnLib: efficient generation of open multi-stage "
        "fragmentation mass spectral libraries, Nature Methods 22, 2028-2031 (2025), doi:10.1038/s41592-025-02813-0",
    },
    "mona": {
        "release": "MoNA LC-MS/MS export (MoNA-export-LC-MS-MS_Spectra-json.zip), downloaded 2026-11-26",
        "url": "https://mona.fiehnlab.ucdavis.edu/downloads",
        "licence": "per record (MoNA's records carry their contributors' licences)",
        "citation": "MassBank of North America, https://mona.fiehnlab.ucdavis.edu",
    },
    "gnps": {
        "release": "GNPS2 ALL_GNPS_NO_PROPOGATED.json (export dated 2026-03-29)",
        "url": "https://external.gnps2.org/gnpslibrary",
        "licence": "CC0 for spectra contributed to GNPS (its default); imported libraries keep their own",
        "citation": "Wang M. et al., Sharing and community curation of mass spectrometry data with GNPS, Nature "
        "Biotechnology 34, 828-837 (2016)",
    },
    "gnps-imports": {
        "release": "GNPS2 ALL_GNPS_NO_PROPOGATED.json (export dated 2026-03-29), its IMPORT libraries but BMDMS-NP",
        "url": "https://external.gnps2.org/gnpslibrary",
        "licence": "per library: each import's source's own (GNPS_IMPORT_LICENCES)",
        "citation": "Wang M. et al., Nature Biotechnology 34, 828-837 (2016); each import's own (competition.md)",
    },
    "msdial": {
        "release": "MS-DIAL MSP spectral kit VS19, Zenodo record 13261737 (2024-08-08), "
        "MSMS-Public_experimentspectra-{pos,neg}-VS19.msp, without BMDMS-NP",
        "url": "https://zenodo.org/records/13261737",
        "licence": "CC BY 4.0 (MS-DIAL's statement for its MSP files); a component's own where its source states one",
        "citation": "Tsugawa H. et al., MS-DIAL: data-independent MS/MS deconvolution for comprehensive metabolome "
        "analysis, Nature Methods 12, 523-526 (2015); each component's own (competition.md)",
    },
    "gnps-synthesis": {
        "release": "GNPS2 MULTIPLEX-SYNTHESIS-LIBRARY, the ALL partitions 1 to 6 and the FILTERED partitions 1 to 4 "
        "as MGF, files dated 2026-11-24 (data/external/gnps-multiplex/PROVENANCE.md holds their SHA-256); the raw "
        "data MassIVE MSV000098628",
        "url": "https://external.gnps2.org/gnpslibrary",
        "licence": "CC0 (GNPS's default for a library contributed to it; the MassIVE deposit states CC0 1.0)",
        "citation": "Patan A., Xing S., Charron-Lamoureux V., Hu Z., Deleray V., ..., Siegel D., Dorrestein P. C., "
        "Charting the Undiscovered Metabolome with Synthetic Multiplexing, bioRxiv 2025, "
        "doi:10.1101/2025.11.18.689170",
        "annotation": "putative: each record is one of the structures the library names for its scan",
    },
}

LOCAL_PANELS_DIRECTORY = Path("local-eval")
PANEL_LABELS_FILE = "labels.parquet"
PANEL_REASON = "panel"
# MoNA's libraries with builds of their own (Enveda-180, MSnLib, GNPS), held already (MassBank's own release), or
# predicted (LipidBlast).
MONA_SKIPPED = ("Enveda-180", "MSnLib", "GNPS", "MassBank", "LipidBlast", "LipidBlast 2022")
# GNPS's imports of other libraries, and its copies of MSnLib, which other builds hold.
GNPS_SKIPPED = (
    "MSNLIB-POSITIVE",
    "MSNLIB-NEGATIVE",
    "MASSBANK",
    "MASSBANKEU",
    "MONA",
    "HMDB",
    "RESPECT",
    "CASMI",
    "SUMNER",
    "BIRMINGHAM-UHPLC-MS-POS",
    "BIRMINGHAM-UHPLC-MS-NEG",
)
# `gnps-imports`: the imports `gnps` skips, built after MoNA so that a copy of a library built before is counted once
# (GNPS's MASSBANK, MASSBANKEU and MONA are older copies of MassBank and MoNA, kept for what they hold that ours lack).
GNPS_IMPORTS_BUILT = tuple(name for name in GNPS_SKIPPED if not name.startswith("MSNLIB"))


@app.command("held-out")
def held_out(
    ctx: typer.Context,
    source: Annotated[str, typer.Option(help="The source whose structures are validation molecules.")] = (
        DEFAULT_HELD_OUT_SOURCE
    ),
) -> None:
    """Save the structures no locally scored network or split may take from a library: the 250 validation
    structures (P2's) and the tuning exam's structures, with their SMILES and masses, which `references` marks."""
    data = ctx.obj.data_dir
    competition = CompetitionDataRepository(data)
    connectivity_keyer = ConnectivityKeyer()
    training_structures = competition.read_training_structures()
    adducts = competition.read_training_adducts()
    training_table = structure_table(training_structures)
    database = StructureDatabaseRepository(data)
    without_validation = NoveltySplitter(connectivity_keyer, source).split(
        training_structures, training_table, [NoveltyProtocol.P2], database.load() if database.exists() else None
    )[NoveltyProtocol.P2]
    splitter = TuningExamSplitter(
        connectivity_keyer, TuningExamConfig(), structure_fingerprinter=StructureFingerprinter()
    )
    tuning_keys = splitter.tuning_structure_keys(training_structures, adducts, without_validation.library_rows)
    frames = held_out_structures(without_validation, training_table, set(tuning_keys))
    masses = dict(zip(training_table[STRUCTURE_KEY], training_table[EXACT_MASS], strict=True))
    table = pd.concat(
        [
            frame[[STRUCTURE_KEY, "normalized_smiles"]].assign(**{HELD_OUT_REASON: reason})
            for reason, frame in frames.items()
        ],
        ignore_index=True,
    )
    table[EXACT_MASS] = table[STRUCTURE_KEY].map(masses)
    path = data / HELD_OUT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    arrow = pa.Table.from_pandas(table, preserve_index=False)
    metadata = {
        b"training_sha256": file_sha256(competition.train_path).encode(),
        b"held_out_source": source.encode(),
    }
    pq.write_table(arrow.replace_schema_metadata(metadata), path)
    typer.echo(f"Wrote {path}: " + ", ".join(f"{reason} {len(frame)}" for reason, frame in frames.items()))


@app.command("references")
def references(
    ctx: typer.Context,
    library: Annotated[
        str,
        typer.Argument(
            help="enveda-zenodo, msnlib, gnps, mona, gnps-imports, msdial, gnps-synthesis, foodb or phenolicsdb."
        ),
    ],
    workers: Annotated[
        int, typer.Option(min=1, max=8, help="Processes for the structures and the peak comparison.")
    ] = 6,
    held_out_panel: Annotated[
        str | None,
        typer.Option(
            help="Also mark the structures of this local panel as held out, with the reason `panel`: np-source-family-v2."
        ),
    ] = None,
) -> None:
    data = ctx.obj.data_dir
    if library not in PUBLIC_REFERENCE_FILES:
        raise typer.BadParameter(f"unknown library {library!r}: {', '.join(PUBLIC_REFERENCE_FILES)}")
    held_path = data / HELD_OUT_FILE
    if not held_path.exists():
        raise typer.BadParameter(f"{held_path} is missing: run `held-out` first")
    competition = CompetitionDataRepository(data)
    held_metadata = pq.read_schema(held_path).metadata or {}
    if held_metadata.get(b"training_sha256") != file_sha256(competition.train_path).encode():
        raise typer.BadParameter(f"{held_path} was made from another training file: run `held-out` again")
    folder = data / "external"
    release = dict(REFERENCE_RELEASES[library])
    if library == "foodb":
        frame, intake = foodb.verified_table(folder / "foodb", foodb.INTAKE)
        records = foodb.reference_records(frame)
        release.update(
            input_sha256={
                name: intake["archives"][name]["sha256"]
                for name in (foodb.CSV_ARCHIVE, foodb.MS2_XML, foodb.MS2_LIST)
            },
            upstream_sha256=intake["upstream_assets"],
            normalized_intake_sha256=intake["tables"][foodb.INTAKE],
            provenance_sha256=intake["tables"][foodb.PROVENANCE],
            intake_counts=intake["counts"],
        )
    elif library == "phenolicsdb":
        _, records, audited = phenolicsdb_intake(phenolicsdb_files(data))
        release["intake_counts"] = audited
    elif library == "enveda-zenodo":
        records = enveda_records(folder / "enveda180-zenodo" / "enveda-180-filtered.parquet")
    elif library == "msnlib":
        records = msnlib_records((folder / "msnlib").glob("*_ms2.mgf"))
    elif library == "mona":
        records = mona_records(folder / "mona" / "MoNA-export-LC-MS-MS_Spectra-json.zip", MONA_SKIPPED)
    elif library == "msdial":
        records = msdial_records((folder / "msdial").glob("MSMS-Public_experimentspectra-*.msp"))
    elif library == "gnps-imports":
        records = gnps_records(folder / "gnps-libraries" / "ALL_GNPS_NO_PROPOGATED.json", (), GNPS_IMPORTS_BUILT)
    elif library == "gnps-synthesis":
        records = gnps_synthesis_records(
            (folder / "gnps-multiplex" / "raw").glob("MULTIPLEX-SYNTHESIS-LIBRARY-*.mgf")
        )
    else:
        records = gnps_records(folder / "gnps-libraries" / "ALL_GNPS_NO_PROPOGATED.json", GNPS_SKIPPED)
    order = list(PUBLIC_REFERENCE_FILES)
    earlier = [data / path for path in EARLIER_REFERENCE_FILES] + [
        data / PUBLIC_REFERENCE_FILES[name] for name in order[: order.index(library)]
    ]
    held_out = held_out_frames(held_path)
    licensed_earlier_only = library in NEW_NATURAL_SOURCES
    if licensed_earlier_only:
        release["deduplicated_against"] = {
            str(path.relative_to(data)): file_sha256(path) for path in earlier if path.exists()
        }
        release["earlier_spectra"] = "Read only rows with permitted library provenance and licence where declared."
    if held_out_panel is not None:
        labels_path = data / LOCAL_PANELS_DIRECTORY / held_out_panel / PANEL_LABELS_FILE
        if not labels_path.is_file():
            raise typer.BadParameter(f"no panel at {labels_path}: `python -m cli.local_eval build`")
        held_out[PANEL_REASON] = pd.read_parquet(labels_path, columns=[STRUCTURE_KEY, SMILES]).drop_duplicates(
            STRUCTURE_KEY
        )
        release["held_out_panel"] = f"{held_out_panel} ({file_sha256(labels_path)[:16]})"
    if (data / PUBLIC_REFERENCE_FILES[library]).exists():
        raise typer.BadParameter(
            f"{data / PUBLIC_REFERENCE_FILES[library]} exists: a new build gets a new file and a new name in "
            "PUBLIC_REFERENCE_FILES"
        )
    result = build_public_references(
        records,
        competition.train_path,
        earlier,
        held_out,
        ConnectivityKeyer(),
        data / PUBLIC_REFERENCE_FILES[library],
        release,
        workers=workers,
        progress=typer.echo,
        licensed_earlier_only=licensed_earlier_only,
    )
    typer.echo(json.dumps(result, indent=2))


@app.command("label-conflicts")
def label_conflicts(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The new table's name, never one built before: training-v1.")],
    library: Annotated[
        list[str] | None, typer.Option(help="A public library to read; repeat it. Default: every built one.")
    ] = None,
) -> None:
    data = ctx.obj.data_dir
    unknown = [chosen for chosen in library or () if chosen not in PUBLIC_REFERENCE_FILES]
    if unknown:
        raise typer.BadParameter(f"unknown library {unknown[0]!r}: {', '.join(PUBLIC_REFERENCE_FILES)}")
    repository = LabelConflictRepository(data)
    if repository.path(name).exists():
        raise typer.BadParameter(f"{repository.path(name)} exists: a built table is never rewritten")
    names = (
        list(library)
        if library
        else [chosen for chosen, path in PUBLIC_REFERENCE_FILES.items() if (data / path).is_file()]
    )
    libraries = {chosen: data / PUBLIC_REFERENCE_FILES[chosen] for chosen in names}
    missing = [str(path) for path in libraries.values() if not path.is_file()]
    if missing:
        raise typer.BadParameter(f"no built library at {missing[0]}: `build_public_sources references` first")
    competition = CompetitionDataRepository(data)
    conflicts = find_label_conflicts(competition, libraries, ConnectivityKeyer(), progress=typer.echo)
    path = repository.save(
        name,
        conflicts,
        file_sha256(competition.train_path),
        {chosen: file_sha256(path) for chosen, path in libraries.items()},
    )
    spectra = conflicts.drop_duplicates([LIBRARY_NAME, LIBRARY_ROW]).groupby(LIBRARY_NAME).size()
    typer.echo(
        f"Wrote {path}: {len(conflicts)} pairs; library spectra in conflict "
        + ", ".join(f"{chosen} {int(spectra.get(chosen, 0))}" for chosen in names)
    )


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
