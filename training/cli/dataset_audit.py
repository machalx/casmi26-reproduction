"""CASMI dataset audit."""

import json
import resource
import time
from pathlib import Path
from typing import Annotated

import typer

from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.candidates.repository.structure_database_repository import (
    STRUCTURE_DATABASE_FILE,
    StructureDatabaseRepository,
)
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.common.code_version import code_version
from src.common.content_hash import file_sha256
from src.common.paths import ROOT_DIR
from src.common.settings import AppSettings
from src.evaluation import audit_quality, audit_references, dataset_audit, massspecgym_audit
from src.evaluation.massbank_references import MSP_FILE, build_massbank_references
from src.evaluation.massspecgym_references import build_massspecgym_references
from src.evaluation.organizer_new_cell import (
    ORGANIZER_NEW_FILE,
    ORGANIZER_NEW_LIBRARY,
    OrganizerNewCellBuilder,
    OrganizerNewConfig,
)
from src.evaluation.repository.organizer_new_cell_repository import OrganizerNewCellRepository
from src.evaluation.repository.parity_set_repository import read_truth
from src.spectra.repository.competition_data_repository import CompetitionDataRepository
from src.spectra.repository.massspecgym_repository import MassSpecGymRepository
from src.spectra.repository.prediction_reference_repository import MASSBANK_FILE, MASSSPECGYM_FILE

QUALITY_MANIFEST = ROOT_DIR / "audits/quality-2026-11-18.json"
MASSSPECGYM_MANIFEST = ROOT_DIR / "audits/massspecgym-2026-11-21.json"
MASSSPECGYM_AUDIT_DIR = Path("audits") / "massspecgym-1.5"

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def quality(
    ctx: typer.Context,
    output_dir: Annotated[
        Path | None, typer.Option(help="Directory for private row manifests and identity cache.")
    ] = None,
    visible_solution: Annotated[
        Path | None, typer.Option(help="Optional local visible solution for an aggregate-only label audit.")
    ] = None,
    workers: Annotated[int, typer.Option(min=1, help="Processes for scorer standardization.")] = 4,
    manifest: Annotated[Path, typer.Option()] = QUALITY_MANIFEST,
    check: Annotated[bool, typer.Option(help="Verify pinned input hashes and aggregate counts.")] = False,
) -> None:
    """Validate all competition train and visible spectrum rows with the scorer's identity rule."""
    data = ctx.obj.data_dir
    competition = CompetitionDataRepository(data)
    output_dir = output_dir or data / "audits/quality-2026-11-18"
    try:
        result = audit_quality.competition_quality(
            competition.train_path,
            competition.test_path,
            data / STRUCTURE_DATABASE_FILE,
            output_dir,
            workers,
            visible_solution,
        )
        result["peak_duplicates"] = audit_quality.duplicate_groups(
            {"train": output_dir / "train_rows.parquet", "visible_test": output_dir / "test_rows.parquet"}
        )
        if check:
            audit_quality.verify_quality(result, json.loads(manifest.read_text()), "quality")
    except (OSError, ValueError, KeyError) as err:
        raise typer.BadParameter(str(err)) from err
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command()
def reference_quality(
    ctx: typer.Context,
    manifest: Annotated[Path, typer.Option()] = QUALITY_MANIFEST,
    sources_dir: Annotated[Path | None, typer.Option()] = None,
    output_dir: Annotated[Path | None, typer.Option(help="The private output directory from quality.")] = None,
    pubchem: Annotated[Path | None, typer.Option(help="Optional keyed PubChem snapshot for membership.")] = None,
    panel_labels: Annotated[
        Path | None, typer.Option(help="Optional local panel label file for aggregate overlap.")
    ] = None,
    workers: Annotated[int, typer.Option(min=1, help="Processes for scorer standardization.")] = 4,
    check: Annotated[bool, typer.Option(help="Verify pinned counts. Use --pubchem for the full snapshot.")] = False,
) -> None:
    """Check downloaded reference peaks, structure annotations, source provenance and incremental coverage."""
    data = ctx.obj.data_dir
    try:
        register = json.loads(manifest.read_text())
        result = audit_references.reference_quality(
            register,
            sources_dir or data / "external/reference-audit",
            output_dir or data / "audits/quality-2026-11-18",
            data / STRUCTURE_DATABASE_FILE,
            workers,
            pubchem,
            panel_labels,
        )
        if check:
            audit_quality.verify_quality(result, register, "reference_quality")
    except (OSError, ValueError, KeyError) as err:
        raise typer.BadParameter(str(err)) from err
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command("build-massbank-references")
def build_massbank(
    ctx: typer.Context,
    audit_dir: Annotated[
        Path | None, typer.Option(help="Directory containing the train and MassBank row audits.")
    ] = None,
    msp: Annotated[Path | None, typer.Option(help="MassBank 2026.11 MSP export.")] = None,
) -> None:
    """Build the standalone MassBank asset read by retrieve predict --massbank."""
    data = ctx.obj.data_dir
    try:
        result = build_massbank_references(
            CompetitionDataRepository(data),
            audit_dir or data / "audits/quality-2026-11-18",
            msp or data / "external/reference-audit" / MSP_FILE,
            data / MASSBANK_FILE,
        )
    except (OSError, ValueError, KeyError) as err:
        raise typer.BadParameter(str(err)) from err
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command("massspecgym")
def massspecgym(
    ctx: typer.Context,
    manifest: Annotated[Path, typer.Option()] = MASSSPECGYM_MANIFEST,
    output_dir: Annotated[
        Path | None, typer.Option(help="Where the row table goes (default: <data dir>/audits/massspecgym-1.5).")
    ] = None,
    pubchem: Annotated[bool, typer.Option(help="Look the new structures up in PubChem's table.")] = True,
    workers: Annotated[int, typer.Option(min=1, max=6, help="Processes for the peak comparison and the keys.")] = 6,
    check: Annotated[bool, typer.Option(help="Verify the pinned input hashes and counts.")] = False,
) -> None:
    data = ctx.obj.data_dir
    output_dir = output_dir or data / MASSSPECGYM_AUDIT_DIR
    try:
        report, rows = massspecgym_audit.audited_massspecgym(
            MassSpecGymRepository(data),
            CompetitionDataRepository(data),
            StructureDatabaseRepository(data),
            PubchemStructureRepository(data) if pubchem else None,
            ConnectivityKeyer(),
            StructureFingerprinter(),
            massspecgym_audit.SameMeasurementRule(),
            workers,
        )
        massspecgym_audit.save_rows(rows, output_dir / massspecgym_audit.ROWS_FILE, report["inputs"])
        if check:
            dataset_audit.verify_snapshot(report, json.loads(manifest.read_text()), "massspecgym")
    except (OSError, ValueError, KeyError) as err:
        raise typer.BadParameter(str(err)) from err
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@app.command("build-massspecgym-references")
def build_massspecgym(
    ctx: typer.Context,
    audit_dir: Annotated[
        Path | None, typer.Option(help="The folder of the audit's row table (default: <data dir>/audits/...).")
    ] = None,
) -> None:
    """Build the MassSpecGym references `retrieve predict --massspecgym` and `validate --massspecgym` read: its
    spectra that are not the same measurement as a training spectrum, by the audit's row table."""
    data = ctx.obj.data_dir
    try:
        result = build_massspecgym_references(
            CompetitionDataRepository(data),
            MassSpecGymRepository(data),
            (audit_dir or data / MASSSPECGYM_AUDIT_DIR) / massspecgym_audit.ROWS_FILE,
            data / MASSSPECGYM_FILE,
        )
    except (OSError, ValueError, KeyError) as err:
        raise typer.BadParameter(str(err)) from err
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


PARITY_TRUTH = Path("public-reference") / "parity-2026-11-26" / "truth.csv"


@app.command("o-new-build")
def o_new_build(
    ctx: typer.Context,
    parity_truth: Annotated[
        Path | None,
        typer.Option(help="The parity set's truth.csv, whose enveda-zenodo molecules go into o-new-held."),
    ] = None,
) -> None:
    data = ctx.obj.data_dir
    started = time.perf_counter()
    repository = OrganizerNewCellRepository(data)
    if repository.exists():
        raise typer.BadParameter(f"{repository.molecules_path} exists; the cell o-new is written once")
    truth_path = parity_truth or data / PARITY_TRUTH
    truth = read_truth(truth_path)
    named = set(truth.loc[truth["library"] == ORGANIZER_NEW_LIBRARY, "connectivity_key"].dropna())
    config = OrganizerNewConfig()
    reference_file = data / ORGANIZER_NEW_FILE
    try:
        cell = OrganizerNewCellBuilder(CompetitionDataRepository(data), ConnectivityKeyer(), config).build(
            reference_file, named
        )
    except (OSError, ValueError) as err:
        raise typer.BadParameter(str(err)) from err
    manifest = repository.save(
        cell,
        {
            "reference_file": {"name": str(ORGANIZER_NEW_FILE), "sha256": file_sha256(reference_file)},
            "named_held": {"file": str(truth_path), "sha256": file_sha256(truth_path), "molecules": len(named)},
            "config": config.model_dump(),
            "code": code_version(ROOT_DIR),
        },
    )
    typer.echo(json.dumps(manifest, indent=2))
    typer.echo(
        f"Built in {time.perf_counter() - started:.0f} s, peak memory "
        f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB: {repository.molecules_path}"
    )


def main() -> None:
    app(obj=AppSettings())


if __name__ == "__main__":
    main()
