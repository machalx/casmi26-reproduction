"""CASMI public arm."""

import json
from pathlib import Path
from typing import Annotated

import typer

from src.chem.connectivity_key import ConnectivityKeyer
from src.common.log import configure_logging
from src.common.settings import AppSettings
from src.evaluation.parity_set import ParitySetBuilder, ParitySetConfig
from src.evaluation.public_references import supplement_path
from src.evaluation.repository.parity_set_repository import ParitySetRepository
from src.spectra.repository.competition_data_repository import CompetitionDataRepository

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__.split("\n\n")[0])


@app.callback()
def commands() -> None:
    """Training subcommands."""


@app.command("parity-set")
def parity_set(
    ctx: typer.Context,
    output: Annotated[Path, typer.Option(help="A new folder for the parity set.", file_okay=False)],
    seed: Annotated[int, typer.Option(help="The draw's seed.")] = ParitySetConfig().seed,
) -> None:
    settings: AppSettings = ctx.obj
    if output.exists():
        raise typer.BadParameter(f"{output} exists; a parity set is written once")
    config = ParitySetConfig(seed=seed)
    builder = ParitySetBuilder(CompetitionDataRepository(settings.data_dir), ConnectivityKeyer(), config)
    built = builder.build({draw.name: supplement_path(settings.data_dir, draw.name) for draw in config.draws})
    manifest = ParitySetRepository(output).save(built, seed)
    typer.echo(json.dumps(built.counts, indent=2))
    typer.echo(f"Wrote {output}: {manifest['molecules']} molecules, {manifest['spectra']} spectra")


# The events of a part that say it changed something, by the part's kind: the merge's slots and promotions, a
# stage's `changed`.


# the stage and the ceiling beside them.


def main() -> None:
    settings = AppSettings()
    configure_logging(settings.log_level)
    app(obj=settings)


if __name__ == "__main__":
    main()
