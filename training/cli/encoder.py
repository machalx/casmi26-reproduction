"""CASMI encoder."""

import time
from typing import Annotated

import numpy as np
import torch
import typer

from src.candidates.structure_table import structure_table
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.common.log import configure_logging
from src.common.settings import AppSettings
from src.encoder.datamodels import EncoderTrainingConfig, SpectrumEncoderConfig
from src.encoder.repository.spectrum_encoder_repository import SpectrumEncoderRepository
from src.encoder.trainer import SpectrumEncoderTrainer
from src.evaluation.model_exposure import fit_inputs, save_exposure
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE, NoveltyProtocol, NoveltySplitter
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.spectra.peak_arrays import training_peak_arrays
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY, CompetitionDataRepository

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback()
def encoder() -> None:
    pass


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@app.command()
def train(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The encoder's name: the directory it is saved in.")],
    source: Annotated[
        str, typer.Option(help="The source whose structures are validation molecules, and are never trained on.")
    ] = DEFAULT_HELD_OUT_SOURCE,
    bin_width: Annotated[float, typer.Option(help="The width of an m/z bin, in Da.")] = (
        SpectrumEncoderConfig().bin_width
    ),
    hidden_size: Annotated[int, typer.Option(help="The width of the hidden layers.")] = (
        SpectrumEncoderConfig().hidden_size
    ),
    embedding_size: Annotated[int, typer.Option(help="The length of an embedding.")] = (
        SpectrumEncoderConfig().embedding_size
    ),
    steps: Annotated[int, typer.Option(help="Training steps.")] = EncoderTrainingConfig().steps,
    batch_size: Annotated[int, typer.Option(help="Spectra a step, an even number.")] = (
        EncoderTrainingConfig().batch_size
    ),
    learning_rate: Annotated[float, typer.Option(help="The largest learning rate.")] = (
        EncoderTrainingConfig().learning_rate
    ),
    same_structure_share: Annotated[
        float, typer.Option(help="The chance that a spectrum's partner is a spectrum of the same structure.")
    ] = EncoderTrainingConfig().same_structure_share,
    neighbours: Annotated[
        int, typer.Option(help="The most similar training structures a partner is otherwise drawn from.")
    ] = EncoderTrainingConfig().neighbours,
    ranking_weight: Annotated[
        float,
        typer.Option(
            help="The weight of the ranking loss beside the squared error; 0 for the squared error alone."
        ),
    ] = EncoderTrainingConfig().ranking_weight,
    ranking_temperature: Annotated[
        float, typer.Option(help="The ranking loss's temperature: smaller looks only at the most similar spectra.")
    ] = EncoderTrainingConfig().ranking_temperature,
    peak_dropout: Annotated[
        float, typer.Option(help="The chance that a peak is left out of a spectrum in a training step.")
    ] = EncoderTrainingConfig().peak_dropout,
    evaluate_every: Annotated[
        int, typer.Option(help="Steps between two measurements on the tuning structures.")
    ] = (EncoderTrainingConfig().evaluate_every),
    initialize_from: Annotated[
        str | None,
        typer.Option(
            help="A fingerprint network whose bag-of-peaks layers the encoder starts from. It must have been trained on the same spectra with the same tuning structures, which `fingerprint train` gives."
        ),
    ] = None,
) -> None:
    app_settings: AppSettings = ctx.obj
    exposure = fit_inputs(
        app_settings.data_dir,
        source,
        FingerprintModelRepository(app_settings.data_dir).weights_path(initialize_from).parent
        if initialize_from
        else None,
    )
    try:
        network_config = SpectrumEncoderConfig(
            bin_width=bin_width, hidden_size=hidden_size, embedding_size=embedding_size
        )
        training_config = EncoderTrainingConfig(
            steps=steps,
            batch_size=batch_size,
            learning_rate=learning_rate,
            same_structure_share=same_structure_share,
            neighbours=neighbours,
            ranking_weight=ranking_weight,
            ranking_temperature=ranking_temperature,
            peak_dropout=peak_dropout,
            evaluate_every=evaluate_every,
        )
        trainer = SpectrumEncoderTrainer(network_config, training_config, default_device())
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    initial_state = None
    if initialize_from is not None:
        try:
            initial_state = (
                FingerprintModelRepository(app_settings.data_dir).load(initialize_from, trainer.device).state_dict()
            )
        except FileNotFoundError as error:
            raise typer.BadParameter(str(error)) from error
    started = time.perf_counter()

    repository = CompetitionDataRepository(app_settings.data_dir)
    training_structures = repository.read_training_structures()
    # P2's library is every spectrum but those of the validation structures: exactly what the encoder may see.
    split = NoveltySplitter(ConnectivityKeyer(), source).split(
        training_structures, structure_table(training_structures), [NoveltyProtocol.P2]
    )[NoveltyProtocol.P2]
    peak_arrays = training_peak_arrays(repository.iter_training_peak_batches(), network_config, split.library_rows)
    typer.echo(f"{len(peak_arrays.rows)} training spectra of the encoder's adducts, read in {_seconds(started)}")

    keys = training_structures[STRUCTURE_KEY].to_numpy()[peak_arrays.rows]
    structure_keys, structure_codes = np.unique(keys, return_inverse=True)
    smiles_by_key = dict(zip(training_structures[STRUCTURE_KEY], training_structures[SMILES], strict=True))
    fingerprints = StructureFingerprinter(
        network_config.fingerprint_radius, network_config.fingerprint_size, cache_size=0
    ).bits([smiles_by_key[key] for key in structure_keys])
    typer.echo(f"{len(structure_keys)} structures fingerprinted; training on {trainer.device}")

    network, measurements = trainer.train(peak_arrays, structure_codes, fingerprints, initial_state)
    directory = SpectrumEncoderRepository(app_settings.data_dir).save(
        name, network, training_config, measurements, initialize_from
    )
    save_exposure(directory, exposure)
    for measurement in measurements:
        typer.echo(
            f"  step {measurement.step}: training loss {measurement.training_loss:.4f}, "
            f"tuning loss {measurement.tuning_loss:.4f}, "
            f"tuning analog similarity {measurement.tuning_analog_similarity:.4f}"
        )
    best = max(measurements, key=lambda measurement: measurement.tuning_analog_similarity)
    typer.echo(
        f"Saved {directory}: the weights of step {best.step}, tuning analog similarity "
        f"{best.tuning_analog_similarity:.4f}, in {_seconds(started)}"
    )


def _seconds(started: float) -> str:
    return f"{time.perf_counter() - started:.0f} s"


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
