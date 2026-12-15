"""CASMI decoder."""

import os
import time
from collections import Counter
from collections.abc import Collection, Sequence
from functools import partial
from multiprocessing import Pool, get_context
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import typer
from pydantic import ConfigDict

from cli.decoder_bits import BIT_PLACES, bit_measure_set, bit_stream_network, read_measured, write_measured
from cli.decoder_reading import (
    CHUNK_ENDED,
    ChunkSettings,
    StreamTraining,
    fingerprint_reader,
    fold_reader_places,
    gpu_lock,
    read_questions,
    training_readers,
)
from src.candidates.corpus_formula_prior import STRUCTURE_COUNT, formula_count_table
from src.candidates.repository.documented_structure_repository import DocumentedStructureRepository
from src.candidates.repository.formula_count_repository import FormulaCountRepository
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_database import IN_EXTERNAL, combined_structures
from src.candidates.structure_table import EXACT_MASS, structure_table
from src.chem.adduct import TEST_ADDUCTS
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.formula import FORMULA_ELEMENTS
from src.chem.fragment_formula import FragmentExplainer
from src.common.code_version import code_version
from src.common.content_hash import content_fingerprint, file_sha256
from src.common.datamodels import FrozenModel
from src.common.log import configure_logging
from src.common.paths import ROOT_DIR
from src.common.progress_line import ProgressLine
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.common.settings import AppSettings
from src.common.training_provenance import EMPTY_SPECTRA_HELP, KEEP_STEP_HELP, trained_from
from src.decoder.action_limiter import ALL_RULES, LimiterRule, TruePathWalk, atom_kinds_of, walk_true_path
from src.decoder.bit_trainer import BitCorpus, BitStreamPriorTrainer
from src.decoder.datamodels import (
    BitStreamConfig,
    BitStreamTrainingConfig,
    DecoderMeasurement,
    DecoderTrainingConfig,
    FormulaHypothesis,
    PriorTrainingConfig,
    ReaderTrainingConfig,
    StructureArrays,
    StructureDecoderConfig,
)
from src.decoder.isomer_measure import IsomerQuestionSpectra, IsomerRankMeasure
from src.decoder.network import StructureDecoderNetwork
from src.decoder.peak_names import NAME_FEATURES, CompactNames, PeakNamer, ion_vector
from src.decoder.piece_first_rows import PieceFirstRows
from src.decoder.reader_trainer import GroupedDecoderTrainer, MeasuredPairs, SimulatedPairs, adduct_group_codes
from src.decoder.repository.named_peaks_repository import FIELDS as NAMED_FIELDS
from src.decoder.repository.named_peaks_repository import NamedPeaksRepository
from src.decoder.repository.piece_first_table_repository import PieceFirstTableRepository
from src.decoder.repository.structure_corpus_repository import GROUPS as CORPUS_GROUPS_KEY
from src.decoder.repository.structure_corpus_repository import HEAVY_ATOMS as CORPUS_HEAVY_ATOMS
from src.decoder.repository.structure_corpus_repository import HYDROGENS as CORPUS_HYDROGENS
from src.decoder.repository.structure_corpus_repository import NUMBERS as CORPUS_NUMBERS
from src.decoder.repository.structure_corpus_repository import VOCABULARY as CORPUS_VOCABULARY
from src.decoder.repository.structure_corpus_repository import StructureCorpusRepository
from src.decoder.repository.structure_decoder_repository import EVERYTHING_KEY, StructureDecoderRepository
from src.decoder.structure_tokens import (
    BUDGET_ELEMENTS,
    END_TOKEN,
    START_TOKEN,
    StructureDescription,
    StructureVocabulary,
    structure_description,
    structure_descriptions,
)
from src.decoder.trainer import (
    StructureDecoderTrainer,
    StructurePriorTrainer,
    readable_structures,
    trained_structures,
)
from src.evaluation.added_catalog import held_out_keys
from src.evaluation.datamodels import TuningExamConfig
from src.evaluation.decoder_panels import isomer_questions
from src.evaluation.held_out_records import FORMULA as HELD_FORMULA
from src.evaluation.held_out_records import SMILES as HELD_SMILES
from src.evaluation.held_out_records import STRUCTURE_KEY as HELD_STRUCTURE_KEY
from src.evaluation.held_out_records import HeldOutRows
from src.evaluation.model_exposure import fit_inputs, record_connections, save_exposure, verified_exposure
from src.evaluation.public_references import (
    known_supplement_keys,
    supplement_names,
    supplement_path,
    trainable_supplement_rows,
)
from src.evaluation.structure_corpus import (
    CORPUS_GROUPS,
    GROUP,
    MEASURED_GROUP,
    NATURAL_PRODUCTS_GROUP,
    PUBCHEM_GROUP,
    TABLE,
    CorpusTable,
    structure_corpus,
)
from src.evaluation.tuning_exam import CLASS_3_TIMSTOF_SPLIT, FAR_CLASS_3_SPLIT, TuningExamSplitter
from src.evaluation.validation_split import (
    DEFAULT_HELD_OUT_SOURCE,
    NoveltyProtocol,
    NoveltySplitter,
    ValidationSplit,
)
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.forward.datamodels import Exposure, RecordState
from src.forward.repository.synthetic_record_repository import RecordStore, SyntheticRecordRepository
from src.spectra.acquisition import CONDITION_FEATURES, condition_matrix
from src.spectra.datamodels import PeakArrays
from src.spectra.peak_arrays import (
    appended_peak_arrays,
    kept_peak_arrays,
    spectra_without_peaks,
    training_peak_arrays,
)
from src.spectra.peak_list_copies import TRAINING_COPIES_HELP, training_file_signatures
from src.spectra.precursor_agreement import (
    OFF_PRECURSOR_DA,
    OFF_PRECURSOR_DA_HELP,
    OFF_PRECURSOR_HELP,
    off_precursor,
)
from src.spectra.preprocessing import SpectrumPreprocessor
from src.spectra.repository.competition_data_repository import (
    ACQUISITION_COLUMNS,
    COLLISION_ENERGIES,
    ENERGY_UNIT,
    INSTRUMENT,
    SMILES,
    SOURCE,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)
from src.spectra.repository.lotus_references import LotusReferenceRepository
from src.spectra.tuning_split import tuning_structures
from src.towers.repository.added_catalog_repository import AddedCatalogRepository

app = typer.Typer(add_completion=False, no_args_is_help=True)

# Structures described, or walked under the action limiter, by one worker process at a time; and the number from
# which worker processes are worth starting.
DESCRIBED_AT_A_TIME = 2000
WALKED_AT_A_TIME = 4000

PIECE_FIRST_SHARE = 0.5
PARALLEL_FROM = 20_000

ADDED_CATALOG = "new-sources-2026-11"
COCONUT_RELEASE = Path("catalog-releases") / "current"

SPECTRA_A_GROUP = 4
# A traced run's stored profile, and the note a re-judged run keeps of where its pools came from.
# A cap on a split's molecules that no split reaches.
UNCAPPED = 1_000_000


@app.callback()
def decoder() -> None:
    pass


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def described(smiles: list[str], workers: int | None = None) -> list[StructureDescription | None]:
    """Each structure's tokens and atoms, on `workers` processes (every core when None) when there are many."""
    if len(smiles) < PARALLEL_FROM:
        return structure_descriptions(smiles)
    chunks = [smiles[first : first + DESCRIBED_AT_A_TIME] for first in range(0, len(smiles), DESCRIBED_AT_A_TIME)]
    with Pool(workers or os.cpu_count()) as pool:
        return [description for chunk in pool.map(structure_descriptions, chunks) for description in chunk]


@app.command()
def train(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The decoder's name: the directory it is saved in.")],
    source: Annotated[
        str, typer.Option(help="The source whose structures are validation molecules, and are never trained on.")
    ] = DEFAULT_HELD_OUT_SOURCE,
    steps: Annotated[int | None, typer.Option(help="Training steps; 30,000, or 100,000 in phase B.")] = None,
    batch_size: Annotated[int, typer.Option(help="Structures a step.")] = DecoderTrainingConfig().batch_size,
    structure_only_share: Annotated[
        float,
        typer.Option(
            min=0.0,
            max=0.9,
            help="The share of a step's structures drawn from the external structures (COCONUT), which have no "
            "spectrum: shown with the peaks switched off. 0 trains on the structures with spectra alone.",
        ),
    ] = DecoderTrainingConfig().structure_only_share,
    hidden_share: Annotated[
        float, typer.Option(help="The share of the structures with spectra shown with the peaks switched off.")
    ] = DecoderTrainingConfig().hidden_share,
    peak_dropout: Annotated[
        float, typer.Option(help="The chance that a peak is left out of a spectrum in a training step.")
    ] = DecoderTrainingConfig().peak_dropout,
    learning_rate: Annotated[float, typer.Option(help="The largest learning rate.")] = (
        DecoderTrainingConfig().learning_rate
    ),
    size: Annotated[int, typer.Option(help="The width of every layer.")] = StructureDecoderConfig().size,
    heads: Annotated[int, typer.Option(help="The attention heads of a layer.")] = StructureDecoderConfig().heads,
    peak_layers: Annotated[
        int, typer.Option(help="The layers over the peaks.")
    ] = StructureDecoderConfig().peak_layers,
    structure_layers: Annotated[int, typer.Option(help="The layers over the structure's tokens.")] = (
        StructureDecoderConfig().structure_layers
    ),
    evaluate_every: Annotated[
        int | None,
        typer.Option(help="Steps between two measurements on the tuning structures; 2,500, or 5,000 in phase B."),
    ] = None,
    everything: Annotated[
        bool,
        typer.Option(
            help="Train on every structure, the validation and tuning ones included, and keep the last weights: a network for a Kaggle submission only, never scored locally."
        ),
    ] = False,
    initialize_from: Annotated[
        str | None,
        typer.Option(
            help="A prior (`decoder pretrain`) the writer starts from: phase B of this model, the structures alone drawn from the prior's corpus and the weights kept by the isomer rank."
        ),
    ] = None,
    spectra_per_reading: Annotated[
        int, typer.Option(min=1, max=4, help="Phase B: a molecule's spectra of one adduct read together, at most.")
    ] = 1,
    peak_conditions: Annotated[
        bool, typer.Option(help="Phase B: each peak tagged with its own spectrum's energy and instrument.")
    ] = False,
    peak_names: Annotated[
        bool, typer.Option(help="Phase B: each peak named by the part of the ion's formula that weighs it.")
    ] = False,
    fingerprint_bits: Annotated[
        int, typer.Option(min=0, help="Phase B: the bits of the fingerprint head's target; 0: no head.")
    ] = 0,
    warmup_steps: Annotated[int | None, typer.Option(min=1, help="Phase B: steps of warm-up.")] = None,
    adam_beta2: Annotated[float | None, typer.Option(help="Phase B: Adam's second-moment decay.")] = None,
    seed: Annotated[int, typer.Option(help="Phase B: the seed of the draws and of the new layers.")] = 0,
    cross_attention_zero_start: Annotated[
        bool, typer.Option(help="Phase B: each cross-attention block's output projection starts at zero.")
    ] = False,
    writer_learning_rate: Annotated[
        float | None,
        typer.Option(min=0.0, help="Phase B: the largest learning rate of the writer's parts phase A trained."),
    ] = None,
    stop_after: Annotated[
        int | None,
        typer.Option(min=1, help="Phase B: stop after this many steps, the schedule still that of --steps."),
    ] = None,
    cross_attention_gate: Annotated[
        bool,
        typer.Option(help="Phase B: each cross-attention block's output behind a learned gate that starts at 0."),
    ] = False,
    simulated_records: Annotated[
        str | None,
        typer.Option(
            help="Phase B: a synthetic record store (`forward synthesize`, this model) whose generated spectra of the corpus' structures without a measured spectrum are a share of each step, the origin 'simulated'."
        ),
    ] = None,
    simulated_table: Annotated[str, typer.Option(help="Phase B: the store's table read.")] = "held",
    simulated_share: Annotated[
        float | None,
        typer.Option(min=0.0, max=0.9, help="Phase B: the share of a step's structures that are simulated; 0.15."),
    ] = None,
    structure_share: Annotated[
        float | None,
        typer.Option(
            min=0.0, max=0.9, help="Phase B: the share of a step's structures from the corpus alone; 0.25."
        ),
    ] = None,
    measured_final_steps: Annotated[
        int | None,
        typer.Option(min=0, help="Phase B: the last steps, without the simulated pairs; 2,000."),
    ] = None,
    reader: Annotated[
        str | None,
        typer.Option(
            help="Phase B, this model stage 1: the fingerprint network whose reading is stream G at the test; it reads the simulated pairs and the isomer questions. Needs a prior with a bit stream and --fold-readers."
        ),
    ] = None,
    fold_readers: Annotated[
        str | None,
        typer.Option(
            help="With --reader: the fold networks, comma-separated, that read the measured pairs out of fold."
        ),
    ] = None,
    simulated_stream: Annotated[
        bool, typer.Option(help="With --reader: the simulated pairs read by --reader; off, their stream is hidden.")
    ] = True,
    continue_from: Annotated[
        str | None,
        typer.Option(
            help="this model, stage 1 (arm j1-fp-r): a phase B decoder trained on, every weight its own, with stream G added and read apart (its output starting at zero), so that step 0 writes as it does. Needs --reader."
        ),
    ] = None,
    resume: Annotated[bool, typer.Option(help="Phase B: go on from the run's last checkpoint.")] = False,
    stop_at: Annotated[int | None, typer.Option(min=1, help="Phase B: end this chunk after this step.")] = None,
    chunk_minutes: Annotated[
        float | None, typer.Option(min=1.0, help="Phase B: end this chunk after this many minutes of steps.")
    ] = None,
    gpu_lock: Annotated[
        Path | None,
        typer.Option(
            help="Phase B: a lock file taken (flock) after the data are read and before the card is used."
        ),
    ] = None,
    supplement: Annotated[
        list[str] | None,
        typer.Option(
            help="Phase B, this model: also train on a public library's spectra as measured pairs (enveda-zenodo, msnlib, gnps, mona; repeat or comma-separate for several): the rows `trainable_supplement_rows` gives, without those of validation or tuning structures or their tautomers except with --everything. A supplement's structure is never drawn as a simulated pair."
        ),
    ] = None,
    supplement_known_only: Annotated[
        bool,
        typer.Option(
            "--supplement-known-only",
            help="Phase B: strictly restrict --supplement spectra to allowed training structure keys already present "
            "in train.parquet (never unseen held-out releases such as o-new-held).",
        ),
    ] = False,
    leave_out_off_precursor: Annotated[
        bool, typer.Option("--leave-out-off-precursor", help="Phase B. " + OFF_PRECURSOR_HELP)
    ] = False,
    off_precursor_da: Annotated[float, typer.Option(min=0.0, help=OFF_PRECURSOR_DA_HELP)] = OFF_PRECURSOR_DA,
    leave_out_training_copies: Annotated[
        bool,
        typer.Option("--leave-out-training-copies/--keep-training-copies", help="Phase B. " + TRAINING_COPIES_HELP),
    ] = True,
    draw_empty_spectra: Annotated[
        bool, typer.Option("--draw-empty-spectra", help="Phase B. " + EMPTY_SPECTRA_HELP)
    ] = False,
    keep_step: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Phase B. "
            + KEEP_STEP_HELP
            + " (--stop-after ends there too, and keeps the best step before it.)",
        ),
    ] = None,
    piece_first_table: Annotated[
        str | None,
        typer.Option(
            help="Phase B, this model: the piece-first table (`decoder piece-first-table`) whose spellings a share of each step's rows take, their loss counted on what follows the piece. With --continue-from."
        ),
    ] = None,
    piece_first_share: Annotated[
        float,
        typer.Option(
            min=0.01,
            max=1.0,
            help="With --piece-first-table: the chance that a row is spelled piece-first when the table holds its "
            "structure.",
        ),
    ] = PIECE_FIRST_SHARE,
    snapshot_every: Annotated[
        int | None,
        typer.Option(min=1, help="Phase B: steps between two snapshots NAME-stepN; 20,000."),
    ] = None,
) -> None:
    app_settings: AppSettings = ctx.obj
    try:
        supplements = supplement_names(supplement or ())
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    if supplements and (initialize_from is None and continue_from is None):
        raise typer.BadParameter("--supplement is phase B's: give --initialize-from")
    if supplement_known_only and not supplements:
        raise typer.BadParameter("--supplement-known-only needs --supplement")
    # Review B13 is the default: a supplement's copies of a training spectrum are left out. Nothing to do without one.
    leave_out_training_copies = leave_out_training_copies and bool(supplements)
    if (leave_out_off_precursor or keep_step is not None) and initialize_from is None and continue_from is None:
        raise typer.BadParameter("--leave-out-off-precursor and --keep-step are phase B's")
    if supplements and (peak_names or reader is not None):
        raise typer.BadParameter("--supplement adds spectra the peak names and the fold readers do not cover")
    if piece_first_table is not None and continue_from is None:
        raise typer.BadParameter("--piece-first-table teaches a trained decoder further: give --continue-from")
    if continue_from is not None:
        if initialize_from is not None or (reader is None) == (piece_first_table is None):
            raise typer.BadParameter(
                "--continue-from takes no --initialize-from and exactly one of --reader (stream G added) and "
                "--piece-first-table (piece-first spellings)"
            )
        started_from = StructureDecoderRepository(app_settings.data_dir).reader_training(continue_from)
        if started_from is None:
            raise typer.BadParameter(f"{continue_from} is not a phase B decoder (no prior it was trained from)")
        initialize_from = started_from["prior"]
    if initialize_from is not None:
        defaults = ReaderTrainingConfig()
        config = ReaderTrainingConfig(
            steps=steps or defaults.steps,
            batch_size=batch_size,
            hidden_share=hidden_share,
            peak_dropout=peak_dropout,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps or defaults.warmup_steps,
            evaluate_every=evaluate_every or defaults.evaluate_every,
            seed=seed,
            adam_beta2=adam_beta2 or defaults.adam_beta2,
            cross_attention_zero_start=cross_attention_zero_start,
            writer_learning_rate=writer_learning_rate,
            stop_after=stop_after,
            structure_share=defaults.structure_share if structure_share is None else structure_share,
            simulated_share=(
                0.0
                if simulated_records is None
                else SIMULATED_SHARE
                if simulated_share is None
                else simulated_share
            ),
            measured_final_steps=(
                defaults.measured_final_steps if measured_final_steps is None else measured_final_steps
            ),
            snapshot_every=snapshot_every or defaults.snapshot_every,
            piece_first_share=piece_first_share if piece_first_table is not None else None,
        )
        if simulated_share is not None and simulated_records is None:
            raise typer.BadParameter("--simulated-share reads a store: give --simulated-records")
        _train_from_prior(
            app_settings,
            name,
            initialize_from,
            config,
            spectra_per_reading,
            peak_conditions,
            peak_names,
            fingerprint_bits,
            everything,
            source,
            cross_attention_gate=cross_attention_gate,
            simulated_records=simulated_records,
            simulated_table=simulated_table,
            stream=StreamTraining(
                reader=reader,
                fold_readers=tuple(part.strip() for part in fold_readers.split(",")) if fold_readers else (),
                simulated_stream=simulated_stream,
            )
            if reader is not None
            else None,
            chunks=ChunkSettings(resume=resume, stop_at=stop_at, minutes=chunk_minutes, gpu_lock=gpu_lock),
            start=continue_from,
            supplements=supplements,
            known_only_supplements=supplement_known_only,
            leave_out_off_precursor=leave_out_off_precursor,
            off_precursor_da=off_precursor_da,
            leave_out_training_copies=leave_out_training_copies,
            draw_empty_spectra=draw_empty_spectra,
            keep_step=keep_step,
            piece_first_table=piece_first_table,
        )
        return
    if reader is not None or resume or stop_at is not None:
        raise typer.BadParameter("--reader, --resume and --stop-at are phase B's: give --initialize-from")
    if simulated_records is not None:
        raise typer.BadParameter("--simulated-records is phase B's: give --initialize-from")
    steps = steps or DecoderTrainingConfig().steps
    evaluate_every = evaluate_every or DecoderTrainingConfig().evaluate_every
    decoder_repository = StructureDecoderRepository(app_settings.data_dir)
    if decoder_repository.directory.joinpath(name).exists():
        raise typer.BadParameter(
            f"a decoder {name!r} exists in {decoder_repository.directory}: choose another name"
        )
    exposure = fit_inputs(app_settings.data_dir, source)
    network_config = StructureDecoderConfig(
        size=size, heads=heads, peak_layers=peak_layers, structure_layers=structure_layers
    )
    training_config = DecoderTrainingConfig(
        steps=steps,
        batch_size=batch_size,
        structure_only_share=structure_only_share,
        hidden_share=hidden_share,
        peak_dropout=peak_dropout,
        learning_rate=learning_rate,
        evaluate_every=evaluate_every,
        # With --everything no structure is set aside: nothing to choose by, and the last weights are kept.
        **({"tuning_share": 0.0} if everything else {}),
    )
    device = default_device()
    started = time.perf_counter()

    repository = CompetitionDataRepository(app_settings.data_dir)
    training_structures = repository.read_training_structures()
    external_repository = StructureDatabaseRepository(app_settings.data_dir)
    with_external = structure_only_share > 0
    if with_external and not external_repository.exists():
        raise typer.BadParameter(
            f"--structure-only-share needs the external structures at {external_repository.path}: run "
            "build-structure-database first"
        )
    library_rows, database = _shown_structures(
        training_structures, external_repository.load() if with_external else None, source, everything
    )
    peak_arrays = training_peak_arrays(
        repository.iter_training_peak_batches(), network_config.peak_reading, library_rows
    )
    typer.echo(f"{len(peak_arrays.rows)} training spectra of the decoder's adducts, read in {_seconds(started)}")

    keys = training_structures[STRUCTURE_KEY].to_numpy()[peak_arrays.rows]
    structure_keys, structure_codes = np.unique(keys, return_inverse=True)
    structure_rows, structure_smiles, structure_only_rows = _decoder_structures(
        training_structures, database, structure_keys
    )
    set_aside = tuning_structures(structure_codes, training_config.tuning_share, training_config.seed)
    provenance = trained_from(repository.train_path)
    descriptions = described(structure_smiles)
    typer.echo(
        f"{len(descriptions)} structures described in {_seconds(started)}, "
        f"{sum(description is None for description in descriptions)} of them unreadable; {len(structure_keys)} with "
        f"spectra, {len(set_aside)} tuning structures set aside; training on {device}"
    )

    network, measurements = StructureDecoderTrainer(network_config, training_config, device).train(
        peak_arrays,
        structure_codes,
        structure_rows,
        descriptions,
        structure_only_rows,
        # The best decoder so far (the latest, with nothing set aside) is saved as it comes: a long training then
        # outlives a crash.
        lambda best, measured: decoder_repository.save(
            name, best, training_config, measured, everything, trained_from=provenance
        ),
    )
    directory = decoder_repository.save(
        name, network, training_config, measurements, everything, trained_from=provenance
    )
    save_exposure(directory, exposure)
    if everything:
        for measurement in measurements:
            typer.echo(f"  step {measurement.step}: training loss {measurement.training_loss:.4f}")
        typer.echo(
            f"Saved {directory}: trained on everything, the weights of the last step, {measurements[-1].step}; "
            f"{len(network.config.vocabulary)} tokens, in {_seconds(started)}. For Kaggle only."
        )
        return
    for measurement in measurements:
        typer.echo(
            f"  step {measurement.step}: training loss {measurement.training_loss:.4f}, {_tuning(measurement)}"
        )
    measured = [measurement for measurement in measurements if measurement.tuning_loss is not None]
    kept = min(measured, key=lambda measurement: measurement.tuning_loss) if measured else measurements[-1]
    typer.echo(
        f"Saved {directory}: the weights of step {kept.step}, {_tuning(kept)}, "
        f"{len(network.config.vocabulary)} tokens, in {_seconds(started)}"
    )


def _tuning(measurement: DecoderMeasurement) -> str:
    if measurement.tuning_loss is None:
        return "no tuning structures"
    return (
        f"tuning loss a token {measurement.tuning_loss:.4f} with the peaks, "
        f"{measurement.tuning_loss_formula_alone:.4f} without"
    )


def _with_supplements(
    app_settings: AppSettings,
    supplements: tuple[str, ...],
    network_config: StructureDecoderConfig,
    peak_conditions: bool,
    everything: bool,
    peak_arrays: PeakArrays,
    row_offset: int,
    keys: np.ndarray,
    sources: np.ndarray,
    smiles_of: dict[str, str],
    training_signatures: np.ndarray | None = None,
    allowed_keys: Collection[str] | None = None,
) -> tuple[PeakArrays, np.ndarray, np.ndarray, dict[str, dict]]:
    counts: dict[str, dict] = {}
    for name in supplements:
        try:
            path = supplement_path(app_settings.data_dir, name)
        except FileNotFoundError as error:
            raise typer.BadParameter(str(error)) from error
        library = CompetitionDataRepository(app_settings.data_dir, training_file=path)
        table = library.read_training_structures()
        rows, left_out = trainable_supplement_rows(path, everything, training_signatures, allowed_keys=allowed_keys)
        arrays = training_peak_arrays(library.iter_training_peak_batches(), network_config.peak_reading, rows)
        if peak_conditions:
            acquisition = library.read_training_acquisition(ACQUISITION_COLUMNS).iloc[arrays.rows]
            arrays = arrays.model_copy(
                update={
                    "conditions": condition_matrix(
                        acquisition[COLLISION_ENERGIES].tolist(),
                        acquisition[ENERGY_UNIT].tolist(),
                        acquisition[INSTRUMENT].tolist(),
                    )
                }
            )
        library_keys = table[STRUCTURE_KEY].to_numpy()[arrays.rows]
        if allowed_keys is None:
            for key, smiles in zip(table[STRUCTURE_KEY], table[SMILES].astype(str), strict=True):
                smiles_of.setdefault(key, smiles)
        else:
            for key, smiles in zip(library_keys, table[SMILES].to_numpy()[arrays.rows].astype(str), strict=True):
                smiles_of.setdefault(key, smiles)
        peak_arrays = appended_peak_arrays(peak_arrays, arrays, row_offset)
        row_offset += len(table)
        keys = np.concatenate([keys, library_keys])
        sources = np.concatenate([sources, table[SOURCE].to_numpy()[arrays.rows]])
        counts[name] = {
            "sha256": file_sha256(path),
            "spectra": len(arrays.rows),
            "structures": len(set(library_keys)),
            **left_out,
        }
        unknown_note = f", {left_out['left_out_unknown']} unknown" if "left_out_unknown" in left_out else ""
        typer.echo(
            f"Supplement {name}: {len(arrays.rows)} spectra of {len(set(library_keys))} structures "
            f"({left_out['left_out_held']} of validation or tuning structures and {left_out['left_out_licence']} "
            f"not readable{unknown_note} left out)"
        )
    return peak_arrays, keys, sources, counts


def _shown_structures(
    training_structures: pd.DataFrame, external_structures: pd.DataFrame | None, source: str, everything: bool
) -> tuple[np.ndarray, pd.DataFrame | None]:
    """What a decoder may be shown: the rows of the training spectra it may read, and the table of structures it may     be shown without a spectrum (None without the external structures)."""
    if everything:
        database = None
        if external_structures is not None:
            database = combined_structures(structure_table(training_structures), external_structures)
        return training_structures.index.to_numpy(), database
    splits = NoveltySplitter(ConnectivityKeyer(), source).split(
        training_structures,
        structure_table(training_structures),
        [NoveltyProtocol.P2, NoveltyProtocol.P3] if external_structures is not None else [NoveltyProtocol.P2],
        external_structures,
    )
    database = splits[NoveltyProtocol.P3].candidate_database if external_structures is not None else None
    return splits[NoveltyProtocol.P2].library_rows, database


def _decoder_structures(
    training_structures: pd.DataFrame, database: pd.DataFrame | None, structure_keys: np.ndarray
) -> tuple[np.ndarray, list[str], np.ndarray | None]:
    """The table of structures a decoder may be shown, as `StructureDecoderTrainer.train` reads it: the row in it of
    each structure with spectra (`structure_keys`), the SMILES of every row, and the rows of the external structures
    (shown without a spectrum), None without them.

    Without the external structures (`database` None) the table is the structures with spectra; with them it is
    `database`, the training structures and the external ones that `_shown_structures` chose."""
    if database is None:
        smiles_of_key = dict(zip(training_structures[STRUCTURE_KEY], training_structures[SMILES], strict=True))
        return np.arange(len(structure_keys)), [str(smiles_of_key[key]) for key in structure_keys], None
    database = database.reset_index(drop=True)
    row_of_key = {key: row for row, key in enumerate(database[STRUCTURE_KEY])}
    missing = [key for key in structure_keys if key not in row_of_key]
    if missing:
        raise typer.BadParameter(
            f"{len(missing)} training structures are not in the structure database: {missing[0]}"
        )
    structure_rows = np.array([row_of_key[key] for key in structure_keys], dtype=np.int64)
    return structure_rows, database[SMILES].tolist(), np.flatnonzero(database[IN_EXTERNAL].to_numpy())


# The parts of a prior that phase B keeps: the writing half and the learned token it was trained with. The reader's


WRITER_PARTS = frozenset({"no_spectrum", "memory_norm", "token", "position", "budget", "decoder", "norm", "out"})

# cross-attention: what it learned of the bits.
BIT_STREAM_PARTS = frozenset({"bit_embedding", "bit_probability"})
# A phase B run's checkpoints, in its decoder's folder.
CHECKPOINTS = "checkpoints"


def prior_writer_state(prior_network: StructureDecoderNetwork, reads_bits: bool = False) -> dict[str, torch.Tensor]:
    """The weights phase B keeps of a prior: its writing half and learned token, without the cross-attention phase A
    bypassed; with `reads_bits` (a prior with a bit stream) also its cross-attention and bit vectors."""
    return {
        key: value
        for key, value in prior_network.state_dict().items()
        if (key.split(".")[0] in WRITER_PARTS or (reads_bits and key.split(".")[0] in BIT_STREAM_PARTS))
        and (reads_bits or (".multihead_attn." not in key and ".norm2." not in key))
    }


# Spectra whose peaks one process names at a time.
NAMED_AT_A_TIME = 20_000
NAMING_PROCESSES = 14
# A structure's fingerprint bits are made this many structures at a time.
FINGERPRINTED_AT_A_TIME = 20_000


def _train_from_prior(
    app_settings: AppSettings,
    name: str,
    prior: str,
    config: ReaderTrainingConfig,
    spectra_per_reading: int,
    peak_conditions: bool,
    peak_names: bool,
    fingerprint_bits: int,
    everything: bool,
    source: str,
    *,
    cross_attention_gate: bool = False,
    simulated_records: str | None = None,
    simulated_table: str = "held",
    stream: StreamTraining | None = None,
    chunks: ChunkSettings | None = None,
    start: str | None = None,
    supplements: tuple[str, ...] = (),
    known_only_supplements: bool = False,
    leave_out_off_precursor: bool = False,
    off_precursor_da: float = OFF_PRECURSOR_DA,
    leave_out_training_copies: bool = False,
    draw_empty_spectra: bool = True,
    keep_step: int | None = None,
    piece_first_table: str | None = None,
) -> None:
    started = time.perf_counter()
    chunks = chunks or ChunkSettings()
    decoders = StructureDecoderRepository(app_settings.data_dir)
    if decoders.directory.joinpath(name).exists() and not chunks.resume:
        raise typer.BadParameter(f"a decoder {name!r} exists in {decoders.directory}: choose another name")
    if not decoders.exists(prior) or decoders.prior(prior) is None:
        raise typer.BadParameter(f"no prior {prior!r} in {decoders.directory}: train one with `decoder pretrain`")
    # A prior trained on everything never starts a development decoder. The other way round is allowed: a decoder
    # trained on everything may start from a held-out prior and draw its structures alone from the held-out corpus,

    if decoders.trained_on_everything(prior) and not everything:
        raise typer.BadParameter(
            f"the prior {prior} was trained on everything: it starts only a decoder trained with --everything"
        )
    corpus_name = decoders.prior(prior)["corpus"]
    corpora = StructureCorpusRepository(app_settings.data_dir)
    if corpora.trained_on_everything(corpus_name) and not everything:
        raise typer.BadParameter(f"the corpus {corpus_name} was built with --everything: train with --everything")
    held_out_prior = everything and not decoders.trained_on_everything(prior)
    if held_out_prior:
        typer.echo(
            f"--everything from the held-out prior {prior} and its corpus {corpus_name}: the validation and tuning "
            "structures are read with their spectra, never as structures alone"
        )
    exposure = fit_inputs(app_settings.data_dir, source)
    prior_network = decoders.load(prior, torch.device("cpu"))
    network_config = prior_network.config.model_copy(
        update={
            "spectra_per_reading": spectra_per_reading,
            "peak_condition_features": CONDITION_FEATURES if peak_conditions else 0,
            "name_features": NAME_FEATURES if peak_names else 0,
            "fingerprint_bits": fingerprint_bits,
            "cross_attention_gate": cross_attention_gate,
            "reads_origin": simulated_records is not None,
        }
    )
    records = None
    if simulated_records is not None:
        records = SyntheticRecordRepository(app_settings.data_dir)
        if not records.exists(simulated_records):
            raise typer.BadParameter(f"no record store {simulated_records!r} in {records.store_directory('')}")
        try:
            records.store(simulated_records, local_scoring=not everything)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
    if start is not None:
        # A decoder trained on everything never starts a development decoder, as a prior never does.
        if decoders.trained_on_everything(start) and not everything:
            raise typer.BadParameter(
                f"{start} was trained on everything: it starts only a decoder trained with --everything"
            )

        # it is.
        network_config = decoders.network_config(start)
        if stream is not None:
            network_config = network_config.model_copy(
                update={"bit_stream": BitStreamConfig(tokens=BIT_PLACES, apart=True)}
            )
        if config.cross_attention_zero_start:
            raise typer.BadParameter(
                "--continue-from keeps the decoder's cross-attention: no --cross-attention-zero-start"
            )
        if network_config.reads_origin != (simulated_records is not None):
            raise typer.BadParameter(
                f"{start} {'reads' if network_config.reads_origin else 'never read'} simulated pairs"
            )
    if stream is not None and network_config.bit_stream is None:
        raise typer.BadParameter(f"--reader shows stream G: the prior {prior} has no bit stream")
    if stream is not None and not stream.fold_readers:
        raise typer.BadParameter("--reader reads the measured pairs out of fold: give --fold-readers")
    torch.manual_seed(config.seed)
    network = StructureDecoderNetwork(network_config)

    reads_bits = network_config.bit_stream is not None
    kept_state = prior_writer_state(prior_network, reads_bits)
    if start is not None:
        missing, unexpected = network.load_state_dict(
            decoders.load(start, torch.device("cpu")).state_dict(), strict=False
        )
        if unexpected or any("stream_attention" not in key and not key.startswith("bit_") for key in missing):
            raise typer.BadParameter(f"{start}'s weights don't fit it with a stream: {missing}, {unexpected}")
        if stream is None and missing:
            raise typer.BadParameter(f"{start}'s weights don't fill the decoder: {missing}")
        typer.echo(
            f"Every weight of {start}; "
            + (f"stream G added apart, {len(missing)} new tensors" if stream is not None else "no new tensor")
        )
    else:
        network.load_state_dict(kept_state, strict=False)
        typer.echo(
            f"The writer of {prior}: {len(kept_state)} tensors; the reader "
            + (
                "starts anew, the cross-attention and the bit vectors are the prior's"
                if reads_bits
                else "and the cross-attention start anew"
            )
        )

    inputs = phase_b_inputs(
        app_settings,
        network_config,
        everything,
        source,
        started,
        corpora,
        corpus_name,
        peak_conditions=peak_conditions,
        peak_names=peak_names,
        fingerprint_bits=fingerprint_bits,
        records=records,
        simulated_records=simulated_records,
        simulated_table=simulated_table,
        supplements=supplements,
        known_only_supplements=known_only_supplements,
        leave_out_off_precursor=leave_out_off_precursor,
        off_precursor_da=off_precursor_da,
        leave_out_training_copies=leave_out_training_copies,
        draw_empty_spectra=draw_empty_spectra,
        piece_first_table=piece_first_table,
    )
    repository, structure_keys, drawable, questions = (
        inputs.repository,
        inputs.structure_keys,
        inputs.drawable,
        inputs.questions,
    )
    pairs, corpus, simulated, piece_first = inputs.pairs, inputs.corpus, inputs.simulated, inputs.piece_first
    supplement_counts, off_count, empty_count = inputs.supplement_counts, inputs.off_count, inputs.empty_count

    device = default_device()
    reader_of_structure, fold_about = None, None
    if stream is not None:
        reader_of_structure, fold_about = fold_reader_places(app_settings, stream.fold_readers, structure_keys)
        unread = int((reader_of_structure[drawable] < 0).sum())
        typer.echo(
            f"Stream G: {stream.reader} at the test, the measured pairs read by {', '.join(stream.fold_readers)} "
            f"({unread} drawn structures without a fold reader), the simulated pairs "
            + ("read" if stream.simulated_stream else "hidden")
        )
    reader = {
        "prior": prior,
        "corpus": corpus_name,
        "config": config.model_dump(mode="json"),
        "prior_trained_on_everything": decoders.trained_on_everything(prior),
    }
    if supplement_counts:
        reader["supplements"] = supplement_counts
        if known_only_supplements:
            reader["supplement_known_only"] = True
    if off_count is not None:
        reader["left_out_off_precursor"] = off_count
        reader["off_precursor_da"] = off_precursor_da
    if empty_count is not None:
        reader["left_out_without_a_peak"] = empty_count
    if keep_step is not None:
        reader["keep_step"] = keep_step
    if start is not None:
        reader["continued_from"] = {"decoder": start, "weights_sha256": decoders.weights_hash(start)}
    if piece_first_table is not None:
        reader["piece_first"] = {
            "table": piece_first_table,
            "tokens_sha256": PieceFirstTableRepository(app_settings.data_dir).tokens_hash(piece_first_table),
        }
    if stream is not None:
        reader["stream"] = {
            **stream.model_dump(mode="json"),
            "reader_sha256": FingerprintModelRepository(app_settings.data_dir).weights_hash(stream.reader),
            "folds": fold_about,
            "stream_hidden_share": config.stream_hidden_share,
        }
    if records is not None:
        reader["simulated"] = {
            "store": simulated_records,
            "table": simulated_table,
            "store_sha256": records.content_hash(simulated_records),
            "records": len(simulated.corpus_rows),
        }
    schedule = DecoderTrainingConfig(
        steps=config.steps,
        batch_size=config.batch_size,
        structure_only_share=config.structure_share,
        hidden_share=config.hidden_share,
        peak_dropout=config.peak_dropout,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        evaluate_every=config.evaluate_every,
        seed=config.seed,
        **({"tuning_share": 0.0} if everything else {}),
    )

    provenance = trained_from(
        repository.train_path,
        {library: supplement_path(app_settings.data_dir, library) for library in supplements},
    )

    def saved(target: str, current: StructureDecoderNetwork, measured: list[DecoderMeasurement]) -> Path:
        return decoders.save(
            target, current, schedule, measured, everything, reader=reader, trained_from=provenance
        )

    identity = {
        "network": network_config.model_dump(mode="json"),
        "inputs": {key: value for key, value in reader.items() if key != "config"},
    }
    trainer = GroupedDecoderTrainer(
        config, device, TrainingCheckpointRepository(decoders.directory / name / CHECKPOINTS), identity
    )
    typer.echo(f"Read in {_seconds(started)}; the card next")
    with gpu_lock(chunks.gpu_lock):
        measure, measure_stream_off, readers = None, None, None
        if stream is not None:
            readers = training_readers(app_settings, stream, reader_of_structure, device)
            test_reader = fingerprint_reader(app_settings, stream.reader, device)
            questions = read_questions(test_reader, questions, network_config)
            measure_stream_off = IsomerRankMeasure(questions, device, stream=False) if questions else None
        measure = IsomerRankMeasure(questions, device) if questions else None
        network, measurements = trainer.train(
            network,
            pairs,
            corpus,
            measure,
            keep=lambda best, measured: saved(name, best, measured),
            snapshot=lambda current, step, measured: saved(f"{name}-step{step}", current, measured),
            simulated=simulated,
            readers=readers,
            measure_stream_off=measure_stream_off,
            resume=chunks.resume,
            stop_at=chunks.stop_at,
            stop_after_minutes=chunks.minutes,
            others_waiting=None,
            keep_step=keep_step,
            piece_first=piece_first,
        )
    if trainer.stopped:
        typer.echo(f"The chunk ended at step {trainer.last_step}, in {_seconds(started)}: resume with --resume")
        raise typer.Exit(CHUNK_ENDED)
    if trainer.kept is not None:
        reader["kept"] = trainer.kept.model_dump(mode="json")
    directory = saved(name, network, measurements)
    save_exposure(directory, exposure)
    for measurement in measurements:
        typer.echo(
            f"  step {measurement.step}: training loss {measurement.training_loss:.4f}, isomer rank "
            f"{measurement.isomer_rank if measurement.isomer_rank is None else round(measurement.isomer_rank, 4)}"
            + (
                ""
                if measurement.isomer_rank_standard_error is None
                else f" ± {measurement.isomer_rank_standard_error:.4f}"
            )
            + (
                ""
                if measurement.isomer_rank_stream_off is None
                else f" (the stream off {measurement.isomer_rank_stream_off:.4f})"
            )
            + f", {_tuning(measurement)}"
        )
    if trainer.kept is not None:
        # The kept step beside its runner-up, with the standard error of its lead on the same questions (review B3).
        typer.echo(f"Saved {directory}: {trainer.kept.text('isomer rank')}, in {_seconds(started)}")
        return
    kept_at = measurements[-1].step if keep_step is None else keep_step
    typer.echo(f"Saved {directory}: the weights of step {kept_at}, in {_seconds(started)}")


class PhaseBInputs(FrozenModel):
    """What phase B reads (`phase_b_inputs`): the training file's structures and spectra as the trainer draws them,
    the corpus, the simulated records and the isomer questions; and the parts a caller names (the tuning
    structures, each spectrum's structure) for its own readings (`cli.writer_sweep`)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    repository: Any
    training_structures: Any
    adducts: Any
    library_rows: Any
    splits: Any
    tuning_keys: Any
    keys: Any
    sources: Any
    smiles_of: Any
    structure_keys: Any
    structure_codes: Any
    structure_smiles: Any
    readable: Any
    set_aside: Any
    drawable: Any
    held_out: Any
    questions: Any
    pairs: Any
    corpus: Any
    piece_first: Any
    simulated: Any
    supplement_counts: Any
    off_count: Any
    empty_count: Any


def phase_b_inputs(
    app_settings: AppSettings,
    network_config: StructureDecoderConfig,
    everything: bool,
    source: str,
    started: float,
    corpora: StructureCorpusRepository | None = None,
    corpus_name: str | None = None,
    *,
    peak_conditions: bool = False,
    peak_names: bool = False,
    fingerprint_bits: int = 0,
    records: SyntheticRecordRepository | None = None,
    simulated_records: str | None = None,
    simulated_table: str = "held",
    supplements: tuple[str, ...] = (),
    known_only_supplements: bool = False,
    leave_out_off_precursor: bool = False,
    off_precursor_da: float = OFF_PRECURSOR_DA,
    leave_out_training_copies: bool = False,
    draw_empty_spectra: bool = True,
    piece_first_table: str | None = None,
    with_questions: bool = True,
    load_external: bool = True,
) -> PhaseBInputs:
    """Phase B's inputs (`_train_from_prior`'s, read once by the writer's sweep for all its contenders): the training
    file's spectra of the decoder's adducts, P2's library without the tuning structures and their tautomers drawn
    (all of them with `everything`), the corpus, the simulated records and, `with_questions`, the isomer questions."""
    if not everything and with_questions and not load_external:
        raise ValueError("with_questions=True requires load_external=True")
    questions: list[IsomerQuestionSpectra] = []
    repository = CompetitionDataRepository(app_settings.data_dir)
    training_structures = repository.read_training_structures()
    adducts = repository.read_training_adducts()
    connectivity_keyer = ConnectivityKeyer()
    training_table = structure_table(training_structures)
    external_repository = StructureDatabaseRepository(app_settings.data_dir)
    external = (
        external_repository.load() if load_external and external_repository.exists() and not everything else None
    )
    if everything:
        library_rows, splits = training_structures.index.to_numpy(), None
    else:
        protocols = [NoveltyProtocol.P2, NoveltyProtocol.P3] if external is not None else [NoveltyProtocol.P2]
        splits = NoveltySplitter(connectivity_keyer, source).split(
            training_structures, training_table, protocols, external
        )
        library_rows = np.sort(splits[NoveltyProtocol.P2].library_rows)
    peak_arrays = training_peak_arrays(
        repository.iter_training_peak_batches(), network_config.peak_reading, library_rows
    )
    if peak_conditions:
        acquisition = repository.read_training_acquisition(ACQUISITION_COLUMNS).iloc[peak_arrays.rows]
        peak_arrays = peak_arrays.model_copy(
            update={
                "conditions": condition_matrix(
                    acquisition[COLLISION_ENERGIES].tolist(),
                    acquisition[ENERGY_UNIT].tolist(),
                    acquisition[INSTRUMENT].tolist(),
                )
            }
        )
    typer.echo(f"{len(peak_arrays.rows)} training spectra of the decoder's adducts, read in {_seconds(started)}")

    held_out = pd.DataFrame({STRUCTURE_KEY: [], SMILES: []})
    tuning_keys: set[str] = set()
    tuning_table = training_table.iloc[:0]
    if not everything:
        tuning_keys = set(
            TuningExamSplitter(connectivity_keyer, TuningExamConfig()).tuning_structure_keys(
                training_structures, adducts, library_rows
            )
        )
        tuning_table = training_table[training_table[STRUCTURE_KEY].isin(tuning_keys)]
        all_keys = training_structures[STRUCTURE_KEY].to_numpy()
        validation_keys = set(all_keys) - set(all_keys[library_rows])
        held_out = training_table[training_table[STRUCTURE_KEY].isin(validation_keys | tuning_keys)][
            [STRUCTURE_KEY, SMILES]
        ]

    keys = training_structures[STRUCTURE_KEY].to_numpy()[peak_arrays.rows]
    sources = training_structures[SOURCE].to_numpy()[peak_arrays.rows]
    smiles_of = dict(zip(training_structures[STRUCTURE_KEY], training_structures[SMILES].astype(str), strict=False))
    supplement_counts: dict[str, dict] = {}
    if supplements:
        allowed_supplement_keys = None
        if known_only_supplements:
            supp_keys: set[str] = set()
            for supp_name in supplements:
                try:
                    supp_path = supplement_path(app_settings.data_dir, supp_name)
                except FileNotFoundError as error:
                    raise typer.BadParameter(str(error)) from error
                supp_keys.update(
                    str(k)
                    for k in pq.read_table(supp_path, columns=[STRUCTURE_KEY]).column(STRUCTURE_KEY).to_pylist()
                )
            allowed_supplement_keys = known_supplement_keys(
                app_settings.data_dir,
                training_structures,
                everything=everything,
                library_rows=None if everything else library_rows,
                tuning_table=None if everything else tuning_table,
                connectivity_keyer=connectivity_keyer,
                training_table=training_table,
                candidate_keys=supp_keys,
            )
        peak_arrays, keys, sources, supplement_counts = _with_supplements(
            app_settings,
            supplements,
            network_config,
            peak_conditions,
            everything,
            peak_arrays,
            len(training_structures),
            keys,
            sources,
            smiles_of,
            training_signatures=training_file_signatures(app_settings.data_dir)
            if leave_out_training_copies
            else None,
            allowed_keys=allowed_supplement_keys,
        )
    empty_count = None
    if not draw_empty_spectra:
        # Review C10: a spectrum without a valid peak teaches the reader to write from the precursor alone. As below,
        # the tuning structures are set aside by key and their questions read from the file: neither moves.
        empty = spectra_without_peaks(peak_arrays)
        empty_count = int(empty.sum())
        peak_arrays, keys, sources = kept_peak_arrays(peak_arrays, ~empty), keys[~empty], sources[~empty]
        typer.echo(f"{empty_count} spectra without a valid peak are not drawn (--draw-empty-spectra draws them)")
    off_count = None
    if leave_out_off_precursor:
        # Review B9: the tuning structures are set aside by key and their questions read from the file, so leaving
        # any spectrum out here moves neither.
        off = off_precursor(
            [smiles_of[key] for key in keys],
            np.asarray(network_config.peak_reading.adducts, dtype=object)[peak_arrays.adduct_codes],
            peak_arrays.precursor_mzs,
            daltons=off_precursor_da,
        )
        off_count = int(off.sum())
        peak_arrays, keys, sources = kept_peak_arrays(peak_arrays, ~off), keys[~off], sources[~off]
        typer.echo(f"--leave-out-off-precursor: {off_count} spectra more than {off_precursor_da:g} Da off left out")
    structure_keys, structure_codes = np.unique(keys, return_inverse=True)
    structure_smiles = [smiles_of[key] for key in structure_keys]
    descriptions = described(structure_smiles)
    readable = readable_structures(descriptions, network_config.max_tokens, network_config.vocabulary)
    vocabulary = StructureVocabulary(network_config.vocabulary)
    tokens = np.zeros((len(structure_keys), network_config.max_tokens + 2), dtype=np.int16)
    heavy_atoms = np.zeros((len(structure_keys), len(BUDGET_ELEMENTS) + 1), dtype=np.int16)
    hydrogens = np.zeros(len(structure_keys), dtype=np.int16)
    for row in np.flatnonzero(readable):
        numbers = vocabulary.numbers(descriptions[row])
        tokens[row, : len(numbers)] = numbers
        heavy_atoms[row], hydrogens[row] = descriptions[row].heavy_atoms, descriptions[row].hydrogens
    set_aside = np.zeros(len(structure_keys), dtype=bool)
    questions: list[IsomerQuestionSpectra] = []
    if not everything:
        with_spectra = training_table[training_table[STRUCTURE_KEY].isin(set(structure_keys))]
        left_out = (
            held_out_keys(connectivity_keyer, with_spectra, tuning_table[[STRUCTURE_KEY, SMILES]]) | tuning_keys
        )
        set_aside = np.isin(structure_keys, sorted(left_out))
        typer.echo(
            f"{int(set_aside.sum())} structures set aside: the exam's {len(tuning_keys)} tuning structures and "
            f"{int(set_aside.sum()) - len(tuning_keys & set(structure_keys))} tautomers of them"
        )
        database = splits[NoveltyProtocol.P3 if external is not None else NoveltyProtocol.P2].candidate_database
    if not everything and with_questions:
        questions = _isomer_question_spectra(
            repository,
            connectivity_keyer,
            training_structures,
            adducts,
            library_rows,
            tuning_keys,
            database,
            SpectrumPreprocessor(network_config.preprocessing),
            network_config.adducts,
        )
        typer.echo(f"{len(questions)} isomer questions, in {_seconds(started)}")
    drawable = np.flatnonzero(readable & ~set_aside)
    group_codes, group_structures = adduct_group_codes(structure_codes, sources, peak_arrays.adduct_codes)
    fingerprints = None
    if fingerprint_bits:
        fingerprinter = StructureFingerprinter(size=fingerprint_bits, cache_size=0)
        fingerprints = np.concatenate(
            [
                np.packbits(fingerprinter.bits(structure_smiles[first : first + FINGERPRINTED_AT_A_TIME]), axis=1)
                for first in range(0, len(structure_smiles), FINGERPRINTED_AT_A_TIME)
            ]
        )
    names = None
    if peak_names:
        names = _named_peaks(
            app_settings,
            "everything" if everything else "held-out",
            peak_arrays,
            [FormulaHypothesis.of_structure(smiles) for smiles in structure_smiles],
            structure_codes,
            network_config.adducts,
        )
        typer.echo(f"The peaks named, in {_seconds(started)}")
    pairs = MeasuredPairs(
        peak_arrays=peak_arrays,
        names=names,
        group_codes=group_codes,
        group_structures=group_structures,
        structures=StructureArrays(
            tokens=tokens,
            heavy_atoms=heavy_atoms,
            hydrogens=hydrogens,
            groups=np.zeros(len(structure_keys), dtype=np.int8),
        ),
        drawable=drawable,
        fingerprints=fingerprints,
    )
    corpus = (
        corpora.arrays(corpus_name, network_config.max_tokens)
        if corpora is not None and corpus_name is not None
        else StructureArrays(
            tokens=np.zeros((0, network_config.max_tokens + 2), dtype=np.int16),
            heavy_atoms=np.zeros((0, len(BUDGET_ELEMENTS) + 1), dtype=np.int16),
            hydrogens=np.zeros(0, dtype=np.int16),
            groups=np.zeros(0, dtype=np.int8),
        )
    )
    typer.echo(
        f"{len(drawable)} of {len(structure_keys)} structures with spectra drawn, in {len(group_structures)} adduct "
        f"groups; {len(corpus.tokens)} structures of {corpus_name or 'no corpus'}; in {_seconds(started)}"
    )
    piece_first = None
    if piece_first_table is not None:
        if corpora is None or corpus_name is None:
            raise ValueError("piece_first_table requires a corpus")
        piece_first = _piece_first_rows(
            app_settings,
            piece_first_table,
            network_config,
            everything,
            [descriptions[row].smiles if readable[row] else None for row in range(len(structure_keys))],
            corpora.smiles(corpus_name),
        )
        typer.echo(
            f"The piece-first table {piece_first_table}: {piece_first.table.spellings} spellings of "
            f"{piece_first.table.structures} structures; it holds "
            f"{int((piece_first.measured_structures[drawable] >= 0).sum())} of the {len(drawable)} drawn structures "
            f"with spectra and {int((piece_first.corpus_structures >= 0).sum())} of the corpus' {len(corpus.tokens)}; "
            f"in {_seconds(started)}"
        )
    simulated = None
    if records is not None:
        if corpora is None or corpus_name is None:
            raise ValueError("simulated records require a corpus")
        simulated, counts = simulated_pairs(
            records.store(simulated_records, local_scoring=not everything),
            simulated_table,
            corpora.keys(corpus_name),
            corpus.groups,
            corpora.summary(corpus_name)[CORPUS_GROUPS_KEY],
            set(training_structures[STRUCTURE_KEY].astype(str)) | {str(key) for key in structure_keys},
            held_out,
            network_config,
        )
        typer.echo(f"The simulated pairs of {simulated_records}/{simulated_table}, in {_seconds(started)}:")
        for reason, count in counts.items():
            typer.echo(f"  {count:9d}  {reason}")
    return PhaseBInputs(
        repository=repository,
        training_structures=training_structures,
        adducts=adducts,
        library_rows=library_rows,
        splits=splits,
        tuning_keys=tuning_keys,
        keys=keys,
        sources=sources,
        smiles_of=smiles_of,
        structure_keys=structure_keys,
        structure_codes=structure_codes,
        structure_smiles=structure_smiles,
        readable=readable,
        set_aside=set_aside,
        drawable=drawable,
        held_out=held_out,
        questions=questions,
        pairs=pairs,
        corpus=corpus,
        piece_first=piece_first,
        simulated=simulated,
        supplement_counts=supplement_counts,
        off_count=off_count,
        empty_count=empty_count,
    )


def _piece_first_rows(
    app_settings: AppSettings,
    table_name: str,
    network_config: StructureDecoderConfig,
    everything: bool,
    measured_smiles: Sequence[str | None],
    corpus_smiles: Sequence[str],
) -> PieceFirstRows:
    tables = PieceFirstTableRepository(app_settings.data_dir)
    if not tables.exists(table_name):
        raise typer.BadParameter(
            f"no piece-first table {table_name!r} in {tables.directory}: run decoder piece-first-table"
        )
    if tables.trained_on_everything(table_name) and not everything:
        raise typer.BadParameter(
            f"the piece-first table {table_name} was built with --everything: train with --everything"
        )
    if tables.vocabulary(table_name) != tuple(network_config.vocabulary):
        raise typer.BadParameter(f"the piece-first table {table_name} was built for another vocabulary")
    return PieceFirstRows(
        table=tables.load(table_name),
        measured_structures=tables.structures_of(table_name, measured_smiles),
        corpus_structures=tables.structures_of(table_name, corpus_smiles),
    )


SIMULATED_SHARE = 0.15
# Held-out structures are looked for this many processes at a time among a store's records.
HOLD_OUT_PROCESSES = 12


def simulated_pairs(
    store: RecordStore,
    table: str,
    corpus_keys: np.ndarray,
    corpus_groups: np.ndarray,
    group_names: Sequence[str],
    measured_keys: set[str],
    held_out: pd.DataFrame,
    network_config: StructureDecoderConfig,
    processes: int = HOLD_OUT_PROCESSES,
) -> tuple[SimulatedPairs, dict[str, int]]:
    manifest = store.manifest
    grid_adducts = list(manifest["grid"]["adducts"])
    unknown = [adduct for adduct in grid_adducts if adduct not in network_config.adducts]
    if unknown:
        raise typer.BadParameter(f"the store's adduct {unknown[0]} is not one the decoder reads")
    settings = len(manifest["grid"]["settings"])
    # Each energy setting's condition features, as a measured spectrum of the grid's instrument at those energies in
    # eV gets them (the generator read the same, `condition_row`).
    energies = [list(setting) for setting in manifest["grid"]["settings"]]
    setting_conditions = condition_matrix(
        energies, ["eV"] * len(energies), [manifest["grid"]["instrument"]] * len(energies)
    )
    measured_group = list(group_names).index(MEASURED_GROUP)
    corpus_index = pd.Index(corpus_keys)
    counts = Counter()
    ions = int(manifest.get("kept_ions", 32))
    # Filled in place, at most every record of the table, and cut to the kept ones at the end: a list of shards
    # concatenated would hold the 3.4 GB of `held`'s arrays twice.
    most = sum(info["rows"] for info in manifest["tables"][table]["shards"].values())
    all_rows = np.zeros(most, dtype=np.int64)
    all_mzs = np.zeros((most, len(grid_adducts), ions), dtype=np.float32)
    all_roots = np.zeros((most, len(grid_adducts), ions, settings), dtype=np.uint8)
    all_masses = np.zeros(most, dtype=np.float64)
    filled = 0
    # Spawned, not forked: a fork of phase B's process (2 million spectra, the corpus) copies its memory as Python
    # touches it, and the workers need only the SMILES they are handed.
    with get_context("spawn").Pool(processes) as pool:
        finder = HeldOutRows(held_out, pool.map) if len(held_out) else None
        for batch in store.shards(table):
            counts["records offered"] += len(batch)
            frame = pd.DataFrame(
                {HELD_STRUCTURE_KEY: batch.structure_keys, HELD_SMILES: batch.smiles, HELD_FORMULA: batch.formulas}
            )
            by_key, by_connectivity = (
                finder.rows(frame)
                if finder is not None
                else (np.zeros(len(batch), bool), np.zeros(len(batch), bool))
            )
            corpus_rows = corpus_index.get_indexer(batch.structure_keys)
            in_corpus = corpus_rows >= 0
            measured = in_corpus & (corpus_groups[np.maximum(corpus_rows, 0)] == measured_group)
            measured |= pd.Series(batch.structure_keys).astype(str).isin(measured_keys).to_numpy()
            reasons = [
                ("left out: a validation or tuning structure, by its structure key", by_key),
                ("left out: a tautomer of one, by its connectivity key", by_connectivity),
                ("left out: not in the corpus", ~in_corpus),
                ("left out: a structure with a measured spectrum", measured),
                ("left out: no generated spectrum (state)", batch.states != RecordState.OK),
                ("left out: the generator saw the structure (exposure)", batch.exposures != Exposure.UNSEEN),
            ]
            left = np.zeros(len(batch), dtype=bool)
            for reason, rows in reasons:
                counts[reason] += int((rows & ~left).sum())
                left |= rows
            rows = np.flatnonzero(~left)
            place_of = np.full(len(batch), -1, dtype=np.int64)
            place_of[rows] = filled + np.arange(len(rows))
            for adduct in range(len(grid_adducts)):
                owners = batch.owners[adduct]
                places = np.arange(len(owners)) - batch.ion_offsets[adduct][owners]
                inside = (places < ions) & (place_of[owners] >= 0)
                all_mzs[place_of[owners[inside]], adduct, places[inside]] = batch.mzs[adduct][inside]
                all_roots[place_of[owners[inside]], adduct, places[inside]] = batch.shares[adduct][inside]
            all_rows[filled : filled + len(rows)] = corpus_rows[rows]
            all_masses[filled : filled + len(rows)] = batch.exact_masses[rows]
            filled += len(rows)
    corpus_rows, masses = all_rows[:filled], all_masses[:filled]
    precursor_mzs = np.stack([TEST_ADDUCTS[adduct].precursor_mz(masses) for adduct in grid_adducts], axis=1)
    for code, group in enumerate(group_names):
        if code != measured_group:
            counts[f"drawn from: {group}"] = int((corpus_groups[corpus_rows] == code).sum())
    pairs = SimulatedPairs(
        corpus_rows=corpus_rows,
        mzs=all_mzs[:filled],
        roots=all_roots[:filled],
        precursor_mzs=precursor_mzs.astype(np.float32),
        adduct_codes=np.array([network_config.adducts.index(adduct) for adduct in grid_adducts], dtype=np.int64),
        setting_conditions=setting_conditions,
    )
    return pairs, dict(counts)


def _named_peaks(
    app_settings: AppSettings,
    name: str,
    peak_arrays: PeakArrays,
    formulas: Sequence[FormulaHypothesis | None],
    structure_codes: np.ndarray,
    adducts: Sequence[str],
) -> CompactNames:
    repository = NamedPeaksRepository(app_settings.data_dir)
    names = repository.load(name, peak_arrays.rows)
    if names is not None:
        return names
    nothing = np.full(len(FORMULA_ELEMENTS), -1, dtype=np.int64)
    ions = np.stack(
        [
            ion
            if (formula := formulas[code]) is not None and (ion := ion_vector(formula, adducts[adduct])) is not None
            else nothing
            for code, adduct in zip(structure_codes, peak_arrays.adduct_codes, strict=True)
        ]
    )
    charges = np.array([TEST_ADDUCTS[adduct].charge for adduct in adducts])[peak_arrays.adduct_codes]
    chunks = [
        (
            peak_arrays.mzs[first : first + NAMED_AT_A_TIME],
            ions[first : first + NAMED_AT_A_TIME],
            charges[first : first + NAMED_AT_A_TIME],
        )
        for first in range(0, len(ions), NAMED_AT_A_TIME)
    ]
    with Pool(min(NAMING_PROCESSES, os.cpu_count() or 1)) as pool:
        parts = pool.starmap(_compact_names, chunks)
    names = CompactNames(
        **{field: np.concatenate([getattr(part, field) for part in parts]) for field in NAMED_FIELDS}
    )
    repository.save(name, peak_arrays.rows, names)
    return repository.load(name, peak_arrays.rows)


def _compact_names(mzs: np.ndarray, ions: np.ndarray, charges: np.ndarray) -> CompactNames:
    return PeakNamer(FragmentExplainer()).compact(mzs, ions, charges)


def _isomer_question_spectra(
    repository: CompetitionDataRepository,
    connectivity_keyer: ConnectivityKeyer,
    training_structures: pd.DataFrame,
    adducts: np.ndarray,
    library_rows: np.ndarray,
    tuning_keys: set[str],
    database: pd.DataFrame,
    preprocessor: SpectrumPreprocessor,
    network_adducts: Sequence[str],
) -> list[IsomerQuestionSpectra]:
    questions = isomer_questions(
        connectivity_keyer, training_structures, adducts, library_rows, tuning_keys, database, network_adducts
    )
    rows = sorted({row for question in questions for row in question.rows})
    spectrum_of = dict(zip(rows, repository.read_training_spectra(rows), strict=True))
    answered = []
    for question in questions:
        group = [preprocessor.preprocess(spectrum_of[row]) for row in question.rows]
        group = sorted(group, key=lambda spectrum: -int(np.count_nonzero(spectrum.intensities)))[:SPECTRA_A_GROUP]
        answered.append(IsomerQuestionSpectra(smiles=question.smiles, rivals=question.rivals, spectra=tuple(group)))
    return answered


@app.command()
def connections(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The decoder's name: the directory it is saved in.")],
    source: Annotated[
        str, typer.Option(help="The source whose structures were validation molecules when NAME was trained.")
    ] = DEFAULT_HELD_OUT_SOURCE,
    workers: Annotated[int, typer.Option(min=1, help="Worker processes that describe and walk the structures.")] = (
        os.cpu_count() or 1
    ),
) -> None:
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    decoder_repository = StructureDecoderRepository(app_settings.data_dir)
    if not decoder_repository.exists(name):
        raise typer.BadParameter(f"no structure decoder {name!r} in {decoder_repository.directory}")
    exposure = fit_inputs(app_settings.data_dir, source)
    if exposure:
        verified_exposure(decoder_repository.weights_path(name).parent, exposure["panel_sha256"])
    network_config = decoder_repository.network_config(name)
    training_config = decoder_repository.training_config(name)
    corpus_name = decoder_repository.corpus(name)
    if corpus_name is not None:
        # structure with a measured spectrum it drew and none set aside.
        _corpus_connections(app_settings, decoder_repository, name, corpus_name, network_config, workers, exposure)
        return

    repository = CompetitionDataRepository(app_settings.data_dir)
    training_structures = repository.read_training_structures()
    external_repository = StructureDatabaseRepository(app_settings.data_dir)
    with_external = training_config.structure_only_share > 0
    if with_external and not external_repository.exists():
        raise typer.BadParameter(
            f"{name} was trained with the external structures, and they are not at {external_repository.path}"
        )
    everything = decoder_repository.trained_on_everything(name)
    if everything:
        typer.echo(f"{name} was trained on everything: no structure is left out")
    library_rows, database = _shown_structures(
        training_structures, external_repository.load() if with_external else None, source, everything
    )
    # The spectra `decoder train` read, of the decoder's adducts. Their rows are found from the adducts alone,
    # without reading the peaks.
    known_adducts = set(network_config.adducts)
    library_adducts = repository.read_training_adducts()[library_rows]
    spectrum_rows = library_rows[np.array([adduct in known_adducts for adduct in library_adducts], dtype=bool)]
    keys = training_structures[STRUCTURE_KEY].to_numpy()[spectrum_rows]
    structure_keys, structure_codes = np.unique(keys, return_inverse=True)
    structure_rows, structure_smiles, structure_only_rows = _decoder_structures(
        training_structures, database, structure_keys
    )
    descriptions = described(structure_smiles, workers)
    readable = readable_structures(descriptions, network_config.max_tokens)
    drawable, only_rows, set_aside = trained_structures(
        structure_codes, structure_rows, readable, structure_only_rows, training_config
    )
    trained_rows = np.union1d(structure_rows[drawable], only_rows)
    typer.echo(
        f"{len(structure_keys)} structures with spectra ({len(set_aside)} tuning structures among them) and "
        f"{len(only_rows)} without; {len(trained_rows)} structures trained on, in {_seconds(started)}"
    )

    walks = walked([descriptions[row] for row in trained_rows], network_config.vocabulary, workers)
    table = frozenset().union(*(walk.connections for walk in walks))
    refused = Counter(walk.refusal for walk in walks if walk.refusal)
    typer.echo(
        f"Every true token passes every rule but the connections for {len(walks) - refused.total()} of "
        f"{len(walks)} structures; {len(table)} kinds of bond, in {_seconds(started)}"
    )
    for refusal, count in refused.most_common():
        typer.echo(f"  {count:7d}  {refusal}")
    path = decoder_repository.save_connections(name, table)
    record_connections(path, exposure)
    typer.echo(f"Saved {path}, SHA-256 {decoder_repository.connections_hash(name)}")


def _corpus_connections(
    app_settings: AppSettings,
    decoder_repository: StructureDecoderRepository,
    name: str,
    corpus_name: str,
    network_config: StructureDecoderConfig,
    workers: int,
    exposure: dict | None,
) -> None:
    """`decoder connections` of a decoder trained on the structure corpus CORPUS_NAME: the bonds its structures     make."""
    started = time.perf_counter()
    corpora = StructureCorpusRepository(app_settings.data_dir)
    total = sum(corpora.summary(corpus_name)["group_sizes"].values())
    vocabulary = tuple(network_config.vocabulary)
    connections_table: set = set()
    refused: Counter = Counter()
    walked_count = 0
    progress = ProgressLine(f"{corpus_name}: structures walked", total)
    summarise = partial(_walk_summary, vocabulary=vocabulary)
    with Pool(workers) as pool:
        for smiles, numbers in corpora.batches_of_smiles_and_numbers(corpus_name):
            chunks = [
                (smiles[first : first + WALKED_AT_A_TIME], numbers[first : first + WALKED_AT_A_TIME])
                for first in range(0, len(smiles), WALKED_AT_A_TIME)
            ]
            for bonds, refusals, count in pool.imap_unordered(summarise, chunks):
                connections_table |= bonds
                refused.update(refusals)
                walked_count += count
            progress.report(typer.echo, walked_count)
    typer.echo(
        f"Every true token passes every rule but the connections for {walked_count - refused.total()} of "
        f"{walked_count} structures of {corpus_name}; {len(connections_table)} kinds of bond, in {_seconds(started)}"
    )
    for refusal, count in refused.most_common():
        typer.echo(f"  {count:7d}  {refusal}")
    path = decoder_repository.save_connections(name, frozenset(connections_table))
    record_connections(path, exposure)
    typer.echo(f"Saved {path}, SHA-256 {decoder_repository.connections_hash(name)}")


def _walk_summary(
    chunk: tuple[list[str], list[list[int]]], vocabulary: tuple[str, ...]
) -> tuple[frozenset, Counter, int]:
    """One worker's chunk of a corpus (SMILES, token numbers with the start and the end): the union of the bonds its
    structures make, the count of each refusal, and how many were walked. Only this goes back to the main process."""
    smiles, numbers = chunk
    walks = _walked(
        [
            (tuple(vocabulary[number] for number in row[1:-1]), one)
            for one, row in zip(smiles, numbers, strict=True)
        ],
        vocabulary,
    )
    bonds = frozenset().union(*(walk.connections for walk in walks))
    return bonds, Counter(walk.refusal for walk in walks if walk.refusal), len(walks)


@app.command()
def corpus(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The corpus' name: its directory under data/decoder/corpora/.")],
    everything: Annotated[
        bool,
        typer.Option(
            help="Leave nothing out, the validation and tuning structures included: a corpus for a submission decoder only."
        ),
    ] = False,
    added_catalog: Annotated[str, typer.Option(help="The added catalog of PubChem's part.")] = ADDED_CATALOG,
    workers: Annotated[int, typer.Option(min=1, help="Processes that key and describe the structures.")] = (
        os.cpu_count() or 1
    ),
    source: Annotated[str, typer.Option(help="The validation source.")] = DEFAULT_HELD_OUT_SOURCE,
) -> None:
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    corpora = StructureCorpusRepository(app_settings.data_dir)
    if (corpora.directory / name).exists():
        raise typer.BadParameter(f"a structure corpus {name!r} exists in {corpora.directory}: choose another name")
    repository = CompetitionDataRepository(app_settings.data_dir)
    training_structures = repository.read_training_structures()
    adducts = repository.read_training_adducts()
    connectivity_keyer = ConnectivityKeyer()
    tables, missing = _corpus_tables(app_settings.data_dir, training_structures, adducts, added_catalog)
    for table in tables:
        typer.echo(f"  {table.name} ({table.group}): {len(table.structures)} rows")
    held_out = {}
    if not everything:
        library_rows = (
            NoveltySplitter(connectivity_keyer, source)
            .split(training_structures, structure_table(training_structures), [NoveltyProtocol.P2])[
                NoveltyProtocol.P2
            ]
            .library_rows
        )
        keys = training_structures[STRUCTURE_KEY].to_numpy()
        validation_keys = set(keys) - set(keys[library_rows])
        tuning_keys = set(
            TuningExamSplitter(connectivity_keyer, TuningExamConfig()).tuning_structure_keys(
                training_structures, adducts, library_rows
            )
        )
        distinct = training_structures[[STRUCTURE_KEY, SMILES]].drop_duplicates(STRUCTURE_KEY)
        held_out = {
            "validation": distinct[distinct[STRUCTURE_KEY].isin(validation_keys)],
            "tuning": distinct[distinct[STRUCTURE_KEY].isin(tuning_keys)],
        }
        typer.echo(
            f"Held out: {len(validation_keys)} validation keys (with their twins), {len(tuning_keys)} tuning"
        )
    structures, counts = structure_corpus(connectivity_keyer, tables, held_out, workers)
    typer.echo(f"{len(structures)} structures after the hold-outs, in {_seconds(started)}")

    max_tokens = StructureDecoderConfig().max_tokens
    smiles = structures[SMILES].astype(str).tolist()
    chunks = [smiles[first : first + DESCRIBED_AT_A_TIME] for first in range(0, len(smiles), DESCRIBED_AT_A_TIME)]
    with Pool(workers) as pool:
        described_rows = [row for chunk in pool.map(_corpus_description, chunks) for row in chunk]
    readable = np.array([row is not None and row[1].count(" ") + 1 <= max_tokens for row in described_rows])
    _count_left(counts, structures, ~readable, f"unreadable or over {max_tokens} tokens")
    in_vocabulary_groups = structures[GROUP].isin([MEASURED_GROUP, NATURAL_PRODUCTS_GROUP]).to_numpy() & readable
    vocabulary = StructureVocabulary.of_tokens(
        token
        for position in np.flatnonzero(in_vocabulary_groups)
        for token in described_rows[position][1].split(" ")
    )
    known = set(vocabulary.tokens)
    spelled = np.array(
        [
            bool(readable[position]) and known.issuperset(row[1].split(" "))
            for position, row in enumerate(described_rows)
        ]
    )
    _count_left(counts, structures, readable & ~spelled, "a token no measured or natural product structure has")
    kept_positions = np.flatnonzero(spelled)
    number_chunks = [
        [described_rows[position][1] for position in kept_positions[first : first + DESCRIBED_AT_A_TIME]]
        for first in range(0, len(kept_positions), DESCRIBED_AT_A_TIME)
    ]
    with Pool(workers) as pool:
        numbered = pool.map(partial(_token_numbers, vocabulary=vocabulary.tokens), number_chunks)
    flat = np.concatenate([numbers for numbers, _ in numbered]) if numbered else np.zeros(0, dtype=np.int16)
    lengths = np.concatenate([chunk_lengths for _, chunk_lengths in numbered]) if numbered else np.zeros(0, int)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    heavy_atoms = np.array([described_rows[position][2] for position in kept_positions], dtype=np.int16)
    kept = structures.iloc[kept_positions].reset_index(drop=True)
    frame = pa.table(
        {
            STRUCTURE_KEY: pa.array(kept[STRUCTURE_KEY].astype(str).tolist()),
            SMILES: pa.array([described_rows[position][0] for position in kept_positions], type=pa.large_string()),
            GROUP: pa.array(kept[GROUP].tolist()),
            TABLE: pa.array(kept[TABLE].tolist()),
            CORPUS_NUMBERS: pa.ListArray.from_arrays(pa.array(offsets), pa.array(flat)),
            CORPUS_HEAVY_ATOMS: pa.FixedSizeListArray.from_arrays(
                pa.array(heavy_atoms.reshape(-1)), len(BUDGET_ELEMENTS) + 1
            ),
            CORPUS_HYDROGENS: pa.array(
                np.array([described_rows[position][3] for position in kept_positions], dtype=np.int16)
            ),
        }
    )
    kept_tables = kept[TABLE].to_numpy()
    for table_name in counts:
        counts[table_name]["kept"] = int((kept_tables == table_name).sum())
    summary = {
        EVERYTHING_KEY: everything,
        "source": source,
        CORPUS_GROUPS_KEY: list(CORPUS_GROUPS),
        "group_sizes": {group: int((kept[GROUP] == group).sum()) for group in CORPUS_GROUPS},
        CORPUS_VOCABULARY: list(vocabulary.tokens),
        "max_tokens": max_tokens,
        "tables": counts,
        "missing_tables": missing,
        "held_out_structures": {reason: len(table) for reason, table in held_out.items()},
        "built_in_seconds": round(time.perf_counter() - started),
    }
    directory = corpora.save(name, frame, summary)
    typer.echo(f"Saved {directory}: {frame.num_rows} structures, {len(vocabulary)} tokens, in {_seconds(started)}")
    for group, size in summary["group_sizes"].items():
        typer.echo(f"  {group}: {size}")
    for table_name, table_counts in counts.items():
        typer.echo(f"  {table_name}: {table_counts}")


def _corpus_tables(
    data_dir: Path, training_structures: pd.DataFrame, adducts: np.ndarray, added_catalog: str
) -> tuple[list[CorpusTable], list[str]]:
    """The corpus' tables in their order, and the names of those not on disk."""
    columns = [STRUCTURE_KEY, SMILES, EXACT_MASS]
    measured = structure_table(training_structures[np.isin(adducts, list(TEST_ADDUCTS))])
    tables = [CorpusTable(name="competition", group=MEASURED_GROUP, structures=measured[columns])]
    missing = []
    sources = [
        (
            "coconut-2026-11",
            NATURAL_PRODUCTS_GROUP,
            lambda: StructureDatabaseRepository(data_dir / COCONUT_RELEASE),
        ),
        ("coconut-2024-10", NATURAL_PRODUCTS_GROUP, lambda: StructureDatabaseRepository(data_dir)),
    ]
    for table_name, group, make in sources:
        table_repository = make()
        if table_repository.exists():
            tables.append(CorpusTable(name=table_name, group=group, structures=table_repository.load()[columns]))
        else:
            missing.append(table_name)
    lotus = LotusReferenceRepository(data_dir)
    if lotus.train_path.exists():
        tables.append(CorpusTable(name="lotus", group=NATURAL_PRODUCTS_GROUP, structures=lotus.structure_rows()))
    else:
        missing.append("lotus")
    documented = DocumentedStructureRepository(data_dir)
    for table_name, table in [("documented-pubchemlite", None), ("documented-pubchem", "pubchem")]:
        if documented.exists(table):
            tables.append(
                CorpusTable(name=table_name, group=PUBCHEM_GROUP, structures=documented.load_table(table)[columns])
            )
        else:
            missing.append(table_name)
    catalogs = AddedCatalogRepository(data_dir)
    if catalogs.exists(added_catalog):
        tables.append(
            CorpusTable(
                name=f"added-{added_catalog}", group=PUBCHEM_GROUP, structures=catalogs.load(added_catalog)[columns]
            )
        )
    else:
        missing.append(f"added-{added_catalog}")
    return tables, missing


def _corpus_description(smiles: list[str]) -> list[tuple[str, str, tuple[int, ...], int] | None]:
    """One worker's descriptions, compact: the canonical SMILES, the tokens joined by spaces, the heavy atoms and
    the hydrogens; None for a structure the tokens can't spell."""
    rows = []
    for one in smiles:
        description = structure_description(one)
        rows.append(
            None
            if description is None
            else (description.smiles, " ".join(description.tokens), description.heavy_atoms, description.hydrogens)
        )
    return rows


def _token_numbers(tokens: list[str], vocabulary: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """One worker's token numbers, flat, and each structure's count: the start, its tokens, the end."""
    number_of = {token: number for number, token in enumerate(vocabulary)}
    rows = [[START_TOKEN, *(number_of[token] for token in one.split(" ")), END_TOKEN] for one in tokens]
    flat = np.fromiter((number for row in rows for number in row), dtype=np.int16)
    return flat, np.array([len(row) for row in rows], dtype=np.int64)


def _count_left(counts: dict[str, dict[str, int]], structures: pd.DataFrame, left: np.ndarray, reason: str) -> None:
    for table_name, number in structures.loc[left, TABLE].value_counts().items():
        counts[str(table_name)][reason] = int(number)


@app.command("formula-counts")
def formula_counts(
    ctx: typer.Context,
    corpus: Annotated[
        str, typer.Argument(help="The structure corpus (`decoder corpus`) whose formulas are counted.")
    ],
) -> None:
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    corpora = StructureCorpusRepository(app_settings.data_dir)
    if not corpora.exists(corpus):
        raise typer.BadParameter(f"no structure corpus {corpus!r} in {corpora.directory}: run decoder corpus first")
    heavy_atoms, hydrogens = corpora.formulas(corpus)
    table = formula_count_table(heavy_atoms, hydrogens)
    path = FormulaCountRepository(app_settings.data_dir).save(corpus, table, corpora.trained_on_everything(corpus))
    typer.echo(
        f"{len(hydrogens)} structures of {corpus}, {int(table[STRUCTURE_COUNT].sum())} counted, of "
        f"{len(table)} formulas; kept in {path}; in {_seconds(started)}"
    )


@app.command()
def pretrain(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The prior's name: the directory it is saved in.")],
    corpus: Annotated[str, typer.Option(help="The structure corpus it trains on (`decoder corpus`).")],
    steps: Annotated[int, typer.Option(min=1, help="Training steps.")] = PriorTrainingConfig().steps,
    batch_size: Annotated[int, typer.Option(min=3, help="Structures a step.")] = PriorTrainingConfig().batch_size,
    learning_rate: Annotated[float, typer.Option(help="The largest learning rate.")] = (
        PriorTrainingConfig().learning_rate
    ),
    warmup_steps: Annotated[
        int, typer.Option(min=1, help="Steps of warm-up.")
    ] = PriorTrainingConfig().warmup_steps,
    evaluate_every: Annotated[
        int | None,
        typer.Option(min=1, help="Steps between two measurements: 2,500, or 5,000 with --bits-stream."),
    ] = None,
    size: Annotated[int, typer.Option(help="The width of every layer.")] = StructureDecoderConfig().size,
    heads: Annotated[int, typer.Option(help="The attention heads of a layer.")] = StructureDecoderConfig().heads,
    peak_layers: Annotated[int, typer.Option(help="The layers over the peaks, trained in phase B.")] = (
        StructureDecoderConfig().peak_layers
    ),
    structure_layers: Annotated[int, typer.Option(help="The layers over the structure's tokens.")] = (
        StructureDecoderConfig().structure_layers
    ),
    adam_beta2: Annotated[
        float, typer.Option(help="Adam's second-moment decay.")
    ] = PriorTrainingConfig().adam_beta2,
    weight_decay: Annotated[float, typer.Option(min=0.0, help="AdamW's weight decay.")] = (
        PriorTrainingConfig().weight_decay
    ),
    source: Annotated[str, typer.Option(help="The validation source.")] = DEFAULT_HELD_OUT_SOURCE,
    seed: Annotated[int, typer.Option(help="The seed of the draws (and of the weights, without a prior).")] = (
        PriorTrainingConfig().seed
    ),
    initialize_from: Annotated[
        str | None,
        typer.Option(
            help="A prior (`decoder pretrain`) to continue from, under this run's schedule: a second leg. Its shape "
            "is kept (the shape options are ignored) and its vocabulary must be CORPUS's."
        ),
    ] = None,
    bits_stream: Annotated[
        bool,
        typer.Option(
            help="this model, stage 0: the writer of --initialize-from learns to read stream G, CORPUS's true bits corrupted (`decoder corpus-bits`), its cross-attention trained from a zero start."
        ),
    ] = False,
    resume: Annotated[bool, typer.Option(help="With --bits-stream: go on from the last checkpoint.")] = False,
    stop_at: Annotated[
        int | None,
        typer.Option(min=1, help="With --bits-stream: end this chunk at this step with a checkpoint (exit 0)."),
    ] = None,
    checkpoint_every: Annotated[int, typer.Option(min=1, help="With --bits-stream: steps between checkpoints.")] = (
        BitStreamTrainingConfig().checkpoint_every
    ),
    log_every: Annotated[int, typer.Option(min=1, help="With --bits-stream: steps between two log lines.")] = (
        BitStreamTrainingConfig().log_every
    ),
    device: Annotated[str | None, typer.Option(help="With --bits-stream: cuda or cpu; cuda when there is one.")] = (
        None
    ),
) -> None:
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    decoders = StructureDecoderRepository(app_settings.data_dir)
    if bits_stream:
        _pretrain_bit_stream(
            app_settings,
            name,
            corpus,
            initialize_from,
            source,
            BitStreamTrainingConfig(
                steps=steps,
                batch_size=batch_size,
                learning_rate=learning_rate,
                warmup_steps=warmup_steps,
                weight_decay=weight_decay,
                adam_beta2=adam_beta2,
                evaluate_every=evaluate_every or BitStreamTrainingConfig().evaluate_every,
                checkpoint_every=checkpoint_every,
                log_every=log_every,
                seed=seed,
            ),
            resume,
            stop_at,
            _measurement_device(device),
        )
        return
    if resume or stop_at is not None:
        raise typer.BadParameter("--resume and --stop-at are for a training with --bits-stream")
    evaluate_every = evaluate_every or PriorTrainingConfig().evaluate_every
    if (decoders.directory / name).exists():
        raise typer.BadParameter(f"a decoder {name!r} exists in {decoders.directory}: choose another name")
    corpora = StructureCorpusRepository(app_settings.data_dir)
    try:
        summary = corpora.summary(corpus)
    except FileNotFoundError as error:
        raise typer.BadParameter(str(error)) from error
    everything = corpora.trained_on_everything(corpus)
    network_config = StructureDecoderConfig(
        vocabulary=tuple(summary[CORPUS_VOCABULARY]),
        size=size,
        heads=heads,
        peak_layers=peak_layers,
        structure_layers=structure_layers,
        memory_norm=True,
        prior_skips_reader=True,
    )
    initial_state = None
    if initialize_from is not None:
        if not decoders.exists(initialize_from) or decoders.prior(initialize_from) is None:
            raise typer.BadParameter(f"no prior {initialize_from!r} in {decoders.directory}")
        if decoders.trained_on_everything(initialize_from) and not everything:
            raise typer.BadParameter(
                f"the prior {initialize_from} was trained on everything: it continues only on a corpus built with "
                "--everything"
            )
        first_leg = decoders.load(initialize_from, torch.device("cpu"))
        if first_leg.config.vocabulary != network_config.vocabulary:
            raise typer.BadParameter(f"the prior {initialize_from}'s vocabulary is not the corpus {corpus}'s")
        network_config = first_leg.config
        initial_state = first_leg.state_dict()
    config = PriorTrainingConfig(
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        evaluate_every=evaluate_every,
        adam_beta2=adam_beta2,
        weight_decay=weight_decay,
        seed=seed,
    )
    arrays = corpora.arrays(corpus, network_config.max_tokens)
    typer.echo(f"{len(arrays.tokens)} structures of {corpus} read in {_seconds(started)}")
    tuning = _tuning_arrays(app_settings, network_config, source)
    typer.echo(f"{len(tuning.tokens)} tuning structures to measure on (every token known)")
    schedule = DecoderTrainingConfig(
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        evaluate_every=evaluate_every,
        structure_only_share=1.0,
        hidden_share=1.0,
        peak_dropout=0.0,
        tuning_share=0.0,
    )
    prior = {
        "corpus": corpus,
        "config": config.model_dump(mode="json"),
        "groups": summary[CORPUS_GROUPS_KEY],
        "initialized_from": initialize_from,
    }
    # Review B6: the prior names its code and its corpus as the other networks name their code and training file.
    provenance = prior_trained_from(corpora, corpus)
    network, measurements = StructurePriorTrainer(network_config, config, default_device()).train(
        arrays,
        tuning,
        lambda kept, measured: decoders.save(
            name, kept, schedule, measured, everything, prior, trained_from=provenance
        ),
        keep_last=everything,
        initial_state=initial_state,
    )
    directory = decoders.save(name, network, schedule, measurements, everything, prior, trained_from=provenance)
    for measurement in measurements:
        typer.echo(
            f"  step {measurement.step}: training loss {measurement.training_loss:.4f}, {_tuning(measurement)}"
        )
    measured = [measurement for measurement in measurements if measurement.tuning_loss is not None]
    kept = (
        min(measured, key=lambda measurement: measurement.tuning_loss)
        if measured and not everything
        else measurements[-1]
    )
    typer.echo(f"Saved {directory}: the weights of step {kept.step}, in {_seconds(started)}")


def prior_trained_from(corpora: StructureCorpusRepository, corpus: str) -> dict:
    """What a prior's `model.json` says of the code and the data that trained it (review B6): the commit, and the hash
    of the corpus' structures, which are all a prior reads. Example: `{"code": "3f2a91c", "supplements": {"corpus
    all-2026-11": {"file": "structures.parquet", "sha256": "5d…"}}}`."""
    return trained_from(None, {f"corpus {corpus}": corpora.structures_path(corpus)})


def _pretrain_bit_stream(
    app_settings: AppSettings,
    name: str,
    corpus: str,
    initialize_from: str | None,
    source: str,
    config: BitStreamTrainingConfig,
    resume: bool,
    stop_at: int | None,
    device: torch.device,
) -> None:
    started = time.perf_counter()
    decoders = StructureDecoderRepository(app_settings.data_dir)
    corpora = StructureCorpusRepository(app_settings.data_dir)
    if initialize_from is None or not decoders.exists(initialize_from) or decoders.prior(initialize_from) is None:
        raise typer.BadParameter("--bits-stream starts from a prior: name one with --initialize-from")
    if not corpora.exists(corpus):
        raise typer.BadParameter(f"no structure corpus {corpus!r} in {corpora.directory}: run decoder corpus first")
    everything = corpora.trained_on_everything(corpus)
    if decoders.trained_on_everything(initialize_from) and not everything:
        raise typer.BadParameter(f"the prior {initialize_from} was trained on everything: it is for Kaggle only")
    checkpoints = decoders.checkpoint_directory(name)
    if not resume and (decoders.directory / name).exists():
        raise typer.BadParameter(
            f"a decoder {name!r} exists in {decoders.directory}: choose another name or --resume"
        )
    try:
        about = corpora.bits_about(corpus)
    except FileNotFoundError as error:
        raise typer.BadParameter(str(error)) from error
    prior = decoders.load(initialize_from, torch.device("cpu"))
    if prior.config.vocabulary != tuple(corpora.summary(corpus)[CORPUS_VOCABULARY]):
        raise typer.BadParameter(f"the prior {initialize_from}'s vocabulary is not the corpus {corpus}'s")
    try:
        network = bit_stream_network(prior, about)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    torch.manual_seed(config.seed)
    arrays = corpora.arrays(corpus, network.config.max_tokens)
    bits = corpora.bits(corpus)
    if len(bits.bits) != len(arrays.tokens):
        raise typer.BadParameter(f"the corpus {corpus}'s bits hold {len(bits.bits)} rows for {len(arrays.tokens)}")
    typer.echo(f"{len(arrays.tokens)} structures of {corpus} and their bits read in {_seconds(started)}")
    measured = read_measured(checkpoints)
    if measured is None:
        if resume:
            raise typer.BadParameter(f"no measured structures in {checkpoints}: nothing to resume")
        molecules, measured = [], []
        if not everything:
            try:
                far = _far_solution(app_settings, source)
            except ValueError as error:
                # Files without far tuning structures (a test's): nothing to choose by, the last weights are kept.
                typer.echo(f"No far tuning structures to measure on ({error}): the last weights are kept")
                far = []
            molecules, measured = [molecule for molecule, _ in far], [smiles for _, smiles in far]
        write_measured(checkpoints, molecules, measured)
    measure_set = bit_measure_set(network.config, measured, bits, arrays, config.seed) if measured else None
    typer.echo(
        f"{0 if measure_set is None else len(measure_set.structures.tokens)} far tuning structures measured "
        f"(of {len(measured)}), in {_seconds(started)}"
    )
    inputs = {
        "prior": f"{initialize_from}:{decoders.weights_hash(initialize_from)}",
        "corpus": f"{corpus}:{content_fingerprint(corpora.summary(corpus))}",
        "corpus_bits": about["bits_sha256"],
        "measured": content_fingerprint(measured),
    }
    schedule = DecoderTrainingConfig(
        steps=config.steps,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        evaluate_every=config.evaluate_every,
        structure_only_share=1.0,
        hidden_share=config.hidden_share,
        peak_dropout=0.0,
        tuning_share=0.0,
    )

    def described(measurements) -> dict:
        return {
            "corpus": corpus,
            "config": config.model_dump(mode="json"),
            "groups": corpora.summary(corpus)[CORPUS_GROUPS_KEY],
            "initialized_from": initialize_from,
            "bit_stream": {
                "corpus_bits": about["bits_sha256"],
                "measured_structures": len(measured),
                "measurements": [measurement.model_dump(mode="json") for measurement in measurements],
            },
        }

    def keep(kept_network: StructureDecoderNetwork, measurements) -> None:
        decoders.save(
            name, kept_network, schedule, _decoder_measurements(measurements), everything, described(measurements)
        )

    trainer = BitStreamPriorTrainer(
        TrainingCheckpointRepository(checkpoints), network, config, device, inputs, code_version(ROOT_DIR)
    )
    try:
        result = trainer.fit(
            BitCorpus(arrays=arrays, bits=bits.bits, formula_codes=bits.formula_codes),
            measure_set,
            resume,
            stop_at,
            keep,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    for measurement in result.measurements:
        shown = ", ".join(f"{key} {value:.3f}" for key, value in measurement.log_probabilities.items())
        typer.echo(
            f"  step {measurement.step}: training loss {measurement.training_loss:.4f}; {shown or 'not measured'}"
        )
    if result.stopped:
        typer.echo(f"Stopped with a checkpoint in {checkpoints} in {_seconds(started)}; --resume goes on")
        return
    network.load_state_dict(result.kept_state)
    directory = decoders.save(
        name,
        network,
        schedule,
        _decoder_measurements(result.measurements),
        everything,
        described(result.measurements),
    )
    typer.echo(f"Saved {directory}: the weights of step {result.kept_step}, in {_seconds(started)}")


def _decoder_measurements(measurements) -> list[DecoderMeasurement]:
    """A bit-stream training's measurements as a decoder's description lists them: the step and the training loss;
    the far structures' log-probabilities are in the description's `prior.bit_stream`."""
    return [
        DecoderMeasurement(
            step=measurement.step,
            training_loss=measurement.training_loss,
            tuning_loss=None,
            tuning_loss_formula_alone=None,
        )
        for measurement in measurements
    ]


def _far_solution(app_settings: AppSettings, source: str) -> list[tuple[str, str]]:
    """The far tuning structures (`t3-far`) as (molecule, true SMILES), in the molecules' order."""
    repository = CompetitionDataRepository(app_settings.data_dir)
    training_structures = repository.read_training_structures()
    adducts = repository.read_training_adducts()
    connectivity_keyer = ConnectivityKeyer()
    training_table = structure_table(training_structures)
    without_validation = NoveltySplitter(connectivity_keyer, source).split(
        training_structures, training_table, [NoveltyProtocol.P2]
    )[NoveltyProtocol.P2]
    (split,) = _reach_splits(
        connectivity_keyer, training_structures, adducts, training_table, without_validation, [FAR_CLASS_3_SPLIT]
    )
    return sorted(split.solution.items())


def _tuning_arrays(
    app_settings: AppSettings, network_config: StructureDecoderConfig, source: str
) -> StructureArrays:
    """The tuning structures (the exam's) a prior is measured on, each in the network's vocabulary; one with a token
    it doesn't know, or too long, is left out."""
    repository = CompetitionDataRepository(app_settings.data_dir)
    training_structures = repository.read_training_structures()
    adducts = repository.read_training_adducts()
    connectivity_keyer = ConnectivityKeyer()
    library_rows = (
        NoveltySplitter(connectivity_keyer, source)
        .split(training_structures, structure_table(training_structures), [NoveltyProtocol.P2])[NoveltyProtocol.P2]
        .library_rows
    )
    tuning_keys = TuningExamSplitter(connectivity_keyer, TuningExamConfig()).tuning_structure_keys(
        training_structures, adducts, library_rows
    )
    distinct = training_structures.drop_duplicates(STRUCTURE_KEY).set_index(STRUCTURE_KEY)
    descriptions = structure_descriptions([str(distinct.loc[key, SMILES]) for key in sorted(tuning_keys)])
    vocabulary = StructureVocabulary(network_config.vocabulary)
    readable = readable_structures(descriptions, network_config.max_tokens, network_config.vocabulary)
    kept = [description for description, ok in zip(descriptions, readable, strict=True) if ok]
    tokens = np.zeros((len(kept), network_config.max_tokens + 2), dtype=np.int16)
    for row, description in enumerate(kept):
        numbers = vocabulary.numbers(description)
        tokens[row, : len(numbers)] = numbers
    return StructureArrays(
        tokens=tokens,
        heavy_atoms=np.array([description.heavy_atoms for description in kept], dtype=np.int16).reshape(
            len(kept), len(BUDGET_ELEMENTS) + 1
        ),
        hydrogens=np.array([description.hydrogens for description in kept], dtype=np.int16),
        groups=np.zeros(len(kept), dtype=np.int8),
    )


FAR_TIMSTOF_PANEL = "t3-far-timstof"


# confirmation cell `s-public.nowhere`: the writer's filter reads the candidate database, never PubChem.


def _measurement_device(device: str | None) -> torch.device:
    return torch.device(device) if device else default_device()


def _reach_splits(
    connectivity_keyer: ConnectivityKeyer,
    training_structures: pd.DataFrame,
    adducts: np.ndarray,
    training_table: pd.DataFrame,
    without_validation: ValidationSplit,
    names: Sequence[str],
) -> list[ValidationSplit]:
    fingerprinter = StructureFingerprinter()
    exam_names = [name for name in names if name != FAR_TIMSTOF_PANEL]
    exam = TuningExamSplitter(connectivity_keyer, TuningExamConfig(), structure_fingerprinter=fingerprinter)
    built = {
        split.name: split
        for split in (
            exam.split(training_structures, adducts, training_table, without_validation, exam_names)
            if exam_names
            else []
        )
    }
    if FAR_TIMSTOF_PANEL in names:
        uncapped = TuningExamSplitter(
            connectivity_keyer, TuningExamConfig(molecules=UNCAPPED), structure_fingerprinter=fingerprinter
        )
        timstof = uncapped.split(
            training_structures, adducts, training_table, without_validation, [CLASS_3_TIMSTOF_SPLIT]
        )[0]
        library = training_structures.loc[np.sort(without_validation.library_rows)]
        far = set(uncapped.far_structure_keys(list(timstof.true_structure_keys.values()), library))
        kept_molecules = [m for m, key in timstof.true_structure_keys.items() if key in far]
        built[FAR_TIMSTOF_PANEL] = timstof.model_copy(
            update={
                "name": FAR_TIMSTOF_PANEL,
                "molecule_rows": {m: timstof.molecule_rows[m] for m in kept_molecules},
                "solution": {m: timstof.solution[m] for m in kept_molecules},
                "true_structure_keys": {m: timstof.true_structure_keys[m] for m in kept_molecules},
            }
        )
    return [built[name] for name in names]


# A finished structure's row (`--keep-finished`): `true` marks the true structure's row in this order (its first
# spelling); `same_key` every row with the true structure's key, so a reading that orders them otherwise
# (`decoder keep-rules`) finds it; `formula` and `formula_place` (from 1) the hypothesis that wrote it at its best;
# `novel` whether it passes the written group's filter (`novel_matches`: no structure of the split's database, the
# mass fits, the first spelling of its key in this order), None where the reach has no database (`--kept-run`).

# (or as many as are written for), each with its probability (NaN but for a learned ranker), whether it is written
# for and whether it is the true formula.


def walked(
    descriptions: Sequence[StructureDescription], vocabulary: Sequence[str], workers: int
) -> list[TruePathWalk]:
    """Each structure's own tokens walked under the action limiter, every rule on but the connections (which these
    walks make), on `workers` processes when there are many."""
    return walked_tokens(
        [(description.tokens, description.smiles) for description in descriptions], vocabulary, workers
    )


def walked_tokens(
    structures: Sequence[tuple[tuple[str, ...], str]], vocabulary: Sequence[str], workers: int
) -> list[TruePathWalk]:
    """`walked` of structures given as their tokens and their SMILES."""
    walk = partial(_walked, vocabulary=tuple(vocabulary))
    if len(structures) < PARALLEL_FROM:
        return walk(structures)
    jobs = [structures[first : first + WALKED_AT_A_TIME] for first in range(0, len(structures), WALKED_AT_A_TIME)]
    with Pool(workers) as pool:
        return [walked_structure for part in pool.map(walk, jobs) for walked_structure in part]


def _walked(structures: list[tuple[tuple[str, ...], str]], vocabulary: tuple[str, ...]) -> list[TruePathWalk]:
    """One worker's walks: each structure's tokens under the formula of its SMILES."""
    atom_kinds = atom_kinds_of(vocabulary)
    rules = ALL_RULES - {LimiterRule.CONNECTIONS}
    return [
        walk_true_path(tokens, FormulaHypothesis.of_structure(smiles), atom_kinds, rules=rules)
        for tokens, smiles in structures
    ]


def _seconds(started: float) -> str:
    return f"{time.perf_counter() - started:.0f} s"


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
