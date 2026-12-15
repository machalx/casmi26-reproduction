"""CASMI forward."""

import fcntl
import json
import logging
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import torch
import typer
from rdkit import rdBase

from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_table import EXACT_MASS, structure_table
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.mass import exact_mass
from src.chem.scorer_identity import scorer_identities, twins_of
from src.chem.structure_edit import StructureEditor
from src.chem.structure_fragments import CHARGE_CARRIER
from src.common.code_version import code_version
from src.common.content_hash import file_sha256

RESUME_EXIT_CODE = 75
from src.common.log import configure_logging
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.common.settings import AppSettings
from src.common.training_provenance import (
    KEEP_STEP_HELP,
    TRAINED_FROM_KEY,
    TRAINING_REVIEW_KEY,
    TUNING_TAUTOMERS_HELP,
    trained_from,
)
from src.evaluation.datamodels import TuningExamConfig
from src.evaluation.public_references import supplement_names, supplement_path, trainable_supplement_rows
from src.evaluation.repository.kept_pool_repository import KeptMolecule, KeptPoolRepository
from src.evaluation.tuning_exam import TuningExamSplitter
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE, NoveltyProtocol, NoveltySplitter
from src.forward.condition_grid import GRIDS, ConditionGrid
from src.forward.datamodels import (
    GENERATOR_ADDUCTS,
    ForwardTrainingConfig,
    FragmentGeneratorConfig,
    MatchConfig,
    WrongStructureQuota,
)
from src.forward.isomers import EditSiblings, edit_siblings, formulas
from src.forward.network import FragmentGeneratorNetwork
from src.forward.predictor import FragmentGeneratorPredictor
from src.forward.record_build import MADE_AT_ONCE, made_records, preparing_pool
from src.forward.record_maker import FINGERPRINT_BITS, KEPT_IONS, RecordMaker, StructurePreparer
from src.forward.record_plan import SKELETON, TRAINED, drawn, identified, joined_sources, sorted_plan, trained_flags
from src.forward.record_plan import SOURCE as PLAN_SOURCE
from src.forward.record_verification import census_counts, record_problems, table_census
from src.forward.repository.fold_table_repository import FoldTableRepository
from src.forward.repository.fragment_generator_repository import (
    CHECKPOINT_KEY,
    EVERYTHING_KEY,
    FOLDS_KEY,
    HELD_OUT_KEY,
    KEPT_STEP_KEY,
    SNAPSHOT_OF_KEY,
    WIDE_HELD_OUT_KEY,
    FragmentGeneratorRepository,
    selection_keys,
)
from src.forward.repository.isomer_table_repository import IsomerTableRepository
from src.forward.repository.synthetic_record_repository import (
    CHECK_KEY,
    RECORD_FORMAT,
    SHARD_ROWS,
    RecordStore,
    SyntheticRecordRepository,
    shard_file,
    store_name,
)
from src.forward.repository.synthetic_record_repository import EVERYTHING_KEY as RECORD_EVERYTHING_KEY
from src.forward.snapshot import (
    GeneratorSnapshot,
    SnapshotError,
    carried_provenance,
    held_out_lists,
    keys_hash,
    snapshot_network,
    sweep_snapshot,
    training_snapshot,
)
from src.forward.structure_folds import fold_structures, fold_training_keys
from src.forward.sweep import HELD_STRUCTURES, NATURAL_WIDE, SEED_17, SWEEPS_DIR
from src.forward.trainer import ForwardFitResult, FragmentGeneratorTrainer
from src.forward.training_data import (
    joined_training_spectra,
    kept_training_spectra,
    training_spectra,
    wrong_structure_table,
)
from src.forward.training_examples import (
    ExampleBuilder,
    ExampleStream,
    TrainingSpectra,
    held_out_batches,
    mass_band,
    over_limit_batches,
)
from src.graph.datamodels import GraphEncoderConfig
from src.graph.network import GraphEncoderNetwork
from src.spectra.datamodels import AcquisitionConditions, Spectrum
from src.spectra.peak_list_copies import TRAINING_COPIES_HELP, training_file_signatures
from src.spectra.precursor_agreement import (
    OFF_PRECURSOR_DA,
    OFF_PRECURSOR_DA_HELP,
    OFF_PRECURSOR_HELP,
    off_precursor,
)
from src.spectra.repository.competition_data_repository import (
    COLLISION_ENERGIES,
    ENERGY_UNIT,
    INSTRUMENT,
    SMILES,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)

logger = logging.getLogger(__name__)
app = typer.Typer(add_completion=False, no_args_is_help=True)
# Molecules whose candidates' features the generator holds at once (about 1 GB for whole pools).

HELD_OUT_BATCH = 32
UNLIMITED_FRAGMENTS = 10**9

# held-out structures every later generator is then measured on, whatever its own training seed.
HELD_OUT_SEED = 17


@app.callback()
def forward() -> None:
    pass


@app.command()
def train(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The generator's name: the directory it is saved in.")],
    steps: Annotated[int, typer.Option(min=1, help="Training steps.")] = ForwardTrainingConfig().steps,
    batch_size: Annotated[int, typer.Option(min=1, help="Spectra a step.")] = ForwardTrainingConfig().batch_size,
    learning_rate: Annotated[float, typer.Option(help="The largest learning rate.")] = (
        ForwardTrainingConfig().learning_rate
    ),
    warmup_steps: Annotated[int, typer.Option(min=0, help="Steps of rising learning rate.")] = (
        ForwardTrainingConfig().warmup_steps
    ),
    evaluate_every: Annotated[int, typer.Option(min=1, help="Steps between measurements.")] = (
        ForwardTrainingConfig().evaluate_every
    ),
    within_bonds: Annotated[
        int | None, typer.Option(help="Limit the graph encoder's attention to atoms within this many bonds.")
    ] = None,
    wrong_structures: Annotated[
        str | None,
        typer.Option(help="An isomer table of `forward isomers`: train with L_rank against its structures."),
    ] = None,
    rank_from_step: Annotated[int, typer.Option(min=0, help="The step L_rank joins at.")] = (
        ForwardTrainingConfig().rank_from_step
    ),
    initialize_from: Annotated[
        str | None, typer.Option(help="A saved generator to start from (a fine-tune).")
    ] = None,
    seed: Annotated[int, typer.Option(min=0, help="Weight initialization and training draws.")] = 0,
    workers: Annotated[int, typer.Option(min=1, help="Loader processes that make the batches.")] = 10,
    max_spectra: Annotated[
        int | None, typer.Option(help="Read at most this many training spectra (a pace run).")
    ] = None,
    everything: Annotated[
        bool,
        typer.Option(
            help="Train on every structure, the validation and tuning ones included, nothing held out, the last "
            "weights kept: a network for Kaggle only, refused by every local score."
        ),
    ] = False,
    folds: Annotated[
        str | None,
        typer.Option(help="A fold table of `forward folds`: train without --fold's structures (a fold generator)."),
    ] = None,
    fold: Annotated[int | None, typer.Option(min=0, help="The fold left out, with --folds.")] = None,
    resume: Annotated[bool, typer.Option(help="Go on from the run's last checkpoint.")] = False,
    minutes: Annotated[
        float | None,
        typer.Option(help="Train at most this long, then write a checkpoint and stop: --resume goes on."),
    ] = None,
    gpu_lock: Annotated[
        Path | None,
        typer.Option(
            help="Take this lock file once the data are read, for this stretch of training (run without flock)."
        ),
    ] = None,
    leave_out_off_precursor: Annotated[
        bool, typer.Option("--leave-out-off-precursor", help=OFF_PRECURSOR_HELP)
    ] = False,
    off_precursor_da: Annotated[float, typer.Option(min=0.0, help=OFF_PRECURSOR_DA_HELP)] = OFF_PRECURSOR_DA,
    leave_out_training_copies: Annotated[
        bool,
        typer.Option("--leave-out-training-copies/--keep-training-copies", help=TRAINING_COPIES_HELP),
    ] = True,
    held_out_seed: Annotated[
        int,
        typer.Option(
            help="The seed that draws the held-out structures the weights are kept by, and the one spectrum each is "
            "measured on (review B3): a seed of its own, so that two training seeds are measured on the same "
            "structures. 17 gives fg-s1-a's 2,000; until 2026-11-26 the training seed drew them, so --held-out-seed "
            "SEED reproduces a generator stored before."
        ),
    ] = HELD_OUT_SEED,
    leave_out_tuning_tautomers: Annotated[
        bool,
        typer.Option("--leave-out-tuning-tautomers/--train-on-tuning-tautomers", help=TUNING_TAUTOMERS_HELP),
    ] = True,
    keep_step: Annotated[int | None, typer.Option(min=1, help=KEEP_STEP_HELP)] = None,
    max_fragments: Annotated[
        int,
        typer.Option(
            min=1,
            help="A training structure with more fragments than this is left out of training (review B1: an arm may "
            "lift it; the held-out reading scores the structures over it apart, as prediction does).",
        ),
    ] = ForwardTrainingConfig().max_fragments,
    supplement: Annotated[
        list[str] | None,
        typer.Option(
            help="this model: also train on a public library's spectra of the generator's adducts (enveda-zenodo, msnlib, gnps, mona; repeat or comma-separate for several): the rows `trainable_supplement_rows` gives, without those of validation or tuning structures or their tautomers except with --everything. The held-out structures stay the training file's draw, and a library's spectra of them are left out."
        ),
    ] = None,
) -> None:
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    repository = FragmentGeneratorRepository(app_settings.data_dir)
    try:
        supplements = supplement_names(supplement or ())
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    # Review B13 is the default: a supplement's copies of a training spectrum are left out. Nothing to do without one.
    leave_out_training_copies = leave_out_training_copies and bool(supplements)
    if keep_step is not None and keep_step > steps:
        raise typer.BadParameter(f"--keep-step {keep_step} is past the training's {steps} steps")
    if supplements and (folds is not None or max_spectra is not None):
        raise typer.BadParameter("--supplement adds spectra the fold tables and a pace run do not cover")
    if (folds is None) != (fold is None):
        raise typer.BadParameter("--folds and --fold go together")
    if folds is not None and everything:
        raise typer.BadParameter("a fold generator is never trained on everything")
    if repository.exists(name):
        raise typer.BadParameter(f"the fragment generator {name!r} exists: train under another name")
    checkpoints = TrainingCheckpointRepository(repository.checkpoint_directory(name))
    if checkpoints.exists() and not resume:
        raise typer.BadParameter(f"{checkpoints.directory} holds a checkpoint: --resume goes on from it")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training_config = ForwardTrainingConfig(
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        evaluate_every=evaluate_every,
        seed=seed,
        wrong_structures=WrongStructureQuota() if wrong_structures else None,
        rank_from_step=rank_from_step,
        max_fragments=max_fragments,
        **({"held_out_structures": 0} if everything else {}),
    )
    if initialize_from is not None:
        network = repository.load(initialize_from, torch.device("cpu"))
        generator_config = network.config
    else:
        generator_config = FragmentGeneratorConfig(graph=GraphEncoderConfig(within_bonds=within_bonds))
        network = FragmentGeneratorNetwork(GraphEncoderNetwork(generator_config.graph), generator_config)
    data_repository = CompetitionDataRepository(app_settings.data_dir)
    fold_provenance = None
    if everything:
        rows, tuning, validation = _everything_rows(data_repository)
        typer.echo("--everything: every structure is trained on, the validation and tuning ones included")
    else:
        rows, tuning, validation = _allowed_rows(data_repository)
        if folds is not None:
            rows, fold_provenance = _fold_rows(app_settings, data_repository, rows, folds, fold)
            typer.echo(
                f"fold generator: without fold {fold} of {folds} and every tautomer of a validation or tuning "
                f"structure, {len(rows)} spectra"
            )
    spectra, report = training_spectra(data_repository, rows, tuning, validation, max_spectra)
    for line in report:
        typer.echo(line)
    # The held-out structures are drawn among the training file's alone, as without a supplement, so that a
    # generator trained with one is measured on the same structures as its control; and by a seed of their own
    # (review B3), so that two training seeds are measured on the same structures too.
    rng = np.random.default_rng(held_out_seed)
    structures = rng.permutation(len(spectra.structure_smiles))
    held_out_keys = spectra.structure_keys[structures[: training_config.held_out_structures]]
    # Review B7: a tuning structure's tautomer under another key is that structure for the scorer. It stays where
    # the draw put it (the held-out structures do not move) and is never trained on. A fold generator's rows are
    # already without them, and with --everything nothing is set aside.
    twin_keys: set[str] = set()
    if leave_out_tuning_tautomers and not everything and folds is None:
        twin_keys = tuning_twin_keys(data_repository, spectra, tuning, workers)
        typer.echo(
            f"--leave-out-tuning-tautomers: {len(twin_keys)} training structures are a tuning structure's tautomer "
            f"and are not trained on ({_seconds(started)})"
        )
    supplement_counts = {}
    if supplements:
        spectra, supplement_counts = _with_supplements(
            app_settings,
            supplements,
            spectra,
            len(data_repository.read_training_adducts()),
            tuning,
            validation,
            everything,
            set(held_out_keys.astype(str)),
            training_signatures=training_file_signatures(app_settings.data_dir)
            if leave_out_training_copies
            else None,
        )
        position = {key: code for code, key in enumerate(spectra.structure_keys)}
        held_out_positions = np.array([position[key] for key in held_out_keys], dtype=np.int64)
        others = np.setdiff1d(np.arange(len(spectra.structure_keys)), held_out_positions)
        structures = np.concatenate([held_out_positions, rng.permutation(others)])
    typer.echo(f"read in {_seconds(started)}")
    wrong = None
    if wrong_structures is not None:
        wrong = wrong_structure_table(app_settings.data_dir, wrong_structures, spectra)
        typer.echo(
            f"wrong structures {wrong_structures}: groups for {wrong.structures_with(1)} structures by PubChem, "
            f"{wrong.structures_with(0)} by the library, {wrong.structures_with(2)} by COCONUT, "
            f"{wrong.structures_with(3)} by edits"
        )
    quota = training_config.wrong_structures
    builder = ExampleBuilder(
        spectra,
        generator_config,
        MatchConfig(),
        training_config.max_fragments,
        wrong,
        () if quota is None else (quota.library, quota.pubchem_drawn, quota.coconut, quota.edits),
    )
    held_out, trained = (
        structures[: training_config.held_out_structures],
        structures[training_config.held_out_structures :],
    )
    if twin_keys:
        trained = trained[~pd.Series(spectra.structure_keys[trained]).isin(twin_keys).to_numpy()]
    held_out_set = held_out_batches(builder, np.sort(held_out), HELD_OUT_BATCH, held_out_seed)
    # Review B1: the held-out match by mass band, and of the held-out structures over the fragment limit, scored with
    # every fragment as prediction scores them. Readings only: no step and no kept weight moves.
    held_out_bands = {int(s): mass_band(exact_mass(str(spectra.structure_smiles[s]))) for s in held_out}
    over_limit_set = over_limit_batches(
        builder,
        ExampleBuilder(spectra, generator_config, MatchConfig(), UNLIMITED_FRAGMENTS),
        np.sort(held_out),
        held_out_seed,
        HELD_OUT_BATCH * training_config.max_fragments,
    )
    typer.echo(
        f"held out by mass band: {_band_counts(held_out_bands, held_out_set.group_structures)}; over the limit of "
        f"{training_config.max_fragments} fragments, scored apart: "
        f"{_band_counts(held_out_bands, over_limit_set.group_structures)}"
    )
    typer.echo(
        f"{len(trained)} training structures, {len(held_out)} held out ({held_out_set.row_count} "
        f"candidate rows); {sum(p.numel() for p in network.parameters()) / 1e6:.1f}M parameters, on {device}"
    )

    training_builder, off_count = builder, None
    if leave_out_off_precursor:
        # Review B9: a training structure's spectra more than --off-precursor-da from their label are left out, a
        # structure left without a spectrum is not drawn; the held-out structures and their spectra stay as they were.
        off = off_precursor(
            spectra.structure_smiles[spectra.structure_codes],
            spectra.adducts,
            spectra.precursor_mzs,
            daltons=off_precursor_da,
        ) & ~np.isin(spectra.structure_codes, held_out)
        off_count = int(off.sum())
        kept = kept_training_spectra(spectra, ~off)
        training_builder = ExampleBuilder(
            kept,
            generator_config,
            MatchConfig(),
            training_config.max_fragments,
            wrong,
            () if quota is None else (quota.library, quota.pubchem_drawn, quota.coconut, quota.edits),
        )
        with_spectrum = np.bincount(kept.structure_codes, minlength=len(spectra.structure_smiles)) > 0
        typer.echo(
            f"--leave-out-off-precursor: {off_count} training spectra more than {off_precursor_da:g} Da off left "
            f"out, {int((~with_spectrum[trained]).sum())} training structures left without a spectrum"
        )
        trained = trained[with_spectrum[trained]]

    def stream(first_step: int):
        return iter(
            torch.utils.data.DataLoader(
                ExampleStream(training_builder, trained, batch_size, seed, first_step),
                batch_size=None,
                num_workers=workers,
                persistent_workers=True,
                prefetch_factor=2,
                pin_memory=device.type == "cuda",
            )
        )

    trained_from_files = trained_from(
        data_repository.train_path,
        {library: supplement_path(app_settings.data_dir, library) for library in supplements},
    )
    inputs = {
        "training_structures": keys_hash(spectra.structure_keys[np.sort(trained)]),
        "held_out_structures": keys_hash(spectra.structure_keys[np.sort(held_out)]),
        "initialized_from": f"{initialize_from}:{repository.weights_hash(initialize_from)}"
        if initialize_from
        else "",
        "wrong_structures": wrong_structures or "",
        "folds": json.dumps(fold_provenance, sort_keys=True) if fold_provenance else "",
        **({"supplements": json.dumps(supplement_counts, sort_keys=True)} if supplement_counts else {}),
        **({"left_out_off_precursor": str(off_count)} if off_count is not None else {}),
        **({"keep_step": str(keep_step)} if keep_step is not None else {}),
    }
    trainer = FragmentGeneratorTrainer(
        checkpoints,
        network,
        training_config,
        device,
        inputs,
        code_version(Path(__file__).resolve().parent.parent),
        held_out_bands=held_out_bands,
        over_limit=over_limit_set,
    )
    with _held(gpu_lock if device.type == "cuda" else None):
        typer.echo(f"training from step {checkpoints.latest()['step'] if resume else 0} ({_seconds(started)})")
        try:
            result = trainer.fit(
                stream,
                held_out_set,
                resume=resume,
                stop_after_seconds=60 * minutes if minutes else None,
                keep_step=keep_step,
            )
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
        if device.type == "cuda":
            typer.echo(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    end_of_stretch(result, checkpoints.directory)
    measurements = result.measurements
    network.load_state_dict(result.best_state)
    directory = repository.save(
        name,
        network,
        training_config,
        measurements,
        {
            "initialized_from": initialize_from,
            "wrong_structures": wrong_structures,
            HELD_OUT_KEY: [str(k) for k in spectra.structure_keys[held_out]],
            **({EVERYTHING_KEY: True} if everything else {}),
            **({FOLDS_KEY: fold_provenance} if fold_provenance else {}),
            **({"supplements": supplement_counts} if supplement_counts else {}),
            TRAINED_FROM_KEY: trained_from_files,
            TRAINING_REVIEW_KEY: {
                "held_out_seed": held_out_seed,
                "tuning_tautomers": {"left_out_structures": len(twin_keys)}
                if leave_out_tuning_tautomers and not everything
                else "trained on",
                "keep_step": keep_step,
            },
        },
    )
    if keep_step is not None:
        typer.echo(f"Saved {directory}: the weights of step {keep_step} (--keep-step) ({_seconds(started)})")
        return
    if not measurements:
        typer.echo(f"Saved {directory}: trained on everything, the last weights ({_seconds(started)})")
        return
    # Weights are compared at the same loss: with wrong structures, only once L_rank has joined (as the trainer keeps
    # them).
    comparable = [m for m in measurements if wrong_structures is None or m.step > rank_from_step] or measurements
    best = min(comparable, key=lambda m: m.held_out_loss)
    typer.echo(
        f"Saved {directory}: best held-out step {best.step}, match {best.held_out_match:.4f} ({_seconds(started)})"
    )
    typer.echo(f"  by mass band: {best.held_out_match_by_band}; over the limit: {best.over_limit_match_by_band}")


SNAPSHOT_SOURCES = "sweep:SWEEP/CONTENDER[@STEP] or training:RUN[@STEP|@kept]"


def _contender_snapshot(
    app_settings: AppSettings, argument: str
) -> tuple[GeneratorSnapshot, dict[str, np.ndarray]]:
    """A sweep contender's checkpoint (`SWEEP/CONTENDER`: the last one; `@STEP`: the one kept at that step) and the
    structures the contender was read on, by the kind of held structure. The structures read are the same at every
    step, so any of its kept scores names them."""
    place, _, at = argument.partition("@")
    folder = app_settings.data_dir / SWEEPS_DIR / place
    path = folder / (f"checkpoint-{int(at):06d}.pt" if at.isdigit() else "checkpoint.pt")
    if place.count("/") != 1 or (at and not at.isdigit()):
        raise typer.BadParameter(
            f"a sweep's checkpoint is SWEEP/CONTENDER or SWEEP/CONTENDER@STEP, not {argument!r}"
        )
    if not path.exists():
        raise typer.BadParameter(f"no checkpoint of the contender {argument} at {path}")
    found = sweep_snapshot(torch.load(path, map_location="cpu", weights_only=False))
    if at and found.step != int(at):
        raise typer.BadParameter(f"{path} holds step {found.step}, not {at}")
    read: dict[str, np.ndarray] = {}
    for scores_path in sorted(folder.glob("scores-*.npz"))[:1]:
        scores = np.load(scores_path)
        read = {SEED_17: scores["held-out-structures"], NATURAL_WIDE: scores["held-out-wide-structures"]}
    return found, read


def _run_snapshot(repository: FragmentGeneratorRepository, argument: str) -> GeneratorSnapshot:
    """A `forward train` run's checkpoint: the last one (`RUN`), the one of a step (`RUN@STEP`, when it is one of the
    two on disk), or the kept-best weights with the last checkpoint's settings (`RUN@kept`)."""
    run, _, at = argument.partition("@")
    if at not in ("", "kept") and not at.isdigit():
        raise typer.BadParameter(f"a run's checkpoint is RUN, RUN@STEP or RUN@kept, not {argument!r}")
    checkpoints = TrainingCheckpointRepository(repository.checkpoint_directory(run))
    checkpoint = checkpoints.at_step(int(at)) if at.isdigit() else checkpoints.latest()
    if checkpoint is None:
        raise typer.BadParameter(
            f"no checkpoint{f' of step {at}' if at.isdigit() else ''} of {run!r} in {checkpoints.directory}"
        )
    kept = checkpoints.kept() if at == "kept" else None
    if at == "kept" and kept is None:
        raise typer.BadParameter(f"{run!r} has no kept weights in {checkpoints.directory}")
    return training_snapshot(checkpoint, kept)


@app.command()
def snapshot(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The name the generator is stored under: a new one.")],
    source: Annotated[
        str,
        typer.Option(
            "--from",
            help="The checkpoint: sweep:SWEEP/CONTENDER (a sweep contender's last checkpoint), "
            "sweep:SWEEP/CONTENDER@STEP (the one `fg_sweep run --keep-steps` kept at that step), training:RUN (a "
            "`forward train` run's last checkpoint), training:RUN@STEP (its checkpoint of that step, when on disk) "
            "or training:RUN@kept (its kept-best weights).",
        ),
    ],
    held_structures: Annotated[
        Path | None,
        typer.Option(
            help="The table of held structures (`python -m cli.fg_ladder structures`); by default the one of "
            "EXP-fg-retrain's ladder."
        ),
    ] = None,
) -> None:
    app_settings: AppSettings = ctx.obj
    repository = FragmentGeneratorRepository(app_settings.data_dir)
    if repository.exists(name):
        raise typer.BadParameter(f"the fragment generator {name!r} exists: a snapshot is written once")
    if TrainingCheckpointRepository(repository.checkpoint_directory(name)).exists():
        raise typer.BadParameter(
            f"{name!r} is a run with checkpoints: a generator stored there would end the run (it could not resume), "
            "so a snapshot takes another name"
        )
    kind, _, argument = source.partition(":")
    read: dict[str, np.ndarray] | None = None
    try:
        if kind == "sweep" and argument:
            found, read = _contender_snapshot(app_settings, argument)
        elif kind == "training" and argument:
            found = _run_snapshot(repository, argument)
        else:
            raise typer.BadParameter(f"unknown source {source!r}: {SNAPSHOT_SOURCES}")
        network = snapshot_network(found)
        held_out: list[str] = []
        wide: list[str] = []
        if not found.everything:
            held_path = held_structures or app_settings.data_dir / HELD_STRUCTURES
            if not held_path.exists():
                raise typer.BadParameter(f"no table of held structures at {held_path}: run `fg_ladder structures`")
            held_out, wide = held_out_lists(found, pd.read_parquet(held_path), read)
    except SnapshotError as error:
        raise typer.BadParameter(str(error)) from error
    train_path = CompetitionDataRepository(app_settings.data_dir).train_path
    directory = repository.save(
        name,
        network,
        found.training,
        found.measurements,
        {
            **carried_provenance(found),
            HELD_OUT_KEY: held_out,
            **({WIDE_HELD_OUT_KEY: wide} if found.wide_held_out else {}),
            **({EVERYTHING_KEY: True} if found.everything else {}),
            **({"adducts": list(CHARGE_CARRIER), "other_adducts": True} if found.other_adducts else {}),
            SNAPSHOT_OF_KEY: source,
            KEPT_STEP_KEY: found.step,
            CHECKPOINT_KEY: found.made,
            # The code is the training's, as the checkpoint names it. The training file's hash is read now (no
            # checkpoint keeps it), and the commit that stored the snapshot is beside it.
            TRAINED_FROM_KEY: {
                **trained_from(train_path if train_path.exists() else None),
                "code": found.made["code"],
                "stored_by": code_version(Path(__file__).resolve().parent.parent),
            },
        },
    )
    typer.echo(
        f"Saved {directory}: the weights of {source} after {found.step} steps, "
        f"{sum(p.numel() for p in network.parameters()) / 1e6:.1f}M parameters, loss channels "
        f"{', '.join(found.network.channel_losses) or 'none'}; held out: {len(held_out)} structures of seed 17"
        + (f" and {len(wide)} natural products of the wide readout" if found.wide_held_out else "")
        + ("; trained on everything, never scored locally" if found.everything else "")
    )


def tuning_twin_keys(
    repository: CompetitionDataRepository, spectra: TrainingSpectra, tuning: set[str], workers: int
) -> set[str]:
    """The keys of the generator's structures that are a tuning structure's tautomer: the same connectivity key under
    another `inchikey14` (review B7; 52 structures with 798 spectra among `fg-s1-a`'s)."""
    training = repository.read_training_structures().drop_duplicates(STRUCTURE_KEY)
    tuning_smiles = training[training[STRUCTURE_KEY].isin(tuning)][SMILES].astype(str).tolist()
    own = [str(smiles) for smiles in spectra.structure_smiles]
    anchors = np.arange(len(own), len(own) + len(tuning_smiles))
    twins = twins_of(scorer_identities(own + tuning_smiles, anchors, workers), anchors)
    return {str(key) for key in spectra.structure_keys[twins[twins < len(own)]]}


def _band_counts(bands: dict[int, str], structures: list[np.ndarray]) -> dict[str, int]:
    """How many of a held-out set's structures fall in each mass band."""
    found = pd.Series([bands.get(int(s), "unknown") for batch in structures for s in batch], dtype=object)
    return {str(band): int(count) for band, count in found.value_counts().sort_index().items()}


def end_of_stretch(result: ForwardFitResult, checkpoint_directory: Path) -> None:
    """Exit 75 when the training stopped before its last step (--minutes, a file `STOP` or SIGTERM): a stretch is     not a finished training (review B11)."""
    if result.stopped:
        typer.echo(f"stopped at step {result.step} with a checkpoint in {checkpoint_directory}: --resume goes on")
        raise typer.Exit(RESUME_EXIT_CODE)


@app.command()
def isomers(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The isomer table's name.")],
    library: Annotated[int, typer.Option(min=0, help="Training isomers kept a structure, drawn.")] = 6,
    pubchem: Annotated[int, typer.Option(min=0, help="PubChem's isomers kept a formula, drawn.")] = 12,
    coconut: Annotated[int, typer.Option(min=0, help="COCONUT's isomers kept a structure, drawn.")] = 6,
    edits: Annotated[int, typer.Option(min=0, help="Edit siblings kept a structure, drawn.")] = 4,
    pubchem_draw: Annotated[
        int, typer.Option(min=1, help="PubChem structures drawn within 0.5 ppm a formula.")
    ] = 48,
    workers: Annotated[int, typer.Option(min=1, help="Processes.")] = 12,
    seed: Annotated[int, typer.Option(help="The draws.")] = 0,
    everything: Annotated[
        bool,
        typer.Option(
            help="For `forward train --everything`: every structure, the validation and tuning ones included, as a "
            "true structure and as a wrong one."
        ),
    ] = False,
) -> None:
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    data_repository = CompetitionDataRepository(app_settings.data_dir)
    rows, tuning, validation = _everything_rows(data_repository) if everything else _allowed_rows(data_repository)
    forbidden = tuning | validation
    training = data_repository.read_training_structures()
    adducts = data_repository.read_training_adducts()
    allowed = training.loc[rows, [STRUCTURE_KEY, SMILES]].assign(adduct=adducts[rows])
    adducts_of = allowed.groupby(STRUCTURE_KEY)["adduct"].agg(frozenset)
    smiles_of = allowed.drop_duplicates(STRUCTURE_KEY).set_index(STRUCTURE_KEY)[SMILES]
    keys = smiles_of.index.to_numpy()
    formula_of = dict(zip(keys, formulas(smiles_of.to_list(), workers), strict=True))
    typer.echo(
        f"{len(keys)} structures, formulas in {_seconds(started)}; {len(forbidden)} keys never wrong structures"
    )
    table: list[tuple[str, str, str, str]] = []

    def draw(found: list[tuple[str, str]], count: int) -> list[tuple[str, str]]:
        if len(found) <= count:
            return found
        return [found[i] for i in sorted(rng.choice(len(found), size=count, replace=False))]

    by_formula: dict[str, list[str]] = defaultdict(list)
    for key, formula in formula_of.items():
        if formula is not None:
            by_formula[formula].append(key)
    for key in keys:
        same = [
            (other, smiles_of[other])
            for other in by_formula.get(formula_of[key], [])
            if other != key and adducts_of[other] & adducts_of[key]
        ]
        table += [(key, "library", smiles, other) for other, smiles in draw(same, library)]
    typer.echo(f"library isomers: {sum(1 for r in table if r[1] == 'library')} ({_seconds(started)})")

    database = StructureDatabaseRepository(app_settings.data_dir).load()
    database = database[~database[STRUCTURE_KEY].isin(list(forbidden))]
    database_formulas = formulas(database[SMILES].to_list(), workers)
    coconut_by_formula: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key, smiles, formula in zip(database[STRUCTURE_KEY], database[SMILES], database_formulas, strict=True):
        if formula in by_formula:
            coconut_by_formula[formula].append((str(key), smiles))
    for key in keys:
        same = [(other, smiles) for other, smiles in coconut_by_formula.get(formula_of[key], []) if other != key]
        table += [(key, "coconut", smiles, other) for other, smiles in draw(same, coconut)]
    typer.echo(f"COCONUT isomers: {sum(1 for r in table if r[1] == 'coconut')} ({_seconds(started)})")

    masses = structure_table(training.loc[rows]).drop_duplicates(STRUCTURE_KEY).set_index(STRUCTURE_KEY)[EXACT_MASS]
    formula_masses = {formula_of[key]: float(masses[key]) for key in keys if formula_of[key] is not None}
    drawn = PubchemStructureRepository(app_settings.data_dir).sample_around(
        np.array(list(formula_masses.values())), pubchem_draw, 0.5, seed
    )
    drawn = drawn[~drawn[STRUCTURE_KEY].isin(list(forbidden))]
    drawn_formulas = formulas(drawn[SMILES].to_list(), workers)
    pubchem_by_formula: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key, smiles, formula in zip(drawn[STRUCTURE_KEY], drawn[SMILES], drawn_formulas, strict=True):
        if formula in formula_masses:
            pubchem_by_formula[formula].append((str(key), smiles))
    pubchem_by_formula = {formula: draw(found, pubchem + 1) for formula, found in pubchem_by_formula.items()}
    for key in keys:
        same = [(o, s) for o, s in pubchem_by_formula.get(formula_of[key], []) if o != key][:pubchem]
        table += [(key, "pubchem", smiles, other) for other, smiles in same]
    typer.echo(
        f"PubChem isomers: {sum(1 for r in table if r[1] == 'pubchem')} from {len(drawn)} drawn ({_seconds(started)})"
    )

    siblings = edit_siblings(
        smiles_of.to_list(),
        EditSiblings(StructureEditor(max_products=20), ConnectivityKeyer(), edits, seed),
        workers,
    )
    for key, found in zip(keys, siblings, strict=True):
        table += [(key, "edits", smiles, other) for other, smiles in found if other not in forbidden]
    typer.echo(f"edit siblings: {sum(1 for r in table if r[1] == 'edits')} ({_seconds(started)})")
    frame = pd.DataFrame(table, columns=["true_key", "kind", "smiles", "key"])
    # The last guard: a wrong structure is never a validation or tuning structure, nor the true structure itself.
    forbidden_rows = frame["key"].isin(list(forbidden))
    own_rows = frame["key"] == frame["true_key"]
    for reason, rows in (("a validation or tuning structure", forbidden_rows), ("the true structure", own_rows)):
        if rows.any():
            typer.echo(f"left out as {reason}: {frame[rows].groupby('kind').size().to_dict()}")
    frame = frame[~forbidden_rows & ~own_rows]
    path = IsomerTableRepository(app_settings.data_dir).save(name, frame)
    counts = frame.groupby("kind")["true_key"].nunique().to_dict()
    typer.echo(
        f"Saved {path}: {len(frame)} wrong structures; structures with each kind {counts} ({_seconds(started)})"
    )


@app.command()
def synthesize(
    ctx: typer.Context,
    network: Annotated[str, typer.Argument(help="The trained fragment generator that makes the records.")],
    table: Annotated[str, typer.Argument(help="The table of the store to make or finish: held, pools-tl, check.")],
    sources: Annotated[
        str,
        typer.Option(
            "--from",
            help="The sources, in the order a SMILES is taken, separated by commas: training, database, corpus:NAME, "
            "pools:RUN:SPLIT, file:PATH (a parquet file with inchikey14 and normalized_smiles), fold (a fold "
            "generator's own fold: the table held-oof).",
        ),
    ],
    grid: Annotated[str, typer.Option(help="The condition grid.")] = "test-v1",
    limit: Annotated[
        int | None, typer.Option(min=1, help="Only this many structures, drawn: a check before a long build.")
    ] = None,
    shard_rows: Annotated[int, typer.Option(min=1, help="Structures a shard.")] = SHARD_ROWS,
    workers: Annotated[int, typer.Option(min=1, help="Processes that read the structures.")] = 8,
    verify: Annotated[int, typer.Option(min=0, help="Records made again by the generator and compared.")] = 0,
    gpu_lock: Annotated[
        Path | None,
        typer.Option(
            help="Take this lock file for each pass of the network (run without flock): the workers read without it, "
            "and a training starts between two passes."
        ),
    ] = None,
    max_shards: Annotated[int | None, typer.Option(min=1, help="Make at most this many shards, then stop.")] = None,
    device: Annotated[str | None, typer.Option(help="cuda or cpu; the GPU when there is one by default.")] = None,
    gpu_memory_gib: Annotated[
        float | None, typer.Option(help="The GPU memory the run may take at most, beside another job.")
    ] = None,
    seed: Annotated[int, typer.Option(help="The draw of --limit and --verify.")] = 0,
    store_tag: Annotated[
        str | None,
        typer.Option(
            help="Make the table in a store of its own, NETWORK__GRID__TAG, so that a store others read (whose manifest's hash is in their runs' fingerprints) is never changed."
        ),
    ] = None,
    tree_fragments: Annotated[
        bool,
        typer.Option(
            help="Cut each fragment set from one spanning tree (`two_bond_fragment_set`): the same records, the "
            "preparation about 9 times faster (14 on structures of 800 Da and more). Two bonds only; `forward "
            "tree-check` proves it on a structure file."
        ),
    ] = False,
) -> None:
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    if grid not in GRIDS:
        raise typer.BadParameter(f"no condition grid {grid!r}: one of {', '.join(GRIDS)}")
    condition_grid = GRIDS[grid]
    generators = FragmentGeneratorRepository(app_settings.data_dir)
    description = generators.description(network)
    everything = bool(description.get(EVERYTHING_KEY))
    generator_config = FragmentGeneratorConfig.model_validate(description["network"])
    max_fragments = ForwardTrainingConfig.model_validate(description["training"]).max_fragments
    records = SyntheticRecordRepository(app_settings.data_dir)
    store = store_name(network, grid) if store_tag is None else f"{store_name(network, grid)}__{store_tag}"
    weights_hash = generators.weights_hash(network) or generators.store_weights_hash(network)
    records.open_store(store, _store_header(network, weights_hash, everything, condition_grid, generator_config))
    preparer = StructurePreparer(
        StructureFingerprinter(2, FINGERPRINT_BITS, cache_size=0),
        condition_grid,
        MatchConfig(),
        generator_config.max_bonds,
        max_fragments,
        channel_losses=generator_config.channel_losses,
        tree_fragments=tree_fragments,
    )

    with preparing_pool(preparer, workers) as pool:
        if not records.plan_path(store, table).exists():
            _write_plan(app_settings, records, store, table, sources, limit, seed, network, description, pool)
        manifest = records.manifest(store)
        made_with = manifest["tables"][table]
        if made_with["sources"] != sources.split(",") or made_with.get(CHECK_KEY) != limit:
            raise typer.BadParameter(
                f"the table {table} of {store} was planned from {made_with['sources']} (limit "
                f"{made_with.get(CHECK_KEY)}): give the same, or name another table"
            )
        plan = records.load_plan(store, table, [STRUCTURE_KEY, SMILES, TRAINED])
        for path in records.remove_unfinished(store, table):
            typer.echo(f"removed {path.name}, left unfinished by a run that stopped")
        shard_count = -(-len(plan) // shard_rows)
        missing = [index for index in range(shard_count) if not records.shard_path(store, table, index).exists()]
        typer.echo(
            f"{store}/{table}: {len(plan)} structures in {shard_count} shards, {len(missing)} to make "
            f"({_seconds(started)})"
        )
        if max_shards is not None:
            missing = missing[:max_shards]
        if missing:
            chosen = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            if chosen.type == "cuda" and gpu_memory_gib is not None:
                index = chosen.index or 0
                total = torch.cuda.get_device_properties(index).total_memory
                torch.cuda.set_per_process_memory_fraction(min(1.0, gpu_memory_gib * 2**30 / total), index)
            maker = RecordMaker(generators.load(network, chosen, local_scoring=False), preparer, chosen)
            for index in missing:
                _made_shard(records, maker, pool, plan, store, table, index, shard_rows, workers, gpu_lock)
    finished = all(records.shard_path(store, table, index).exists() for index in range(shard_count))
    if finished:
        _census(records, store, table)
    if verify:
        _verify(app_settings, records, store, table, network, verify, seed)
    typer.echo(f"({_seconds(started)})")


def _store_header(
    network: str, weights_hash: str, everything: bool, grid: ConditionGrid, config: FragmentGeneratorConfig
) -> dict:
    return {
        "format": RECORD_FORMAT,
        "generator": network,
        "generator_weights_sha256": weights_hash,
        RECORD_EVERYTHING_KEY: everything,
        "grid": {"name": grid.name, **grid.model_dump(mode="json", exclude={"name"})},
        "conditions": [condition.model_dump(mode="json") for condition in grid.conditions],
        "max_bonds": config.max_bonds,
        "kept_ions": KEPT_IONS,
        "share_encoding": "sqrt-uint8",
        "fingerprint": {"kind": "morgan", "radius": 2, "bits": FINGERPRINT_BITS},
        "rdkit": rdBase.rdkitVersion,
    }


def _write_plan(
    app_settings: AppSettings,
    records: SyntheticRecordRepository,
    store: str,
    table: str,
    sources: str,
    limit: int | None,
    seed: int,
    network: str,
    description: dict,
    pool,
) -> None:
    started = time.perf_counter()
    gathered = [(name, _source_rows(app_settings, name, description)) for name in sources.split(",")]
    for name, frame in gathered:
        typer.echo(f"source {name}: {frame[STRUCTURE_KEY].nunique()} structures ({_seconds(started)})")
    manifest = records.manifest(store)
    excluded: set[str] = set()
    for earlier, made_with in manifest["tables"].items():
        if earlier != table and not made_with.get(CHECK_KEY):
            excluded |= set(records.load_plan(store, earlier, [STRUCTURE_KEY])[STRUCTURE_KEY])
    plan = drawn(joined_sources(gathered, excluded), limit, seed)
    typer.echo(
        f"{len(plan)} structures to plan, {len(excluded)} held by earlier tables left out ({_seconds(started)})"
    )
    plan = identified(plan, pool)
    data_repository = CompetitionDataRepository(app_settings.data_dir)
    everything = bool(description.get(EVERYTHING_KEY))
    trained_adducts = tuple(description.get("adducts") or GENERATOR_ADDUCTS)
    rows_reader = _everything_rows if everything else _allowed_rows
    rows, tuning, validation = (
        rows_reader(data_repository)
        if trained_adducts == GENERATOR_ADDUCTS
        else rows_reader(data_repository, trained_adducts)
    )
    fold_of_generator = description.get(FOLDS_KEY)
    if fold_of_generator is not None:
        rows, _ = _fold_rows(
            app_settings, data_repository, rows, fold_of_generator["table"], fold_of_generator["fold"]
        )
    training = data_repository.read_training_structures()
    row_keys = training[STRUCTURE_KEY].to_numpy()[rows]
    if not everything and (forbidden := set(row_keys) & (tuning | validation)):
        raise typer.BadParameter(f"{network} trained on {len(forbidden)} validation or tuning structures")
    # Both held-out lists: a sweep's generator also left the wide readout's natural products out of training.
    chosen_on = selection_keys(description)
    generator_structures = training.iloc[rows].drop_duplicates(STRUCTURE_KEY)[[STRUCTURE_KEY, SMILES]]
    selection = generator_structures[generator_structures[STRUCTURE_KEY].isin(chosen_on)]
    trained = generator_structures[~generator_structures[STRUCTURE_KEY].isin(chosen_on)]
    flags, by_connectivity = trained_flags(plan, trained, selection, pool)
    plan = plan.assign(**{TRAINED: flags})
    typer.echo(
        f"trained on {int((flags == 2).sum())}, chosen on {int((flags == 1).sum())} ({by_connectivity} of them by "
        f"their connectivity key alone) of {len(trained)} and {len(selection)} ({_seconds(started)})"
    )
    if fold_of_generator is not None and "fold" in sources.split(",") and (flags > 0).any():
        raise typer.BadParameter(
            f"{int((flags > 0).sum())} structures of its own fold would be marked as seen by {network}: stopped"
        )
    exposed_tuning = 0
    if not everything:
        exposed = plan[plan[STRUCTURE_KEY].isin(validation) & (plan[TRAINED] > 0)]
        if len(exposed):
            raise typer.BadParameter(
                f"{len(exposed)} validation structures would be marked as seen by {network}, the first "
                f"{exposed[STRUCTURE_KEY].iloc[0]}: stopped"
            )
        # The tuning split holds structures out by structure key alone, so a tautomer of a tuning structure under

        exposed_tuning = int((plan[STRUCTURE_KEY].isin(tuning) & (plan[TRAINED] > 0)).sum())
        if exposed_tuning:
            typer.echo(
                f"{exposed_tuning} tuning structures are marked as seen by {network}: tautomers of its training"
            )
    plan = sorted_plan(plan.drop(columns=[SKELETON]))
    records.save_plan(store, table, plan)
    commit = code_version(Path(__file__).resolve().parent.parent)

    def add_table(manifest: dict) -> None:
        manifest["tables"][table] = {
            "sources": sources.split(","),
            CHECK_KEY: limit,
            "plan_rows": len(plan),
            "by_source": plan[PLAN_SOURCE].value_counts().to_dict(),
            "planned_by": commit,
            "tuning_structures_seen": exposed_tuning,
            "shards": {},
        }

    records.update_manifest(store, add_table)
    typer.echo(f"planned {len(plan)} structures ({_seconds(started)})")


def _source_rows(app_settings: AppSettings, name: str, description: dict) -> pd.DataFrame:
    """A source's structures: key and SMILES. `fold` is the fold a fold generator (`description`) never trained on."""
    kind, _, argument = name.partition(":")
    if kind == "fold":
        fold_of_generator = description.get(FOLDS_KEY)
        if fold_of_generator is None:
            raise typer.BadParameter("the source fold needs a fold generator (forward train --folds --fold)")
        fold_tables = FoldTableRepository(app_settings.data_dir)
        if fold_tables.sha256(fold_of_generator["table"]) != fold_of_generator["sha256"]:
            raise typer.BadParameter(
                f"the fold table {fold_of_generator['table']} changed since the generator trained"
            )
        return fold_structures(fold_tables.load(fold_of_generator["table"]), fold_of_generator["fold"])
    if kind == "training":
        frame = CompetitionDataRepository(app_settings.data_dir).read_training_structures()
        return frame.drop_duplicates(STRUCTURE_KEY)[[STRUCTURE_KEY, SMILES]]
    if kind == "database":
        return StructureDatabaseRepository(app_settings.data_dir).load()[[STRUCTURE_KEY, SMILES]]
    if kind == "corpus" and argument:
        path = app_settings.data_dir / "decoder" / "corpora" / argument / "structures.parquet"
        if not path.exists():
            raise typer.BadParameter(f"no structure corpus {argument!r} at {path}")
        return pd.read_parquet(path, columns=[STRUCTURE_KEY, SMILES])
    if kind == "pools" and argument.count(":") == 1:
        run_id, split = argument.split(":")
        kept = KeptPoolRepository(app_settings.data_dir).load(run_id, split)
        pairs = [(c.structure_key, c.smiles) for molecule in kept.molecules for c in molecule.pool]
        return pd.DataFrame(pairs, columns=[STRUCTURE_KEY, SMILES])
    if kind == "file" and argument:
        return pd.read_parquet(argument, columns=[STRUCTURE_KEY, SMILES])
    raise typer.BadParameter(
        f"unknown source {name!r}: training, database, corpus:NAME, pools:RUN:SPLIT, file:PATH, fold"
    )


def _made_shard(
    records: SyntheticRecordRepository,
    maker: RecordMaker,
    pool,
    plan: pd.DataFrame,
    store: str,
    table: str,
    index: int,
    shard_rows: int,
    workers: int,
    gpu_lock: Path | None,
) -> None:
    part = plan.iloc[index * shard_rows : (index + 1) * shard_rows]
    rows = list(zip(part[STRUCTURE_KEY], part[SMILES], part[TRAINED].astype(int), strict=True))
    started = time.perf_counter()

    def progress(done: int) -> None:
        if done % (MADE_AT_ONCE * 16) == 0:
            logger.info("shard %d: %d of %d records (%s)", index, done, len(rows), _seconds(started))

    # The lock is held for each pass of the network, not for the shard: the workers read without it.
    lock = gpu_lock if maker.device.type == "cuda" else None
    made, timing = made_records(maker, pool, rows, workers, progress, card=lambda: _held(lock))
    writing = time.perf_counter()
    info = records.save_shard(store, table, index, made, len(maker.grid.adducts))
    timing.writing = time.perf_counter() - writing
    info["seconds"] = timing.as_dict()
    info["made_by"] = code_version(Path(__file__).resolve().parent.parent)
    info["device"] = maker.device.type
    if maker.preparer.tree_fragments:
        info["fragment_cut"] = "tree"
    if maker.device.type == "cuda":
        info["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

    def add_shard(manifest: dict) -> None:
        manifest["tables"][table]["shards"][shard_file(index)] = info

    records.update_manifest(store, add_shard)
    typer.echo(
        f"shard {index}: {len(made)} records, {info['bytes'] / max(len(made), 1):.0f} bytes a structure; seconds "
        f"{info['seconds']}; {len(made) / max(timing.wall, 1e-9):.0f} structures a second"
    )


@contextmanager
def _held(lock_path: Path | None):
    """The GPU lock taken for one pass of the network; nothing without a path."""
    if lock_path is None:
        yield
        return
    with lock_path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _census(records: SyntheticRecordRepository, store: str, table: str) -> None:
    """The table's census from its shards and the manifest, printed and saved as census.json."""
    record_store = RecordStore(records.store_directory(store), records.manifest(store))
    made_with = record_store.manifest["tables"][table]
    counts = census_counts(record_store.shards(table))
    census = table_census(counts, made_with["by_source"])
    shards = made_with["shards"].values()
    seconds = {
        name: round(sum(info["seconds"][name] for info in shards), 1) for name in next(iter(shards))["seconds"]
    }
    total_bytes = sum(info["bytes"] for info in shards)
    census.update(
        {
            "bytes_a_structure": round(total_bytes / max(counts["structures"], 1), 1),
            "bytes": total_bytes,
            "seconds": seconds,
            "structures_a_second": round(counts["structures"] / max(seconds["wall"], 1e-9), 1),
            "ms_a_structure": {
                name: round(1000 * value / max(counts["structures"], 1), 2) for name, value in seconds.items()
            },
        }
    )
    records.save_census(store, table, census)
    typer.echo(f"census of {store}/{table}:\n{json.dumps(census, indent=1)}")


def _verify(
    app_settings: AppSettings,
    records: SyntheticRecordRepository,
    store: str,
    table: str,
    network: str,
    count: int,
    seed: int,
) -> None:
    """`count` records drawn from the table's finished shards, made again by the generator and compared."""
    record_store = RecordStore(records.store_directory(store), records.manifest(store))
    shards = record_store.manifest["tables"][table]["shards"]
    total = sum(info["rows"] for info in shards.values())
    if not total:
        typer.echo(f"verify: {table} has no finished shard")
        return
    rng = np.random.default_rng(seed)
    wanted = np.sort(rng.choice(total, size=min(count, total), replace=False))
    drawn_records, start = [], 0
    for batch in record_store.shards(table):
        inside = wanted[(wanted >= start) & (wanted < start + len(batch))] - start
        drawn_records += [batch.record(int(row)) for row in inside]
        start += len(batch)
    grid = GRIDS[record_store.grid_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = FragmentGeneratorRepository(app_settings.data_dir).load(network, device, local_scoring=False)
    predictor = FragmentGeneratorPredictor(generator, MatchConfig(), device, adducts=grid.adducts)
    problems = record_problems(drawn_records, predictor, grid, StructureFingerprinter(2, FINGERPRINT_BITS))
    states = defaultdict(int)
    for record in drawn_records:
        states[record.state.name] += 1
    typer.echo(f"verify {store}/{table}: {len(drawn_records)} records ({dict(states)}), {len(problems)} disagree")
    if problems:
        typer.echo("\n".join(problems[:20]))
        raise typer.Exit(1)


def _fold_rows(
    app_settings: AppSettings,
    repository: CompetitionDataRepository,
    rows: np.ndarray,
    folds: str,
    fold: int,
) -> tuple[np.ndarray, dict]:
    """Of `rows`, those a generator trained without `fold` of the fold table `folds` may read, and what the
    generator's description says of its fold."""
    fold_tables = FoldTableRepository(app_settings.data_dir)
    try:
        table, sha256, about = fold_tables.load(folds), fold_tables.sha256(folds), fold_tables.manifest(folds)
    except (FileNotFoundError, ValueError) as error:
        raise typer.BadParameter(str(error)) from error
    if fold >= about["folds"]:
        raise typer.BadParameter(f"the fold table {folds} has {about['folds']} folds: no fold {fold}")
    allowed = fold_training_keys(table, fold)
    keys = repository.read_training_structures()[STRUCTURE_KEY].to_numpy()[rows]
    return rows[pd.Series(keys).isin(allowed).to_numpy()], {
        "table": folds,
        "sha256": sha256,
        "folds": about["folds"],
        "fold": fold,
    }


def _with_supplements(
    app_settings: AppSettings,
    supplements: tuple[str, ...],
    spectra: TrainingSpectra,
    row_offset: int,
    tuning: set[str],
    validation: set[str],
    everything: bool,
    held_out_keys: set[str],
    training_signatures: np.ndarray | None = None,
) -> tuple[TrainingSpectra, dict[str, dict]]:
    counts: dict[str, dict] = {}
    for name in supplements:
        try:
            path = supplement_path(app_settings.data_dir, name)
        except FileNotFoundError as error:
            raise typer.BadParameter(str(error)) from error
        library = CompetitionDataRepository(app_settings.data_dir, training_file=path)
        rows, left_out = trainable_supplement_rows(path, everything, training_signatures)
        library_spectra, _ = training_spectra(library, rows, tuning, validation)
        before = len(spectra.rows)
        spectra = joined_training_spectra(spectra, library_spectra, row_offset, held_out_keys)
        row_offset += len(library.read_training_adducts())
        counts[name] = {
            "sha256": file_sha256(path),
            "spectra": len(spectra.rows) - before,
            "structures": len(set(library_spectra.structure_keys.astype(str)) - held_out_keys),
            **left_out,
        }
        typer.echo(
            f"Supplement {name}: {counts[name]['spectra']} spectra of {counts[name]['structures']} structures "
            f"({left_out['left_out_held']} of validation or tuning structures, {left_out['left_out_licence']} not "
            f"readable, and those of the held-out structures left out)"
        )
    return spectra, counts


def _everything_rows(
    repository: CompetitionDataRepository, adducts: tuple[str, ...] = GENERATOR_ADDUCTS
) -> tuple[np.ndarray, set[str], set[str]]:
    """Every row of the training file of the generator's adducts (or of `adducts`), and no tuning or validation key:
    `--everything`."""
    file_adducts = repository.read_training_adducts()
    return np.flatnonzero(np.isin(file_adducts, list(adducts))), set(), set()


def _allowed_rows(
    repository: CompetitionDataRepository, adducts_read: tuple[str, ...] = GENERATOR_ADDUCTS
) -> tuple[np.ndarray, set[str], set[str]]:
    """The training file's rows the generator may read: P2's library (no validation structure nor a tautomer of
    one) of its adducts (or of `adducts_read`), without the tuning exam's structures. Also the tuning and the
    validation keys."""
    keyer = ConnectivityKeyer()
    training = repository.read_training_structures()
    adducts = repository.read_training_adducts()
    split = NoveltySplitter(keyer, DEFAULT_HELD_OUT_SOURCE).split(
        training, structure_table(training), [NoveltyProtocol.P2]
    )[NoveltyProtocol.P2]
    tuning = set(
        TuningExamSplitter(keyer, TuningExamConfig()).tuning_structure_keys(training, adducts, split.library_rows)
    )
    validation = set(split.true_structure_keys.values())
    rows = np.sort(np.asarray(split.library_rows))
    keys = training[STRUCTURE_KEY].to_numpy()
    # pandas' isin hashes: np.isin compares arrays of strings element by element.
    rows = rows[np.isin(adducts[rows], list(adducts_read)) & ~pd.Series(keys[rows]).isin(tuning).to_numpy()]
    return rows, tuning, validation


def _seconds(started: float) -> str:
    return f"{time.perf_counter() - started:.0f} s"


def _with_acquisition(molecule: KeptMolecule, acquisition) -> list[Spectrum]:
    if acquisition is None:
        return list(molecule.spectra)
    n_acq = len(acquisition)
    empty_acquisition = AcquisitionConditions()
    found = []
    for row, spectrum in zip(molecule.spectrum_rows, molecule.spectra, strict=True):
        if spectrum.acquisition != empty_acquisition or not (0 <= row < n_acq):
            found.append(spectrum)
            continue
        energies = acquisition[COLLISION_ENERGIES].iloc[row]
        found.append(
            spectrum.model_copy(
                update={
                    "acquisition": AcquisitionConditions(
                        collision_energies_ev=tuple(float(value) for value in energies)
                        if energies is not None and not np.isscalar(energies)
                        else (),
                        collision_energy_unit_text=_text(acquisition[ENERGY_UNIT].iloc[row]),
                        instrument_text=_text(acquisition[INSTRUMENT].iloc[row]),
                    )
                }
            )
        )
    return found


def _text(value) -> str | None:
    return value if isinstance(value, str) else None


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
