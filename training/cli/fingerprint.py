"""CASMI fingerprint."""

import time
from collections import Counter
from collections.abc import Collection
from multiprocessing import Pool
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import typer

from cli import fingerprint_near, fingerprint_synthetic
from cli.decoder_reading import CHUNK_ENDED, gpu_lock
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.formula import smiles_formula, smiles_formula_vector
from src.chem.formula_features import FORMULA_FEATURES, formula_features
from src.common.content_hash import file_sha256
from src.common.log import configure_logging
from src.common.settings import AppSettings
from src.common.training_provenance import (
    EMPTY_SPECTRA_HELP,
    KEEP_STEP_HELP,
    TRAINED_FROM_KEY,
    TRAINING_REVIEW_KEY,
    TUNING_TAUTOMERS_HELP,
    trained_from,
)
from src.evaluation.model_exposure import fit_inputs, save_exposure
from src.evaluation.public_references import (
    assert_zero_supplement_overlap,
    known_supplement_exclusions,
    supplement_names,
    supplement_path,
    trainable_supplement_rows,
)
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE
from src.fingerprint.datamodels import (
    EmbeddingFingerprintConfig,
    FingerprintNetworkConfig,
    FingerprintTrainingConfig,
    InitialWeights,
    SpectrumReader,
    StructureIdentities,
)
from src.fingerprint.embedding_trainer import EmbeddingFingerprintTrainer
from src.fingerprint.near_isomers import FEWEST_NEAR_ISOMERS, NearIsomerRivals, NearIsomerTable
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.fingerprint.repository.formula_bit_share_repository import FormulaBitShareRepository
from src.fingerprint.repository.near_isomer_repository import NearIsomerTableRepository
from src.fingerprint.repository.peak_names_repository import PeakNamesRepository
from src.fingerprint.repository.synthetic_pairs_repository import SyntheticPairsRepository
from src.fingerprint.telling_weights import FormulaShareRows
from src.fingerprint.trainer import (
    KEPT_BY_RIVAL_RATE,
    KEPT_BY_TANIMOTO,
    FingerprintTrainer,
    drawn_tuning_structures,
    kept_measurement,
    measured_text,
    separation_text,
)
from src.forward.repository.fold_table_repository import FoldTableRepository
from src.forward.structure_folds import FOLD
from src.forward.structure_folds import STRUCTURE_KEY as FOLD_KEY
from src.spectra.acquisition import EnergyKind, condition_matrix, energy_kinds
from src.spectra.datamodels import PeakArrays, PeakTransformerConfig
from src.spectra.peak_arrays import appended_peak_arrays, spectra_without_peaks, training_peak_arrays
from src.spectra.peak_list_copies import TRAINING_COPIES_HELP, training_file_signatures
from src.spectra.precursor_agreement import (
    OFF_PRECURSOR_DA,
    OFF_PRECURSOR_DA_HELP,
    OFF_PRECURSOR_HELP,
    off_precursor,
)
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
from src.spectra.repository.spectrum_embedding_repository import SpectrumEmbeddingRepository


TRAINING_PEAK_NAMES = "training"

DREAMS_EMBEDDING = "dreams-embedding"
# Spectra a part of the embedding pass holds: a part is one job of the card, under 20 minutes.

NAMING_PROCESSES = 14

KEYED_AT_A_TIME = 2_000

SHARE_MANIFEST_COUNTS = ("table", "bits", "formulas", "counted_rows")
app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback()
def fingerprint() -> None:
    pass


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@app.command()
def train(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The network's name: the directory it is saved in.")],
    source: Annotated[
        str, typer.Option(help="The source whose structures are validation molecules, and are never trained on.")
    ] = DEFAULT_HELD_OUT_SOURCE,
    bin_width: Annotated[float, typer.Option(help="The width of an m/z bin, in Da.")] = (
        FingerprintNetworkConfig().bin_width
    ),
    hidden_size: Annotated[int, typer.Option(help="The width of the hidden layers.")] = (
        FingerprintNetworkConfig().hidden_size
    ),
    steps: Annotated[int, typer.Option(help="Training steps.")] = FingerprintTrainingConfig().steps,
    batch_size: Annotated[int, typer.Option(help="Structures a step.")] = FingerprintTrainingConfig().batch_size,
    peak_dropout: Annotated[
        float, typer.Option(help="The chance that a peak is left out of a spectrum in a training step.")
    ] = FingerprintTrainingConfig().peak_dropout,
    folds: Annotated[
        str | None,
        typer.Option(help="A fold table (`forward folds`, this model): with --without-fold, a fold network."),
    ] = None,
    without_fold: Annotated[
        int | None,
        typer.Option(min=0, help="The fold of --folds whose structures are never trained on."),
    ] = None,
    formula: Annotated[
        bool,
        typer.Option(
            "--formula",
            help="this model: the network is given each structure's formula (hidden for a tenth of the examples).",
        ),
    ] = False,
    seed: Annotated[
        int,
        typer.Option(help="The seed of the weights and the steps' draws; the tuning structures stay the exam's."),
    ] = FingerprintTrainingConfig().seed,
    peak_names: Annotated[
        bool,
        typer.Option(
            "--peak-names",
            help="this model: each peak named under the formula (with --formula; `fingerprint peak-names`).",
        ),
    ] = False,
    collision_energy: Annotated[
        bool,
        typer.Option(
            "--collision-energy",
            help="this model: the network reads each spectrum's collision energy and its kind (eV, NCE or unknown).",
        ),
    ] = False,
    reader: Annotated[
        SpectrumReader, typer.Option(help="this model: what reads the spectrum before the fingerprint head.")
    ] = SpectrumReader.BAG_OF_PEAKS,
    frozen: Annotated[
        bool, typer.Option("--frozen", help="With --reader dreams: the head on DreaMS's stored embeddings.")
    ] = False,
    embeddings: Annotated[
        str,
        typer.Option(help="With --reader dreams --frozen: the embedding pass (`fingerprint dreams-embeddings`)."),
    ] = DREAMS_EMBEDDING,
    resume: Annotated[bool, typer.Option(help="In chunks: go on from the run's last checkpoint.")] = False,
    chunk_minutes: Annotated[
        float | None,
        typer.Option(min=1.0, help="In chunks: end this chunk after this many minutes of steps, once a job waits."),
    ] = None,
    gpu_lock_path: Annotated[
        Path | None,
        typer.Option("--gpu-lock", help="A lock file taken (flock) after the data are read and before the card."),
    ] = None,
    learning_rate: Annotated[
        float, typer.Option(help="The peak learning rate, after the warm-up and before the decay.")
    ] = FingerprintTrainingConfig().learning_rate,
    separation_head: Annotated[
        bool,
        typer.Option(
            "--separation-head",
            help="this model: a second head taught to put the true structure above its isomers.",
        ),
    ] = False,
    initialize_from: Annotated[
        str | None,
        typer.Option(help="this model: start from this saved network's weights (same reader and sizes)."),
    ] = None,
    everything: Annotated[
        bool,
        typer.Option(
            "--everything",
            help="Train on every training spectrum of the network's adducts, the validation and tuning structures included, and keep the last weights: a network for a Kaggle submission only, never read or scored locally.",
        ),
    ] = False,
    near_isomers: Annotated[
        str | None,
        typer.Option(
            help="this model, the second arm: with --separation-head, draw --near-rivals of each spectrum's rivals from this near table (`fingerprint near-isomers`)."
        ),
    ] = None,
    near_rivals: Annotated[
        int | None,
        typer.Option(min=1, help="With --near-isomers: rivals drawn near, of the 8; half of them by default."),
    ] = None,
    leave_out_tuning_tautomers: Annotated[
        bool,
        typer.Option(
            "--leave-out-tuning-tautomers/--train-on-tuning-tautomers",
            help=TUNING_TAUTOMERS_HELP + " Here they are never drawn as a rival either (BACKLOG item 57).",
        ),
    ] = True,
    draw_empty_spectra: Annotated[bool, typer.Option("--draw-empty-spectra", help=EMPTY_SPECTRA_HELP)] = False,
    keep_step: Annotated[int | None, typer.Option(min=1, help=KEEP_STEP_HELP)] = None,
    weight_decay: Annotated[
        float, typer.Option(min=0.0, help="AdamW's weight decay.")
    ] = FingerprintTrainingConfig().weight_decay,
    height_jitter: Annotated[
        float,
        typer.Option(
            min=0.0,
            help="Each peak's relative intensity times a factor drawn log-uniformly between 1 / (1 + J) and 1 + J in "
            "training (section 7.2, arm `pt-fp-aug`; 0.2 for +-20%).",
        ),
    ] = FingerprintTrainingConfig().height_jitter,
    ema_decay: Annotated[
        float | None,
        typer.Option(
            help="Keep a running mean of the weights with this decay (0.999) and save it as --ema-name (section 7.2, "
            "arm `pt-fp-ema`)."
        ),
    ] = None,
    ema_name: Annotated[
        str | None, typer.Option(help="With --ema-decay: the running mean's network name; NAME-ema by default.")
    ] = None,
    supplement: Annotated[
        list[str] | None,
        typer.Option(
            help="this model: also train on a public library's spectra, as `build_public_sources references` built them (enveda-zenodo, msnlib, mona, gnps; repeat or comma-separate for several). The spectra of the validation and tuning structures and their tautomers are left out, except with --everything; a supplement's structures are never drawn for tuning, so the tuning structures stay the exam's.",
        ),
    ] = None,
    supplement_known_only: Annotated[
        bool,
        typer.Option(
            "--supplement-known-only",
            help="EXP-fp-sep-v2-enveda: keep only --supplement spectra of structures already in the allowed training "
            "set (excluding tuning structures, b-panel-v1, held-250, fresh-250 and their tautomers when not "
            "--everything); adds zero unseen structures.",
        ),
    ] = False,
    synthetic_pairs: Annotated[
        str | None,
        typer.Option(
            help="this model: draw --synthetic-share of each step from these synthetic pairs (`fingerprint synthetic-pairs`): generated spectra of structures without a measured one, with their bits."
        ),
    ] = None,
    synthetic_share: Annotated[
        float, typer.Option(min=0.0, max=0.95, help="With --synthetic-pairs: the share of a step's examples.")
    ] = 0.3,
    synthetic_marker: Annotated[
        bool,
        typer.Option(
            "--synthetic-marker",
            help="With --synthetic-pairs: a learned vector (zero at the start) marks a synthetic spectrum's input.",
        ),
    ] = False,
    leave_out_off_precursor: Annotated[
        bool, typer.Option("--leave-out-off-precursor", help=OFF_PRECURSOR_HELP)
    ] = False,
    off_precursor_da: Annotated[float, typer.Option(min=0.0, help=OFF_PRECURSOR_DA_HELP)] = OFF_PRECURSOR_DA,
    leave_out_training_copies: Annotated[
        bool,
        typer.Option("--leave-out-training-copies/--keep-training-copies", help=TRAINING_COPIES_HELP),
    ] = True,
    formula_bit_shares: Annotated[
        str | None,
        typer.Option(
            help="this model, idea F: with --telling-weight, weight each bit's loss by how far the structure's bit is from its share among the rows of its formula in these shares (`fingerprint formula-bit-shares`)."
        ),
    ] = None,
    telling_weight: Annotated[
        float,
        typer.Option(
            min=0.0,
            help="With --formula-bit-shares: a bit's loss weighs 1 + ALPHA * |y - f| (y the true bit, f its share), "
            "the step's weights normalised to a mean of 1.",
        ),
    ] = FingerprintTrainingConfig().telling_weight,
) -> None:
    if (folds is None) != (without_fold is None):
        raise typer.BadParameter("a fold network names both --folds and --without-fold")
    if everything and (folds is not None or peak_names):
        raise typer.BadParameter(
            "--everything trains on every spectrum: a fold network (--folds) and the peak names, made for the "
            "held-out spectra (--peak-names), do not go with it"
        )
    if peak_names and not formula:
        raise typer.BadParameter("--peak-names names the peaks under the formula: give --formula too")
    if near_isomers is not None and not separation_head:
        raise typer.BadParameter("--near-isomers draws the separation head's rivals: give --separation-head")
    if near_rivals is not None and near_isomers is None:
        raise typer.BadParameter("--near-rivals goes with --near-isomers")
    if everything and ctx.get_parameter_source("leave_out_tuning_tautomers").name != "DEFAULT":
        raise typer.BadParameter(
            "--everything sets no tuning structure aside: drop --leave-out-tuning-tautomers and its opposite"
        )
    # Review B7: the default for a network with tuning structures; a probe head on stored embeddings has its own
    # trainer, which leaves nothing out.
    leave_out_tuning_tautomers = leave_out_tuning_tautomers and not everything and reader != SpectrumReader.DREAMS
    if keep_step is not None and (keep_step > steps or reader == SpectrumReader.DREAMS):
        raise typer.BadParameter(f"--keep-step is one of the {steps} steps of a network trained here on spectra")
    try:
        supplements = supplement_names(supplement or ())
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    if supplements and (
        folds is not None or peak_names or near_isomers is not None or reader == SpectrumReader.DREAMS
    ):
        raise typer.BadParameter(
            "--supplement adds spectra the fold tables, peak names, near tables and stored embeddings do not cover"
        )
    if supplement_known_only and not supplements:
        raise typer.BadParameter("--supplement-known-only needs --supplement")
    # Review B13 is the default: a supplement's copies of a training spectrum are left out. Nothing to do without one.
    leave_out_training_copies = leave_out_training_copies and bool(supplements)
    if synthetic_marker and synthetic_pairs is None:
        raise typer.BadParameter("--synthetic-marker marks synthetic pairs: give --synthetic-pairs")
    if synthetic_pairs is not None and (everything or reader != SpectrumReader.PEAK_TRANSFORMER):
        raise typer.BadParameter(
            "--synthetic-pairs trains a peak transformer on its development data (no --everything)"
        )
    if (formula_bit_shares is None) != (telling_weight == 0):
        raise typer.BadParameter("--formula-bit-shares and a positive --telling-weight go together")
    app_settings: AppSettings = ctx.obj
    share_repository = FormulaBitShareRepository(app_settings.data_dir)
    if formula_bit_shares is not None and not share_repository.exists(formula_bit_shares):
        raise typer.BadParameter(
            f"--formula-bit-shares: no formula bit shares {formula_bit_shares!r} in {share_repository.directory}: run "
            "`fingerprint formula-bit-shares` first"
        )
    exposure = fit_inputs(app_settings.data_dir, source)
    if reader == SpectrumReader.DREAMS:
        if not frozen or formula or folds is not None or everything or formula_bit_shares is not None:
            raise typer.BadParameter(
                "--reader dreams is built for the frozen probe only (--frozen; no formula, fold, --everything or "
                "--formula-bit-shares)"
            )
        training_config = FingerprintTrainingConfig(steps=steps, batch_size=batch_size, seed=seed)
        _train_probe(app_settings, name, source, embeddings, collision_energy, training_config, exposure)
        return
    transformer = None
    if reader == SpectrumReader.PEAK_TRANSFORMER:
        if peak_names:
            raise typer.BadParameter("--reader peak-transformer reads the formula (--formula) but names no peak")
        transformer = PeakTransformerConfig()
    network_config = FingerprintNetworkConfig(
        bin_width=bin_width,
        hidden_size=hidden_size,
        formula_input=formula,
        peak_names=peak_names,
        collision_energy=collision_energy,
        reader=reader,
        peak_transformer=transformer,
        separation_head=separation_head,
        synthetic_marker=synthetic_marker,
    )
    separation_rivals = FingerprintTrainingConfig().separation_rivals
    training_config = FingerprintTrainingConfig(
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        peak_dropout=peak_dropout,
        seed=seed,
        weight_decay=weight_decay,
        height_jitter=height_jitter,
        ema_decay=ema_decay,
        near_isomer_table=near_isomers,
        near_rivals=0 if near_isomers is None else (near_rivals or separation_rivals // 2),
        leave_out_tuning_tautomers=leave_out_tuning_tautomers,
        synthetic_pairs=synthetic_pairs,
        synthetic_share=0.0 if synthetic_pairs is None else synthetic_share,
        telling_weight=telling_weight,
        formula_bit_shares=formula_bit_shares,
        # With --everything no structure is set aside: nothing to choose by, and the last weights are kept.
        **({"tuning_share": 0.0} if everything else {}),
    )
    running_mean_name = None if ema_decay is None else (ema_name or f"{name}-ema")
    initial = None
    if initialize_from is not None:
        initial = initial_weights(
            FingerprintModelRepository(app_settings.data_dir), initialize_from, network_config, everything
        )
        typer.echo(f"Starting from {initialize_from}'s weights ({initial.weights_hash})")
    if everything:
        typer.echo(
            "--everything: every structure is trained on, the validation and tuning ones included; Kaggle only"
        )
    device = default_device()
    started = time.perf_counter()

    peak_arrays, structure_keys, structure_codes, smiles_by_key = _training_spectra(
        app_settings, source, network_config, everything
    )
    typer.echo(f"{len(peak_arrays.rows)} training spectra of the network's adducts, read in {_seconds(started)}")
    supplement_from = None
    supplement_counts: dict = {}
    exclusion_counts: dict[str, int] = {}
    if supplements:
        allowed_supplement_keys: Collection[str] | None = None
        excluded_table: pd.DataFrame | None = None
        if supplement_known_only:
            supp_keys: set[str] = set()
            for supp_name in supplements:
                try:
                    supp_path = supplement_path(app_settings.data_dir, supp_name)
                except FileNotFoundError as error:
                    raise typer.BadParameter(str(error)) from error
                supp_keys.update(
                    str(key)
                    for key in pq.read_table(supp_path, columns=[STRUCTURE_KEY]).column(STRUCTURE_KEY).to_pylist()
                    if key is not None
                )
            training_df = pd.DataFrame(
                {
                    STRUCTURE_KEY: structure_keys.astype(str),
                    SMILES: [smiles_by_key[str(key)] for key in structure_keys],
                }
            )
            tuning_table = (
                training_df.iloc[drawn_tuning_structures(structure_codes, training_config)]
                if not everything
                else training_df.iloc[:0]
            )
            allowed_supplement_keys, excluded_table, exclusion_counts = known_supplement_exclusions(
                app_settings.data_dir,
                training_df,
                everything=everything,
                tuning_table=tuning_table,
                candidate_keys=supp_keys,
            )
            typer.echo(
                "Known-only supplement exclusions: "
                + ", ".join(f"{key}={value}" for key, value in sorted(exclusion_counts.items()))
            )
        peak_arrays, structure_keys, structure_codes, supplement_from, supplement_counts = _with_supplements(
            app_settings,
            network_config,
            peak_arrays,
            structure_keys,
            structure_codes,
            smiles_by_key,
            supplements,
            everything,
            training_signatures=training_file_signatures(app_settings.data_dir)
            if leave_out_training_copies
            else None,
            allowed_keys=allowed_supplement_keys,
            excluded_table=excluded_table,
        )
        if exposure is not None:
            exposure_key = "known_only_supplements" if supplement_known_only else "supplements"
            exposure = {**exposure, exposure_key: supplement_counts}
    named_peaks = None
    if peak_names:
        named_peaks = PeakNamesRepository(app_settings.data_dir).load(TRAINING_PEAK_NAMES, peak_arrays.rows)
        typer.echo(f"Peak names {TRAINING_PEAK_NAMES} read: {int(np.asarray(named_peaks.named).sum())} peaks named")
    fingerprints = StructureFingerprinter(
        network_config.fingerprint_radius, network_config.fingerprint_size, cache_size=0
    ).bits([smiles_by_key[key] for key in structure_keys])
    typer.echo(f"{len(structure_keys)} structures fingerprinted; training on {device}")
    structure_formulas = None
    if formula:
        structure_formulas = structure_formula_features([smiles_by_key[key] for key in structure_keys])
        unknown = int(np.isnan(structure_formulas[:, 0]).sum())
        typer.echo(f"Each structure's formula given, {unknown} without one (always read without a formula)")
    identities = None
    if separation_head or leave_out_tuning_tautomers or formula_bit_shares is not None:
        identities = structure_identities([smiles_by_key[key] for key in structure_keys])
        keyed = sum(key is not None for key in identities.connectivity_keys)
        typer.echo(
            f"Formulas read; {keyed} structures that share theirs with another keyed, in {_seconds(started)} (the "
            "training isomers of the trainer's training structures are counted in its log)"
        )

    near = None
    if near_isomers is not None:
        near_table = NearIsomerTableRepository(app_settings.data_dir).load(near_isomers)
        check_near_table(near_table, near_isomers, everything)
        near = NearIsomerRivals(near_table, structure_keys.tolist(), device)
        typer.echo(
            f"Near table {near_isomers} read: {int((near.counts >= FEWEST_NEAR_ISOMERS).sum())} of the "
            f"{len(structure_keys)} structures have at least {FEWEST_NEAR_ISOMERS} near isomers ({_seconds(started)})"
        )
    shares = None
    if formula_bit_shares is not None:
        shares = FormulaShareRows(
            share_repository.load(formula_bit_shares), identities.formulas, network_config.fingerprint_size, device
        )
        typer.echo(
            f"Formula bit shares {formula_bit_shares} read: {shares.structures_with_shares} of the "
            f"{len(structure_keys)} structures have their formula's, {shares.formulas} formulas, "
            f"{shares.matrix_bytes / 1e6:.0f} MB on {device} ({_seconds(started)})"
        )
    pairs = None
    if synthetic_pairs is not None:
        pairs = SyntheticPairsRepository(app_settings.data_dir).load_pairs(synthetic_pairs)
        typer.echo(
            f"Synthetic pairs {synthetic_pairs} read: {len(pairs)} structures, {synthetic_share:.2f} of each step "
            f"({_seconds(started)})"
        )
    left_out, fold = None, None
    if folds is not None:
        left_out, fold = _fold_left_out(app_settings, folds, without_fold, structure_keys)
        typer.echo(
            f"Fold {without_fold} of {folds}: {len(left_out)} of the {len(structure_keys)} structures with spectra "
            "left out (the tuning structures among them are set aside as in the full network)"
        )
    provenance = {
        TRAINED_FROM_KEY: trained_from(
            CompetitionDataRepository(app_settings.data_dir).train_path,
            {}
            if supplement_known_only
            else {library: supplement_path(app_settings.data_dir, library) for library in supplements},
        )
    }
    if supplements and supplement_known_only:
        provenance["supplement_known_only"] = True
        provenance["known_only_supplements"] = supplement_counts
        provenance["known_only_exclusions"] = exclusion_counts
    review: dict = {
        "tuning_tautomers": "left out" if leave_out_tuning_tautomers else "trained on",
        "spectra_without_a_peak": "drawn",
        "keep_step": keep_step,
    }
    provenance[TRAINING_REVIEW_KEY] = review
    if shares is not None:
        share_manifest = share_repository.manifest(formula_bit_shares)
        provenance["formula_bit_shares"] = {
            "name": formula_bit_shares,
            "telling_weight": telling_weight,
            "structures_with_shares": shares.structures_with_shares,
            **{key: share_manifest[key] for key in SHARE_MANIFEST_COUNTS if key in share_manifest},
        }
    left_out_spectra = None
    if not draw_empty_spectra:
        # Review C10: a spectrum without a valid peak teaches the network to guess from the precursor alone.
        left_out_spectra = spectra_without_peaks(peak_arrays)
        review["spectra_without_a_peak"] = {"left_out": int(left_out_spectra.sum())}
        typer.echo(
            f"{int(left_out_spectra.sum())} spectra without a valid peak are not drawn (--draw-empty-spectra draws "
            "them; the tuning structures' are kept for measuring)"
        )
    if leave_out_off_precursor:
        off = off_precursor(
            [smiles_by_key[key] for key in structure_keys[structure_codes]],
            np.asarray(network_config.adducts, dtype=object)[peak_arrays.adduct_codes],
            peak_arrays.precursor_mzs,
            daltons=off_precursor_da,
        )
        provenance["left_out_off_precursor"] = int(off.sum())
        typer.echo(
            f"--leave-out-off-precursor: {int(off.sum())} of {len(off)} spectra more than "
            f"{off_precursor_da:g} Da from their label (the tuning structures' kept for measuring)"
        )
        left_out_spectra = off if left_out_spectra is None else left_out_spectra | off
    in_chunks = resume or chunk_minutes is not None
    checkpoints = None
    if in_chunks:
        checkpoints = FingerprintModelRepository(app_settings.data_dir).checkpoints(name)
    if resume and not checkpoints.exists():
        typer.echo(f"No checkpoint yet in {checkpoints.directory}; starting fresh (idempotent --resume)")
        resume = False
    trainer = FingerprintTrainer(network_config, training_config, device, checkpoints)
    with gpu_lock(gpu_lock_path):
        network, measurements = trainer.train(
            peak_arrays,
            structure_codes,
            fingerprints,
            left_out,
            structure_formulas,
            named_peaks,
            resume=resume,
            stop_after_minutes=chunk_minutes,
            others_waiting=None,
            structure_identities=identities,
            initial_weights=initial,
            near_isomers=near,
            supplement_from=supplement_from,
            synthetic_pairs=pairs,
            left_out_spectra=left_out_spectra,
            keep_step=keep_step,
            formula_shares=shares,
        )
    if trainer.stopped:
        typer.echo(f"The chunk ended at step {trainer.last_step}, in {_seconds(started)}: resume with --resume")
        raise typer.Exit(CHUNK_ENDED)
    initialized_from = None if initial is None else {"name": initial.name, "weights_hash": initial.weights_hash}
    directory = FingerprintModelRepository(app_settings.data_dir).save(
        name,
        network,
        training_config,
        measurements,
        fold,
        initialized_from,
        trained_on_everything=everything,
        about=provenance,
    )
    save_exposure(directory, exposure)
    if trainer.running_mean is not None:
        mean_directory = FingerprintModelRepository(app_settings.data_dir).save(
            running_mean_name,
            trainer.running_mean,
            training_config,
            trainer.running_mean_measurements,
            fold,
            initialized_from,
            trained_on_everything=everything,
            about={"running_mean_of": name, "running_mean": "the weights of the last step", **provenance},
        )
        save_exposure(mean_directory, exposure)
        last = trainer.running_mean_measurements[-1]
        typer.echo(
            f"Saved {mean_directory}: the running mean of {name}'s weights (decay {ema_decay}) at step {last.step}, "
            f"tuning Tanimoto {measured_text(last.tuning_tanimoto)}"
        )
    for measurement in measurements:
        without = measurement.tuning_tanimoto_without_formula
        typer.echo(
            f"  step {measurement.step}: training loss {measurement.training_loss:.4f}, tuning loss "
            f"{measured_text(measurement.tuning_loss)}, tuning Tanimoto {measured_text(measurement.tuning_tanimoto)}"
            + ("" if without is None else f" ({without:.4f} without the formula)")
            + separation_text(measurement)
        )
    if everything:
        # Nothing was set aside, so nothing was measured and the trainer kept the last weights, or those of
        # --keep-step: the step its held-out twin kept (review B2).
        typer.echo(
            f"Saved {directory}: trained on everything, the weights of "
            + (
                f"the last step, {measurements[-1].step}"
                if keep_step is None
                else f"step {keep_step} (--keep-step)"
            )
            + f", in {_seconds(started)}. For Kaggle only."
        )
        return
    if keep_step is not None:
        typer.echo(f"Saved {directory}: the weights of step {keep_step} (--keep-step), in {_seconds(started)}")
        return
    best = kept_measurement(measurements, KEPT_BY_RIVAL_RATE if separation_head else KEPT_BY_TANIMOTO)
    typer.echo(
        f"Saved {directory}: the weights of step {best.step}, tuning Tanimoto {measured_text(best.tuning_tanimoto)}"
        + (
            ""
            if best.tuning_rival_rate is None
            else f", tuning rival rate {best.tuning_rival_rate:.4f} (kept by it)"
        )
        + f", in {_seconds(started)}"
    )


def check_near_table(table: NearIsomerTable, name: str, everything: bool) -> None:
    """Refuse a near table built on everything (`near-isomers --everything`) for a network that is not, and the other
    way round: the first holds validation and tuning structures as true and wrong structures."""
    if bool(table.about.get("everything", False)) != everything:
        raise typer.BadParameter(
            f"--near-isomers {name!r} was built {'without' if everything else 'with'} --everything: a network trained "
            "on everything reads a table built on everything, and only such a network does"
        )


def _training_spectra(
    app_settings: AppSettings, source: str, network_config: FingerprintNetworkConfig, everything: bool = False
) -> tuple[PeakArrays, np.ndarray, np.ndarray, dict[str, str]]:
    repository = CompetitionDataRepository(app_settings.data_dir)
    if everything:
        training_structures, rows = _every_training_row(repository, network_config.adducts)
    else:
        training_structures, rows = _training_rows(repository, source, network_config.adducts)
    peak_arrays = training_peak_arrays(repository.iter_training_peak_batches(), network_config, rows)
    keys = training_structures[STRUCTURE_KEY].to_numpy()[peak_arrays.rows]
    if network_config.collision_energy:
        peak_arrays = _with_conditions(repository, peak_arrays)
        _echo_energy_kinds(peak_arrays, training_structures[SOURCE].to_numpy()[peak_arrays.rows])
    structure_keys, structure_codes = np.unique(keys, return_inverse=True)
    smiles_by_key = dict(zip(training_structures[STRUCTURE_KEY], training_structures[SMILES], strict=True))
    return peak_arrays, structure_keys, structure_codes, smiles_by_key


def _with_supplements(
    app_settings: AppSettings,
    network_config: FingerprintNetworkConfig,
    peak_arrays: PeakArrays,
    structure_keys: np.ndarray,
    structure_codes: np.ndarray,
    smiles_by_key: dict[str, str],
    supplements: tuple[str, ...],
    everything: bool,
    training_signatures: np.ndarray | None = None,
    allowed_keys: Collection[str] | None = None,
    excluded_table: pd.DataFrame | None = None,
) -> tuple[PeakArrays, np.ndarray, np.ndarray, int, dict]:
    supplement_from = len(structure_keys)
    base_key_set = {str(key) for key in structure_keys}
    keys = list(structure_keys[structure_codes])
    row_offset = int(peak_arrays.rows.max()) + 1 if len(peak_arrays.rows) else 0
    counts = {}
    keyer = ConnectivityKeyer() if excluded_table is not None and not excluded_table.empty else None
    for name in supplements:
        try:
            path = supplement_path(app_settings.data_dir, name)
        except FileNotFoundError as error:
            raise typer.BadParameter(str(error)) from error
        supplement = CompetitionDataRepository(app_settings.data_dir, training_file=path)
        table = supplement.read_training_structures()
        rows, left_out = trainable_supplement_rows(path, everything, training_signatures, allowed_keys=allowed_keys)
        arrays = training_peak_arrays(supplement.iter_training_peak_batches(), network_config, rows)
        if network_config.collision_energy:
            arrays = _with_conditions(supplement, arrays)
        supplement_keys = table[STRUCTURE_KEY].to_numpy()[arrays.rows]
        if allowed_keys is not None:
            added_keys = {str(key) for key in supplement_keys}
            assert_zero_supplement_overlap(
                added_keys,
                allowed_keys,
                excluded_table if excluded_table is not None else pd.DataFrame(columns=[STRUCTURE_KEY, SMILES]),
                smiles_by_key,
                connectivity_keyer=keyer,
            )
            if not added_keys.issubset(base_key_set):
                raise ValueError(
                    f"supplement {name} (known-only) attempted to add {len(added_keys - base_key_set)} new structures"
                )
        for key, smiles in zip(table[STRUCTURE_KEY], table[SMILES], strict=True):
            smiles_by_key.setdefault(key, smiles)
        peak_arrays = appended_peak_arrays(peak_arrays, arrays, row_offset)
        row_offset += len(table)
        keys.extend(supplement_keys.tolist())
        counts[name] = {
            "sha256": file_sha256(path),
            "spectra": len(arrays.rows),
            "structures": len(set(supplement_keys)),
            **left_out,
        }
        typer.echo(
            f"Supplement {name}: {len(arrays.rows)} spectra of {len(set(supplement_keys))} structures "
            f"({counts[name]['left_out_held']} spectra of validation or tuning structures and "
            f"{counts[name]['left_out_licence']} without an open licence left out)"
        )
    known = {key: code for code, key in enumerate(structure_keys)}
    new_keys = np.array(sorted(set(keys) - set(known)), dtype=object)
    if allowed_keys is not None and len(new_keys) > 0:
        raise ValueError(f"--supplement-known-only added {len(new_keys)} unseen structures")
    for code, key in enumerate(new_keys, start=supplement_from):
        known[key] = code
    all_keys = np.concatenate([structure_keys.astype(object), new_keys])
    codes = np.array([known[key] for key in keys], dtype=structure_codes.dtype)
    typer.echo(f"{len(new_keys)} structures new to the network, after the training file's {supplement_from}")
    return peak_arrays, all_keys, codes, supplement_from, counts


def _train_probe(
    app_settings: AppSettings,
    name: str,
    source: str,
    embeddings: str,
    collision_energy: bool,
    training_config: FingerprintTrainingConfig,
    exposure,
) -> None:
    started = time.perf_counter()
    network_config = EmbeddingFingerprintConfig(collision_energy=collision_energy)
    repository = CompetitionDataRepository(app_settings.data_dir)
    training_structures, rows = _training_rows(repository, source, network_config.adducts)
    keys = training_structures[STRUCTURE_KEY].to_numpy()[rows]
    smiles_by_key = dict(zip(training_structures[STRUCTURE_KEY], training_structures[SMILES], strict=True))
    del training_structures
    structure_keys, structure_codes = np.unique(keys, return_inverse=True)
    codes = {adduct: code for code, adduct in enumerate(network_config.adducts)}
    adduct_codes = np.array([codes[adduct] for adduct in repository.read_training_adducts()[rows]], dtype=np.int64)
    store = SpectrumEmbeddingRepository(app_settings.data_dir)
    about = store.description(embeddings)
    parts = -(-about["spectra"] // about["part_size"])
    found = store.take(embeddings, parts, rows)
    typer.echo(
        f"{len(rows)} training spectra of {len(structure_keys)} structures, their embeddings read from "
        f"{embeddings} ({parts} parts), in {_seconds(started)}"
    )
    conditions = None
    if collision_energy:
        arrays = PeakArrays(
            rows=rows,
            mzs=np.zeros((len(rows), 1), dtype=np.float32),
            intensities=np.zeros((len(rows), 1), dtype=np.float32),
            precursor_mzs=np.zeros(len(rows), dtype=np.float32),
            adduct_codes=adduct_codes,
        )
        conditions = _with_conditions(repository, arrays).conditions
    fingerprints = StructureFingerprinter(
        network_config.fingerprint_radius, network_config.fingerprint_size, cache_size=0
    ).bits([smiles_by_key[key] for key in structure_keys])
    device = default_device()
    typer.echo(f"{len(structure_keys)} structures fingerprinted; training on {device} ({_seconds(started)})")
    head, measurements = EmbeddingFingerprintTrainer(network_config, training_config, device).train(
        found, adduct_codes, conditions, structure_codes, fingerprints
    )
    directory = FingerprintModelRepository(app_settings.data_dir).save_head(
        name, head, training_config, measurements, {"pass": embeddings, **about}
    )
    save_exposure(directory, exposure)
    for measurement in measurements:
        typer.echo(
            f"  step {measurement.step}: training loss {measurement.training_loss:.4f}, "
            f"tuning loss {measurement.tuning_loss:.4f}, tuning Tanimoto {measurement.tuning_tanimoto:.4f}"
        )
    best = max(measurements, key=lambda measurement: measurement.tuning_tanimoto)
    typer.echo(
        f"Saved {directory}: the weights of step {best.step}, tuning Tanimoto {best.tuning_tanimoto:.4f}, "
        f"in {_seconds(started)}"
    )


def _training_rows(
    repository: CompetitionDataRepository, source: str, adducts: tuple[str, ...]
) -> tuple[pd.DataFrame, np.ndarray]:
    # P2's library is every spectrum but those of the validation structures: exactly what the network may see.
    training_structures, split = fingerprint_near.p2_split(repository, source)
    rows = np.asarray(sorted(split.library_rows), dtype=np.int64)
    return training_structures, rows[np.isin(repository.read_training_adducts()[rows], list(adducts))]


def _every_training_row(
    repository: CompetitionDataRepository, adducts: tuple[str, ...]
) -> tuple[pd.DataFrame, np.ndarray]:
    """`fingerprint train --everything`: every row of the training file, in file order, whose adduct is one of
    `adducts`, the validation structures' and the tuning structures' included; and the training structures' table."""
    training_structures = repository.read_training_structures()
    return training_structures, np.flatnonzero(np.isin(repository.read_training_adducts(), list(adducts)))


def _with_conditions(repository: CompetitionDataRepository, arrays: PeakArrays) -> PeakArrays:
    """`arrays` with each spectrum's condition features, read from its file; unknown where the file has none."""
    acquisition = repository.read_training_acquisition(ACQUISITION_COLUMNS).iloc[arrays.rows]
    conditions = condition_matrix(
        acquisition[COLLISION_ENERGIES].tolist(),
        acquisition[ENERGY_UNIT].tolist(),
        acquisition[INSTRUMENT].tolist(),
    )
    return arrays.model_copy(update={"conditions": conditions})


def _echo_energy_kinds(arrays: PeakArrays, sources: np.ndarray) -> None:
    """How many training spectra read a collision energy, by source and by kind (eV, NCE, unknown)."""
    table = pd.crosstab(pd.Series(sources, name="source"), pd.Series(energy_kinds(arrays.conditions), name="kind"))
    table = table.reindex(columns=[kind.value for kind in EnergyKind], fill_value=0)
    typer.echo(f"The training spectra's collision energy by source and kind ({len(arrays.rows)} spectra):")
    typer.echo(table.to_string())
    typer.echo("total: " + ", ".join(f"{kind} {int(table[kind].sum())}" for kind in table.columns))


def structure_formula_features(smiles: list[str]) -> np.ndarray:
    found = np.full((len(smiles), FORMULA_FEATURES), np.nan, dtype=np.float32)
    for position, structure in enumerate(smiles):
        vector = smiles_formula_vector(structure)
        if vector is not None:
            found[position] = formula_features(vector[None, :])[0]
    return found


def structure_identities(smiles: list[str]) -> StructureIdentities:
    chunks = [smiles[start : start + KEYED_AT_A_TIME] for start in range(0, len(smiles), KEYED_AT_A_TIME)]
    with Pool(NAMING_PROCESSES) as pool:
        formulas = [found for chunk in pool.map(_formulas, chunks) for found in chunk]
        sizes = Counter(formula for formula in formulas if formula is not None)
        shared = [
            position for position, formula in enumerate(formulas) if formula is not None and sizes[formula] > 1
        ]
        keyed_chunks = [
            [smiles[position] for position in shared[start : start + KEYED_AT_A_TIME]]
            for start in range(0, len(shared), KEYED_AT_A_TIME)
        ]
        keyed = [key for chunk in pool.map(_connectivity_keys, keyed_chunks) for key in chunk]
    keys: list[str | None] = [None] * len(smiles)
    for position, key in zip(shared, keyed, strict=True):
        keys[position] = key
    return StructureIdentities(formulas=tuple(formulas), connectivity_keys=tuple(keys))


def _formulas(smiles: list[str]) -> list[str | None]:
    return [smiles_formula(one) for one in smiles]


def _connectivity_keys(smiles: list[str]) -> list[str | None]:
    keyer = ConnectivityKeyer(cache_size=0)
    return [keyer.key(one) for one in smiles]


def initial_weights(
    repository: FingerprintModelRepository,
    name: str,
    network_config: FingerprintNetworkConfig,
    everything: bool = False,
) -> InitialWeights:
    if not repository.exists(name) or repository.reads_embeddings(name):
        raise typer.BadParameter(f"--initialize-from: no fingerprint network {name!r} in {repository.directory}")
    if repository.trained_on_everything(name) and not everything:
        raise typer.BadParameter(
            f"--initialize-from {name!r} was trained on everything: it starts only a network trained with --everything"
        )
    network = repository.load(name, torch.device("cpu"), local_scoring=False)
    theirs, ours = network.config.model_dump(mode="json"), network_config.model_dump(mode="json")
    # A head or marker this network adds starts fresh; every other setting is the saved network's.
    added = ("separation_head", "synthetic_marker")
    if ours["reader"] == SpectrumReader.PEAK_TRANSFORMER:
        added += ("formula_input",)
    differing = [key for key in ours if key not in added and theirs.get(key) != ours[key]]
    if differing:
        raise typer.BadParameter(
            f"--initialize-from {name!r}: its network differs from this one in "
            + "; ".join(f"{key} ({theirs.get(key)!r} there, {ours[key]!r} here)" for key in differing)
        )
    if theirs["separation_head"] and not ours["separation_head"]:
        raise typer.BadParameter(f"--initialize-from {name!r} has the separation head: give --separation-head too")
    if theirs["formula_input"] and not ours["formula_input"]:
        raise typer.BadParameter(f"--initialize-from {name!r} reads the formula: give --formula too")
    return InitialWeights(name=name, weights_hash=repository.weights_hash(name), state=network.state_dict())


def _fold_left_out(
    app_settings: AppSettings, folds: str, without_fold: int, structure_keys: np.ndarray
) -> tuple[np.ndarray, dict]:
    """The codes (places in `structure_keys`) of the structures of fold `without_fold` of the fold table `folds`, and
    what the network's description keeps of it. Refused when a structure with spectra is not in the table."""
    tables = FoldTableRepository(app_settings.data_dir)
    if not tables.exists(folds):
        raise typer.BadParameter(f"no fold table {folds!r} in {tables.directory}")
    table = tables.load(folds)
    fold_of_key = dict(zip(table[FOLD_KEY].astype(str), table[FOLD].astype(int), strict=True))
    missing = [str(key) for key in structure_keys if str(key) not in fold_of_key]
    if missing:
        raise typer.BadParameter(f"{len(missing)} structures with spectra are not in {folds}: {missing[0]}")
    count = int(table[FOLD].max()) + 1
    if without_fold >= count:
        raise typer.BadParameter(f"{folds} has {count} folds: --without-fold is 0 to {count - 1}")
    codes = np.flatnonzero(np.array([fold_of_key[str(key)] == without_fold for key in structure_keys]))
    about = {"table": folds, "sha256": tables.sha256(folds), "without": without_fold, "structures": len(codes)}
    return codes, about


def _seconds(started: float) -> str:
    return f"{time.perf_counter() - started:.0f} s"


app.command("near-isomers")(fingerprint_near.near_isomers)
app.command("derivative-table")(fingerprint_synthetic.derivative_table)
app.command("derivative-fragments")(fingerprint_synthetic.derivative_fragments)
app.command("structure-arrays")(fingerprint_synthetic.structure_arrays)


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
