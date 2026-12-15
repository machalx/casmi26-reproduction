"""CASMI towers."""

import os
import time
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import torch
import typer

from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_database import combined_structures
from src.candidates.structure_table import EXACT_MASS, structure_table
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.scorer_identity import scorer_identities, twins_of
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
from src.encoder.repository.spectrum_encoder_repository import SpectrumEncoderRepository
from src.evaluation.added_catalog import added_catalog, held_out_keys, held_out_structures
from src.evaluation.datamodels import TuningExamConfig
from src.evaluation.local_panel import store_json
from src.evaluation.model_exposure import fit_inputs, save_exposure
from src.evaluation.panel_structures import structure_features
from src.evaluation.public_references import supplement_names, supplement_path, trainable_supplement_rows
from src.evaluation.tuning_exam import TuningExamSplitter
from src.evaluation.validation_split import (
    DEFAULT_HELD_OUT_SOURCE,
    ORGANIZER_SOURCES,
    NoveltyProtocol,
    NoveltySplitter,
)
from src.spectra.acquisition import condition_matrix
from src.spectra.datamodels import PeakArrays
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
from src.spectra.repository.lotus_references import LotusReferenceRepository
from src.spectra.repository.prediction_reference_repository import (
    MASSBANK_FILE,
    MASSSPECGYM_FILE,
    PredictionReferenceRepository,
)
from src.spectra.tuning_split import tuning_structures
from src.towers.datamodels import TowerMeasurement, TowerTrainingConfig, TwoTowerConfig
from src.towers.repository.added_catalog_repository import AddedCatalogRepository
from src.towers.repository.two_tower_repository import EVERYTHING_KEY, TwoTowerRepository
from src.towers.scan_sampling import CONDITION_COLUMNS, ScanSampling
from src.towers.trainer import CHOSEN_BY, TwoTowerTrainer

app = typer.Typer(add_completion=False, no_args_is_help=True)

COCONUT_RELEASE = Path("catalog-releases") / "current"


@app.callback()
def towers() -> None:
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
    bin_width: Annotated[float, typer.Option(help="The width of an m/z bin, in Da.")] = TwoTowerConfig().bin_width,
    hidden_size: Annotated[int, typer.Option(help="The width of the spectrum tower's hidden layers.")] = (
        TwoTowerConfig().hidden_size
    ),
    embedding_size: Annotated[int, typer.Option(help="The length of an embedding.")] = (
        TwoTowerConfig().embedding_size
    ),
    steps: Annotated[int, typer.Option(help="Training steps.")] = TowerTrainingConfig().steps,
    batch_size: Annotated[int, typer.Option(help="Spectra a step.")] = TowerTrainingConfig().batch_size,
    isomers: Annotated[
        int, typer.Option(help="Wrong structures of its own mass shown beside each spectrum's true one.")
    ] = TowerTrainingConfig().isomers,
    temperature: Annotated[
        float, typer.Option(help="The loss's temperature: smaller looks only at the closest wrong structures.")
    ] = TowerTrainingConfig().temperature,
    learning_rate: Annotated[float, typer.Option(help="The largest learning rate.")] = (
        TowerTrainingConfig().learning_rate
    ),
    mined_from: Annotated[
        int,
        typer.Option(
            help="Draw this many wrong structures of the mass and show the --isomers the towers score highest; 0 "
            "shows them as drawn."
        ),
    ] = TowerTrainingConfig().mined_from,
    public_weight: Annotated[
        float,
        typer.Option(help="How many times as often a structure with public spectra is drawn as an organizer's."),
    ] = TowerTrainingConfig().public_weight,
    peak_dropout: Annotated[
        float, typer.Option(help="The chance that a peak is left out of a spectrum in a training step.")
    ] = TowerTrainingConfig().peak_dropout,
    evaluate_every: Annotated[
        int, typer.Option(help="Steps between two measurements on the tuning structures.")
    ] = (TowerTrainingConfig().evaluate_every),
    external: Annotated[
        bool,
        typer.Option(help="Draw wrong structures from the external structures too, not only the training ones."),
    ] = True,
    initialize_from_encoder: Annotated[
        str | None,
        typer.Option(help="A spectrum encoder whose weights the spectrum tower starts from."),
    ] = None,
    seed: Annotated[int, typer.Option(min=0, help="Weight initialization and training draws.")] = 0,
    tuning_seed: Annotated[
        int | None, typer.Option(min=0, help="Fix the inner early-stopping split and scans.")
    ] = None,
    own_tuning_structures: Annotated[
        bool,
        typer.Option(
            "--own-tuning-structures",
            help="With --seed other than the exam's and no --tuning-seed: set aside the structures --seed draws, "
            "and so train on most of the exam's tuning structures (review B10). Refused without it.",
        ),
    ] = False,
    formula_negatives: Annotated[
        int,
        typer.Option(min=0, help="Reserve mass-negative slots for wrong structures of exactly the same formula."),
    ] = 0,
    pair_peaks: Annotated[int, typer.Option(min=0, help="Add peak-pair attention over up to this many peaks.")] = 0,
    scan_sampling: ScanSampling = ScanSampling.UNIFORM,
    spectrum_legs: Annotated[
        bool,
        typer.Option(
            help="The spectrum tower of three legs: fragments, neutral losses, and the conditions (adduct, precursor, collision energy, instrument), read apart and fused."
        ),
    ] = False,
    initialize_from_towers: Annotated[
        str | None,
        typer.Option(
            help="Saved towers both towers start from (a fine-tune); their shape replaces the shape options."
        ),
    ] = None,
    added_catalog_name: Annotated[
        str | None,
        typer.Option(
            "--added-catalog",
            help="An added catalog built by `towers added-catalog`: its structures join the database, the tuning "
            "measure's pools hold them, and only --added-negatives draws them.",
        ),
    ] = None,
    added_negatives: Annotated[
        int, typer.Option(min=0, help="Draw this many of the --isomers slots from the added catalog's structures.")
    ] = 0,
    massbank_pairs: Annotated[
        bool,
        typer.Option(
            help="Train on MassBank's measured spectra too, without those of validation or tuning structures or "
            "their tautomers."
        ),
    ] = False,
    massspecgym_pairs: Annotated[
        bool,
        typer.Option(
            help="Train on MassSpecGym's spectra that are not copies of training spectra too: without those of validation or tuning structures or their tautomers, or every one with --everything."
        ),
    ] = False,
    supplement: Annotated[
        list[str] | None,
        typer.Option(
            help="this model: also train on a public library's spectra as pairs, as `build_public_sources references` built them (enveda-zenodo, msnlib, gnps, mona; repeat or comma-separate for several): the rows `trainable_supplement_rows` gives, without those of validation or tuning structures or their tautomers except with --everything. Their structures join the database and are never set aside for tuning."
        ),
    ] = None,
    everything: Annotated[
        bool,
        typer.Option(
            help="Train on every training spectrum, the validation and tuning structures included, and keep the last weights: a network for a Kaggle submission only, never scored locally."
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
    tautomers_as_wrong_structures: Annotated[
        bool,
        typer.Option(
            "--tautomers-as-wrong-structures",
            help="The trainer as it was until 2026-11-26 (review B7): a tautomer of the true structure under another "
            "key may be drawn as a wrong structure. By default it is masked in the loss and the masked draws counted.",
        ),
    ] = False,
    leave_out_tuning_tautomers: Annotated[
        bool,
        typer.Option(
            "--leave-out-tuning-tautomers/--train-on-tuning-tautomers",
            help=TUNING_TAUTOMERS_HELP + " Here they are never shown as a wrong structure either.",
        ),
    ] = True,
    draw_empty_spectra: Annotated[bool, typer.Option("--draw-empty-spectra", help=EMPTY_SPECTRA_HELP)] = False,
    keep_step: Annotated[int | None, typer.Option(min=1, help=KEEP_STEP_HELP)] = None,
    tuning_spectra: Annotated[
        int,
        typer.Option(
            min=0,
            help="The most tuning spectra measured at each evaluation, drawn by the tuning seed; 0 measures every one "
            "(review B3: about 42,600, a standard error near 0.004 where 2,000 give 0.010). 2000 reads as every "
            "tower stored until 2026-11-26 was read.",
        ),
    ] = 0,
    workers: Annotated[
        int, typer.Option(min=1, help="Processes that find the tautomers among the database's structures.")
    ] = max(1, (os.cpu_count() or 2) - 2),
) -> None:
    app_settings: AppSettings = ctx.obj
    check_tuning_draw(seed, tuning_seed, everything, own_tuning_structures)
    try:
        supplements = supplement_names(supplement or ())
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    # Review B13 is the default: a supplement's copies of a training spectrum are left out. Nothing to do without one.
    leave_out_training_copies = leave_out_training_copies and bool(supplements)
    if formula_negatives and (not external or formula_negatives > isomers or mined_from > isomers):
        raise typer.BadParameter(
            "--formula-negatives requires external candidates and a quota within unmined --isomers"
        )
    if added_negatives and (added_catalog_name is None or added_negatives + formula_negatives > isomers):
        raise typer.BadParameter("--added-negatives requires --added-catalog and a quota within --isomers")
    if (massbank_pairs or massspecgym_pairs or supplements) and scan_sampling != ScanSampling.UNIFORM:
        raise typer.BadParameter("pairs from a supplement draw scans uniformly: drop --scan-sampling")
    if everything and massbank_pairs:
        raise typer.BadParameter("--everything trains on the competition's spectra: drop --massbank-pairs")
    if initialize_from_towers and (initialize_from_encoder or pair_peaks):
        raise typer.BadParameter("--initialize-from-towers keeps the saved shape: drop --initialize-from-encoder")
    exposure = fit_inputs(
        app_settings.data_dir,
        source,
        SpectrumEncoderRepository(app_settings.data_dir).weights_path(initialize_from_encoder).parent
        if initialize_from_encoder
        else None,
    )
    network_config = TwoTowerConfig(
        bin_width=bin_width,
        hidden_size=hidden_size,
        embedding_size=embedding_size,
        pair_peaks=pair_peaks,
        spectrum_legs=spectrum_legs,
    )
    training_config = TowerTrainingConfig(
        steps=steps,
        batch_size=batch_size,
        isomers=isomers,
        temperature=temperature,
        mined_from=mined_from,
        public_weight=public_weight,
        learning_rate=learning_rate,
        peak_dropout=peak_dropout,
        evaluate_every=evaluate_every,
        seed=seed,
        tuning_seed=tuning_seed,
        formula_negatives=formula_negatives,
        added_negatives=added_negatives,
        scan_sampling=scan_sampling,
        # With --everything no structure is set aside: nothing to stop by, and the last weights are kept.
        **({"tuning_share": 0.0} if everything else {}),
    )
    device = default_device()
    initial_state = None
    initial_network_state = None
    if initialize_from_towers is not None:
        try:
            parent = TwoTowerRepository(app_settings.data_dir).load(initialize_from_towers, device)
        except FileNotFoundError as error:
            raise typer.BadParameter(str(error)) from error
        network_config, initial_network_state = parent.config, parent.state_dict()
        del parent
    if initialize_from_encoder is not None:
        try:
            initial_state = (
                SpectrumEncoderRepository(app_settings.data_dir).load(initialize_from_encoder, device).state_dict()
            )
        except FileNotFoundError as error:
            raise typer.BadParameter(str(error)) from error
    started = time.perf_counter()

    repository = CompetitionDataRepository(app_settings.data_dir)
    training_structures = repository.read_training_structures()
    external_repository = StructureDatabaseRepository(app_settings.data_dir)
    external_structures = external_repository.load() if external and external_repository.exists() else None
    if formula_negatives and external_structures is None:
        raise typer.BadParameter("--formula-negatives requires an external structure database")
    # P2's library is what the towers may read; P3's candidates are the structures they may be shown as wrong ones:
    # the training structures and the external ones, without any validation structure.
    connectivity_keyer = ConnectivityKeyer()
    training_table = structure_table(training_structures)
    if everything:
        # Every spectrum is read, and every structure may be a wrong one: nothing is held out.
        library_rows = np.arange(len(training_structures))
        database = combined_structures(training_table, external_structures)[[STRUCTURE_KEY, SMILES, EXACT_MASS]]
        database = database.reset_index(drop=True)
    else:
        splits = NoveltySplitter(connectivity_keyer, source).split(
            training_structures, training_table, [NoveltyProtocol.P2, NoveltyProtocol.P3], external_structures
        )
        library_rows = splits[NoveltyProtocol.P2].library_rows
        database = splits[NoveltyProtocol.P3].candidate_database[[STRUCTURE_KEY, SMILES, EXACT_MASS]]
        database = database.reset_index(drop=True)
    added_rows = None
    if added_catalog_name is not None:
        try:
            added = AddedCatalogRepository(app_settings.data_dir).load(added_catalog_name)
        except FileNotFoundError as error:
            raise typer.BadParameter(str(error)) from error
        added = added[~added[STRUCTURE_KEY].isin(database[STRUCTURE_KEY])][database.columns]
        added_rows = np.arange(len(database), len(database) + len(added))
        database = pd.concat([database, added], ignore_index=True)
        typer.echo(f"Added catalog {added_catalog_name}: {len(added)} structures join the database")
    peak_arrays = training_peak_arrays(repository.iter_training_peak_batches(), network_config, library_rows)
    if network_config.spectrum_legs:
        peak_arrays = _with_conditions(repository, peak_arrays)
    typer.echo(f"{len(peak_arrays.rows)} training spectra of the towers' adducts, read in {_seconds(started)}")

    keys = training_structures[STRUCTURE_KEY].to_numpy()[peak_arrays.rows]
    structure_keys, structure_codes = np.unique(keys, return_inverse=True)
    # A structure is public when a source other than the organizer's has a spectrum of it.
    public_rows = ~training_structures[SOURCE].isin(list(ORGANIZER_SOURCES)).to_numpy()[peak_arrays.rows]
    is_public = np.zeros(len(structure_keys), dtype=bool)
    is_public[structure_codes[public_rows]] = True

    set_aside = set(
        structure_keys[
            tuning_structures(
                structure_codes,
                training_config.tuning_share,
                seed if training_config.tuning_seed is None else training_config.tuning_seed,
            )
        ]
    )
    exam_keys = (
        set()
        if everything
        else set(
            TuningExamSplitter(ConnectivityKeyer(), TuningExamConfig()).tuning_structure_keys(
                training_structures, repository.read_training_adducts(), library_rows
            )
        )
    )
    typer.echo(f"{len(set_aside)} tuning structures set aside, the exam's: {set_aside == exam_keys}")
    added_data = added_rows is not None or massbank_pairs or massspecgym_pairs or supplements
    if not everything and added_data and set_aside != exam_keys:
        raise typer.BadParameter("the set-aside structures are not the exam's, which the added data left out")
    trained_only = None
    pair_files = [
        (label, path, None)
        for chosen, label, path in (
            (massbank_pairs, "MassBank", MASSBANK_FILE),
            (massspecgym_pairs, "MassSpecGym", MASSSPECGYM_FILE),
        )
        if chosen
    ]

    left_out_by_label: dict[str, dict[str, int]] = {}
    training_signatures = training_file_signatures(app_settings.data_dir) if leave_out_training_copies else None
    for library in supplements:
        try:
            path = supplement_path(app_settings.data_dir, library)
        except FileNotFoundError as error:
            raise typer.BadParameter(str(error)) from error
        rows, left_out_by_label[library] = trainable_supplement_rows(path, everything, training_signatures)
        pair_files.append((library, path, rows))
    trained_from_files = trained_from(
        repository.train_path, {label: app_settings.data_dir / path for label, path, _ in pair_files}
    )

    held_out = {} if everything else held_out_structures(splits[NoveltyProtocol.P2], training_table, exam_keys)
    competition_spectra = len(peak_arrays.rows)
    pair_spectra: dict[str, int] = {}
    row_offset = len(training_structures)
    for label, path, readable_rows in pair_files:
        pair_arrays, pair_keys, pair_table, file_rows = _supplement_pairs(
            app_settings, path, label, network_config, connectivity_keyer, held_out, readable_rows
        )
        new_keys = np.array(sorted(set(pair_keys) - set(structure_keys)), dtype=structure_keys.dtype)
        absent = pair_table[STRUCTURE_KEY].isin(set(new_keys)) & ~pair_table[STRUCTURE_KEY].isin(
            database[STRUCTURE_KEY]
        )
        database = pd.concat([database, pair_table[absent][database.columns]], ignore_index=True)
        code_of_key = {key: code for code, key in enumerate(np.concatenate([structure_keys, new_keys]))}
        pair_codes = np.array([code_of_key[key] for key in pair_keys], dtype=structure_codes.dtype)
        structure_keys = np.concatenate([structure_keys, new_keys])
        structure_codes = np.concatenate([structure_codes, pair_codes])
        is_public = np.concatenate([is_public, np.zeros(len(new_keys), dtype=bool)])
        is_public[pair_codes] = True
        peak_arrays = appended_peak_arrays(peak_arrays, pair_arrays, row_offset)
        row_offset += file_rows
        pair_spectra[label] = len(pair_keys)
        typer.echo(
            f"{label} pairs: {len(pair_keys)} spectra of {len(set(pair_keys))} structures, "
            f"{len(new_keys)} of them new to the towers"
        )
    if pair_files:
        trained_only = np.arange(len(structure_codes)) >= competition_spectra
    row_of_key = {key: row for row, key in enumerate(database[STRUCTURE_KEY])}
    missing = [key for key in structure_keys if key not in row_of_key]
    if missing:
        raise typer.BadParameter(
            f"{len(missing)} training structures are not in the structure database: {missing[0]}"
        )
    database_rows = np.array([row_of_key[key] for key in structure_keys], dtype=np.int64)
    formula_candidates = None
    if formula_negatives:
        formula_candidates = (
            database[SMILES].tolist(),
            database[STRUCTURE_KEY].isin(external_structures[STRUCTURE_KEY]).to_numpy(),
        )
    structure_bits = StructureFingerprinter(
        network_config.fingerprint_radius, network_config.fingerprint_size, cache_size=0
    ).set_bits(database[SMILES].tolist())
    typer.echo(f"{len(database)} database structures fingerprinted in {_seconds(started)}; training on {device}")

    scan_groups = None
    conditions = None
    if scan_sampling != ScanSampling.UNIFORM:
        sources = training_structures[SOURCE].iloc[peak_arrays.rows].fillna("").to_numpy()
        acquisition = (
            repository.read_training_acquisition(CONDITION_COLUMNS).iloc[peak_arrays.rows].astype("string")
        )
        for field in CONDITION_COLUMNS:
            acquisition[field] = acquisition[field].str.strip().fillna("")
        acquisition["adduct"] = peak_arrays.adduct_codes
        conditions = pd.factorize(pd.MultiIndex.from_frame(acquisition))[0]
        scan_groups = (sources, conditions if scan_sampling == ScanSampling.SOURCE_CONDITION else None)
    left_out_spectra = None
    off_precursor_count = None
    if leave_out_off_precursor:
        left_out_spectra = off_precursor(
            database[SMILES].to_numpy()[database_rows[structure_codes]],
            np.asarray(network_config.adducts, dtype=object)[peak_arrays.adduct_codes],
            peak_arrays.precursor_mzs,
            daltons=off_precursor_da,
        )
        off_precursor_count = int(left_out_spectra.sum())
        typer.echo(
            f"--leave-out-off-precursor: {off_precursor_count} of {len(left_out_spectra)} spectra more than "
            f"{off_precursor_da:g} Da from their label (the tuning structures' kept for measuring)"
        )
    # Review C10: a spectrum without a valid peak teaches the towers to guess from the precursor alone.
    review: dict = {"spectra_without_a_peak": "drawn"}
    if not draw_empty_spectra:
        empty = spectra_without_peaks(peak_arrays)
        left_out_spectra = empty if left_out_spectra is None else left_out_spectra | empty
        review["spectra_without_a_peak"] = {"left_out": int(empty.sum())}
        typer.echo(
            f"{int(empty.sum())} spectra without a valid peak are not drawn (--draw-empty-spectra draws them)"
        )
    # Review B7: which database rows are one structure for the scorer as a training or tuning structure is.
    identities, hidden_rows = None, None
    tuning_twins = leave_out_tuning_tautomers and not everything and bool(set_aside)
    if not tautomers_as_wrong_structures or tuning_twins:
        identities = scorer_identities(database[SMILES].tolist(), database_rows, workers)
        typer.echo(
            f"{int((identities != np.arange(len(identities))).sum())} database rows are a tautomer of an earlier "
            f"row with spectra or of its twin, found in {_seconds(started)}"
        )
    review["tuning_tautomers"] = "trained on"
    if tuning_twins:
        code_of_key = {key: code for code, key in enumerate(structure_keys)}
        hidden_rows = twins_of(identities, database_rows[[code_of_key[key] for key in sorted(set_aside)]])
        of_twins = np.isin(database_rows[structure_codes], hidden_rows)
        left_out_spectra = of_twins if left_out_spectra is None else left_out_spectra | of_twins
        review["tuning_tautomers"] = {
            "hidden_rows": len(hidden_rows),
            "left_out_structures": int(np.isin(database_rows, hidden_rows).sum()),
            "left_out_spectra": int(of_twins.sum()),
        }
        typer.echo(
            f"--leave-out-tuning-tautomers: {len(hidden_rows)} database rows are a tuning structure's tautomer and "
            f"are never shown; {review['tuning_tautomers']['left_out_structures']} of them have spectra "
            f"({int(of_twins.sum())}), which are not trained on"
        )
    if keep_step is not None and keep_step > steps:
        raise typer.BadParameter(f"--keep-step {keep_step} is past the training's {steps} steps")
    trainer = TwoTowerTrainer(network_config, training_config, device)
    network, measurements = trainer.train(
        peak_arrays,
        structure_codes,
        database_rows,
        structure_bits,
        database[EXACT_MASS].to_numpy(),
        initial_state,
        is_public,
        formula_candidates,
        scan_groups,
        initial_network_state,
        added_rows,
        trained_only,
        left_out_spectra,
        structure_identities=None if tautomers_as_wrong_structures else identities,
        hidden_rows=hidden_rows,
        keep_step=keep_step,
        measured_spectra=tuning_spectra or None,
    )
    review["tautomers_of_the_true_structure"] = (
        "may be drawn as wrong structures"
        if tautomers_as_wrong_structures
        else {"masked_draws": trainer.masked_twin_draws, "of_draws": trainer.wrong_structure_draws}
    )
    review["tuning_spectra_measured"] = tuning_spectra or "every one"
    review["keep_step"] = keep_step
    review["kept"] = None if trainer.kept is None else trainer.kept.model_dump(mode="json")
    provenance = {TRAINED_FROM_KEY: trained_from_files, TRAINING_REVIEW_KEY: review}
    if off_precursor_count is not None:
        provenance["left_out_off_precursor"] = off_precursor_count
    if initialize_from_towers is not None:
        provenance["fine_tuned_from"] = {
            "name": initialize_from_towers,
            "weights_sha256": TwoTowerRepository(app_settings.data_dir).weights_hash(initialize_from_towers),
        }
    if added_catalog_name is not None:
        provenance["added_catalog"] = {
            "name": added_catalog_name,
            "structures_sha256": AddedCatalogRepository(app_settings.data_dir).summary(added_catalog_name)[
                "structures_sha256"
            ],
            "joined": len(added_rows),
        }
    if everything:
        provenance[EVERYTHING_KEY] = True
    for label, path, _ in pair_files:
        if label in left_out_by_label:
            continue
        provenance[f"{label.lower()}_pairs"] = {
            "spectra": pair_spectra[label],
            "file_sha256": file_sha256(app_settings.data_dir / path),
        }
    if supplements:
        provenance["supplements"] = {
            library: {
                "spectra": pair_spectra[library],
                "file_sha256": file_sha256(supplement_path(app_settings.data_dir, library)),
                **left_out_by_label[library],
            }
            for library in supplements
        }
    directory = TwoTowerRepository(app_settings.data_dir).save(
        name, network, training_config, measurements, initialize_from_encoder, provenance
    )
    save_exposure(directory, exposure)
    if trainer.sampled_spectra is not None:
        sampled = trainer.sampled_spectra
        sampled_structures = np.unique(structure_codes[sampled])
        sampled_sources, exposures = np.unique(sources[sampled], return_counts=True)
        families = {structure_features(s)[0] for s in database[SMILES].iloc[database_rows[sampled_structures]]} - {
            None
        }
        matched_groups = set(zip(structure_codes[sampled], sources[sampled], conditions[sampled], strict=True))
        store_json(
            directory / "scan-sampling.json",
            {
                "draws": len(sampled),
                "distinct_structures": len(sampled_structures),
                "distinct_families": len(families),
                "distinct_scans": len(np.unique(sampled)),
                "distinct_structure_source_conditions": len(matched_groups),
                "by_source": dict(zip(sampled_sources.tolist(), exposures.tolist(), strict=True)),
            },
        )
    for measurement in measurements:
        typer.echo(f"  {measurement_text(measurement)}")
    if everything:
        # or those of --keep-step: the step its held-out twin kept (review B2).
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
    # The step the trainer kept, by its own rule (the mean of the two groups, review C4), beside its runner-up.
    typer.echo(
        f"Saved {directory}: "
        + ("nothing measured, the last weights" if trainer.kept is None else trainer.kept.text(CHOSEN_BY))
        + f", in {_seconds(started)}"
    )


def measurement_text(measurement: TowerMeasurement) -> str:
    """One measurement as a line: each reading with its standard error, "not measured" with nothing set aside.

    Example: "step 3000: training loss 0.1341, tuning reciprocal rank 0.5764 ± 0.0041 (public 0.5063 ± 0.0070,
    organizer 0.6972 ± 0.0048), first 0.4360"."""
    text = f"step {measurement.step}: training loss {measurement.training_loss:.4f}, tuning reciprocal rank "
    if measurement.tuning_reciprocal_rank is None:
        return text + "not measured (nothing set aside)"
    text += _with_error(measurement.tuning_reciprocal_rank, measurement.tuning_standard_error)
    if measurement.tuning_reciprocal_rank_public is not None:
        public = _with_error(measurement.tuning_reciprocal_rank_public, measurement.tuning_standard_error_public)
        organizer = _with_error(
            measurement.tuning_reciprocal_rank_organizer, measurement.tuning_standard_error_organizer
        )
        text += f" (public {public}, organizer {organizer})"
    return text + f", first {measurement.tuning_first:.4f}"


def _with_error(value: float, standard_error: float | None) -> str:
    return f"{value:.4f}" if standard_error is None else f"{value:.4f} ± {standard_error:.4f}"


def check_tuning_draw(seed: int, tuning_seed: int | None, everything: bool, own_tuning_structures: bool) -> None:
    """Refuse a training whose tuning structures are not the exam's by accident (review B10): the trainer draws them by
    --seed unless --tuning-seed is given, and the exam's are drawn by seed 0. Example: --seed 1 alone trains on 5,292
    of the exam's 5,392 tuning structures. --tuning-seed 0 keeps the exam's; --own-tuning-structures says the caller
    means the other draw; --everything sets nothing aside."""
    exam_seed = TuningExamConfig().tuning_seed
    if everything or tuning_seed is not None or seed == exam_seed or own_tuning_structures:
        return
    raise typer.BadParameter(
        f"--seed {seed} without --tuning-seed sets aside other tuning structures than the exam's (drawn by seed "
        f"{exam_seed}) and trains on most of the exam's: give --tuning-seed {exam_seed}, or --own-tuning-structures "
        "if that is meant"
    )


def _supplement_pairs(
    app_settings: AppSettings,
    path: Path,
    name: str,
    network_config: TwoTowerConfig,
    connectivity_keyer: ConnectivityKeyer,
    held_out: dict[str, pd.DataFrame],
    readable_rows: np.ndarray | None = None,
) -> tuple[PeakArrays, np.ndarray, pd.DataFrame, int]:
    """A supplement's spectra of the towers' adducts as pairs, without those of a held-out structure or its
    tautomer: their arrays, each one's structure key, the supplement's structure table, and its number of rows.
    MassBank's and MassSpecGym's held-out structures are found here by their keys; a public library's rows come
    chosen already (`readable_rows`, from `trainable_supplement_rows`)."""
    supplement = CompetitionDataRepository(app_settings.data_dir, training_file=path)
    spectra = supplement.read_training_structures()
    table = structure_table(spectra)
    if readable_rows is not None:
        rows = readable_rows
    else:
        excluded: set[str] = set()
        for reason, structures in held_out.items():
            found = held_out_keys(connectivity_keyer, table, structures)
            typer.echo(f"{name}: {len(found)} structures left out as {reason} structures or their tautomers")
            excluded |= found
        kept = set(table[STRUCTURE_KEY]) - excluded
        rows = np.flatnonzero(spectra[STRUCTURE_KEY].isin(kept).to_numpy())
    arrays = training_peak_arrays(supplement.iter_training_peak_batches(), network_config, rows)
    if network_config.spectrum_legs:
        arrays = _with_conditions(supplement, arrays)
    return arrays, spectra[STRUCTURE_KEY].to_numpy()[arrays.rows], table, len(spectra)


def _with_conditions(repository: CompetitionDataRepository, arrays: PeakArrays) -> PeakArrays:
    """`arrays` with each spectrum's condition features, read from its file; unknown where the file has none."""
    acquisition = repository.read_training_acquisition(ACQUISITION_COLUMNS).iloc[arrays.rows]
    conditions = condition_matrix(
        acquisition[COLLISION_ENERGIES].tolist(),
        acquisition[ENERGY_UNIT].tolist(),
        acquisition[INSTRUMENT].tolist(),
    )
    return arrays.model_copy(update={"conditions": conditions})


@app.command("added-catalog")
def build_added_catalog(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The catalog's name: the directory it is saved in.")],
    pubchem_per_mass: Annotated[
        int, typer.Option(min=0, help="PubChem structures drawn around each structure of P2's library; 0: none.")
    ] = 3,
    lotus: Annotated[bool, typer.Option(help="LOTUS/ISDB's structures.")] = True,
    massbank: Annotated[bool, typer.Option(help="MassBank's structures.")] = True,
    coconut: Annotated[bool, typer.Option(help="The refreshed COCONUT's structures.")] = True,
    coconut_release: Annotated[
        Path, typer.Option(help="The refreshed COCONUT's data folder, under the data directory.")
    ] = COCONUT_RELEASE,
    seed: Annotated[int, typer.Option(min=0, help="PubChem's draws.")] = 0,
    source: Annotated[str, typer.Option(help="The source whose structures are validation molecules.")] = (
        DEFAULT_HELD_OUT_SOURCE
    ),
) -> None:
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    connectivity_keyer = ConnectivityKeyer()
    repository = CompetitionDataRepository(app_settings.data_dir)
    training_structures = repository.read_training_structures()
    training_table = structure_table(training_structures)
    without_validation = NoveltySplitter(connectivity_keyer, source).split(
        training_structures, training_table, [NoveltyProtocol.P2]
    )[NoveltyProtocol.P2]
    tuning_keys = TuningExamSplitter(connectivity_keyer, TuningExamConfig()).tuning_structure_keys(
        training_structures, repository.read_training_adducts(), without_validation.library_rows
    )
    held_out = held_out_structures(without_validation, training_table, set(tuning_keys))
    library_keys = set(training_structures[STRUCTURE_KEY].iloc[without_validation.library_rows])
    library_masses = training_table[training_table[STRUCTURE_KEY].isin(library_keys)][EXACT_MASS].to_numpy()
    catalogs = {}
    if coconut:
        catalogs["coconut-2026-11"] = StructureDatabaseRepository(app_settings.data_dir / coconut_release).load()
    if massbank:
        catalogs["massbank"] = structure_table(
            PredictionReferenceRepository(
                app_settings.data_dir, MASSBANK_FILE
            ).supplement.read_training_structures()
        )
    if lotus:
        catalogs["lotus"] = LotusReferenceRepository(app_settings.data_dir).structure_rows()
    if pubchem_per_mass:
        catalogs["pubchem"] = PubchemStructureRepository(app_settings.data_dir).sample_around(
            library_masses, pubchem_per_mass, TowerTrainingConfig().mass_tolerance_ppm, seed
        )
    typer.echo(f"Read {', '.join(f'{key} {len(table)}' for key, table in catalogs.items())} in {_seconds(started)}")
    known_keys = set(training_table[STRUCTURE_KEY]) | set(
        StructureDatabaseRepository(app_settings.data_dir).load()[STRUCTURE_KEY]
    )
    structures, counts = added_catalog(connectivity_keyer, catalogs, known_keys, held_out)
    directory = AddedCatalogRepository(app_settings.data_dir).save(
        name,
        structures,
        {
            "pubchem_per_mass": pubchem_per_mass,
            "seed": seed,
            "coconut_release": str(coconut_release) if coconut else None,
            "validation_structures": len(held_out["validation"]),
            "tuning_structures": len(held_out["tuning"]),
            "counts": counts,
        },
    )
    for catalog, numbers in counts.items():
        typer.echo(f"  {catalog}: " + ", ".join(f"{reason} {number}" for reason, number in numbers.items()))
    typer.echo(f"Saved {directory}: {len(structures)} structures, in {_seconds(started)}")


def _seconds(started: float) -> str:
    return f"{time.perf_counter() - started:.0f} s"


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
