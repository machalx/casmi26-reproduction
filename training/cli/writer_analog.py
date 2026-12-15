"""CASMI writer analog."""

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import typer

from cli.decoder import (
    HOLD_OUT_PROCESSES,
    default_device,
    described,
    phase_b_inputs,
    prior_writer_state,
    simulated_pairs,
)
from cli.writer_sweep import (
    ALL,
    CALIBRATION_ARRAYS,
    EVERYTHING_STORE,
    EXAMPLES,
    LEAKS_FILE,
    PER_SOURCE,
    PRIOR,
    STORE,
    base_config,
    chemistry_domain_codes,
    ions_of,
    masses_of,
)
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_table import structure_table
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter

RESUME_EXIT_CODE = 75
from src.common.log import configure_logging
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.common.settings import AppSettings
from src.decoder.analog_bank import (
    BankAnalogRetriever,
    CollapseMode,
    build_analog_bank,
    compute_connectivity_keys,
    corpus_connectivity_keys,
    parallel_structure_vectors,
)
from src.decoder.conditioning import ConditioningReader, CosineCalibration, frozen_reader
from src.decoder.datamodels import (
    AnalogStreamConfig,
    ConditioningConfig,
    DecoderMeasurement,
    DecoderTrainingConfig,
    MemoryStreamConfig,
    ReaderTrainingConfig,
    StructureDecoderConfig,
)
from src.decoder.held_curve import HeldRows, cell_readings, held_nats
from src.decoder.network import StructureDecoderNetwork
from src.decoder.reader_trainer import MEASURED_DOMAINS, GroupedDecoderTrainer, MeasuredPairs
from src.decoder.repository.analog_bank_repository import AnalogBankRepository
from src.decoder.repository.structure_corpus_repository import GROUPS as CORPUS_GROUPS_KEY
from src.decoder.repository.structure_corpus_repository import SMILES as CORPUS_SMILES
from src.decoder.repository.structure_corpus_repository import STRUCTURE_KEY as CORPUS_KEY
from src.decoder.repository.structure_corpus_repository import StructureCorpusRepository
from src.decoder.repository.structure_decoder_repository import (
    ANALOG_BANK_KEY,
    CONDITIONERS_KEY,
    StructureDecoderRepository,
)
from src.decoder.structure_tokens import BUDGET_ELEMENTS, StructureVocabulary
from src.decoder.sweep import FINGERPRINT_BITS, FINGERPRINT_WEIGHT
from src.evaluation.b_panel import Stage, panel_fold, panel_stage
from src.evaluation.datamodels import TuningExamConfig
from src.evaluation.decoder_panels import reading_rows
from src.evaluation.structure_corpus import NATURAL_PRODUCTS_GROUP
from src.evaluation.tuning_exam import TuningExamSplitter
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE, NoveltyProtocol, NoveltySplitter
from src.forward.repository.fragment_generator_repository import FragmentGeneratorRepository
from src.forward.repository.synthetic_record_repository import SyntheticRecordRepository
from src.joint.graph_vectors import GraphRepresenter, graph_of
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.scorer import RoundTripScorer
from src.spectra.peak_arrays import kept_peak_arrays, training_peak_arrays
from src.spectra.repository.competition_data_repository import (
    SMILES,
    SOURCE,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)

ENTRY = "EXP-writer-analog-rag"


def _encode_graph_vectors(
    graph_encoder,
    structure_smiles: Sequence[str],
    device: torch.device,
) -> np.ndarray:
    representer = GraphRepresenter(graph_encoder, device)
    graph_dim = 3 * graph_encoder.config.width
    vectors = np.zeros((len(structure_smiles), graph_dim), dtype=np.float16)
    graphs, valid_rows = [], []
    for idx, smiles in enumerate(structure_smiles):
        graph = graph_of(smiles)
        if graph is not None:
            graphs.append(graph)
            valid_rows.append(idx)
    if graphs:
        vectors[np.array(valid_rows, dtype=np.int64)] = representer.represent(graphs).astype(np.float16)
    return vectors


def _bank_known_connectivity_keys(bank) -> dict[str, str]:
    """Map exact SMILES stored in `bank` (Path 1 + optional Path 2) to their verified connectivity keys."""
    known = dict(zip(bank.structure_smiles.tolist(), bank.connectivity_keys.tolist(), strict=True))
    if bank.catalog_smiles is not None and bank.catalog_connectivity_keys is not None:
        known.update(zip(bank.catalog_smiles.tolist(), bank.catalog_connectivity_keys.tolist(), strict=True))
    return known


def _rows_to_held(
    *,
    arrays,
    training: pd.DataFrame,
    config: StructureDecoderConfig,
    keyer: ConnectivityKeyer,
    cells_fn,
    data_dir: Path | None = None,
) -> HeldRows:
    smiles_arr = training[SMILES].astype(str).to_numpy()
    keys_arr = training[STRUCTURE_KEY].astype(str).to_numpy()
    structure_keys, structure_of_spectrum = np.unique(keys_arr[arrays.rows], return_inverse=True)
    smiles_of = dict(zip(keys_arr[arrays.rows], smiles_arr[arrays.rows], strict=True))
    chosen_smiles = [smiles_of[str(key)] for key in structure_keys]
    descriptions = described(chosen_smiles)
    vocabulary = StructureVocabulary(config.vocabulary)
    tokens = np.zeros((len(chosen_smiles), config.max_tokens + 2), dtype=np.int16)
    heavy = np.zeros((len(chosen_smiles), len(BUDGET_ELEMENTS) + 1), dtype=np.int16)
    hydrogens = np.zeros(len(chosen_smiles), dtype=np.int16)
    readable = np.zeros(len(chosen_smiles), dtype=bool)
    for row, desc in enumerate(descriptions):
        if desc is not None and len(desc.tokens) <= config.max_tokens:
            numbers = vocabulary.numbers(desc)
            if 0 not in numbers:
                readable[row] = True
                tokens[row, : len(numbers)] = numbers
                heavy[row], hydrogens[row] = desc.heavy_atoms, desc.hydrogens
    adduct_strs = np.asarray(config.adducts, dtype=object)[arrays.adduct_codes]
    cells = cells_fn(structure_keys, data_dir, training)
    conns = np.array([keyer.key(s) or "" for s in chosen_smiles], dtype=str)
    rows = HeldRows(
        mzs=arrays.mzs,
        intensities=arrays.intensities,
        precursor_mzs=arrays.precursor_mzs,
        adduct_codes=arrays.adduct_codes,
        formula_ion_mzs=ions_of(
            masses_of([smiles_of[str(k)] for k in keys_arr[arrays.rows]]), adduct_strs.tolist()
        ),
        structure_of_spectrum=structure_of_spectrum,
        tokens=tokens,
        heavy_atoms=heavy,
        hydrogens=hydrogens,
        keys=structure_keys.astype(str),
        cells=cells,
        connectivity_keys=conns,
    )
    return rows.kept(np.flatnonzero(readable)) if not readable.all() else rows


def _concat_held(first: HeldRows, second: HeldRows) -> HeldRows:
    width = max(first.mzs.shape[1], second.mzs.shape[1])

    def pad(values: np.ndarray) -> np.ndarray:
        return np.pad(values, ((0, 0), (0, width - values.shape[1])))

    return HeldRows(
        mzs=np.concatenate([pad(first.mzs), pad(second.mzs)]),
        intensities=np.concatenate([pad(first.intensities), pad(second.intensities)]),
        precursor_mzs=np.concatenate([first.precursor_mzs, second.precursor_mzs]),
        adduct_codes=np.concatenate([first.adduct_codes, second.adduct_codes]),
        formula_ion_mzs=np.concatenate([first.formula_ion_mzs, second.formula_ion_mzs]),
        structure_of_spectrum=np.concatenate(
            [first.structure_of_spectrum, second.structure_of_spectrum + len(first.keys)]
        ),
        tokens=np.concatenate([first.tokens, second.tokens]),
        heavy_atoms=np.concatenate([first.heavy_atoms, second.heavy_atoms]),
        hydrogens=np.concatenate([first.hydrogens, second.hydrogens]),
        keys=np.concatenate([first.keys, second.keys]),
        cells=first.cells + second.cells,
        connectivity_keys=np.concatenate([first.connectivity_keys, second.connectivity_keys]),
    )


def _held_rows(
    app_settings: AppSettings,
    inputs,
    pairs: MeasuredPairs,
    network_config: StructureDecoderConfig,
    exposed: set[str],
    keyer: ConnectivityKeyer,
) -> HeldRows:
    """Build held tuning + 250 dev rows aligned with `writer_sweep` (plus connectivity keys for exclusion)."""
    tuning = sorted(set(inputs.tuning_keys) - exposed)
    rows = reading_rows(
        inputs.training_structures, inputs.adducts, inputs.library_rows, tuning, network_config.adducts, PER_SOURCE
    )
    place = pd.Series(np.arange(len(pairs.peak_arrays.rows)), index=pairs.peak_arrays.rows)
    rows = rows[np.isin(rows, pairs.peak_arrays.rows)]
    spectra = place.loc[rows].to_numpy()
    codes = inputs.structure_codes[spectra]
    readable = pairs.structures.tokens[codes, 0] != 0
    spectra, codes = spectra[readable], codes[readable]
    structures, structure_of_spectrum = np.unique(codes, return_inverse=True)
    arrays = pairs.peak_arrays
    struct_keys = np.asarray(inputs.structure_keys)[structures].astype(str)
    struct_conns = np.array([keyer.key(inputs.structure_smiles[int(s)]) or "" for s in structures], dtype=str)
    tuning_rows = HeldRows(
        mzs=arrays.mzs[spectra],
        intensities=arrays.intensities[spectra],
        precursor_mzs=arrays.precursor_mzs[spectra],
        adduct_codes=arrays.adduct_codes[spectra],
        formula_ion_mzs=pairs.formula_ion_mzs[spectra],
        structure_of_spectrum=structure_of_spectrum,
        tokens=pairs.structures.tokens[structures],
        heavy_atoms=pairs.structures.heavy_atoms[structures],
        hydrogens=pairs.structures.hydrogens[structures],
        keys=struct_keys,
        cells=tuple((MEASURED_DOMAINS[int(pairs.domains[int(s)])], ALL) for s in structures),
        connectivity_keys=struct_conns,
    )
    examples = _fast_held_rows(app_settings, network_config, exposed, keyer, only_examples=True)
    return _concat_held(tuning_rows, examples)


def _load_exposed(data_dir: Path) -> set[str]:
    path = data_dir / "decoder" / "sweeps" / "writer-sweep-s1" / LEAKS_FILE
    return set(json.loads(path.read_text())["left_out_of_the_curve"]) if path.is_file() else set()


def _load_calibration(data_dir: Path, run_name: str) -> CosineCalibration:
    path = data_dir / "decoder" / "sweeps" / run_name / CALIBRATION_ARRAYS
    if not path.is_file():
        raise typer.BadParameter(f"calibration arrays not found at {path}")
    with np.load(path) as arrays:
        return CosineCalibration(trained=arrays["trained"], held=arrays["held"])


def _fast_held_rows(
    app_settings: AppSettings,
    config: StructureDecoderConfig,
    exposed: set[str],
    keyer: ConnectivityKeyer,
    *,
    only_examples: bool = False,
) -> HeldRows:
    """Build held tuning + 250 dev rows in one peak scan without reading 2.1M training peaks or 6.7M corpus rows."""
    repository = CompetitionDataRepository(app_settings.data_dir)
    training = repository.read_training_structures()
    adducts = repository.read_training_adducts()
    smiles_arr = training[SMILES].astype(str).to_numpy()
    keys_arr = training[STRUCTURE_KEY].astype(str).to_numpy()
    dev_candidates = np.flatnonzero(
        (training[SOURCE].to_numpy() == DEFAULT_HELD_OUT_SOURCE) & np.isin(adducts, list(config.adducts))
    )
    dev_conn = {keys_arr[r]: keyer.key(smiles_arr[r]) for r in dev_candidates}
    dev_rows = np.array(
        [
            r
            for r in dev_candidates
            if dev_conn[keys_arr[r]]
            and panel_stage(panel_fold(dev_conn[keys_arr[r]])) == Stage.DEVELOPMENT
            and keys_arr[r] not in exposed
        ],
        dtype=np.int64,
    )
    if only_examples:
        arrays = training_peak_arrays(repository.iter_training_peak_batches(), config.peak_reading, dev_rows)
        return _rows_to_held(
            arrays=arrays,
            training=training,
            config=config,
            keyer=keyer,
            cells_fn=lambda k, *_: tuple((EXAMPLES,) for _ in k),
        )

    external_repo = StructureDatabaseRepository(app_settings.data_dir)
    external = external_repo.load() if external_repo.exists() else None
    protocols = [NoveltyProtocol.P2, NoveltyProtocol.P3] if external is not None else [NoveltyProtocol.P2]
    splits = NoveltySplitter(keyer, DEFAULT_HELD_OUT_SOURCE).split(
        training, structure_table(training), protocols, external
    )
    library_rows = np.sort(splits[NoveltyProtocol.P2].library_rows)
    all_tuning = set(
        TuningExamSplitter(keyer, TuningExamConfig()).tuning_structure_keys(training, adducts, library_rows)
    )
    tuning = sorted(all_tuning - exposed)
    tuning_rows = reading_rows(training, adducts, library_rows, tuning, config.adducts, PER_SOURCE)
    combined_indices = np.unique(np.concatenate([tuning_rows, dev_rows]))
    all_arrays = training_peak_arrays(
        repository.iter_training_peak_batches(), config.peak_reading, combined_indices
    )
    tuning_set = set(tuning_rows.tolist())
    is_tuning = np.array([int(r) in tuning_set for r in all_arrays.rows], dtype=bool)
    tuning_held = _rows_to_held(
        arrays=kept_peak_arrays(all_arrays, is_tuning),
        training=training,
        config=config,
        keyer=keyer,
        cells_fn=lambda k, d, tr: tuple(
            (MEASURED_DOMAINS[int(dom)], ALL) for dom in chemistry_domain_codes(d, tr, k)
        ),
        data_dir=app_settings.data_dir,
    )
    dev_set = set(dev_rows.tolist())
    is_dev = np.array([int(r) in dev_set for r in all_arrays.rows], dtype=bool)
    example_held = _rows_to_held(
        arrays=kept_peak_arrays(all_arrays, is_dev),
        training=training,
        config=config,
        keyer=keyer,
        cells_fn=lambda k, *_: tuple((EXAMPLES,) for _ in k),
    )
    return _concat_held(tuning_held, example_held)


def _np_catalog_inputs(
    *,
    corpora: StructureCorpusRepository,
    catalog_corpus: str,
    everything: bool,
    excluded_structure_keys: set[str],
    excluded_connectivity_keys: set[str],
    workers: int,
    known: dict[str, str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    if not everything and corpora.trained_on_everything(catalog_corpus):
        raise typer.BadParameter(
            f"catalog corpus {catalog_corpus!r} trained on everything; use a twin corpus or --everything"
        )
    table = pq.read_table(corpora.structures_path(catalog_corpus), columns=[CORPUS_KEY, CORPUS_SMILES, "group"])
    groups = table.column("group").to_pylist()
    keys = table.column(CORPUS_KEY).to_pylist()
    smiles = table.column(CORPUS_SMILES).to_pylist()
    np_keys, np_smiles = [], []
    for k, s, g in zip(keys, smiles, groups, strict=True):
        if g == NATURAL_PRODUCTS_GROUP and k not in excluded_structure_keys:
            np_keys.append(str(k))
            np_smiles.append(str(s))
    np_conns = compute_connectivity_keys(np_smiles, workers, known=known)
    kept_keys, kept_conns, kept_smiles = [], [], []
    for k, c, s in zip(np_keys, np_conns, np_smiles, strict=True):
        conn = c or k
        if conn in excluded_connectivity_keys:
            continue
        kept_keys.append(k)
        kept_conns.append(conn)
        kept_smiles.append(s)
    return kept_keys, kept_conns, kept_smiles


@app.command("build-bank")
def build_bank(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Output analog bank name under data/decoder/analog-banks/.")],
    encoder: Annotated[str, typer.Option(help="Frozen RTE encoder for spectrum embeddings.")] = "rte-1b-all",
    graph_network: Annotated[
        str | None, typer.Option(help="Optional fragment generator release providing GraphEncoderNetwork.")
    ] = "fg-r1-np",
    prior: Annotated[str, typer.Option(help="Decoder prior whose preprocessing and adducts are matched.")] = PRIOR,
    fingerprint_bits: Annotated[
        int, typer.Option(min=0, help="Morgan radius-2 bits per analog (0 to omit).")
    ] = 4096,
    fingerprint_radius: Annotated[int, typer.Option(min=1)] = 2,
    collapse_mode: Annotated[
        CollapseMode, typer.Option(help="Path 1 storage: full, adduct-mean, or conn-mean.")
    ] = "full",
    include_np_catalog: Annotated[
        bool, typer.Option(help="Also index unmeasured natural-product structures with RTE E_c (Path 2).")
    ] = True,
    catalog_corpus: Annotated[
        str | None, typer.Option(help="Structure corpus for Path 2 NP catalog (defaults to prior's corpus).")
    ] = None,
    everything: Annotated[
        bool, typer.Option(help="Include all training structures (for Kaggle refit; refused locally).")
    ] = False,
    device: Annotated[str | None, typer.Option(help="cuda or cpu.")] = None,
    workers: Annotated[
        int, typer.Option(min=1, help="Workers for connectivity/Morgan/formula computation.")
    ] = HOLD_OUT_PROCESSES,
) -> None:
    """Build a leak-free two-path analog retrieval bank (Path 1 measured + Path 2 NP catalog E_c)."""
    app_settings: AppSettings = ctx.obj
    data = app_settings.data_dir
    banks = AnalogBankRepository(data)
    if banks.exists(name):
        raise typer.BadParameter(f"analog bank {name!r} already exists at {banks.folder(name)}")
    encoders = RoundTripEncoderRepository(data)
    if not everything and encoders.trained_on_everything(encoder):
        raise typer.BadParameter(f"encoder {encoder!r} trained on everything; pass --everything or use a twin")
    chosen_device = torch.device(device) if device else default_device()
    decoders = StructureDecoderRepository(data)
    config = base_config(decoders)
    corpora = StructureCorpusRepository(data)
    base_corpus = decoders.prior(prior)["corpus"]
    started = time.perf_counter()
    inputs = phase_b_inputs(
        app_settings,
        config,
        everything,
        DEFAULT_HELD_OUT_SOURCE,
        started,
        draw_empty_spectra=False,
        with_questions=False,
    )
    # Keep only spectra belonging to drawable structures (excludes tuning structures, validation, and all tautomers).
    allowed_struct = np.zeros(len(inputs.structure_keys), dtype=bool)
    allowed_struct[inputs.pairs.drawable] = True
    kept_struct_indices = np.flatnonzero(allowed_struct)
    remap = np.full(len(inputs.structure_keys), -1, dtype=np.int32)
    remap[kept_struct_indices] = np.arange(len(kept_struct_indices), dtype=np.int32)
    keep_spec = allowed_struct[inputs.structure_codes]
    kept_arrays = kept_peak_arrays(inputs.pairs.peak_arrays, keep_spec)
    spec_struct = remap[inputs.structure_codes[keep_spec]]
    kept_keys = [str(inputs.structure_keys[int(i)]) for i in kept_struct_indices]
    kept_smiles = [str(inputs.structure_smiles[int(i)]) for i in kept_struct_indices]
    typer.echo(f"Computing connectivity keys for {len(kept_smiles)} Path 1 structures on {workers} workers...")
    kept_conns = compute_connectivity_keys(kept_smiles, workers)
    # Replace empty connectivity keys with structure key fallback so every row stays distinct.
    kept_conns = [c or k for c, k in zip(kept_conns, kept_keys, strict=True)]

    rte_reader = frozen_reader(data, "rte", encoder, chosen_device, local_scoring=not everything)
    graph_net = None
    graph_vectors = None
    if graph_network is not None:
        fg_repo = FragmentGeneratorRepository(data)
        if not everything and fg_repo.trained_on_everything(graph_network):
            raise typer.BadParameter(
                f"fragment generator {graph_network!r} trained on everything; pass --everything or use a twin"
            )
        graph_net = fg_repo.load(graph_network, chosen_device, local_scoring=not everything).graph_encoder
        graph_vectors = _encode_graph_vectors(graph_net, kept_smiles, chosen_device)

    cat_kw: dict = {}
    if include_np_catalog:
        resolved_cat_corpus = catalog_corpus or (f"{base_corpus}-everything" if everything else base_corpus)
        all_measured_keys = set(inputs.training_structures[STRUCTURE_KEY].astype(str)) | {
            str(k) for k in inputs.structure_keys
        }
        held_keys_set = set(inputs.held_out[STRUCTURE_KEY].astype(str)) if len(inputs.held_out) else set()
        excluded_smiles_for_conns = list(
            dict.fromkeys(
                list(inputs.structure_smiles)
                + (list(inputs.held_out[SMILES].astype(str)) if len(inputs.held_out) else [])
            )
        )
        known_conns = dict(zip(kept_smiles, kept_conns, strict=True))
        excluded_conns = set(kept_conns) | {
            c for c in compute_connectivity_keys(excluded_smiles_for_conns, workers, known=known_conns) if c
        }
        typer.echo(f"Loading Path 2 NP catalog from corpus {resolved_cat_corpus!r}...")
        cat_keys, cat_conns, cat_smiles = _np_catalog_inputs(
            corpora=corpora,
            catalog_corpus=resolved_cat_corpus,
            everything=everything,
            excluded_structure_keys=all_measured_keys | held_keys_set,
            excluded_connectivity_keys=excluded_conns,
            workers=workers,
            known=known_conns,
        )
        typer.echo(f"Encoding {len(cat_smiles)} Path 2 NP catalog E_c vectors with {encoder!r}...")
        rte_net = encoders.load(encoder, chosen_device, local_scoring=not everything).eval()
        scorer = RoundTripScorer(
            StructureFingerprinter(
                radius=rte_net.config.reader.fingerprint_radius,
                size=rte_net.config.reader.fingerprint_size,
                cache_size=0,
            ),
            rte_net,
            chosen_device,
        )
        cat_vectors = parallel_structure_vectors(scorer, cat_smiles, workers)
        cat_graph = _encode_graph_vectors(graph_net, cat_smiles, chosen_device) if graph_net is not None else None
        cat_kw = {
            "catalog_vectors": cat_vectors,
            "catalog_structure_keys": cat_keys,
            "catalog_connectivity_keys": cat_conns,
            "catalog_smiles": cat_smiles,
            "catalog_graph_vectors": cat_graph,
        }

    typer.echo(
        f"Building analog bank {name!r} (collapse={collapse_mode}): {len(kept_arrays.mzs)} Path 1 spectra, "
        f"{len(kept_keys)} Path 1 structures, {len(cat_kw.get('catalog_smiles', []))} Path 2 structures "
        f"on {chosen_device}"
    )
    bank = build_analog_bank(
        spectrum_mzs=kept_arrays.mzs,
        spectrum_intensities=kept_arrays.intensities,
        spectrum_precursor_mzs=kept_arrays.precursor_mzs,
        spectrum_adduct_codes=kept_arrays.adduct_codes,
        spectrum_structure=spec_struct,
        structure_keys=kept_keys,
        connectivity_keys=kept_conns,
        structure_smiles=kept_smiles,
        encoder=rte_reader,
        encoder_name=encoder,
        device=chosen_device,
        adducts=config.adducts,
        fingerprint_bits=fingerprint_bits,
        fingerprint_radius=fingerprint_radius,
        graph_vectors=graph_vectors,
        graph_name=graph_network,
        trained_on_everything=everything,
        collapse_mode=collapse_mode,
        workers=workers,
        **cat_kw,
    )
    saved_dir = banks.save(name, bank)
    typer.echo(f"Saved analog bank {name!r} to {saved_dir} in {time.perf_counter() - started:.0f} s")


@app.command()
def train(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Output decoder name under data/models/decoder/.")],
    bank_name: Annotated[str, typer.Option("--bank", help="Analog bank name under data/decoder/analog-banks/.")],
    prior: Annotated[str, typer.Option(help="Pretrained writer prior name.")] = PRIOR,
    store: Annotated[
        str | None, typer.Option(help="Simulated record store (defaults to wr1 / everything-wr1).")
    ] = None,
    top_k: Annotated[int, typer.Option(min=1, max=32)] = 4,
    catalog_top_k: Annotated[
        int | None,
        typer.Option(min=0, max=32, help="Path 2 NP catalog slots (defaults to 4 if bank has catalog, else 0)."),
    ] = None,
    fingerprint_bits: Annotated[int, typer.Option(min=0)] = 4096,
    use_graph: Annotated[bool, typer.Option(help="Include GraphEncoderNetwork vectors from the bank.")] = False,
    formula_deltas: Annotated[
        bool, typer.Option(help="Condition analogs on exact discrete ΔFormula instead of 0.1 Da mass delta.")
    ] = True,
    rte_tokens: Annotated[int, typer.Option(min=0, help="Optional RTE global summary tokens beside analogs.")] = 0,
    fp_network: Annotated[
        str | None,
        typer.Option(help="Frozen fingerprint network for fp conditioning stream (defaults to pt-fp-sep)."),
    ] = None,
    fp_tokens: Annotated[int, typer.Option(min=0, help="Optional fingerprint stream tokens beside analogs.")] = 0,
    conditioning_dropout: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="Dropout share on conditioning streams (`fp`/`rte`).")
    ] = 0.15,
    stream_mlp: Annotated[bool, typer.Option(help="Use 2-layer MLP per conditioning stream token.")] = False,
    stream_start_token: Annotated[
        bool, typer.Option(help="Add conditioning streams summary to the writer's start token (`gtok`).")
    ] = False,
    neutral_loss_flags: Annotated[
        bool, typer.Option(help="Flag neutral losses and mass defect under candidate formula ion (`nlf`).")
    ] = False,
    fingerprint_head: Annotated[
        bool, typer.Option(help="Train auxiliary 4096-bit fingerprint head on reader memory (`fph`).")
    ] = False,
    fingerprint_weight: Annotated[
        float, typer.Option(min=0.0, help="Auxiliary fingerprint head loss weight.")
    ] = FINGERPRINT_WEIGHT,
    frozen_writer_steps: Annotated[
        int, typer.Option(min=0, help="Keep pretrained writer frozen for this many warmup steps (`frz`).")
    ] = 0,
    balanced_measured: Annotated[
        bool, typer.Option(help="Draw measured pairs 1/3 each from NP / organizer / other-public (`mbal`).")
    ] = False,
    sim_encoder: Annotated[
        str | None,
        typer.Option(help="Frozen RTE encoder for simulated queries (e.g. rtr-s1b-sim, empty disables)."),
    ] = "rtr-s1b-sim",
    analog_calibrate: Annotated[
        bool, typer.Option(help="Calibrate measured analog query vectors to held-out cosine distribution.")
    ] = True,
    calibration_run: Annotated[
        str, typer.Option(help="Sweep run holding calibration.npz (data/decoder/sweeps/RUN/calibration.npz).")
    ] = "writer-sweep-s1",
    steps: Annotated[int, typer.Option(min=2)] = 120_000,
    warmup_steps: Annotated[int, typer.Option(min=1)] = 2_000,
    stop_after: Annotated[
        int | None, typer.Option(min=2, help="Optional early rung cutoff along the `steps` schedule.")
    ] = None,
    batch_size: Annotated[int, typer.Option(min=4)] = 512,
    learning_rate: Annotated[float, typer.Option(min=1e-7)] = 2e-4,
    structure_share: Annotated[float, typer.Option(min=0.0, max=0.99)] = 0.125,
    simulated_share: Annotated[float, typer.Option(min=0.0, max=0.99)] = 0.5,
    measured_final_steps: Annotated[int, typer.Option(min=0)] = 2_000,
    analog_dropout: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.15,
    analog_slot_dropout: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.10,
    min_similarity: Annotated[float, typer.Option()] = 0.0,
    catalog_min_similarity: Annotated[float, typer.Option()] = 0.0,
    simulated_natural_share: Annotated[float | None, typer.Option("--np-share")] = None,
    evaluate_every: Annotated[int, typer.Option(min=1)] = 2_500,
    checkpoint_minutes: Annotated[float, typer.Option(min=0.1)] = 20.0,
    stop_after_minutes: Annotated[float | None, typer.Option(min=0.1)] = None,
    resume: Annotated[bool, typer.Option(help="Resume from checkpoint if present.")] = False,
    everything: Annotated[bool, typer.Option(help="Refit on everything (Kaggle only).")] = False,
    device: Annotated[str | None, typer.Option(help="cuda or cpu.")] = None,
    workers: Annotated[int, typer.Option(min=1)] = HOLD_OUT_PROCESSES,
) -> None:
    app_settings: AppSettings = ctx.obj
    data = app_settings.data_dir
    chosen_device = torch.device(device) if device else default_device()
    decoders = StructureDecoderRepository(data)
    if decoders.exists(name) and not resume:
        raise typer.BadParameter(f"decoder {name!r} already exists; choose another name or pass --resume")
    banks = AnalogBankRepository(data)
    bank = banks.load(bank_name)
    bank_everything = bool(bank.manifest.get("trained_on_everything"))
    if everything != bank_everything:
        raise typer.BadParameter(
            f"analog bank {bank_name!r} trained_on_everything={bank_everything} != {everything}"
        )
    encoder_name = bank.manifest["encoder_network"]
    rte_repo = RoundTripEncoderRepository(data)
    if not everything and rte_repo.trained_on_everything(encoder_name):
        raise typer.BadParameter(f"encoder {encoder_name!r} trained on everything")

    resolved_sim_encoder = sim_encoder or None
    if resolved_sim_encoder is not None and not rte_repo.exists(resolved_sim_encoder):
        raise typer.BadParameter(f"simulated analog encoder {resolved_sim_encoder!r} not found")
    if resolved_sim_encoder is not None and not everything and rte_repo.trained_on_everything(resolved_sim_encoder):
        raise typer.BadParameter(f"simulated encoder {resolved_sim_encoder!r} trained on everything")

    resolved_cat_k = (4 if bank.catalog_vectors is not None else 0) if catalog_top_k is None else catalog_top_k
    graph_dim = int(bank.manifest["graph_dim"]) if use_graph else 0
    if use_graph and graph_dim <= 0:
        raise typer.BadParameter(f"analog bank {bank_name!r} has no graph_vectors; rebuild with --graph-network")

    calibration = _load_calibration(data, calibration_run) if (analog_calibrate or rte_tokens > 0) else None
    store_name = store or (EVERYTHING_STORE if everything else STORE)
    base = base_config(decoders)
    resolved_fp_network = (
        (fp_network or ("pt-fp-sep-all" if everything else "pt-fp-sep")) if fp_tokens > 0 else None
    )
    streams = tuple(
        stream
        for stream in (
            MemoryStreamConfig(name="fp", tokens=fp_tokens, features=FINGERPRINT_BITS) if fp_tokens > 0 else None,
            MemoryStreamConfig(name="rte", tokens=rte_tokens, features=256) if rte_tokens > 0 else None,
        )
        if stream is not None
    )
    if stream_start_token and not streams:
        raise typer.BadParameter("--stream-start-token requires --fp-tokens > 0 or --rte-tokens > 0")
    analog_cfg = AnalogStreamConfig(
        top_k=top_k,
        catalog_top_k=resolved_cat_k,
        fingerprint_bits=fingerprint_bits,
        fingerprint_radius=int(bank.manifest["fingerprint_radius"]),
        graph_dim=graph_dim,
        min_similarity=min_similarity,
        catalog_min_similarity=catalog_min_similarity,
        formula_deltas=formula_deltas,
    )
    fph_bits = FINGERPRINT_BITS if fingerprint_head else 0
    network_config = base.model_copy(
        update={
            "streams": streams,
            "analog_stream": analog_cfg,
            "stream_mlp": True if stream_mlp else None,
            "stream_start_token": True if stream_start_token else None,
            "neutral_loss_flags": neutral_loss_flags,
            "fingerprint_bits": fph_bits,
        }
    )
    conditioning_list = [
        *(
            [ConditioningConfig(stream="fp", dropout=conditioning_dropout, measured="read")]
            if fp_tokens > 0
            else []
        ),
        *(
            [
                ConditioningConfig(
                    stream="rte", dropout=conditioning_dropout, measured="calibrated" if calibration else "read"
                )
            ]
            if rte_tokens > 0
            else []
        ),
    ]
    conditioning = tuple(conditioning_list) or None
    train_config = ReaderTrainingConfig(
        steps=steps,
        stop_after=stop_after,
        batch_size=batch_size,
        structure_share=structure_share,
        simulated_share=simulated_share,
        measured_final_steps=min(measured_final_steps, steps),
        learning_rate=learning_rate,
        warmup_steps=min(warmup_steps, steps // 2),
        evaluate_every=evaluate_every,
        snapshot_every=10**9,
        checkpoint_minutes=checkpoint_minutes,
        cross_attention_zero_start=True,
        frozen_writer_steps=frozen_writer_steps,
        fingerprint_weight=fingerprint_weight,
        measured_domain_shares=(1 / 3, 1 / 3, 1 / 3) if balanced_measured else None,
        simulated_natural_share=simulated_natural_share,
        conditioning=conditioning,
        analog_dropout=analog_dropout,
        analog_slot_dropout=analog_slot_dropout,
        analog_min_similarity=min_similarity,
        analog_calibrate=analog_calibrate,
    )

    corpora = StructureCorpusRepository(data)
    corpus_name = decoders.prior(prior)["corpus"]
    started = time.perf_counter()
    inputs = phase_b_inputs(
        app_settings,
        network_config,
        everything,
        DEFAULT_HELD_OUT_SOURCE,
        started,
        corpora,
        corpus_name,
        fingerprint_bits=fph_bits,
        draw_empty_spectra=True,
        with_questions=False,
    )
    arrays = inputs.pairs.peak_arrays
    adducts = np.asarray(network_config.adducts, dtype=object)[arrays.adduct_codes]
    masses = masses_of(list(inputs.structure_smiles))
    bank_known = _bank_known_connectivity_keys(bank)
    keyer = ConnectivityKeyer()
    struct_conns = tuple(compute_connectivity_keys(inputs.structure_smiles, workers, known=bank_known))
    structure_vectors = None
    if analog_calibrate or rte_tokens > 0:
        typer.echo(f"Computing E_c structure vectors for {len(inputs.structure_smiles)} measured structures...")
        rte_net = rte_repo.load(encoder_name, chosen_device, local_scoring=not everything).eval()
        scorer = RoundTripScorer(
            StructureFingerprinter(
                radius=rte_net.config.reader.fingerprint_radius,
                size=rte_net.config.reader.fingerprint_size,
                cache_size=0,
            ),
            rte_net,
            chosen_device,
        )
        structure_vectors = {
            "rte": parallel_structure_vectors(scorer, inputs.structure_smiles, workers).astype(np.float32)
        }

    pairs = inputs.pairs.model_copy(
        update={
            "domains": chemistry_domain_codes(data, inputs.training_structures, inputs.structure_keys),
            "formula_ion_mzs": ions_of(masses[inputs.structure_codes], adducts.tolist()),
            "connectivity_keys": struct_conns,
            "structure_keys": tuple(str(k) for k in inputs.structure_keys),
            "structure_vectors": structure_vectors,
        }
    )
    corpus_keys = corpora.keys(corpus_name).astype(str)
    simulated, sim_counts = simulated_pairs(
        SyntheticRecordRepository(data).store(store_name, local_scoring=not everything),
        "held",
        corpus_keys,
        inputs.corpus.groups,
        corpora.summary(corpus_name)[CORPUS_GROUPS_KEY],
        set(inputs.training_structures[STRUCTURE_KEY].astype(str)) | {str(k) for k in inputs.structure_keys},
        inputs.held_out,
        network_config,
        processes=workers,
    )
    typer.echo(f"Loaded simulated pairs from {store_name}: {sim_counts}")
    corpus_conns = corpus_connectivity_keys(
        corpora.directory / corpus_name,
        corpus_keys,
        lambda: corpora.smiles(corpus_name),
        workers=workers,
        known=bank_known,
    )

    rte_reader = frozen_reader(data, "rte", encoder_name, chosen_device, local_scoring=not everything)
    if calibration is not None:
        rte_reader = rte_reader.model_copy(update={"calibration": calibration})
    sim_reader = (
        frozen_reader(data, "rte", resolved_sim_encoder, chosen_device, local_scoring=not everything)
        if resolved_sim_encoder is not None
        else None
    )
    conditioners: dict[str, ConditioningReader] = {}
    conditioner_names: dict[str, str] = {}
    if rte_tokens > 0:
        conditioners["rte"] = rte_reader
        conditioner_names["rte"] = encoder_name
    if fp_tokens > 0 and resolved_fp_network is not None:
        conditioners["fp"] = frozen_reader(
            data, "fp", resolved_fp_network, chosen_device, local_scoring=not everything
        )
        conditioner_names["fp"] = resolved_fp_network
    active_conditioners = conditioners or None
    retriever = BankAnalogRetriever(bank, rte_reader, analog_cfg, chosen_device, network_config.adducts)
    held = (
        None if everything else _held_rows(app_settings, inputs, pairs, network_config, _load_exposed(data), keyer)
    )

    prior_net = decoders.load(prior, torch.device("cpu"))
    network = StructureDecoderNetwork(network_config)
    network.load_state_dict(prior_writer_state(prior_net), strict=False)
    checkpoints = TrainingCheckpointRepository(decoders.checkpoint_directory(name))
    identity = {
        "network": network_config.model_dump(mode="json"),
        "inputs": {
            "prior": prior,
            "store": store_name,
            "bank": bank_name,
            "fp": resolved_fp_network,
            "sim_encoder": resolved_sim_encoder,
            "entry": ENTRY,
        },
    }
    trainer = GroupedDecoderTrainer(train_config, chosen_device, checkpoints, identity)

    def keep(current: StructureDecoderNetwork, measurements: list[DecoderMeasurement]) -> None:
        step = measurements[-1].step
        if held is not None:
            with_peaks, alone = held_nats(current, held, chosen_device, active_conditioners, retriever)
            cells = cell_readings(with_peaks, alone, held)
            typer.echo(
                f"step {step} held nats: "
                + ", ".join(f"{c} {v['with_peaks']:.3f} (worth {v['worth']:.3f})" for c, v in cells.items())
            )

    trained_net, measurements = trainer.train(
        network,
        pairs,
        inputs.corpus,
        keep=keep,
        simulated=simulated,
        resume=resume and checkpoints.exists(),
        stop_after_minutes=stop_after_minutes,
        conditioners=active_conditioners,
        analog_retriever=retriever,
        corpus_connectivity_keys=corpus_conns,
        corpus_structure_keys=corpus_keys,
        sim_analog_encoder=sim_reader,
        analog_calibration=calibration if analog_calibrate else None,
    )
    if trainer.stopped:
        typer.echo(f"Paused at checkpoint for {name!r}; exiting with {RESUME_EXIT_CODE} to resume")
        raise typer.Exit(RESUME_EXIT_CODE)

    schedule = DecoderTrainingConfig(
        steps=train_config.steps,
        batch_size=train_config.batch_size,
        structure_only_share=train_config.structure_share,
        hidden_share=train_config.hidden_share,
        peak_dropout=train_config.peak_dropout,
        learning_rate=train_config.learning_rate,
        warmup_steps=train_config.warmup_steps,
        evaluate_every=train_config.evaluate_every,
        seed=train_config.seed,
    )
    reader_meta = {
        "prior": prior,
        "corpus": corpus_name,
        "config": train_config.model_dump(mode="json"),
        "simulated": {"store": store_name, "table": "held"},
        CONDITIONERS_KEY: conditioner_names,
        ANALOG_BANK_KEY: bank_name,
        "sim_analog_encoder": resolved_sim_encoder,
        "calibration_run": calibration_run if analog_calibrate else None,
        "entry": ENTRY,
    }
    decoders.save(name, trained_net, schedule, measurements, everything, reader=reader_meta)
    typer.echo(f"Saved trained analog-RAG decoder {name!r}. Run `uv run decoder connections {name}` next.")


@app.callback()
def writer_analog(ctx: typer.Context) -> None:
    configure_logging()
    ctx.obj = AppSettings()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
