"""CASMI writer nondirect."""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import shutil
import sys
import time
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
import torch
import typer

from cli.decoder import (
    HOLD_OUT_PROCESSES,
    _corpus_connections,
    _seconds,
    default_device,
    phase_b_inputs,
    simulated_pairs,
)
from cli.writer_analog import _concat_held, _rows_to_held
from cli.writer_sweep import (
    ALL,
    CALIBRATION_ARRAYS,
    CALIBRATION_FILE,
    CALIBRATION_SAMPLE,
    CALIBRATION_SEED,
    EXAMPLES,
    LEAKS_FILE,
    PER_SOURCE,
    SWEEPS_DIR,
    chemistry_domain_codes,
    ions_of,
    masses_of,
    memory_peak_gb,
)
from src.candidates.structure_table import structure_table
from src.chem.adduct import STANDARD_IONS
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.mass import exact_mass
from src.common.content_hash import file_sha256

RESUME_EXIT_CODE = 75
from src.common.log import configure_logging
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.common.settings import AppSettings
from src.decoder.analog_bank import _rte_inputs_worker
from src.decoder.conditioning import CosineCalibration, frozen_reader
from src.decoder.datamodels import (
    ConditioningConfig,
    DecoderMeasurement,
    DecoderTrainingConfig,
    ReaderTrainingConfig,
    StructureDecoderConfig,
)
from src.decoder.held_curve import HeldRows, cell_readings, held_nats
from src.decoder.network import StructureDecoderNetwork
from src.decoder.reader_trainer import MEASURED_DOMAINS, GroupedDecoderTrainer, MeasuredPairs
from src.decoder.repository.structure_corpus_repository import GROUPS as CORPUS_GROUPS_KEY
from src.decoder.repository.structure_corpus_repository import StructureCorpusRepository
from src.decoder.repository.structure_decoder_repository import CONDITIONERS_KEY, StructureDecoderRepository
from src.evaluation.added_catalog import held_out_keys
from src.evaluation.b_panel import Stage, panel_fold, panel_stage
from src.evaluation.datamodels import TuningExamConfig
from src.evaluation.decoder_panels import reading_rows
from src.evaluation.public_references import (
    known_supplement_keys,
    supplement_names,
    supplement_path,
    trainable_supplement_rows,
)
from src.evaluation.tuning_exam import TuningExamSplitter
from src.evaluation.validation_split import (
    DEFAULT_HELD_OUT_SOURCE,
    NoveltyProtocol,
    NoveltySplitter,
    structures_keyed_as,
)
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.fingerprint.trainer import structures_of_roles
from src.forward.repository.synthetic_record_repository import SyntheticRecordRepository
from src.round_trip_encoder.formula_counts import FORMULA_COLUMNS
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.repository.training_rows_repository import TrainingRowsRepository
from src.round_trip_encoder.scorer import STRUCTURES_AT_A_TIME, RoundTripScorer
from src.round_trip_encoder.training_overlap import ReadTrueStructure, met_structures
from src.spectra.peak_arrays import training_peak_arrays
from src.spectra.repository.competition_data_repository import (
    ADDUCT,
    SMILES,
    SOURCE,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)
from src.spectra.repository.natural_product_keys_repository import COCONUT, LOTUS, NaturalProductKeysRepository

app = typer.Typer(add_completion=False, no_args_is_help=True)

ENTRY = "EXP-writer-adduct10-rtrd2z"
DEFAULT_SWEEP = "writer-nondirect-rtrd2z"
DEFAULT_PARENT = "ws-fp4-rte4-cd30"
EVERYTHING_PARENT = "ws-fp4-rte4-cd30-everything"
DEFAULT_FP_NETWORK = "pt-fp-sep"
EVERYTHING_FP_NETWORK = "pt-fp-sep-all"
DEFAULT_RTE_NETWORK = "rtr-d2z"
EVERYTHING_RTE_NETWORK = "rtr-d2z-everything"
DEFAULT_STORE = "fg-all-adducts__test-nondirect-v1__wr1-nd8"
EVERYTHING_STORE = "fg-all-adducts-everything__test-nondirect-v1__wr1-nd8"
DEFAULT_SUPPLEMENTS = "enveda-zenodo"
DIRECT_ADDUCTS = frozenset(STANDARD_IONS)

# Balanced non-direct / Enveda-dehydration weights over GRIDS["test-nondirect-v1"].adducts:
# ('[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-')
DEFAULT_SIMULATED_ADDUCT_CHANCES: tuple[float, ...] = (0.16, 0.26, 0.16, 0.10, 0.04, 0.16, 0.08, 0.04)

# 34% direct anchor ([M+H]+ 0.23, [M-H]- 0.11) + 66% balanced non-direct over TEST_ADDUCTS:
# ('[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+',
#  '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-')
# Caps every measured pool at <= ~41x groups / ~18x scans over 10k steps while fg-all-adducts covers NP diversity.
DEFAULT_MEASURED_ADDUCT_SHARES: tuple[float, ...] = (0.23, 0.13, 0.16, 0.015, 0.15, 0.04, 0.11, 0.004, 0.121, 0.04)

CALIBRATION_MODES = ("nondirect-all-tuning", "nondirect-per2", "pooled-per2")


def _worker_count(requested: int) -> int:
    return max(1, min(requested, os.cpu_count() or 1))


def parse_weights(text: str | None, expected_len: int, option_name: str) -> tuple[float, ...] | None:
    """Parse a comma-separated positive float vector and check length and finiteness."""
    if text is None or not text.strip():
        return None
    try:
        values = tuple(float(part.strip()) for part in text.split(",") if part.strip())
    except ValueError as error:
        raise typer.BadParameter(f"invalid float list for {option_name}: {text!r}") from error
    if len(values) != expected_len:
        raise typer.BadParameter(
            f"{option_name} must have {expected_len} comma-separated weights, got {len(values)}"
        )
    if any((not math.isfinite(value) or value < 0.0) for value in values) or sum(values) <= 0.0:
        raise typer.BadParameter(f"{option_name} weights must be finite, non-negative, and sum > 0")
    return values


def resolve_training_assets(
    *,
    everything: bool,
    parent: str | None,
    store: str | None,
    fp_network: str | None,
    rte_network: str | None,
) -> dict[str, str]:
    """Resolve twin vs `--everything` decoder, record store, and conditioner names."""
    return {
        "parent": parent or (EVERYTHING_PARENT if everything else DEFAULT_PARENT),
        "store": store or (EVERYTHING_STORE if everything else DEFAULT_STORE),
        "fp": fp_network or (EVERYTHING_FP_NETWORK if everything else DEFAULT_FP_NETWORK),
        "rte": rte_network or (EVERYTHING_RTE_NETWORK if everything else DEFAULT_RTE_NETWORK),
    }


def warm_start_reset_stream(
    parent: StructureDecoderNetwork | dict[str, torch.Tensor],
    network_config: StructureDecoderConfig,
    *,
    reset_stream: str = "rte",
    seed: int = 0,
) -> StructureDecoderNetwork:
    """Copy `parent` weights strictly, then re-initialize only `network.streams[reset_stream]`."""
    if isinstance(parent, StructureDecoderNetwork) and network_config != parent.config:
        raise ValueError("warm-started non-direct writer config must match parent decoder config")
    if reset_stream not in {stream.name for stream in network_config.streams}:
        raise ValueError(f"parent decoder has no stream {reset_stream!r} to reset")
    state = parent.state_dict() if isinstance(parent, StructureDecoderNetwork) else parent
    network = StructureDecoderNetwork(network_config)
    network.load_state_dict(state, strict=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for module in network.streams[reset_stream].modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
    return network


def structure_vectors_f32(scorer: RoundTripScorer, smiles: Sequence[str], workers: int = 1) -> np.ndarray:
    """Compute RTE structure embeddings `E_c` in parallel (`float32`, NaN for unreadable SMILES)."""
    if not smiles:
        return np.zeros((0, scorer.network.config.embedding_size), dtype=np.float32)
    if workers <= 1 or len(smiles) < 2000 or scorer.network.config.fragment_input:
        return scorer.structure_vectors(list(smiles)).float().cpu().numpy().astype(np.float32)
    radius = scorer.structure_fingerprinter.radius
    size = scorer.structure_fingerprinter.size
    chunk_size = max(1, (len(smiles) + workers - 1) // workers)
    tasks = [(list(smiles[i : i + chunk_size]), radius, size) for i in range(0, len(smiles), chunk_size)]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_rte_inputs_worker, tasks)
    on_bits = [bits for part_bits, _ in parts for bits in part_bits]
    counts = [cnt for _, part_counts in parts for cnt in part_counts]
    vectors = torch.full(
        (len(smiles), scorer.network.config.embedding_size),
        float("nan"),
        dtype=torch.float32,
        device=scorer.device,
    )
    readable = [i for i, (b, c) in enumerate(zip(on_bits, counts, strict=True)) if b is not None and c is not None]
    with torch.no_grad():
        for start in range(0, len(readable), STRUCTURES_AT_A_TIME):
            chosen = readable[start : start + STRUCTURES_AT_A_TIME]
            lengths = torch.as_tensor([len(on_bits[i]) for i in chosen], device=scorer.device)
            non_empty = [on_bits[i] for i in chosen if len(on_bits[i]) > 0]
            flat = torch.as_tensor(
                np.concatenate(non_empty).astype(np.int64) if non_empty else np.empty(0, dtype=np.int64),
                device=scorer.device,
            )
            offsets = torch.zeros_like(lengths)
            offsets[1:] = lengths.cumsum(0)[:-1]
            formula = torch.as_tensor(
                np.stack([counts[i] for i in chosen]).reshape(-1, FORMULA_COLUMNS), device=scorer.device
            )
            vectors[torch.as_tensor(chosen, device=scorer.device)] = scorer.network.structure_side(
                flat, offsets, lengths, formula, None
            ).float()
    return vectors.cpu().numpy().astype(np.float32)


def filter_held_rows_by_adduct(rows: HeldRows, direct_codes: Collection[int], *, want_direct: bool) -> HeldRows:
    """Slice `HeldRows` cleanly by spectrum adduct class (`direct` vs `non-direct`), compacting structures."""
    code_set = sorted({int(code) for code in direct_codes})
    is_direct = np.isin(rows.adduct_codes, code_set)
    spec_mask = is_direct if want_direct else ~is_direct
    kept_specs = np.flatnonzero(spec_mask)
    if not len(kept_specs):
        return HeldRows(
            mzs=rows.mzs[:0],
            intensities=rows.intensities[:0],
            precursor_mzs=rows.precursor_mzs[:0],
            adduct_codes=rows.adduct_codes[:0],
            formula_ion_mzs=rows.formula_ion_mzs[:0],
            structure_of_spectrum=np.zeros(0, dtype=np.int64),
            tokens=rows.tokens[:0],
            heavy_atoms=rows.heavy_atoms[:0],
            hydrogens=rows.hydrogens[:0],
            keys=rows.keys[:0],
            cells=(),
            connectivity_keys=None if rows.connectivity_keys is None else rows.connectivity_keys[:0],
            conditions=None if rows.conditions is None else rows.conditions[:0],
        )
    keep_structs, inverse = np.unique(rows.structure_of_spectrum[kept_specs], return_inverse=True)
    return HeldRows(
        mzs=rows.mzs[kept_specs],
        intensities=rows.intensities[kept_specs],
        precursor_mzs=rows.precursor_mzs[kept_specs],
        adduct_codes=rows.adduct_codes[kept_specs],
        formula_ion_mzs=rows.formula_ion_mzs[kept_specs],
        structure_of_spectrum=inverse.astype(np.int64),
        tokens=rows.tokens[keep_structs],
        heavy_atoms=rows.heavy_atoms[keep_structs],
        hydrogens=rows.hydrogens[keep_structs],
        keys=rows.keys[keep_structs],
        cells=tuple(rows.cells[int(s)] for s in keep_structs),
        connectivity_keys=None if rows.connectivity_keys is None else rows.connectivity_keys[keep_structs],
        conditions=None if rows.conditions is None else rows.conditions[kept_specs],
    )


def training_action(
    decoders: StructureDecoderRepository,
    checkpoints: TrainingCheckpointRepository,
    name: str,
    target_steps: int,
    *,
    everything: bool,
    auto_resume: bool,
    resume: bool,
) -> Literal["skip", "resume", "fresh"]:
    """Decide whether a training invocation skips (already completed), resumes from checkpoint, or starts fresh."""
    if decoders.exists(name):
        saved_everything = decoders.trained_on_everything(name)
        if saved_everything != everything:
            raise typer.BadParameter(
                f"decoder {name!r} has trained_on_everything={saved_everything}, mismatch with everything={everything}"
            )
        recorded_step = max((measurement.step for measurement in decoders.measurements(name)), default=0)
        if recorded_step >= target_steps:
            if auto_resume or resume:
                return "skip"
            raise typer.BadParameter(
                f"decoder {name!r} already exists at step {recorded_step}; pass --auto-resume or choose another name"
            )
        if (auto_resume or resume) and checkpoints.exists():
            return "resume"
        raise typer.BadParameter(
            f"decoder {name!r} exists at incomplete step {recorded_step} < {target_steps} without checkpoint"
        )
    if checkpoints.exists():
        if auto_resume or resume:
            return "resume"
        raise typer.BadParameter(
            f"checkpoint already exists at {checkpoints.directory}; pass --resume or --auto-resume"
        )
    return "fresh"


def _quantiles_summary(values: np.ndarray) -> dict[str, float]:
    clean = np.asarray(values, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    if not len(clean):
        return {"count": 0.0}
    return {
        "count": float(len(clean)),
        "mean": float(clean.mean()),
        **{f"q{q:02d}": float(np.quantile(clean, q / 100.0)) for q in (10, 25, 50, 75, 90)},
    }


def fast_reading_rows(
    training_structures: pd.DataFrame,
    adducts: np.ndarray,
    library_rows: np.ndarray,
    tuning_keys: Collection[str],
    network_adducts: Collection[str],
    per_source: int = 12,
    seed: int = 0,
) -> np.ndarray:
    """Exact equivalent of `reading_rows` without $O(N \\times M)$ object-array `np.isin` scan."""
    tuning_set = set(tuning_keys)
    if not tuning_set:
        return np.zeros(0, dtype=np.int64)
    in_library = np.zeros(len(training_structures), dtype=bool)
    in_library[np.asarray(library_rows)] = True
    adduct_mask = pd.Series(adducts).isin(set(network_adducts)).to_numpy()
    key_mask = training_structures[STRUCTURE_KEY].astype(str).isin(tuning_set).to_numpy()
    subset = np.flatnonzero(in_library & adduct_mask & key_mask)
    if not len(subset):
        return np.zeros(0, dtype=np.int64)
    chosen_rel = reading_rows(
        training_structures.iloc[subset].reset_index(drop=True),
        adducts[subset],
        np.arange(len(subset), dtype=np.int64),
        tuning_set,
        network_adducts,
        per_source,
        seed,
    )
    return subset[chosen_rel]


def _seen_tuning_and_examples(
    *,
    data_dir: Path,
    training: pd.DataFrame,
    adducts: np.ndarray,
    library_rows: np.ndarray,
    table: pd.DataFrame,
    keyer: ConnectivityKeyer,
    tuning_keys: Collection[str],
    fp_networks: Sequence[str],
    rte_network: str,
) -> tuple[set[str], set[str], dict[str, dict]]:
    """Find tuning & 250 keys seen (by structure or connectivity key) by frozen conditioner networks."""
    smiles_of = dict(zip(training[STRUCTURE_KEY].astype(str), training[SMILES].astype(str), strict=False))
    examples = sorted(set(training.loc[training[SOURCE] == DEFAULT_HELD_OUT_SOURCE, STRUCTURE_KEY].astype(str)))
    sets = {
        "tuning": pd.DataFrame({"key": sorted(tuning_keys)}),
        "the-250": pd.DataFrame({"key": examples}),
    }
    for frame in sets.values():
        frame["smiles"] = [smiles_of.get(key, "") for key in frame.key]
        frame["connectivity"] = [keyer.key(s) if s else "" for s in frame.smiles]
    wanted = {conn for frame in sets.values() for conn in frame.connectivity if conn}
    masses = sorted({mass for frame in sets.values() for s in frame.smiles if s and (mass := exact_mass(s))})
    twins = structures_keyed_as(keyer, table, wanted, masses)
    twin_connectivity = {key: keyer.key(smiles_of[key]) for key in twins if key in smiles_of}

    fp_models = FingerprintModelRepository(data_dir)
    lib_adducts = adducts[library_rows]
    lib_keys = training[STRUCTURE_KEY].to_numpy()[library_rows].astype(str)
    trained_by_fp = {}
    for network in fp_networks:
        fp_adducts = fp_models.load(network, torch.device("cpu")).config.adducts
        fp_training = fp_models.training(network)
        if fp_training.leave_out_tuning_tautomers or fp_models.fold(network) is not None:
            raise typer.BadParameter(f"{network}: a fold network or one without tuning tautomers is not read here")
        rows_mask = np.isin(lib_adducts, list(fp_adducts))
        trained, _ = structures_of_roles(lib_keys[rows_mask], fp_training)
        trained_by_fp[network] = set(trained)

    catalogue = TrainingRowsRepository(data_dir).load_catalogue(
        RoundTripEncoderRepository(data_dir).description(rte_network)["rows_name"]
    )
    seen_tuning: set[str] = set()
    seen_examples: set[str] = set()
    counts: dict[str, dict] = {}
    for name, frame in sets.items():
        counts[name] = {"held": {"structures": len(frame)}}
        for network, trained in trained_by_fp.items():
            by_key = frame.key.isin(trained)
            seen_conn = {twin_connectivity[k] for k in trained & set(twin_connectivity)}
            by_conn = frame.connectivity.isin(seen_conn) & (frame.connectivity != "")
            counts[name][network] = {
                "by_key": int(by_key.sum()),
                "by_connectivity_key": int(by_conn.sum()),
                "either": int((by_key | by_conn).sum()),
            }
            seen = set(frame.key[by_key | by_conn])
            if name == "tuning":
                seen_tuning |= seen
            else:
                seen_examples |= seen
        truths = [
            ReadTrueStructure(molecule_id=str(i), inchikey14=key, connectivity_key=conn)
            for i, (key, conn) in enumerate(zip(frame.key, frame.connectivity, strict=True))
        ]
        met = [m for m in met_structures(catalogue, truths) if m.trained]
        met_keys = {m.inchikey14 for m in met if m.inchikey14}
        counts[name][rte_network] = {"by_key_or_conn": len(met_keys), "by_key": int(frame.key.isin(met_keys).sum())}
        if name == "tuning":
            seen_tuning |= met_keys
        else:
            seen_examples |= met_keys
    return seen_tuning, seen_examples, counts


def _load_calibration(data_dir: Path, run_name: str) -> CosineCalibration:
    path = data_dir / SWEEPS_DIR / run_name / CALIBRATION_ARRAYS
    if not path.is_file():
        raise typer.BadParameter(f"calibration arrays not found at {path}; run `writer_nondirect calibrate` first")
    with np.load(path) as arrays:
        return CosineCalibration(trained=arrays["trained"], held=arrays["held"])


def _load_exposed_for_curve(
    *,
    data_dir: Path,
    calibration_run: str,
    training: pd.DataFrame,
    adducts: np.ndarray,
    library_rows: np.ndarray,
    tuning_keys: Collection[str],
    fp_network: str,
    rte_network: str,
) -> set[str]:
    leaks_path = data_dir / SWEEPS_DIR / calibration_run / LEAKS_FILE
    if leaks_path.is_file():
        return set(json.loads(leaks_path.read_text(encoding="utf-8")).get("left_out_of_the_curve", ()))
    keyer = ConnectivityKeyer()
    seen_tuning, seen_examples, _ = _seen_tuning_and_examples(
        data_dir=data_dir,
        training=training,
        adducts=adducts,
        library_rows=library_rows,
        table=structure_table(training),
        keyer=keyer,
        tuning_keys=tuning_keys,
        fp_networks=("pt-fp", fp_network),
        rte_network=rte_network,
    )
    return seen_tuning | seen_examples


def _fast_example_rows(
    repository: CompetitionDataRepository,
    training: pd.DataFrame,
    adducts: np.ndarray,
    config: StructureDecoderConfig,
    exposed: set[str],
    keyer: ConnectivityKeyer,
) -> HeldRows | None:
    """Build dev-fold 250 `HeldRows` via `iter_training_spectra_by_row_group` without scanning `train.parquet`."""
    smiles_arr = training[SMILES].astype(str).to_numpy()
    keys_arr = training[STRUCTURE_KEY].astype(str).to_numpy()
    dev_candidates = np.flatnonzero(
        (training[SOURCE].to_numpy() == DEFAULT_HELD_OUT_SOURCE) & np.isin(adducts, list(config.adducts))
    )
    dev_conn = {keys_arr[r]: keyer.key(smiles_arr[r]) for r in dev_candidates}
    dev_rows = np.sort(
        np.array(
            [
                r
                for r in dev_candidates
                if dev_conn[keys_arr[r]]
                and panel_stage(panel_fold(dev_conn[keys_arr[r]])) == Stage.DEVELOPMENT
                and keys_arr[r] not in exposed
            ],
            dtype=np.int64,
        )
    )
    if not len(dev_rows):
        return None
    arrays = training_peak_arrays(
        repository.iter_training_spectra_by_row_group(dev_rows),
        config.peak_reading,
        np.arange(len(dev_rows), dtype=np.int64),
    )
    if not len(arrays.rows):
        return None
    arrays = arrays.model_copy(update={"rows": dev_rows[arrays.rows]})
    return _rows_to_held(
        arrays=arrays,
        training=training,
        config=config,
        keyer=keyer,
        cells_fn=lambda k, *_: tuple((EXAMPLES,) for _ in k),
    )


def _tuning_held_rows(
    app_settings: AppSettings,
    inputs,
    pairs: MeasuredPairs,
    network_config: StructureDecoderConfig,
    exposed: set[str],
    keyer: ConnectivityKeyer,
) -> HeldRows:
    """Build unexposed tuning + 250 dev `HeldRows` from already-loaded `phase_b_inputs` without extra train scans."""
    tuning = sorted(set(inputs.tuning_keys) - exposed)
    rows = fast_reading_rows(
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
    if pairs.domains is not None:
        cells = tuple((MEASURED_DOMAINS[int(pairs.domains[int(s)])], ALL) for s in structures)
    else:
        cells = tuple((ALL,) for _ in structures)
    formula_ions = (
        pairs.formula_ion_mzs[spectra]
        if pairs.formula_ion_mzs is not None
        else np.zeros(len(spectra), dtype=np.float64)
    )
    tuning_rows = HeldRows(
        mzs=arrays.mzs[spectra],
        intensities=arrays.intensities[spectra],
        precursor_mzs=arrays.precursor_mzs[spectra],
        adduct_codes=arrays.adduct_codes[spectra],
        formula_ion_mzs=formula_ions,
        structure_of_spectrum=structure_of_spectrum,
        tokens=pairs.structures.tokens[structures],
        heavy_atoms=pairs.structures.heavy_atoms[structures],
        hydrogens=pairs.structures.hydrogens[structures],
        keys=struct_keys,
        cells=cells,
        connectivity_keys=struct_conns,
    )
    examples = _fast_example_rows(
        CompetitionDataRepository(app_settings.data_dir),
        inputs.training_structures,
        inputs.adducts,
        network_config,
        exposed,
        keyer,
    )
    return _concat_held(tuning_rows, examples) if examples is not None else tuning_rows


@app.command()
def calibrate(
    ctx: typer.Context,
    sweep: Annotated[str, typer.Option(help="Sweep folder under data/decoder/sweeps/.")] = DEFAULT_SWEEP,
    rte_network: Annotated[str, typer.Option(help="Held-out RTE encoder to calibrate.")] = DEFAULT_RTE_NETWORK,
    fp_network: Annotated[
        str, typer.Option(help="Held-out FP network checked for tuning leaks.")
    ] = DEFAULT_FP_NETWORK,
    mode: Annotated[
        str, typer.Option(help=f"Active calibration arrays: {', '.join(CALIBRATION_MODES)}.")
    ] = "nondirect-all-tuning",
    supplements: Annotated[
        str | None, typer.Option(help="Supplements included in drawable adduct metadata summary.")
    ] = DEFAULT_SUPPLEMENTS,
    copy_to: Annotated[
        Path | None, typer.Option(help="Optional extra directory to copy calibration.npz/json and leaks.json into.")
    ] = None,
    device: Annotated[str | None, typer.Option(help="cuda or cpu.")] = None,
    workers: Annotated[int, typer.Option(min=1, help="Workers for RTE structure embedding.")] = HOLD_OUT_PROCESSES,
) -> None:
    """Compute leak report, drawable adduct counts, and stratified `rtr-d2z` `CosineCalibration`."""
    if mode not in CALIBRATION_MODES:
        raise typer.BadParameter(f"unsupported mode {mode!r}; expected one of {', '.join(CALIBRATION_MODES)}")
    app_settings: AppSettings = ctx.obj
    data = app_settings.data_dir
    workers = _worker_count(workers)
    chosen_device = torch.device(device) if device else default_device()

    encoders = RoundTripEncoderRepository(data)
    if encoders.trained_on_everything(rte_network):
        raise typer.BadParameter(f"RTE encoder {rte_network!r} trained on everything; use a held-out twin")
    fp_repo = FingerprintModelRepository(data)
    if fp_repo.trained_on_everything(fp_network):
        raise typer.BadParameter(f"FP network {fp_network!r} trained on everything; use a held-out twin")

    started = time.perf_counter()
    repository = CompetitionDataRepository(data)
    training = repository.read_training_structures()
    adducts = repository.read_training_adducts()
    table = structure_table(training)
    keyer = ConnectivityKeyer()
    network_config = StructureDecoderRepository(data).network_config(DEFAULT_PARENT)

    splits = NoveltySplitter(keyer, DEFAULT_HELD_OUT_SOURCE).split(training, table, [NoveltyProtocol.P2])
    library_rows = np.sort(splits[NoveltyProtocol.P2].library_rows)
    tuning_keys = set(
        TuningExamSplitter(keyer, TuningExamConfig()).tuning_structure_keys(training, adducts, library_rows)
    )
    tuning_table = table[table[STRUCTURE_KEY].isin(tuning_keys)]
    fp_checked = tuple(dict.fromkeys(["pt-fp", fp_network]))
    seen_tuning, seen_examples, leak_counts = _seen_tuning_and_examples(
        data_dir=data,
        training=training,
        adducts=adducts,
        library_rows=library_rows,
        table=table,
        keyer=keyer,
        tuning_keys=tuning_keys,
        fp_networks=fp_checked,
        rte_network=rte_network,
    )
    typer.echo(
        f"[{_seconds(started)}] Exposure: tuning seen={len(seen_tuning)}/{len(tuning_keys)} "
        f"(rtr-d2z={leak_counts['tuning'][rte_network]['by_key_or_conn']}), the-250 seen={len(seen_examples)}"
    )

    # Metadata counts across drawable train.parquet + optional known-only supplement rows (no full peak scan).
    in_adduct = np.isin(adducts, list(network_config.adducts))
    lib_spec_rows = library_rows[in_adduct[library_rows]]
    lib_keys = training[STRUCTURE_KEY].to_numpy()[lib_spec_rows].astype(str)
    lib_sources = training[SOURCE].to_numpy()[lib_spec_rows].astype(str)
    lib_adducts = adducts[lib_spec_rows].astype(str)
    with_spectra = table[table[STRUCTURE_KEY].isin(set(lib_keys))]
    set_aside = held_out_keys(keyer, with_spectra, tuning_table[[STRUCTURE_KEY, SMILES]]) | tuning_keys
    train_draw_mask = ~np.isin(lib_keys, sorted(set_aside))
    smiles_of = dict(zip(training[STRUCTURE_KEY].astype(str), training[SMILES].astype(str), strict=False))

    supp_names = supplement_names(supplements.split(",")) if supplements and supplements.strip() else ()
    all_keys_parts = [lib_keys[train_draw_mask]]
    all_srcs_parts = [lib_sources[train_draw_mask]]
    all_adds_parts = [lib_adducts[train_draw_mask]]
    if supp_names:
        allowed_supp = known_supplement_keys(
            data,
            training,
            everything=False,
            library_rows=library_rows,
            tuning_table=tuning_table,
            connectivity_keyer=keyer,
            training_table=table,
        )
        for supp_name in supp_names:
            path = supplement_path(data, supp_name)
            rows, _ = trainable_supplement_rows(path, False, allowed_keys=allowed_supp)
            supp_df = pd.read_parquet(path, columns=[STRUCTURE_KEY, SMILES, SOURCE, ADDUCT]).iloc[rows]
            supp_df = supp_df[supp_df[ADDUCT].isin(network_config.adducts)]
            supp_mask = ~supp_df[STRUCTURE_KEY].astype(str).isin(set_aside).to_numpy()
            for k, s in zip(supp_df[STRUCTURE_KEY].astype(str), supp_df[SMILES].astype(str), strict=True):
                smiles_of.setdefault(k, s)
            all_keys_parts.append(supp_df[STRUCTURE_KEY].astype(str).to_numpy()[supp_mask])
            all_srcs_parts.append(supp_df[SOURCE].astype(str).to_numpy()[supp_mask])
            all_adds_parts.append(supp_df[ADDUCT].astype(str).to_numpy()[supp_mask])

    df_draw = pd.DataFrame(
        {
            "key": np.concatenate(all_keys_parts),
            "src": np.concatenate(all_srcs_parts),
            "adduct": np.concatenate(all_adds_parts),
        }
    )
    groups_df = df_draw[["key", "src", "adduct"]].drop_duplicates()
    adduct_metadata_summary = {}
    typer.echo(
        f"[{_seconds(started)}] Drawable metadata: {df_draw['key'].nunique()} structs, "
        f"{len(groups_df)} groups, {len(df_draw)} scans"
    )
    for idx, adduct in enumerate(network_config.adducts):
        sub = df_draw[df_draw["adduct"] == adduct]
        adduct_metadata_summary[adduct] = {
            "scans": len(sub),
            "groups": int((groups_df["adduct"] == adduct).sum()),
            "structures": int(sub["key"].nunique()),
        }
        typer.echo(
            f"  [{idx}] {adduct:15s}: scans={len(sub):7d} | groups={adduct_metadata_summary[adduct]['groups']:6d} | "
            f"structs={adduct_metadata_summary[adduct]['structures']:6d}"
        )

    # Read only needed peaks for 20k pooled trained, 20k ND trained, PER_SOURCE=2 held, and ALL_TUNING held.
    gen = np.random.default_rng(CALIBRATION_SEED)
    train_drawable_rows = lib_spec_rows[train_draw_mask]
    train_drawable_adducts = adducts[train_drawable_rows]
    sample_pooled_idx = np.sort(gen.choice(train_drawable_rows, size=CALIBRATION_SAMPLE, replace=False))
    nd_rows_tr = train_drawable_rows[~np.isin(train_drawable_adducts, list(DIRECT_ADDUCTS))]
    sample_nd_idx = np.sort(gen.choice(nd_rows_tr, size=min(CALIBRATION_SAMPLE, len(nd_rows_tr)), replace=False))

    clean_tuning = sorted(tuning_keys - seen_tuning)
    held_per2_rows = fast_reading_rows(
        training, adducts, library_rows, clean_tuning, network_config.adducts, PER_SOURCE
    )
    held_all_rows = fast_reading_rows(training, adducts, library_rows, clean_tuning, network_config.adducts, 10_000)
    needed_rows = np.unique(np.concatenate([sample_pooled_idx, sample_nd_idx, held_per2_rows, held_all_rows]))

    typer.echo(f"[{_seconds(started)}] Reading peaks for {len(needed_rows)} calibration spectra...")
    peak_arrays = training_peak_arrays(
        repository.iter_training_spectra_by_row_group(needed_rows),
        network_config.peak_reading,
        np.arange(len(needed_rows), dtype=np.int64),
    )
    physical_rows = needed_rows[peak_arrays.rows]
    row_to_pos = pd.Series(np.arange(len(physical_rows)), index=physical_rows)

    needed_keys = sorted({str(training[STRUCTURE_KEY].iloc[r]) for r in physical_rows})
    needed_smiles = [smiles_of[k] for k in needed_keys]
    typer.echo(f"[{_seconds(started)}] Computing {rte_network!r} E_c vectors for {len(needed_keys)} structures...")
    rte_net = encoders.load(rte_network, chosen_device, local_scoring=True).eval()
    scorer = RoundTripScorer(
        StructureFingerprinter(
            radius=rte_net.config.reader.fingerprint_radius,
            size=rte_net.config.reader.fingerprint_size,
            cache_size=0,
        ),
        rte_net,
        chosen_device,
    )
    vecs = structure_vectors_f32(scorer, needed_smiles, workers=workers)
    vec_of = dict(zip(needed_keys, vecs, strict=True))
    reader = frozen_reader(data, "rte", rte_network, chosen_device, local_scoring=True)

    def eval_rows(row_ids: np.ndarray, dropout: float) -> tuple[np.ndarray, np.ndarray]:
        row_ids = row_ids[np.isin(row_ids, physical_rows)]
        pos = row_to_pos.loc[row_ids].to_numpy()
        intensities = peak_arrays.intensities[pos]
        if dropout > 0.0:
            kept = gen.random(intensities.shape) >= dropout
            intensities = intensities * kept
        keys_here = [str(training[STRUCTURE_KEY].iloc[r]) for r in row_ids]
        truths = np.stack([vec_of[k] for k in keys_here])
        mzs_t = torch.as_tensor(peak_arrays.mzs[pos], device=chosen_device)
        int_t = torch.as_tensor(intensities, device=chosen_device)
        prec_t = torch.as_tensor(peak_arrays.precursor_mzs[pos], device=chosen_device)
        add_t = torch.as_tensor(peak_arrays.adduct_codes[pos], device=chosen_device)
        cos_parts = []
        for start in range(0, len(mzs_t), 1024):
            sl = slice(start, start + 1024)
            z = reader.read(mzs_t[sl], int_t[sl], prec_t[sl], add_t[sl]).float()
            truth = torch.as_tensor(truths[sl], device=chosen_device).float()
            cos_parts.append(torch.nn.functional.cosine_similarity(z, truth, dim=1).cpu().numpy())
        return np.concatenate(cos_parts), peak_arrays.adduct_codes[pos]

    cos_pooled, ac_pooled = eval_rows(sample_pooled_idx, 0.1)
    is_dir_pooled = np.isin(np.asarray(network_config.adducts, dtype=object)[ac_pooled], list(DIRECT_ADDUCTS))
    trained_pooled = np.sort(cos_pooled[np.isfinite(cos_pooled)])
    trained_direct = np.sort(cos_pooled[np.isfinite(cos_pooled) & is_dir_pooled])
    trained_pooled_nd = np.sort(cos_pooled[np.isfinite(cos_pooled) & ~is_dir_pooled])

    cos_nd20, _ = eval_rows(sample_nd_idx, 0.1)
    trained_nd20k = np.sort(cos_nd20[np.isfinite(cos_nd20)])

    cos_per2, ac_per2 = eval_rows(held_per2_rows, 0.0)
    fin_per2 = np.isfinite(cos_per2)
    is_dir_per2 = np.isin(np.asarray(network_config.adducts, dtype=object)[ac_per2], list(DIRECT_ADDUCTS))
    held_per2_pooled = np.sort(cos_per2[fin_per2])
    held_per2_direct = np.sort(cos_per2[fin_per2 & is_dir_per2])
    held_per2_nd = np.sort(cos_per2[fin_per2 & ~is_dir_per2])

    cos_all, ac_all = eval_rows(held_all_rows, 0.0)
    fin_all = np.isfinite(cos_all)
    is_dir_all = np.isin(np.asarray(network_config.adducts, dtype=object)[ac_all], list(DIRECT_ADDUCTS))
    held_all_pooled = np.sort(cos_all[fin_all])
    held_all_direct = np.sort(cos_all[fin_all & is_dir_all])
    held_all_nd = np.sort(cos_all[fin_all & ~is_dir_all])

    if mode == "nondirect-all-tuning":
        active_trained, active_held = trained_nd20k, held_all_nd
    elif mode == "nondirect-per2":
        active_trained, active_held = trained_nd20k, held_per2_nd
    else:
        active_trained, active_held = trained_pooled, held_per2_pooled

    found = CosineCalibration(trained=active_trained, held=active_held)
    per_adduct_held = {
        adduct: _quantiles_summary(cos_all[fin_all & (ac_all == idx)])
        for idx, adduct in enumerate(network_config.adducts)
        if (fin_all & (ac_all == idx)).any()
    }
    diagnostics = {
        "entry": ENTRY,
        "rte_network": rte_network,
        "fp_network": fp_network,
        "mode": mode,
        "trained_pooled": _quantiles_summary(trained_pooled),
        "trained_direct": _quantiles_summary(trained_direct),
        "trained_nondirect_from_pooled": _quantiles_summary(trained_pooled_nd),
        "trained_nondirect_20k": _quantiles_summary(trained_nd20k),
        "held_per2_pooled": _quantiles_summary(held_per2_pooled),
        "held_per2_direct": _quantiles_summary(held_per2_direct),
        "held_per2_nondirect": _quantiles_summary(held_per2_nd),
        "held_all_tuning_pooled": _quantiles_summary(held_all_pooled),
        "held_all_tuning_direct": _quantiles_summary(held_all_direct),
        "held_all_tuning_nondirect": _quantiles_summary(held_all_nd),
        "held_all_tuning_by_adduct": per_adduct_held,
        "drawable_metadata_by_adduct": adduct_metadata_summary,
    }
    calibration_payload = {
        **found.summary(),
        "mode": mode,
        "rte_network": rte_network,
        "diagnostics": diagnostics,
    }
    leaks_payload = {
        "entry": ENTRY,
        "networks": {rte_network: rte_network, fp_network: fp_network},
        "counts": leak_counts,
        "left_out_of_the_curve": sorted(seen_tuning | seen_examples),
        "left_out": {"tuning": len(seen_tuning), "the-250": len(seen_examples)},
    }

    folder = data / SWEEPS_DIR / sweep
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / CALIBRATION_ARRAYS, trained=found.trained, held=found.held)
    (folder / CALIBRATION_FILE).write_text(json.dumps(calibration_payload, indent=2) + "\n", encoding="utf-8")
    (folder / LEAKS_FILE).write_text(json.dumps(leaks_payload, indent=2) + "\n", encoding="utf-8")
    if copy_to is not None:
        copy_to.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / CALIBRATION_ARRAYS, copy_to / CALIBRATION_ARRAYS)
        shutil.copyfile(folder / CALIBRATION_FILE, copy_to / CALIBRATION_FILE)
        shutil.copyfile(folder / LEAKS_FILE, copy_to / LEAKS_FILE)

    typer.echo(f"[{_seconds(started)}] Active CosineCalibration ({mode}): {json.dumps(found.summary())}")
    typer.echo(
        f"  Stratified held all-tuning: direct q50={diagnostics['held_all_tuning_direct']['q50']:.4f} "
        f"(n={int(diagnostics['held_all_tuning_direct']['count'])}), nondirect "
        f"q50={diagnostics['held_all_tuning_nondirect']['q50']:.4f} "
        f"(n={int(diagnostics['held_all_tuning_nondirect']['count'])})"
    )
    typer.echo(f"Saved {folder / CALIBRATION_ARRAYS} and {folder / CALIBRATION_FILE}")


@app.command()
def train(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Output decoder name under data/models/decoder/.")],
    parent: Annotated[
        str | None, typer.Option(help="Warm-start parent decoder (defaults to ws-fp4-rte4-cd30[-everything]).")
    ] = None,
    store: Annotated[
        str | None, typer.Option(help="8-non-direct-adduct simulated store (defaults to fg-all-adducts...).")
    ] = None,
    fp_network: Annotated[
        str | None, typer.Option(help="Frozen FP conditioner (defaults to pt-fp-sep[-all]).")
    ] = None,
    rte_network: Annotated[
        str | None, typer.Option(help="Frozen RTE conditioner (defaults to rtr-d2z[-everything]).")
    ] = None,
    calibration_run: Annotated[
        str, typer.Option(help="Sweep folder containing calibration.npz/leaks.json (reused under --everything).")
    ] = DEFAULT_SWEEP,
    supplements: Annotated[
        str | None, typer.Option(help="Comma-separated known-only supplements (empty disables).")
    ] = DEFAULT_SUPPLEMENTS,
    steps: Annotated[int, typer.Option(min=2)] = 10_000,
    batch_size: Annotated[int, typer.Option(min=4)] = 512,
    structure_share: Annotated[float, typer.Option(min=0.0, max=0.9)] = 0.125,
    simulated_share: Annotated[float, typer.Option(min=0.0, max=0.9)] = 0.35,
    measured_final_steps: Annotated[int, typer.Option(min=0)] = 1_000,
    frozen_backbone_steps: Annotated[int, typer.Option(min=0)] = 1_500,
    frozen_writer_steps: Annotated[int, typer.Option(min=0)] = 3_000,
    unfreeze_warmup_steps: Annotated[int | None, typer.Option(min=1)] = 500,
    warmup_steps: Annotated[int, typer.Option(min=1)] = 500,
    learning_rate: Annotated[float, typer.Option(min=1e-7)] = 1.5e-4,
    backbone_learning_rate: Annotated[float | None, typer.Option(min=0.0)] = 3e-5,
    fp_stream_learning_rate: Annotated[float | None, typer.Option(min=0.0)] = 5e-6,
    writer_learning_rate: Annotated[float | None, typer.Option(min=0.0)] = 1.5e-5,
    conditioning_dropout: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.3,
    fp_conditioning_dropout: Annotated[float | None, typer.Option(min=0.0, max=1.0)] = 0.45,
    peak_dropout: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.15,
    intensity_jitter: Annotated[float | None, typer.Option(min=0.0)] = 0.15,
    simulated_mass_jitter_ppm: Annotated[float | None, typer.Option(min=0.0)] = 5.0,
    simulated_adduct_chances: Annotated[
        str | None,
        typer.Option(help="Comma-separated weights over the 8 simulated non-direct adducts."),
    ] = None,
    measured_adduct_shares: Annotated[
        str | None,
        typer.Option(help="Comma-separated weights over the 10 decoder adducts for measured pairs."),
    ] = None,
    evaluate_every: Annotated[int, typer.Option(min=1)] = 2_000,
    checkpoint_every: Annotated[int, typer.Option(min=1)] = 2_000,
    checkpoint_minutes: Annotated[float, typer.Option(min=0.1)] = 10.0,
    seed: Annotated[int, typer.Option()] = 0,
    stop_after: Annotated[int | None, typer.Option(min=1, help="Stop after N steps under full schedule.")] = None,
    stop_at: Annotated[int | None, typer.Option(min=1, help="Checkpoint pause step (exits 75).")] = None,
    stop_after_minutes: Annotated[
        float | None,
        typer.Option(
            "--stop-after-minutes", "--chunk-minutes", min=0.1, help="Pause chunk after N minutes (exit 75)."
        ),
    ] = None,
    resume: Annotated[bool, typer.Option(help="Resume from existing checkpoints if present.")] = False,
    auto_resume: Annotated[
        bool, typer.Option(help="Idempotently exit 0 when finished or resume existing checkpoints.")
    ] = True,
    dry_probe: Annotated[
        bool, typer.Option(help="25-step VRAM/speed smoke probe with checkpoint verification and cleanup.")
    ] = False,
    keep_probe: Annotated[
        bool, typer.Option(help="Keep --dry-probe output directory instead of removing it.")
    ] = False,
    build_connections: Annotated[
        bool, typer.Option(help="Build connections.json after saving final weights.")
    ] = False,
    everything: Annotated[
        bool, typer.Option(help="Train on all structures (`*-everything` assets, Kaggle only).")
    ] = False,
    device: Annotated[str | None, typer.Option(help="cuda or cpu.")] = None,
    workers: Annotated[int, typer.Option(min=1)] = HOLD_OUT_PROCESSES,
) -> None:
    """Train `wr-adduct10-rtrd2z` (warm-started from `ws-fp4-rte4-cd30`, conditioned on `pt-fp-sep` + `rtr-d2z`)."""
    app_settings: AppSettings = ctx.obj
    data = app_settings.data_dir
    workers = _worker_count(workers)
    chosen_device = torch.device(device) if device else default_device()
    effective_stop_after = 25 if (dry_probe and stop_after is None and stop_at is None) else stop_after
    target_steps = min(steps, effective_stop_after) if effective_stop_after is not None else steps

    resolved = resolve_training_assets(
        everything=everything, parent=parent, store=store, fp_network=fp_network, rte_network=rte_network
    )
    resolved_parent = resolved["parent"]
    resolved_store = resolved["store"]
    resolved_fp = resolved["fp"]
    resolved_rte = resolved["rte"]

    decoders = StructureDecoderRepository(data)
    checkpoints = TrainingCheckpointRepository(decoders.checkpoint_directory(name))
    action = training_action(
        decoders,
        checkpoints,
        name,
        target_steps,
        everything=everything,
        auto_resume=auto_resume,
        resume=resume,
    )
    if action == "skip":
        recorded_step = max((m.step for m in decoders.measurements(name)), default=0)
        if build_connections and not decoders.connections_path(name).is_file():
            corpus_name = decoders.corpus(name)
            if corpus_name is not None:
                _corpus_connections(
                    app_settings, decoders, name, corpus_name, decoders.network_config(name), workers, None
                )
        typer.echo(
            f"Decoder {name!r} already completed at step {recorded_step} >= {target_steps}; exiting cleanly."
        )
        return

    encoders = RoundTripEncoderRepository(data)
    fp_repo = FingerprintModelRepository(data)
    records = SyntheticRecordRepository(data)
    if not decoders.exists(resolved_parent):
        raise typer.BadParameter(f"parent decoder {resolved_parent!r} not found in {decoders.directory}")
    if not everything and decoders.trained_on_everything(resolved_parent):
        raise typer.BadParameter(f"parent decoder {resolved_parent!r} trained on everything")
    if not everything and encoders.trained_on_everything(resolved_rte):
        raise typer.BadParameter(f"RTE network {resolved_rte!r} trained on everything")
    if not everything and fp_repo.trained_on_everything(resolved_fp):
        raise typer.BadParameter(f"FP network {resolved_fp!r} trained on everything")

    store_handle = records.store(resolved_store, local_scoring=not everything)
    grid_adducts = tuple(store_handle.manifest["grid"]["adducts"])
    sim_chances = (
        parse_weights(simulated_adduct_chances, len(grid_adducts), "--simulated-adduct-chances")
        or DEFAULT_SIMULATED_ADDUCT_CHANCES
    )
    if len(sim_chances) != len(grid_adducts):
        raise typer.BadParameter(
            f"--simulated-adduct-chances length ({len(sim_chances)}) != store grid adducts ({len(grid_adducts)})"
        )

    network_config = decoders.network_config(resolved_parent)
    meas_shares = (
        parse_weights(measured_adduct_shares, len(network_config.adducts), "--measured-adduct-shares")
        or DEFAULT_MEASURED_ADDUCT_SHARES
    )
    if len(meas_shares) != len(network_config.adducts):
        raise typer.BadParameter(
            f"--measured-adduct-shares length ({len(meas_shares)}) != decoder adducts ({len(network_config.adducts)})"
        )

    calibration = _load_calibration(data, calibration_run)
    calibration_sha256 = file_sha256(data / SWEEPS_DIR / calibration_run / CALIBRATION_ARRAYS)
    supp_tuple = supplement_names(supplements.split(",")) if supplements and supplements.strip() else ()
    parent_prior = (decoders.reader_training(resolved_parent) or {}).get("prior")
    corpus_name = decoders.corpus(resolved_parent)
    if corpus_name is None:
        raise typer.BadParameter(f"parent decoder {resolved_parent!r} has no recorded structure corpus")
    corpora = StructureCorpusRepository(data)
    if not everything and corpora.trained_on_everything(corpus_name):
        raise typer.BadParameter(f"corpus {corpus_name!r} trained on everything")

    parent_state = torch.load(decoders.weights_path(resolved_parent), map_location="cpu", weights_only=True)
    network = warm_start_reset_stream(parent_state, network_config, reset_stream="rte", seed=seed)
    del parent_state
    typer.echo(
        f"Warm-started {name!r} from {resolved_parent!r}: kept fp/writer/backbone, deterministically reset "
        f"streams['rte'] (seed={seed}); action={action}, device={chosen_device}, everything={everything}"
    )

    fp_dropout = conditioning_dropout if fp_conditioning_dropout is None else fp_conditioning_dropout
    conditioning = (
        ConditioningConfig(stream="fp", dropout=fp_dropout, measured="read"),
        ConditioningConfig(stream="rte", dropout=conditioning_dropout, measured="calibrated"),
    )
    train_config = ReaderTrainingConfig(
        steps=steps,
        stop_after=effective_stop_after,
        batch_size=batch_size,
        structure_share=structure_share,
        simulated_share=simulated_share,
        measured_final_steps=min(measured_final_steps, steps),
        peak_dropout=peak_dropout,
        intensity_jitter=intensity_jitter if (intensity_jitter or 0.0) > 0.0 else None,
        simulated_mass_jitter_ppm=simulated_mass_jitter_ppm if (simulated_mass_jitter_ppm or 0.0) > 0.0 else None,
        learning_rate=learning_rate,
        backbone_learning_rate=backbone_learning_rate,
        fp_stream_learning_rate=fp_stream_learning_rate,
        writer_learning_rate=writer_learning_rate,
        frozen_backbone_steps=frozen_backbone_steps,
        frozen_writer_steps=frozen_writer_steps,
        unfreeze_warmup_steps=unfreeze_warmup_steps,
        warmup_steps=min(warmup_steps, steps // 2),
        cross_attention_zero_start=False,
        conditioning=conditioning,
        measured_adduct_shares=meas_shares,
        simulated_adduct_chances=sim_chances,
        evaluate_every=evaluate_every,
        snapshot_every=evaluate_every,
        checkpoint_every=checkpoint_every,
        checkpoint_minutes=checkpoint_minutes,
        seed=seed,
    )

    started = time.perf_counter()
    inputs = phase_b_inputs(
        app_settings,
        network_config,
        everything,
        DEFAULT_HELD_OUT_SOURCE,
        started,
        corpora,
        corpus_name,
        records=None,
        supplements=supp_tuple,
        known_only_supplements=True,
        leave_out_training_copies=True,
        draw_empty_spectra=True,
        with_questions=False,
    )
    typer.echo(
        f"[{_seconds(started)}] Computing {resolved_rte!r} E_c vectors for {len(inputs.structure_smiles)} structures..."
    )
    rte_net = encoders.load(resolved_rte, chosen_device, local_scoring=not everything).eval()
    scorer = RoundTripScorer(
        StructureFingerprinter(
            radius=rte_net.config.reader.fingerprint_radius,
            size=rte_net.config.reader.fingerprint_size,
            cache_size=0,
        ),
        rte_net,
        chosen_device,
    )
    vectors = structure_vectors_f32(scorer, inputs.structure_smiles, workers=workers)
    del scorer, rte_net

    domains = None
    if not everything:
        np_paths = NaturalProductKeysRepository(data).paths
        if np_paths[COCONUT].exists() and np_paths[LOTUS].exists():
            domains = chemistry_domain_codes(data, inputs.training_structures, inputs.structure_keys)

    formula_ion_mzs = None
    if network_config.reads_formula_ion:
        adducts_arr = np.asarray(network_config.adducts, dtype=object)[inputs.pairs.peak_arrays.adduct_codes]
        masses = masses_of(list(inputs.structure_smiles))
        formula_ion_mzs = ions_of(masses[inputs.structure_codes], adducts_arr.tolist())

    pairs = inputs.pairs.model_copy(
        update={
            "domains": domains,
            "formula_ion_mzs": formula_ion_mzs,
            "structure_vectors": {"rte": vectors},
        }
    )

    corpus_keys = corpora.keys(corpus_name).astype(str)
    simulated, sim_counts = simulated_pairs(
        store_handle,
        "held",
        corpus_keys,
        inputs.corpus.groups,
        corpora.summary(corpus_name)[CORPUS_GROUPS_KEY],
        set(inputs.training_structures[STRUCTURE_KEY].astype(str)) | {str(k) for k in inputs.structure_keys},
        inputs.held_out,
        network_config,
        processes=workers,
    )
    typer.echo(f"[{_seconds(started)}] Loaded simulated pairs from {resolved_store!r}: {sim_counts}")

    fp_reader = frozen_reader(data, "fp", resolved_fp, chosen_device, local_scoring=not everything)
    rte_reader = frozen_reader(data, "rte", resolved_rte, chosen_device, local_scoring=not everything).model_copy(
        update={"calibration": calibration}
    )
    conditioners = {"fp": fp_reader, "rte": rte_reader}

    held_all = held_nondirect = held_direct = None
    if not everything:
        keyer = ConnectivityKeyer()
        exposed = _load_exposed_for_curve(
            data_dir=data,
            calibration_run=calibration_run,
            training=inputs.training_structures,
            adducts=inputs.adducts,
            library_rows=inputs.library_rows,
            tuning_keys=inputs.tuning_keys,
            fp_network=resolved_fp,
            rte_network=resolved_rte,
        )
        held_all = _tuning_held_rows(app_settings, inputs, pairs, network_config, exposed, keyer)
        direct_codes = [idx for idx, adduct in enumerate(network_config.adducts) if adduct in DIRECT_ADDUCTS]
        held_nondirect = filter_held_rows_by_adduct(held_all, direct_codes, want_direct=False)
        held_direct = filter_held_rows_by_adduct(held_all, direct_codes, want_direct=True)
        typer.echo(
            f"[{_seconds(started)}] Held validation curve ready (left_out={len(exposed)}): "
            f"all={len(held_all.keys)} structs/{len(held_all.mzs)} specs, "
            f"nondirect={len(held_nondirect.keys)}/{len(held_nondirect.mzs)}, "
            f"direct={len(held_direct.keys)}/{len(held_direct.mzs)}"
        )

    identity = {
        "network": network_config.model_dump(mode="json"),
        "inputs": {
            "parent": resolved_parent,
            "store": resolved_store,
            "fp": resolved_fp,
            "rte": resolved_rte,
            "supplements": list(supp_tuple),
            "calibration_run": calibration_run,
            "calibration_sha256": calibration_sha256,
            "everything": everything,
            "entry": ENTRY,
        },
    }
    trainer = GroupedDecoderTrainer(train_config, chosen_device, checkpoints, identity)
    curve_path = decoders.directory / name / "held_curve.jsonl"
    snapshots_dir = decoders.directory / name / "snapshots"

    def save_snapshot(current: StructureDecoderNetwork, step: int, _measurements: list[DecoderMeasurement]) -> None:
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        target = snapshots_dir / f"step-{step:06d}.pt"
        temp = snapshots_dir / f".step-{step:06d}.pt.tmp"
        torch.save({k: v.detach().cpu().clone() for k, v in current.state_dict().items()}, temp)
        os.replace(temp, target)

    def keep(current: StructureDecoderNetwork, measurements: list[DecoderMeasurement]) -> None:
        step = measurements[-1].step
        train_loss = measurements[-1].training_loss
        if not math.isfinite(train_loss):
            raise ValueError(f"non-finite training loss at step {step}: {train_loss}")
        if held_all is None or held_nondirect is None or held_direct is None:
            typer.echo(f"step {step}: training_loss={train_loss:.4f}")
            return
        all_peaks, all_alone = held_nats(current, held_all, chosen_device, conditioners)
        nd_peaks, nd_alone = held_nats(current, held_nondirect, chosen_device, conditioners)
        dir_peaks, dir_alone = held_nats(current, held_direct, chosen_device, conditioners)
        cells = cell_readings(all_peaks, all_alone, held_all)
        nd_cells = cell_readings(nd_peaks, nd_alone, held_nondirect)
        dir_cells = cell_readings(dir_peaks, dir_alone, held_direct)
        nd_summary = nd_cells.get(ALL, {})
        dir_summary = dir_cells.get(ALL, {})
        if nd_summary and not math.isfinite(nd_summary["with_peaks"]):
            raise ValueError(f"non-finite non-direct held nats at step {step}")
        curve_row = {
            "step": step,
            "training_loss": train_loss,
            "cells": cells,
            "nondirect": nd_cells,
            "direct": dir_cells,
        }
        curve_path.parent.mkdir(parents=True, exist_ok=True)
        with curve_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(curve_row) + "\n")
        cells_str = ", ".join(f"{c}={v['with_peaks']:.3f} (w={v['worth']:.3f})" for c, v in cells.items())
        typer.echo(
            f"step {step} loss={train_loss:.4f} | nondirect={nd_summary.get('with_peaks', float('nan')):.4f} "
            f"(worth {nd_summary.get('worth', float('nan')):.3f}, n={int(nd_summary.get('structures', 0))}) | "
            f"direct={dir_summary.get('with_peaks', float('nan')):.4f} | {cells_str}"
        )

    resumed_step = 0
    if action == "resume" and checkpoints.checkpoint_paths():
        resumed_step = int(checkpoints.checkpoint_paths()[-1].stem.split("-")[-1])
    if chosen_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(chosen_device)
    train_started = time.perf_counter()
    trained_net, measurements = trainer.train(
        network,
        pairs,
        inputs.corpus,
        keep=keep,
        snapshot=save_snapshot,
        simulated=simulated,
        resume=(action == "resume"),
        stop_at=stop_at,
        stop_after_minutes=stop_after_minutes,
        conditioners=conditioners,
    )
    train_elapsed = time.perf_counter() - train_started
    steps_completed = measurements[-1].step if measurements else trainer.last_step
    chunk_steps = max(steps_completed - resumed_step, 1)
    ms_per_step = (train_elapsed * 1000.0) / chunk_steps
    peak_alloc_gb = torch.cuda.max_memory_allocated(chosen_device) / 1e9 if chosen_device.type == "cuda" else 0.0
    peak_res_gb = torch.cuda.max_memory_reserved(chosen_device) / 1e9 if chosen_device.type == "cuda" else 0.0
    cpu_peak_gb = memory_peak_gb()
    typer.echo(
        f"[{_seconds(started)}] Training chunk finished: step={steps_completed}, ms/step={ms_per_step:.1f}, "
        f"peak_vram_alloc={peak_alloc_gb:.3f} GB, peak_vram_reserved={peak_res_gb:.3f} GB, "
        f"cpu_peak={cpu_peak_gb:.2f} GB"
    )
    if trainer.stopped:
        typer.echo(f"Paused at checkpoint step {trainer.last_step}; exiting with {RESUME_EXIT_CODE} to resume.")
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
        **({"tuning_share": 0.0} if everything else {}),
    )
    reader_meta = {
        **({"prior": parent_prior} if parent_prior is not None else {}),
        "corpus": corpus_name,
        "warm_started_from": resolved_parent,
        "reset_stream": "rte",
        "config": train_config.model_dump(mode="json"),
        "supplements": inputs.supplement_counts,
        "supplement_known_only": True,
        "simulated": {"store": resolved_store, "table": "held"},
        "calibration_run": calibration_run,
        "calibration_sha256": calibration_sha256,
        CONDITIONERS_KEY: {"fp": resolved_fp, "rte": resolved_rte},
        "entry": ENTRY,
    }
    saved_dir = decoders.save(name, trained_net, schedule, measurements, everything, reader=reader_meta)
    typer.echo(f"Saved trained non-direct decoder {name!r} to {saved_dir}.")

    if build_connections and not dry_probe:
        _corpus_connections(app_settings, decoders, name, corpus_name, network_config, workers, None)

    if dry_probe:
        ckpt_paths = checkpoints.checkpoint_paths()
        if not ckpt_paths:
            raise RuntimeError(f"--dry-probe failed: no checkpoints written under {checkpoints.directory}")
        reloaded = decoders.load(name, chosen_device)
        if sorted(reloaded.conditioners) != ["fp", "rte"]:
            raise RuntimeError(
                f"--dry-probe failed: expected fp+rte conditioners, got {sorted(reloaded.conditioners)}"
            )
        if decoders.trained_on_everything(name) != everything:
            raise RuntimeError("--dry-probe failed: trained_on_everything metadata mismatch")
        if any(not math.isfinite(m.training_loss) for m in measurements):
            raise RuntimeError("--dry-probe failed: non-finite training loss")
        probe_summary = {
            "name": name,
            "steps_completed": steps_completed,
            "batch_size": batch_size,
            "ms_per_step": round(ms_per_step, 2),
            "est_20k_hours": round(ms_per_step * 20_000 / 3_600_000, 3),
            "peak_vram_alloc_gb": round(peak_alloc_gb, 4),
            "peak_vram_reserved_gb": round(peak_res_gb, 4),
            "peak_vram_alloc_gib": round(
                torch.cuda.max_memory_allocated(chosen_device) / (2**30) if chosen_device.type == "cuda" else 0.0, 4
            ),
            "cpu_peak_gb": round(cpu_peak_gb, 3),
            "checkpoint": ckpt_paths[-1].name,
            "training_loss": round(measurements[-1].training_loss, 5),
        }
        typer.echo(f"[probe-summary] {json.dumps(probe_summary)}")
        if not keep_probe:
            shutil.rmtree(saved_dir)
            typer.echo(f"Cleaned up --dry-probe directory {saved_dir}.")


@app.callback()
def writer_nondirect(ctx: typer.Context) -> None:
    configure_logging()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if ctx.obj is None:
        ctx.obj = AppSettings()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
