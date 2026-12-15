"""CASMI writer rtrd2z."""

import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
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
    CALIBRATION_FILE,
    CALIBRATION_SAMPLE,
    CALIBRATION_SEED,
    CURVES_FILE,
    EVERYTHING_SUFFIX,
    EXAMPLES,
    LEAKS_FILE,
    PER_SOURCE,
    PRIOR,
    chemistry_domain_codes,
    ions_of,
    masses_of,
)
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.common.code_version import code_version

RESUME_EXIT_CODE = 75
from src.common.log import configure_logging
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.common.settings import AppSettings
from src.common.training_provenance import trained_from
from src.decoder.analog_bank import (
    compute_connectivity_keys,
    corpus_connectivity_keys,
    parallel_structure_vectors,
)
from src.decoder.conditioning import ConditioningReader, CosineCalibration, frozen_reader
from src.decoder.datamodels import (
    ConditioningConfig,
    DecoderMeasurement,
    DecoderTrainingConfig,
    MemoryStreamConfig,
    ReaderTrainingConfig,
    StructureDecoderConfig,
)
from src.decoder.held_curve import HeldRows, cell_readings, held_nats
from src.decoder.network import StructureDecoderNetwork
from src.decoder.peak_groups import reads_under_formula
from src.decoder.reader_trainer import (
    MEASURED_DOMAINS,
    DualSimulatedPairs,
    GroupedDecoderTrainer,
    MeasuredPairs,
    SimulatedMixSource,
    measured_adduct_chances,
)
from src.decoder.repository.structure_corpus_repository import GROUPS as CORPUS_GROUPS_KEY
from src.decoder.repository.structure_corpus_repository import StructureCorpusRepository
from src.decoder.repository.structure_decoder_repository import CONDITIONERS_KEY, StructureDecoderRepository
from src.decoder.structure_tokens import BUDGET_ELEMENTS, StructureVocabulary
from src.evaluation.b_panel import PANEL_NAME, Stage, panel_fold, panel_stage
from src.evaluation.decoder_panels import reading_rows
from src.evaluation.public_references import supplement_path
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.forward.condition_grid import GRIDS
from src.forward.repository.synthetic_record_repository import SyntheticRecordRepository
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.scorer import RoundTripScorer
from src.spectra.peak_arrays import training_peak_arrays
from src.spectra.repository.competition_data_repository import SMILES, SOURCE, STRUCTURE_KEY

app = typer.Typer(add_completion=False, no_args_is_help=True)

ENTRY = "EXP-judge-writer-rtrd2z-full10"
DEFAULT_NAME = "ws-rtrd2z-10add"
DIRECT_STORE = "fg-r1-np__test-v1__wr1"
DIRECT_EVERYTHING_STORE = "fg-r1-np-everything__test-v1__wr1"
NONDIRECT_STORE = "fg-all-adducts__test-nondirect-v1__wr1-nd8"
NONDIRECT_ADDUCTS = GRIDS["test-nondirect-v1"].adducts
DEFAULT_NONDIRECT_WEIGHT = 0.30
DEFAULT_NONDIRECT_CHANCES: tuple[float, ...] = (0.16, 0.24, 0.10, 0.18, 0.04, 0.08, 0.15, 0.05)
FP_TWIN, FP_EVERYTHING = "pt-fp-sep", "pt-fp-sep-all"
RTE_TWIN, RTE_EVERYTHING = "rtr-d2z", "rtr-d2z-everything"
FINGERPRINT_STREAM_BITS = 4096
RTE_STREAM_FEATURES = 256
STREAM_TOKENS = 4
CONDITIONING_DROPOUT = 0.3
FRESH_250_SOURCE = "s-timstof-fit"
IN_LIBRARY_PANEL_CELLS = frozenset({"t1-tims"})
VECTORS_FILE = "vectors.npz"
CHECKPOINT_EVERY = 5_000
CHECKPOINT_MINUTES = 15.0
EVALUATE_EVERY = 5_000


def _parse_chances(raw: str, expected_len: int) -> tuple[float, ...]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    try:
        values = tuple(float(part) for part in parts)
    except ValueError as error:
        raise typer.BadParameter(f"invalid --nondirect-chances: {raw!r}") from error
    if len(values) != expected_len:
        raise typer.BadParameter(
            f"--nondirect-chances must provide {expected_len} comma-separated weights matching {NONDIRECT_ADDUCTS}, "
            f"got {len(values)}"
        )
    if any(not np.isfinite(v) or v < 0.0 for v in values) or sum(values) <= 0.0:
        raise typer.BadParameter("--nondirect-chances weights must be finite, non-negative, and sum > 0")
    total = sum(values)
    return tuple(v / total for v in values)


def _conditioner_names(
    everything: bool,
    fp_network: str | None,
    rte_network: str | None,
) -> tuple[str, str]:
    fp_name = fp_network or (FP_EVERYTHING if everything else FP_TWIN)
    rte_name = rte_network or (RTE_EVERYTHING if everything else RTE_TWIN)
    return fp_name, rte_name


def _validate_release_inputs(
    *,
    data_dir: Path,
    everything: bool,
    prior: str,
    corpus_name: str,
    fp_name: str,
    rte_name: str,
    decoders: StructureDecoderRepository,
    corpora: StructureCorpusRepository,
    fp_repo: FingerprintModelRepository,
    rte_repo: RoundTripEncoderRepository,
) -> None:
    if not decoders.exists(prior):
        raise typer.BadParameter(f"prior decoder {prior!r} not found under {decoders.directory}")
    if not fp_repo.exists(fp_name):
        raise typer.BadParameter(f"fingerprint conditioner {fp_name!r} not found under {fp_repo.directory}")
    if not rte_repo.exists(rte_name):
        raise typer.BadParameter(f"round-trip encoder {rte_name!r} not found under {rte_repo.directory}")
    if not everything:
        if decoders.trained_on_everything(prior):
            raise typer.BadParameter(
                f"prior {prior!r} trained on everything; pass --everything or use held-out twin"
            )
        if corpora.trained_on_everything(corpus_name):
            raise typer.BadParameter(f"corpus {corpus_name!r} trained on everything; refuse for held-out twin")
        if fp_repo.trained_on_everything(fp_name):
            raise typer.BadParameter(f"fp conditioner {fp_name!r} trained on everything; refuse for held-out twin")
        if rte_repo.trained_on_everything(rte_name):
            raise typer.BadParameter(
                f"rte conditioner {rte_name!r} trained on everything; refuse for held-out twin"
            )
    else:
        if not fp_repo.trained_on_everything(fp_name):
            raise typer.BadParameter(f"--everything refit requires an everything fp conditioner, got {fp_name!r}")
        if not rte_repo.trained_on_everything(rte_name):
            raise typer.BadParameter(f"--everything refit requires an everything rte conditioner, got {rte_name!r}")


def _panel_roster(data_dir: Path) -> pd.DataFrame | None:
    path = data_dir / "validation" / PANEL_NAME / "roster.parquet"
    return pd.read_parquet(path) if path.is_file() else None


def _base_network_config(decoders: StructureDecoderRepository, prior: str) -> StructureDecoderConfig:
    """Phase-B decoder shape from `prior`, one spectrum per reading and `reads_origin=True`, no analog stream."""
    return decoders.network_config(prior).model_copy(
        update={
            "spectra_per_reading": 1,
            "peak_condition_features": 0,
            "name_features": 0,
            "fingerprint_bits": 0,
            "cross_attention_gate": False,
            "reads_origin": True,
            "analog_stream": None,
        }
    )


def _blocked_targets(
    data_dir: Path,
    training_structures: pd.DataFrame,
    base_held_out: pd.DataFrame,
    workers: int,
) -> tuple[pd.DataFrame, set[str], set[str]]:
    """Collect held-out panel cells (excluding in-library `t1-tims`), `validation` (`held-250`), `tuning`, and
    `s-timstof-fit` (`fresh-250`) keys + connectivity keys for zero-leak exclusion across measured, corpus, and sim."""
    rows: list[tuple[str, str]] = []
    if len(base_held_out):
        rows.extend(zip(base_held_out[STRUCTURE_KEY].astype(str), base_held_out[SMILES].astype(str), strict=True))
    fresh = training_structures[training_structures[SOURCE].astype(str) == FRESH_250_SOURCE]
    if len(fresh):
        rows.extend(zip(fresh[STRUCTURE_KEY].astype(str), fresh[SMILES].astype(str), strict=True))
    explicit_conns: set[str] = set()
    roster = _panel_roster(data_dir)
    if roster is not None and len(roster):
        held_panel = roster[~roster["cell"].astype(str).isin(IN_LIBRARY_PANEL_CELLS)]
        rows.extend(
            zip(held_panel["answer_inchikey14"].astype(str), held_panel["answer_smiles"].astype(str), strict=True)
        )
        if "answer_key" in held_panel.columns:
            explicit_conns.update(k for k in held_panel["answer_key"].astype(str) if k and k != "nan")

    dedup: dict[str, str] = {}
    for k, s in rows:
        if k and k not in dedup:
            dedup[k] = s
    blocked_df = (
        pd.DataFrame({STRUCTURE_KEY: list(dedup.keys()), SMILES: list(dedup.values())})
        if dedup
        else pd.DataFrame({STRUCTURE_KEY: [], SMILES: []})
    )
    computed_conns = compute_connectivity_keys(list(dedup.values()), workers) if dedup else []
    blocked_keys = set(dedup.keys())
    blocked_conns = explicit_conns | {c for c in computed_conns if c}
    return blocked_df, blocked_keys, blocked_conns


def _assert_zero_leak(
    *,
    blocked_keys: set[str],
    blocked_conns: set[str],
    drawable_keys: Sequence[str],
    drawable_conns: Sequence[str],
    corpus_keys: np.ndarray,
    corpus_conns: np.ndarray,
    corpus_groups: np.ndarray,
    sim_direct_rows: np.ndarray,
    sim_nondirect_rows: np.ndarray,
) -> dict[str, dict[str, int]]:
    def _counts(
        selected_keys: Sequence[str] | np.ndarray, selected_conns: Sequence[str] | np.ndarray
    ) -> dict[str, int]:
        key_hits = sum(1 for k in selected_keys if str(k) in blocked_keys)
        conn_hits = sum(1 for c in selected_conns if c and str(c) in blocked_conns)
        return {"by_key": key_hits, "by_connectivity_key": conn_hits}

    kept_corpus = np.flatnonzero(corpus_groups >= 0)
    report = {
        "measured_drawable": _counts(drawable_keys, drawable_conns),
        "corpus_structure_only": _counts(corpus_keys[kept_corpus], corpus_conns[kept_corpus]),
        "sim_direct": _counts(corpus_keys[sim_direct_rows], corpus_conns[sim_direct_rows]),
        "sim_nondirect": _counts(corpus_keys[sim_nondirect_rows], corpus_conns[sim_nondirect_rows]),
    }
    bad = [
        f"{split}={vals}" for split, vals in report.items() if vals["by_key"] > 0 or vals["by_connectivity_key"] > 0
    ]
    if bad:
        raise RuntimeError("Zero-leak assertion failed on non-everything training inputs: " + ", ".join(bad))
    return report


def _held_rows(
    inputs,
    pairs: MeasuredPairs,
    network_config: StructureDecoderConfig,
    exposed: set[str],
    keyer: ConnectivityKeyer,
    source: str = DEFAULT_HELD_OUT_SOURCE,
) -> HeldRows:
    """Held tuning + development-stage `the-250` rows aligned with `writer_sweep` (`curves.jsonl`)."""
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
        keys=np.asarray(inputs.structure_keys)[structures].astype(str),
        cells=tuple((MEASURED_DOMAINS[int(pairs.domains[int(s)])], ALL) for s in structures),
    )

    training = inputs.training_structures
    ex_candidates = np.flatnonzero(
        (training[SOURCE].to_numpy() == source) & np.isin(inputs.adducts, list(network_config.adducts))
    )
    ex_smiles = training[SMILES].astype(str).to_numpy()
    ex_keys = training[STRUCTURE_KEY].astype(str).to_numpy()
    dev_conn = {ex_keys[r]: keyer.key(ex_smiles[r]) for r in ex_candidates}
    dev_rows = np.array(
        [
            r
            for r in ex_candidates
            if dev_conn[ex_keys[r]]
            and panel_stage(panel_fold(dev_conn[ex_keys[r]])) == Stage.DEVELOPMENT
            and ex_keys[r] not in exposed
        ],
        dtype=np.int64,
    )
    if not len(dev_rows):
        return tuning_rows

    ex_arrays = training_peak_arrays(
        inputs.repository.iter_training_peak_batches(), network_config.peak_reading, dev_rows
    )
    ex_struct_keys, ex_spec_struct = np.unique(ex_keys[ex_arrays.rows], return_inverse=True)
    ex_smiles_of = dict(zip(ex_keys[ex_arrays.rows], ex_smiles[ex_arrays.rows], strict=True))
    chosen_smiles = [ex_smiles_of[str(k)] for k in ex_struct_keys]
    ex_desc = described(chosen_smiles)
    vocab = StructureVocabulary(network_config.vocabulary)
    ex_tokens = np.zeros((len(chosen_smiles), network_config.max_tokens + 2), dtype=np.int16)
    ex_heavy = np.zeros((len(chosen_smiles), len(BUDGET_ELEMENTS) + 1), dtype=np.int16)
    ex_hydrogens = np.zeros(len(chosen_smiles), dtype=np.int16)
    ex_readable = np.zeros(len(chosen_smiles), dtype=bool)
    for row_idx, desc in enumerate(ex_desc):
        if desc is not None and len(desc.tokens) <= network_config.max_tokens:
            nums = vocab.numbers(desc)
            if 0 not in nums:
                ex_readable[row_idx] = True
                ex_tokens[row_idx, : len(nums)] = nums
                ex_heavy[row_idx], ex_hydrogens[row_idx] = desc.heavy_atoms, desc.hydrogens
    ex_adducts = np.asarray(network_config.adducts, dtype=object)[ex_arrays.adduct_codes]
    ex_held = HeldRows(
        mzs=ex_arrays.mzs,
        intensities=ex_arrays.intensities,
        precursor_mzs=ex_arrays.precursor_mzs,
        adduct_codes=ex_arrays.adduct_codes,
        formula_ion_mzs=ions_of(
            masses_of([ex_smiles_of[str(k)] for k in ex_keys[ex_arrays.rows]]), ex_adducts.tolist()
        ),
        structure_of_spectrum=ex_spec_struct,
        tokens=ex_tokens,
        heavy_atoms=ex_heavy,
        hydrogens=ex_hydrogens,
        keys=ex_struct_keys.astype(str),
        cells=tuple((EXAMPLES,) for _ in ex_struct_keys),
    )
    if not ex_readable.all():
        ex_held = ex_held.kept(np.flatnonzero(ex_readable))

    width = max(tuning_rows.mzs.shape[1], ex_held.mzs.shape[1])

    def _pad(arr: np.ndarray) -> np.ndarray:
        return np.pad(arr, ((0, 0), (0, width - arr.shape[1])))

    return HeldRows(
        mzs=np.concatenate([_pad(tuning_rows.mzs), _pad(ex_held.mzs)]),
        intensities=np.concatenate([_pad(tuning_rows.intensities), _pad(ex_held.intensities)]),
        precursor_mzs=np.concatenate([tuning_rows.precursor_mzs, ex_held.precursor_mzs]),
        adduct_codes=np.concatenate([tuning_rows.adduct_codes, ex_held.adduct_codes]),
        formula_ion_mzs=np.concatenate([tuning_rows.formula_ion_mzs, ex_held.formula_ion_mzs]),
        structure_of_spectrum=np.concatenate(
            [tuning_rows.structure_of_spectrum, ex_held.structure_of_spectrum + len(tuning_rows.keys)]
        ),
        tokens=np.concatenate([tuning_rows.tokens, ex_held.tokens]),
        heavy_atoms=np.concatenate([tuning_rows.heavy_atoms, ex_held.heavy_atoms]),
        hydrogens=np.concatenate([tuning_rows.hydrogens, ex_held.hydrogens]),
        keys=np.concatenate([tuning_rows.keys, ex_held.keys]),
        cells=tuning_rows.cells + ex_held.cells,
    )


def _compute_structure_vectors(
    *,
    rte_repo: RoundTripEncoderRepository,
    rte_name: str,
    structure_keys: np.ndarray,
    structure_smiles: Sequence[str],
    device: torch.device,
    local_scoring: bool,
    workers: int,
    cache_path: Path | None,
) -> np.ndarray:
    rte_hash = rte_repo.weights_hash(rte_name) or ""
    count = len(structure_smiles)
    first_key = str(structure_keys[0]) if count else ""
    last_key = str(structure_keys[-1]) if count else ""
    keys_sha256 = hashlib.sha256("\n".join(str(k) for k in structure_keys).encode("utf-8")).hexdigest()
    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path) as cached:
            if (
                str(cached.get("encoder", "")) == rte_name
                and str(cached.get("rte_sha256", "")) == rte_hash
                and str(cached.get("keys_sha256", "")) == keys_sha256
                and int(cached.get("count", -1)) == count
                and str(cached.get("first_key", "")) == first_key
                and str(cached.get("last_key", "")) == last_key
            ):
                typer.echo(f"Loaded cached {rte_name!r} structure vectors from {cache_path}")
                return cached["vectors"].astype(np.float32)

    typer.echo(f"Encoding E_c structure vectors for {count} measured structures with {rte_name!r}...")
    network = rte_repo.load(rte_name, device, local_scoring=local_scoring).eval()
    scorer = RoundTripScorer(
        StructureFingerprinter(
            radius=network.config.reader.fingerprint_radius,
            size=network.config.reader.fingerprint_size,
            cache_size=0,
        ),
        network,
        device,
    )
    vecs = parallel_structure_vectors(scorer, structure_smiles, workers).astype(np.float32)
    zero_rows = np.linalg.norm(vecs, axis=1) == 0.0
    if zero_rows.any():
        vecs[zero_rows] = np.nan

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(f".{cache_path.stem}.partial.npz")
        np.savez(
            tmp,
            vectors=vecs.astype(np.float16),
            encoder=np.asarray(rte_name),
            rte_sha256=np.asarray(rte_hash),
            keys_sha256=np.asarray(keys_sha256),
            count=np.asarray(count),
            first_key=np.asarray(first_key),
            last_key=np.asarray(last_key),
        )
        tmp.replace(cache_path)
    return vecs


def _cosines(reader: ConditioningReader, arrays: tuple, truths: np.ndarray, device: torch.device) -> np.ndarray:
    mzs, intensities, precursors, adducts = (torch.as_tensor(values, device=device) for values in arrays)
    found = []
    for start in range(0, len(mzs), 1024):
        part = slice(start, start + 1024)
        z = reader.read(mzs[part], intensities[part], precursors[part], adducts[part]).float()
        truth = torch.as_tensor(truths[part], device=device).float()
        found.append(torch.nn.functional.cosine_similarity(z, truth, dim=1).cpu().numpy())
    values = np.concatenate(found) if found else np.zeros(0, dtype=np.float32)
    return np.sort(values[np.isfinite(values)])


def load_twin_calibration(cal_npz_path: Path, expected_encoder: str) -> CosineCalibration:
    """Load `calibration.npz` while verifying sibling `calibration.json` was computed by `expected_encoder`."""
    if not cal_npz_path.is_file():
        raise ValueError(f"twin calibration arrays not found at {cal_npz_path}")
    cal_json_path = cal_npz_path.with_name(CALIBRATION_FILE)
    if not cal_json_path.is_file():
        raise ValueError(f"twin calibration metadata missing at {cal_json_path}; refuse unverified calibration")
    meta = json.loads(cal_json_path.read_text(encoding="utf-8"))
    if meta.get("encoder") != expected_encoder:
        found_enc = meta.get("encoder")
        raise ValueError(
            f"calibration encoder mismatch at {cal_json_path}: expected {expected_encoder!r}, found {found_enc!r}"
        )
    with np.load(cal_npz_path) as arrays:
        return CosineCalibration(trained=arrays["trained"], held=arrays["held"])


def _calibration(
    *,
    folder: Path,
    rte_repo: RoundTripEncoderRepository,
    rte_name: str,
    rte_reader: ConditioningReader,
    inputs,
    pairs: MeasuredPairs,
    held: HeldRows | None,
    vectors: np.ndarray,
    device: torch.device,
    everything: bool,
    twin_calibration_path: Path | None,
    decoders: StructureDecoderRepository,
    name: str,
) -> CosineCalibration:
    rte_hash = rte_repo.weights_hash(rte_name) or ""
    if everything:
        expected_twin_encoder = rte_name.removesuffix(EVERYTHING_SUFFIX)
        cal_path = twin_calibration_path or (
            decoders.directory / name.removesuffix(EVERYTHING_SUFFIX) / CALIBRATION_ARRAYS
        )
        found = load_twin_calibration(cal_path, expected_twin_encoder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / CALIBRATION_FILE).write_text(
            json.dumps(
                {
                    "encoder": rte_name,
                    "reused_twin_calibration_from": str(cal_path),
                    "twin_encoder": expected_twin_encoder,
                    **found.summary(),
                },
                indent=1,
            )
            + "\n"
        )
        return found

    cal_npz = folder / CALIBRATION_ARRAYS
    cal_json = folder / CALIBRATION_FILE
    if cal_npz.is_file() and cal_json.is_file():
        meta = json.loads(cal_json.read_text(encoding="utf-8"))
        if meta.get("encoder") == rte_name and meta.get("rte_sha256") == rte_hash:
            with np.load(cal_npz) as arrays:
                typer.echo(f"Reusing {rte_name!r} CosineCalibration from {cal_npz}")
                return CosineCalibration(trained=arrays["trained"], held=arrays["held"])

    if held is None:
        raise ValueError("held rows required to compute held-out CosineCalibration")
    generator = np.random.default_rng(CALIBRATION_SEED)
    drawable_specs = np.flatnonzero(np.isin(inputs.structure_codes, pairs.drawable))
    sample_count = min(CALIBRATION_SAMPLE, len(drawable_specs))
    if sample_count == 0:
        raise ValueError("no drawable training spectra available for CosineCalibration")
    sample = np.sort(generator.choice(drawable_specs, size=sample_count, replace=False))
    arrays = pairs.peak_arrays
    kept = generator.random(arrays.intensities[sample].shape) >= 0.1
    trained_cos = _cosines(
        rte_reader,
        (
            arrays.mzs[sample],
            arrays.intensities[sample] * kept,
            arrays.precursor_mzs[sample],
            arrays.adduct_codes[sample],
        ),
        vectors[inputs.structure_codes[sample]],
        device,
    )

    tuning_mask = np.array([ALL in cells for cells in held.cells])[held.structure_of_spectrum]
    if not tuning_mask.any():
        raise ValueError("no clean held-out tuning spectra available for CosineCalibration")
    held_vectors = dict(zip(np.asarray(inputs.structure_keys).astype(str), vectors, strict=True))
    held_truths = np.stack([held_vectors[str(key)] for key in held.keys[held.structure_of_spectrum[tuning_mask]]])
    held_cos = _cosines(
        rte_reader,
        (
            held.mzs[tuning_mask],
            held.intensities[tuning_mask],
            held.precursor_mzs[tuning_mask],
            held.adduct_codes[tuning_mask],
        ),
        held_truths,
        device,
    )
    if not len(trained_cos) or not len(held_cos):
        raise ValueError("CosineCalibration produced empty finite cosine distribution")
    found = CosineCalibration(trained=trained_cos, held=held_cos)
    folder.mkdir(parents=True, exist_ok=True)
    tmp_npz = cal_npz.with_name(f".{cal_npz.stem}.partial.npz")
    np.savez(tmp_npz, trained=found.trained, held=found.held)
    tmp_npz.replace(cal_npz)
    cal_json.write_text(
        json.dumps(
            {
                "encoder": rte_name,
                "rte_sha256": rte_hash,
                "calibration_sample": int(sample_count),
                "calibration_seed": CALIBRATION_SEED,
                **found.summary(),
            },
            indent=1,
        )
        + "\n"
    )
    typer.echo(f"Computed fresh {rte_name!r} CosineCalibration: {json.dumps(found.summary())}")
    return found


def _append_curve_row(
    folder: Path, step: int, loss: float, held_cells: dict[str, dict[str, float]], secs: float
) -> None:
    curve_path = folder / CURVES_FILE
    seen_steps: set[int] = set()
    if curve_path.is_file():
        for line in curve_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    seen_steps.add(int(json.loads(line)["step"]))
                except (json.JSONDecodeError, KeyError, ValueError):
                    continue
    if step in seen_steps:
        return
    row = {
        "step": step,
        "training_loss": loss,
        "nats_with_peaks": {c: v["with_peaks"] for c, v in held_cells.items()},
        "worth": {c: v["worth"] for c, v in held_cells.items()},
        "seconds": secs,
    }
    with curve_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


@app.command()
def train(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Output decoder name under data/models/decoder/.")] = DEFAULT_NAME,
    prior: Annotated[str, typer.Option(help="Pretrained writer prior name.")] = PRIOR,
    source: Annotated[str, typer.Option(help="Held-out validation source name.")] = DEFAULT_HELD_OUT_SOURCE,
    direct_store: Annotated[str | None, typer.Option(help="Direct [M+H]+/[M-H]- simulated record store.")] = None,
    nondirect_store: Annotated[
        str, typer.Option(help="8-adduct non-direct simulated record store.")
    ] = NONDIRECT_STORE,
    nondirect_weight: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="Share of simulated pairs drawn from nondirect store.")
    ] = DEFAULT_NONDIRECT_WEIGHT,
    nondirect_chances: Annotated[
        str,
        typer.Option(help="Comma-separated sampling weights for test-nondirect-v1's 8 adducts."),
    ] = ",".join(f"{w:g}" for w in DEFAULT_NONDIRECT_CHANCES),
    fp_network: Annotated[str | None, typer.Option(help="Frozen fingerprint conditioner network.")] = None,
    rte_network: Annotated[str | None, typer.Option(help="Frozen RTE conditioner network.")] = None,
    twin_calibration: Annotated[
        Path | None, typer.Option(help="Path to held-out twin's calibration.npz (only for --everything).")
    ] = None,
    supplement: Annotated[
        list[str] | None, typer.Option("--supplement", help="Known-only supplement libraries (e.g. enveda-zenodo).")
    ] = None,
    no_supplements: Annotated[
        bool, typer.Option("--no-supplements", help="Train without supplement spectra.")
    ] = False,
    steps: Annotated[int, typer.Option(min=2)] = 120_000,
    warmup_steps: Annotated[int, typer.Option(min=1)] = 2_000,
    frozen_writer_steps: Annotated[int, typer.Option(min=0)] = 2_000,
    batch_size: Annotated[int, typer.Option(min=4)] = 512,
    learning_rate: Annotated[float, typer.Option(min=1e-7)] = 2e-4,
    seed: Annotated[int, typer.Option()] = 42,
    structure_share: Annotated[float, typer.Option(min=0.0, max=0.99)] = 0.125,
    simulated_share: Annotated[float, typer.Option(min=0.01, max=0.99)] = 0.5,
    measured_final_steps: Annotated[int, typer.Option(min=0)] = 2_000,
    conditioning_dropout: Annotated[float, typer.Option(min=0.0, max=1.0)] = CONDITIONING_DROPOUT,
    evaluate_every: Annotated[int, typer.Option(min=1)] = EVALUATE_EVERY,
    checkpoint_every: Annotated[int, typer.Option(min=1)] = CHECKPOINT_EVERY,
    checkpoint_minutes: Annotated[float, typer.Option(min=0.1)] = CHECKPOINT_MINUTES,
    stop_after: Annotated[int | None, typer.Option(min=2)] = None,
    stop_after_minutes: Annotated[float | None, typer.Option(min=0.1)] = None,
    resume: Annotated[
        bool, typer.Option(help="Resume from checkpoint if present; no-op if already finished.")
    ] = False,
    everything: Annotated[bool, typer.Option(help="Refit on everything (Kaggle only; refused locally).")] = False,
    device: Annotated[str | None, typer.Option(help="cuda or cpu.")] = None,
    workers: Annotated[int, typer.Option(min=1)] = HOLD_OUT_PROCESSES,
) -> None:
    """Train echo-free 10-adduct dual-store writer/judge (`ws-rtrd2z-10add`)."""
    app_settings: AppSettings = ctx.obj
    data = app_settings.data_dir
    chosen_device = torch.device(device) if device else default_device()
    decoders = StructureDecoderRepository(data)
    folder = decoders.directory / name

    if everything and not name.endswith(EVERYTHING_SUFFIX):
        raise typer.BadParameter(f"--everything refit name must end with {EVERYTHING_SUFFIX!r}, got {name!r}")
    if not everything and name.endswith(EVERYTHING_SUFFIX):
        raise typer.BadParameter(f"refuse saving non-everything model under {name!r}")

    if decoders.exists(name):
        if not resume:
            raise typer.BadParameter(f"decoder {name!r} already exists; choose another name or pass --resume")
        saved_desc = decoders._description(name)
        saved_everything = bool(saved_desc.get("trained_on_everything", False))
        if saved_everything != everything:
            raise typer.BadParameter(
                f"existing decoder {name!r} has trained_on_everything={saved_everything} != {everything}"
            )
        target_step = stop_after if stop_after is not None else steps
        saved_step = int((saved_desc.get("measurements") or [{}])[-1].get("step", 0))
        if saved_step >= target_step:
            typer.echo(
                f"Decoder {name!r} already completed at step {saved_step} >= {target_step}; exiting cleanly."
            )
            return
        raise typer.BadParameter(
            f"existing decoder {name!r} finished only at step {saved_step} < {target_step}; use a new name"
        )

    corpora = StructureCorpusRepository(data)
    fp_repo = FingerprintModelRepository(data)
    rte_repo = RoundTripEncoderRepository(data)
    fp_name, rte_name = _conditioner_names(everything, fp_network, rte_network)
    prior_meta = decoders.prior(prior) if decoders.exists(prior) else None
    corpus_name = prior_meta["corpus"] if prior_meta and "corpus" in prior_meta else None
    if corpus_name is None:
        raise typer.BadParameter(f"prior {prior!r} must name its corpus")

    _validate_release_inputs(
        data_dir=data,
        everything=everything,
        prior=prior,
        corpus_name=corpus_name,
        fp_name=fp_name,
        rte_name=rte_name,
        decoders=decoders,
        corpora=corpora,
        fp_repo=fp_repo,
        rte_repo=rte_repo,
    )

    resolved_direct_store = direct_store or (DIRECT_EVERYTHING_STORE if everything else DIRECT_STORE)
    records = SyntheticRecordRepository(data)
    direct_record_store = records.store(resolved_direct_store, local_scoring=not everything)
    nondirect_record_store = records.store(nondirect_store, local_scoring=not everything)
    direct_adducts = tuple(direct_record_store.manifest["grid"]["adducts"])
    nd_adducts = tuple(nondirect_record_store.manifest["grid"]["adducts"])
    if nd_adducts != NONDIRECT_ADDUCTS:
        raise typer.BadParameter(
            f"nondirect store {nondirect_store!r} adducts {nd_adducts} != expected {NONDIRECT_ADDUCTS}"
        )
    parsed_nd_chances = _parse_chances(nondirect_chances, len(nd_adducts))
    if set(direct_adducts) & set(nd_adducts):
        raise typer.BadParameter(
            f"direct store {resolved_direct_store!r} and nondirect store {nondirect_store!r} share adducts"
        )

    supplements: tuple[str, ...] = () if no_supplements else tuple(supplement or ["enveda-zenodo"])
    exposed: set[str] = set()
    if not everything:
        leaks_path = folder / LEAKS_FILE
        if not leaks_path.is_file():
            raise typer.BadParameter(f"missing {leaks_path}; run `python -m cli.writer_rtrd2z leaks {name}` first")
        exposed = set(json.loads(leaks_path.read_text(encoding="utf-8"))["left_out_of_the_curve"])

    base = _base_network_config(decoders, prior)
    streams = (
        MemoryStreamConfig(name="fp", tokens=STREAM_TOKENS, features=FINGERPRINT_STREAM_BITS),
        MemoryStreamConfig(name="rte", tokens=STREAM_TOKENS, features=RTE_STREAM_FEATURES),
    )
    network_config = base.model_copy(update={"streams": streams, "analog_stream": None})
    if reads_under_formula(network_config):
        raise RuntimeError("ws-rtrd2z-10add must stay strictly echo-free (`reads_under_formula == False`)")

    conditioning = (
        ConditioningConfig(stream="fp", dropout=conditioning_dropout, measured="read"),
        ConditioningConfig(stream="rte", dropout=conditioning_dropout, measured="calibrated"),
    )
    train_config = ReaderTrainingConfig(
        steps=steps,
        stop_after=stop_after,
        batch_size=batch_size,
        seed=seed,
        structure_share=structure_share,
        simulated_share=simulated_share,
        measured_final_steps=min(measured_final_steps, steps),
        learning_rate=learning_rate,
        warmup_steps=min(warmup_steps, steps // 2),
        cross_attention_zero_start=True,
        frozen_writer_steps=frozen_writer_steps,
        evaluate_every=evaluate_every,
        snapshot_every=10**9,
        checkpoint_every=checkpoint_every,
        checkpoint_minutes=checkpoint_minutes,
        conditioning=conditioning,
    )

    started = time.perf_counter()
    inputs = phase_b_inputs(
        app_settings,
        network_config,
        everything,
        source,
        started,
        corpora,
        corpus_name,
        supplements=supplements,
        known_only_supplements=bool(supplements),
        leave_out_training_copies=True,
        draw_empty_spectra=True,
        with_questions=False,
        load_external=False,
    )

    keyer = ConnectivityKeyer()
    corpus_keys = corpora.keys(corpus_name).astype(str)
    corpus_groups_orig = inputs.corpus.groups.copy()
    blocked_df = inputs.held_out
    blocked_keys: set[str] = set()
    blocked_conns: set[str] = set()
    if not everything:
        blocked_df, blocked_keys, blocked_conns = _blocked_targets(
            data, inputs.training_structures, inputs.held_out, workers
        )
        struct_conns = compute_connectivity_keys(list(inputs.structure_smiles), workers)
        keep_drawable = np.array(
            [
                str(inputs.structure_keys[int(idx)]) not in blocked_keys
                and (not struct_conns[int(idx)] or struct_conns[int(idx)] not in blocked_conns)
                for idx in inputs.pairs.drawable
            ],
            dtype=bool,
        )
        filtered_drawable = inputs.pairs.drawable[keep_drawable]
        corpus_conns = corpus_connectivity_keys(
            corpora.directory / corpus_name,
            corpus_keys,
            lambda: corpora.smiles(corpus_name),
            workers=workers,
        )
        blocked_corpus = np.isin(corpus_keys, list(blocked_keys)) | (
            np.isin(corpus_conns, list(blocked_conns)) if blocked_conns else False
        )
        corpus_groups_orig[blocked_corpus] = -1
        typer.echo(
            f"Zero-leak exclusions applied: {int(blocked_corpus.sum())} corpus rows masked; "
            f"{len(filtered_drawable)}/{len(inputs.pairs.drawable)} drawable measured structures kept."
        )
    else:
        filtered_drawable = inputs.pairs.drawable
        corpus_conns = np.zeros(0, dtype=str)
        struct_conns = []

    corpus = inputs.corpus.model_copy(update={"groups": corpus_groups_orig})
    all_measured_keys = set(inputs.training_structures[STRUCTURE_KEY].astype(str)) | {
        str(k) for k in inputs.structure_keys
    }
    sim_direct, counts_direct = simulated_pairs(
        direct_record_store,
        "held",
        corpus_keys,
        corpus.groups,
        corpora.summary(corpus_name)[CORPUS_GROUPS_KEY],
        all_measured_keys,
        blocked_df,
        network_config,
        processes=workers,
    )
    sim_nondirect, counts_nondirect = simulated_pairs(
        nondirect_record_store,
        "held",
        corpus_keys,
        corpus.groups,
        corpora.summary(corpus_name)[CORPUS_GROUPS_KEY],
        all_measured_keys,
        blocked_df,
        network_config,
        processes=workers,
    )
    typer.echo(f"Direct simulated ({resolved_direct_store}): {counts_direct}")
    typer.echo(f"Nondirect simulated ({nondirect_store}): {counts_nondirect}")

    leak_report: dict[str, dict[str, int]] = {}
    if not everything:
        leak_report = _assert_zero_leak(
            blocked_keys=blocked_keys,
            blocked_conns=blocked_conns,
            drawable_keys=[str(inputs.structure_keys[int(i)]) for i in filtered_drawable],
            drawable_conns=[struct_conns[int(i)] for i in filtered_drawable],
            corpus_keys=corpus_keys,
            corpus_conns=corpus_conns,
            corpus_groups=corpus.groups,
            sim_direct_rows=sim_direct.corpus_rows,
            sim_nondirect_rows=sim_nondirect.corpus_rows,
        )

    checkpoints_dir = decoders.checkpoint_directory(name)
    vectors = _compute_structure_vectors(
        rte_repo=rte_repo,
        rte_name=rte_name,
        structure_keys=inputs.structure_keys,
        structure_smiles=list(inputs.structure_smiles),
        device=chosen_device,
        local_scoring=not everything,
        workers=workers,
        cache_path=checkpoints_dir / VECTORS_FILE,
    )
    arrays = inputs.pairs.peak_arrays
    adducts = np.asarray(network_config.adducts, dtype=object)[arrays.adduct_codes]
    masses = masses_of(list(inputs.structure_smiles))
    pairs: MeasuredPairs = inputs.pairs.model_copy(
        update={
            "drawable": filtered_drawable,
            "domains": chemistry_domain_codes(data, inputs.training_structures, inputs.structure_keys),
            "formula_ion_mzs": ions_of(masses[inputs.structure_codes], adducts.tolist()),
            "structure_vectors": {"rte": vectors},
        }
    )

    fp_reader = frozen_reader(data, "fp", fp_name, chosen_device, local_scoring=not everything)
    rte_reader = frozen_reader(data, "rte", rte_name, chosen_device, local_scoring=not everything)
    held = None if everything else _held_rows(inputs, pairs, network_config, exposed, keyer, source=source)
    cal = _calibration(
        folder=folder,
        rte_repo=rte_repo,
        rte_name=rte_name,
        rte_reader=rte_reader,
        inputs=inputs,
        pairs=pairs,
        held=held,
        vectors=vectors,
        device=chosen_device,
        everything=everything,
        twin_calibration_path=twin_calibration,
        decoders=decoders,
        name=name,
    )
    rte_reader = rte_reader.model_copy(update={"calibration": cal})
    conditioners = {"fp": fp_reader, "rte": rte_reader}

    direct_chances = tuple(measured_adduct_chances(pairs, sim_direct.adduct_codes).tolist())
    dual_simulated = DualSimulatedPairs(
        sources=(
            SimulatedMixSource(
                name=resolved_direct_store,
                pairs=sim_direct,
                weight=1.0 - nondirect_weight,
                adduct_chances=direct_chances,
            ),
            SimulatedMixSource(
                name=nondirect_store,
                pairs=sim_nondirect,
                weight=nondirect_weight,
                adduct_chances=parsed_nd_chances,
            ),
        )
    )

    torch.manual_seed(seed)
    prior_net = decoders.load(prior, torch.device("cpu"))
    network = StructureDecoderNetwork(network_config)
    network.load_state_dict(prior_writer_state(prior_net), strict=False)
    checkpoints = TrainingCheckpointRepository(checkpoints_dir)
    identity = {
        "network": network_config.model_dump(mode="json"),
        "inputs": {
            "entry": ENTRY,
            "prior": prior,
            "corpus": corpus_name,
            "fp": fp_name,
            "rte": rte_name,
            "direct_store": resolved_direct_store,
            "direct_sha256": records.content_hash(resolved_direct_store),
            "nondirect_store": nondirect_store,
            "nondirect_sha256": records.content_hash(nondirect_store),
            "nondirect_weight": nondirect_weight,
            "nondirect_chances": list(parsed_nd_chances),
            "supplements": list(supplements),
            "everything": everything,
        },
    }
    trainer = GroupedDecoderTrainer(train_config, chosen_device, checkpoints, identity)

    def keep(current: StructureDecoderNetwork, measurements: list[DecoderMeasurement]) -> None:
        step = measurements[-1].step
        loss = measurements[-1].training_loss
        cells: dict[str, dict[str, float]] = {}
        if held is not None:
            with_peaks, alone = held_nats(current, held, chosen_device, conditioners)
            cells = cell_readings(with_peaks, alone, held)
            tmp_nats = folder / f".nats-{step:06d}.partial.npz"
            np.savez(
                tmp_nats,
                keys=held.keys,
                cells=np.array([c[0] for c in held.cells]),
                with_peaks=with_peaks,
                alone=alone,
            )
            tmp_nats.replace(folder / f"nats-{step:06d}.npz")
            typer.echo(
                f"step {step} held nats: "
                + ", ".join(f"{c} {v['with_peaks']:.3f} (worth {v['worth']:.3f})" for c, v in cells.items())
            )
        _append_curve_row(folder, step, loss, cells, time.perf_counter() - started)

    trained_net, measurements = trainer.train(
        network,
        pairs,
        corpus,
        keep=keep,
        simulated=dual_simulated,
        resume=resume and checkpoints.exists(),
        stop_after_minutes=stop_after_minutes,
        conditioners=conditioners,
    )
    if trainer.stopped:
        typer.echo(
            f"Paused at checkpoint step {trainer.last_step} for {name!r}; exiting {RESUME_EXIT_CODE} to resume"
        )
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
    supp_paths = {lib: supplement_path(data, lib) for lib in supplements}
    provenance = trained_from(inputs.repository.train_path, supp_paths)
    reader_meta = {
        "entry": ENTRY,
        "code": code_version(Path(__file__).resolve().parent.parent),
        "prior": prior,
        "prior_trained_on_everything": decoders.trained_on_everything(prior),
        "corpus": corpus_name,
        "config": train_config.model_dump(mode="json"),
        **({"supplements": inputs.supplement_counts, "supplement_known_only": True} if supplements else {}),
        "simulated": {
            "store": resolved_direct_store,
            "table": "held",
            "mix": [
                {
                    "store": resolved_direct_store,
                    "table": "held",
                    "store_sha256": records.content_hash(resolved_direct_store),
                    "weight": 1.0 - nondirect_weight,
                    "records": len(sim_direct.corpus_rows),
                    "adducts": list(direct_adducts),
                    "adduct_chances": list(direct_chances),
                },
                {
                    "store": nondirect_store,
                    "table": "held",
                    "store_sha256": records.content_hash(nondirect_store),
                    "weight": nondirect_weight,
                    "records": len(sim_nondirect.corpus_rows),
                    "adducts": list(nd_adducts),
                    "adduct_chances": list(parsed_nd_chances),
                },
            ],
        },
        CONDITIONERS_KEY: {"fp": fp_name, "rte": rte_name},
        "calibration": {"encoder": rte_name, **cal.summary()},
        **({"zero_leak_assert": leak_report} if leak_report else {}),
    }
    decoders.save(
        name,
        trained_net,
        schedule,
        measurements,
        everything,
        reader=reader_meta,
        trained_from=provenance,
    )
    typer.echo(
        f"Saved {name!r} to {folder} in {time.perf_counter() - started:.0f} s. "
        f"Run `uv run decoder connections {name}` next."
    )


@app.callback()
def writer_rtrd2z(ctx: typer.Context) -> None:
    configure_logging()
    if ctx.obj is None:
        ctx.obj = AppSettings()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
