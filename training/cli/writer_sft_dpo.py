"""CASMI writer sft dpo."""

from __future__ import annotations

import json
import multiprocessing as mp
import shutil
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
import typer

from cli.decoder import default_device
from cli.writer_analog import _bank_known_connectivity_keys, _load_calibration
from cli.writer_sweep import ions_of, masses_of
from src.candidates.structure_table import structure_table
from src.chem.adduct import TEST_ADDUCTS
from src.chem.connectivity_key import CONNECTIVITY_KEY_VERSION, ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.common.content_hash import file_sha256
from src.common.log import configure_logging
from src.common.settings import AppSettings
from src.decoder.analog_bank import compute_connectivity_keys
from src.decoder.conditioning import calibrated_vectors
from src.decoder.datamodels import FormulaHypothesis
from src.decoder.repository.analog_bank_repository import AnalogBankRepository
from src.decoder.repository.structure_decoder_repository import StructureDecoderRepository
from src.decoder.sft_dpo import (
    DpoGroupRecord,
    RolloutConfig,
    ValidationExclusions,
    load_rollout_shards,
    retrieve_with_indices,
    rollout_worker_run,
    save_rollout_shard,
    verify_zero_leak,
)
from src.decoder.structure_tokens import StructureVocabulary, structure_description
from src.decoder.trainer import training_autocast_dtype
from src.evaluation.b_panel import PANEL_NAME
from src.evaluation.datamodels import TuningExamConfig
from src.evaluation.tuning_exam import TuningExamSplitter
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE, NoveltyProtocol, NoveltySplitter
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.scorer import RoundTripScorer
from src.spectra.peak_arrays import spectra_without_peaks, training_peak_arrays
from src.spectra.repository.competition_data_repository import (
    SMILES,
    SOURCE,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)

ENTRY = "EXP-writer-sft-dpo"
DEFAULT_PARENT = "wr1-analog-rag-v2"
DEFAULT_OUTPUT = "wr1-sft-dpo"
VERIFIED_LEAK_RECEIPT_FILENAME = "verified_zero_leak.json"


def _scratch_dir(data_dir: Path, name: str) -> Path:
    return data_dir / "scratch" / name


def _write_json_atomic(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.partial")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _rollout_shard_hashes(rollout_dir: Path) -> dict[str, str]:
    return {p.name: file_sha256(p) for p in sorted(rollout_dir.glob("shard_*.pt"))}


def _write_verified_zero_leak_receipt(
    rollout_dir: Path, exclusions_path: Path, groups: Sequence[DpoGroupRecord]
) -> Path:
    unique_smiles = len(
        dict.fromkeys([g.truth_smiles for g in groups] + [smi for g in groups for smi in g.neg_smiles])
    )
    payload = {
        "connectivity_key_version": CONNECTIVITY_KEY_VERSION,
        "exclusions_sha256": file_sha256(exclusions_path),
        "shard_hashes": _rollout_shard_hashes(rollout_dir),
        "total_groups": len(groups),
        "unique_smiles": unique_smiles,
    }
    return _write_json_atomic(rollout_dir / VERIFIED_LEAK_RECEIPT_FILENAME, payload)


def has_verified_zero_leak_receipt(rollout_dir: Path, exclusions_path: Path) -> bool:
    """Return True iff `verified_zero_leak.json` matches every shard and `exclusions.json` byte-for-byte."""
    receipt_path = rollout_dir / VERIFIED_LEAK_RECEIPT_FILENAME
    if not receipt_path.is_file() or not exclusions_path.is_file():
        return False
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if payload.get("connectivity_key_version") != CONNECTIVITY_KEY_VERSION:
        return False
    if payload.get("exclusions_sha256") != file_sha256(exclusions_path):
        return False
    expected_hashes = payload.get("shard_hashes")
    if not isinstance(expected_hashes, dict) or not expected_hashes:
        return False
    return expected_hashes == _rollout_shard_hashes(rollout_dir)


def _summarize_rollout_groups(
    groups: Sequence[DpoGroupRecord],
    *,
    parent: str,
    config_payload: dict[str, Any] | None,
    elapsed_seconds: float,
) -> dict[str, Any]:
    return {
        "entry": ENTRY,
        "parent": parent,
        "config": config_payload,
        "total_groups": len(groups),
        "missed_top1": sum(1 for g in groups if g.truth_beam_rank != 1),
        "missed_beam": sum(1 for g in groups if g.truth_beam_rank == 0),
        "mean_negatives": float(np.mean([len(g.neg_smiles) for g in groups])) if groups else 0.0,
        "mean_max_tanimoto": float(np.mean([max(g.neg_tanimotos) for g in groups if g.neg_tanimotos]))
        if groups
        else 0.0,
        "missing_fp_vectors": sum(1 for g in groups if g.fp_vector is None),
        "missing_rte_vectors": sum(1 for g in groups if g.rte_vector is None),
        "missing_action_masks": sum(1 for g in groups if g.packed_action_masks is None),
        "seconds": round(elapsed_seconds, 1),
    }


def build_validation_exclusions(
    data_dir: Path,
    adducts: Sequence[str],
    *,
    known_conns: dict[str, str] | None = None,
    workers: int = 4,
) -> ValidationExclusions:
    """Build exact hard-exclusion sets covering `enveda-np-examples`, `tuning_keys`, ALL `b-panel-v1` `{0..4}`,
    `held-250`, and `s-timstof-fit` (`fresh-250`), plus ALL their RDKit tautomer-canonical connectivity keys."""
    repo = CompetitionDataRepository(data_dir)
    train = repo.read_training_structures()
    train_adducts = repo.read_training_adducts()
    keyer = ConnectivityKeyer()

    # Exact parity with phase_b_inputs & TuningExamSplitter: exclude enveda-np-examples AND its 15 tautomer twins.
    splits = NoveltySplitter(keyer, DEFAULT_HELD_OUT_SOURCE).split(
        train, structure_table(train), [NoveltyProtocol.P2], None
    )
    lib_rows = np.sort(splits[NoveltyProtocol.P2].library_rows)
    tuning_keys = {
        str(k)
        for net_adds in (adducts, TEST_ADDUCTS)
        for k in TuningExamSplitter(keyer, TuningExamConfig(), network_adducts=net_adds).tuning_structure_keys(
            train, train_adducts, lib_rows
        )
    }

    roster_path = data_dir / "validation" / PANEL_NAME / "roster.parquet"
    if not roster_path.is_file():
        raise FileNotFoundError(f"missing {roster_path} needed for hard zero-leak exclusions")
    roster = pd.read_parquet(roster_path)

    sfit_path = data_dir / "validation" / "runs" / "FF-NP-ORG" / "s-timstof-fit.nowhere" / "kept_molecules.parquet"
    if not sfit_path.is_file():
        raise FileNotFoundError(f"missing {sfit_path} needed for fresh-250 exclusions")
    sfit = pd.read_parquet(sfit_path)

    ex_mask = train[SOURCE].to_numpy() == DEFAULT_HELD_OUT_SOURCE
    excl_skeys = (
        set(train.loc[ex_mask, STRUCTURE_KEY].astype(str))
        | set(roster["answer_inchikey14"].astype(str))
        | set(sfit["true_structure_key"].astype(str))
        | tuning_keys
    )
    excl_skeys.discard("")

    excl_smiles = list(
        dict.fromkeys(
            list(train.loc[ex_mask, SMILES].astype(str))
            + list(roster["answer_smiles"].astype(str))
            + list(sfit["true_smiles"].astype(str))
            + list(train.loc[train[STRUCTURE_KEY].isin(tuning_keys), SMILES].astype(str))
        )
    )
    computed_conns = compute_connectivity_keys(excl_smiles, workers=workers, known=known_conns)
    excl_conns = {c for c in computed_conns if c}
    excl_conns |= {str(c) for c in roster["answer_key"].astype(str) if str(c)}

    # Guard against unkeyed entries leaving gaps.
    return ValidationExclusions(
        structure_keys=frozenset(excl_skeys),
        connectivity_keys=frozenset(excl_conns),
    )


def _describe_and_encode_chunk(
    task: tuple[list[str], tuple[str, ...], int],
) -> list[tuple[str, list[int], list[int], int] | None]:
    """Worker computing lightweight `(canonical_smiles, tokens_list, heavy_atoms, hydrogens)` tuples."""
    smiles_chunk, vocab_tokens, max_tokens = task
    vocab = StructureVocabulary(vocab_tokens)
    known_tokens = set(vocab_tokens)
    out: list[tuple[str, list[int], list[int], int] | None] = []
    for smi in smiles_chunk:
        desc = structure_description(smi)
        if (
            desc is None
            or len(desc.tokens) > max_tokens
            or not known_tokens.issuperset(desc.tokens)
            or FormulaHypothesis.of_structure(desc.smiles) is None
        ):
            out.append(None)
            continue
        out.append((desc.smiles, list(vocab.numbers(desc)), list(desc.heavy_atoms), int(desc.hydrogens)))
    return out


def _parallel_encoded_structures(
    smiles: Sequence[str], vocab_tokens: Sequence[str], max_tokens: int, workers: int = 4
) -> list[tuple[str, list[int], list[int], int] | None]:
    """Spawn-safe parallel structure validation/tokenization returning compact tuples (avoids CUDA/Arrow fork traps)."""
    items = list(smiles)
    vocab_tuple = tuple(vocab_tokens)
    if workers <= 1 or len(items) < 2_000:
        return _describe_and_encode_chunk((items, vocab_tuple, max_tokens))
    chunk_size = min(5_000, max(1, (len(items) + workers - 1) // workers))
    tasks = [(items[i : i + chunk_size], vocab_tuple, max_tokens) for i in range(0, len(items), chunk_size)]
    with mp.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_describe_and_encode_chunk, tasks)
    return [row for part in parts for row in part]


def _load_or_build_exclusions(
    *,
    data_dir: Path,
    adducts: Sequence[str],
    exclusions_path: Path,
    known_conns: dict[str, str] | None = None,
    workers: int = 4,
    allow_cache: bool = True,
) -> ValidationExclusions:
    """Load verified cached exclusions (`exclusions.json`) if adducts match, else compute & persist atomically."""
    if allow_cache and exclusions_path.is_file():
        payload = json.loads(exclusions_path.read_text(encoding="utf-8"))
        if list(payload.get("adducts", [])) == list(adducts):
            excl = ValidationExclusions(
                structure_keys=frozenset(payload["structure_keys"]),
                connectivity_keys=frozenset(payload["connectivity_keys"]),
            )
            typer.echo(
                f"Loaded cached exclusions ({len(excl.structure_keys)} structure_keys, "
                f"{len(excl.connectivity_keys)} connectivity_keys) from {exclusions_path}"
            )
            return excl
    excl = build_validation_exclusions(data_dir, adducts, known_conns=known_conns, workers=workers)
    _write_json_atomic(
        exclusions_path,
        {
            "adducts": list(adducts),
            "structure_keys": sorted(excl.structure_keys),
            "connectivity_keys": sorted(excl.connectivity_keys),
        },
    )
    return excl


def _select_rollout_queries(
    *,
    data_dir: Path,
    network_config,
    exclusions: ValidationExclusions,
    rollout_cfg: RolloutConfig,
    known_conns: dict[str, str],
    workers: int,
) -> pd.DataFrame:
    """Select strictly leak-free `(row, structure_key, connectivity_key, smiles, source, adduct_code)` queries."""
    repo = CompetitionDataRepository(data_dir)
    train = repo.read_training_structures()
    train_adducts = repo.read_training_adducts()
    adduct_to_code = {a: idx for idx, a in enumerate(network_config.adducts)}
    allowed_adducts = set(network_config.adducts)

    skeys_list = train[STRUCTURE_KEY].astype(str).tolist()
    smiles_list = train[SMILES].astype(str).tolist()
    sources_list = train[SOURCE].astype(str).tolist()
    adducts_list = [str(a) for a in train_adducts]

    candidate_rows = np.array(
        [
            idx
            for idx, (adduct, sk) in enumerate(zip(adducts_list, skeys_list, strict=True))
            if adduct in allowed_adducts and sk not in exclusions.structure_keys
        ],
        dtype=np.int64,
    )
    rng = np.random.default_rng(rollout_cfg.seed)
    rng.shuffle(candidate_rows)

    # Pick one deterministic random representative row per structure_key before expensive RDKit/peak work.
    chosen_row_by_skey: dict[str, int] = {}
    for row in candidate_rows.tolist():
        sk = skeys_list[row]
        if sk not in chosen_row_by_skey:
            chosen_row_by_skey[sk] = row

    org_rows = [r for r in chosen_row_by_skey.values() if sources_list[r] == "enveda-180"]
    pub_rows = [r for r in chosen_row_by_skey.values() if sources_list[r] != "enveda-180"]
    target_org = round(rollout_cfg.num_queries * rollout_cfg.organizer_share)
    target_pub = rollout_cfg.num_queries - target_org
    # Take 1.4x headroom per domain to absorb length/tautomer/low-fragment filtering cleanly.
    org_cap = min(len(org_rows), max(target_org + 500, int(target_org * 1.4) + 500))
    pub_cap = min(len(pub_rows), max(target_pub + 500, int(target_pub * 1.4) + 500))
    pool_rows = sorted(org_rows[:org_cap] + pub_rows[:pub_cap])

    u_smiles = [smiles_list[r] for r in pool_rows]
    typer.echo(
        f"Rollout query prep: computing connectivity keys for {len(u_smiles)} sampled candidate structures..."
    )
    u_conns = compute_connectivity_keys(u_smiles, workers=workers, known=known_conns)
    typer.echo(f"Rollout query prep: describing & encoding {len(u_smiles)} SMILES with spawn workers={workers}...")
    encoded = _parallel_encoded_structures(
        u_smiles, network_config.vocabulary, network_config.max_tokens, workers=workers
    )

    seen_conns: set[str] = set()
    kept_meta: dict[int, tuple[str, str, list[int], list[int], int]] = {}
    for row, enc, ckey in zip(pool_rows, encoded, u_conns, strict=True):
        if enc is None or not ckey or ckey in exclusions.connectivity_keys or ckey in seen_conns:
            continue
        seen_conns.add(ckey)
        kept_meta[row] = (ckey, enc[0], enc[1], enc[2], enc[3])

    selected_rows = sorted(kept_meta.keys())
    typer.echo(f"Rollout query prep: reading peaks for {len(selected_rows)} candidate rows from train.parquet...")
    peaks = training_peak_arrays(
        repo.iter_training_peak_batches(),
        network_config.peak_reading,
        np.asarray(selected_rows, dtype=np.int64),
    )
    non_empty = ~spectra_without_peaks(peaks)
    frag_counts = (
        (peaks.intensities > 0)
        & (peaks.mzs <= peaks.precursor_mzs[:, None] - network_config.preprocessing.precursor_margin)
    ).sum(axis=1)
    good = non_empty & (frag_counts >= rollout_cfg.min_fragment_peaks)
    good_indices = np.flatnonzero(good)

    records = []
    for idx in good_indices.tolist():
        row = int(peaks.rows[idx])
        ckey, can_smi, toks_list, ha_list, hy = kept_meta[row]
        adduct = adducts_list[row]
        records.append(
            {
                "row": row,
                "peak_idx": idx,
                "structure_key": skeys_list[row],
                "connectivity_key": ckey,
                "source": sources_list[row],
                "adduct": adduct,
                "adduct_code": adduct_to_code[adduct],
                "precursor_mz": float(peaks.precursor_mzs[idx]),
                "mzs": peaks.mzs[idx],
                "intensities": peaks.intensities[idx],
                "truth_smiles": can_smi,
                "truth_tokens": toks_list,
                "heavy_atoms": ha_list,
                "hydrogens": hy,
            }
        )
    df = pd.DataFrame(records)
    org_df = df[df["source"] == "enveda-180"]
    pub_df = df[df["source"] != "enveda-180"]
    n_org = min(target_org, len(org_df))
    n_pub = min(rollout_cfg.num_queries - n_org, len(pub_df))
    if n_org + n_pub < rollout_cfg.num_queries:
        n_org += min(rollout_cfg.num_queries - n_org - n_pub, len(org_df) - n_org)

    org_sample = org_df.sample(n=n_org, random_state=rollout_cfg.seed) if n_org > 0 else org_df.iloc[:0]
    pub_sample = pub_df.sample(n=n_pub, random_state=rollout_cfg.seed + 1) if n_pub > 0 else pub_df.iloc[:0]
    sampled = pd.concat([org_sample, pub_sample], ignore_index=True)
    sampled = sampled.sample(frac=1.0, random_state=rollout_cfg.seed + 2).reset_index(drop=True)
    typer.echo(
        f"Selected {len(sampled)} leak-free rollout queries (organizer={len(org_sample)}, public={len(pub_sample)})"
    )
    return sampled


@app.command("audit-exclusions")
def audit_exclusions(
    ctx: typer.Context,
    parent: Annotated[str, typer.Option()] = DEFAULT_PARENT,
    workers: Annotated[int, typer.Option(min=1)] = 4,
) -> None:
    """Verify and report strict validation/tuning/tautomer exclusion counts without touching GPUs."""
    app_settings: AppSettings = ctx.obj
    data = app_settings.data_dir
    decoders = StructureDecoderRepository(data)
    if decoders.trained_on_everything(parent):
        raise typer.BadParameter(f"parent {parent!r} trained on everything")
    net_cfg = decoders.network_config(parent)
    bank_name = decoders.analog_bank(parent)
    if bank_name:
        known = _bank_known_connectivity_keys(
            AnalogBankRepository(data).load(bank_name, include_smiles=True, include_catalog=True)
        )
    else:
        known = {}
    exclusions = build_validation_exclusions(data, net_cfg.adducts, known_conns=known, workers=workers)
    typer.echo(
        f"Exclusions verified: structure_keys={len(exclusions.structure_keys)}, "
        f"connectivity_keys={len(exclusions.connectivity_keys)}"
    )


def _prepare_rollout_table(
    *,
    data: Path,
    decoders: StructureDecoderRepository,
    name: str,
    parent: str,
    cfg: RolloutConfig,
    resume: bool,
    workers: int,
) -> tuple[pd.DataFrame, ValidationExclusions, Path]:
    """Ensure verified `exclusions.json` and `queries.parquet` exist cleanly (CPU-only, zero GPU needed)."""
    net_cfg = decoders.network_config(parent)
    rollout_dir = _scratch_dir(data, name) / "rollouts"
    exclusions_path = rollout_dir / "exclusions.json"
    manifest_path = rollout_dir / "manifest.json"
    meta_path = rollout_dir / "rollout_meta.json"
    query_table_path = rollout_dir / "queries.parquet"
    query_cfg_meta = {
        k: v
        for k, v in cfg.model_dump(mode="json").items()
        if k in {"num_queries", "organizer_share", "min_fragment_peaks", "seed"}
    }
    expected_meta = {
        "parent": parent,
        "parent_weights_sha256": decoders.weights_hash(parent),
        "query_config": query_cfg_meta,
    }

    if not resume and rollout_dir.is_dir():
        stale_files = [
            *rollout_dir.glob("shard_*"),
            exclusions_path,
            manifest_path,
            rollout_dir / VERIFIED_LEAK_RECEIPT_FILENAME,
            meta_path,
            query_table_path,
            query_table_path.with_name(f"{query_table_path.name}.partial"),
        ]
        for stale in stale_files:
            stale.unlink(missing_ok=True)

    known_conns: dict[str, str] = {}
    need_build_excl = not (resume and exclusions_path.is_file())
    need_select = not (resume and query_table_path.is_file())
    if need_build_excl or need_select:
        bank_name = decoders.analog_bank(parent)
        if bank_name:
            known_conns = _bank_known_connectivity_keys(
                AnalogBankRepository(data).load(bank_name, include_smiles=True, include_catalog=True)
            )

    exclusions = _load_or_build_exclusions(
        data_dir=data,
        adducts=net_cfg.adducts,
        exclusions_path=exclusions_path,
        known_conns=known_conns,
        workers=workers,
        allow_cache=resume,
    )
    typer.echo(
        f"Rollout exclusions ready: structure_keys={len(exclusions.structure_keys)}, "
        f"connectivity_keys={len(exclusions.connectivity_keys)}"
    )

    if resume and query_table_path.is_file():
        if meta_path.is_file():
            saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if saved_meta != expected_meta:
                raise ValueError(
                    f"Rollout resume mismatch against {meta_path}: pass --no-resume or match settings/parent"
                )
        queries_df = pd.read_parquet(query_table_path)
        typer.echo(f"Loaded persisted rollout query table ({len(queries_df)} queries) from {query_table_path}")
    else:
        queries_df = _select_rollout_queries(
            data_dir=data,
            network_config=net_cfg,
            exclusions=exclusions,
            rollout_cfg=cfg,
            known_conns=known_conns,
            workers=workers,
        )
        rollout_dir.mkdir(parents=True, exist_ok=True)
        tmp_pq = query_table_path.with_name(f"{query_table_path.name}.partial")
        queries_df.to_parquet(tmp_pq, index=False)
        tmp_pq.replace(query_table_path)
        _write_json_atomic(meta_path, expected_meta)

    leak_skeys = set(queries_df["structure_key"].astype(str)) & exclusions.structure_keys
    leak_conns = set(queries_df["connectivity_key"].astype(str)) & exclusions.connectivity_keys
    if leak_skeys or leak_conns:
        raise RuntimeError(f"Query selection leak detected: skeys={len(leak_skeys)}, conns={len(leak_conns)}")
    return queries_df, exclusions, rollout_dir


@app.command("prepare-queries")
def prepare_queries(
    ctx: typer.Context,
    name: Annotated[str, typer.Option()] = DEFAULT_OUTPUT,
    parent: Annotated[str, typer.Option()] = DEFAULT_PARENT,
    num_queries: Annotated[int, typer.Option(min=10)] = 24_000,
    beam_width: Annotated[int, typer.Option(min=2)] = 16,
    finished_per_beam_place: Annotated[int, typer.Option(min=1)] = 2,
    max_negatives: Annotated[int, typer.Option(min=1)] = 6,
    hard_tanimoto: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.4,
    chunk_size: Annotated[int, typer.Option(min=10)] = 1_000,
    beam_workers: Annotated[int, typer.Option(min=1, max=16)] = 2,
    calibrate_queries: Annotated[bool, typer.Option()] = True,
    precompute_masks: Annotated[bool, typer.Option()] = True,
    seed: Annotated[int, typer.Option()] = 20261211,
    resume: Annotated[bool, typer.Option()] = True,
    workers: Annotated[int, typer.Option(min=1)] = 6,
) -> None:
    """CPU-only preparation of `exclusions.json`, `queries.parquet`, and `rollout_meta.json`."""
    app_settings: AppSettings = ctx.obj
    data = app_settings.data_dir
    decoders = StructureDecoderRepository(data)
    if decoders.trained_on_everything(parent):
        raise typer.BadParameter(f"refusing --everything parent {parent!r} for local DPO query prep")
    cfg = RolloutConfig(
        num_queries=num_queries,
        beam_width=beam_width,
        finished_per_beam_place=finished_per_beam_place,
        max_negatives=max_negatives,
        hard_tanimoto_threshold=hard_tanimoto,
        chunk_size=chunk_size,
        beam_workers=beam_workers,
        seed=seed,
        calibrate_queries=calibrate_queries,
        precompute_action_masks=precompute_masks,
    )
    queries_df, _, rollout_dir = _prepare_rollout_table(
        data=data, decoders=decoders, name=name, parent=parent, cfg=cfg, resume=resume, workers=workers
    )
    typer.echo(f"Prepared {len(queries_df)} queries cleanly in {rollout_dir}")


@app.command()
def rollout(
    ctx: typer.Context,
    name: Annotated[str, typer.Option()] = DEFAULT_OUTPUT,
    parent: Annotated[str, typer.Option()] = DEFAULT_PARENT,
    num_queries: Annotated[int, typer.Option(min=10)] = 24_000,
    beam_width: Annotated[int, typer.Option(min=2)] = 16,
    finished_per_beam_place: Annotated[int, typer.Option(min=1)] = 2,
    max_negatives: Annotated[int, typer.Option(min=1)] = 6,
    hard_tanimoto: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.4,
    chunk_size: Annotated[int, typer.Option(min=10)] = 1_000,
    beam_workers: Annotated[int, typer.Option(min=1, max=16)] = 2,
    calibrate_queries: Annotated[bool, typer.Option()] = True,
    precompute_masks: Annotated[bool, typer.Option()] = True,
    seed: Annotated[int, typer.Option()] = 20261211,
    resume: Annotated[bool, typer.Option()] = True,
    device: Annotated[str | None, typer.Option()] = None,
    workers: Annotated[int, typer.Option(min=1)] = 6,
) -> None:
    """Generate leak-free offline beam rollouts & hard negatives in resumable chunks."""
    app_settings: AppSettings = ctx.obj
    data = app_settings.data_dir
    chosen_device = torch.device(device) if device else default_device()
    decoders = StructureDecoderRepository(data)
    if decoders.trained_on_everything(parent):
        raise typer.BadParameter(f"refusing --everything parent {parent!r} for local DPO rollouts")

    started = time.perf_counter()
    cfg = RolloutConfig(
        num_queries=num_queries,
        beam_width=beam_width,
        finished_per_beam_place=finished_per_beam_place,
        max_negatives=max_negatives,
        hard_tanimoto_threshold=hard_tanimoto,
        chunk_size=chunk_size,
        beam_workers=beam_workers,
        seed=seed,
        calibrate_queries=calibrate_queries,
        precompute_action_masks=precompute_masks,
    )
    queries_df, exclusions, rollout_dir = _prepare_rollout_table(
        data=data, decoders=decoders, name=name, parent=parent, cfg=cfg, resume=resume, workers=workers
    )
    manifest_path = rollout_dir / "manifest.json"
    num_chunks = (len(queries_df) + chunk_size - 1) // chunk_size
    missing_chunks = [
        c for c in range(num_chunks) if not (resume and (rollout_dir / f"shard_{c:05d}.pt").is_file())
    ]
    if not missing_chunks:
        typer.echo(f"All {num_chunks} rollout shards already present in {rollout_dir}; skipping GPU rollout pass.")
        exclusions_path = rollout_dir / "exclusions.json"
        if not manifest_path.is_file() or not has_verified_zero_leak_receipt(rollout_dir, exclusions_path):
            all_groups = load_rollout_shards(rollout_dir)
            verify_zero_leak(all_groups, exclusions, recheck_connectivity=True, workers=workers)
            _write_verified_zero_leak_receipt(rollout_dir, exclusions_path, all_groups)
            summary = _summarize_rollout_groups(
                all_groups,
                parent=parent,
                config_payload=cfg.model_dump(mode="json"),
                elapsed_seconds=time.perf_counter() - started,
            )
            _write_json_atomic(manifest_path, summary)
        return

    network = decoders.load(parent, chosen_device)
    net_cfg = network.config
    connections = decoders.connections(parent)
    if net_cfg.analog_stream is not None and network.analog_retriever is None:
        raise typer.BadParameter(f"parent {parent!r} needs an analog retriever")

    calibration = None
    truth_rte_vecs: np.ndarray | None = None
    if calibrate_queries:
        typer.echo(
            f"Encoding truth RTE vectors for {len(queries_df)} queries ({len(missing_chunks)} missing shards)..."
        )
        reader_meta = decoders.reader_training(parent) or {}
        cal_run = reader_meta.get("calibration_run") or "writer-sweep-s1"
        calibration = _load_calibration(data, cal_run)
        bank = network.analog_retriever.bank if network.analog_retriever else None
        enc_name = bank.manifest["encoder_network"] if bank else decoders.conditioners(parent)["rte"]
        rte_net = RoundTripEncoderRepository(data).load(enc_name, chosen_device, local_scoring=True).eval()
        scorer = RoundTripScorer(
            StructureFingerprinter(
                radius=rte_net.config.reader.fingerprint_radius,
                size=rte_net.config.reader.fingerprint_size,
                cache_size=0,
            ),
            rte_net,
            chosen_device,
        )
        from src.decoder.analog_bank import parallel_structure_vectors

        truth_rte_vecs = parallel_structure_vectors(
            scorer, queries_df["truth_smiles"].astype(str).tolist(), workers=workers
        ).astype(np.float32)
        del rte_net, scorer
        if chosen_device.type == "cuda":
            torch.cuda.empty_cache()

    restricted_retriever = (
        network.analog_retriever.restricted_to(
            excluded_structure_keys=exclusions.structure_keys,
            excluded_connectivity_keys=exclusions.connectivity_keys,
        )
        if network.analog_retriever is not None
        else None
    )
    conditioners = getattr(network, "conditioners", {})

    exclusions_dict = {
        "structure_keys": list(exclusions.structure_keys),
        "connectivity_keys": list(exclusions.connectivity_keys),
    }
    net_cfg_dict = net_cfg.model_dump(mode="json")
    conn_list = [list(c) for c in connections]

    pool = None
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    weights_path_str = str(decoders.weights_path(parent))
    if beam_workers > 1:
        temp_dir = tempfile.TemporaryDirectory(prefix="sft_dpo_weights_")
        staged_weights = Path(temp_dir.name) / "parent_weights.pt"
        shutil.copy2(weights_path_str, staged_weights)
        weights_path_str = str(staged_weights)
        pool = mp.get_context("spawn").Pool(processes=beam_workers)

    total_saved = 0
    try:
        for chunk_idx in missing_chunks:
            shard_path = rollout_dir / f"shard_{chunk_idx:05d}.pt"

            c_start = chunk_idx * chunk_size
            c_end = min(c_start + chunk_size, len(queries_df))
            sub = queries_df.iloc[c_start:c_end].reset_index(drop=True)

            mzs_np = np.stack([np.asarray(x, dtype=np.float32) for x in sub["mzs"]])
            int_np = np.stack([np.asarray(x, dtype=np.float32) for x in sub["intensities"]])
            prec_np = sub["precursor_mz"].to_numpy(dtype=np.float32)
            add_np = sub["adduct_code"].to_numpy(dtype=np.int64)
            add_strs = [net_cfg.adducts[int(c)] for c in add_np]
            formula_ions_np = ions_of(masses_of(sub["truth_smiles"].astype(str).tolist()), add_strs).astype(
                np.float32
            )
            heavy_np = np.stack([np.asarray(x, dtype=np.int64) for x in sub["heavy_atoms"]])
            hyd_np = sub["hydrogens"].to_numpy(dtype=np.int64)

            n_sub = len(sub)
            memories_f32 = []
            paddings_bool = []
            stream_widths = {s.name: int(s.features) for s in net_cfg.streams}
            fp_vecs_all = np.zeros((n_sub, stream_widths["fp"]), dtype=np.float16) if "fp" in conditioners else None
            rte_vecs_all = (
                np.zeros((n_sub, stream_widths["rte"]), dtype=np.float32) if "rte" in conditioners else None
            )
            p1_ids_all: list[np.ndarray] = []
            p2_ids_all: list[np.ndarray] = []
            sims_all: list[np.ndarray] = []

            for b_start in range(0, n_sub, cfg.read_batch_size):
                b_end = min(b_start + cfg.read_batch_size, n_sub)
                mzs_t = torch.as_tensor(mzs_np[b_start:b_end], device=chosen_device)
                int_t = torch.as_tensor(int_np[b_start:b_end], device=chosen_device)
                prec_t = torch.as_tensor(prec_np[b_start:b_end], device=chosen_device)
                add_t = torch.as_tensor(add_np[b_start:b_end], device=chosen_device)
                fion_t = torch.as_tensor(formula_ions_np[b_start:b_end], device=chosen_device)
                ha_t = torch.as_tensor(heavy_np[b_start:b_end], device=chosen_device)
                hy_t = torch.as_tensor(hyd_np[b_start:b_end], device=chosen_device)

                streams: dict[str, torch.Tensor] = {}
                raw_rte: torch.Tensor | None = None
                for s_cfg in net_cfg.streams:
                    with torch.no_grad():
                        vec = conditioners[s_cfg.name].read(mzs_t, int_t, prec_t, add_t).float()
                    if s_cfg.name == "rte":
                        if calibration is not None and truth_rte_vecs is not None:
                            t_sub = torch.as_tensor(
                                truth_rte_vecs[c_start + b_start : c_start + b_end],
                                device=chosen_device,
                                dtype=torch.float32,
                            )
                            cal_gen = torch.Generator(device=chosen_device).manual_seed(seed + c_start + b_start)
                            vec = calibrated_vectors(vec, t_sub, calibration, cal_gen)
                        raw_rte = vec
                        assert rte_vecs_all is not None
                        rte_vecs_all[b_start:b_end] = vec.cpu().numpy().astype(np.float32)
                    elif s_cfg.name == "fp":
                        assert fp_vecs_all is not None
                        fp_vecs_all[b_start:b_end] = vec.cpu().numpy().astype(np.float16)
                    streams[s_cfg.name] = vec[:, None, :].expand(-1, s_cfg.tokens, -1)

                analog_kwargs: dict[str, Any] = {}
                if restricted_retriever is not None:
                    excl_conns_b = sub["connectivity_key"].iloc[b_start:b_end].tolist()
                    excl_skeys_b = sub["structure_key"].iloc[b_start:b_end].tolist()
                    p1_ids, p2_ids, sims_b, a_batch = retrieve_with_indices(
                        restricted_retriever,
                        mzs_t,
                        int_t,
                        prec_t,
                        add_t,
                        excluded_connectivity_keys=excl_conns_b,
                        excluded_structure_keys=excl_skeys_b,
                        query_vectors=raw_rte,
                    )
                    p1_ids_all.append(p1_ids)
                    if p2_ids is not None:
                        p2_ids_all.append(p2_ids)
                    sims_all.append(sims_b)
                    analog_kwargs = {
                        "analog_vectors": a_batch.vectors,
                        "analog_similarities": a_batch.similarities,
                        "analog_masses": a_batch.masses,
                        "analog_mass_deltas": a_batch.mass_deltas,
                        "analog_present": a_batch.present,
                        "analog_heavy_atoms": a_batch.heavy_atoms,
                        "analog_hydrogens": a_batch.hydrogens,
                        "analog_sources": a_batch.sources,
                        "target_heavy_atoms": ha_t,
                        "target_hydrogens": hy_t,
                    }

                origins_t = (
                    torch.zeros(b_end - b_start, dtype=torch.long, device=chosen_device)
                    if net_cfg.reads_origin
                    else None
                )
                read_dtype = training_autocast_dtype(chosen_device)
                with (
                    torch.no_grad(),
                    torch.autocast(
                        chosen_device.type,
                        dtype=read_dtype or torch.bfloat16,
                        enabled=read_dtype is not None,
                    ),
                ):
                    mem, pad = network.read(
                        mzs_t,
                        int_t,
                        prec_t,
                        add_t,
                        streams=streams or None,
                        origins=origins_t,
                        formula_ion_mzs=fion_t if net_cfg.reads_formula_ion else None,
                        **analog_kwargs,
                    )
                memories_f32.append(mem.float().cpu().numpy())
                paddings_bool.append(pad.cpu().numpy())

            mem_chunk = np.concatenate(memories_f32, axis=0)
            pad_chunk = np.concatenate(paddings_bool, axis=0)
            p1_chunk = np.concatenate(p1_ids_all, axis=0) if p1_ids_all else None
            p2_chunk = np.concatenate(p2_ids_all, axis=0) if p2_ids_all else None
            sims_chunk = np.concatenate(sims_all, axis=0) if sims_all else None

            worker_items = [
                {
                    "query_idx": idx,
                    "memory": mem_chunk[idx : idx + 1],
                    "memory_padding": pad_chunk[idx : idx + 1],
                    "truth_smiles": str(sub.iloc[idx]["truth_smiles"]),
                    "connectivity_key": str(sub.iloc[idx]["connectivity_key"]),
                    "truth_tokens": list(sub.iloc[idx]["truth_tokens"]),
                    "heavy_atoms": list(sub.iloc[idx]["heavy_atoms"]),
                    "hydrogens": int(sub.iloc[idx]["hydrogens"]),
                }
                for idx in range(n_sub)
            ]

            if pool is not None:
                slices = [worker_items[w::beam_workers] for w in range(beam_workers)]
                worker_args = [
                    (
                        w,
                        slices[w],
                        weights_path_str,
                        net_cfg_dict,
                        conn_list,
                        str(chosen_device),
                        beam_width,
                        finished_per_beam_place,
                        max_negatives,
                        hard_tanimoto,
                        exclusions_dict,
                        precompute_masks,
                    )
                    for w in range(beam_workers)
                    if slices[w]
                ]
                nested = pool.map(rollout_worker_run, worker_args)
                mined_rows = [r for part in nested for r in part]
            else:
                mined_rows = rollout_worker_run(
                    (
                        0,
                        worker_items,
                        weights_path_str,
                        net_cfg_dict,
                        conn_list,
                        str(chosen_device),
                        beam_width,
                        finished_per_beam_place,
                        max_negatives,
                        hard_tanimoto,
                        exclusions_dict,
                        precompute_masks,
                    )
                )

            mined_rows.sort(key=lambda r: r["query_idx"])
            groups: list[DpoGroupRecord] = []
            for r in mined_rows:
                idx = int(r["query_idx"])
                row_meta = sub.iloc[idx]
                groups.append(
                    DpoGroupRecord(
                        query_id=f"dpo_{c_start + idx:06d}",
                        structure_key=str(row_meta["structure_key"]),
                        connectivity_key=str(row_meta["connectivity_key"]),
                        source=str(row_meta["source"]),
                        adduct_code=int(row_meta["adduct_code"]),
                        precursor_mz=float(row_meta["precursor_mz"]),
                        formula_ion_mz=float(formula_ions_np[idx]),
                        mzs=mzs_np[idx],
                        intensities=int_np[idx],
                        truth_smiles=str(row_meta["truth_smiles"]),
                        truth_tokens=r["truth_tokens"],
                        heavy_atoms=tuple(int(x) for x in row_meta["heavy_atoms"]),
                        hydrogens=int(row_meta["hydrogens"]),
                        neg_smiles=r["neg_smiles"],
                        neg_connectivity_keys=r["neg_connectivity_keys"],
                        neg_tokens=r["neg_tokens"],
                        neg_beam_scores=r["neg_beam_scores"],
                        neg_tanimotos=r["neg_tanimotos"],
                        truth_beam_rank=r["truth_beam_rank"],
                        truth_beam_score=r["truth_beam_score"],
                        rte_vector=None if rte_vecs_all is None else rte_vecs_all[idx],
                        fp_vector=None if fp_vecs_all is None else fp_vecs_all[idx],
                        analog_struct_indices=None if p1_chunk is None else p1_chunk[idx],
                        analog_catalog_indices=None if p2_chunk is None else p2_chunk[idx],
                        analog_sims=None if sims_chunk is None else sims_chunk[idx],
                        packed_action_masks=r["packed_action_masks"],
                        mask_vocab_size=r["mask_vocab_size"],
                        cand_lengths=r["cand_lengths"],
                    )
                )
            save_rollout_shard(shard_path, groups, exclusions)
            total_saved += len(groups)
            missed_top1 = sum(1 for g in groups if g.truth_beam_rank != 1)
            typer.echo(
                f"Rollout chunk {chunk_idx + 1}/{num_chunks}: saved {len(groups)}/{n_sub} groups "
                f"(missed_top1={missed_top1}/{len(groups)}) in {time.perf_counter() - started:.1f}s"
            )
    finally:
        if pool is not None:
            # Workers already returned all results; terminate cleanly to avoid CUDA context teardown deadlocks.
            pool.terminate()
            pool.join()
        if temp_dir is not None:
            temp_dir.cleanup()

    all_groups = load_rollout_shards(rollout_dir)
    verify_zero_leak(all_groups, exclusions, recheck_connectivity=True, workers=workers)
    _write_verified_zero_leak_receipt(rollout_dir, rollout_dir / "exclusions.json", all_groups)
    summary = _summarize_rollout_groups(
        all_groups,
        parent=parent,
        config_payload=cfg.model_dump(mode="json"),
        elapsed_seconds=time.perf_counter() - started,
    )
    _write_json_atomic(manifest_path, summary)
    typer.echo(f"Rollout complete: {json.dumps(summary)}")


@app.command("verify-rollouts")
def verify_rollouts(
    ctx: typer.Context,
    name: Annotated[str, typer.Option()] = DEFAULT_OUTPUT,
    parent: Annotated[str, typer.Option()] = DEFAULT_PARENT,
    workers: Annotated[int, typer.Option(min=1)] = 8,
) -> None:
    """Verify completed rollout shards on CPU (`verify_zero_leak`), write SHA-256 receipt and `manifest.json`."""
    app_settings: AppSettings = ctx.obj
    data = app_settings.data_dir
    decoders = StructureDecoderRepository(data)
    if decoders.trained_on_everything(parent) or decoders.trained_on_everything(name):
        raise typer.BadParameter(f"refusing --everything model ({parent!r} or {name!r})")

    started = time.perf_counter()
    rollout_dir = _scratch_dir(data, name) / "rollouts"
    exclusions_path = rollout_dir / "exclusions.json"
    parent_cfg = decoders.network_config(parent)
    exclusions = _load_or_build_exclusions(
        data_dir=data,
        adducts=parent_cfg.adducts,
        exclusions_path=exclusions_path,
        workers=workers,
        allow_cache=True,
    )
    all_groups = load_rollout_shards(rollout_dir)
    verify_zero_leak(all_groups, exclusions, recheck_connectivity=True, workers=workers)
    receipt_path = _write_verified_zero_leak_receipt(rollout_dir, exclusions_path, all_groups)
    meta_path = rollout_dir / "rollout_meta.json"
    cfg_payload = (
        json.loads(meta_path.read_text(encoding="utf-8")).get("query_config") if meta_path.is_file() else None
    )
    summary = _summarize_rollout_groups(
        all_groups, parent=parent, config_payload=cfg_payload, elapsed_seconds=time.perf_counter() - started
    )
    _write_json_atomic(rollout_dir / "manifest.json", summary)
    typer.echo(f"Verified rollouts & wrote {receipt_path.name}: {json.dumps(summary)}")


@app.callback()
def writer_sft_dpo(ctx: typer.Context) -> None:
    configure_logging()
    ctx.obj = AppSettings()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
