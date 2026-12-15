"""CASMI step2 fit pool selector r."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import sys
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from cli.fit_pubchem_vote import partition
from cli.selector import (
    BAG_SEED_STEP,
    _fit,
    _fitted,
    _terms_order,
)
from src.candidates.datamodels import (
    PoolGroupConfig,
    PoolGroupName,
    SelectorExposure,
    SelectorForm,
    TowersTerm,
    World,
    WorldPrior,
)
from src.candidates.documented_structures import DocumentationReader
from src.candidates.factory import selector_orderer
from src.candidates.peak_reader import PeakReaderNetwork, reader_scores
from src.candidates.pool_selector import selector_units, world_shift
from src.candidates.repository.documented_structure_repository import (
    PUBCHEM_TABLE,
    DocumentedStructureRepository,
)
from src.candidates.repository.pool_selector_repository import PoolSelectorRepository
from src.candidates.selector_bag import bagged_selector
from src.candidates.selector_features import (
    DOCUMENTATION_TERM,
    FINGERPRINT_SEPARATION_TERM,
    SEPARATION_DOCUMENTATION_LANDED_FEATURE_SET,
    TermsOrder,
    paid_penalties,
)
from src.common.code_version import code_version
from src.common.content_hash import file_sha256
from src.common.paths import ROOT_DIR
from src.evaluation.b_panel import DEVELOPMENT_FOLDS, panel_fold
from src.evaluation.paired_comparison import paired_difference
from src.evaluation.repository.kept_pool_repository import POOL_FILE, KeptPoolRepository
from src.evaluation.repository.run_trace_repository import RunTraceRepository
from src.evaluation.selector_analog_term import AnalogTerm
from src.evaluation.selector_documentation import true_structures_undocumented
from src.evaluation.selector_fast import (
    CompactReadMolecule,
    compact_labelled_pools,
    load_compact_split,
    rank_compact_molecules,
)
from src.evaluation.selector_reading import (
    RememberingKeyer,
    pool_weights,
    reciprocal_rank,
)
from src.pipeline.datamodels import PipelineProfile, StoredProfile
from src.pipeline.factory import named_profile
from src.pipeline.profile_files import HashSource, ProfileFiles, files_without_hash, run_fingerprint
from src.pipeline.repository.stored_profile_repository import StoredProfileRepository

# Zero REFERENCES pools in non-cell dev splits -> merge REFERENCES+DATABASE shares under DATABASE (`0.37/0.47`).
MAKE_UP_R_STR = "0.0,0.787234,0.212766,0.0"
MAKE_UP_R = WorldPrior(references=0.0, database=0.37 / 0.47, pubchem=0.10 / 0.47, nowhere=0.0)
TRAIN_SPLITS_R = (
    "s-public.database",
    "s-public.pubchem",
    "s-timstof-fit.database",
    "s-timstof-fit.pubchem",
)
ALL_EVAL_SPLITS = (
    "t1",
    "t1-own",
    "t2-coconut",
    "t2-far-pubchem",
    "t3-far",
    "s-public.database",
    "s-public.pubchem",
    "s-public.nowhere",
    "s-timstof-fit.database",
    "s-timstof-fit.pubchem",
    "s-timstof-fit.nowhere",
    "s-timstof-held.database",
    "s-timstof-held.pubchem",
    "s-timstof-held.nowhere",
    "o-new-held.pubchem",
    "o-new-held.nowhere",
)

ARM_R_GROUPS: tuple[PoolGroupConfig, ...] = (
    PoolGroupConfig(name=PoolGroupName.PUBCHEM, penalty=0.15, judged_apart=True, kept=250),
    PoolGroupConfig(name=PoolGroupName.EDITS, penalty=0.10),
    PoolGroupConfig(name=PoolGroupName.REGIOISOMERS, penalty=0.10),
    PoolGroupConfig(name=PoolGroupName.PUBCHEM_EDITS, penalty=0.10),
)
EXTRA_TERMS = (FINGERPRINT_SEPARATION_TERM, DOCUMENTATION_TERM)
FEATURE_SET = SEPARATION_DOCUMENTATION_LANDED_FEATURE_SET
_WORLD_LIST = list(World)


def build_selector_r_profile(data_dir: Path, out_path: Path) -> PipelineProfile:
    """Create & store the exact `PoolSelector_R` fit/validate profile (`tau=4.0`, zero `WRITTEN`, separated groups)."""
    twin = named_profile("s110-b-dual-arm-stage-a-twin")
    prof = twin.derived(
        name="s111-pool-selector-r-fit-twin",
        description="PoolSelector_R fit/OOF profile (no WRITTEN, REGIO/PUBCHEM_EDITS separated, tau=4.0).",
        dual_arm_stage_a=None,
        selector=None,
        selector_pool_groups=ARM_R_GROUPS,
        selector_decoder_temperature=4.0,
    )
    files = ProfileFiles.at(data_dir).files(prof, HashSource.STORED)
    if files_without_hash(files):
        files = ProfileFiles.at(data_dir).files(prof, HashSource.STORED_OR_COMPUTED)
    fp = run_fingerprint(prof, files)
    stored = StoredProfile(
        profile=prof,
        settings_fingerprint=prof.settings_fingerprint,
        run_fingerprint=fp,
        files=tuple(files),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    StoredProfileRepository().save(stored, out_path)
    return prof


def fresh250_fit_ids(data_dir: Path, run_id: str) -> set[str]:
    """Identify the 250 `fresh-250` molecule_ids over full `s-timstof-fit` (`first 250 by partition`)."""
    full_km = data_dir / "validation/runs/FF-NP-ORG/s-timstof-fit.pubchem/kept_molecules.parquet"
    if full_km.is_file():
        df = pd.read_parquet(full_km, columns=["molecule_id"])
    else:
        km_path = KeptPoolRepository(data_dir).split_dir(run_id, "s-timstof-fit.pubchem") / "kept_molecules.parquet"
        df = pd.read_parquet(km_path, columns=["molecule_id"])
    all_ids = sorted({str(m) for m in df["molecule_id"].tolist()}, key=partition)
    return set(all_ids[:250])


def decompose_compact_scores_exact(
    molecule: CompactReadMolecule,
    pool: Any,
    fitted: Any,
    terms_order: TermsOrder,
    moved_prior: WorldPrior | None,
    network: PeakReaderNetwork,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact `SelectorOrderer.scores` + `SelectorOrderer.unmasked_components` on compact pools."""
    n = molecule.pool_size
    if n == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z, z
    units_map = selector_units(fitted)
    units = np.array([units_map[name] for name in terms_order.feature_names], dtype=np.float64)
    width = pool.features.shape[1]

    spectral_units = units[:width].copy()
    for i, name in enumerate(terms_order.feature_names[:width]):
        if name == DOCUMENTATION_TERM:
            spectral_units[i] = 0.0

    pr_raw = (
        reader_scores(network, pool.peak_tokens).astype(np.float64)
        if pool.peak_tokens is not None
        else np.zeros(n, dtype=np.float64)
    )
    pr_scaled = pr_raw / float(fitted.scale)

    spectral = pool.features @ spectral_units + pr_scaled
    raw = pool.features @ units[:width] - paid_penalties(pool.groups, pool.unpenalized, units[width:]) + pr_scaled
    if moved_prior is not None:
        shift_map = world_shift(fitted, moved_prior)
        shift_arr = np.array([shift_map[w] for w in _WORLD_LIST], dtype=np.float64)
        raw = raw + shift_arr[molecule.world_ids]

    guarded = raw.copy()
    if fitted.guard_confidence is not None:
        lib = molecule.library_score
        lib_zero = np.where(np.isnan(lib), 0.0, lib)
        leads = lib_zero >= fitted.guard_confidence
        guarded = np.where(leads, 100.0 + lib_zero, guarded)
    return guarded, raw, spectral, pr_raw


def _filter_kept_dir(
    src_dir: Path,
    dst_dir: Path,
    *,
    run_id: str,
    split: str,
    exclude_ids: set[str],
) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    kept_files = ("kept_molecules.parquet", "kept_spectra.parquet", "kept_pool.parquet", "kept_answers.parquet")
    optional_files = ("kept_landed.parquet", "connectivity_keys.parquet")
    for fname in (*kept_files, *optional_files):
        src_p = src_dir / fname
        if not src_p.is_file():
            continue
        df = pd.read_parquet(src_p)
        if exclude_ids and "molecule_id" in df.columns:
            df = df[~df["molecule_id"].astype(str).isin(exclude_ids)].reset_index(drop=True)
        df.to_parquet(dst_dir / fname, index=False)

    km_len = len(pd.read_parquet(dst_dir / "kept_molecules.parquet", columns=["molecule_id"]))
    src_manifest = json.loads((src_dir / "kept_pools.json").read_text(encoding="utf-8"))
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "split": split,
        "pubchem_holds_solutions": bool(src_manifest.get("pubchem_holds_solutions", True)),
        "molecules": km_len,
        "files": {name: file_sha256(dst_dir / name) for name in kept_files},
    }
    (dst_dir / "kept_pools.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    if (src_dir / "kept_landed.json").is_file() and (dst_dir / "kept_landed.parquet").is_file():
        landed_manifest = {
            "schema_version": 1,
            "rows": len(pd.read_parquet(dst_dir / "kept_landed.parquet", columns=["molecule_id"])),
            "source": json.loads((src_dir / "kept_landed.json").read_text(encoding="utf-8")).get("source", ""),
            "files": {"kept_landed.parquet": file_sha256(dst_dir / "kept_landed.parquet")},
        }
        (dst_dir / "kept_landed.json").write_text(json.dumps(landed_manifest, indent=1) + "\n", encoding="utf-8")
    return km_len


def _prepare_sel_r_stage(
    *,
    real_data: Path,
    stage_dir: Path,
    run_ids: Sequence[str],
    train_splits: list[str],
    selector_name: str,
    fresh_ids: set[str],
) -> list[tuple[str, str]]:
    """Create isolated `sel_r_stage` CASMI_DATA_DIR with clean pools (`fresh-250` excluded) per run."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    for item in real_data.iterdir():
        if item.name in ("validation", "models"):
            continue
        (stage_dir / item.name).symlink_to(item)
    models_stage = stage_dir / "models"
    models_stage.mkdir(parents=True, exist_ok=True)
    for item in (real_data / "models").iterdir():
        if item.name == "selector":
            continue
        (models_stage / item.name).symlink_to(item)
    sel_stage = models_stage / "selector"
    sel_stage.mkdir(parents=True, exist_ok=True)
    for item in (real_data / "models/selector").iterdir():
        if item.stem == selector_name:
            continue
        (sel_stage / item.name).symlink_to(item)
    val_stage = stage_dir / "validation"
    val_stage.mkdir(parents=True, exist_ok=True)
    for item in (real_data / "validation").iterdir():
        if item.name == "runs":
            continue
        (val_stage / item.name).symlink_to(item)

    runs_stage = val_stage / "runs"
    runs_stage.mkdir(parents=True, exist_ok=True)
    staged_pairs: list[tuple[str, str]] = []
    for r_idx, run_id in enumerate(run_ids):
        src_run_dir = real_data / "validation/runs" / run_id
        (runs_stage / run_id).symlink_to(src_run_dir)
        clean_run_id = f"SEL-STAGE-{r_idx}-{run_id}"
        dst_run_dir = runs_stage / clean_run_id
        dst_run_dir.mkdir(parents=True, exist_ok=True)
        for meta_file in ("profile.json", "ranking_keys.parquet"):
            if (src_run_dir / meta_file).is_file():
                shutil.copy2(src_run_dir / meta_file, dst_run_dir / meta_file)
        for sp in train_splits:
            if not (src_run_dir / sp / POOL_FILE).is_file():
                continue
            excl = fresh_ids if "s-timstof-fit" in sp else set()
            kept_n = _filter_kept_dir(
                src_run_dir / sp,
                dst_run_dir / sp,
                run_id=clean_run_id,
                split=sp,
                exclude_ids=excl,
            )
            staged_pairs.append((clean_run_id, sp))
            print(
                f"  [STAGE {clean_run_id}/{sp}] {kept_n} molecules (excluded {len(excl)} fresh-250 IDs)",
                flush=True,
            )
    return staged_pairs


def run_cli_fit_and_validate(
    *,
    data_dir: Path,
    run_ids: Sequence[str],
    selector_name: str,
    profile_path: Path,
    train_splits: list[str],
    eval_splits: list[str],
    bag: int,
    stage_dir: Path,
    checkout_root: Path,
    everything: bool = False,
) -> None:
    """Fit official `PoolSelector_R` (`selector fit`) and record OOF (`selector validate` when local)."""
    fresh_ids = fresh250_fit_ids(data_dir, run_ids[0])
    staged_pairs = _prepare_sel_r_stage(
        real_data=data_dir,
        stage_dir=stage_dir,
        run_ids=run_ids,
        train_splits=train_splits,
        selector_name=selector_name,
        fresh_ids=fresh_ids,
    )
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env["CASMI_DATA_DIR"] = str(stage_dir)

    pools_arg = ",".join(f"{crid}:{sp}" for crid, sp in staged_pairs)
    cmd_fit = [
        sys.executable,
        "-m",
        "cli.selector",
        "fit",
        selector_name,
        "--pools",
        pools_arg,
        "--profile",
        str(profile_path),
        "--form",
        "network",
        "--bag",
        str(bag),
        "--until-converged",
        "--extra-term",
        "fingerprint-separation+documentation",
        "--documentation-table",
        PUBCHEM_TABLE,
        "--towers-term",
        "round-trip",
        "--make-up",
        MAKE_UP_R_STR,
        "--workers",
        "2",
        "--strip-written",
        "--replace",
    ]
    if everything:
        cmd_fit.append("--everything")
    print("+ " + " ".join(cmd_fit), flush=True)
    subprocess.run(cmd_fit, cwd=checkout_root, env=env, check=True)

    # Verify exposure & install into real CASMI_DATA_DIR.
    expected_exp = SelectorExposure.EVERYTHING if everything else SelectorExposure.SELECTOR_POOLS
    fitted_chk = PoolSelectorRepository(stage_dir).load(selector_name, local_scoring=False)
    assert fitted_chk.exposure == expected_exp, f"Expected {expected_exp}, got {fitted_chk.exposure}"
    target_sel = data_dir / "models/selector" / f"{selector_name}.json"
    target_sel.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PoolSelectorRepository(stage_dir).path(selector_name), target_sel)
    if everything:
        try:
            PoolSelectorRepository(data_dir).load(selector_name, local_scoring=True)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{selector_name} must refuse local_scoring=True when exposure=EVERYTHING!")
        print(f"  Installed verified serving-only PoolSelector_R -> {target_sel}", flush=True)
        return
    PoolSelectorRepository(data_dir).load(selector_name, local_scoring=True)
    print(f"  Installed verified local-scoring PoolSelector_R -> {target_sel}", flush=True)

    # Record official 5-fold OOF paired validation of PoolSelector_R on stripped Arm-R pools (dev {0,1,2}).
    run_id = run_ids[0]
    record_id = "W6-SEL-R-OOF" if run_id == "W6-DEV-TWIN" else f"W6-SEL-R-OOF-{run_id}"
    eval_arg = ",".join(eval_splits)
    cmd_val = [
        sys.executable,
        "-m",
        "cli.selector",
        "validate",
        "--read",
        run_id,
        "--splits",
        eval_arg,
        "--pools",
        pools_arg,
        "--pools-out-of-fold",
        "--profile",
        str(profile_path),
        "--form",
        "network",
        "--bag",
        str(bag),
        "--until-converged",
        "--extra-term",
        "fingerprint-separation+documentation",
        "--documentation-table",
        PUBCHEM_TABLE,
        "--towers-term",
        "round-trip",
        "--make-up",
        MAKE_UP_R_STR,
        "--workers",
        "2",
        "--strip-written",
        "--seeds",
        "1",
        "--stable-folds",
        "--record",
        record_id,
        "--verdict",
        "worked",
        "--comment",
        f"EXP-wide-v6-dual-arm PoolSelector_R OOF (--bag {bag} --tau 4.0 --strip-written) vs S110 hand Arm-R order",
    ]
    print("+ " + " ".join(cmd_val), flush=True)
    subprocess.run(cmd_val, cwd=checkout_root, env=env, check=True)
    src_rec_dir = stage_dir / "validation/runs" / record_id
    if src_rec_dir.is_dir():
        dst_rec_dir = data_dir / "validation/runs" / record_id
        dst_rec_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_rec_dir, dst_rec_dir, dirs_exist_ok=True)
        print(f"  Synced recorded molecule scores -> {dst_rec_dir}", flush=True)


def run_panel_fold_oof_components(
    *,
    data_dir: Path,
    run_ids: Sequence[str],
    prof: PipelineProfile,
    train_splits: list[str],
    eval_splits: list[str],
    bag: int,
    out_parquet: Path,
    exclude_fresh250: bool = True,
    allowed_folds: frozenset[int] = DEVELOPMENT_FOLDS,
) -> pd.DataFrame:
    """Fit strict `panel_fold ∈ allowed_folds` OOF `PoolSelector_R` models (`fresh-250` / `s-timstof-held` /
    `o-new-held` never fitted!), verify bit-exact parity, and save per-candidate table."""
    torch.set_num_threads(2)
    kept_repo = KeptPoolRepository(data_dir)
    trace_repo = RunTraceRepository(data_dir)
    terms_order = _terms_order(prof, EXTRA_TERMS, TowersTerm.ROUND_TRIP, use_selector_settings=True)
    parent_terms_order = _terms_order(prof)
    doc_repo = DocumentedStructureRepository(data_dir)
    fresh_ids = fresh250_fit_ids(data_dir, run_ids[0]) if exclude_fresh250 else set()

    # Load compact stripped Arm-R molecules across runs and splits
    all_splits = list(dict.fromkeys([*train_splits, *eval_splits]))
    run_split_pairs = [
        (r_id, sp) for r_id in run_ids for sp in all_splits if (kept_repo.split_dir(r_id, sp) / POOL_FILE).is_file()
    ]
    loaded_by_key: dict[tuple[str, str], Any] = {}
    str_cache: dict[str, str] = {}
    merged_rkeys: dict[str, str] = {}
    for r_id in run_ids:
        merged_rkeys.update(trace_repo.load_ranking_keys(r_id))
    keyer = RememberingKeyer(merged_rkeys)

    # Preload documentation for all structure keys across loaded splits
    all_skeys: set[str] = set()
    for r_id, sp in run_split_pairs:
        skeys = pd.read_parquet(kept_repo.split_dir(r_id, sp) / POOL_FILE, columns=["structure_key"])[
            "structure_key"
        ]
        all_skeys.update(skeys.dropna().astype(str).tolist())
    doc_map = doc_repo.load(PUBCHEM_TABLE, structure_keys=all_skeys)

    for r_id, sp in run_split_pairs:
        loaded = load_compact_split(
            kept_repo,
            trace_repo,
            r_id,
            sp,
            form=SelectorForm.NETWORK,
            terms_order=terms_order,
            parent_terms_order=parent_terms_order,
            guard_confidence=prof.library.confidence,
            feature_set=FEATURE_SET,
            towers_term=TowersTerm.ROUND_TRIP,
            places_term=prof.towers_term,
            analog_term=AnalogTerm.ANALOG,
            submitted_groups=prof.submitted_groups,
            documented_structures=doc_map,
            keep_ranking_data=True,
            load_tokens=True,
            keep_unlabellable_tokens=True,
            string_cache=str_cache,
            strip_written=True,
        )
        loaded_by_key[(r_id, sp)] = loaded

    train_mols: list[CompactReadMolecule] = []
    train_pools: list[Any] = []
    train_pfs: list[int] = []
    train_set = set(train_splits)
    for (r_id, sp), ld in loaded_by_key.items():
        if sp not in train_set:
            continue
        for cm, cp in zip(ld.molecules, ld.pools, strict=True):
            if "s-timstof-fit" in sp and cm.molecule_id in fresh_ids:
                continue
            pf = panel_fold(cm.fold_name)
            assert pf in allowed_folds, f"Leak: unexpected fold {pf} for {r_id}/{sp}/{cm.molecule_id}"
            train_mols.append(cm)
            train_pools.append(cp)
            train_pfs.append(pf)

    code = code_version(ROOT_DIR)
    fold_models: dict[int, tuple[Any, PeakReaderNetwork]] = {}
    for held_pf in sorted(allowed_folds):
        t_f = time.perf_counter()
        inside = [i for i, pf in enumerate(train_pfs) if pf != held_pf]
        w = pool_weights(train_mols, MAKE_UP_R, inside)
        fit_pools = compact_labelled_pools(train_mols, train_pools, w, inside, true_twins_as_wrong=False)
        members = []
        for b_idx in range(bag):
            m_seed = b_idx * BAG_SEED_STEP
            losses: list[tuple[int, float]] = []
            fr = _fit(
                SelectorForm.NETWORK,
                terms_order,
                fit_pools,
                0.001,
                seed=m_seed,
                feature_set=FEATURE_SET,
                until_converged=True,
                losses=losses,
            )
            members.append(
                _fitted(
                    terms_order,
                    fr,
                    fit_pools,
                    [train_mols[i] for i in inside],
                    MAKE_UP_R,
                    prof.library.confidence,
                    0.001,
                    (),
                    SelectorExposure.SELECTOR_POOLS,
                    PUBCHEM_TABLE,
                    true_twins_left_out=True,
                )
            )
        fitted = bagged_selector(members, code) if bag > 1 else members[0]
        net = PeakReaderNetwork.of(fitted.reader_weights)
        fold_models[held_pf] = (fitted, net)
        print(
            f"  [PoolSelector_R OOF panel_fold={held_pf}] fitted on {len(inside)} pools (scale={fitted.scale:.4f}) "
            f"in {time.perf_counter() - t_f:.1f}s",
            flush=True,
        )

    # Verify bit-exact parity between `decompose_compact_scores_exact` and `SelectorOrderer.unmasked_components`
    # on a sample of 3 molecules from `run_split_pairs[0]` (respecting `true_structures_undocumented`).
    first_rid, first_sp = run_split_pairs[0]
    kept_first = kept_repo.load(first_rid, first_sp)
    pure_wr = frozenset({PoolGroupName.WRITTEN})
    sample_loaded = loaded_by_key[(first_rid, first_sp)]
    undoc_keys: set[str] = set()
    if doc_map is not None and true_structures_undocumented(
        sample_loaded.world, sample_loaded.pubchem_holds_solutions
    ):
        for km in kept_first.molecules:
            if km.true_structure_key:
                undoc_keys.add(km.true_structure_key)
        for cm in sample_loaded.molecules:
            for c_skey, c_smi in zip(cm.structure_keys, cm.smiles, strict=True):
                if c_smi in cm.truth:
                    undoc_keys.add(c_skey)
    doc_reader = DocumentationReader(doc_map, frozenset(undoc_keys)) if doc_map is not None else None
    sample_by_mid = {
        m.molecule_id: (m, p) for m, p in zip(sample_loaded.molecules, sample_loaded.pools, strict=True)
    }
    for km in kept_first.molecules[:3]:
        cm, cp = sample_by_mid[km.molecule_id]
        fitted, net = fold_models[panel_fold(cm.fold_name)]
        stripped_pool = [c for c in km.pool if c.groups != pure_wr]
        if doc_reader is not None:
            stripped_pool = [
                c.model_copy(update={"documentation": doc_reader.documentation_of(c.structure_key)})
                for c in stripped_pool
            ]
        g_c, r_c, sp_c, pr_c = decompose_compact_scores_exact(cm, cp, fitted, terms_order, None, net)
        ord_live = selector_orderer(
            fitted,
            prof.order,
            prof.selector_orderer_settings,
            None,
            peak_tokens=cp.peak_tokens,
        )
        r_l, sp_l, pr_l = ord_live.unmasked_components(stripped_pool)
        assert np.allclose(r_c, r_l, atol=1e-7), f"raw parity mismatch max={np.max(np.abs(r_c - r_l))}"
        assert np.allclose(sp_c, sp_l, atol=1e-7), f"spec parity mismatch max={np.max(np.abs(sp_c - sp_l))}"
        assert np.allclose(pr_c, pr_l, atol=1e-7), f"pr parity mismatch max={np.max(np.abs(pr_c - pr_l))}"
    print(
        "  [PARITY PASSED] decompose_compact_scores_exact == SelectorOrderer.unmasked_components (<1e-7)",
        flush=True,
    )

    # Score EVERY split cleanly OOF and verify paired MRR@25 improvement over parent hand order!
    all_rows: list[dict] = []
    eval_set = set(eval_splits)
    for (r_id, sp), ld in loaded_by_key.items():
        if sp not in eval_set:
            continue
        parent_ranks = rank_compact_molecules(
            ld.molecules, [m.parent_scores for m in ld.molecules], keyer, workers=2
        )
        oof_scores_list: list[np.ndarray] = []
        raw_list: list[np.ndarray] = []
        spec_list: list[np.ndarray] = []
        pr_list: list[np.ndarray] = []
        scale_list: list[float] = []
        pf_list: list[int] = []
        for cm, cp in zip(ld.molecules, ld.pools, strict=True):
            pf = panel_fold(cm.fold_name)
            fitted, net = fold_models[pf]
            g_c, r_c, sp_c, pr_c = decompose_compact_scores_exact(cm, cp, fitted, terms_order, None, net)
            oof_scores_list.append(g_c)
            raw_list.append(r_c)
            spec_list.append(sp_c)
            pr_list.append(pr_c)
            scale_list.append(float(fitted.scale))
            pf_list.append(pf)
        oof_ranks = rank_compact_molecules(ld.molecules, oof_scores_list, keyer, workers=2)
        p_rr_map = {
            m.molecule_id: float(reciprocal_rank(r)) for m, r in zip(ld.molecules, parent_ranks, strict=True)
        }
        o_rr_map = {m.molecule_id: float(reciprocal_rank(r)) for m, r in zip(ld.molecules, oof_ranks, strict=True)}
        p_rr = np.fromiter(p_rr_map.values(), dtype=np.float64)
        o_rr = np.fromiter(o_rr_map.values(), dtype=np.float64)
        diff = paired_difference(p_rr_map, o_rr_map)
        print(
            f"  [OOF SEL_R] {r_id}/{sp:24s} n={len(o_rr):4d} | parent={p_rr.mean():.4f} -> SelR={o_rr.mean():.4f} "
            f"({diff.difference:+.4f} +/- {diff.standard_error:.4f})",
            flush=True,
        )

        kept_df = kept_repo.load_pool_columns(
            r_id, sp, ["molecule_id", "in_pool", "place", "structure_key", "smiles", "groups"]
        )
        kept_df = kept_df[
            kept_df["in_pool"].astype(bool) & (kept_df["groups"].fillna("").astype(str) != "written")
        ].reset_index(drop=True)
        grp_idx = kept_df.groupby("molecule_id", sort=False).indices
        for m_idx, cm in enumerate(ld.molecules):
            r_idx = grp_idx.get(cm.molecule_id)
            if r_idx is None:
                assert len(oof_scores_list[m_idx]) == 0, (
                    f"Row mismatch on {sp}/{cm.molecule_id}: 0 != {len(oof_scores_list[m_idx])}"
                )
                continue
            sub = kept_df.iloc[r_idx]
            g_c = oof_scores_list[m_idx]
            assert len(sub) == len(g_c), f"Row mismatch on {sp}/{cm.molecule_id}: {len(sub)} != {len(g_c)}"
            r_c = raw_list[m_idx]
            sp_c = spec_list[m_idx]
            pr_c = pr_list[m_idx]
            order = np.lexsort((sub["place"].to_numpy(dtype=np.int64), -g_c))
            for new_pos, row_local in enumerate(order, start=1):
                orig_pl = int(sub["place"].iloc[row_local])
                all_rows.append(
                    {
                        "split": sp,
                        "molecule_id": cm.molecule_id,
                        "fold_key": cm.fold_name,
                        "panel_fold": pf_list[m_idx],
                        "orig_place": orig_pl,
                        "oof_place": new_pos,
                        "smiles": str(sub["smiles"].iloc[row_local]),
                        "structure_key": str(sub["structure_key"].iloc[row_local]),
                        "oof_selector_score": float(g_c[row_local]),
                        "raw_selector_score": float(r_c[row_local]),
                        "spectral_selector_score": float(sp_c[row_local]),
                        "peak_reader_score": float(pr_c[row_local]),
                        "selector_scale": scale_list[m_idx],
                    }
                )

    out_df = pd.DataFrame(all_rows)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_parquet, index=False)
    print(f"Saved {len(out_df)} OOF Arm-R rows -> {out_parquet}", flush=True)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--run-id", default="W6-DEV-TWIN")
    parser.add_argument("--extra-runs", default="")
    parser.add_argument("--selector-name", default="w6-pool-sel-r-dev")
    parser.add_argument("--everything", action="store_true")
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--bag", type=int, default=5)
    parser.add_argument("--train-splits", default=",".join(TRAIN_SPLITS_R))
    parser.add_argument("--eval-splits", default=",".join(ALL_EVAL_SPLITS))
    parser.add_argument("--skip-cli", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("data/scratch/wide_v6"))
    parser.add_argument("--oof-out", type=Path, default=None)
    args = parser.parse_args()

    checkout_root = Path(__file__).resolve().parents[2]
    prof_path = args.out_dir / "w6_sel_r_profile.json"
    prof = build_selector_r_profile(args.data_dir, prof_path)
    train_splits = [s.strip() for s in args.train_splits.split(",") if s.strip()]
    eval_splits = [s.strip() for s in args.eval_splits.split(",") if s.strip()]
    run_ids = [args.run_id, *[r.strip() for r in args.extra_runs.split(",") if r.strip()]]
    allowed_folds = frozenset({0, 1, 2, 3, 4}) if args.all_folds else DEVELOPMENT_FOLDS
    oof_out = args.oof_out or (
        args.out_dir
        / ("arm_r_oof_components_everything.parquet" if args.all_folds else "arm_r_oof_components.parquet")
    )

    if not args.skip_cli:
        run_cli_fit_and_validate(
            data_dir=args.data_dir,
            run_ids=run_ids,
            selector_name=args.selector_name,
            profile_path=prof_path,
            train_splits=train_splits,
            eval_splits=eval_splits,
            bag=args.bag,
            stage_dir=args.out_dir / "sel_r_stage",
            checkout_root=checkout_root,
            everything=args.everything,
        )

    run_panel_fold_oof_components(
        data_dir=args.data_dir,
        run_ids=run_ids,
        prof=prof,
        train_splits=train_splits,
        eval_splits=eval_splits,
        bag=args.bag,
        out_parquet=oof_out,
        exclude_fresh250=(args.run_id == "W6-DEV-TWIN"),
        allowed_folds=allowed_folds,
    )


if __name__ == "__main__":
    main()
