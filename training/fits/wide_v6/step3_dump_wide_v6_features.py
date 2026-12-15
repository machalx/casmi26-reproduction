"""CASMI step3 dump wide v6 features."""

from __future__ import annotations

import argparse
import gc
import math
import pickle
import time
from collections import defaultdict
from collections.abc import Sequence
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from cli.fit_pubchem_vote import partition
from cli.forward import _with_acquisition
from cli.retrieve import (
    DEFAULT_HELD_OUT_SOURCE,
    PUBLIC_REFERENCE_FILES,
    TuningExamConfig,
    _external_structures,
    _with_structure_tables,
    validation_references,
    validation_splits,
)
from src.candidates.candidate_union import absence_masking, heavy_atom_signature
from src.candidates.cross_arm_d_ranker import _peak_metrics_vs_base
from src.candidates.datamodels import (
    Candidate,
    PooledCandidate,
    PoolGroupName,
    ReferenceReadings,
)
from src.candidates.dual_arm_fusion import (
    morgan2_fingerprint,
    non_destructive_cluster_defer,
)
from src.candidates.mass_evidence import mass_errors_ppm, mass_evidence
from src.candidates.option_z_repair import (
    OptionZRepairConfig,
    RepairCandidate,
    _fast_inchi_key,
    _FastInchiKeyer,
    _safe_z,
    stage1_screen_fg_free,
)
from src.candidates.reference_readings import ReferenceReader
from src.candidates.round_trip_window_scorer import RoundTripWindowScorer
from src.candidates.selector_rank_correction_stage import (
    _fg_member_indices,
    _slice_peak_evidence,
    extract_judge_multi_scan_inputs,
)
from src.candidates.wide_v4_features import peak_evidence_prec_excl_net
from src.candidates.wide_v5_features import WideV5ShortlistInputs
from src.candidates.wide_v6_arbitrator import (
    WIDE_V6_D_COLS,
    WIDE_V6_R_COLS,
    R_cross_only_config,
    WideV6DInputs,
    wide_v6_d_feature_matrix,
    wide_v6_r_feature_matrix,
)
from src.chem.connectivity_key import CONNECTIVITY_KEY_LENGTH, ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.fragment_crossover import crossed_structures_traced, parent_drawing
from src.chem.mass import exact_mass
from src.common.settings import AppSettings
from src.decoder.datamodels import DecoderPrecision
from src.decoder.judge import DecoderStructureJudge
from src.decoder.repository.structure_decoder_repository import StructureDecoderRepository
from src.evaluation.b_panel import DEVELOPMENT_FOLDS, panel_fold
from src.evaluation.pool_funnel import absent_connectivity_keys
from src.evaluation.repository.kept_pool_repository import KeptMolecule, KeptPoolRepository
from src.evaluation.repository.run_trace_repository import RunTraceRepository
from src.evaluation.selector_reading import RememberingKeyer, read_world
from src.evaluation.validation_split import NoveltyProtocol
from src.fingerprint.predictor import NetworkFingerprintPredictor
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.forward.datamodels import MatchConfig
from src.forward.ensemble_predictor import EnsemblePeakResult, MeanSpectrumPredictor, ensemble_explained_by_peak
from src.forward.predictor import GENERATOR_FEATURES, FragmentFeatureCache, FragmentGeneratorPredictor
from src.forward.repository.fragment_generator_repository import FragmentGeneratorRepository
from src.joint.fingerprint_scorer import FingerprintSeparationScorer
from src.pipeline.builder import candidate_rule_set, retrieval_config
from src.pipeline.factory import named_profile
from src.pipeline.library_reading import read_spectral_library
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.scorer import RoundTripScorer
from src.spectra.datamodels import Molecule, Spectrum
from src.spectra.peak_cleaning import PeakCleaner
from src.spectra.preprocessing import SpectrumPreprocessor
from src.spectra.repository.competition_data_repository import (
    COLLISION_ENERGIES,
    ENERGY_UNIT,
    INSTRUMENT,
    SMILES,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)
from src.spectra.same_measurement import MirrorCopyRule
from src.towers.base import BaseStructureScorer

DIRECT_ADDUCTS = frozenset(("[M+H]+", "[M-H]-"))
ALL_W6_SPLITS = (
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
EVAL_ONLY_PREFIXES = ("s-timstof-held.", "o-new-held.")


class _RoutedRoundTripScorer(BaseStructureScorer):
    def __init__(self, window_scorer: RoundTripWindowScorer):
        self.window_scorer = window_scorer

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        return self.window_scorer.score_with_inputs(spectra, structures)


def _fresh250_ids(data_dir: Path, run_id: str) -> set[str]:
    ref_p = data_dir / "validation/runs/FF-NP-ORG/s-timstof-fit.pubchem/kept_molecules.parquet"
    if ref_p.is_file():
        df = pd.read_parquet(ref_p, columns=["molecule_id"])
    else:
        p = data_dir / f"validation/runs/{run_id}/s-timstof-fit.pubchem/kept_molecules.parquet"
        if not p.is_file():
            return set()
        df = pd.read_parquet(p, columns=["molecule_id"])
    all_ids = sorted({str(m) for m in df["molecule_id"].tolist()}, key=partition)
    return set(all_ids[:250])


def _spectra_cache_key(mol: KeptMolecule) -> tuple[Any, ...]:
    return (
        str(mol.molecule_id),
        tuple(int(r) for r in mol.spectrum_rows),
        tuple(len(s.mzs) for s in mol.spectra),
        tuple(str(s.adduct) for s in mol.spectra),
    )


def _submission_rr(data_dir: Path, run_id: str, split: str, keyer: ConnectivityKeyer) -> dict[str, float]:
    split_dir = KeptPoolRepository(data_dir).split_dir(run_id, split)
    sub_p = split_dir / "submission.csv"
    sol_p = split_dir / "solution.csv"
    if not (sub_p.is_file() and sol_p.is_file()):
        return {}
    sub_df = pd.read_csv(sub_p)
    sol_df = pd.read_csv(sol_p)
    truth_map: dict[str, tuple[str | None, Any]] = {}
    for r in sol_df.itertuples(index=False):
        tsmi = str(r.smiles)
        truth_map[str(r.molecule_id)] = (keyer.key(tsmi), heavy_atom_signature(tsmi))
    out: dict[str, float] = {}
    for r in sub_df.itertuples(index=False):
        mid = str(r.molecule_id)
        tck, tsig = truth_map.get(mid, (None, None))
        if not tck:
            out[mid] = 0.0
            continue
        smis = [s for s in str(r.smiles).split(";") if s][:25]
        rr = 0.0
        for rk, smi in enumerate(smis, start=1):
            if tsig is not None:
                ssig = heavy_atom_signature(smi)
                if ssig is not None and ssig != tsig:
                    continue
            if keyer.key(smi) == tck:
                rr = 1.0 / rk
                break
        out[mid] = rr
    return out


def _cross_provenance_candidates(
    beam10: Sequence[str],
    pool15: Sequence[str],
    exclude_fast_keys: set[str],
    max_total: int,
) -> list[RepairCandidate]:
    formulas = {d[1] for smi in (*beam10, *pool15) if (d := parent_drawing(smi)) is not None}
    if not formulas:
        return []
    fast_keyer = _FastInchiKeyer()
    seen = set(exclude_fast_keys)
    out: list[RepairCandidate] = []
    stream = islice(crossed_structures_traced(beam10, pool15, formulas, fast_keyer), max_total * 4)
    for idx, crossed in enumerate(stream):
        smi = crossed.smiles
        ck = _fast_inchi_key(smi)
        if not ck or ck in seen:
            continue
        seen.add(ck)
        out.append(
            RepairCandidate(
                connectivity_key=ck,
                smiles=smi,
                operator="crossover",
                parent_index=-1,
                parent_smiles="",
                priority=float(-idx),
                detail="beam10xpool15",
                cross_pair_type=crossed.pair_type,
                cross_min_beam_rank=crossed.min_beam_rank,
                cross_min_pool_rank=crossed.min_pool_rank,
                cross_frag_balance=crossed.frag_balance,
            )
        )
        if len(out) >= max_total:
            break
    return out


def _safe_slice_ev_or_none(ens_res: EnsemblePeakResult | None, idx: list[int]) -> EnsemblePeakResult | None:
    if ens_res is None or ens_res.scores is None or ens_res.evidence is None:
        return None
    sub_ev = _slice_peak_evidence(ens_res.evidence, idx)
    sub_scores = np.asarray(ens_res.scores[idx], dtype=np.float64)
    sub_members = tuple(
        np.asarray(m[idx], dtype=np.float64) if m is not None else None for m in ens_res.member_scores
    )
    return EnsemblePeakResult(
        scores=sub_scores,
        evidence=sub_ev,
        member_scores=sub_members,
        min_scores=np.asarray(ens_res.min_scores[idx], dtype=np.float64)
        if ens_res.min_scores is not None
        else None,
        spread_scores=(
            np.asarray(ens_res.spread_scores[idx], dtype=np.float64) if ens_res.spread_scores is not None else None
        ),
    )


def _load_oof_lookup(parquet_path: Path | None) -> dict[tuple[str, str], dict[str, tuple]]:
    if parquet_path is None or not parquet_path.is_file():
        return {}
    df = pd.read_parquet(parquet_path)
    out: dict[tuple[str, str], dict[str, tuple]] = {}
    for row in df.itertuples(index=False):
        key = (str(row.split), str(row.molecule_id))
        per_mol = out.setdefault(key, {})
        per_mol[str(row.smiles)] = (
            int(row.oof_place),
            float(row.oof_selector_score),
            float(row.raw_selector_score),
            float(row.spectral_selector_score),
            float(row.peak_reader_score),
        )
    return out


def _build_split_tasks(
    *,
    data_dir: Path,
    targets: list[tuple[str, str]],
    oof_lookup: dict[tuple[str, str], dict[str, tuple]],
    keyer: RememberingKeyer,
    fresh_ids: set[str],
    limit: int,
    cross_cfg: OptionZRepairConfig,
    allowed_folds: frozenset[int] = DEVELOPMENT_FOLDS,
) -> tuple[list[dict[str, Any]], dict[tuple[Any, ...], dict[str, Any]]]:
    """Phase 1 (CPU): Assemble lightweight per-molecule tasks & deduplicated unique `(mol, spectra_key)` jobs."""
    kept_repo = KeptPoolRepository(data_dir)
    trace_repo = RunTraceRepository(data_dir)
    pure_wr = frozenset({PoolGroupName.WRITTEN})

    tasks: list[dict[str, Any]] = []
    uniq_jobs: dict[tuple[Any, ...], dict[str, Any]] = {}

    for run_id, sp in targets:
        t0 = time.perf_counter()
        kept = kept_repo.load(run_id, sp)
        ck_map = trace_repo.load_connectivity_keys(run_id, sp)
        if ck_map:
            for by_mol in ck_map.values():
                keyer.known.update(by_mol)
        rkeys = trace_repo.load_ranking_keys(run_id)
        if rkeys:
            keyer.known.update(rkeys)

        true_keys = [
            (ck_map[m.molecule_id].get(m.true_smiles) if ck_map and m.molecule_id in ck_map else None)
            or keyer.key(m.true_smiles)
            for m in kept.molecules
        ]
        split_absent = absent_connectivity_keys(true_keys, kept.pubchem_holds_solutions)
        absent_sigs = (
            {sig for m in kept.molecules if (sig := heavy_atom_signature(m.true_smiles)) is not None}
            if split_absent
            else set()
        )
        world = read_world(sp).value
        s110_rr_map = _submission_rr(data_dir, run_id, sp, keyer)

        mols_iter = kept.molecules[:limit] if limit > 0 else kept.molecules
        for mol, tck in zip(mols_iter, true_keys[: len(mols_iter)], strict=True):
            assert tck is not None, f"Missing true ck on {run_id}/{sp}/{mol.molecule_id}"
            pf = panel_fold(tck)
            if pf not in allowed_folds:
                raise AssertionError(
                    f"LEAK: {run_id}/{sp}/{mol.molecule_id} has unexpected fold {pf} (allowed={sorted(allowed_folds)})"
                )

            raw_masked = absence_masking(mol.pool, split_absent, keyer)

            def _is_masked(
                cand: PooledCandidate | Candidate,
                *,
                _absent=split_absent,
                _sigs=absent_sigs,
                _raw=raw_masked,
            ) -> bool:
                groups = getattr(cand, "groups", None)
                if not _absent or not groups:
                    return False
                sig = heavy_atom_signature(cand.smiles)
                if sig is not None and sig not in _sigs:
                    return False
                return _raw(cand)

            mid = mol.molecule_id
            mol_oof = oof_lookup.get((sp, mid), {})

            # 1. Partition pool into Arm-R candidates & Arm-D base without eager full-pool tautomer keying!
            arm_r_eligible: list[tuple[tuple[float, int], PooledCandidate, tuple[float, float, float, float]]] = []
            arm_d_raw: list[PooledCandidate] = []
            max_lib = 0.0
            for idx_pos, cand in enumerate(mol.pool):
                if cand.groups == pure_wr:
                    arm_d_raw.append(cand)
                    continue
                if _is_masked(cand):
                    continue
                if cand.library_score is not None and math.isfinite(cand.library_score):
                    max_lib = max(max_lib, float(cand.library_score))
                oof_info = mol_oof.get(cand.smiles)
                if oof_info is not None:
                    sort_key = (float(-oof_info[1]), idx_pos)
                    sel_tuple = (float(oof_info[1]), float(oof_info[2]), float(oof_info[3]), float(oof_info[4]))
                else:
                    sc_val = -float(idx_pos)
                    sort_key = (float(idx_pos), idx_pos)
                    sel_tuple = (sc_val, sc_val, sc_val, 0.0)
                arm_r_eligible.append((sort_key, cand, sel_tuple))

            arm_r_eligible.sort(key=lambda it: it[0])
            arm_r_top40: list[PooledCandidate] = []
            arm_r_ckeys: list[str] = []
            arm_r_sel: list[tuple[float, float, float, float]] = []
            seen_r40: set[str] = set()
            for _, cand, sel_t in arm_r_eligible:
                ck = keyer.key(cand.smiles) or cand.structure_key[:CONNECTIVITY_KEY_LENGTH]
                if ck in seen_r40:
                    continue
                seen_r40.add(ck)
                arm_r_top40.append(cand)
                arm_r_ckeys.append(ck)
                arm_r_sel.append(sel_t)
                if len(arm_r_top40) >= 40:
                    break

            # Padding connectivity keys for full-25 Arm-R eval parity
            padding_cks: list[str] = []
            seen_pad = set(seen_r40)
            for cand in mol.padding:
                if _is_masked(cand):
                    continue
                ck = keyer.key(cand.smiles) or cand.structure_key[:CONNECTIVITY_KEY_LENGTH]
                if ck and ck not in seen_pad:
                    seen_pad.add(ck)
                    padding_cks.append(ck)
                if len(padding_cks) >= 25:
                    break

            # Exact SelR OOF RR@25
            sel_r_rank = None
            all_r_order = list(arm_r_ckeys)
            if tck in all_r_order:
                sel_r_rank = all_r_order.index(tck) + 1
            elif len(all_r_order) < 25 and tck in padding_cks:
                comb = all_r_order + padding_cks
                if tck in comb[:25]:
                    sel_r_rank = comb[:25].index(tck) + 1
            sel_r_oof_rr = 1.0 / sel_r_rank if (sel_r_rank is not None and sel_r_rank <= 25) else 0.0

            # 2. Clean deduplicated base Arm D sorted in exact Zipf order (`(-writer_zipf_weight, writer_beam_rank)`),
            # using heavy_atom_signature pre-filter to get exact full_arm_r_ckeys in O(~beam_sigs)!
            beam_sigs = {sig for c in arm_d_raw if c.smiles and (sig := heavy_atom_signature(c.smiles)) is not None}
            full_arm_r_ckeys = set(seen_r40)
            if beam_sigs:
                for _, cand, _ in arm_r_eligible:
                    sig = heavy_atom_signature(cand.smiles)
                    if sig is not None and sig in beam_sigs:
                        ck = keyer.key(cand.smiles) or cand.structure_key[:CONNECTIVITY_KEY_LENGTH]
                        if ck:
                            full_arm_r_ckeys.add(ck)

            arm_d_raw.sort(
                key=lambda c: (
                    -(float(c.writer_zipf_weight) if c.writer_zipf_weight is not None else 0.0),
                    int(c.writer_beam_rank) if c.writer_beam_rank is not None else 10**9,
                    c.structure_key,
                )
            )
            arm_d_base: list[PooledCandidate] = []
            arm_d_cks_by_smiles: dict[str, str] = {}
            seen_d: set[str] = set()
            for cand in arm_d_raw:
                ck = keyer.key(cand.smiles) or cand.structure_key[:CONNECTIVITY_KEY_LENGTH]
                if not ck or ck in full_arm_r_ckeys or ck in seen_d:
                    continue
                seen_d.add(ck)
                arm_d_base.append(cand)
                arm_d_cks_by_smiles[cand.smiles] = ck
            if len(arm_d_base) > 1:
                arm_d_base = non_destructive_cluster_defer(arm_d_base, threshold=0.80, max_per_cluster=2)
            arm_d_base_cks = [arm_d_cks_by_smiles[c.smiles] for c in arm_d_base]

            # 2b. Writer-beam hits overlapping `full_arm_r_ckeys - seen_r40` (excluded by `_select_initial_arm_d`).
            # Capture them strictly tagged with `in_arm_r_below_top40=True` & `arm_r_below_top40_is_catalog`
            # in `arm_d_candidates.parquet` without mutating `arm_d_base`, `beam10`, or `R_cross_only`.
            below_candidates: list[tuple[bool, PooledCandidate]] = []
            for _, r_cand, _ in arm_r_eligible:
                if r_cand.in_wr1 or r_cand.in_fp4:
                    below_candidates.append((True, r_cand))
            for d_cand in arm_d_raw:
                below_candidates.append((False, d_cand))
            below_candidates.sort(
                key=lambda item: (
                    -(float(item[1].writer_zipf_weight) if item[1].writer_zipf_weight is not None else 0.0),
                    int(item[1].writer_beam_rank) if item[1].writer_beam_rank is not None else 10**9,
                    item[1].structure_key,
                )
            )
            arm_d_below: list[PooledCandidate] = []
            arm_d_below_cks: list[str] = []
            seen_below: set[str] = set()
            for from_arm_r, cand in below_candidates:
                ck = keyer.key(cand.smiles) or cand.structure_key[:CONNECTIVITY_KEY_LENGTH]
                if not ck or ck in seen_r40 or ck in seen_d or ck in seen_below:
                    continue
                if not from_arm_r and ck not in full_arm_r_ckeys:
                    continue
                if from_arm_r:
                    full_arm_r_ckeys.add(ck)
                seen_below.add(ck)
                arm_d_below.append(cand)
                arm_d_below_cks.append(ck)

            below_cat_cks: set[str] = set()
            if seen_below:
                below_sigs = {
                    sig for c in arm_d_below if c.smiles and (sig := heavy_atom_signature(c.smiles)) is not None
                }
                if below_sigs:
                    for _, r_cand, _ in arm_r_eligible:
                        sig = heavy_atom_signature(r_cand.smiles)
                        if sig is not None and sig in below_sigs:
                            r_ck = keyer.key(r_cand.smiles) or r_cand.structure_key[:CONNECTIVITY_KEY_LENGTH]
                            if r_ck in seen_below:
                                clean_g = r_cand.groups - pure_wr
                                if (
                                    not clean_g
                                    or PoolGroupName.DATABASE in clean_g
                                    or PoolGroupName.PUBCHEM in clean_g
                                ):
                                    below_cat_cks.add(r_ck)
            arm_d_below_is_cat = [ck in below_cat_cks for ck in arm_d_below_cks]

            # 3. Generate Phase-3 `R_cross_only` raw candidates (`beam10 x pool15`), parity with RetrievalPipeline!
            beam10 = [c.smiles for c in arm_d_base[: cross_cfg.crossover_beam_k]]
            pool15 = [c.smiles for c in arm_r_top40[: cross_cfg.crossover_pool_k]]
            excl_fast = {fk for s in (c.smiles for c in arm_d_base) if (fk := _fast_inchi_key(s))}
            for r_ck in full_arm_r_ckeys:
                excl_fast.add(r_ck)
            cross_raw = _cross_provenance_candidates(beam10, pool15, excl_fast, cross_cfg.crossover_max_total)
            cross_sigs = {
                sig for rc in cross_raw if rc.smiles and (sig := heavy_atom_signature(rc.smiles)) is not None
            }
            if cross_sigs:
                for _, cand, _ in arm_r_eligible:
                    sig = heavy_atom_signature(cand.smiles)
                    if sig is not None and sig in cross_sigs:
                        ck = keyer.key(cand.smiles) or cand.structure_key[:CONNECTIVITY_KEY_LENGTH]
                        if ck:
                            full_arm_r_ckeys.add(ck)

            skey = _spectra_cache_key(mol)
            job = uniq_jobs.get(skey)
            if job is None:
                job = {
                    "run_id": run_id,
                    "sample_split": sp,
                    "molecule_id": mid,
                    "spectra": mol.spectra,
                    "spectrum_rows": mol.spectrum_rows,
                    "arm_r_smiles": set(),
                    "arm_d_base_smiles": set(),
                    "arm_d_below_smiles": set(),
                    "cross_raw_smiles": set(),
                    "all_smiles": set(),
                    "has_direct": any(s.adduct in DIRECT_ADDUCTS for s in mol.spectra),
                }
                uniq_jobs[skey] = job
            job["arm_r_smiles"].update(c.smiles for c in arm_r_top40)
            job["arm_d_base_smiles"].update(c.smiles for c in arm_d_base)
            job["arm_d_below_smiles"].update(c.smiles for c in arm_d_below)
            job["cross_raw_smiles"].update(c.smiles for c in cross_raw)
            job["all_smiles"].update(c.smiles for c in arm_r_top40)
            job["all_smiles"].update(c.smiles for c in arm_d_base)
            job["all_smiles"].update(c.smiles for c in arm_d_below)
            job["all_smiles"].update(c.smiles for c in cross_raw)

            c0 = next((c for c in mol.pool if c.rho_novel_cat is not None), None)
            tasks.append(
                {
                    "run_id": run_id,
                    "split": sp,
                    "world": world,
                    "molecule_id": mid,
                    "panel_fold": pf,
                    "true_ck": tck,
                    "true_smiles": mol.true_smiles,
                    "is_class3": bool(world == "nowhere" or not kept.pubchem_holds_solutions),
                    "is_fresh250": bool("s-timstof-fit" in sp and mid in fresh_ids),
                    "is_eval_only": bool(any(sp.startswith(p) for p in EVAL_ONLY_PREFIXES)),
                    "spectra_key": skey,
                    "spectra": mol.spectra,
                    "spectrum_rows": mol.spectrum_rows,
                    "arm_r_top40": arm_r_top40,
                    "arm_r_ckeys": arm_r_ckeys,
                    "arm_r_sel": arm_r_sel,
                    "full_arm_r_ckeys": full_arm_r_ckeys,
                    "arm_d_base": arm_d_base,
                    "arm_d_base_cks": arm_d_base_cks,
                    "arm_d_below": arm_d_below,
                    "arm_d_below_cks": arm_d_below_cks,
                    "arm_d_below_is_cat": arm_d_below_is_cat,
                    "cross_raw": cross_raw,
                    "pool15": pool15,
                    "padding_cks": padding_cks,
                    "sel_r_oof_rr": sel_r_oof_rr,
                    "s110_rr": s110_rr_map.get(mid, float(mol.stored_reciprocal_rank or 0.0)),
                    "max_lib": max_lib,
                    "rho_novel_cat": float(c0.rho_novel_cat)
                    if (c0 is not None and c0.rho_novel_cat is not None)
                    else 0.0,
                    "n_raw_beam": int(c0.n_raw_beam) if (c0 is not None and c0.n_raw_beam is not None) else 0,
                    "top1_in_cat": bool(c0.top1_in_cat)
                    if (c0 is not None and c0.top1_in_cat is not None)
                    else False,
                    "pc_rte_fg_tan": float(c0.pc_rte_fg_tan)
                    if (c0 is not None and c0.pc_rte_fg_tan is not None)
                    else math.nan,
                }
            )
        del kept
        gc.collect()
        print(
            f"  [Phase1 CPU] {sp:24s}: tasks={sum(t['split'] == sp for t in tasks):4d}, "
            f"cum_uniq_gpu_jobs={len(uniq_jobs)} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    return tasks, uniq_jobs


def _compute_reference_readings(
    *,
    data_dir: Path,
    tasks: list[dict[str, Any]],
    keyer: ConnectivityKeyer,
) -> dict[tuple[str, str], dict[str, ReferenceReadings]]:
    """Compute bit-exact `ReferenceReader` `rr_map` per `(split, molecule_id)` for `arm_r_top40` w/ `lib > 0`."""
    prof = named_profile("s110-b-dual-arm-stage-a-twin")
    cfg = retrieval_config(prof)
    needed_by_split: dict[str, set[str]] = defaultdict(set)
    for t in tasks:
        sp = t["split"]
        for c in t["arm_r_top40"]:
            if c.library_score is not None and c.library_score > 0.0:
                needed_by_split[sp].add(c.structure_key)

    if not needed_by_split:
        return {}

    t0 = time.perf_counter()
    # Map materialized world split name -> base retrieval split name (`validation_splits`).
    base_name_of: dict[str, str] = {}
    for sp in needed_by_split:
        if sp.startswith("o-new-held."):
            base_name_of[sp] = "o-new-held"
        elif sp.startswith(("s-timstof-fit.", "s-timstof-held.", "s-timstof.")):
            base_name_of[sp] = "s-timstof"
        elif sp.startswith("s-public."):
            base_name_of[sp] = "s-public"
        elif sp.endswith((".database", ".pubchem", ".nowhere")):
            base_name_of[sp] = sp.rsplit(".", 1)[0]
        else:
            base_name_of[sp] = sp

    base_names = sorted(set(base_name_of.values()))
    settings = AppSettings(data_dir=data_dir)
    repo = CompetitionDataRepository(data_dir)
    training_structures = repo.read_training_structures()
    tables = list(prof.public_sources.structure_tables) if prof.public_sources else []
    external = _with_structure_tables(settings, _external_structures(settings, prof.databases.external), tables)
    _, val_splits, protocol_splits = validation_splits(
        repo,
        training_structures,
        external,
        keyer,
        ",".join(base_names),
        DEFAULT_HELD_OUT_SOURCE,
        TuningExamConfig().molecules,
    )
    ref_names = prof.public_sources.references if prof.public_sources else ()
    ref_files = [PUBLIC_REFERENCE_FILES[name] for name in ref_names]
    repo_with_refs, all_refs, val_splits = validation_references(
        settings,
        prof,
        keyer,
        repo,
        training_structures,
        val_splits,
        protocol_splits[NoveltyProtocol.P2],
        ref_files,
    )
    val_by_name = {vs.name: vs for vs in val_splits}
    preprocessor = SpectrumPreprocessor(cfg.preprocessing)
    peak_cleaner = PeakCleaner(cfg.comparison) if cfg.comparison else None

    out_rr: dict[tuple[str, str], dict[str, ReferenceReadings]] = {}
    # Group splits sharing the same `library_rows` so each SpectralLibrary is read ONCE.
    by_base_split: dict[str, list[str]] = defaultdict(list)
    for sp, bname in base_name_of.items():
        by_base_split[bname].append(sp)

    for bname, sps in by_base_split.items():
        vs = val_by_name.get(bname)
        if vs is None:
            continue
        union_keys: set[str] = set()
        for sp in sps:
            union_keys.update(needed_by_split[sp])
        if not union_keys:
            continue
        lib_df = all_refs.loc[vs.library_rows]
        sub_df = lib_df[lib_df[STRUCTURE_KEY].isin(union_keys)]
        if sub_df.empty:
            continue
        measured_refs: dict[str, Spectrum] = {}
        from src.candidates.structure_index import StructureIndex

        sub_unique = sub_df.drop_duplicates(STRUCTURE_KEY)
        u_keys = [str(k) for k in sub_unique[STRUCTURE_KEY].tolist()]
        u_smiles = [str(s) for s in sub_unique[SMILES].tolist()]
        u_masses = [float(exact_mass(s) or 0.0) for s in u_smiles]
        dummy_idx = StructureIndex(u_keys, u_smiles, u_masses)
        sp_set = set(sps)
        sp_tasks = [t for t in tasks if t["split"] in sp_set]
        ev_list = [
            mass_evidence(Molecule(molecule_id=t["molecule_id"], spectra=t.get("spectra_acq") or t["spectra"]))
            for t in sp_tasks
            if any(c.library_score is not None and c.library_score > 0.0 for c in t["arm_r_top40"])
            and (t.get("spectra_acq") or t["spectra"])
        ]
        spec_lib = read_spectral_library(
            repo_with_refs,
            preprocessor,
            ev_list,
            dummy_idx,
            sub_df,
            cfg.library.search_tolerance_ppm,
            peak_cleaner,
            measured_references=measured_refs,
        )
        reader = ReferenceReader(
            spec_lib,
            cfg.cosine_tolerance,
            MirrorCopyRule(),
            measured_refs,
            peak_weight_readings=cfg.reference_peak_weight_readings,
        )
        for t in sp_tasks:
            ref_cands = [
                Candidate(
                    structure_key=c.structure_key,
                    smiles=c.smiles,
                    score=float(c.library_score or 0.0),
                    mass_error_ppm=float(c.mass_error_ppm),
                )
                for c in t["arm_r_top40"]
                if c.library_score is not None and c.library_score > 0.0
            ]
            if not ref_cands:
                continue
            sp_q = t.get("spectra_acq") or t["spectra"]
            compared = sp_q if peak_cleaner is None else tuple(peak_cleaner.clean(s) for s in sp_q)
            rr_dict: dict[str, ReferenceReadings] = {}
            for rr in reader.readings(compared, ref_cands):
                rr_dict[rr.structure_key] = rr
            if rr_dict:
                out_rr[(t["split"], t["molecule_id"])] = rr_dict
    print(f"  [ReferenceReader] computed {len(out_rr)} mol rr_maps in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_rr


def _attach_split_acquisitions(
    repo: CompetitionDataRepository,
    data_dir: Path,
    tasks: list[dict[str, Any]],
    uniq_jobs: dict[tuple[Any, ...], dict[str, Any]],
) -> None:
    acq_df = repo.read_training_acquisition([COLLISION_ENERGIES, ENERGY_UNIT, INSTRUMENT])
    # Also note: if o-new-held spectrum_rows >= len(acq_df), `_with_acquisition` safely preserves spectra as stored.
    for job in uniq_jobs.values():
        dummy_mol = KeptMolecule(
            molecule_id=job["molecule_id"],
            true_smiles="",
            true_structure_key="",
            spectrum_rows=job["spectrum_rows"],
            spectra=job["spectra"],
            pool=(),
            padding=(),
            stored_reciprocal_rank=None,
        )
        job["spectra_acq"] = tuple(_with_acquisition(dummy_mol, acq_df))
    for t in tasks:
        t["spectra_acq"] = uniq_jobs[t["spectra_key"]]["spectra_acq"]


def _assemble_arm_d_rows(
    slate_cands: list[PooledCandidate],
    slate_cks: list[str],
    slate_is_cross: list[bool],
    slate_cross_meta: list[dict[str, Any]],
    slate_zipf_ord: list[int],
    slate_below_flag: list[bool],
    slate_below_cat: list[bool],
    *,
    t: dict[str, Any],
    u_idx: dict[str, int],
    sp_acq: tuple[Spectrum, ...],
    ens_res_u: EnsemblePeakResult | None,
    j_sp_u: np.ndarray | None,
    j_gf_u: np.ndarray | None,
    j_nt_u: np.ndarray | None,
    rtr_map: dict[str, float],
    clean_r: list[PooledCandidate],
    np_idx: int,
    gen_idx: int,
    cross_cfg: OptionZRepairConfig,
    keep_mask: Sequence[bool] | None = None,
) -> list[dict[str, Any]]:
    kd = len(slate_cands)
    if not kd:
        return []
    sp = t["split"]
    mid = t["molecule_id"]
    pf = t["panel_fold"]
    tck = t["true_ck"]
    d_u_pos = [u_idx[c.smiles] for c in slate_cands]
    d_sub_ens = _safe_slice_ev_or_none(ens_res_u, d_u_pos)
    d_ev = d_sub_ens.evidence if d_sub_ens is not None else None
    d_fg = (
        np.asarray(d_sub_ens.scores, dtype=np.float64)
        if (d_sub_ens is not None and d_sub_ens.scores is not None)
        else np.full(kd, math.nan, dtype=np.float64)
    )
    d_fg_np = (
        np.asarray(d_sub_ens.member_scores[np_idx], dtype=np.float64)
        if (
            d_sub_ens is not None
            and len(d_sub_ens.member_scores) > np_idx
            and d_sub_ens.member_scores[np_idx] is not None
        )
        else np.full(kd, math.nan, dtype=np.float64)
    )
    d_fg_gen = (
        np.asarray(d_sub_ens.member_scores[gen_idx], dtype=np.float64)
        if (
            d_sub_ens is not None
            and len(d_sub_ens.member_scores) > gen_idx
            and d_sub_ens.member_scores[gen_idx] is not None
        )
        else np.full(kd, math.nan, dtype=np.float64)
    )
    if d_sub_ens is not None and d_sub_ens.scores is not None and d_ev is not None:
        d_prec, d_excl = peak_evidence_prec_excl_net(d_sub_ens.scores, d_ev)
    else:
        d_prec = np.full(kd, math.nan, dtype=np.float64)
        d_excl = np.full(kd, math.nan, dtype=np.float64)
    base_mask = np.asarray([not f for f in slate_is_cross], dtype=bool)
    pk_vs_base = _peak_metrics_vs_base(d_ev, d_fg, base_mask)

    d_rtr = np.asarray([rtr_map.get(c.smiles, math.nan) for c in slate_cands], dtype=np.float64)
    d_j_sp = j_sp_u[:, d_u_pos] if j_sp_u is not None else None
    d_j_gf = j_gf_u[d_u_pos] if j_gf_u is not None else None
    d_j_nt = j_nt_u[d_u_pos] if j_nt_u is not None else None

    enriched_d: list[PooledCandidate] = []
    d_sp_mean_arr = np.full(kd, math.nan, dtype=np.float64)
    d_sp_min_arr = np.full(kd, math.nan, dtype=np.float64)
    d_sp_std_arr = np.full(kd, math.nan, dtype=np.float64)
    d_sp_rng_arr = np.full(kd, math.nan, dtype=np.float64)
    d_gf_arr = np.full(kd, math.nan, dtype=np.float64)
    d_nt_arr = np.full(kd, math.nan, dtype=np.float64)
    for i, cand in enumerate(slate_cands):
        if d_j_sp is not None:
            vals = d_j_sp[:, i]
            fin = vals[np.isfinite(vals)]
            if len(fin):
                d_sp_mean_arr[i] = float(fin.mean())
                d_sp_min_arr[i] = float(fin.min())
                d_sp_std_arr[i] = float(fin.std()) if len(fin) > 1 else 0.0
                d_sp_rng_arr[i] = float(fin.max() - fin.min())
        elif cand.decoder_score is not None:
            d_sp_mean_arr[i] = float(cand.decoder_score)
        if d_j_gf is not None and math.isfinite(d_j_gf[i]):
            d_gf_arr[i] = float(d_j_gf[i])
        elif cand.decoder_formula_score is not None:
            d_gf_arr[i] = float(cand.decoder_formula_score)
        if d_j_nt is not None and math.isfinite(d_j_nt[i]):
            d_nt_arr[i] = float(d_j_nt[i])
        enriched_d.append(
            cand.model_copy(
                update={
                    "fragment_explanation": float(d_fg[i]) if math.isfinite(d_fg[i]) else cand.fragment_explanation,
                    "decoder_score": float(d_sp_mean_arr[i]) if math.isfinite(d_sp_mean_arr[i]) else None,
                    "decoder_formula_score": float(d_gf_arr[i]) if math.isfinite(d_gf_arr[i]) else None,
                }
            )
        )

    d_dec_net_arr = d_sp_mean_arr - d_gf_arr
    fg_blk = (
        _safe_z(d_fg)
        + cross_cfg.stage2_fg_prec_weight * _safe_z(d_prec)
        + cross_cfg.stage2_fg_excl_weight * _safe_z(d_excl)
        if np.isfinite(d_fg).any()
        else np.zeros(kd, dtype=np.float64)
    )
    dec_blk = (
        cross_cfg.stage2_dec_net_share * _safe_z(d_dec_net_arr)
        + (1.0 - cross_cfg.stage2_dec_net_share) * _safe_z(d_sp_mean_arr)
        if np.isfinite(d_dec_net_arr).any() or np.isfinite(d_sp_mean_arr).any()
        else np.zeros(kd, dtype=np.float64)
    )
    pure_untouched = fg_blk + cross_cfg.stage2_dec_weight * dec_blk
    pure_untouched = np.where(np.isfinite(pure_untouched), pure_untouched, 0.0)

    v6_d_inp = WideV6DInputs(
        spectra=sp_acq,
        peak_evidence=d_ev,
        fg_pred_prec=d_prec,
        fg_excl_net=d_excl,
        rtr_d2z_score=d_rtr,
        judge_spec_scores=d_j_sp,
        judge_formula_scores=d_j_gf,
        judge_n_tokens=d_j_nt,
        is_crossover=slate_is_cross,
        stage2_pure_untouched=pure_untouched,
    )
    X_d = wide_v6_d_feature_matrix(enriched_d, clean_r, v6_d_inp)

    base_indices = [i for i in range(kd) if not slate_is_cross[i]]
    base_indices.sort(key=lambda i: (-float(pure_untouched[i]), slate_cks[i], enriched_d[i].smiles))
    cand_fps = [morgan2_fingerprint(c.smiles) for c in enriched_d]
    base_top5 = [(slate_cks[i], cand_fps[i]) for i in base_indices[:5] if cand_fps[i] is not None]
    base1_fp = cand_fps[base_indices[0]] if base_indices else None
    pool_fps = [fp for s in t["pool15"] if (fp := morgan2_fingerprint(s)) is not None]
    from rdkit import DataStructs

    out_rows: list[dict[str, Any]] = []
    for i, cand in enumerate(enriched_d):
        if keep_mask is not None and not keep_mask[i]:
            continue
        fp = cand_fps[i]
        tan_b1 = (
            float(DataStructs.TanimotoSimilarity(fp, base1_fp))
            if (fp is not None and base1_fp is not None)
            else math.nan
        )
        b5_fps = [bfp for bck, bfp in base_top5 if bck != slate_cks[i]]
        max_b5 = (
            float(max(DataStructs.BulkTanimotoSimilarity(fp, b5_fps))) if (fp is not None and b5_fps) else math.nan
        )
        max_p15 = (
            float(max(DataStructs.BulkTanimotoSimilarity(fp, pool_fps)))
            if (fp is not None and pool_fps)
            else math.nan
        )
        row_d: dict[str, Any] = {
            "split": sp,
            "molecule_id": mid,
            "panel_fold": pf,
            "true_ck": tck,
            "is_fresh250": t["is_fresh250"],
            "is_eval_only": t["is_eval_only"],
            "is_class3": t["is_class3"],
            "ck": slate_cks[i],
            "smiles": cand.smiles,
            "structure_key": cand.structure_key,
            "is_true": slate_cks[i] == tck,
            "is_crossover": bool(slate_is_cross[i]),
            "in_arm_r_below_top40": bool(slate_below_flag[i]),
            "arm_r_below_top40_is_catalog": bool(slate_below_cat[i]),
            "base_zipf_order": slate_zipf_ord[i],
            **slate_cross_meta[i],
            "fg_score": float(d_fg[i]),
            "fg_np": float(d_fg_np[i]),
            "fg_gen": float(d_fg_gen[i]),
            "fg_pred_prec": float(d_prec[i]),
            "fg_excl_net": float(d_excl[i]),
            "fg_meas_rec": float(pk_vs_base["fg_meas_rec"][i]),
            "fg_idf_cosine": float(pk_vs_base["fg_idf_cosine"][i]),
            "fg_min_scan": float(pk_vs_base["fg_min_scan"][i]),
            "fg_excl_gain_vs_base": float(pk_vs_base["fg_excl_gain_vs_base"][i]),
            "fg_excl_loss_vs_base": float(pk_vs_base["fg_excl_loss_vs_base"][i]),
            "fg_excl_net_vs_base": float(pk_vs_base["fg_excl_net_vs_base"][i]),
            "dec_spectra": float(d_sp_mean_arr[i]),
            "dec_formula": float(d_gf_arr[i]),
            "dec_net": float(d_dec_net_arr[i]),
            "dec_spec_min": float(d_sp_min_arr[i]),
            "dec_spec_std": float(d_sp_std_arr[i]),
            "dec_spec_range": float(d_sp_rng_arr[i]),
            "ws_tokens": float(d_nt_arr[i]),
            "rte_score": float(cand.tower_score) if cand.tower_score is not None else math.nan,
            "rtr_d2z_score": float(d_rtr[i]),
            "fp_sep_score": float(cand.fingerprint_separation_score)
            if cand.fingerprint_separation_score is not None
            else math.nan,
            "stage2_pure_untouched": float(pure_untouched[i]),
            "in_wr1": bool(cand.in_wr1),
            "in_fp4": bool(cand.in_fp4),
            "writer_beam_rank": int(cand.writer_beam_rank) if cand.writer_beam_rank is not None else 999,
            "writer_zipf_weight": float(cand.writer_zipf_weight) if cand.writer_zipf_weight is not None else 0.0,
            "writer_member_share": float(cand.writer_member_share) if cand.writer_member_share is not None else 0.0,
            "writer_seq_score": float(cand.writer_seq_score) if cand.writer_seq_score is not None else math.nan,
            "writer_seq_rank": int(cand.writer_seq_rank) if cand.writer_seq_rank is not None else 999,
            "cbw_max_tan": float(cand.cbw_max_tan) if cand.cbw_max_tan is not None else math.nan,
            "is_cbw_echo": bool(cand.is_cbw_echo) if cand.is_cbw_echo is not None else False,
            "tan_to_pure_base1": tan_b1,
            "max_tan_beam5_other": max_b5,
            "max_tan_pool15": max_p15,
        }
        for col_j, cname in enumerate(WIDE_V6_D_COLS):
            row_d[cname] = float(X_d[i, col_j])
        out_rows.append(row_d)
    return out_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--run-id", default="W6-DEV-TWIN")
    parser.add_argument("--splits", default=",".join(ALL_W6_SPLITS))
    parser.add_argument("--folds", choices=["dev", "conf34", "all"], default="dev")
    parser.add_argument("--canary", action="store_true")
    parser.add_argument("--arm-r-oof", type=Path, default=Path("data/scratch/wide_v6/arm_r_oof_components.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/scratch/wide_v6/feature_dump"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-stage-c", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.canary:
        targets = [("CANARY-STH", "s-timstof-held.nowhere"), ("CANARY-T3F", "t3-far")]
        if args.out_dir == Path("data/scratch/wide_v6/feature_dump"):
            args.out_dir = Path("data/scratch/wide_v6/canary_dump")
        oof_path = None
    else:
        targets = [(args.run_id, s.strip()) for s in args.splits.split(",") if s.strip()]
        oof_path = args.arm_r_oof

    ckpt_dir = args.out_dir / "_ckpt"
    ckpt_p1 = ckpt_dir / "phase1.pkl"
    ckpt_a = ckpt_dir / "stage_a.pkl"
    ckpt_b = ckpt_dir / "stage_b.pkl"
    ckpt_c = ckpt_dir / "stage_c.pkl"
    ckpt_rr = ckpt_dir / "rr_maps.pkl"

    def _save_ckpt(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)

    keyer = RememberingKeyer({})
    cross_cfg = R_cross_only_config()
    prof = named_profile("s110-b-dual-arm-stage-a-twin")
    rules = candidate_rule_set(prof.rules.names)

    start_stage = 0
    np_idx, gen_idx = 0, 1
    if args.resume and not args.dry_run:
        for st_id, p in ((4, ckpt_c), (3, ckpt_b), (2, ckpt_a), (1, ckpt_p1)):
            if p.is_file():
                with p.open("rb") as fh:
                    ck = pickle.load(fh)
                tasks = ck["tasks"]
                uniq_jobs = ck["uniq_jobs"]
                keyer.known.update(ck.get("keyer_known", {}))
                np_idx, gen_idx = ck.get("fg_indices", (0, 1))
                start_stage = st_id
                print(f"[RESUME] Loaded stage={st_id} checkpoint from {p} ({len(tasks)} tasks)", flush=True)
                break

    if args.folds == "dev":
        allowed_folds = DEVELOPMENT_FOLDS
    elif args.folds == "conf34":
        allowed_folds = frozenset({3, 4})
    else:
        allowed_folds = frozenset({0, 1, 2, 3, 4})

    if start_stage < 1:
        oof_lookup = _load_oof_lookup(oof_path)
        fresh_ids = _fresh250_ids(args.data_dir, args.run_id)
        tasks, uniq_jobs = _build_split_tasks(
            data_dir=args.data_dir,
            targets=targets,
            oof_lookup=oof_lookup,
            keyer=keyer,
            fresh_ids=fresh_ids,
            limit=args.limit,
            cross_cfg=cross_cfg,
            allowed_folds=allowed_folds,
        )
        tot_cross_raw = sum(len(t["cross_raw"]) for t in tasks)
        print(
            f"[WORKLIST READY] tasks={len(tasks)}, uniq_gpu_jobs={len(uniq_jobs)}, raw_cross_cands={tot_cross_raw}, "
            f"uniq_all_pairs={sum(len(j['all_smiles']) for j in uniq_jobs.values())}",
            flush=True,
        )
        if args.dry_run:
            print(f"[DRY-RUN PASSED] in {time.perf_counter() - t_start:.1f}s", flush=True)
            return
        repo = CompetitionDataRepository(args.data_dir)
        _attach_split_acquisitions(repo, args.data_dir, tasks, uniq_jobs)
        _save_ckpt(ckpt_p1, {"tasks": tasks, "uniq_jobs": uniq_jobs, "keyer_known": keyer.known})

    if args.dry_run:
        print(f"[DRY-RUN PASSED] in {time.perf_counter() - t_start:.1f}s", flush=True)
        return

    data_dir = args.data_dir
    dec_repo = StructureDecoderRepository(data_dir)
    rte_repo = RoundTripEncoderRepository(data_dir)
    fg_repo = FragmentGeneratorRepository(data_dir)
    fp_repo = FingerprintModelRepository(data_dir)

    if start_stage < 4:
        assert torch.cuda.is_available(), "CUDA required for step3 feature dump!"
        device = torch.device("cuda")
        # Verify zero -everything twins!
        for r_name, check in (
            ("ws-fp4-rte4-cd30", not dec_repo.trained_on_everything("ws-fp4-rte4-cd30")),
            ("rte-1b-all", not rte_repo.trained_on_everything("rte-1b-all")),
            ("rtr-d2z", not rte_repo.trained_on_everything("rtr-d2z")),
            ("pt-fp-sep", not fp_repo.trained_on_everything("pt-fp-sep")),
            ("fg-r1-np", not fg_repo.trained_on_everything("fg-r1-np")),
            ("fg-r1-general", not fg_repo.trained_on_everything("fg-r1-general")),
            ("fg-all-adducts", not fg_repo.trained_on_everything("fg-all-adducts")),
        ):
            assert check, f"REFUSED: {r_name} trained on everything!"
    else:
        device = torch.device("cpu")

    # ------------------------------------------------------------------
    # STAGE A: rte-1b-all + rtr-d2z + pt-fp-sep -> Stage-1 screen on cross_raw + Arm-R rtr/base_rte
    # ------------------------------------------------------------------
    if start_stage < 2:
        ta = time.perf_counter()
        print("[STAGE A] Loading rte-1b-all, rtr-d2z, pt-fp-sep onto CUDA...", flush=True)
        rte_net = rte_repo.load("rte-1b-all", device, local_scoring=True)
        rtr_net = rte_repo.load("rtr-d2z", device, local_scoring=True)
        fp_rte = StructureFingerprinter(
            rte_net.config.reader.fingerprint_radius, rte_net.config.fingerprint_size, cache_size=100_000
        )
        base_rte_scorer = RoundTripScorer(fp_rte, rte_net, device)
        rtr_scorer = RoundTripScorer(fp_rte, rtr_net, device)
        window_scorer = _RoutedRoundTripScorer(
            RoundTripWindowScorer(None, base_rte_scorer, nondirect_scorer=rtr_scorer)
        )

        pt_net = fp_repo.load("pt-fp-sep", device, local_scoring=True)
        pt_pred = NetworkFingerprintPredictor(pt_net, device)
        fp_sep_scorer = FingerprintSeparationScorer(
            StructureFingerprinter(
                pt_net.config.fingerprint_radius, pt_net.config.fingerprint_size, cache_size=100_000
            ),
            pt_pred,
            pt_net.config.adducts,
        )

        for job in uniq_jobs.values():
            sp_acq = job["spectra_acq"]
            # 1. rtr-d2z for ALL smiles in job
            all_smi = sorted(job["all_smiles"])
            if sp_acq and all_smi:
                rtr_vals = np.asarray(rtr_scorer.scores(sp_acq, all_smi), dtype=np.float64)
                job["rtr_map"] = dict(zip(all_smi, rtr_vals.tolist(), strict=True))
            else:
                job["rtr_map"] = {}
            # 2. base rte-1b-all for (all non-direct OR any cross_raw under direct)
            need_rte = sorted(
                job["arm_r_smiles"] | job["cross_raw_smiles"] if not job["has_direct"] else job["cross_raw_smiles"]
            )
            if sp_acq and need_rte:
                rte_vals = np.asarray(base_rte_scorer.scores(sp_acq, need_rte), dtype=np.float64)
                job["rte_map"] = dict(zip(need_rte, rte_vals.tolist(), strict=True))
            else:
                job["rte_map"] = {}
            # 3. pt-fp-sep for cross_raw
            need_fp = sorted(job["cross_raw_smiles"])
            if sp_acq and need_fp:
                fp_vals = np.asarray(fp_sep_scorer.scores(sp_acq, need_fp), dtype=np.float64)
                job["fp_map"] = dict(zip(need_fp, fp_vals.tolist(), strict=True))
            else:
                job["fp_map"] = {}

        del window_scorer, base_rte_scorer, rtr_scorer, fp_sep_scorer, pt_pred, pt_net, rte_net, rtr_net
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[STAGE A] Done in {time.perf_counter() - ta:.1f}s", flush=True)

        # Run CPU Option-Z Stage-1 Screen + mass_errors_ppm <= 15.0 + CandidateRuleSet on cross_raw per task!
        # Also refine each job's `surviving_smiles` so Stages B & C only score surviving crossover candidates!
        written_mass_tol = float(prof.written.generator.mass_tolerance_ppm) if prof.written else 10.0
        for job in uniq_jobs.values():
            job["surviving_smiles"] = (
                set(job["arm_r_smiles"]) | set(job["arm_d_base_smiles"]) | set(job["arm_d_below_smiles"])
            )

        for t in tasks:
            cross_raw: list[RepairCandidate] = t["cross_raw"]
            if not cross_raw:
                t["kept_cross"] = []
                continue
            job = uniq_jobs[t["spectra_key"]]
            use_map = job["rte_map"] if job["has_direct"] else job["rtr_map"]
            fp_map = job["fp_map"]

            class _MapScorer(BaseStructureScorer):
                def __init__(self, m):
                    self.m = m

                def scores(self, spectra, structures):
                    return np.asarray([self.m.get(s, math.nan) for s in structures], dtype=np.float64)

            screened = stage1_screen_fg_free(
                t["spectra_acq"],
                cross_raw,
                rte_scorer=_MapScorer(use_map),
                fp_sep_scorer=_MapScorer(fp_map),
                config=cross_cfg,
                keyer=keyer,
                exclude_keys=t["full_arm_r_ckeys"] | set(t["arm_d_base_cks"]),
            )
            # Filter by exact generator mass tolerance (`10.0` ppm) and CandidateRuleSet (`adduct-atoms`, etc.)
            mass_checked: list[tuple[Any, PooledCandidate, str]] = []
            ev_dummy = mass_evidence(Molecule(molecule_id=t["molecule_id"], spectra=t["spectra_acq"]))
            for sc in screened:
                cand_smi = sc.candidate.smiles
                pm = exact_mass(cand_smi)
                if pm is None:
                    continue
                errs = mass_errors_ppm(ev_dummy, pm)
                med_err = float(np.median(errs))
                if float(np.median(np.abs(errs))) > written_mass_tol:
                    continue
                pc = PooledCandidate(
                    structure_key=sc.candidate.connectivity_key,
                    smiles=cand_smi,
                    mass_error_ppm=med_err,
                    tower_score=float(sc.rte_score),
                    fingerprint_separation_score=sc.fp_sep_score,
                    groups=frozenset({PoolGroupName.WRITTEN}),
                )
                mass_checked.append((sc, pc, cand_smi))
            kept_cross: list[dict[str, Any]] = []
            if mass_checked:
                admitted, _ = rules.kept([x[1] for x in mass_checked], ev_dummy)
                adm_smi = {c.smiles for c in admitted}
                for sc, pc, smi in mass_checked:
                    if smi not in adm_smi:
                        continue
                    ck = keyer.key(smi) or sc.candidate.connectivity_key
                    kept_cross.append(
                        {
                            "pooled": pc,
                            "ck": ck,
                            "rte_score": float(sc.rte_score),
                            "fp_sep_score": sc.fp_sep_score,
                            "rtr_d2z_score": float(job["rtr_map"].get(smi, math.nan)),
                            "cross_pair_type": sc.candidate.cross_pair_type or "other",
                            "cross_min_beam_rank": int(sc.candidate.cross_min_beam_rank),
                            "cross_min_pool_rank": int(sc.candidate.cross_min_pool_rank),
                            "cross_frag_balance": sc.candidate.cross_frag_balance,
                        }
                    )
                    job["surviving_smiles"].add(smi)
            t["kept_cross"] = kept_cross
        _save_ckpt(ckpt_a, {"tasks": tasks, "uniq_jobs": uniq_jobs, "keyer_known": keyer.known})

    # ------------------------------------------------------------------
    # STAGE B: Factorized 3-FG (`fg-r1-np`, `fg-r1-general`, `fg-all-adducts` fallback) + PeakEvidence
    # ------------------------------------------------------------------
    if start_stage < 3:
        tb = time.perf_counter()
        print("[STAGE B] Loading factorized 3-FG onto CUDA...", flush=True)
        fg_block = prof.fragment_judge
        assert fg_block is not None
        match_cfg = MatchConfig(
            peak_weight_cap=fg_block.peak_weight_cap,
            nondirect_condition_weight=fg_block.nondirect_condition_weight,
        )
        fg_members = []
        fg_names = list(fg_block.member_networks)
        max_b = 0
        fg_nets = [fg_repo.load(name, device, local_scoring=True) for name in fg_block.member_networks]
        for net in fg_nets:
            max_b = max(max_b, int(net.config.max_bonds))
        fb_net = None
        fallback_adducts: tuple[str, ...] = ()
        if fg_block.fallback_adducts_network is not None:
            covered = {ad for name in fg_block.member_networks for ad in fg_repo.supported_adducts(name)}
            fallback_adducts = tuple(
                ad for ad in fg_repo.supported_adducts(fg_block.fallback_adducts_network) if ad not in covered
            )
            if fallback_adducts:
                fb_net = fg_repo.load(fg_block.fallback_adducts_network, device, local_scoring=True)
                max_b = max(max_b, int(fb_net.config.max_bonds))
                fg_names.append(fg_block.fallback_adducts_network)
        feat_cache = FragmentFeatureCache(limit=6000, max_bonds=max_b, tree_fragments=True, workers=2)
        for name, net in zip(fg_block.member_networks, fg_nets, strict=True):
            fg_members.append(
                FragmentGeneratorPredictor(
                    net,
                    match_cfg,
                    device,
                    adducts=fg_repo.supported_adducts(name),
                    feature_limit=GENERATOR_FEATURES,
                    tree_fragments=True,
                    feature_cache=feat_cache if int(net.config.max_bonds) == max_b else None,
                )
            )
        if fb_net is not None:
            fg_members.append(
                FragmentGeneratorPredictor(
                    fb_net,
                    match_cfg,
                    device,
                    adducts=fallback_adducts,
                    feature_limit=GENERATOR_FEATURES,
                    tree_fragments=True,
                    feature_cache=feat_cache if int(fb_net.config.max_bonds) == max_b else None,
                )
            )
        fg_predictor = MeanSpectrumPredictor(fg_members)
        np_idx, gen_idx = _fg_member_indices(tuple(fg_names), len(fg_members))

        for job in uniq_jobs.values():
            smiles_u = sorted(job["surviving_smiles"])
            job["union_smiles"] = smiles_u
            job["union_idx"] = {s: i for i, s in enumerate(smiles_u)}
            sp_acq = job["spectra_acq"]
            if sp_acq and smiles_u:
                job["ens_res"] = ensemble_explained_by_peak(fg_predictor, match_cfg, sp_acq, smiles_u)
            else:
                job["ens_res"] = None

        del fg_predictor, fg_members, fg_nets, fb_net, feat_cache
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[STAGE B] Done in {time.perf_counter() - tb:.1f}s", flush=True)
        _save_ckpt(
            ckpt_b,
            {"tasks": tasks, "uniq_jobs": uniq_jobs, "keyer_known": keyer.known, "fg_indices": (np_idx, gen_idx)},
        )

    # ------------------------------------------------------------------
    # STAGE C: Echo-free ws-fp4-rte4-cd30 (AUTO_FP16) multi-scan log-probabilities
    # ------------------------------------------------------------------
    if start_stage < 4:
        tc = time.perf_counter()
        print("[STAGE C] Loading ws-fp4-rte4-cd30 (AUTO_FP16) onto CUDA...", flush=True)
        ws_net = dec_repo.load("ws-fp4-rte4-cd30", device, load_analog_retriever=False)
        assert ws_net.config.analog_stream is None
        ws_judge = DecoderStructureJudge(ws_net, device, DecoderPrecision.AUTO_FP16)
        for job in uniq_jobs.values():
            smiles_u = job["union_smiles"]
            sp_acq = job["spectra_acq"]
            if sp_acq and smiles_u:
                sp_sc, gf_sc, nt_sc = extract_judge_multi_scan_inputs(ws_judge, sp_acq, smiles_u)
                job["judge_spec"] = sp_sc
                job["judge_form"] = gf_sc
                job["judge_nt"] = nt_sc
            else:
                job["judge_spec"] = None
                job["judge_form"] = None
                job["judge_nt"] = None

        del ws_judge, ws_net
        dec_repo._conditioner_cache.clear()
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[STAGE C] Done in {time.perf_counter() - tc:.1f}s", flush=True)
        _save_ckpt(
            ckpt_c,
            {"tasks": tasks, "uniq_jobs": uniq_jobs, "keyer_known": keyer.known, "fg_indices": (np_idx, gen_idx)},
        )

    if args.stop_after_stage_c:
        print(
            f"[STOP-AFTER-STAGE-C] Saved {ckpt_c} in {time.perf_counter() - t_start:.1f}s -> ready for CPU Stage D",
            flush=True,
        )
        return

    # ------------------------------------------------------------------
    # STAGE D (CPU): ReferenceReader + feature matrices + save parquets
    # ------------------------------------------------------------------
    if args.resume and not args.dry_run and ckpt_rr.is_file():
        with ckpt_rr.open("rb") as fh:
            rr_maps = pickle.load(fh)["rr_maps"]
        print(f"[RESUME] Loaded rr_maps checkpoint from {ckpt_rr} ({len(rr_maps)} mols)", flush=True)
    else:
        rr_maps = _compute_reference_readings(data_dir=data_dir, tasks=tasks, keyer=keyer)
        if not args.dry_run:
            _save_ckpt(ckpt_rr, {"rr_maps": rr_maps})

    arm_r_rows: list[dict[str, Any]] = []
    arm_d_rows: list[dict[str, Any]] = []
    mol_rows: list[dict[str, Any]] = []

    for t in tasks:
        sp = t["split"]
        mid = t["molecule_id"]
        pf = t["panel_fold"]
        tck = t["true_ck"]
        job = uniq_jobs[t["spectra_key"]]
        u_idx = job["union_idx"]
        sp_acq = job["spectra_acq"]
        ens_res_u: EnsemblePeakResult | None = job["ens_res"]
        j_sp_u = job["judge_spec"]
        j_gf_u = job["judge_form"]
        j_nt_u = job["judge_nt"]
        rtr_map = job["rtr_map"]
        rte_map = job["rte_map"]

        # --- Arm R Top-40 ---
        clean_r: list[PooledCandidate] = t["arm_r_top40"]
        r_cks: list[str] = t["arm_r_ckeys"]
        r_sel = t["arm_r_sel"]
        kr = len(clean_r)
        if kr:
            r_u_pos = [u_idx[c.smiles] for c in clean_r]
            r_sub_ens = _safe_slice_ev_or_none(ens_res_u, r_u_pos)
            r_ev = r_sub_ens.evidence if r_sub_ens is not None else None
            r_fg_np = (
                r_sub_ens.member_scores[np_idx]
                if (r_sub_ens is not None and len(r_sub_ens.member_scores) > np_idx)
                else None
            )
            r_fg_gen = (
                r_sub_ens.member_scores[gen_idx]
                if (r_sub_ens is not None and len(r_sub_ens.member_scores) > gen_idx)
                else None
            )
            if r_sub_ens is not None and r_sub_ens.scores is not None and r_ev is not None:
                r_prec_new, r_excl_new = peak_evidence_prec_excl_net(r_sub_ens.scores, r_ev)
            else:
                r_prec_new, r_excl_new = None, None
            r_rtr = np.asarray([rtr_map.get(c.smiles, math.nan) for c in clean_r], dtype=np.float64)
            r_base_rte = (
                np.asarray([rte_map.get(c.smiles, math.nan) for c in clean_r], dtype=np.float64)
                if not job["has_direct"]
                else None
            )
            r_j_sp = j_sp_u[:, r_u_pos] if j_sp_u is not None else None
            r_j_gf = j_gf_u[r_u_pos] if j_gf_u is not None else None
            r_j_nt = j_nt_u[r_u_pos] if j_nt_u is not None else None
            v5_inp = WideV5ShortlistInputs(
                raw_selector_score=np.asarray([x[1] for x in r_sel], dtype=np.float64),
                spectral_selector_score=np.asarray([x[2] for x in r_sel], dtype=np.float64),
                peak_reader_score=np.asarray([x[3] for x in r_sel], dtype=np.float64),
                spectra=sp_acq,
                peak_evidence=r_ev,
                fg_np_score=r_fg_np,
                fg_gen_score=r_fg_gen,
                fg_pred_prec_new=r_prec_new,
                fg_excl_net_new=r_excl_new,
                rtr_d2z_score=r_rtr,
                base_rte_score=r_base_rte,
                reference_readings=rr_maps.get((sp, mid), {}),
                judge_spec_scores=r_j_sp,
                judge_formula_scores=r_j_gf,
                judge_n_tokens=r_j_nt,
            )
            X_r, leader_top3, leader_few = wide_v6_r_feature_matrix(clean_r, v5_inp)
            for i, cand in enumerate(clean_r):
                d_sp_mean = (
                    float(np.nanmean(r_j_sp[:, i]))
                    if (r_j_sp is not None and np.isfinite(r_j_sp[:, i]).any())
                    else (float(cand.decoder_score) if cand.decoder_score is not None else math.nan)
                )
                d_gf_val = (
                    float(r_j_gf[i])
                    if (r_j_gf is not None and math.isfinite(r_j_gf[i]))
                    else (float(cand.decoder_formula_score) if cand.decoder_formula_score is not None else math.nan)
                )
                d_net_val = (
                    float(d_sp_mean - d_gf_val)
                    if (math.isfinite(d_sp_mean) and math.isfinite(d_gf_val))
                    else math.nan
                )
                row_r: dict[str, Any] = {
                    "split": sp,
                    "molecule_id": mid,
                    "panel_fold": pf,
                    "true_ck": tck,
                    "is_fresh250": t["is_fresh250"],
                    "is_eval_only": t["is_eval_only"],
                    "ck": r_cks[i],
                    "smiles": cand.smiles,
                    "structure_key": cand.structure_key,
                    "arm_r_pos": i + 1,
                    "is_true": r_cks[i] == tck,
                    "library_score": float(cand.library_score) if cand.library_score is not None else math.nan,
                    "fragment_explanation": float(cand.fragment_explanation)
                    if cand.fragment_explanation is not None
                    else math.nan,
                    "tower_score": float(cand.tower_score) if cand.tower_score is not None else math.nan,
                    "decoder_score": d_sp_mean,
                    "decoder_formula_score": d_gf_val,
                    "dec_net": d_net_val,
                    "leader_top3_covered": float(leader_top3),
                    "leader_few_pairs": float(leader_few),
                }
                for col_j, cname in enumerate(WIDE_V6_R_COLS):
                    row_r[cname] = float(X_r[i, col_j])
                arm_r_rows.append(row_r)
        else:
            leader_top3, leader_few = 0.0, 0.0

        # --- Arm D Base + R_cross_only (+ optional R > 40 writer-beam tagged rows) ---
        arm_d_base: list[PooledCandidate] = t["arm_d_base"]
        arm_d_base_cks: list[str] = t["arm_d_base_cks"]
        arm_d_below: list[PooledCandidate] = t.get("arm_d_below", [])
        arm_d_below_cks: list[str] = t.get("arm_d_below_cks", [])
        arm_d_below_is_cat: list[bool] = t.get("arm_d_below_is_cat", [])
        kept_cross: list[dict[str, Any]] = t["kept_cross"]

        ctrl_cands: list[PooledCandidate] = []
        ctrl_cks: list[str] = []
        ctrl_is_cross: list[bool] = []
        ctrl_cross_meta: list[dict[str, Any]] = []
        ctrl_zipf_ord: list[int] = []
        ctrl_below_flag: list[bool] = []
        ctrl_below_cat: list[bool] = []
        none_meta = {
            "cross_pair_type": "none",
            "cross_min_beam_rank": 99,
            "cross_min_pool_rank": 99,
            "cross_frag_balance": math.nan,
        }
        for b_i, (cand, ck) in enumerate(zip(arm_d_base, arm_d_base_cks, strict=True), start=1):
            ctrl_cands.append(cand)
            ctrl_cks.append(ck)
            ctrl_is_cross.append(False)
            ctrl_cross_meta.append(none_meta)
            ctrl_zipf_ord.append(b_i)
            ctrl_below_flag.append(False)
            ctrl_below_cat.append(False)
        for kc in kept_cross:
            ctrl_cands.append(kc["pooled"])
            ctrl_cks.append(kc["ck"])
            ctrl_is_cross.append(True)
            ctrl_cross_meta.append(
                {
                    "cross_pair_type": kc["cross_pair_type"],
                    "cross_min_beam_rank": kc["cross_min_beam_rank"],
                    "cross_min_pool_rank": kc["cross_min_pool_rank"],
                    "cross_frag_balance": kc["cross_frag_balance"]
                    if kc["cross_frag_balance"] is not None
                    else math.nan,
                }
            )
            ctrl_zipf_ord.append(999)
            ctrl_below_flag.append(False)
            ctrl_below_cat.append(False)

        row_kwargs = {
            "t": t,
            "u_idx": u_idx,
            "sp_acq": sp_acq,
            "ens_res_u": ens_res_u,
            "j_sp_u": j_sp_u,
            "j_gf_u": j_gf_u,
            "j_nt_u": j_nt_u,
            "rtr_map": rtr_map,
            "clean_r": clean_r,
            "np_idx": np_idx,
            "gen_idx": gen_idx,
            "cross_cfg": cross_cfg,
        }
        arm_d_rows.extend(
            _assemble_arm_d_rows(
                ctrl_cands,
                ctrl_cks,
                ctrl_is_cross,
                ctrl_cross_meta,
                ctrl_zipf_ord,
                ctrl_below_flag,
                ctrl_below_cat,
                **row_kwargs,
            )
        )
        if arm_d_below:
            base_ctrl_n = len(arm_d_base)
            ext_cands = [*ctrl_cands[:base_ctrl_n], *arm_d_below, *ctrl_cands[base_ctrl_n:]]
            ext_cks = [*ctrl_cks[:base_ctrl_n], *arm_d_below_cks, *ctrl_cks[base_ctrl_n:]]
            ext_is_cross = [
                *ctrl_is_cross[:base_ctrl_n],
                *([False] * len(arm_d_below)),
                *ctrl_is_cross[base_ctrl_n:],
            ]
            ext_meta = [
                *ctrl_cross_meta[:base_ctrl_n],
                *([none_meta] * len(arm_d_below)),
                *ctrl_cross_meta[base_ctrl_n:],
            ]
            ext_zipf = [
                *ctrl_zipf_ord[:base_ctrl_n],
                *list(range(base_ctrl_n + 1, base_ctrl_n + 1 + len(arm_d_below))),
                *ctrl_zipf_ord[base_ctrl_n:],
            ]
            ext_below_flag = [*([False] * base_ctrl_n), *([True] * len(arm_d_below)), *([False] * len(kept_cross))]
            ext_below_cat = [*([False] * base_ctrl_n), *arm_d_below_is_cat, *([False] * len(kept_cross))]
            arm_d_rows.extend(
                _assemble_arm_d_rows(
                    ext_cands,
                    ext_cks,
                    ext_is_cross,
                    ext_meta,
                    ext_zipf,
                    ext_below_flag,
                    ext_below_cat,
                    keep_mask=ext_below_flag,
                    **row_kwargs,
                )
            )

        arm_r_reach = tck in set(r_cks) or (len(r_cks) < 25 and tck in t["padding_cks"][: 25 - len(r_cks)])
        arm_d_base_reach = tck in set(arm_d_base_cks)
        arm_d_cross_reach = tck in {kc["ck"] for kc in kept_cross}
        arm_d_below_reach = tck in set(arm_d_below_cks)
        arm_d_below_noncat_reach = any(
            ck == tck and not is_cat for ck, is_cat in zip(arm_d_below_cks, arm_d_below_is_cat, strict=True)
        )
        mol_rows.append(
            {
                "split": sp,
                "molecule_id": mid,
                "world": t["world"],
                "panel_fold": pf,
                "true_ck": tck,
                "true_smiles": t["true_smiles"],
                "is_class3": t["is_class3"],
                "is_fresh250": t["is_fresh250"],
                "is_eval_only": t["is_eval_only"],
                "rho_novel_cat": t["rho_novel_cat"],
                "n_raw_beam": t["n_raw_beam"],
                "top1_in_cat": t["top1_in_cat"],
                "pc_rte_fg_tan": t["pc_rte_fg_tan"],
                "max_lib": t["max_lib"],
                "leader_top3_covered": float(leader_top3),
                "leader_few_pairs": float(leader_few),
                "n_arm_r": len(clean_r),
                "n_arm_d_base": len(arm_d_base),
                "n_arm_d_below_top40": len(arm_d_below),
                "n_cross_surviving": len(kept_cross),
                "padding_cks": ";".join(t["padding_cks"]),
                "s110_rr": t["s110_rr"],
                "sel_r_oof_rr": t["sel_r_oof_rr"],
                "arm_r_reach": bool(arm_r_reach),
                "arm_d_base_reach": bool(arm_d_base_reach),
                "arm_d_cross_reach": bool(arm_d_cross_reach),
                "arm_d_below_top40_reach": bool(arm_d_below_reach),
                "arm_d_below_top40_noncat_reach": bool(arm_d_below_noncat_reach),
                "union_reach": bool(arm_r_reach or arm_d_base_reach or arm_d_cross_reach),
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mol_rows).to_parquet(args.out_dir / "mol_summary.parquet", index=False)
    pd.DataFrame(arm_r_rows).to_parquet(args.out_dir / "arm_r_features.parquet", index=False)
    pd.DataFrame(arm_d_rows).to_parquet(args.out_dir / "arm_d_candidates.parquet", index=False)
    mdf = pd.DataFrame(mol_rows)
    for sp, grp in mdf.groupby("split", sort=False):
        print(
            f"  [SUMMARY {sp:24s}] n={len(grp):4d} | selR={grp['sel_r_oof_rr'].mean():.4f} "
            f"s110={grp['s110_rr'].mean():.4f} | reachR={100 * grp['arm_r_reach'].mean():.1f}% "
            f"baseD={100 * grp['arm_d_base_reach'].mean():.1f}% crossD=+{100 * grp['arm_d_cross_reach'].mean():.1f}% "
            f"union={100 * grp['union_reach'].mean():.1f}%",
            flush=True,
        )
    print(f"[STEP 3 COMPLETE] Total time: {time.perf_counter() - t_start:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
