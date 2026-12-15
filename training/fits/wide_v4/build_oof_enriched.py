"""CASMI build oof enriched."""

from __future__ import annotations

import gc
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cli.fit_pubchem_vote import partition
from cli.selector import _fit, _fitted, _profile, _terms_order
from src.candidates.datamodels import (
    FormulaScoringConfig,
    MassEvidence,
    SelectorExposure,
    SelectorForm,
    TowersTerm,
    World,
    WorldPrior,
)
from src.evaluation.selector_analog_term import AnalogTerm
from src.candidates.documented_structures import DocumentationReader
from src.candidates.formula_spectrum_scorer import FormulaSpectrumScorer
from src.candidates.peak_reader import PEAKS, PeakReaderNetwork, reader_scores
from src.candidates.pool_selector import SelectorOrderer, selector_units, world_shift
from src.candidates.repository.documented_structure_repository import PUBCHEM_TABLE, DocumentedStructureRepository
from src.candidates.selector_features import DOCUMENTATION_TERM, paid_penalties
from src.candidates.selector_rank_correction import WIDE_EVIDENCE, _cached_smiles_formula
from src.chem.adduct import adduct_named
from src.chem.formula import FORMULA_ELEMENTS, smiles_formula_vector
from src.chem.fragment_formula import FragmentExplainer
from src.common.settings import AppSettings
from src.evaluation.b_panel import DEVELOPMENT_FOLDS, panel_fold
from src.evaluation.repository.kept_pool_repository import LANDED_FILE, KeptPoolRepository
from src.evaluation.repository.run_trace_repository import RunTraceRepository
from src.evaluation.repository.selector_score_repository import SelectorScoreRepository
from src.evaluation.selector_fast import compact_labelled_pools, load_compact_split
from src.evaluation.selector_reading import RememberingKeyer, fit_members, pool_weights, structure_folds
from src.spectra.datamodels import ElementSignConfig, Spectrum
from src.spectra.element_signs import ElementSignReader, _finite_peaks

DEPTH = 50
MAKE_UP = WorldPrior(references=0.20, database=0.17, pubchem=0.10, nowhere=0.53)
GUARD_CONFIDENCE = 0.8
EXTRA_TERMS = ("fingerprint-separation", "documentation")
CELL_SPECS = (
    ("FF-NP-NEAR-sep", "t1"),
    ("FF-NP-NEAR-sep", "t2-coconut"),
    ("FF-NP-FAR-sep", "t2-far-pubchem"),
    ("FF-NP-FAR-sep", "t3-far"),
)
OOF_TARGETS = (
    # (split, run_id, scores_name, true_undocumented, use_oof_fold)
    ("t1", "FF-NP-NEAR-sep", "ff-np-production-near", False, True),
    ("t2-coconut", "FF-NP-NEAR-sep", "ff-np-production-near", False, True),
    ("t2-far-pubchem", "FF-NP-FAR-sep", "ff-np-production-far", False, True),
    ("t3-far", "FF-NP-FAR-sep", "ff-np-production-far", True, True),
    ("t1-own", "FF-NP-T1OWN-sep", "ff-np-production-t1own", False, True),
    ("s-public.database", "FF-NP-SPUB-sep", "ff-np-production-spub", False, False),
    ("s-public.pubchem", "FF-NP-SPUB-sep", "ff-np-production-spub", False, False),
    ("s-public.nowhere", "FF-NP-SPUB-sep", "ff-np-production-spub", True, False),
    ("s-timstof-fit.database", "FF-NP-ORG", "ff-np-production-fresh", False, False),
    ("s-timstof-fit.pubchem", "FF-NP-ORG", "ff-np-production-fresh", False, False),
    ("s-timstof-fit.nowhere", "FF-NP-ORG", "ff-np-production-fresh", True, False),
    ("p2", "FF-NP-250-sep", "ff-np-production-250", False, False),
    ("p2-pubchem", "FF-NP-250-sep", "ff-np-production-250", False, False),
)
_WORLD_LIST = list(World)
_FORMULA_SCORER = FormulaSpectrumScorer(FragmentExplainer(), FormulaScoringConfig())
_SIGN_CONFIG = ElementSignConfig()
_SIGN_READER = ElementSignReader(_SIGN_CONFIG)


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def decompose_compact_scores(
    molecule,
    pool,
    fitted,
    terms_order,
    moved_prior,
    network: PeakReaderNetwork,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(guarded_score, raw_selector_score, spectral_selector_score, peak_reader_score)` bit-exact."""
    n = molecule.pool_size
    if n == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z, z
    units_map = selector_units(fitted)
    units = np.array([units_map[name] for name in terms_order.feature_names], dtype=np.float64)
    width = pool.features.shape[1]

    # Spectral terms only (zero out `documentation`, zero out group penalties, zero out world_shift!)
    spectral_units = units[:width].copy()
    for i, name in enumerate(terms_order.feature_names[:width]):
        if name == DOCUMENTATION_TERM:
            spectral_units[i] = 0.0

    pr_raw = (
        reader_scores(network, pool.peak_tokens).astype(np.float64)
        if pool.peak_tokens is not None
        else np.zeros(n, dtype=np.float64)
    )
    pr_scaled = pr_raw / fitted.scale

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
        if leads.any():
            guarded = np.where(leads, SelectorOrderer.LEAD + lib_zero, guarded)
    return guarded, raw, spectral, pr_raw


def compute_landed_features_for_split(
    kept_repo: KeptPoolRepository,
    run_id: str,
    split: str,
    shortlist_pool_idx_by_mol: dict[str, list[int]],
    shortlist_formulas_by_mol: dict[str, list[str | None]],
) -> dict[str, dict[str, np.ndarray]]:
    """Compute top-16 peak-level `kept_landed` decomposition (Table F / Probe 1) for each molecule's K=50 shortlist.

    Aligned strictly to top-16 peaks/scan (`PEAKS = 16`) so OOF and serving match bit-for-bit.
    """
    folder = kept_repo.split_dir(run_id, split)
    tbl = pq.read_table(
        folder / LANDED_FILE,
        columns=["molecule_id", "peak_shares", "landed", "generated"],
    )
    mids = tbl.column("molecule_id").to_pylist()
    peak_shares_col = tbl.column("peak_shares").to_pylist()
    landed_col = tbl.column("landed").to_pylist()
    gen_col = tbl.column("generated").to_pylist()

    scans_by_mol: dict[str, list[tuple[np.ndarray, list, list]]] = {}
    for mid, ps, lnd, gen in zip(mids, peak_shares_col, landed_col, gen_col, strict=True):
        if mid not in shortlist_pool_idx_by_mol:
            continue
        scans_by_mol.setdefault(mid, []).append((np.asarray(ps, dtype=np.float64), lnd, gen))

    out: dict[str, dict[str, np.ndarray]] = {}
    for mid, pool_idxs in shortlist_pool_idx_by_mol.items():
        k = len(pool_idxs)
        res = {
            "fg_pred_prec": np.full(k, np.nan, dtype=np.float64),
            "fg_meas_rec": np.full(k, np.nan, dtype=np.float64),
            "fg_idf_cosine": np.full(k, np.nan, dtype=np.float64),
            "fg_excl_gain": np.full(k, np.nan, dtype=np.float64),
            "fg_excl_loss": np.full(k, np.nan, dtype=np.float64),
            "fg_min_scan": np.full(k, np.nan, dtype=np.float64),
            "fg_scan_spread": np.full(k, np.nan, dtype=np.float64),
            "fg_n_scans": np.zeros(k, dtype=np.float64),
        }
        scans = scans_by_mol.get(mid)
        if not scans or k == 0:
            out[mid] = res
            continue

        # Formula groupings for exclusive peak contrast against best other same-formula candidate
        formulas = shortlist_formulas_by_mol[mid]
        fgroups: dict[str, list[int]] = {}
        for pos, f in enumerate(formulas):
            fgroups.setdefault(f if f is not None else f"__u_{pos}", []).append(pos)

        n_scans = len(scans)
        scan_cos = np.full((n_scans, k), np.nan, dtype=np.float64)
        scan_prec = np.full((n_scans, k), np.nan, dtype=np.float64)
        scan_rec = np.full((n_scans, k), np.nan, dtype=np.float64)
        scan_idf = np.full((n_scans, k), np.nan, dtype=np.float64)
        scan_eg = np.full((n_scans, k), np.nan, dtype=np.float64)
        scan_el = np.full((n_scans, k), np.nan, dtype=np.float64)

        for s_i, (ps, lnd, gen) in enumerate(scans):
            m = ps[:PEAKS]
            n_p = len(m)
            if n_p == 0 or float(m.sum()) <= 0.0:
                continue
            m_norm = m / float(m.sum())
            p_mat = np.zeros((k, n_p), dtype=np.float64)
            valid = np.zeros(k, dtype=bool)
            for pos, p_idx in enumerate(pool_idxs):
                if p_idx < len(gen) and gen[p_idx]:
                    valid[pos] = True
                    row_l = lnd[p_idx]
                    p_mat[pos, : len(row_l[:n_p])] = row_l[:n_p]
            if not valid.any():
                continue

            # Standard cosine & precision & recall
            cos_v = np.sum(np.sqrt(np.maximum(m_norm[None, :] * p_mat, 0.0)), axis=1)
            prec_v = np.sum(p_mat, axis=1)
            rec_v = np.sum(m_norm[None, :] * (p_mat > 0.01), axis=1)

            # Peak-specificity IDF cosine across valid shortlisted candidates
            n_valid = int(valid.sum())
            df = np.sum(p_mat[valid] > 0.01, axis=0)
            idf_w = np.log((n_valid + 1.0) / (df + 1.0))
            m_idf = m_norm * idf_w
            m_idf_sum = float(m_idf.sum())
            if m_idf_sum > 1e-12:
                m_idf_norm = m_idf / m_idf_sum
                idf_v = np.sum(np.sqrt(np.maximum(m_idf_norm[None, :] * p_mat, 0.0)), axis=1)
            else:
                idf_v = cos_v

            # Exclusive peak gain/loss vs best other candidate inside the same formula (or slate leader if singleton)
            eg_v = np.zeros(k, dtype=np.float64)
            el_v = np.zeros(k, dtype=np.float64)
            for grp_pos in fgroups.values():
                v_grp = [p for p in grp_pos if valid[p]]
                if len(v_grp) < 2:
                    continue
                # Find top-1 and top-2 by cos_v within formula
                order = sorted(v_grp, key=lambda p: cos_v[p], reverse=True)
                best1, best2 = order[0], order[1]
                for p in v_grp:
                    ref = best2 if p == best1 else best1
                    expl_p = p_mat[p] > 0.01
                    expl_r = p_mat[ref] > 0.01
                    eg_v[p] = float(m_norm[expl_p & (~expl_r)].sum())
                    el_v[p] = float(m_norm[(~expl_p) & expl_r].sum())

            scan_cos[s_i, valid] = cos_v[valid]
            scan_prec[s_i, valid] = prec_v[valid]
            scan_rec[s_i, valid] = rec_v[valid]
            scan_idf[s_i, valid] = idf_v[valid]
            scan_eg[s_i, valid] = eg_v[valid]
            scan_el[s_i, valid] = el_v[valid]

        counts = np.sum(np.isfinite(scan_cos), axis=0)
        has_any = counts > 0
        res["fg_n_scans"] = counts.astype(np.float64)
        if has_any.any():
            res["fg_pred_prec"][has_any] = np.nanmean(scan_prec[:, has_any], axis=0)
            res["fg_meas_rec"][has_any] = np.nanmean(scan_rec[:, has_any], axis=0)
            res["fg_idf_cosine"][has_any] = np.nanmean(scan_idf[:, has_any], axis=0)
            res["fg_excl_gain"][has_any] = np.nanmean(scan_eg[:, has_any], axis=0)
            res["fg_excl_loss"][has_any] = np.nanmean(scan_el[:, has_any], axis=0)
            s_min = np.nanmin(scan_cos[:, has_any], axis=0)
            s_max = np.nanmax(scan_cos[:, has_any], axis=0)
            res["fg_min_scan"][has_any] = s_min
            res["fg_scan_spread"][has_any] = s_max - s_min
        out[mid] = res
    return out


def soft_element_signs(spectra: list[Spectrum]) -> tuple[float, float]:
    """Continuous soft Cl/Br isotope ratio (+1.998 Da) and Br- negative-ion (m/z 78.9189) share."""
    iso_ratio = 0.0
    br_share = 0.0
    cfg = _SIGN_CONFIG
    for spec in spectra:
        mzs, ints = _finite_peaks(spec)
        if not len(mzs):
            continue
        max_i = float(ints.max())
        if max_i <= 0.0:
            continue
        if spec.adduct in cfg.partner_adducts:
            prec = _SIGN_READER._strongest_near(mzs, ints, spec.precursor_mz)
            if prec is not None and ints[prec] >= cfg.precursor_share * max_i:
                part = _SIGN_READER._strongest_near(mzs, ints, mzs[prec] + cfg.partner_shift)
                if part is not None:
                    iso_ratio = max(iso_ratio, float(min(ints[part] / ints[prec], 2.0)))
        if spec.adduct in cfg.bromide_adducts:
            near = np.abs(mzs - cfg.bromide_mz) <= cfg.bromide_tolerance
            if near.any():
                br_share = max(br_share, float(ints[near].max() / max_i))
    return iso_ratio, br_share


def compute_spectrum_and_formula_features(
    spectra: list[Spectrum],
    smiles_list: list[str | None],
    formulas: list[str | None],
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Query spectrum context + mass-error-free `FormulaSpectrumScorer` + soft `ElementSigns`."""
    n_spec = len(spectra)
    adducts_str = [s.adduct for s in spectra]
    has_pos = any(a.endswith("+") for a in adducts_str)
    has_neg = any(a.endswith("-") for a in adducts_str)
    log_peaks = float(np.mean([math.log1p(len(s.mzs)) for s in spectra])) if n_spec else 0.0
    iso_ratio, br_share = soft_element_signs(spectra)
    ctx = {
        "n_spectra": float(n_spec),
        "has_pos_and_neg": float(has_pos and has_neg),
        "mean_log_peaks": log_peaks,
    }

    k = len(formulas)
    f_expl = np.full(k, np.nan, dtype=np.float64)
    f_lways = np.full(k, np.nan, dtype=np.float64)
    has_cl_br = np.zeros(k, dtype=np.float64)
    has_br = np.zeros(k, dtype=np.float64)
    cl_idx, br_idx = FORMULA_ELEMENTS.index("Cl"), FORMULA_ELEMENTS.index("Br")

    uniq_vecs: list[np.ndarray] = []
    f_to_idx: dict[str, int] = {}
    for pos, (smi, f) in enumerate(zip(smiles_list, formulas, strict=True)):
        if f is None or not smi:
            continue
        if f not in f_to_idx:
            vec = smiles_formula_vector(smi)
            if vec is not None:
                f_to_idx[f] = len(uniq_vecs)
                uniq_vecs.append(vec)
        if f in f_to_idx:
            vec = uniq_vecs[f_to_idx[f]]
            if vec[cl_idx] > 0 or vec[br_idx] > 0:
                has_cl_br[pos] = 1.0
            if vec[br_idx] > 0:
                has_br[pos] = 1.0

    # Mass-error-free FormulaSpectrumScorer on unique formulas (strictly NO error_ppm!)
    if uniq_vecs and spectra:
        try:
            adduct_objs = tuple(adduct_named(s.adduct) for s in spectra)
            ev = MassEvidence(
                molecule_id="",
                spectra=tuple(spectra),
                measured_spectra=tuple(spectra),
                adducts=adduct_objs,
                neutral_masses=tuple(0.0 for _ in spectra),
            )
            scores = _FORMULA_SCORER.scores(ev, np.vstack(uniq_vecs))
            for pos, f in enumerate(formulas):
                if f in f_to_idx:
                    ui = f_to_idx[f]
                    f_expl[pos] = float(scores.explained[ui])
                    f_lways[pos] = float(scores.log_ways[ui])
        except Exception:
            pass

    cl_br_feat = iso_ratio * has_cl_br
    br_feat = br_share * has_br
    return ctx, f_expl, f_lways, cl_br_feat, br_feat


def main() -> None:
    t0 = time.perf_counter()
    settings = AppSettings()
    data_dir = settings.data_dir
    out_dir = Path("data/scratch/wide_v4/oof_enriched")
    out_dir.mkdir(parents=True, exist_ok=True)

    kept_repo = KeptPoolRepository(data_dir)
    trace_repo = RunTraceRepository(data_dir)
    score_repo = SelectorScoreRepository(data_dir)
    docs = DocumentedStructureRepository(data_dir).load(PUBCHEM_TABLE)

    run_profile, _ = _profile(settings, "FF-NP-NEAR-sep", None)
    terms_order = _terms_order(run_profile, EXTRA_TERMS, TowersTerm.ROUND_TRIP)
    parent_terms = _terms_order(run_profile)

    sel_json = json.loads(
        (data_dir / "models" / "selector" / "pch-st-r450w-n10-doc-sep-rt-tte-fg-r1-np.json").read_text(
            encoding="utf-8"
        )
    )
    stand_at_prior = WorldPrior(**sel_json["fitted_prior"])

    print("[1/3] Loading 4 training cells and fitting exact 5 OOF fold + 1 whole-4-cell selectors...", flush=True)
    cell_mols = []
    cell_pools = []
    str_cache: dict[str, str] = {}
    for run_id, split in CELL_SPECS:
        loaded = load_compact_split(
            kept_repo,
            trace_repo,
            run_id,
            split,
            form=SelectorForm.NETWORK,
            terms_order=terms_order,
            parent_terms_order=parent_terms,
            guard_confidence=GUARD_CONFIDENCE,
            feature_set="landed-fingerprint-separation-documentation-v1",
            towers_term=TowersTerm.ROUND_TRIP,
            places_term=run_profile.towers_term,
            analog_term=AnalogTerm.ANALOG,
            submitted_groups=run_profile.submitted_groups,
            documented_structures=docs,
            keep_ranking_data=True,
            load_tokens=True,
            string_cache=str_cache,
        )
        cell_mols.extend(loaded.molecules)
        cell_pools.extend(loaded.pools)

    cell_weights = pool_weights(cell_mols, MAKE_UP)
    folds = structure_folds(cell_mols, seed=0, stable=False)
    fold_by_split_mid = {(m.split, m.molecule_id): int(f) for m, f in zip(cell_mols, folds, strict=True)}
    # Also map fold_key -> fold for t1-own
    fold_by_key = {m.fold_name: int(f) for m, f in zip(cell_mols, folds, strict=True)}

    def _fit_indices(inside_indices: list[int]):
        w = pool_weights(cell_mols, MAKE_UP, inside_indices)
        labelled = compact_labelled_pools(
            cell_mols,
            cell_pools,
            w,
            inside_indices,
            true_twins_as_wrong=False,
        )
        fit_res = _fit(
            SelectorForm.NETWORK,
            terms_order,
            labelled,
            0.001,
            "listwise",
            False,
            0,
            False,
            None,
            "landed-fingerprint-separation-documentation-v1",
            until_converged=False,
            cut_by_form_c=False,
        )
        fitted = _fitted(
            terms_order,
            fit_res,
            labelled,
            [cell_mols[i] for i in inside_indices],
            MAKE_UP,
            GUARD_CONFIDENCE,
            0.001,
            (),
            SelectorExposure.SELECTOR_POOLS,
            PUBCHEM_TABLE,
            true_twins_left_out=True,
        )
        net = PeakReaderNetwork.of(fitted.reader_weights)
        return fitted, stand_at_prior, net

    fold_models: dict[int, tuple] = {}
    for held in range(int(folds.max()) + 1):
        inside = fit_members(cell_mols, len(cell_mols), folds, held, "none", False, False)
        fold_models[held] = _fit_indices(inside)
        print(f"  fitted fold {held}: scale={fold_models[held][0].scale:.7f}", flush=True)

    whole_model = _fit_indices(list(range(len(cell_mols))))
    print(f"  fitted whole-4-cell: scale={whole_model[0].scale:.7f} (expected 8.0935529)", flush=True)
    assert abs(whole_model[0].scale - 8.0935529) < 1e-4, f"Scale mismatch: {whole_model[0].scale}"

    # Free training cell arrays before streaming target splits
    cell_mols.clear()
    cell_pools.clear()
    del str_cache
    gc.collect()
    print(f"  selectors ready in {time.perf_counter() - t0:.1f}s (RSS={rss_gb():.2f} GB)", flush=True)

    # Identify the 500 calibration molecule IDs in s-timstof-fit (strictly exclude blind 250 fresh-250!)
    fit_truth = kept_repo.load_true_structures("FF-NP-ORG", "s-timstof-fit.database")
    fit_ids_sorted = sorted(fit_truth["molecule_id"].unique(), key=partition)
    assert len(fit_ids_sorted) == 750
    cal_mids = set(fit_ids_sorted[250:])  # 500 calibration molecules; ids[:250] are SEALED fresh-250!

    # Identify unexposed p2-dev folds 0-2 molecule IDs (strictly exclude folds 3-4!)
    p2_keyer = RememberingKeyer({})
    p2_truth = kept_repo.load_true_structures("FF-NP-250-sep", "p2")
    p2_dev_mids = {
        row.molecule_id
        for row in p2_truth.itertuples()
        if panel_fold(p2_keyer.key(row.true_smiles) or row.true_structure_key or row.molecule_id)
        in DEVELOPMENT_FOLDS
    }
    print(f"  cal_mids={len(cal_mids)}, p2_dev_mids={len(p2_dev_mids)}", flush=True)

    shared_keyer = RememberingKeyer({})
    loaded_runs: set[str] = set()

    print("[2/3] Scoring & enriching all 13 OOF + p2-dev splits at DEPTH=50...", flush=True)
    for split, run_id, scores_name, true_undoc, use_oof_fold in OOF_TARGETS:
        ts = time.perf_counter()
        allowed_mids: set[str] | None = None
        if split.startswith("s-timstof-fit."):
            allowed_mids = cal_mids
        elif split in ("p2", "p2-pubchem"):
            allowed_mids = p2_dev_mids

        if run_id not in loaded_runs:
            shared_keyer.known.update(trace_repo.load_ranking_keys(run_id))
            shared_keyer.known.update(trace_repo.load_pool_keys(run_id))
            loaded_runs.add(run_id)
        for by_s in (trace_repo.load_connectivity_keys(run_id, split) or {}).values():
            shared_keyer.known.update(by_s)

        loaded = load_compact_split(
            kept_repo,
            trace_repo,
            run_id,
            split,
            form=SelectorForm.NETWORK,
            terms_order=terms_order,
            parent_terms_order=parent_terms,
            guard_confidence=GUARD_CONFIDENCE,
            feature_set="landed-fingerprint-separation-documentation-v1",
            towers_term=TowersTerm.ROUND_TRIP,
            places_term=run_profile.towers_term,
            analog_term=AnalogTerm.ANALOG,
            submitted_groups=run_profile.submitted_groups,
            documented_structures=docs,
            keep_ranking_data=True,
            load_tokens=True,
        )

        # Load saved selector scores to verify bit-exact parity on all unguarded rows!
        saved_tbl = score_repo.load_split(
            scores_name,
            split,
            ["molecule_id", "place", "smiles", "structure_key", "score", "guard_led", "dropped", "rank"],
        )
        if allowed_mids is not None:
            saved_tbl = saved_tbl[saved_tbl["molecule_id"].isin(allowed_mids)].copy()

        # Load raw pool columns (WIDE_EVIDENCE, groups, padding)
        kept_df = kept_repo.load_pool_columns(
            run_id, split, ["molecule_id", "structure_key", "smiles", "place", "in_pool", "groups", *WIDE_EVIDENCE]
        )
        if allowed_mids is not None:
            kept_df = kept_df[kept_df["molecule_id"].isin(allowed_mids)].copy()
        truth_df = kept_repo.load_true_structures(run_id, split)
        if allowed_mids is not None:
            truth_df = truth_df[truth_df["molecule_id"].isin(allowed_mids)].copy()
        truth_map = dict(zip(truth_df["molecule_id"], truth_df["true_smiles"], strict=True))

        # Anti-leak DocumentationReader
        if true_undoc:
            absent_keys = frozenset(set(truth_df["true_structure_key"].dropna().astype(str)) - {""})
            doc_reader = DocumentationReader(docs, absent_keys)
        else:
            doc_reader = DocumentationReader(docs, frozenset())

        # Load spectra without pools for spectrum context + FormulaSpectrumScorer + ElementSigns
        kept_spec = kept_repo.load_without_pools(run_id, split)
        spectra_by_mol = {m.molecule_id: list(m.spectra) for m in kept_spec.molecules}

        # Map compact molecules by molecule_id
        compact_by_mid = {
            m.molecule_id: (m, p)
            for m, p in zip(loaded.molecules, loaded.pools, strict=True)
            if allowed_mids is None or m.molecule_id in allowed_mids
        }

        # Pre-index kept in_pool rows by (molecule_id, structure_key, smiles) -> row dict, and padding by mid
        in_pool_df = kept_df[kept_df["in_pool"]].reset_index(drop=True)
        pad_df = kept_df[~kept_df["in_pool"]].sort_values("place")
        pad_indices = pad_df.groupby("molecule_id", sort=False).indices
        pad_smiles_all = pad_df["smiles"].tolist()

        # Merge saved scores with compact decomposed scores per molecule
        # Note: compact molecule pool order IS kept_pool in_pool order (place 0..N-1)!
        decomp_by_mid: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = {}
        for mid, (cmol, cpool) in compact_by_mid.items():
            if use_oof_fold:
                f_id = fold_by_split_mid.get((split, mid))
                if f_id is None:
                    f_id = fold_by_key[cmol.fold_name]
                fitted, moved, net = fold_models[f_id]
            else:
                fitted, moved, net = whole_model
            g_sc, raw_sc, spec_sc, pr_sc = decompose_compact_scores(cmol, cpool, fitted, terms_order, moved, net)
            decomp_by_mid[mid] = (g_sc, raw_sc, spec_sc, pr_sc, float(fitted.scale))

        # Build lookup from (mid, place) -> decomposed scores on eligible saved rows & verify parity!
        eligible = saved_tbl[~saved_tbl["dropped"]].sort_values(
            ["score", "place"], ascending=[False, True], kind="stable"
        )
        rows = eligible.merge(
            in_pool_df.drop(columns="place"),
            on=["molecule_id", "structure_key", "smiles"],
            how="left",
            validate="one_to_one",
        )
        assert not rows["in_pool"].isna().any()

        # Attach decomposed scores via (molecule_id, place)
        n_rows = len(rows)
        raw_col = np.full(n_rows, np.nan, dtype=np.float64)
        spec_col = np.full(n_rows, np.nan, dtype=np.float64)
        pr_col = np.full(n_rows, np.nan, dtype=np.float64)
        sc_scale_col = np.full(n_rows, np.nan, dtype=np.float64)
        guard_check_diffs: list[float] = []

        r_mids = rows["molecule_id"].tolist()
        r_places = rows["place"].to_numpy(dtype=np.int64)
        r_saved_sc = rows["score"].to_numpy(dtype=np.float64)
        r_guard = rows["guard_led"].fillna(False).to_numpy(dtype=bool)
        for i in range(n_rows):
            mid = r_mids[i]
            pl = int(r_places[i])
            g_sc, r_sc, sp_sc, pr_sc, scale_v = decomp_by_mid[mid]
            raw_col[i] = r_sc[pl]
            spec_col[i] = sp_sc[pl]
            pr_col[i] = pr_sc[pl]
            sc_scale_col[i] = scale_v
            if not r_guard[i]:
                guard_check_diffs.append(abs(float(r_sc[pl]) - float(r_saved_sc[i])))
            else:
                guard_check_diffs.append(abs(float(g_sc[pl]) - float(r_saved_sc[i])))

        max_diff = max(guard_check_diffs) if guard_check_diffs else 0.0
        assert max_diff < 1e-4, f"{split}: selector parity failed max_diff={max_diff:.3e}"

        # Select top-50 distinct connectivity keys per molecule (identical to collect --depth 50)
        elig_indices = rows.groupby("molecule_id", sort=False).indices
        skeys_all = rows["structure_key"].tolist()
        smiles_all = rows["smiles"].tolist()
        groups_all = rows["groups"].tolist()
        ev_all = {name: rows[name].tolist() for name in WIDE_EVIDENCE}

        shortlist_pool_idx: dict[str, list[int]] = {}
        shortlist_formulas: dict[str, list[str | None]] = {}
        mol_records: list[dict] = []

        for mid, answer in truth_map.items():
            correct = shared_keyer.key(answer)
            seen: set[str] = set()
            picked_rows: list[int] = []
            picked_pool_places: list[int] = []
            picked_labels: list[int] = []
            picked_docs: list[float | None] = []
            picked_formulas: list[str | None] = []

            idxs = elig_indices.get(mid)
            if idxs is not None:
                for r_i in idxs:
                    smi = smiles_all[r_i]
                    key = shared_keyer.key(smi)
                    if not key or key in seen:
                        continue
                    seen.add(key)
                    is_ans = int(key == correct)
                    skey = skeys_all[r_i]
                    doc_v = None if (true_undoc and is_ans) else doc_reader.documentation_of(skey)
                    picked_rows.append(int(r_i))
                    picked_pool_places.append(int(r_places[r_i]))
                    picked_labels.append(is_ans)
                    picked_docs.append(doc_v)
                    picked_formulas.append(_cached_smiles_formula(smi) if isinstance(smi, str) and smi else None)
                    if len(picked_rows) == DEPTH:
                        break

            # Padding check
            labels_25 = picked_labels[:25]
            rank_25 = labels_25.index(1) + 1 if 1 in labels_25 else 0
            padding_rr = 0.0
            p_idxs = pad_indices.get(mid)
            if not rank_25 and len(picked_rows) < 25 and p_idxs is not None:
                for p_i in p_idxs:
                    key = shared_keyer.key(pad_smiles_all[p_i])
                    if key is None or key in seen:
                        continue
                    seen.add(key)
                    if key == correct:
                        padding_rr = 1.0 / len(seen)
                        break
                    if len(seen) == 25:
                        break

            shortlist_pool_idx[mid] = picked_pool_places
            shortlist_formulas[mid] = picked_formulas
            mol_records.append(
                {
                    "mid": mid,
                    "correct": correct,
                    "rows": picked_rows,
                    "labels": picked_labels,
                    "docs": picked_docs,
                    "formulas": picked_formulas,
                    "padding_rr": padding_rr,
                }
            )

        # Compute top-16 peak-level kept_landed features for this split's shortlisted candidates
        landed_feats = compute_landed_features_for_split(
            kept_repo, run_id, split, shortlist_pool_idx, shortlist_formulas
        )

        # Assemble enriched split DataFrame
        out_rows: list[dict] = []
        for rec in mol_records:
            mid = rec["mid"]
            picked = rec["rows"]
            if not picked:
                row_d = {
                    "split": split,
                    "molecule_id": mid,
                    "fold_key": rec["correct"],
                    "place": 0,
                    "label": 0,
                    "padding_rr": rec["padding_rr"],
                    "smiles": None,
                    "groups": "",
                    "selector_score": np.nan,
                    "guard_led": False,
                    "documentation": np.nan,
                    "raw_selector_score": np.nan,
                    "spectral_selector_score": np.nan,
                    "peak_reader_score": np.nan,
                    "selector_scale": np.nan,
                    "fg_pred_prec": np.nan,
                    "fg_meas_rec": np.nan,
                    "fg_idf_cosine": np.nan,
                    "fg_excl_gain": np.nan,
                    "fg_excl_loss": np.nan,
                    "fg_min_scan": np.nan,
                    "fg_scan_spread": np.nan,
                    "fg_n_scans": 0.0,
                    "n_spectra": 0.0,
                    "has_pos_and_neg": 0.0,
                    "mean_log_peaks": 0.0,
                    "formula_explained": np.nan,
                    "formula_log_ways": np.nan,
                    "cl_br_iso_ratio": 0.0,
                    "br_neg_ion": 0.0,
                }
                for ev_name in WIDE_EVIDENCE:
                    row_d[ev_name] = np.nan
                out_rows.append(row_d)
                continue

            lf = landed_feats[mid]
            ctx, f_expl, f_lways, cl_br_f, br_f = compute_spectrum_and_formula_features(
                spectra_by_mol.get(mid, []), [smiles_all[r_i] for r_i in picked], rec["formulas"]
            )
            for pos, r_i in enumerate(picked):
                row_d = {
                    "split": split,
                    "molecule_id": mid,
                    "fold_key": rec["correct"],
                    "place": pos + 1,
                    "label": rec["labels"][pos],
                    "padding_rr": rec["padding_rr"],
                    "smiles": smiles_all[r_i],
                    "groups": groups_all[r_i] or "",
                    "selector_score": float(r_saved_sc[r_i]),
                    "guard_led": bool(r_guard[r_i]),
                    "documentation": np.nan if rec["docs"][pos] is None else float(rec["docs"][pos]),
                    "raw_selector_score": float(raw_col[r_i]),
                    "spectral_selector_score": float(spec_col[r_i]),
                    "peak_reader_score": float(pr_col[r_i]),
                    "selector_scale": float(sc_scale_col[r_i]),
                    "fg_pred_prec": float(lf["fg_pred_prec"][pos]),
                    "fg_meas_rec": float(lf["fg_meas_rec"][pos]),
                    "fg_idf_cosine": float(lf["fg_idf_cosine"][pos]),
                    "fg_excl_gain": float(lf["fg_excl_gain"][pos]),
                    "fg_excl_loss": float(lf["fg_excl_loss"][pos]),
                    "fg_min_scan": float(lf["fg_min_scan"][pos]),
                    "fg_scan_spread": float(lf["fg_scan_spread"][pos]),
                    "fg_n_scans": float(lf["fg_n_scans"][pos]),
                    "n_spectra": ctx["n_spectra"],
                    "has_pos_and_neg": ctx["has_pos_and_neg"],
                    "mean_log_peaks": ctx["mean_log_peaks"],
                    "formula_explained": float(f_expl[pos]),
                    "formula_log_ways": float(f_lways[pos]),
                    "cl_br_iso_ratio": float(cl_br_f[pos]),
                    "br_neg_ion": float(br_f[pos]),
                }
                for ev_name in WIDE_EVIDENCE:
                    v = ev_all[ev_name][r_i]
                    row_d[ev_name] = np.nan if v is None else float(v)
                out_rows.append(row_d)

        out_df = pd.DataFrame(out_rows)
        out_path = out_dir / f"enriched50-{split}.parquet"
        out_df.to_parquet(out_path, index=False)
        n_guard = int(out_df["guard_led"].sum())
        n_mols = out_df["molecule_id"].nunique()
        print(
            f"  {split:24s}: mols={n_mols:4d}, rows={len(out_df):5d}, guard_rows={n_guard:4d}, "
            f"parity_max_diff={max_diff:.2e}, {time.perf_counter() - ts:.1f}s, RSS={rss_gb():.2f} GB",
            flush=True,
        )
        del loaded, saved_tbl, kept_df, rows, out_df, landed_feats
        gc.collect()

    print(
        f"[3/3] Done building all 13 OOF + p2-dev enriched tables in {time.perf_counter() - t0:.1f}s (RSS={rss_gb():.2f} GB)!",
        flush=True,
    )


if __name__ == "__main__":
    main()
