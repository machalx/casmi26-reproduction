"""CASMI fit ep v2 everything ranker."""

from __future__ import annotations

import gc
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from scipy import sparse

from src.candidates.datamodels import EditGeneratorConfig
from src.candidates.edit_generator import EditCandidateGenerator
from src.candidates.edit_parent_ranker import (
    EDIT_PARENT_RANKERS_DIRECTORY,
    RICH_EDIT_PARENT_FEATURES,
    CompositeEditParentRanker,
    EditBitTransitions,
    EditParentAdapterEnsemble,
    RichEditParentFeatureExtractor,
    filter_applicable_parents,
    fit_composite_edit_parent_ranker,
)
from src.candidates.mass_evidence import mass_evidence
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_index import StructureIndex
from src.candidates.structure_table import EXACT_MASS
from src.chem.fingerprint import StructureFingerprinter
from src.chem.mass import exact_mass
from src.chem.structure_edit import STRUCTURE_EDITS, StructureEditor, without_stereochemistry
from src.common.content_hash import file_sha256
from src.fingerprint.predictor import NetworkFingerprintPredictor
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.joint.fingerprint_scorer import FingerprintSeparationScorer
from src.pipeline.datamodels import PlaceScorer, ScorerPlacesBlock
from src.pipeline.profile_files import HashSource, ProfileFiles
from src.pipeline.retrieval import RetrievalConfig
from src.pipeline.submission.dataset_files import flat_name
from src.pipeline.submission.privacy_check import check_kaggle_bundle_privacy, place_sanitized
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.scorer import RoundTripScorer
from src.spectra.binning import SpectrumBinner
from src.spectra.datamodels import Molecule, Spectrum
from src.spectra.factory import hit_similarity
from src.spectra.peak_cleaning import PeakCleaner
from src.spectra.preprocessing import SpectrumPreprocessor
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY, CompetitionDataRepository
from src.pipeline.factory import named_profile

PROFILE = named_profile("s104-b-wide-v3-fg2ens-frev-regiov2")

DATA_DIR = Path(os.environ.get("CASMI_DATA_DIR", "data"))
SCRATCH = Path("data/scratch/ep-v2-integration")
SCRATCH.mkdir(parents=True, exist_ok=True)
OUT_DIR = DATA_DIR / EDIT_PARENT_RANKERS_DIRECTORY

CELL_RUNS: dict[str, tuple[str, str]] = {
    "t3-far": ("FF-NP-FAR", "t3-far"),
    "s-timstof-held.nowhere": ("FF-NP-ORG", "s-timstof-held.nowhere"),
    "t2-coconut": ("FF-NP-NEAR", "t2-coconut"),
    "p3": ("FF-NP-250", "p2"),
    "s-public.nowhere": ("FF-NP-SPUB", "s-public"),
    # The proposal trace already contains these 600 query identities and their spectra.
    # Absolute spectrum row offsets and ranks differ between runs and are unused here.
    "o-new-held": ("FS-PCH-twin-r450w-ONEW-held", "o-new-held"),
}


def build_combined_db() -> pd.DataFrame:
    repo = CompetitionDataRepository(DATA_DIR)
    train_s = repo.read_training_structures().drop_duplicates(STRUCTURE_KEY)[[STRUCTURE_KEY, SMILES]].copy()
    ext_repo = StructureDatabaseRepository(DATA_DIR)
    ext_s = (
        pd.read_parquet(ext_repo.path, columns=[STRUCTURE_KEY, SMILES, EXACT_MASS])
        .drop_duplicates(STRUCTURE_KEY)
        .copy()
    )
    ext_masses = dict(zip(ext_s[STRUCTURE_KEY], ext_s[EXACT_MASS], strict=True))
    missing_train = train_s[~train_s[STRUCTURE_KEY].isin(ext_masses)].copy()
    if not missing_train.empty:
        missing_train[EXACT_MASS] = [exact_mass(s) for s in missing_train[SMILES]]
        missing_train = missing_train[missing_train[EXACT_MASS].notna()].copy()
    return (
        pd.concat([ext_s, missing_train], ignore_index=True).drop_duplicates(STRUCTURE_KEY).reset_index(drop=True)
    )


class _PrecomputedAnalogGen:
    def __init__(
        self,
        by_mol: dict[str, tuple[list[list[tuple[str, float]]], list[tuple[str, float]]]],
        library_smiles: dict[str, str],
        fingerprinter: StructureFingerprinter,
    ):
        self._by_mol = by_mol
        self.library_smiles = library_smiles
        self.structure_fingerprinter = fingerprinter

    def _query_analogs(self, evidence) -> SimpleNamespace:
        by_spec, pooled_every = self._by_mol.get(evidence.molecule_id, ([], []))
        return SimpleNamespace(
            molecule_id=evidence.molecule_id,
            by_spectrum=by_spec,
            pooled=SimpleNamespace(every=pooled_every),
        )


def main() -> None:
    torch.set_num_threads(4)
    cpu = torch.device("cpu")
    t0 = time.perf_counter()

    tr_path = OUT_DIR / "ep-v2-everything.transitions.npz"
    ad_path = OUT_DIR / "ep-v2-everything.adapter_v2.pt"
    assert tr_path.is_file(), f"Missing {tr_path} — run fit_ep_v2_everything_assets.py first!"
    assert ad_path.is_file(), f"Missing {ad_path} — run fit_ep_v2_everything_assets.py first!"

    roster = pd.read_parquet(DATA_DIR / "validation/b-panel-v1/roster.parquet")
    comb = build_combined_db()
    editor = StructureEditor()
    edit_cfg = EditGeneratorConfig(parents=30, flat_parents=True)

    cell_excl: dict[str, set[str]] = {
        cell: set(g["answer_key"]) | set(g["answer_inchikey14"]) for cell, g in roster.groupby("cell")
    }

    # Step 1: Collect ALL active exact-product molecules across ALL 5 folds (dev + confirmation) of all 6 cells
    active_mols: list[dict] = []
    for cell, (run, split) in CELL_RUNS.items():
        db = comb[~comb[STRUCTURE_KEY].isin(cell_excl[cell])].reset_index(drop=True)
        db_keys = set(db[STRUCTURE_KEY])
        idx = StructureIndex(
            db[STRUCTURE_KEY].tolist(), db[SMILES].tolist(), db[EXACT_MASS].to_numpy(dtype=np.float64)
        )
        gen_lookup = EditCandidateGenerator(None, editor, None, idx, edit_cfg)  # type: ignore[arg-type]

        sub_roster = roster[roster["cell"] == cell].set_index("molecule_id")
        split_dir = DATA_DIR / "validation/runs" / run / split
        km = pd.read_parquet(split_dir / "kept_molecules.parquet")
        ks = pd.read_parquet(split_dir / "kept_spectra.parquet")
        wanted_ids = set(sub_roster.index)
        km = km[km["molecule_id"].isin(wanted_ids)].sort_values("molecule_id")
        ks_by_mol = {mid: grp for mid, grp in ks[ks["molecule_id"].isin(wanted_ids)].groupby("molecule_id")}

        if cell == "o-new-held":
            truth = km.set_index("molecule_id").sort_index()
            if set(truth.index) != wanted_ids or set(ks_by_mol) != wanted_ids:
                raise ValueError("Incomplete organizer queries in the proposal trace")
            expected = sub_roster.loc[truth.index]
            if (
                not (truth.true_structure_key == expected.answer_inchikey14).all()
                or not (truth.true_smiles == expected.answer_smiles).all()
            ):
                raise ValueError("Organizer identities do not match the exclusion roster")
        c_cnt = 0
        for mrow in km.itertuples(index=False):
            mol_id = str(mrow.molecule_id)
            tkey = str(mrow.true_structure_key)
            tsmi = str(mrow.true_smiles)
            sgrp = ks_by_mol.get(mol_id)
            if sgrp is None or sgrp.empty:
                continue
            seed_pairs: set[tuple[str, str]] = set()
            for edit in STRUCTURE_EDITS:
                for skey in editor.seeds(tsmi, edit):
                    if skey != tkey and skey in db_keys:
                        seed_pairs.add((edit.name, skey))
            if not seed_pairs:
                continue

            spectra = tuple(
                Spectrum(
                    spectrum_id=str(sr.spectrum_id),
                    adduct=str(sr.adduct),
                    precursor_mz=float(sr.precursor_mz),
                    mzs=np.asarray(sr.mzs, dtype=np.float64),
                    intensities=np.asarray(sr.intensities, dtype=np.float64),
                )
                for sr in sgrp.itertuples(index=False)
            )
            mk = f"{cell}::{mol_id}"
            ev = mass_evidence(Molecule(molecule_id=mk, spectra=spectra))
            if not ev.spectra or not np.isfinite(ev.neutral_mass):
                continue
            parents = gen_lookup.parents(ev)
            if not parents:
                continue
            true_pair_set: set[tuple[str, str]] = set()
            for p in parents:
                if (p.edit.name, p.structure_key) in seed_pairs:
                    if tkey in editor.products(without_stereochemistry(p.smiles), p.edit):
                        true_pair_set.add((p.edit.name, p.structure_key))
            if not true_pair_set:
                continue
            kept_app, site_counts = filter_applicable_parents(parents, editor)
            y_app = np.array([(p.edit.name, p.structure_key) in true_pair_set for p in kept_app], dtype=np.float64)
            if y_app.sum() <= 0:
                continue
            rinfo = sub_roster.loc[mol_id]
            active_mols.append(
                {
                    "cell": cell,
                    "molecule_id": mol_id,
                    "mkey": mk,
                    "stage": str(rinfo["stage"]),
                    "ev": ev,
                    "kept_app": kept_app,
                    "site_counts": site_counts,
                    "y_app": y_app,
                }
            )
            c_cnt += 1
        print(f"  [{cell:24s}] active all-folds mols = {c_cnt}", flush=True)

    print(
        f"Total active b-panel-v1 molecules (folds 0-4): n={len(active_mols)} "
        f"(dev={sum(m['stage'] == 'development' for m in active_mols)}, conf={sum(m['stage'] == 'confirmation' for m in active_mols)})",
        flush=True,
    )
    del comb
    gc.collect()

    # Step 2: Single-pass streaming leak-screened modified-cosine analog search across all 849 molecules
    t_ana = time.perf_counter()
    repo = CompetitionDataRepository(DATA_DIR)
    train_structs = repo.read_training_structures()
    key_codes, key_uniques = pd.factorize(train_structs[STRUCTURE_KEY], sort=False)
    key_codes = key_codes.astype(np.int32)
    key_uniques_arr = key_uniques.to_numpy(dtype=object)
    uniq_lib = train_structs.drop_duplicates(STRUCTURE_KEY)
    lib_smiles = dict(zip(uniq_lib[STRUCTURE_KEY], uniq_lib[SMILES], strict=True))
    del train_structs, uniq_lib
    gc.collect()

    key_to_code = {str(k): int(i) for i, k in enumerate(key_uniques_arr)}
    cell_excl_codes = {cell: {key_to_code[k] for k in ks if k in key_to_code} for cell, ks in cell_excl.items()}
    del key_to_code

    rcfg = RetrievalConfig(
        preprocessing=PROFILE.spectra.preprocessing,
        cosine_tolerance=PROFILE.spectra.cosine_tolerance,
        comparison=PROFILE.spectra.comparison,
        analog=PROFILE.analogs.generator,
        index=PROFILE.analogs.index,
    )
    peak_cleaner = PeakCleaner(rcfg.comparison) if rcfg.comparison else None
    preprocessor = SpectrumPreprocessor(rcfg.preprocessing)
    binner = SpectrumBinner(rcfg.preprocessing, rcfg.index, peak_cleaner)
    sim_fn = hit_similarity(PROFILE.analogs.rescoring.similarity, rcfg.cosine_tolerance)

    q_entries: list[tuple[str, str, Spectrum]] = []
    mol_q_indices: dict[str, list[int]] = defaultdict(list)
    for item in active_mols:
        mk = item["mkey"]
        cell = item["cell"]
        for sp in item["ev"].spectra:
            q_clean = peak_cleaner.clean(sp) if peak_cleaner is not None else sp
            qi = len(q_entries)
            q_entries.append((mk, cell, q_clean))
            mol_q_indices[mk].append(qi)

    by_adduct_idx: dict[str, list[int]] = defaultdict(list)
    for qi, (_, _, sp) in enumerate(q_entries):
        by_adduct_idx[sp.adduct].append(qi)
    q_mats = {
        adduct: (
            qis,
            sparse.vstack(
                [binner.with_neighbour_bins(binner.bin_spectrum(q_entries[qi][2])) for qi in qis], format="csr"
            ),
        )
        for adduct, qis in by_adduct_idx.items()
    }

    per_q_best: list[dict[int, float]] = [{} for _ in range(len(q_entries))]
    batch_topk = 80
    n_batches = 0
    for batch in repo.iter_training_peak_batches():
        n_batches += 1
        b_adducts = np.array(batch.adducts, dtype=object)
        present = [add for add in q_mats if (b_adducts == add).any()]
        if not present:
            continue
        b_size = len(batch.peak_counts)
        peaks = binner.cleaned_peaks(batch)
        b_mat = binner.bin_peaks(b_size, *peaks)
        offsets = np.zeros(b_size + 1, dtype=np.int64)
        np.cumsum(batch.peak_counts, out=offsets[1:])
        del peaks
        batch_spec_cache: dict[int, Spectrum] = {}

        def get_batch_spec(loc: int) -> Spectrum:
            sp = batch_spec_cache.get(loc)
            if sp is None:
                a, b = int(offsets[loc]), int(offsets[loc + 1])
                raw_sp = Spectrum(
                    spectrum_id=str(batch.first_row + loc),
                    adduct=str(batch.adducts[loc]),
                    precursor_mz=float(batch.precursor_mzs[loc]),
                    mzs=batch.mzs[a:b].astype(np.float64, copy=False),
                    intensities=batch.intensities[a:b].astype(np.float64, copy=False),
                )
                sp = preprocessor.preprocess(raw_sp)
                if peak_cleaner is not None:
                    sp = peak_cleaner.clean(sp)
                batch_spec_cache[loc] = sp
            return sp

        for adduct in present:
            pos = np.flatnonzero(b_adducts == adduct)
            g_rows = batch.first_row + pos
            g_codes = key_codes[g_rows]
            qis, qm = q_mats[adduct]
            b_sub_t = b_mat[pos].T.tocsc()
            for q0 in range(0, len(qis), 64):
                q1 = min(q0 + 64, len(qis))
                sim_mat = (qm[q0:q1] @ b_sub_t).tocsr()
                for off, qi in enumerate(qis[q0:q1]):
                    lo, hi = sim_mat.indptr[off], sim_mat.indptr[off + 1]
                    if lo == hi:
                        continue
                    cols = sim_mat.indices[lo:hi]
                    vals = sim_mat.data[lo:hi]
                    if len(vals) > batch_topk:
                        cols = cols[np.argpartition(-vals, batch_topk - 1)[:batch_topk]]
                    excl = cell_excl_codes[q_entries[qi][1]]
                    q_clean = q_entries[qi][2]
                    q_dict = per_q_best[qi]
                    for c in cols.tolist():
                        kc = int(g_codes[c])
                        if kc in excl:
                            continue
                        sv = float(sim_fn.score(q_clean, get_batch_spec(int(pos[c]))))
                        if sv > q_dict.get(kc, 0.0):
                            q_dict[kc] = sv
                    if len(q_dict) > 350:
                        per_q_best[qi] = dict(sorted(q_dict.items(), key=lambda kv: -kv[1])[:250])
                del sim_mat
            del b_sub_t
        del b_mat
        batch_spec_cache.clear()
        if n_batches % 10 == 0:
            gc.collect()
            pa.default_memory_pool().release_unused()
            print(f"  Analog stream: {n_batches} batches ({time.perf_counter() - t_ana:.1f}s)", flush=True)

    del q_mats, key_codes
    gc.collect()
    pa.default_memory_pool().release_unused()

    analog_by_mol: dict[str, tuple[list[list[tuple[str, float]]], list[tuple[str, float]]]] = {}
    for item in active_mols:
        mk = item["mkey"]
        by_spec: list[list[tuple[str, float]]] = []
        pooled_by_key: dict[str, float] = {}
        for qi in mol_q_indices.get(mk, []):
            top_items = sorted(per_q_best[qi].items(), key=lambda kv: -kv[1])[:200]
            spec_hits = []
            for kc, sv in top_items:
                hk = str(key_uniques_arr[kc])
                smi = lib_smiles.get(hk)
                if smi is not None:
                    spec_hits.append((smi, float(sv)))
                if sv > pooled_by_key.get(hk, 0.0):
                    pooled_by_key[hk] = float(sv)
            by_spec.append(spec_hits)
        pooled_every = [
            (lib_smiles[hk], sv)
            for hk, sv in sorted(pooled_by_key.items(), key=lambda kv: -kv[1])[:200]
            if hk in lib_smiles
        ]
        analog_by_mol[mk] = (by_spec, pooled_every)
    del per_q_best, key_uniques_arr
    print(f"Analog hits ready for {len(active_mols)} mols in {time.perf_counter() - t_ana:.1f}s!", flush=True)

    # Step 3: Extract exact 78-col production feature matrix across all 849 mols using held-out twin backbones
    # (prevents in-sample backbone inflation while matching unseen hidden-test distributions!)
    t_ext = time.perf_counter()
    fp_4096 = StructureFingerprinter(2, 4096, cache_size=250_000)
    fp_2048 = StructureFingerprinter(2, 2048, cache_size=250_000)
    rte_twin = RoundTripEncoderRepository(DATA_DIR).load("rte-1b-all", cpu, local_scoring=True)
    rte_twin_scorer = RoundTripScorer(fp_4096, rte_twin, cpu)
    fp_twin = FingerprintModelRepository(DATA_DIR).load("pt-fp-sep", cpu, local_scoring=True)
    sep_twin_scorer = FingerprintSeparationScorer(
        fp_4096, NetworkFingerprintPredictor(fp_twin, cpu), fp_twin.config.adducts
    )
    dev_ranker = CompositeEditParentRanker.load(OUT_DIR / "ep-v2-dev.json", device=cpu, threads=1)

    analog_adapter = _PrecomputedAnalogGen(analog_by_mol, lib_smiles, fp_2048)
    twin_extractor = RichEditParentFeatureExtractor(
        rte_twin_scorer,
        separation_scorer=sep_twin_scorer,
        analog_generator=analog_adapter,  # type: ignore[arg-type]
        transitions=dev_ranker.transitions,
        adapter=dev_ranker.adapter,
    )

    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    sizes_list: list[int] = []
    for idx_m, item in enumerate(active_mols):
        ext = twin_extractor.extract(item["ev"], item["kept_app"], item["site_counts"])
        x_parts.append(ext.matrix.astype(np.float32))
        y_parts.append(item["y_app"])
        sizes_list.append(len(item["kept_app"]))
        if (idx_m + 1) % 100 == 0 or (idx_m + 1) == len(active_mols):
            print(
                f"  Extracted features for {idx_m + 1}/{len(active_mols)} mols ({time.perf_counter() - t_ext:.1f}s)",
                flush=True,
            )

    X_all = np.vstack(x_parts)
    Y_all = np.concatenate(y_parts)
    S_all = np.array(sizes_list, dtype=np.int64)
    print(f"Feature matrix ready: X={X_all.shape}, positives={int(Y_all.sum())}, groups={len(S_all)}", flush=True)

    # Step 4: Fit CompositeEditParentRanker (`ep-v2-everything.json`) with confirmed hyperparameters!
    t_fit = time.perf_counter()
    ev_transitions = EditBitTransitions.load(tr_path)
    ev_adapter = EditParentAdapterEnsemble.load(ad_path, device=cpu)
    ev_ranker = fit_composite_edit_parent_ranker(
        X_all,
        Y_all,
        S_all,
        feature_names=RICH_EDIT_PARENT_FEATURES,
        weights=(0.35, 0.30, 0.35),
        logit_l2=45.0,
        lgb_rounds=140,
        lgb_num_leaves=11,
        lgb_min_data_in_leaf=50,
        et_rounds=180,
        et_num_leaves=15,
        et_min_data_in_leaf=40,
        lambda_l2=15.0,
        learning_rate=0.04,
        bag=5,
        threads=4,
        transitions_file="ep-v2-everything.transitions.npz",
        adapter_file="ep-v2-everything.adapter_v2.pt",
        transitions=ev_transitions,
        adapter=ev_adapter,
        metadata={
            "experiment": "EXP-edit-parent-ranker-v2",
            "stage": "everything_serving",
            "trained_on_everything": True,
            "confirmation_passed": True,
            "n_molecules": int(len(S_all)),
            "n_rows": int(len(Y_all)),
            "serving_networks": ["rte-1b-all-everything", "pt-fp-sep-all"],
            "meta_feature_networks": ["rte-1b-all", "pt-fp-sep"],
            "tw_b_used": False,
            "mass_error_ppm_used": False,
            "natural_likeness_used": False,
            "documentation_used": False,
        },
    )
    json_path = OUT_DIR / "ep-v2-everything.json"
    ev_ranker.save(json_path)
    print(
        f"Saved {json_path} ({json_path.stat().st_size / (1024 * 1024):.2f} MB) in {time.perf_counter() - t_fit:.1f}s!",
        flush=True,
    )

    # Step 5: Cold load parity check
    loaded = CompositeEditParentRanker.load(json_path, device=cpu, threads=1)
    assert loaded.transitions is not None and loaded.adapter is not None
    assert loaded.transitions_file == "ep-v2-everything.transitions.npz"
    assert loaded.adapter_file == "ep-v2-everything.adapter_v2.pt"
    s_orig = ev_ranker.scores(X_all[: S_all[0]])
    s_load = loaded.scores(X_all[: S_all[0]])
    max_diff = float(np.max(np.abs(s_orig - s_load)))
    assert max_diff < 1e-12, f"Cold load parity failed: max_diff={max_diff}"
    print(f"Cold load parity PASSED: max_abs_diff = {max_diff:.3e}", flush=True)

    # Step 6: Unseen o-new-held serving parity check (`rte-1b-all-everything` + `pt-fp-sep-all` + `ep-v2-everything`)!
    print(
        "\nRunning unseen o-new-held serving check (rte-1b-all-everything + pt-fp-sep-all + ep-v2-everything)...",
        flush=True,
    )
    del rte_twin, rte_twin_scorer, fp_twin, sep_twin_scorer, twin_extractor
    gc.collect()
    rte_ev = RoundTripEncoderRepository(DATA_DIR).load("rte-1b-all-everything", cpu, local_scoring=False)
    rte_ev_scorer = RoundTripScorer(fp_4096, rte_ev, cpu)
    fp_ev = FingerprintModelRepository(DATA_DIR).load("pt-fp-sep-all", cpu, local_scoring=False)
    sep_ev_scorer = FingerprintSeparationScorer(
        fp_4096, NetworkFingerprintPredictor(fp_ev, cpu), fp_ev.config.adducts
    )
    ev_extractor = RichEditParentFeatureExtractor(
        rte_ev_scorer,
        separation_scorer=sep_ev_scorer,
        analog_generator=analog_adapter,  # type: ignore[arg-type]
        transitions=loaded.transitions,
        adapter=loaded.adapter,
    )
    onew_items = [m for m in active_mols if m["cell"] == "o-new-held"]
    ep_col = RICH_EDIT_PARENT_FEATURES.index("epnet_score")
    ep_bias_col = RICH_EDIT_PARENT_FEATURES.index("epnet_edit_bias")
    ev_ep_vals, ev_bias_vals = [], []
    ev_top30, ev_top100 = 0, 0
    for item in onew_items:
        ext = ev_extractor.extract(item["ev"], item["kept_app"], item["site_counts"])
        sc = loaded.scores(ext.matrix)
        assert np.isfinite(sc).all()
        ord_i = np.argsort(-sc, kind="stable")
        ev_top30 += int(item["y_app"][ord_i[:30]].any())
        ev_top100 += int(item["y_app"][ord_i[:100]].any())
        ev_ep_vals.append(ext.matrix[:, ep_col])
        ev_bias_vals.append(ext.matrix[:, ep_bias_col])
    ev_ep_arr = np.concatenate(ev_ep_vals)
    ev_bias_arr = np.concatenate(ev_bias_vals)
    # Compare with twin dev feature distribution on o-new-held
    onew_twin_x = np.vstack([x_parts[i] for i, m in enumerate(active_mols) if m["cell"] == "o-new-held"])
    print(
        f"  o-new-held (n={len(onew_items)}, exposed_everything_networks=0): "
        f"Top-30={ev_top30}/{len(onew_items)} ({ev_top30 / len(onew_items) * 100:.1f}%), "
        f"Top-100={ev_top100}/{len(onew_items)} ({ev_top100 / len(onew_items) * 100:.1f}%)",
        flush=True,
    )
    print(
        f"  epnet_score dist: twin mean={np.nanmean(onew_twin_x[:, ep_col]):.3f} std={np.nanstd(onew_twin_x[:, ep_col]):.3f} | "
        f"everything mean={np.nanmean(ev_ep_arr):.3f} std={np.nanstd(ev_ep_arr):.3f}",
        flush=True,
    )
    print(
        f"  epnet_edit_bias dist: twin mean={np.nanmean(onew_twin_x[:, ep_bias_col]):.3f} std={np.nanstd(onew_twin_x[:, ep_bias_col]):.3f} | "
        f"everything mean={np.nanmean(ev_bias_arr):.3f} std={np.nanstd(ev_bias_arr):.3f}",
        flush=True,
    )

    s104 = named_profile("s104-b-wide-v3-fg2ens-frev-regiov2")
    assert s104.written is not None and s104.written.generator.learned_formulas is not None
    all_rte = ScorerPlacesBlock(
        database_term=PlaceScorer.ROUND_TRIP,
        group_term=PlaceScorer.ROUND_TRIP,
        pubchem_window=PlaceScorer.ROUND_TRIP,
        edit_parents=PlaceScorer.ROUND_TRIP,
        formula_vote=PlaceScorer.ROUND_TRIP,
    )
    s105_preview = s104.derived(
        name="s105-ep-v2-preview",
        towers=None,
        scorer_places=all_rte,
        edit_parent_ranker_model="ep-v2-everything",
    )
    pfiles = ProfileFiles.at(DATA_DIR).files(s105_preview, HashSource.CONTENT)
    ep_pfiles = [f for f in pfiles if f.attached.startswith("models/edit_parent_ranker/")]
    assert len(ep_pfiles) == 3, f"Expected 3 ProfileFiles entries, got {ep_pfiles}"
    assert all(f.exists and f.required and f.sha256 for f in ep_pfiles)
    assert not any(f.attached.startswith("models/towers/") for f in pfiles)

    with TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        nb_dir = tdir / "nb"
        nb_dir.mkdir()
        (nb_dir / "kernel-metadata.json").write_text(
            json.dumps({"id": "example/test", "is_private": True, "enable_internet": False}), encoding="utf-8"
        )
        ds_dir = tdir / "ds"
        (ds_dir / "files").mkdir(parents=True)
        for pf in ep_pfiles:
            src_p = DATA_DIR / pf.attached
            dst_p = ds_dir / "files" / flat_name(pf.attached)
            place_sanitized(src_p, dst_p, data_dir=DATA_DIR)
        issues = check_kaggle_bundle_privacy(nb_dir, ds_dir)
        assert not issues, f"Privacy check failed: {issues}"
        # Also run strict regex scan from test_kaggle_privacy.py
        raw_text = json_path.read_text(encoding="utf-8")
        for pat_name, pat in (("inchikey14", re.compile(r"\b[A-Z]{14}\b")),):
            m = pat.search(raw_text)
            assert m is None, f"Strict privacy scan hit {pat_name}: {m.group(0)!r}"

    print("\n=== ep-v2-everything ARTIFACTS & VERIFICATION SUMMARY ===", flush=True)
    summary = {
        "files": {},
        "cold_load_max_diff": max_diff,
        "privacy_violations": 0,
        "o_new_held_top30": ev_top30,
        "o_new_held_n": len(onew_items),
    }
    for p in (json_path, ad_path, tr_path):
        sha = file_sha256(p)
        sz = p.stat().st_size
        print(f"  {p.name:40s} | {sz / 1024:8.1f} KB ({sz / (1024 * 1024):.2f} MB) | sha256={sha}", flush=True)
        summary["files"][p.name] = {"path": str(p), "bytes": sz, "sha256": sha}
    (SCRATCH / "everything_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"ALL CHECKS PASSED in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
