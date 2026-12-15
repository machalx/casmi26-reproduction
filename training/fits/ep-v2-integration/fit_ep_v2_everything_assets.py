"""CASMI fit ep v2 everything assets."""

from __future__ import annotations

import gc
import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from rdkit import Chem, rdBase

from src.candidates.edit_parent_ranker import (
    ADDUCT_LIST,
    ADDUCT_TO_IDX,
    EDIT_PARENT_RANKERS_DIRECTORY,
    N_EDITS,
    N_FP_BITS,
    EditBitTransitions,
    EditParentAdapterEnsemble,
    EditParentAdapterNetV2,
)
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_index import StructureIndex
from src.candidates.structure_table import EXACT_MASS
from src.chem.fingerprint import StructureFingerprinter
from src.chem.mass import exact_mass
from src.chem.structure_edit import STRUCTURE_EDITS, StructureEditor, without_stereochemistry
from src.fingerprint.predictor import NetworkFingerprintPredictor
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.scorer import RoundTripScorer
from src.spectra.datamodels import Spectrum
from src.spectra.preprocessing import SpectrumPreprocessor
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY, CompetitionDataRepository
from src.pipeline.factory import named_profile

PROFILE = named_profile("s104-b-wide-v3-fg2ens-frev-regiov2")

DATA_DIR = Path(os.environ.get("CASMI_DATA_DIR", "data"))
SCRATCH = Path("data/scratch/ep-v2-integration")
SCRATCH.mkdir(parents=True, exist_ok=True)
OUT_DIR = DATA_DIR / EDIT_PARENT_RANKERS_DIRECTORY

_WORKER_EDITOR: StructureEditor | None = None
_WORKER_DB_KEYS: set[str] | None = None


def _init_seed_worker(db_keys: set[str]) -> None:
    global _WORKER_EDITOR, _WORKER_DB_KEYS
    _WORKER_EDITOR = StructureEditor()
    _WORKER_DB_KEYS = db_keys


def _find_one_mol_seeds(args: tuple[str, str]) -> tuple[str, list[tuple[int, str]]]:
    assert _WORKER_EDITOR is not None and _WORKER_DB_KEYS is not None
    ik14, smi = args
    found: list[tuple[int, str]] = []
    for ei, edit in enumerate(STRUCTURE_EDITS):
        for skey in _WORKER_EDITOR.seeds(smi, edit):
            if skey != ik14 and skey in _WORKER_DB_KEYS:
                found.append((ei, skey))
    return ik14, found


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


def fit_transitions(comb: pd.DataFrame) -> EditBitTransitions:
    """Fit pure-chemistry EditBitTransitions on full combined_db (zero spectra)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261210)
    sample_idx = rng.choice(len(comb), size=min(40_000, len(comb)), replace=False)
    sample_smis = comb[SMILES].iloc[sample_idx].tolist()

    editor = StructureEditor()
    fp = StructureFingerprinter(2, N_FP_BITS, cache_size=150_000)

    n_p1 = np.zeros((N_EDITS, N_FP_BITS), dtype=np.float64)
    n_p1_c1 = np.zeros((N_EDITS, N_FP_BITS), dtype=np.float64)
    n_p0 = np.zeros((N_EDITS, N_FP_BITS), dtype=np.float64)
    n_p0_c1 = np.zeros((N_EDITS, N_FP_BITS), dtype=np.float64)

    target_per_edit = 1500
    print("1/3 Fitting pure-chemistry EditBitTransitions on full combined_db...", flush=True)
    with rdBase.BlockLogs():
        for ei, edit in enumerate(STRUCTURE_EDITS):
            tpl = editor.reactant_template(edit)
            p_smis_batch: list[str] = []
            c_smis_batch: list[str] = []
            for smi in sample_smis:
                if len(p_smis_batch) >= target_per_edit:
                    break
                m = Chem.MolFromSmiles(smi)
                if m is None or not m.HasSubstructMatch(tpl):
                    continue
                flat = without_stereochemistry(smi)
                prods = editor.products(flat, edit)
                if not prods:
                    continue
                plist = list(prods.values())
                if len(plist) > 2:
                    chosen = [plist[int(k)] for k in rng.choice(len(plist), size=2, replace=False)]
                else:
                    chosen = plist
                for csmi in chosen:
                    p_smis_batch.append(flat)
                    c_smis_batch.append(csmi)
            if not p_smis_batch:
                continue
            bp = fp.bits(p_smis_batch).astype(np.float64)
            bc = fp.bits(c_smis_batch).astype(np.float64)
            n_p1[ei] = bp.sum(axis=0)
            n_p1_c1[ei] = (bp * bc).sum(axis=0)
            n_p0[ei] = (1.0 - bp).sum(axis=0)
            n_p0_c1[ei] = ((1.0 - bp) * bc).sum(axis=0)

    alpha = np.zeros((N_EDITS, N_FP_BITS), dtype=np.float32)
    beta = np.zeros((N_EDITS, N_FP_BITS), dtype=np.float32)
    for ei in range(N_EDITS):
        prior_ret = n_p1_c1[ei].sum() / max(n_p1[ei].sum(), 1.0)
        prior_add = n_p0_c1[ei].sum() / max(n_p0[ei].sum(), 1.0)
        alpha[ei] = ((n_p1_c1[ei] + 10.0 * prior_ret) / (n_p1[ei] + 10.0)).astype(np.float32)
        beta[ei] = ((n_p0_c1[ei] + 10.0 * prior_add) / (n_p0[ei] + 10.0)).astype(np.float32)

    tr = EditBitTransitions(alpha, beta)
    out_path = OUT_DIR / "ep-v2-everything.transitions.npz"
    tr.save(out_path)
    print(
        f"  Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return tr


def _score_sparse_batch(w_raw, w_norm, bias, on_offsets, on_indices, sids):
    row_ids_l, col_ids_l = [], []
    counts = np.empty(len(sids), dtype=np.float32)
    for i, sid in enumerate(sids.tolist()):
        lo, hi = int(on_offsets[sid]), int(on_offsets[sid + 1])
        c = hi - lo
        counts[i] = float(c)
        if c > 0:
            row_ids_l.append(np.full(c, i, dtype=np.int64))
            col_ids_l.append(on_indices[lo:hi].astype(np.int64))
    r_idx = torch.from_numpy(np.concatenate(row_ids_l))
    c_idx = torch.from_numpy(np.concatenate(col_ids_l))
    out_raw = torch.zeros(len(sids), dtype=w_raw.dtype).index_add_(0, r_idx, w_raw[r_idx, c_idx])
    out_norm = torch.zeros(len(sids), dtype=w_norm.dtype).index_add_(0, r_idx, w_norm[r_idx, c_idx])
    inv_sqrt = torch.from_numpy(1.0 / np.sqrt(np.maximum(counts, 1.0)))
    return out_raw + out_norm * inv_sqrt + bias


def build_adapter_cache(comb: pd.DataFrame) -> dict:
    """Build full non-heldout adapter training slates encoded by rte-1b-all-everything + pt-fp-sep-all."""
    cache_path = SCRATCH / "epnet_everything_train_cache.pt"
    if cache_path.exists():
        print(f"Loading cached everything adapter training data from {cache_path}...", flush=True)
        return torch.load(cache_path, weights_only=False)

    t0 = time.perf_counter()
    print(
        "2/3 Building full non-heldout adapter training slates (rte-1b-all-everything + pt-fp-sep-all)...",
        flush=True,
    )
    db_keys = set(comb[STRUCTURE_KEY])
    key_to_smi = dict(zip(comb[STRUCTURE_KEY], comb[SMILES], strict=True))
    index = StructureIndex(
        comb[STRUCTURE_KEY].tolist(), comb[SMILES].tolist(), comb[EXACT_MASS].to_numpy(dtype=np.float64)
    )

    meta = pd.read_parquet(
        DATA_DIR / "train.parquet",
        columns=["ingest_lib", "inchikey14", "normalized_smiles", "adduct", "precursor_mz", "num_peaks"],
    )
    meta["row_id"] = np.arange(len(meta), dtype=np.int64)
    meta = meta[(meta["adduct"].isin(ADDUCT_LIST)) & (meta["num_peaks"] >= 3)].copy()

    rng = np.random.default_rng(20261211)
    direct_set = {"[M+H]+", "[M-H]-"}
    meta["is_direct"] = meta["adduct"].isin(direct_set)

    non_dir_mols = meta[~meta["is_direct"]].drop_duplicates("inchikey14")
    dir_mols = meta[meta["is_direct"]].drop_duplicates("inchikey14")

    n_nondir = min(4500, len(non_dir_mols))
    pick_nd = non_dir_mols.iloc[rng.choice(len(non_dir_mols), size=n_nondir, replace=False)]
    picked_keys = set(pick_nd["inchikey14"])

    dir_rem = dir_mols[~dir_mols["inchikey14"].isin(picked_keys)]
    pick_d_parts = []
    for src, grp in dir_rem.groupby("ingest_lib"):
        cap = 2500 if src in ("enveda-180", "pluskal_ms2") else 1400
        take = min(cap, len(grp))
        pick_d_parts.append(grp.iloc[rng.choice(len(grp), size=take, replace=False)])
    pick_d = pd.concat(pick_d_parts, ignore_index=True)
    if len(pick_d) > 9500:
        pick_d = pick_d.iloc[rng.choice(len(pick_d), size=9500, replace=False)]

    selected_mols = (
        pd.concat(
            [
                pick_nd[["inchikey14", "normalized_smiles", "is_direct"]],
                pick_d[["inchikey14", "normalized_smiles", "is_direct"]],
            ],
            ignore_index=True,
        )
        .drop_duplicates("inchikey14")
        .reset_index(drop=True)
    )
    print(
        f"  Selected {len(selected_mols)} candidate training mols "
        f"({int(selected_mols['is_direct'].sum())} direct, {int((~selected_mols['is_direct']).sum())} non-direct)",
        flush=True,
    )

    seeds_ckpt = SCRATCH / "epnet_everything_seeds.pt"
    if seeds_ckpt.exists():
        seeds_by_ik = torch.load(seeds_ckpt, weights_only=False)
    else:
        t1 = time.perf_counter()
        tasks = list(
            zip(selected_mols["inchikey14"].tolist(), selected_mols["normalized_smiles"].tolist(), strict=True)
        )
        seeds_by_ik: dict[str, list[tuple[int, str]]] = {}
        with ProcessPoolExecutor(max_workers=4, initializer=_init_seed_worker, initargs=(db_keys,)) as ex:
            for ik14, found in ex.map(_find_one_mol_seeds, tasks, chunksize=32):
                if found:
                    seeds_by_ik[ik14] = found
        torch.save(seeds_by_ik, seeds_ckpt)
        print(
            f"  Found 1-edit DB seeds for {len(seeds_by_ik)}/{len(tasks)} mols in {time.perf_counter() - t1:.1f}s",
            flush=True,
        )

    seeded_iks = set(seeds_by_ik.keys())
    is_nd_map = dict(zip(selected_mols["inchikey14"], ~selected_mols["is_direct"], strict=True))
    sub_meta = meta[meta["inchikey14"].isin(seeded_iks)].copy()
    chosen_rows_by_ik: dict[str, list[int]] = {}
    for ik, grp in sub_meta.groupby("inchikey14"):
        if is_nd_map.get(ik, False):
            g_nd = grp[~grp["is_direct"]]
            if not g_nd.empty:
                grp = g_nd
        rids = grp["row_id"].to_numpy()
        if len(rids) > 3:
            rids = rng.choice(rids, size=3, replace=False)
        chosen_rows_by_ik[str(ik)] = [int(r) for r in rids]

    needed_rows = sorted({r for rlist in chosen_rows_by_ik.values() for r in rlist})
    needed_set = set(needed_rows)
    row_to_spec: dict[int, Spectrum] = {}
    preproc = SpectrumPreprocessor(PROFILE.spectra.preprocessing)
    pf = pq.ParquetFile(DATA_DIR / "train.parquet")
    offset = 0
    for rg in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg).num_rows
        rg_wanted = [r - offset for r in range(offset, offset + n_rg) if r in needed_set]
        if rg_wanted:
            tbl = pf.read_row_group(rg, columns=["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
            sub_t = tbl.take(rg_wanted)
            adds = sub_t.column("adduct").to_pylist()
            pmzs = sub_t.column("precursor_mz").to_numpy(zero_copy_only=False)
            mzs_l = sub_t.column("ms2_mzs").to_pylist()
            ints_l = sub_t.column("ms2_normalized_intensities").to_pylist()
            for loc_i, rel_r in enumerate(rg_wanted):
                gid = offset + rel_r
                raw_sp = Spectrum(
                    spectrum_id=str(gid),
                    adduct=str(adds[loc_i]),
                    precursor_mz=float(pmzs[loc_i]),
                    mzs=np.asarray(mzs_l[loc_i], dtype=np.float64),
                    intensities=np.asarray(ints_l[loc_i], dtype=np.float64),
                )
                row_to_spec[gid] = preproc.preprocess(raw_sp)
        offset += n_rg
    del meta, sub_meta
    gc.collect()
    print(
        f"  Loaded {len(row_to_spec)} spectra for {len(chosen_rows_by_ik)} mols ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    cpu = torch.device("cpu")
    rte_net = RoundTripEncoderRepository(DATA_DIR).load("rte-1b-all-everything", cpu, local_scoring=False)
    fp_4096 = StructureFingerprinter(2, N_FP_BITS, cache_size=250_000)
    rte_scorer = RoundTripScorer(fp_4096, rte_net, cpu)
    fp_net = FingerprintModelRepository(DATA_DIR).load("pt-fp-sep-all", cpu, local_scoring=False)
    fp_pred = NetworkFingerprintPredictor(fp_net, cpu)

    t2 = time.perf_counter()
    spec_ids_ord = sorted(row_to_spec.keys())
    spec_objs = [row_to_spec[rid] for rid in spec_ids_ord]
    rid_to_pos = {rid: i for i, rid in enumerate(spec_ids_ord)}
    n_sp = len(spec_objs)
    all_z = np.zeros((n_sp, rte_net.config.embedding_size), dtype=np.float32)
    all_fl = np.zeros((n_sp, N_FP_BITS), dtype=np.float32)
    all_fs = np.zeros((n_sp, N_FP_BITS), dtype=np.float32)

    batch_size = 128
    with torch.no_grad():
        for b0 in range(0, n_sp, batch_size):
            b1 = min(b0 + batch_size, n_sp)
            chunk = spec_objs[b0:b1]
            z_t = rte_scorer.spectrum_vectors(chunk)
            if z_t is not None:
                all_z[b0:b1] = z_t.float().cpu().numpy()
            bl_t, sl_t = fp_pred.network.logits_and_separation(*fp_pred._inputs(chunk, None))
            all_fl[b0:b1] = bl_t.float().cpu().numpy()
            all_fs[b0:b1] = sl_t.float().cpu().numpy()
            if (b0 // batch_size + 1) % 30 == 0 or b1 == n_sp:
                print(f"  Encoded {b1}/{n_sp} spectra ({time.perf_counter() - t2:.1f}s)", flush=True)

    t3 = time.perf_counter()
    editor = StructureEditor()
    reactant_tpls = [editor.reactant_template(e) for e in STRUCTURE_EDITS]
    ik_to_smi_q = dict(zip(selected_mols["inchikey14"], selected_mols["normalized_smiles"], strict=True))

    q_iks: list[str] = []
    q_z_list: list[np.ndarray] = []
    q_fl_list: list[np.ndarray] = []
    q_fs_list: list[np.ndarray] = []
    q_add_list: list[np.ndarray] = []
    smi_vocab: dict[str, int] = {}
    smi_list: list[str] = []
    slates: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def get_smi_id(smi: str) -> int:
        sid = smi_vocab.get(smi)
        if sid is None:
            sid = len(smi_list)
            smi_vocab[smi] = sid
            smi_list.append(smi)
        return sid

    mol_cache: dict[str, Chem.Mol | None] = {}

    def is_app(smi: str, ei: int) -> bool:
        m = mol_cache.get(smi)
        if m is None and smi not in mol_cache:
            with rdBase.BlockLogs():
                m = Chem.MolFromSmiles(smi)
            if len(mol_cache) > 120_000:
                mol_cache.clear()
            mol_cache[smi] = m
        return m is not None and m.HasSubstructMatch(reactant_tpls[ei])

    max_pos, n_neg = 4, 56
    for q_idx, ik in enumerate(sorted(chosen_rows_by_ik.keys())):
        rids = chosen_rows_by_ik[ik]
        pos_idxs = [rid_to_pos[r] for r in rids]
        z_m = all_z[pos_idxs].mean(axis=0)
        fl_m = all_fl[pos_idxs].mean(axis=0)
        fs_m = all_fs[pos_idxs].mean(axis=0)
        add_f = np.zeros(len(ADDUCT_LIST), dtype=np.float32)
        for r in rids:
            a = row_to_spec[r].adduct
            if a in ADDUCT_TO_IDX:
                add_f[ADDUCT_TO_IDX[a]] += 1.0
        if add_f.sum() > 0:
            add_f /= add_f.sum()

        q_smi = ik_to_smi_q[ik]
        q_mass = exact_mass(q_smi)
        if q_mass is None:
            continue

        true_pairs = [(ei, skey) for ei, skey in seeds_by_ik[ik] if skey in key_to_smi]
        if not true_pairs:
            continue
        true_set = set(true_pairs)
        if len(true_pairs) > max_pos:
            pick_p = rng.choice(len(true_pairs), size=max_pos, replace=False)
            true_pairs = [true_pairs[int(k)] for k in pick_p]

        neg_pool: list[tuple[int, str]] = []
        for ei, edit in enumerate(STRUCTURE_EDITS):
            for p_i in index.within(q_mass - edit.mass_change, 10.0):
                pk = index.keys[p_i]
                if pk == ik or (ei, pk) in true_set:
                    continue
                neg_pool.append((ei, index.smiles[p_i]))
        if len(neg_pool) < 8:
            continue

        if len(neg_pool) > 240:
            sub_idx = rng.choice(len(neg_pool), size=240, replace=False)
            neg_sub = [neg_pool[int(k)] for k in sub_idx]
        else:
            neg_sub = neg_pool
        app_negs = [(ei, smi) for ei, smi in neg_sub if is_app(smi, ei)]
        if len(app_negs) < 6:
            continue
        if len(app_negs) > n_neg:
            d_smis = list(dict.fromkeys(smi for _, smi in app_negs))
            d_sep = fp_4096.bits(d_smis).astype(np.float32) @ fs_m
            s_map = dict(zip(d_smis, d_sep.tolist(), strict=True))
            neg_scores = np.array([s_map[smi] for _, smi in app_negs], dtype=np.float32)
            ord_n = np.argsort(-neg_scores)
            n_hard = n_neg // 2
            hard_idx = ord_n[:n_hard]
            rem_idx = ord_n[n_hard:]
            rand_idx = rng.choice(rem_idx, size=min(n_neg - n_hard, len(rem_idx)), replace=False)
            chosen_negs = [app_negs[int(k)] for k in np.concatenate([hard_idx, rand_idx])]
        else:
            chosen_negs = app_negs

        eids_s = [ei for ei, _ in true_pairs] + [ei for ei, _ in chosen_negs]
        sids_s = [get_smi_id(key_to_smi[skey]) for _, skey in true_pairs] + [
            get_smi_id(smi) for _, smi in chosen_negs
        ]
        lbls_s = [1.0] * len(true_pairs) + [0.0] * len(chosen_negs)

        q_iks.append(ik)
        q_z_list.append(z_m)
        q_fl_list.append(fl_m)
        q_fs_list.append(fs_m)
        q_add_list.append(add_f)
        slates.append(
            (np.array(eids_s, dtype=np.int16), np.array(sids_s, dtype=np.int32), np.array(lbls_s, dtype=np.float32))
        )
        if (q_idx + 1) % 1000 == 0:
            print(
                f"  Built slates for {q_idx + 1}/{len(chosen_rows_by_ik)} ({len(slates)} kept, {time.perf_counter() - t3:.1f}s)",
                flush=True,
            )

    del (
        all_z,
        all_fl,
        all_fs,
        row_to_spec,
        spec_objs,
        index,
        key_to_smi,
        db_keys,
        rte_net,
        rte_scorer,
        fp_net,
        fp_pred,
        fp_4096,
    )
    mol_cache.clear()
    gc.collect()

    n_smi = len(smi_list)
    print(f"  Precomputing Morgan on-bits for {n_smi:,} unique parent SMILES...", flush=True)
    fp_nocache = StructureFingerprinter(2, N_FP_BITS, cache_size=0)
    on_offsets = [0]
    on_indices_parts: list[np.ndarray] = []
    for c0 in range(0, n_smi, 4096):
        bits = fp_nocache.bits(smi_list[c0 : c0 + 4096])
        for row in bits:
            idx_on = np.flatnonzero(row).astype(np.int16)
            on_indices_parts.append(idx_on)
            on_offsets.append(on_offsets[-1] + len(idx_on))
    del fp_nocache
    smi_vocab.clear()
    smi_list.clear()
    gc.collect()

    data = {
        "q_iks": q_iks,
        "q_z": np.stack(q_z_list, axis=0).astype(np.float16),
        "q_fl": np.stack(q_fl_list, axis=0).astype(np.float16),
        "q_fs": np.stack(q_fs_list, axis=0).astype(np.float16),
        "q_add": np.stack(q_add_list, axis=0).astype(np.float32),
        "slates": slates,
        "on_offsets": np.array(on_offsets, dtype=np.int64),
        "on_indices": np.concatenate(on_indices_parts) if on_indices_parts else np.zeros(0, dtype=np.int16),
    }
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save(data, tmp)
    tmp.replace(cache_path)
    print(
        f"  Saved {cache_path} ({len(q_iks)} mols, {n_smi:,} parent SMILES) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return data


def train_adapter_ensemble(data: dict, transitions: EditBitTransitions) -> Path:
    t0 = time.perf_counter()
    print("3/3 Training 3-seed EditParentAdapterNetV2 ensemble (everything encoders)...", flush=True)
    q_iks = data["q_iks"]
    q_z = data["q_z"].astype(np.float32)
    q_fl = data["q_fl"].astype(np.float32)
    q_fs = data["q_fs"].astype(np.float32)
    q_add = data["q_add"].astype(np.float32)
    slates = data["slates"]
    on_offsets = data["on_offsets"]
    on_indices = data["on_indices"]

    is_val = np.array(
        [int(hashlib.sha256(f"epnet-ev-val-{ik}".encode()).hexdigest()[:8], 16) % 10 == 0 for ik in q_iks]
    )
    tr_idx = np.flatnonzero(~is_val)
    va_idx = np.flatnonzero(is_val)
    print(f"  Adapter split: train={len(tr_idx)} mols, internal_val={len(va_idx)} mols", flush=True)

    alpha_minus_beta = (transitions.alpha - transitions.beta).astype(np.float32)
    n_seeds, epochs, bs = 3, 8, 32
    models: list[EditParentAdapterNetV2] = []

    for seed in range(n_seeds):
        torch.manual_seed(2000 + seed * 41)
        rng = np.random.default_rng(2000 + seed * 41)
        model = EditParentAdapterNetV2(
            alpha_minus_beta=alpha_minus_beta,
            z_dim=q_z.shape[1],
            n_adducts=len(ADDUCT_LIST),
            rank=64,
            n_edits=N_EDITS,
            n_bits=N_FP_BITS,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val = float("inf")
        best_state = None
        for ep in range(epochs):
            model.train()
            perm = rng.permutation(tr_idx)
            tr_loss_sum, tr_n = 0.0, 0
            for b0 in range(0, len(perm), bs):
                batch_q = perm[b0 : b0 + bs]
                opt.zero_grad()
                q_z_l, q_fs_l, q_fl_l, q_ad_l, e_l, sid_l, y_l, sizes = [], [], [], [], [], [], [], []
                for qi in batch_q:
                    eids, sids, lbls = slates[int(qi)]
                    k = len(eids)
                    sizes.append(k)
                    scale_j = float(rng.uniform(0.75, 1.15))
                    fs_j = q_fs[qi] * scale_j + rng.normal(0.0, 0.08, size=N_FP_BITS).astype(np.float32)
                    fl_j = q_fl[qi] * scale_j + rng.normal(0.0, 0.20, size=N_FP_BITS).astype(np.float32)
                    drop_mask = (rng.random(N_FP_BITS) > 0.15).astype(np.float32)
                    fs_j *= drop_mask
                    fl_j *= drop_mask
                    z_j = q_z[qi] + rng.normal(0.0, 0.04, size=q_z.shape[1]).astype(np.float32)

                    q_z_l.append(np.repeat(z_j[None, :], k, axis=0))
                    q_fs_l.append(np.repeat(fs_j[None, :], k, axis=0))
                    q_fl_l.append(np.repeat(fl_j[None, :], k, axis=0))
                    q_ad_l.append(np.repeat(q_add[qi][None, :], k, axis=0))
                    e_l.append(eids.astype(np.int64))
                    sid_l.append(sids)
                    y_l.append(lbls)

                w_raw, w_norm, bias = model.edit_weights(
                    torch.from_numpy(np.concatenate(q_z_l, axis=0)),
                    torch.from_numpy(np.concatenate(q_fs_l, axis=0)),
                    torch.from_numpy(np.concatenate(q_fl_l, axis=0)),
                    torch.from_numpy(np.concatenate(q_ad_l, axis=0)),
                    torch.from_numpy(np.concatenate(e_l, axis=0)),
                )
                scores = _score_sparse_batch(
                    w_raw, w_norm, bias, on_offsets, on_indices, np.concatenate(sid_l, axis=0)
                )
                loss = torch.tensor(0.0)
                pos = 0
                for sz, lbls in zip(sizes, y_l, strict=True):
                    sc_q = scores[pos : pos + sz]
                    y_q = torch.from_numpy(lbls)
                    y_q = y_q / y_q.sum().clamp_min(1.0)
                    loss = loss - (y_q * F.log_softmax(sc_q, dim=0)).sum()
                    pos += sz
                loss = loss / len(sizes)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tr_loss_sum += float(loss.item()) * len(sizes)
                tr_n += len(sizes)
            sched.step()

            model.eval()
            va_loss_sum, va_top1, va_top5 = 0.0, 0, 0
            with torch.no_grad():
                for qi in va_idx:
                    eids, sids, lbls = slates[int(qi)]
                    wr_e, wn_e, bi_e = model.score_all_edits(
                        torch.from_numpy(q_z[qi]),
                        torch.from_numpy(q_fs[qi]),
                        torch.from_numpy(q_fl[qi]),
                        torch.from_numpy(q_add[qi]),
                    )
                    et = torch.from_numpy(eids.astype(np.int64))
                    sc_q = _score_sparse_batch(wr_e[et], wn_e[et], bi_e[et], on_offsets, on_indices, sids)
                    y_q = torch.from_numpy(lbls)
                    y_q = y_q / y_q.sum().clamp_min(1.0)
                    va_loss_sum += float(-(y_q * F.log_softmax(sc_q, dim=0)).sum().item())
                    ord_q = torch.argsort(sc_q, descending=True).numpy()
                    if lbls[ord_q[0]] > 0:
                        va_top1 += 1
                    if lbls[ord_q[:5]].any():
                        va_top5 += 1
            va_loss = va_loss_sum / max(len(va_idx), 1)
            if va_loss < best_val:
                best_val = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [ev seed {seed}] ep {ep + 1:2d}/{epochs}: tr_nll={tr_loss_sum / tr_n:.4f} "
                f"va_nll={va_loss:.4f} va_top1={va_top1 / len(va_idx) * 100:.1f}% va_top5={va_top5 / len(va_idx) * 100:.1f}%",
                flush=True,
            )
        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()
        models.append(model)

    out_path = OUT_DIR / "ep-v2-everything.adapter_v2.pt"
    EditParentAdapterEnsemble(models).save(out_path)
    print(
        f"  Saved {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out_path


def main() -> None:
    torch.set_num_threads(4)
    comb = build_combined_db()
    transitions = fit_transitions(comb)
    data = build_adapter_cache(comb)
    del comb
    gc.collect()
    train_adapter_ensemble(data, transitions)


if __name__ == "__main__":
    main()
