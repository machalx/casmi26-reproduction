"""CASMI build chooser v2 dev cache."""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cli.fit_pubchem_vote import partition
from src.candidates.datamodels import PubchemGeneratorConfig
from src.candidates.mass_evidence import mass_evidence
from src.candidates.pubchem_generator import PubchemCandidateGenerator
from src.candidates.record_chooser import DIRECT_ADDUCTS
from src.candidates.repository.derivative_fragments_repository import DerivativeFragmentsRepository
from src.candidates.repository.documented_structure_repository import DocumentedStructureRepository
from src.candidates.repository.pubchem_structure_repository import TABLE_ROW, PubchemStructureRepository
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.round_trip_place_scorer import ROUND_TRIP_PLACE_SCALE, RoundTripPlaceScorer
from src.candidates.round_trip_window_scorer import RoundTripWindowScorer
from src.candidates.structure_index import StructureIndex
from src.candidates.structure_table import EXACT_MASS
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.evaluation.b_panel import DEVELOPMENT_FOLDS, panel_fold
from src.evaluation.repository.kept_pool_repository import KeptPoolRepository
from src.fingerprint.predictor import NetworkFingerprintPredictor
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.joint.fingerprint_scorer import FingerprintSeparationScorer
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.scorer import RoundTripScorer
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY

DATA_DIR = Path("data")
OUT_1504 = Path("data/scratch/chooser_v2_dev_1504_fpsep.pkl")
OUT_587 = Path("data/scratch/chooser_v2_dev_587_true2500.pkl")


def _load_dev_molecules(
    repo: KeptPoolRepository,
    run_id: str,
    split: str,
    allowed_mids: set[str] | None,
    keyer: ConnectivityKeyer,
) -> tuple[dict[str, dict], dict[str, object]]:
    kept = repo.load_without_pools(run_id, split)
    mol_meta: dict[str, dict] = {}
    mol_objs: dict[str, object] = {}
    for m in kept.molecules:
        if allowed_mids is not None and m.molecule_id not in allowed_mids:
            continue
        tck = keyer.key(m.true_smiles)
        if not tck:
            continue
        fold = panel_fold(tck)
        if fold not in DEVELOPMENT_FOLDS:
            continue
        specs = m.spectra
        has_direct = 1.0 if any(s.adduct in DIRECT_ADDUCTS for s in specs) else 0.0
        few_peaks = float(np.mean([1.0 if len(s.mzs) < 5 else 0.0 for s in specs])) if specs else 0.0
        mol_meta[m.molecule_id] = {
            "true_ck": tck,
            "fold": fold,
            "has_direct": has_direct,
            "few_peaks": few_peaks,
            "neutral_mass": float(mass_evidence(m).neutral_mass),
        }
        mol_objs[m.molecule_id] = m
    return mol_meta, mol_objs


def _build_1504_split(
    run_id: str,
    split: str,
    mol_meta: dict[str, dict],
    mol_objs: dict[str, object],
    documented,
    sep_scorer: FingerprintSeparationScorer,
    *,
    chooser_weight: float = 0.5,
    use_rt_primary: bool = True,
) -> tuple[list[dict], dict[str, dict[str, float]]]:
    sp_path = DATA_DIR / "validation/runs" / run_id / split / "stage_proposals.parquet"
    df = pd.read_parquet(sp_path)
    df = df[(df["group"] == "pubchem") & (df["molecule_id"].isin(mol_meta))].copy()
    by_mid = {mid: grp for mid, grp in df.groupby("molecule_id", sort=False)}

    records: list[dict] = []
    fg_lookup_by_mid: dict[str, dict[str, float]] = {}
    t_sep = 0.0
    n_sep = 0

    for mid, meta in sorted(mol_meta.items()):
        grp = by_mid.get(mid)
        if grp is None:
            records.append(
                {
                    "molecule_id": mid,
                    "split": split,
                    **meta,
                    "empty": True,
                    "keys": [],
                    "rte": np.zeros(0, dtype=np.float64),
                    "fg": np.zeros(0, dtype=np.float64),
                    "doc": np.zeros(0, dtype=np.float64),
                    "fp_sep": np.zeros(0, dtype=np.float64),
                    "y": np.zeros(0, dtype=np.float32),
                }
            )
            fg_lookup_by_mid[mid] = {}
            continue

        sel_df = grp[grp["stage"] == "selected"].drop_duplicates("identity", keep="first")
        cho_df = grp[grp["stage"] == "chosen"].drop_duplicates("identity", keep="first")
        rt_df = grp[grp["stage"] == "round-trip"].drop_duplicates("identity", keep="first")

        sel_map = dict(zip(sel_df["identity"].astype(str), sel_df["score"].astype(float), strict=True))
        cho_map = dict(zip(cho_df["identity"].astype(str), cho_df["score"].astype(float), strict=True))
        rt_map = dict(zip(rt_df["identity"].astype(str), rt_df["score"].astype(float), strict=True))

        smi_map: dict[str, str] = {}
        for sub_df in (rt_df, sel_df, cho_df):
            for k, smi in zip(sub_df["identity"].astype(str), sub_df["smiles"].astype(str), strict=True):
                if k not in smi_map:
                    smi_map[k] = smi

        fg_map: dict[str, float] = {}
        for k, c_val in cho_map.items():
            if k in sel_map:
                fg_map[k] = max(0.0, (c_val - sel_map[k]) / chooser_weight)
        fg_lookup_by_mid[mid] = fg_map

        has_rt = len(rt_df) > 0 and use_rt_primary
        primary_keys = list(rt_df["identity"].astype(str)) if has_rt else list(sel_df["identity"].astype(str))
        seen = set(primary_keys)
        extra_keys = [k for k in sel_df["identity"].astype(str) if k not in seen] if has_rt else []
        all_keys = primary_keys + extra_keys
        all_smiles = [smi_map[k] for k in all_keys]

        n = len(all_keys)
        rte_arr = np.full(n, np.nan, dtype=np.float64)
        sel_arr = np.full(n, np.nan, dtype=np.float64)
        fg_arr = np.full(n, np.nan, dtype=np.float64)
        doc_arr = np.zeros(n, dtype=np.float64)
        y = np.zeros(n, dtype=np.float32)

        tck = meta["true_ck"]
        for i, k in enumerate(all_keys):
            if k in rt_map:
                rte_arr[i] = rt_map[k]
            if k in sel_map:
                sel_arr[i] = sel_map[k]
            if k in fg_map:
                fg_arr[i] = fg_map[k]
            d = documented.documentation_of(k)
            if d is not None:
                doc_arr[i] = float(d)
            if k[:14] == tck:
                y[i] = 1.0

        if has_rt:
            primary_score = rte_arr.copy()
            miss = ~np.isfinite(primary_score)
            if miss.any() and np.isfinite(primary_score).any():
                floor = float(np.nanmin(primary_score)) - 0.5
                s_vals = np.nan_to_num(sel_arr[miss], nan=0.0)
                primary_score[miss] = floor + 0.5 * s_vals
        else:
            primary_score = sel_arr.copy()

        # Live held-out `pt-fp-sep` on all candidates in this window!
        t0 = time.perf_counter()
        if n > 0:
            fp_sep = np.asarray(sep_scorer.scores(mol_objs[mid].spectra, all_smiles), dtype=np.float64)
        else:
            fp_sep = np.zeros(0, dtype=np.float64)
        t_sep += time.perf_counter() - t0
        n_sep += 1

        records.append(
            {
                "molecule_id": mid,
                "split": split,
                **meta,
                "empty": False,
                "keys": all_keys,
                "rte": primary_score,
                "fg": fg_arr,
                "doc": doc_arr,
                "fp_sep": fp_sep,
                "y": y,
                "has_rt": has_rt,
            }
        )

    print(
        f"  [1504-fpsep] {split:16s}: n={len(records):4d}, sep_avg={1000.0 * t_sep / max(n_sep, 1):.1f} ms/mol",
        flush=True,
    )
    return records, fg_lookup_by_mid


def _build_true2500_split(
    split: str,
    mol_meta: dict[str, dict],
    mol_objs: dict[str, object],
    fg_lookup_by_mid: dict[str, dict[str, float]],
    documented,
    gen: PubchemCandidateGenerator,
    rte_place: RoundTripPlaceScorer,
    sep_scorer: FingerprintSeparationScorer,
) -> tuple[list[dict], dict[str, float]]:
    records: list[dict] = []
    t_win = t_rte = t_sep = 0.0
    n_nonempty = 0

    for idx, (mid, meta) in enumerate(sorted(mol_meta.items()), 1):
        m = mol_objs[mid]
        ev = mass_evidence(m)
        t0 = time.perf_counter()
        df, keys, _, matched = gen._window(ev)
        t_win += time.perf_counter() - t0
        if not len(matched):
            records.append(
                {
                    "molecule_id": mid,
                    "split": split,
                    **meta,
                    "empty": True,
                    "window_size": 0,
                    "true_in_window": False,
                    "keys": [],
                    "rte": np.zeros(0, dtype=np.float64),
                    "rte_cosine": np.zeros(0, dtype=np.float64),
                    "rte_leg": np.zeros(0, dtype=np.float64),
                    "fp_sep": np.zeros(0, dtype=np.float64),
                    "fg": np.zeros(0, dtype=np.float64),
                    "doc": np.zeros(0, dtype=np.float64),
                    "y": np.zeros(0, dtype=np.float32),
                }
            )
            continue

        n_nonempty += 1
        smiles = df[SMILES].to_numpy()[matched].tolist()
        rows = df[TABLE_ROW].to_numpy()[matched]
        mkeys = [str(k) for k in keys[matched]]
        tck = meta["true_ck"]
        true_in_window = any(k[:14] == tck for k in mkeys)

        t1 = time.perf_counter()
        sc = rte_place.scores(ev.spectra, smiles, rows)
        t_rte += time.perf_counter() - t1

        order = np.argsort(-sc, kind="stable")[:2500]
        prop_keys = [mkeys[int(i)] for i in order]
        prop_smiles = [smiles[int(i)] for i in order]
        prop_rte = np.asarray(sc[order], dtype=np.float64)

        # Free cosine decomposition on top-2500 (Morgan bits already cached in shared fingerprinter!)
        prop_cos = rte_place.cosine_scores(ev.spectra, prop_smiles)
        if prop_cos is None:
            prop_cos_arr = np.full(len(order), np.nan, dtype=np.float64)
            prop_leg_arr = np.full(len(order), np.nan, dtype=np.float64)
        else:
            prop_cos_arr = np.asarray(prop_cos, dtype=np.float64)
            prop_leg_arr = (prop_rte - prop_cos_arr) / ROUND_TRIP_PLACE_SCALE

        t2 = time.perf_counter()
        prop_sep = np.asarray(sep_scorer.scores(ev.spectra, prop_smiles), dtype=np.float64)
        t_sep += time.perf_counter() - t2

        fg_map = fg_lookup_by_mid.get(mid, {})
        prop_fg = np.array([fg_map.get(k, np.nan) for k in prop_keys], dtype=np.float64)
        prop_doc = np.array(
            [0.0 if (v := documented.documentation_of(k)) is None else float(v) for k in prop_keys],
            dtype=np.float64,
        )
        prop_y = np.array([1.0 if k[:14] == tck else 0.0 for k in prop_keys], dtype=np.float32)

        records.append(
            {
                "molecule_id": mid,
                "split": split,
                **meta,
                "empty": False,
                "window_size": len(matched),
                "true_in_window": true_in_window,
                "keys": prop_keys,
                "rte": prop_rte,
                "rte_cosine": prop_cos_arr,
                "rte_leg": prop_leg_arr,
                "fp_sep": prop_sep,
                "fg": prop_fg,
                "doc": prop_doc,
                "y": prop_y,
            }
        )
        if idx % 50 == 0 or idx == len(mol_meta):
            print(
                f"  [true2500] {split:16s}: {idx:3d}/{len(mol_meta):3d} | "
                f"rte={t_rte / max(n_nonempty, 1) * 1000:.0f}ms sep={t_sep / max(n_nonempty, 1) * 1000:.0f}ms",
                flush=True,
            )

    timing = {
        "n": len(records),
        "n_nonempty": n_nonempty,
        "win_ms": 1000.0 * t_win / max(len(records), 1),
        "rte_ms": 1000.0 * t_rte / max(n_nonempty, 1),
        "sep_2500_ms": 1000.0 * t_sep / max(n_nonempty, 1),
    }
    return records, timing


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    keyer = ConnectivityKeyer()
    repo = KeptPoolRepository(DATA_DIR)
    documented = DocumentedStructureRepository(DATA_DIR).load()

    # Strictly identify cal500 (excluding blind fresh-250 = first 250 by partition and held-250!).
    fit_kept = repo.load_without_pools("FF-NP-ORG", "s-timstof-fit.pubchem")
    fit_ids = sorted({m.molecule_id for m in fit_kept.molecules}, key=partition)
    assert len(fit_ids) == 750
    fresh_250 = set(fit_ids[:250])
    cal500_ids = set(fit_ids[250:])
    assert len(cal500_ids) == 500 and not (cal500_ids & fresh_250)

    # Strictly held-out twin models ONLY!
    rte_net = RoundTripEncoderRepository(DATA_DIR).load("rte-1b-all", torch.device("cpu"))
    sep_net = FingerprintModelRepository(DATA_DIR).load("pt-fp-sep", torch.device("cpu"))
    assert not getattr(sep_net, "trained_on_everything", False), "Refusing -all/-everything separation model!"
    fp = StructureFingerprinter(2, 4096)
    rte_ws = RoundTripWindowScorer(
        DerivativeFragmentsRepository(DATA_DIR),
        RoundTripScorer(fp, rte_net, torch.device("cpu")),
        fragments_name="pubchem-b1",
    )
    rte_place = RoundTripPlaceScorer(rte_ws)
    sep_scorer = FingerprintSeparationScorer(
        fp, NetworkFingerprintPredictor(sep_net, torch.device("cpu")), sep_net.config.adducts
    )

    pc_repo = PubchemStructureRepository(DATA_DIR)
    db_df = StructureDatabaseRepository(DATA_DIR).load()
    struct_idx = StructureIndex(
        db_df[STRUCTURE_KEY].to_numpy(), db_df[SMILES].to_numpy(), db_df[EXACT_MASS].to_numpy()
    )
    gen = PubchemCandidateGenerator(
        pc_repo, rte_place, struct_idx, PubchemGeneratorConfig(proposed=2500, pooled=250)
    )

    split_specs = [
        ("t2-far-pubchem", "FF-NP-FAR-sep", "t2-far-pubchem", None, True),
        ("cal500", "FF-NP-ORG", "s-timstof", cal500_ids, True),
        ("250-p2", "FF-NP-250-sep", "p2-pubchem", None, True),
        ("s-public", "FF-NP-SPUB-sep", "s-public", None, True),
        ("o-new-held", "FS-PCH-twin-r450w-ONEW-held", "o-new-held", None, False),
    ]

    print("=== Part 1: Enriching all 1,504 dev-fold (0-2) molecules with live held-out pt-fp-sep ===", flush=True)
    data_1504: dict[str, list[dict]] = {}
    fg_lookups: dict[str, dict[str, dict[str, float]]] = {}
    all_meta: dict[str, tuple[dict[str, dict], dict[str, object]]] = {}

    for label, run_id, split, allowed, use_rt in split_specs:
        meta, objs = _load_dev_molecules(repo, run_id, split, allowed, keyer)
        for m_id, info in meta.items():
            assert info["fold"] in DEVELOPMENT_FOLDS, f"Leak! {label}/{m_id} fold={info['fold']}"
            if label == "cal500":
                assert m_id not in fresh_250, f"Leak! {m_id} in blind fresh-250"
        all_meta[label] = (meta, objs)
        recs, fg_map = _build_1504_split(
            run_id, split, meta, objs, documented, sep_scorer, chooser_weight=0.5, use_rt_primary=use_rt
        )
        data_1504[label] = recs
        fg_lookups[label] = fg_map

    OUT_1504.parent.mkdir(parents=True, exist_ok=True)
    with OUT_1504.open("wb") as fh:
        pickle.dump(data_1504, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {OUT_1504} in {time.perf_counter() - t0:.1f}s", flush=True)

    print(
        "\n=== Part 2: Building true proposed=2500 windows (rte-1b-all + pt-fp-sep) on 587 core dev mols ===",
        flush=True,
    )
    data_587: dict[str, list[dict]] = {}
    timings_587: dict[str, dict[str, float]] = {}
    for label in ("t2-far-pubchem", "cal500", "250-p2"):
        meta, objs = all_meta[label]
        recs, timing = _build_true2500_split(
            label, meta, objs, fg_lookups[label], documented, gen, rte_place, sep_scorer
        )
        data_587[label] = recs
        timings_587[label] = timing

    with OUT_587.open("wb") as fh:
        pickle.dump({"splits": data_587, "timings": timings_587}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {OUT_587} (total elapsed {time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
