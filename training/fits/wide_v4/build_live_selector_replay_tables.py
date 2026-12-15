"""CASMI build live selector replay tables."""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_oof_enriched import EXTRA_TERMS, GUARD_CONFIDENCE, decompose_compact_scores

from cli.selector import _profile, _terms_order
from src.candidates.datamodels import SelectorForm, TowersTerm
from src.candidates.peak_reader import PeakReaderNetwork
from src.candidates.repository.documented_structure_repository import PUBCHEM_TABLE, DocumentedStructureRepository
from src.candidates.repository.pool_selector_repository import PoolSelectorRepository
from src.common.settings import AppSettings
from src.evaluation.repository.kept_pool_repository import KeptPoolRepository
from src.evaluation.repository.run_trace_repository import RunTraceRepository
from src.evaluation.selector_analog_term import AnalogTerm
from src.evaluation.selector_fast import load_compact_split

DATA_DIR = AppSettings().data_dir
OOF_DIR = Path("data/scratch/wide_v4/oof_enriched")
OUT_DIR = Path("data/scratch/wide_v4/live_replay")
SERVING_SELECTOR_NAME = "pch-st-r450w-n10-doc-sep-rt-tte-fg-r1-np"

TARGETS = (
    ("t1", "FF-NP-NEAR-sep", False),
    ("t1-own", "FF-NP-T1OWN-sep", False),
    ("t2-coconut", "FF-NP-NEAR-sep", False),
    ("t2-far-pubchem", "FF-NP-FAR-sep", False),
    ("t3-far", "FF-NP-FAR-sep", True),
    ("s-public.database", "FF-NP-SPUB-sep", False),
    ("s-public.pubchem", "FF-NP-SPUB-sep", False),
    ("s-public.nowhere", "FF-NP-SPUB-sep", True),
    ("s-timstof-fit.database", "FF-NP-ORG", False),
    ("s-timstof-fit.pubchem", "FF-NP-ORG", False),
    ("s-timstof-fit.nowhere", "FF-NP-ORG", True),
    ("p2", "FF-NP-250-sep", False),
    ("p2-pubchem", "FF-NP-250-sep", False),
)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    settings = AppSettings()
    sel_repo = PoolSelectorRepository(DATA_DIR)
    fitted = sel_repo.load(SERVING_SELECTOR_NAME)
    assert fitted.reader_weights is not None
    pr_net = PeakReaderNetwork.of(fitted.reader_weights)
    pr_net.eval()

    run_profile, _ = _profile(settings, "FF-NP-NEAR-sep", None)
    terms_order = _terms_order(run_profile, EXTRA_TERMS, TowersTerm.ROUND_TRIP)
    parent_terms = _terms_order(run_profile)
    print(f"Loaded live selector {SERVING_SELECTOR_NAME}: scale={fitted.scale:.4f}", flush=True)

    kp_repo = KeptPoolRepository(DATA_DIR)
    trace_repo = RunTraceRepository(DATA_DIR)
    docs = DocumentedStructureRepository(DATA_DIR).load(PUBCHEM_TABLE)
    str_cache: dict[str, str] = {}

    for split, run_id, true_undoc in TARGETS:
        ts = time.perf_counter()
        enr = pd.read_parquet(OOF_DIR / f"enriched50-{split}.parquet")
        enr_mols = set(enr["molecule_id"].astype(str))
        loaded = load_compact_split(
            kp_repo,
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
        mols = loaded.molecules
        pools = loaded.pools
        if true_undoc:
            # Zero out documentation column on true structures (twin_mask)
            doc_idx = list(terms_order.feature_names).index("documentation")
            for mol, pool in zip(mols, pools, strict=True):
                if mol.twin_mask is not None and mol.twin_mask.any():
                    pool.features[mol.twin_mask, doc_idx] = 0.0

        live_map: dict[tuple[str, str], tuple[float, float, float, float]] = {}
        for mol, pool in zip(mols, pools, strict=True):
            mid = str(mol.molecule_id)
            if mid not in enr_mols:
                continue
            g_s, r_s, sp_s, pr_s = decompose_compact_scores(mol, pool, fitted, terms_order, None, pr_net)
            for sm, gs, rs, sps, prs in zip(mol.smiles, g_s, r_s, sp_s, pr_s, strict=True):
                live_map[(mid, str(sm))] = (float(gs), float(rs), float(sps), float(prs))

        n = len(enr)
        l_g = np.full(n, np.nan, dtype=np.float64)
        l_r = np.full(n, np.nan, dtype=np.float64)
        l_sp = np.full(n, np.nan, dtype=np.float64)
        l_pr = np.full(n, np.nan, dtype=np.float64)
        for i, (mid, sm, pl) in enumerate(zip(enr["molecule_id"], enr["smiles"], enr["place"], strict=False)):
            if pl <= 0:
                continue
            vals = live_map.get((str(mid), str(sm)))
            if vals is not None:
                l_g[i], l_r[i], l_sp[i], l_pr[i] = vals

        out = enr.copy()
        out["live_masked_selector_score"] = l_g
        out["live_raw_selector_score"] = l_r
        out["live_spectral_selector_score"] = l_sp
        out["live_peak_reader_score"] = l_pr

        rm = out["place"].to_numpy() > 0
        oof_med = float(np.nanmedian(out.loc[rm, "raw_selector_score"]))
        live_med = float(np.nanmedian(out.loc[rm, "live_raw_selector_score"]))
        out.to_parquet(OUT_DIR / f"live50-{split}.parquet", index=False)
        print(
            f"  {split:24s}: mols={len(enr_mols):4d} cov={np.isfinite(l_r[rm]).mean():.4f} | "
            f"oof_med={oof_med:+.3f} -> live_med={live_med:+.3f} (shift={live_med - oof_med:+.3f}) ({time.perf_counter() - ts:.1f}s)",
            flush=True,
        )
        del loaded, mols, pools, out
        gc.collect()

    print(f"Saved all live serving selector replay tables in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
