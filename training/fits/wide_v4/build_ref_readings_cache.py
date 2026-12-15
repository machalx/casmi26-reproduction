"""CASMI build ref readings cache."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from cli.reference_evidence import READING_PROFILE
from src.candidates.datamodels import Candidate
from src.candidates.reference_readings import ReferenceReader
from src.candidates.spectral_library import SpectralLibrary
from src.candidates.reference_readings import ReferenceTagger
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.settings import AppSettings
from src.pipeline.builder import retrieval_config
from src.pipeline.factory import named_profile
from src.spectra.peak_cleaning import PeakCleaner
from src.spectra.preprocessing import SpectrumPreprocessor
from src.spectra.repository.competition_data_repository import (
    SMILES,
    SOURCE,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)
from src.spectra.same_measurement import MirrorCopyRule

DATA_DIR = AppSettings().data_dir
RR_ROOT = DATA_DIR / "validation" / "reference-readings"
OOF_ROOT = Path("data/scratch/wide_v4/oof_enriched")
OUT_PATH = Path("data/scratch/wide_v4/ref_readings_cache.parquet")


def _rename_rr(df: pd.DataFrame, split_key: str) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "split_key": split_key,
            "molecule_id": df["molecule_id"].astype(str),
            "smiles": df["smiles"].astype(str),
            "rr_library_score": df["library_score"].astype(np.float64),
            "rr_matched": df["matched"].astype(np.float64),
            "rr_entropy": df["entropy"].astype(np.float64),
            "rr_query_explained": df["query_explained"].astype(np.float64),
            "rr_top3_covered": df["top3_covered"].astype(np.float64),
            "rr_coverage": df["coverage"].astype(np.float64),
            "rr_few_pairs": df["few_pairs"].astype(np.float64),
            "rr_references": df["references"].astype(np.float64),
            "rr_sources": df["sources"].astype(np.float64),
            "rr_named_twice": df["named_twice"].astype(np.float64),
            "rr_gap": df["gap"].astype(np.float64),
            "rr_set_best_entropy": df["set_best_entropy"].astype(np.float64),
        }
    )
    return out.drop_duplicates(["split_key", "molecule_id", "smiles"])


def compute_s_public_readings() -> pd.DataFrame:
    """Compute exact `ReferenceReader` readings for `s-public` candidates with `library_score > 0`."""
    t0 = time.perf_counter()
    # Collect all (molecule_id, structure_key, smiles) with library_score > 0 across s-public.*
    run_dir = DATA_DIR / "validation" / "runs" / "FF-NP-SPUB-sep"
    sp_dfs = []
    for world in ("database", "pubchem", "nowhere"):
        enr = pd.read_parquet(
            OOF_ROOT / f"enriched50-s-public.{world}.parquet", columns=["molecule_id", "smiles", "library_score"]
        )
        enr = enr[enr["library_score"].notna() & (enr["library_score"] > 0)]
        kp = pd.read_parquet(
            run_dir / f"s-public.{world}" / "kept_pool.parquet", columns=["molecule_id", "smiles", "structure_key"]
        ).drop_duplicates(["molecule_id", "smiles"])
        m = enr.merge(kp, on=["molecule_id", "smiles"], how="left")
        sp_dfs.append(m)
    need = pd.concat(sp_dfs, ignore_index=True).drop_duplicates(["molecule_id", "smiles"])
    print(
        f"s-public unique (mol, smiles) with library_score > 0: {len(need)}, unique mols: {need['molecule_id'].nunique()}, unique keys: {need['structure_key'].nunique()}",
        flush=True,
    )

    # Load s-public spectra rows & true structures to exclude (same split as TuningExamSplitter)
    kept_mols = pd.read_parquet(run_dir / "s-public.database" / "kept_molecules.parquet")
    kept_spec = pd.read_parquet(run_dir / "s-public.database" / "kept_spectra.parquet")
    needed_mols = set(need["molecule_id"])
    kept_spec = kept_spec[kept_spec["molecule_id"].isin(needed_mols)]

    config = retrieval_config(named_profile(READING_PROFILE))
    preprocessor = SpectrumPreprocessor(config.preprocessing)
    peak_cleaner = PeakCleaner(config.comparison) if config.comparison else None
    repo = CompetitionDataRepository(DATA_DIR)
    train_struct = repo.read_training_structures()

    # Exclude all tuning / s-public connectivity keys from the library (s-public is hidden/Class-2)
    ck = ConnectivityKeyer()
    # In s-public, exclude every spectrum whose connectivity key is in s-public's true_smiles!
    # Also check if any candidate in `need` shares a key with `kept_mols` - wait: in `s-public`, true structures are hidden.
    spub_true_ck = {ck.key(s) for s in kept_mols["true_smiles"].dropna().unique()}
    needed_keys = set(need["structure_key"].dropna().astype(str))
    sub_lib = train_struct[train_struct[STRUCTURE_KEY].isin(needed_keys)].copy()
    sub_lib_ck = sub_lib[SMILES].map(ck.key)
    sub_lib = sub_lib[~sub_lib_ck.isin(spub_true_ck)]
    print(
        f"Reading {len(sub_lib)} reference spectra for {sub_lib[STRUCTURE_KEY].nunique()} needed structure_keys...",
        flush=True,
    )

    spectral_library = SpectralLibrary()
    tagger = ReferenceTagger()
    measured: dict = {}
    rows_idx = sub_lib.index.to_numpy()
    skeys = sub_lib[STRUCTURE_KEY].to_numpy()
    sources = sub_lib[SOURCE].to_numpy() if SOURCE in sub_lib.columns else [""] * len(rows_idx)
    for sk, src, spec in zip(skeys, sources, repo.read_training_spectra(rows_idx), strict=True):
        src_s = src if isinstance(src, str) else ""
        measured[spec.spectrum_id] = spec
        ref = preprocessor.preprocess(spec)
        spectral_library.add(
            str(sk), ref if peak_cleaner is None else peak_cleaner.clean(ref), tagger.tag(src_s, spec)
        )

    # Read query spectra for needed_mols directly from train.parquet using `row` in kept_spectra
    q_rows_idx = kept_spec["row"].to_numpy()
    q_mids = kept_spec["molecule_id"].to_numpy()
    q_by_mol: dict[str, list] = {}
    for mid, spec in zip(q_mids, repo.read_training_spectra(q_rows_idx), strict=True):
        prep = preprocessor.preprocess(spec)
        cleaned = prep if peak_cleaner is None else peak_cleaner.clean(prep)
        q_by_mol.setdefault(str(mid), []).append(cleaned)

    reader = ReferenceReader(spectral_library, config.cosine_tolerance, MirrorCopyRule(), measured)
    out_rows = []
    for mid, grp in need.groupby("molecule_id", sort=False):
        qspecs = tuple(q_by_mol.get(str(mid), ()))
        if not qspecs:
            continue
        cands = [
            Candidate(structure_key=str(r.structure_key), smiles=str(r.smiles), score=0.0, mass_error_ppm=0.0)
            for r in grp.itertuples(index=False)
        ]
        smiles_of = {c.structure_key: c.smiles for c in cands}
        own = reader.own_readings(qspecs, cands)
        if not own:
            continue
        groups = reader.copy_groups(own)
        for rr in reader.compared(own, groups):
            d = rr.model_dump(exclude={"structure_key"})
            out_rows.append(
                {
                    "split_key": "s-public",
                    "molecule_id": str(mid),
                    "smiles": smiles_of[rr.structure_key],
                    "rr_library_score": float(d["library_score"]),
                    "rr_matched": float(d["matched"]),
                    "rr_entropy": float(d["entropy"]),
                    "rr_query_explained": float(d["query_explained"]),
                    "rr_top3_covered": float(d["top3_covered"]),
                    "rr_coverage": float(d["coverage"]),
                    "rr_few_pairs": float(d["few_pairs"]),
                    "rr_references": float(d["references"]),
                    "rr_sources": float(d["sources"]),
                    "rr_named_twice": float(d["named_twice"]),
                    "rr_gap": float(d["gap"]),
                    "rr_set_best_entropy": float(d["set_best_entropy"]),
                }
            )
    res = pd.DataFrame(out_rows)
    print(f"Computed {len(res)} s-public ReferenceReadings in {time.perf_counter() - t0:.1f}s!", flush=True)
    return res


def main() -> None:
    t0 = time.perf_counter()
    parts: list[pd.DataFrame] = []

    cells = pd.read_parquet(RR_ROOT / "re-cells-v1" / "readings.parquet")
    for split_name, state in (
        ("t1", "kept"),
        ("t1-own", "kept"),
        ("t2-coconut", "hidden"),
        ("t2-far-pubchem", "hidden"),
        ("t3-far", "hidden"),
    ):
        sub = cells[(cells["split"] == split_name) & (cells["state"] == state)]
        parts.append(_rename_rr(sub, split_name))

    st = pd.read_parquet(RR_ROOT / "re-stimstof-v1" / "readings.parquet")
    parts.append(_rename_rr(st[st["state"] == "hidden"], "s-timstof-fit"))

    r250 = pd.read_parquet(RR_ROOT / "re-250-v1" / "readings.parquet")
    for split_name in ("p2", "p2-pubchem"):
        sub = r250[(r250["split"] == split_name) & (r250["state"] == "hidden")]
        parts.append(_rename_rr(sub, split_name))

    parts.append(compute_s_public_readings())
    cache = pd.concat(parts, ignore_index=True).drop_duplicates(["split_key", "molecule_id", "smiles"])

    # Verify exact parity across ALL 13 enriched50 splits!
    split_map = {
        "t1": "t1",
        "t1-own": "t1-own",
        "t2-coconut": "t2-coconut",
        "t2-far-pubchem": "t2-far-pubchem",
        "t3-far": "t3-far",
        "s-timstof-fit.database": "s-timstof-fit",
        "s-timstof-fit.pubchem": "s-timstof-fit",
        "s-timstof-fit.nowhere": "s-timstof-fit",
        "s-public.database": "s-public",
        "s-public.pubchem": "s-public",
        "s-public.nowhere": "s-public",
        "p2": "p2",
        "p2-pubchem": "p2-pubchem",
    }
    print("\n=== PARITY CHECK ACROSS ALL 13 ENRICHED50 SPLITS ===", flush=True)
    for split, skey in split_map.items():
        enr = pd.read_parquet(
            OOF_ROOT / f"enriched50-{split}.parquet", columns=["molecule_id", "smiles", "library_score"]
        )
        has_lib = enr[enr["library_score"].notna() & (enr["library_score"] > 0)]
        sub_c = cache[cache["split_key"] == skey]
        m = has_lib.merge(sub_c, on=["molecule_id", "smiles"], how="left")
        cov = float(m["rr_matched"].notna().mean()) if len(m) else 1.0
        diff = (m["library_score"] - m["rr_library_score"]).abs().dropna()
        md = float(diff.max()) if len(diff) else 0.0
        print(f"  {split:24s}: lib_rows={len(has_lib):4d} cov={cov:.4f} max_diff={md:.6f}", flush=True)
        assert cov >= 0.995, f"Low coverage on {split}: {cov}"
        assert md < 1e-5, f"Parity mismatch on {split}: {md}"

    cache.to_parquet(OUT_PATH, index=False)
    print(
        f"\nSaved {len(cache)} exact ReferenceReadings rows to {OUT_PATH} in {time.perf_counter() - t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
