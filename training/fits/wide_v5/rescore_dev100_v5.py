"""CASMI rescore dev100 v5."""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wide_v4"))
from iter2_features import FG3_RUN_MAP
from rescore_wr1_dev60 import OUT_PATH as DEV60_JUDGE_PATH, SPLIT_BASE_MAP, _summarize_matrix
from screen_v4_affine_vs_v2 import OOF_DIR

from cli.forward import _with_acquisition
from src.candidates.datamodels import PooledCandidate
from src.candidates.selector_rank_correction import _formula_group_arrays
from src.candidates.wide_v4_features import peak_evidence_prec_excl_net
from src.candidates.wide_v5_features import _peak_evidence_features_canonical
from src.chem.fingerprint import StructureFingerprinter
from src.common.settings import AppSettings
from src.decoder.datamodels import DecoderPrecision
from src.decoder.judge import DecoderStructureJudge
from src.decoder.repository.structure_decoder_repository import StructureDecoderRepository
from src.evaluation.repository.kept_pool_repository import KeptPoolRepository
from src.forward.datamodels import MatchConfig
from src.forward.ensemble_predictor import MeanSpectrumPredictor, ensemble_explained_by_peak
from src.forward.predictor import GENERATOR_FEATURES, FragmentGeneratorPredictor
from src.forward.repository.fragment_generator_repository import FragmentGeneratorRepository
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.scorer import RoundTripScorer
from src.spectra.repository.competition_data_repository import (
    COLLISION_ENERGIES,
    ENERGY_UNIT,
    INSTRUMENT,
    CompetitionDataRepository,
)

OUT_DIR = Path("data/scratch/wide_v5")
PARTS_DIR = OUT_DIR / "parts_dev100"
FP4_OUT = OUT_DIR / "fp4_cd30_dev100.parquet"
RTR_OUT = OUT_DIR / "rtr_d2z_dev100.parquet"
FG2_OUT = OUT_DIR / "fg2_peak_dev100.parquet"

FP4_NAME = "ws-fp4-rte4-cd30"
RTR_NAME = "rtr-d2z"
FG_NAMES = ("fg-r1-np", "fg-r1-general")


def _heavy_atoms(smiles: str) -> int:
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    return int(mol.GetNumHeavyAtoms()) if mol is not None else 0


def collect_dev100_worklist() -> dict[str, tuple[str, str, dict[str, list[str]]]]:
    """Collect ALL 5 folds (`100%` dev, ZERO `held-250`/`fresh-250`!) deduplicated by `split_base`."""
    by_base: dict[str, dict[str, set[str]]] = {}
    base_source: dict[str, tuple[str, str]] = {}
    for split, (split_base, canon_split) in SPLIT_BASE_MAP.items():
        assert "held" not in split and "fresh" not in split, f"REFUSED confirmation split {split!r}!"
        run_id, _ = FG3_RUN_MAP[canon_split]
        base_source[split_base] = (run_id, canon_split)
        raw = pd.read_parquet(OOF_DIR / f"enriched50-{split}.parquet", columns=["molecule_id", "smiles"])
        raw = raw[raw["smiles"].notna()]
        m_map = by_base.setdefault(split_base, {})
        for mid, grp in raw.groupby("molecule_id", sort=False):
            m_map.setdefault(str(mid), set()).update(grp["smiles"].astype(str).tolist())
    out: dict[str, tuple[str, str, dict[str, list[str]]]] = {}
    for split_base in sorted(by_base):
        run_id, canon_split = base_source[split_base]
        out[split_base] = (run_id, canon_split, {mid: sorted(s) for mid, s in sorted(by_base[split_base].items())})
    return out


def _dummy_candidates(smiles_list: list[str]) -> list[PooledCandidate]:
    return [
        PooledCandidate(structure_key=f"k{i}", smiles=smi, mass_error_ppm=0.0, groups=frozenset())
        for i, smi in enumerate(smiles_list)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="CPU verification only (0 GPU).")
    parser.add_argument("--force", action="store_true", help="Ignore cached parts.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    data_dir = AppSettings().data_dir
    decoders = StructureDecoderRepository(data_dir)
    fg_repo = FragmentGeneratorRepository(data_dir)
    rte_repo = RoundTripEncoderRepository(data_dir)

    assert decoders.exists(FP4_NAME) and not decoders.trained_on_everything(FP4_NAME)
    assert rte_repo.exists(RTR_NAME) and not rte_repo.trained_on_everything(RTR_NAME)
    for fg_name in FG_NAMES:
        assert fg_repo.exists(fg_name) and not fg_repo.trained_on_everything(fg_name)
    print(
        f"[CHECK] Held-out twins verified (trained_on_everything=False): {FP4_NAME}, {RTR_NAME}, {FG_NAMES}",
        flush=True,
    )

    worklist = collect_dev100_worklist()
    tot_mols = sum(len(ms) for _, _, ms in worklist.values())
    tot_pairs = sum(sum(len(v) for v in ms.values()) for _, _, ms in worklist.values())
    print(
        f"[WORKLIST 100%] {len(worklist)} split bases | {tot_mols} unique mols | {tot_pairs} unique pairs",
        flush=True,
    )

    kept_repo = KeptPoolRepository(data_dir)
    if args.dry_run:
        for split_base, (run_id, canon_split, mol_smiles) in worklist.items():
            kept = kept_repo.load_without_pools(run_id, canon_split)
            by_id = {m.molecule_id: m for m in kept.molecules}
            missing = [mid for mid in mol_smiles if mid not in by_id]
            assert not missing, f"{split_base}: missing {len(missing)} mols"
            print(
                f"  [DRY-RUN OK] {split_base:15s}: {len(mol_smiles):4d} mols, {sum(len(v) for v in mol_smiles.values()):6d} pairs",
                flush=True,
            )
        print(f"[DRY-RUN PASSED] Ready for GPU queue ({time.perf_counter() - t0:.1f}s).", flush=True)
        return

    assert torch.cuda.is_available(), "CUDA required for GPU rescore!"
    device = torch.device("cuda")
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    heavy_cache: dict[str, int] = {}

    # === STAGE 1: ws-fp4-rte4-cd30 (reuse dev60 cache, score ONLY missing folds {3,4}!) ===
    t1 = time.perf_counter()
    dev60_df = pd.read_parquet(DEV60_JUDGE_PATH) if DEV60_JUDGE_PATH.exists() else pd.DataFrame()
    dev60_keys: set[tuple[str, str]] = (
        set(zip(dev60_df["split_base"].astype(str), dev60_df["molecule_id"].astype(str), strict=False))
        if len(dev60_df)
        else set()
    )
    print(f"[STAGE 1] Loading {FP4_NAME} onto {device} (reusing {len(dev60_keys)} dev60 mols)...", flush=True)
    fp4_net = decoders.load(FP4_NAME, device)
    assert fp4_net.config.analog_stream is None
    fp4_judge = DecoderStructureJudge(fp4_net, device, DecoderPrecision.BFLOAT16)

    fp4_parts: list[pd.DataFrame] = []
    for split_base, (run_id, canon_split, mol_smiles) in worklist.items():
        part_path = PARTS_DIR / f"fp4_{split_base}.parquet"
        if part_path.exists() and not args.force:
            fp4_parts.append(pd.read_parquet(part_path))
            continue
        ts = time.perf_counter()
        kept = kept_repo.load_without_pools(run_id, canon_split)
        by_id = {m.molecule_id: m for m in kept.molecules}
        cached_sub = (
            dev60_df[dev60_df["split_base"] == split_base][
                [
                    "split_base",
                    "molecule_id",
                    "smiles",
                    "n_spectra",
                    "n_heavy_atoms",
                    "fp4_n_tokens",
                    "fp4_cd30_score",
                    "fp4_cd30_formula_score",
                    "fp4_cd30_spec_min",
                    "fp4_cd30_spec_max",
                    "fp4_cd30_spec_std",
                ]
            ]
            if len(dev60_df)
            else pd.DataFrame()
        )
        # Keep cached rows only for molecules whose full SMILES set is already covered
        cached_mids = set(cached_sub["molecule_id"].astype(str)) if len(cached_sub) else set()
        todo = [(mid, sl) for mid, sl in mol_smiles.items() if mid not in cached_mids]
        rows: list[dict] = []
        for idx, (mid, smiles_list) in enumerate(todo, 1):
            mol = by_id[mid]
            mat = (
                fp4_judge.spectrum_log_probabilities(mol.spectra, smiles_list)
                if (mol.spectra and smiles_list)
                else np.full((len(mol.spectra) + 1, len(smiles_list)), np.nan, dtype=np.float64)
            )
            s_dict = _summarize_matrix(mat, "fp4_cd30")
            n_sp = len(mol.spectra)
            for i, smi in enumerate(smiles_list):
                nh = heavy_cache.get(smi)
                if nh is None:
                    nh = _heavy_atoms(smi)
                    heavy_cache[smi] = nh
                nt = fp4_judge.written_tokens(smi)
                row = {
                    "split_base": split_base,
                    "molecule_id": mid,
                    "smiles": smi,
                    "n_spectra": n_sp,
                    "n_heavy_atoms": int(nh),
                    "fp4_n_tokens": int(nt) if nt is not None else -1,
                }
                for col, arr in s_dict.items():
                    row[col] = float(arr[i])
                rows.append(row)
        df_new = pd.DataFrame(rows)
        df_part = pd.concat([cached_sub, df_new], ignore_index=True) if len(cached_sub) else df_new
        tmp = part_path.with_suffix(".tmp.parquet")
        df_part.to_parquet(tmp, index=False)
        tmp.replace(part_path)
        fp4_parts.append(df_part)
        print(
            f"  [FP4 {split_base:15s}] cached={len(cached_mids):3d}, new={len(todo):3d} ({time.perf_counter() - ts:.1f}s)",
            flush=True,
        )
    fp4_all = pd.concat(fp4_parts, ignore_index=True)
    fp4_all.to_parquet(FP4_OUT.with_suffix(".tmp.parquet"), index=False)
    FP4_OUT.with_suffix(".tmp.parquet").replace(FP4_OUT)
    print(f"[STAGE 1 DONE] {FP4_OUT} ({len(fp4_all)} rows, {time.perf_counter() - t1:.1f}s)", flush=True)

    del fp4_judge, fp4_net
    decoders._conditioner_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()

    # === STAGE 2: rtr-d2z across all 5 folds ===
    t2 = time.perf_counter()
    print(f"[STAGE 2] Loading {RTR_NAME} onto {device}...", flush=True)
    rtr_net = rte_repo.load(RTR_NAME, device, local_scoring=True)
    rtr_fp = StructureFingerprinter(
        radius=rtr_net.config.reader.fingerprint_radius, size=rtr_net.config.fingerprint_size, cache_size=100_000
    )
    rtr_scorer = RoundTripScorer(rtr_fp, rtr_net, device)

    rtr_parts: list[pd.DataFrame] = []
    for split_base, (run_id, canon_split, mol_smiles) in worklist.items():
        part_path = PARTS_DIR / f"rtr_{split_base}.parquet"
        if part_path.exists() and not args.force:
            rtr_parts.append(pd.read_parquet(part_path))
            continue
        ts = time.perf_counter()
        kept = kept_repo.load_without_pools(run_id, canon_split)
        by_id = {m.molecule_id: m for m in kept.molecules}
        rows = []
        for mid, smiles_list in mol_smiles.items():
            mol = by_id[mid]
            if mol.spectra and smiles_list:
                raw_sc = rtr_scorer.scores(mol.spectra, smiles_list)
                sc = np.asarray([np.nan if v is None else float(v) for v in raw_sc], dtype=np.float64)
            else:
                sc = np.full(len(smiles_list), np.nan, dtype=np.float64)
            for smi, val in zip(smiles_list, sc, strict=True):
                rows.append(
                    {"split_base": split_base, "molecule_id": mid, "smiles": smi, "rtr_d2z_score": float(val)}
                )
        df_part = pd.DataFrame(rows)
        tmp = part_path.with_suffix(".tmp.parquet")
        df_part.to_parquet(tmp, index=False)
        tmp.replace(part_path)
        rtr_parts.append(df_part)
        print(f"  [RTR {split_base:15s}] {len(mol_smiles):4d} mols ({time.perf_counter() - ts:.1f}s)", flush=True)
    rtr_all = pd.concat(rtr_parts, ignore_index=True)
    rtr_all.to_parquet(RTR_OUT.with_suffix(".tmp.parquet"), index=False)
    RTR_OUT.with_suffix(".tmp.parquet").replace(RTR_OUT)
    print(f"[STAGE 2 DONE] {RTR_OUT} ({len(rtr_all)} rows, {time.perf_counter() - t2:.1f}s)", flush=True)

    del rtr_scorer, rtr_fp, rtr_net
    gc.collect()
    torch.cuda.empty_cache()

    # === STAGE 3: Unified 2-FG (fg-r1-np + fg-r1-general) + canonical top-50 PeakEvidence across all 5 folds ===
    t3 = time.perf_counter()
    print(
        f"[STAGE 3] Loading 2-FG {FG_NAMES} onto {device} (tree_fragments=True + acquisition conditions)...",
        flush=True,
    )
    acquisition = CompetitionDataRepository(data_dir).read_training_acquisition(
        [COLLISION_ENERGIES, ENERGY_UNIT, INSTRUMENT]
    )
    cfg = MatchConfig()
    members = [
        FragmentGeneratorPredictor(
            fg_repo.load(name, device, local_scoring=True),
            cfg,
            device,
            adducts=fg_repo.supported_adducts(name),
            feature_limit=GENERATOR_FEATURES,
            tree_fragments=True,
        )
        for name in FG_NAMES
    ]
    predictor = MeanSpectrumPredictor(members)

    fg2_parts: list[pd.DataFrame] = []
    for split_base, (run_id, canon_split, mol_smiles) in worklist.items():
        part_path = PARTS_DIR / f"fg2_{split_base}.parquet"
        if part_path.exists() and not args.force:
            fg2_parts.append(pd.read_parquet(part_path))
            continue
        ts = time.perf_counter()
        kept = kept_repo.load_without_pools(run_id, canon_split)
        by_id = {m.molecule_id: m for m in kept.molecules}
        rows = []
        n_mols = len(mol_smiles)
        for idx, (mid, smiles_list) in enumerate(mol_smiles.items(), 1):
            mol = by_id[mid]
            spectra_acq = tuple(_with_acquisition(mol, acquisition))
            k = len(smiles_list)
            ens_res = ensemble_explained_by_peak(predictor, cfg, spectra_acq, smiles_list)
            fg_ens = np.full(k, np.nan) if ens_res.scores is None else np.asarray(ens_res.scores, dtype=np.float64)
            fg_np = (
                np.full(k, np.nan)
                if ens_res.member_scores[0] is None
                else np.asarray(ens_res.member_scores[0], dtype=np.float64)
            )
            fg_gen = (
                np.full(k, np.nan)
                if ens_res.member_scores[1] is None
                else np.asarray(ens_res.member_scores[1], dtype=np.float64)
            )
            if ens_res.scores is not None and ens_res.evidence is not None:
                prec_new, excl_new = peak_evidence_prec_excl_net(ens_res.scores, ens_res.evidence)
            else:
                prec_new, excl_new = np.full(k, np.nan, dtype=np.float64), np.full(k, np.nan, dtype=np.float64)
            cands = _dummy_candidates(smiles_list)
            f_arrays = _formula_group_arrays(smiles_list)
            pk = _peak_evidence_features_canonical(ens_res.evidence, cands, f_arrays)
            for i, smi in enumerate(smiles_list):
                rows.append(
                    {
                        "split_base": split_base,
                        "molecule_id": mid,
                        "smiles": smi,
                        "fg2_ens_score": float(fg_ens[i]),
                        "fg_member__fg_r1_np": float(fg_np[i]),
                        "fg_member__fg_r1_general": float(fg_gen[i]),
                        "fg_pred_prec_new": float(prec_new[i]),
                        "fg_excl_net_new": float(excl_new[i]),
                        "fg_pred_prec": float(pk["fg_pred_prec"][i]),
                        "fg_meas_rec": float(pk["fg_meas_rec"][i]),
                        "fg_idf_cosine": float(pk["fg_idf_cosine"][i]),
                        "fg_excl_gain": float(pk["fg_excl_gain"][i]),
                        "fg_excl_loss": float(pk["fg_excl_loss"][i]),
                        "fg_min_scan": float(pk["fg_min_scan"][i]),
                        "fg_scan_spread": float(pk["fg_scan_spread"][i]),
                    }
                )
            if idx % 200 == 0 or idx == n_mols:
                el = time.perf_counter() - ts
                print(
                    f"  [FG2 {split_base:15s}] {idx:4d}/{n_mols:4d} ({el:.1f}s, {el / idx * 1000:.1f} ms/mol)",
                    flush=True,
                )
        df_part = pd.DataFrame(rows)
        tmp = part_path.with_suffix(".tmp.parquet")
        df_part.to_parquet(tmp, index=False)
        tmp.replace(part_path)
        fg2_parts.append(df_part)
    fg2_all = pd.concat(fg2_parts, ignore_index=True)
    fg2_all.to_parquet(FG2_OUT.with_suffix(".tmp.parquet"), index=False)
    FG2_OUT.with_suffix(".tmp.parquet").replace(FG2_OUT)
    print(f"[STAGE 3 DONE] {FG2_OUT} ({len(fg2_all)} rows, {time.perf_counter() - t3:.1f}s)", flush=True)
    print(f"[ALL DEV100 RESCORE DONE] Total time: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
