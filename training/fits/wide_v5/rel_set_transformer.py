"""CASMI rel set transformer."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.candidates.selector_rank_correction import _cached_smiles_formula


@lru_cache(maxsize=200_000)
def _cached_morgan_and_murcko(smiles: str) -> tuple[object | None, str]:
    """Return `(ExplicitBitVect 2048-bit Morgan r=2, generic Murcko scaffold SMILES)`."""
    if not smiles:
        return None, ""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, ""
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        try:
            sc_smi = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        except Exception:
            sc_smi = ""
    return fp, sc_smi


def pairwise_chem_tensor(
    smiles_list: Sequence[str | None],
    primary_groups: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute `[4, K, K]` float32 pairwise bias `(same_formula, tanimoto, same_murcko, same_group)`
    plus `[K, K]` float64 Tanimoto matrix and Murcko scaffold strings (`< 1.0 ms/mol` for `K <= 50`)."""
    k = len(smiles_list)
    pair = np.zeros((4, k, k), dtype=np.float32)
    tan = np.zeros((k, k), dtype=np.float64)
    murckos: list[str] = [""] * k
    if k == 0:
        return pair, tan, murckos

    forms = [_cached_smiles_formula(s) if isinstance(s, str) and s else None for s in smiles_list]
    fps: list[object | None] = []
    for i, s in enumerate(smiles_list):
        if isinstance(s, str) and s:
            fp, sc = _cached_morgan_and_murcko(s)
        else:
            fp, sc = None, ""
        fps.append(fp)
        murckos[i] = sc

    # 1) Same formula + same Murcko + same primary group
    for i in range(k):
        fi = forms[i]
        mi = murckos[i]
        gi = primary_groups[i]
        for j in range(k):
            if i == j:
                pair[0, i, j] = 1.0
                pair[1, i, j] = 1.0
                pair[2, i, j] = 1.0
                pair[3, i, j] = 1.0
                tan[i, j] = 1.0
                continue
            if fi is not None and forms[j] == fi:
                pair[0, i, j] = 1.0
            if mi and murckos[j] == mi:
                pair[2, i, j] = 1.0
            if gi == primary_groups[j]:
                pair[3, i, j] = 1.0

    # 2) Fast bulk Morgan Tanimoto (upper triangle -> symmetric)
    valid_idx = [i for i, fp in enumerate(fps) if fp is not None]
    valid_fps = [fps[i] for i in valid_idx]
    nv = len(valid_idx)
    for a in range(nv):
        ia = valid_idx[a]
        if a + 1 < nv:
            sims = DataStructs.BulkTanimotoSimilarity(valid_fps[a], valid_fps[a + 1 :])
            for offset, sim in enumerate(sims, 1):
                ib = valid_idx[a + offset]
                tan[ia, ib] = sim
                tan[ib, ia] = sim
                pair[1, ia, ib] = float(sim)
                pair[1, ib, ia] = float(sim)

    return pair, tan, murckos


def compute_6_struct_features(
    tan: np.ndarray,
    murckos: Sequence[str],
    primary_groups: Sequence[str],
    spec_consensus: np.ndarray,
    fg2_z: np.ndarray,
    j_net_z: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute the locked 6 density-invariant structural-neighborhood features (`< 0.2 ms/mol`, zero cluster counts!)."""
    k = len(spec_consensus)
    nbr_w_tan = np.zeros(k, dtype=np.float64)
    tan_leader = np.zeros(k, dtype=np.float64)
    max_tan_other_grp = np.zeros(k, dtype=np.float64)
    same_murcko_lead = np.zeros(k, dtype=np.float64)
    cl_fg_margin = np.zeros(k, dtype=np.float64)
    cl_j_margin = np.zeros(k, dtype=np.float64)
    if k < 2:
        return {
            "nbr_spec_weighted_tan": nbr_w_tan,
            "tan_to_spec_leader": tan_leader,
            "max_tan_other_group": max_tan_other_grp,
            "same_murcko_spec_lead": same_murcko_lead,
            "cluster_local_fg_margin": cl_fg_margin,
            "cluster_local_judge_margin": cl_j_margin,
        }

    sc = np.where(np.isfinite(spec_consensus), spec_consensus, -10.0)
    # Sharp pure-spectral softmax weights (beta = 2.0) concentrating on top ~3-5 spectral winners
    s_shift = 2.0 * (sc - float(sc.max()))
    w_all = np.exp(np.clip(s_shift, -50.0, 0.0))

    order_sc = np.argsort(-sc, kind="mergesort")
    top1, top2 = int(order_sc[0]), int(order_sc[1])

    # Murcko scaffold groups
    by_murcko: dict[str, list[int]] = {}
    for i, m in enumerate(murckos):
        if m:
            by_murcko.setdefault(m, []).append(i)
    for idxs in by_murcko.values():
        if len(idxs) >= 2:
            pos = np.asarray(idxs, dtype=np.int64)
            v = spec_consensus[pos]
            fin = np.isfinite(v)
            if fin.any():
                mx = float(v[fin].max())
                same_murcko_lead[pos[fin]] = v[fin] - mx

    for i in range(k):
        # 1) Softmax-weighted Tanimoto to distinct non-self neighbors (T < 0.999)
        mask_other = np.ones(k, dtype=bool)
        mask_other[i] = False
        mask_other &= tan[i] < 0.999
        if mask_other.any():
            wi = w_all[mask_other]
            ws = float(wi.sum())
            if ws > 1e-12:
                nbr_w_tan[i] = float(np.dot(wi, tan[i, mask_other]) / ws)

        j_star = top2 if i == top1 else top1
        tan_leader[i] = float(tan[i, j_star])

        # 3) Max Tanimoto to any candidate from a DIFFERENT primary source group
        gi = primary_groups[i]
        diff_g = [j for j in range(k) if j != i and primary_groups[j] != gi]
        if diff_g:
            max_tan_other_grp[i] = float(np.max(tan[i, diff_g]))

        # 5 & 6) Cluster-local (T >= 0.60, non-self) FG & Judge margins
        nbrs = [j for j in range(k) if j != i and tan[i, j] >= 0.60]
        if nbrs:
            if np.isfinite(fg2_z[i]):
                n_fg = fg2_z[nbrs]
                fin_n = n_fg[np.isfinite(n_fg)]
                if len(fin_n):
                    cl_fg_margin[i] = float(fg2_z[i] - float(fin_n.max()))
            if np.isfinite(j_net_z[i]):
                n_j = j_net_z[nbrs]
                fin_n = n_j[np.isfinite(n_j)]
                if len(fin_n):
                    cl_j_margin[i] = float(j_net_z[i] - float(fin_n.max()))

    return {
        "nbr_spec_weighted_tan": nbr_w_tan,
        "tan_to_spec_leader": tan_leader,
        "max_tan_other_group": max_tan_other_grp,
        "same_murcko_spec_lead": same_murcko_lead,
        "cluster_local_fg_margin": cl_fg_margin,
        "cluster_local_judge_margin": cl_j_margin,
    }
