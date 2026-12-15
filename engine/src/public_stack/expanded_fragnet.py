"""Candidate fragmentation features shared by the public fit and the natural-product serving profile."""

import numpy as np
from numba import njit

ION_CODES = [
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M-H2O+H]+",
    "[M+NH4]+",
    "[M-2H2O+H]+",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
    "[M+K]+",
]
EXTRA = [
    "zero_shift",
    "rare_zero_shift",
    "high_mass_zero_shift",
    "rare_high_mass",
    "intensity_fraction",
    "peak_count",
    "energy",
    "mode",
    "ion",
    "candidates",
]


@njit(cache=True)
def zero_shift(coff, inv, moff, mk, mc, peaks):
    hit = np.zeros((len(coff) - 1, peaks), dtype=np.uint8)
    for c in range(len(hit)):
        for j in range(coff[c], coff[c + 1]):
            u = inv[j]
            for edge in range(moff[u], moff[u + 1]):
                if mc[edge] == 1:
                    hit[c, mk[edge]] = 1
    return hit


def expanded_columns(f):
    return [*f.BNAMES, *["tight_" + name for name in f.BNAMES], *EXTRA]


def expanded_features(f, stage_a, record, pk, ions, smiles):
    if pk is None:
        return np.full((len(smiles), 1, len(expanded_columns(f))), np.nan, dtype=np.float32)
    recs = [record(s) for s in smiles]
    keep = [j for j, r in enumerate(recs) if r is not None]
    result = np.full((len(smiles), pk["S"], len(expanded_columns(f))), np.nan, dtype=np.float32)
    if not keep:
        return result
    pc = f.prep_cands([recs[i] for i in keep], pk)
    broad = f.agg_cands(stage_a, pc, pk)
    masses = np.unique(np.round(pc["cat"][0].astype(np.float64), 6))
    cls, idx, moff, mk, mc = f.match_frags(
        masses,
        pk["pk_mz"],
        pk["pk_w"],
        pk["pk_off"],
        pk["sp_del"],
        pk["sp_nd"],
        pk["lo"],
        pk["hi"],
        f.H_MASS,
        0.002,
        8.0,
    )
    tight_pc = dict(pc, cls=cls[pc["inv"]], pkix=idx[pc["inv"]], moff=moff, mk=mk, mc=mc)
    tight = f.agg_cands(stage_a, tight_pc, pk)
    support = zero_shift(pc["coff"], pc["inv"], moff, mk, mc, len(pk["pk_mz"]))
    rarity = 1 - support.mean(axis=0)
    for j in range(pk["S"]):
        start, end = pk["pk_off"][j : j + 2]
        w = pk["pk_w"][start:end]
        mw = pk["pk_mz"][start:end]
        obs = support[:, start:end]
        rare = rarity[start:end]
        high = mw >= 0.5 * (pk["hi"][j] + 2)
        common = [
            len(w),
            pk["ce"][j],
            pk["mode"][j],
            ION_CODES.index(ions[j]) if ions[j] in ION_CODES else len(ION_CODES),
            len(keep),
        ]
        extra = np.column_stack(
            [
                obs @ w / max(w.sum(), 1e-9),
                obs @ (w * rare) / max(w.sum(), 1e-9),
                obs @ (w * high) / max(w.sum(), 1e-9),
                obs @ (w * high * rare) / max(w.sum(), 1e-9),
                obs @ (w * w) / max((w * w).sum(), 1e-9),
                *[np.full(len(keep), v) for v in common],
            ]
        )
        result[keep, j] = np.column_stack([f.stageB_features(broad[:, j, :]), f.stageB_features(tight[:, j, :]), extra])
    return result
