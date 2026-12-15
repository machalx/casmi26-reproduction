"""Learned polarity-specific forward intensities and their within-formula fragment vote."""

import numpy as np
from scipy import sparse

BINS = 512
BITS = 1024


def spectrum_histogram(scan):
    mz = np.asarray(scan["ms2_mzs"], dtype=float)
    intensity = np.asarray(scan["ms2_normalized_intensities"], dtype=float)
    precursor = scan["precursor_mz"]
    valid = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0) & (mz >= 50) & (mz < precursor - 2)
    mz, intensity = mz[valid], intensity[valid]
    histograms = []
    for mass in (mz, precursor - mz):
        idx = np.floor(mass + 0.5).astype(int)
        keep = (idx > 0) & (idx < BINS)
        vector = np.sqrt(np.bincount(idx[keep], weights=intensity[keep], minlength=BINS))
        histograms.append(vector / max(np.linalg.norm(vector), 1e-12))
    return np.concatenate(histograms).astype(np.float32)


def structure_matrix(fingerprinter, smiles):
    rows = fingerprinter.on_bits(smiles)
    indices = [np.append(row if row is not None else [], BITS).astype(np.int32) for row in rows]
    offsets = np.cumsum([0, *map(len, indices)])
    cols = np.concatenate(indices)
    return sparse.csr_matrix((np.ones(len(cols), dtype=np.float32), cols, offsets), shape=(len(rows), BITS + 1))


def polarity(scan):
    return int(scan["adduct"].endswith("+"))


def forward_scores(weights, fingerprinter, smiles, scans):
    design = structure_matrix(fingerprinter, smiles)
    values = []
    for mode in {polarity(s) for s in scans}:
        observed = np.stack([spectrum_histogram(s) for s in scans if polarity(s) == mode])
        observed = observed[np.any(observed != 0, axis=1)]
        if len(observed):
            pred = np.maximum(0, design @ weights[mode]).reshape(len(smiles), 2, BINS)
            pred /= np.maximum(np.linalg.norm(pred, axis=2, keepdims=True), 1e-12)
            values.append(pred.reshape(len(smiles), -1) @ observed.T / 2)
    return np.concatenate(values, axis=1).mean(axis=1) if values else np.zeros(len(smiles))


def standardized(values):
    values = np.asarray(values, dtype=float)
    out = np.full(len(values), np.nan)
    finite = np.isfinite(values)
    if finite.any():
        kept = values[finite]
        sd = kept.std()
        out[finite] = (kept - kept.mean()) / sd if sd > 1e-12 else 0
    return out


def combined(head, forward, groups):
    score = np.full(len(head), np.nan)
    for idx in groups:
        score[idx] = (standardized(head[idx]) + standardized(forward[idx])) / 2
    return score
