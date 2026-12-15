"""Generate product-ion spectra from a candidate graph and its ion form using a measured-fit vocabulary."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import linalg, sparse

from src.chem.fingerprint import StructureFingerprinter
from src.forward.adduct_edit_support import precursor, witness

BITS = 1024
BIN_SCALE = 100
MIN_STRUCTURES = 3
MAX_TOKENS = 512
MAX_PEAKS = 32
RIDGE = 10.0
MARGIN = 1.6
ARMS = ("product", "loss", "witness", "prior")
FIT_COLUMNS = ["smiles", "scorer_key", "adduct", "mzs", "intensities"]


def _bins(mass):
    return np.rint(mass * BIN_SCALE).astype(np.int64)


def _valid(mzs, parent):
    return (mzs > 0) & (mzs < parent - MARGIN) & np.isfinite(mzs)


def _arm(arm):
    name = str(arm).lower()
    if name not in ARMS:
        raise ValueError(f"Unknown spectrum arm {arm!r}, expected one of {ARMS}")
    return name


class IonVocabulary(NamedTuple):
    product: np.ndarray
    loss: np.ndarray

    def support(self, smiles, adduct, arm):
        """Every admissible centroid before predicting intensities, applying witnesses or limiting peak count."""
        parent = precursor(smiles, adduct)
        mass = self.product if _arm(arm) == "product" else np.concatenate((self.product, parent - self.loss))
        return np.unique(mass[_valid(mass, parent)])


def _training_groups(frame):
    rows = frame[FIT_COLUMNS]
    if rows[["scorer_key", "adduct", "smiles"]].isna().any().any():
        raise ValueError("Missing identity, ion or structure in the fit roster")
    if rows.duplicated(["scorer_key", "adduct"]).any():
        raise ValueError("The fit roster must have one row per scorer key and adduct")
    for adduct, group in rows.groupby("adduct", sort=True):
        yield adduct, group.sort_values("scorer_key", kind="stable")


def _peaks(row):
    parent = precursor(row.smiles, row.adduct)
    mzs = np.asarray(row.mzs, dtype=np.float64)
    intensity = np.asarray(row.intensities, dtype=np.float64)
    if mzs.ndim != 1 or mzs.shape != intensity.shape:
        raise ValueError("Unaligned fit m/z and intensity arrays")
    keep = _valid(mzs, parent) & np.isfinite(intensity) & (intensity > 0)
    return mzs[keep], intensity[keep], parent


def _accumulate(stats, mzs):
    # Repeated positions within one structure count once in both prevalence and the fit centroid.
    bins, index, repeats = np.unique(_bins(mzs), return_inverse=True, return_counts=True)
    means = np.bincount(index, weights=mzs) / repeats
    for b, m in zip(bins, means, strict=True):
        count, total = stats.get(b, (0, 0.0))
        stats[b] = (count + 1, total + m)


def _centroids(stats):
    eligible = (b for b, (n, _) in stats.items() if n >= MIN_STRUCTURES)
    top = sorted(eligible, key=lambda b: (-stats[b][0], b))[:MAX_TOKENS]
    return np.array([stats[b][1] / stats[b][0] for b in sorted(top)], dtype=np.float64)


def build_vocabulary(frame: pd.DataFrame) -> dict[str, IonVocabulary]:
    """Fit the mass dictionary independently of the intensity regression, for the support ceiling."""
    by_adduct = {}
    for adduct, group in _training_groups(frame):
        products, losses = {}, {}
        for row in group.itertuples(index=False):
            mzs, _, parent = _peaks(row)
            if len(mzs):
                _accumulate(products, mzs)
                _accumulate(losses, parent - mzs)
        by_adduct[adduct] = IonVocabulary(_centroids(products), _centroids(losses))
    return by_adduct


def _root_targets(bins, mzs, intensity):
    # Assign by the same 0.01 Da bins that defined the dictionary. Off-vocabulary intensity remains missing.
    codes = _bins(mzs)
    idx = np.searchsorted(bins, codes)
    eligible = idx < len(bins)
    idx, codes = idx[eligible], codes[eligible]
    same = bins[idx] == codes
    total = np.bincount(idx[same], weights=intensity[eligible][same], minlength=len(bins))
    return np.sqrt(total)


def _fit_ion(group, vocab, fingerprinter):
    product, loss = _bins(vocab.product), _bins(vocab.loss)
    cols = len(product) + len(loss)
    gram = np.zeros((BITS + 1, BITS + 1), dtype=np.float64)
    rhs = np.zeros((BITS + 1, cols), dtype=np.float64)
    if cols == 0:
        return rhs.astype(np.float32), np.zeros(BITS, dtype=np.float64)
    for start in range(0, len(group), 256):
        block = group.iloc[start : start + 256]
        target = np.zeros((len(block), cols), dtype=np.float64)
        usable = np.zeros(len(block), dtype=bool)
        for i, row in enumerate(block.itertuples(index=False)):
            mzs, intensity, parent = _peaks(row)
            if not len(mzs):
                continue
            usable[i] = True
            intensity /= intensity.sum()
            target[i, : len(product)] = _root_targets(product, mzs, intensity)
            target[i, len(product) :] = _root_targets(loss, parent - mzs, intensity)
        if usable.any():
            bits = fingerprinter.bits(block.smiles[usable].tolist())
            design = sparse.csr_matrix(np.column_stack((bits, np.ones(len(bits), dtype=bool))), dtype=np.float64)
            gram += (design.T @ design).toarray()
            rhs += design.T @ target[usable]
    mean_bits = gram[-1, :BITS] / gram[-1, -1]
    # The final design column is the free ion-specific intercept.
    gram.flat[:: len(gram) + 1] += RIDGE
    gram[-1, -1] -= RIDGE
    coef = linalg.solve(gram, rhs, assume_a="pos", overwrite_a=True, overwrite_b=True)
    return coef.astype(np.float32), mean_bits


def fit_model(frame: pd.DataFrame):
    vocabulary = build_vocabulary(frame)
    fingerprinter = StructureFingerprinter(size=BITS, cache_size=2048)
    weights, mean_bits = {}, {}
    for ion, group in _training_groups(frame):
        weights[ion], mean_bits[ion] = _fit_ion(group, vocabulary[ion], fingerprinter)
    return AdductMotifSpectrum(vocabulary, weights, mean_bits)


def _route(mzs, roots, parent):
    valid = _valid(mzs, parent) & (roots > 0) & np.isfinite(roots)
    mzs = mzs[valid]
    shares = np.square(roots[valid].astype(np.float64))
    if len(shares):
        shares /= shares.sum()
    return mzs, shares


def _merge(mzs, shares):
    bins, idx = np.unique(_bins(mzs), return_inverse=True)
    mass = np.bincount(idx, weights=mzs * shares, minlength=len(bins))
    total = np.bincount(idx, weights=shares, minlength=len(bins))
    return mass / total, total


def _tallest(mzs, shares):
    order = np.lexsort((mzs, -shares))[:MAX_PEAKS]
    chosen = order[np.argsort(mzs[order])]
    kept = shares[chosen]
    return mzs[chosen], kept / kept.sum() if len(kept) else kept


class AdductMotifSpectrum:
    def __init__(self, vocabulary, weights, mean_bits):
        self.vocabulary = vocabulary
        self.weights = weights
        self.mean_bits = mean_bits
        self.prior_roots = {ion: mean_bits[ion] @ w[:-1] + w[-1] for ion, w in weights.items()}
        self.fingerprinter = StructureFingerprinter(size=BITS, cache_size=4096)

    def support(self, smiles, adduct, arm):
        if adduct not in self.vocabulary:
            return np.empty(0)
        return self.vocabulary[adduct].support(smiles, adduct, arm)

    def predict(self, smiles, adduct, arm):
        """Sorted product m/z and unit-sum linear intensities for the candidate and adduct. Empty means abstain."""
        arm = _arm(arm)
        if adduct not in self.vocabulary:
            return np.empty(0), np.empty(0)
        parent = precursor(smiles, adduct)
        if not np.isfinite(parent):
            return np.empty(0), np.empty(0)
        vocab = self.vocabulary[adduct]
        weights = self.weights[adduct]
        bits = self.fingerprinter.on_bits([smiles])[0]
        if bits is None or not weights.shape[1]:
            return np.empty(0), np.empty(0)
        if arm == "prior":
            roots = self.prior_roots[adduct]
        else:
            roots = weights[-1] + np.sum(weights[bits], axis=0, dtype=np.float64)
        mzs, shares = _route(vocab.product, roots[: len(vocab.product)], parent)
        if arm != "product":
            losses, loss_shares = _route(parent - vocab.loss, roots[len(vocab.product) :], parent)
            mzs, shares = _merge(np.concatenate((mzs, losses)), np.concatenate((shares, loss_shares)))
        if arm == "witness" and len(mzs):
            shares *= np.where(witness(smiles, adduct, mzs), 3.0, 1.0)
        return _tallest(mzs, shares)

    def save(self, path: Path):
        ions = sorted(self.vocabulary)
        arrays = {"ions": np.asarray(ions, dtype=str), "version": np.array(1)}
        for i, ion in enumerate(ions):
            arrays[f"product_{i}"], arrays[f"loss_{i}"] = self.vocabulary[ion]
            arrays[f"weights_{i}"] = self.weights[ion]
            arrays[f"mean_bits_{i}"] = self.mean_bits[ion]
        path = Path(path)
        partial = path.with_name(path.name + ".partial")
        with partial.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        partial.replace(path)

    @classmethod
    def load(cls, path: Path):
        vocabulary, weights, mean_bits = {}, {}, {}
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != 1:
                raise ValueError("Unsupported adduct spectrum artifact version")
            for i, ion in enumerate(data["ions"].tolist()):
                product, loss = data[f"product_{i}"], data[f"loss_{i}"]
                coef = data[f"weights_{i}"]
                if coef.shape != (BITS + 1, len(product) + len(loss)) or not np.isfinite(coef).all():
                    raise ValueError(f"Invalid coefficient matrix for {ion}")
                for centers in (product, loss):
                    if centers.ndim != 1 or not np.isfinite(centers).all() or np.any(np.diff(centers) <= 0):
                        raise ValueError(f"Invalid mass vocabulary for {ion}")
                mean = data[f"mean_bits_{i}"]
                if mean.shape != (BITS,) or not np.isfinite(mean).all() or np.any((mean < 0) | (mean > 1)):
                    raise ValueError(f"Invalid mean fingerprint for {ion}")
                vocabulary[ion], weights[ion], mean_bits[ion] = IonVocabulary(product, loss), coef, mean
        return cls(vocabulary, weights, mean_bits)
