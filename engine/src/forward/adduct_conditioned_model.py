"""Generate accurate-mass product spectra from Morgan features, ion form and optional scalar collision energy."""

from pathlib import Path

import numpy as np

from src.chem.adduct_notation import canonical_adduct
from src.chem.fingerprint import StructureFingerprinter
from src.forward.adduct_edit_support import precursor
from src.forward.adduct_motif_spectrum import BITS, IonVocabulary, _merge, _route, _tallest

ARMS = ("nonlinear", "energy", "isomer")
HIDDEN = 96
SEED = 260617


def energy_features(energy):
    """Known-eV indicator and clipped scalar. Callers pass NaN for stepped, unsupported-unit or missing energies."""
    ev = np.asarray(energy, dtype=float)
    known = np.isfinite(ev) & (ev >= 0)
    scaled = (np.clip(np.where(known, ev, 35.0), 10.0, 60.0) - 35.0) / 25.0
    return np.stack((known, scaled), axis=-1).astype(np.float32)


class AdductConditionedSpectrum:
    def __init__(self, arm, vocabulary, linear, trunk, trunk_bias, heads, bias):
        if arm not in ARMS:
            raise ValueError(f"Unknown adduct spectrum fit {arm!r}")
        self.arm = arm
        self.vocabulary = vocabulary
        self.linear = linear
        self.trunk = trunk
        self.trunk_bias = trunk_bias
        self.heads = heads
        self.bias = bias
        self.fingerprinter = StructureFingerprinter(size=BITS, cache_size=4096)

    @classmethod
    def initialize(cls, baseline, arm):
        rng = np.random.default_rng(SEED)
        trunk = rng.normal(0.0, np.sqrt(2.0 / BITS), size=(BITS + 2, HIDDEN)).astype(np.float32)
        heads = {ion: np.zeros((HIDDEN, w.shape[1]), dtype=np.float32) for ion, w in baseline.weights.items()}
        bias = {ion: np.zeros(w.shape[1], dtype=np.float32) for ion, w in baseline.weights.items()}
        return cls(arm, baseline.vocabulary, baseline.weights, trunk, np.zeros(HIDDEN, dtype=np.float32), heads, bias)

    def predict(self, smiles, adduct, energy_ev=None):
        """Return ascending product m/z and normalized linear intensity. Missing predictions give two empty arrays."""
        ion = canonical_adduct(adduct)
        if ion not in self.vocabulary:
            return np.empty(0), np.empty(0)
        parent = precursor(smiles, ion)
        if not np.isfinite(parent):
            return np.empty(0), np.empty(0)
        bits = self.fingerprinter.on_bits([smiles])[0]
        if bits is None:
            return np.empty(0), np.empty(0)
        hidden = self.trunk[bits].sum(axis=0) + self.trunk_bias
        if self.arm != "nonlinear":
            hidden += energy_features(energy_ev) @ self.trunk[-2:]
        hidden = np.maximum(0.0, hidden)
        # One vector at a time: einsum avoids starting a BLAS thread pool for a small head on Kaggle.
        residual = np.einsum("i,ij->j", hidden, self.heads[ion]) + self.bias[ion]
        roots = self.linear[ion][bits].sum(axis=0, dtype=np.float64) + self.linear[ion][-1] + residual
        product, loss = self.vocabulary[ion]
        mz, shares = _route(product, roots[: len(product)], parent)
        moved, loss_shares = _route(parent - loss, roots[len(product) :], parent)
        return _tallest(*_merge(np.r_[mz, moved], np.r_[shares, loss_shares]))

    def save(self, path):
        path = Path(path)
        ions = sorted(self.vocabulary)
        arrays = {
            "version": 1,
            "arm": self.arm,
            "ions": np.asarray(ions, dtype=str),
            "trunk": self.trunk,
            "trunk_bias": self.trunk_bias,
        }
        for i, ion in enumerate(ions):
            arrays[f"product_{i}"], arrays[f"loss_{i}"] = self.vocabulary[ion]
            arrays[f"linear_{i}"] = self.linear[ion]
            arrays[f"head_{i}"], arrays[f"bias_{i}"] = self.heads[ion], self.bias[ion]
        partial = path.with_name(path.name + ".partial")
        with partial.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        partial.replace(path)

    @classmethod
    def load(cls, path):
        vocabulary, linear, heads, bias = {}, {}, {}, {}
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != 1:
                raise ValueError("Unsupported conditioned spectrum version")
            trunk, trunk_bias = data["trunk"], data["trunk_bias"]
            _check(trunk, (BITS + 2, HIDDEN))
            _check(trunk_bias, (HIDDEN,))
            for i, ion in enumerate(data["ions"].tolist()):
                product, loss = data[f"product_{i}"], data[f"loss_{i}"]
                for centers in (product, loss):
                    _check(centers, (len(centers),))
                    if np.any(np.diff(centers) <= 0):
                        raise ValueError("Unsorted mass dictionary")
                vocabulary[ion] = IonVocabulary(product, loss)
                cols = len(product) + len(loss)
                linear[ion], heads[ion], bias[ion] = data[f"linear_{i}"], data[f"head_{i}"], data[f"bias_{i}"]
                _check(linear[ion], (BITS + 1, cols))
                _check(heads[ion], (HIDDEN, cols))
                _check(bias[ion], (cols,))
            return cls(str(data["arm"].item()), vocabulary, linear, trunk, trunk_bias, heads, bias)


def _check(array, shape):
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid conditioned generator parameter, expected shape {shape}")
