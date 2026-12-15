"""Rich natural-product fragment votes from independently fitted sparse peak and chemical readers."""

from pathlib import Path

import numpy as np
import torch

from src.chem.formula import formula_slots
from src.public_stack.fragment_intensities import BITS, standardized, structure_matrix
from src.public_stack.natural_roundtrip import NaturalRoundTrip, peak64_targets
from src.round_trip_encoder.peak_objective import FRAGMENT_BINS

BASE = ("expanded", "forward")
CHANNEL_FILES = {
    "global64": ("global.npz",),
    "natural64": ("natural.npz",),
    "fp": ("inverse.npz", "prior.npz"),
    "fp_specific": ("inverse.npz", "prior.npz"),
    "roundtrip": ("roundtrip.pt",),
    "empty_roundtrip": ("roundtrip.pt",),
}
WEIGHT_SHAPES = {
    "global.npz": (2, BITS + 1, 2 * FRAGMENT_BINS),
    "natural.npz": (2, BITS + 1, 2 * FRAGMENT_BINS),
    "inverse.npz": (2, 2 * FRAGMENT_BINS + 1, BITS),
    "prior.npz": (2, BITS),
}


def combined_score(smiles, values, names, coefficients):
    score = np.full(len(smiles), np.nan)
    for idx in formula_slots(smiles):
        valid = np.isfinite(values["expanded"][idx])
        part = idx[valid]
        if len(part) < 2:
            continue
        matrix = np.column_stack([np.nan_to_num(standardized(values[name][part])) for name in names])
        score[part] = matrix @ coefficients
    return score


def bit_agreement(smiles, bits, log_odds):
    """Set-bit evidence and an isomer-specific vote emphasizing bits carried by few rivals."""
    full = bits @ log_odds
    specific = np.zeros(len(smiles))
    for idx in formula_slots(smiles):
        local = bits[idx]
        freq = local.mean(axis=0)
        weight = np.log((len(idx) + 1) / (1 + local.sum(axis=0)))
        specific[idx] = (local - freq) @ (log_odds * weight)
    return full, specific


class NaturalChannels:
    def __init__(self, folder: Path, channels):
        self.names = set(channels)
        self.arrays = {}
        required = {f for k in self.names for f in CHANNEL_FILES.get(k, ())}
        for name in sorted(required - {"roundtrip.pt"}):
            with np.load(folder / name, allow_pickle=False) as a:
                weights = a["weights"]
            if weights.shape != WEIGHT_SHAPES[name] or not np.isfinite(weights).all():
                raise ValueError(f"Invalid natural-product reader weights in {name}")
            self.arrays[name] = weights
        self.network = None
        if "roundtrip.pt" in required:
            self.network = NaturalRoundTrip()
            self.network.load_state_dict(torch.load(folder / "roundtrip.pt", map_location="cpu", weights_only=True))
            self.network.eval()

    def scores(self, smiles, spectra, fingerprinter):
        out = {}
        n = len(smiles)
        obs = peak64_targets(spectra)
        valid = np.any(obs != 0, axis=(1, 2))
        obs = obs[valid]
        modes = np.array([s.adduct.endswith("+") for s in spectra], dtype=int)[valid]
        if n == 0 or not len(modes):
            return {k: np.full(n, np.nan) for k in self.names if k in CHANNEL_FILES}
        design = structure_matrix(fingerprinter, smiles)
        flat = obs.reshape(len(obs), -1)
        for name, file in [("global64", "global.npz"), ("natural64", "natural.npz")]:
            if name in self.names:
                terms = []
                for mode in np.unique(modes):
                    predicted = np.maximum(0, design @ self.arrays[file][mode]).reshape(n, 2, FRAGMENT_BINS)
                    predicted /= np.maximum(np.linalg.norm(predicted, axis=2, keepdims=True), 1e-12)
                    terms.append(predicted.reshape(n, -1) @ flat[modes == mode].T / 2)
                out[name] = np.concatenate(terms, axis=1).mean(axis=1)
        bits = design[:, :-1].toarray()
        if "inverse.npz" in self.arrays:
            logits = []

            def logit(v):
                v = np.clip(v, 0.01, 0.99)
                return np.log(v / (1 - v))

            for i, mode in enumerate(modes):
                w = self.arrays["inverse.npz"][mode]
                prob = flat[i] @ w[:-1] + w[-1]
                logits.append(logit(prob) - logit(self.arrays["prior.npz"][mode]))
            log_odds = np.mean(logits, axis=0)
            if "fp_specific" in self.names:
                out["fp"], out["fp_specific"] = bit_agreement(smiles, bits, log_odds)
            else:
                out["fp"] = bits @ log_odds
        if self.network is not None:
            query = np.column_stack([flat, modes == 0, modes == 1]).astype(np.float32)
            with torch.inference_mode():
                structs = self.network.structure_vector(torch.from_numpy(bits))
                z = self.network.spectrum_vector(torch.from_numpy(query)).mean(0)
                out["roundtrip"] = (structs @ z).numpy()
                if "empty_roundtrip" in self.names:
                    query[:, :-2] = 0
                    out["empty_roundtrip"] = (
                        structs @ self.network.spectrum_vector(torch.from_numpy(query)).mean(0)
                    ).numpy()
        return out
