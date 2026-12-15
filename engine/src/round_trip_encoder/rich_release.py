"""Serving representation of the all-data RTE500 correction, beside the native one-bond score."""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from src.common.content_hash import file_sha256
from src.round_trip_encoder.rich_query import RichQueryNetwork, aligned_sparse64

RICH_FINGERPRINT = "s0-rounded-enveda-wide-polarity"
RICH_RELEASE_FILES = ("release.json", "peak-head.pt", "scorer.npz")


def rich_release_directory(data: Path, name: str) -> Path:
    return data / "models/rte_fingerprint" / name


class RichRelease:
    def __init__(self, path: Path, device: torch.device):
        self.path = path
        self.manifest = json.loads((path / "release.json").read_text())
        if self.manifest["trained_on_everything"] is not True:
            raise ValueError("expected an explicitly marked all-data serving release")
        for name in RICH_RELEASE_FILES[1:]:
            if file_sha256(path / name) != self.manifest["files"][name]:
                raise ValueError(f"{name}: rich release asset differs")
        self.device = device
        self.adducts = {a: i for i, a in enumerate(self.manifest["adducts"])}
        self.peak = RichQueryNetwork(len(self.adducts)).to(device)
        self.peak.load_state_dict(torch.load(path / "peak-head.pt", map_location=device, weights_only=True))
        self.peak.eval()
        with np.load(path / "scorer.npz") as a:
            self.bounds = a["bounds"].astype(int)
            self.weights = a["joint"]
            self.scale = a["scale"]
            self.prototype = {k[7:]: a[k] for k in a.files if k.startswith("center_")}
            self.beta = a["prototype_weights"]

    @torch.inference_mode()
    def peak_delta(self, z, pairs, precursor, adducts):
        v = torch.as_tensor(z, dtype=torch.float32, device=self.device)
        fp = torch.zeros((len(z), 128), device=self.device)
        h = torch.from_numpy(aligned_sparse64(pairs, precursor)).to(self.device)
        code = torch.tensor([self.adducts[a] for a in adducts], device=self.device)
        return (self.peak(v, fp, h, code) - v).cpu().numpy()

    def score_offsets(self, z, packed, fp_contrast, peak_delta):
        """One learned offset per structure. Each measured argument is the mean over the query's scans."""
        z = np.asarray(z, dtype=np.float32)
        fp = np.asarray(fp_contrast, dtype=np.float32)
        delta = np.asarray(peak_delta, dtype=np.float32)
        width = self.bounds[-1]
        if (
            z.ndim != 2
            or z.shape[1] != 256
            or packed.shape != (len(z), (width + 7) // 8)
            or fp.shape != (width,)
            or delta.shape != (256,)
        ):
            raise ValueError("misaligned query or structural axes")
        measured = self.weights[-len(self.scale) :] / self.scale
        v = self.weights[width : width + 256] + delta * (measured[-1] / 0.05)
        result = z @ v
        for start in range(0, len(z), 512):
            sl = slice(start, start + 512)
            bits = np.unpackbits(packed[sl], axis=1, count=int(width))
            for j, (lo, hi) in enumerate(pairwise(self.bounds)):
                block = bits[:, lo:hi].astype(np.float32)
                norm = np.sqrt(np.maximum(block.sum(axis=1), 1))
                direction = self.weights[lo:hi] + fp[lo:hi] * measured[j]
                result[sl] += (block @ direction) / norm
        for weight, c in zip(self.beta, self.prototype.values(), strict=True):
            result += weight * np.max(z @ c.T, axis=1)
        return result


def alternating(native, alternative, keys, count):
    """Select the first as-yet-unseen deposited structure from each ranking in turn."""
    streams = iter(native), iter(alternative)
    order = []
    seen = set()
    for seat in range(min(count, len(keys))):
        for i in streams[seat % 2]:
            if keys[i] not in seen:
                order.append(i)
                seen.add(keys[i])
                break
        else:
            break
    return np.asarray(order, dtype=np.int64)
