
from collections.abc import Callable, Sequence

import numpy as np
import torch
from pydantic import ConfigDict
from torch.nn import functional

from src.common.datamodels import FrozenModel
from src.fingerprint.datamodels import FingerprintNetworkConfig


ROOT_SCALE = 255.0


class SyntheticPairs(FrozenModel):
    """Structures' generated spectra and fingerprint bits, one row a structure: the kept ions' m/z of each grid
    adduct (`mzs`, structures by adducts by ions, 0 after the last), their stored roots under each energy setting
    (`roots`, uint8, structures by adducts by ions by settings), the precursor m/z under each adduct
    (`precursor_mzs`), and the set bits (`bit_indices` from `bit_starts[s]` to `bit_starts[s + 1]`). `adducts` are
    the grid's, `condition_weights` (adducts by settings) the chance each condition is drawn with."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    keys: np.ndarray
    mzs: np.ndarray
    roots: np.ndarray
    precursor_mzs: np.ndarray
    bit_starts: np.ndarray
    bit_indices: np.ndarray
    adducts: tuple[str, ...]
    condition_weights: np.ndarray
    content_hash: str = ""

    def __len__(self) -> int:
        return len(self.keys)


class DrawnSynthetic(FrozenModel):
    """Synthetic examples as the network reads them: peaks padded to the network's peaks, precursor, adduct code,
    and the true bits as floats."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mzs: torch.Tensor
    intensities: torch.Tensor
    precursor_mzs: torch.Tensor
    adduct_codes: torch.Tensor
    bits: torch.Tensor


def left_out_structures(
    keys: Sequence[str],
    skeletons: Sequence[str],
    smiles: Sequence[str],
    forbidden_keys: set[str],
    forbidden_skeletons: set[str],
    forbidden_connectivity: set[str],
    connectivity_keys: Callable[[list[str]], list[str | None]],
) -> tuple[np.ndarray, np.ndarray]:
    by_key = np.array([key in forbidden_keys for key in keys], dtype=bool)
    candidates = np.flatnonzero(~by_key & np.array([skeleton in forbidden_skeletons for skeleton in skeletons]))
    by_connectivity = np.zeros(len(keys), dtype=bool)
    if len(candidates):
        found = connectivity_keys([smiles[place] for place in candidates])
        by_connectivity[candidates] = [key is not None and key in forbidden_connectivity for key in found]
    return by_key, by_connectivity


def dense_pairs(
    keys: np.ndarray,
    exact_masses: np.ndarray,
    ion_mzs: Sequence[np.ndarray],
    ion_roots: Sequence[np.ndarray],
    ion_offsets: Sequence[np.ndarray],
    bits: np.ndarray,
    bit_offsets: np.ndarray,
    precursor_shifts: Sequence[float],
    kept_ions: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Records given as flat columns (for each adduct, every row's ions end to end with `ion_offsets[a]` where each
    row's start, their roots [ions, settings]; the set bits likewise) as the dense arrays of `SyntheticPairs`: mzs,
    roots, precursor m/z (exact mass plus each adduct's `precursor_shifts`, for singly charged ions), bit starts and
    bit indices. A row of more than `kept_ions` ions under an adduct is refused."""
    rows, adducts = len(keys), len(ion_mzs)
    settings = ion_roots[0].shape[1] if len(ion_roots) and ion_roots[0].ndim == 2 else 0
    mzs = np.zeros((rows, adducts, kept_ions), dtype=np.float32)
    roots = np.zeros((rows, adducts, kept_ions, settings), dtype=np.uint8)
    for adduct in range(adducts):
        offsets = np.asarray(ion_offsets[adduct], dtype=np.int64)
        counts = np.diff(offsets)
        if counts.size and counts.max() > kept_ions:
            raise ValueError(f"a record holds {counts.max()} ions under adduct {adduct}, over {kept_ions}")
        owners = np.repeat(np.arange(rows), counts)
        places = np.arange(offsets[-1]) - offsets[:-1][owners] if offsets[-1] else np.zeros(0, dtype=np.int64)
        mzs[owners, adduct, places] = ion_mzs[adduct]
        roots[owners, adduct, places] = ion_roots[adduct]
    precursors = (np.asarray(exact_masses, dtype=np.float64)[:, None] + np.asarray(precursor_shifts)[None, :]).astype(
        np.float32
    )
    return mzs, roots, precursors, np.asarray(bit_offsets, dtype=np.int64), np.asarray(bits, dtype=np.int16)


def generated_peaks(
    mzs: torch.Tensor, roots: torch.Tensor, precursor_mzs: torch.Tensor, precursor_margin: float, max_peaks: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generated spectra (ions' m/z and stored roots, one row a spectrum) as the network reads a measured spectrum
    cleaned by `SpectrumPreprocessor`: an ion of share 0 or above the precursor plus `precursor_margin` dropped, the
    roots scaled to a unit length, m/z and intensity 0 for a dropped ion, padded to `max_peaks`.

    Example: roots (255, 0, 128) at m/z (100, 150, 200) under a precursor of 300 become intensities (0.894, 0, 0.449)
    and m/z (100, 0, 200)."""
    intensities = roots.float() / ROOT_SCALE
    kept = (intensities > 0) & (mzs <= precursor_mzs[:, None] + precursor_margin)
    intensities = intensities * kept
    norms = intensities.square().sum(dim=1, keepdim=True).sqrt()
    intensities = torch.where(norms > 0, intensities / norms.clamp_min(1e-12), intensities)
    mzs = torch.where(kept, mzs.float(), torch.zeros_like(intensities))
    padding = max_peaks - mzs.shape[1]
    if padding < 0:
        raise ValueError(f"{mzs.shape[1]} ions a spectrum, over the network's {max_peaks} peaks")
    return functional.pad(mzs, (0, padding)), functional.pad(intensities, (0, padding))


class SyntheticExamples:

    def __init__(self, pairs: SyntheticPairs, network_config: FingerprintNetworkConfig, device: torch.device):
        codes = {adduct: code for code, adduct in enumerate(network_config.adducts)}
        unknown = [adduct for adduct in pairs.adducts if adduct not in codes]
        if unknown:
            raise ValueError(f"the synthetic pairs' adducts {unknown} are not the network's")
        weights = np.asarray(pairs.condition_weights, dtype=np.float64)
        if weights.shape != pairs.roots.shape[1:2] + pairs.roots.shape[3:4] or weights.sum() <= 0:
            raise ValueError("the synthetic pairs' condition weights are one a grid adduct and energy setting")
        self.device = device
        self.fingerprint_size = network_config.fingerprint_size
        self.max_peaks = network_config.preprocessing.max_peaks
        self.precursor_margin = network_config.preprocessing.precursor_margin
        self.settings = pairs.roots.shape[3]
        self.adduct_codes = torch.as_tensor([codes[adduct] for adduct in pairs.adducts], device=device)
        self.weights = torch.as_tensor(weights.reshape(-1) / weights.sum(), dtype=torch.float32, device=device)
        self.mzs = torch.as_tensor(pairs.mzs, device=device)
        self.roots = torch.as_tensor(pairs.roots, device=device)
        self.precursor_mzs = torch.as_tensor(pairs.precursor_mzs, device=device)
        self.bit_starts = torch.as_tensor(pairs.bit_starts, device=device)
        self.bit_indices = torch.as_tensor(pairs.bit_indices, device=device)
        self.count = len(pairs)

    def draw(self, count: int, generator: torch.Generator) -> DrawnSynthetic:
        """`count` examples: each a structure drawn evenly and a condition drawn by the weights."""
        structures = torch.randint(self.count, (count,), device=self.device, generator=generator)
        conditions = torch.multinomial(self.weights, count, replacement=True, generator=generator)
        adducts, settings = conditions // self.settings, conditions % self.settings
        roots = self.roots[structures, adducts]
        roots = roots.gather(2, settings[:, None, None].expand(-1, roots.shape[1], 1)).squeeze(2)
        precursors = self.precursor_mzs[structures, adducts]
        mzs, intensities = generated_peaks(
            self.mzs[structures, adducts], roots, precursors, self.precursor_margin, self.max_peaks
        )
        return DrawnSynthetic(
            mzs=mzs,
            intensities=intensities,
            precursor_mzs=precursors,
            adduct_codes=self.adduct_codes[adducts],
            bits=self.bits(structures),
        )

    def bits(self, structures: torch.Tensor) -> torch.Tensor:
        """The true bits of `structures` as floats, one row each."""
        starts = self.bit_starts[structures]
        counts = self.bit_starts[structures + 1] - starts
        rows = torch.repeat_interleave(torch.arange(len(structures), device=self.device), counts)
        before = torch.cumsum(counts, dim=0) - counts
        positions = torch.arange(len(rows), device=self.device) + torch.repeat_interleave(starts - before, counts)
        found = torch.zeros(len(structures), self.fingerprint_size, device=self.device)
        found[rows, self.bit_indices[positions].long()] = 1.0
        return found


def joined_inputs(inputs: tuple, drawn: DrawnSynthetic) -> tuple:
    """A step's measured inputs (the trainer's tuple: peaks, intensities, precursor, adduct, then the formula, its
    shown flags, the names and the conditions, which a network trained with synthetic pairs reads none of) with the
    synthetic examples after them."""
    mzs, intensities, precursors, adducts, *rest = inputs
    if any(part is not None for part in rest):
        raise ValueError("synthetic pairs are drawn for a network that reads no formula, name or condition")
    return (
        torch.cat([mzs, drawn.mzs.to(mzs.dtype)]),
        torch.cat([intensities, drawn.intensities.to(intensities.dtype)]),
        torch.cat([precursors, drawn.precursor_mzs.to(precursors.dtype)]),
        torch.cat([adducts, drawn.adduct_codes.to(adducts.dtype)]),
        *rest,
    )
