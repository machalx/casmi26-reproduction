"""Match measured peaks to atom sets and find the heaviest strictly nested sequence."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from rdkit import Chem, rdBase

from src.chem.adduct import HYDROGEN
from src.chem.structure_fragments import two_bond_piece_masses
from src.forward.datamodels import FragmentAlignmentPieces, PeakTargets


@lru_cache(maxsize=256)
def candidate_pieces(smiles: str) -> FragmentAlignmentPieces | None:
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None
    masks, costs, masses = two_bond_piece_masses(molecule)
    order = np.argsort(masses, kind="stable")
    masks = [masks[i] for i in order]
    strata = defaultdict(list)
    for i, mask in enumerate(masks):
        strata[int(costs[order[i]]), (mask.bit_count() - 1) // 5].append(i)
    rng = np.random.default_rng(20261203)
    shuffled = masks.copy()
    for indices in strata.values():
        for i, j in zip(indices, rng.permutation(indices), strict=True):
            shuffled[i] = masks[j]
    return FragmentAlignmentPieces(
        masses=masses[order], membership=masks, shuffled=shuffled, whole_mask=(1 << molecule.GetNumAtoms()) - 1
    )


def scan_targets(mzs, intensities, precursor, charge_carriers: tuple[float, ...]) -> PeakTargets:
    mzs, intensities = np.asarray(mzs, dtype=float), np.asarray(intensities, dtype=float)
    keep = np.isfinite(mzs) & np.isfinite(intensities) & (intensities > 0) & (mzs > 0) & (mzs < precursor - 2)
    mzs, inverse = np.unique(mzs[keep], return_inverse=True)
    heights = np.bincount(inverse, weights=intensities[keep], minlength=len(mzs))
    brightest = np.sort(np.argsort(-heights, kind="stable")[:48])
    weights = np.sqrt(heights[brightest])
    offsets = [c + h * HYDROGEN for c in charge_carriers for h in range(-2, 3)]
    return PeakTargets(
        neutrals=mzs[brightest, None] - np.array(offsets), weights=weights / weights.sum() if len(weights) else weights
    )


def best_chain(matches: list[tuple[float, set[int]]], membership: list[int]) -> float:
    """Maximum distinct peak weight along strict subsets. Alternatives for one peak update together."""
    best = {}
    for weight, alternatives in matches:
        updates = {}
        for fragment in alternatives:
            mask = membership[fragment]
            previous = max(
                (value for other, value in best.items() if mask != other and mask & other == other), default=0
            )
            updates[mask] = previous + weight
        for mask, value in updates.items():
            best[mask] = max(value, best.get(mask, 0.0))
    return max(best.values(), default=0.0)


def scan_alignment(pieces: FragmentAlignmentPieces, peaks: PeakTargets, tolerance: float) -> tuple[float, float, float]:
    low = np.searchsorted(pieces.masses, peaks.neutrals - tolerance)
    high = np.searchsorted(pieces.masses, peaks.neutrals + tolerance, side="right")
    by_peak = defaultdict(set)
    for peak, offset in zip(*np.nonzero(high > low), strict=True):
        by_peak[peak].update(range(low[peak, offset], high[peak, offset]))
    matches = [(peaks.weights[i], ids) for i, ids in by_peak.items()]
    return (
        sum(weight for weight, _ in matches),
        best_chain(matches, pieces.membership),
        best_chain(matches, pieces.shuffled),
    )
