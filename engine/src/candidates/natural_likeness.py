
from collections.abc import Sequence

import numpy as np

from src.chem.fingerprint import StructureFingerprinter
from src.spectra.datamodels import Spectrum
from src.towers.base import BaseStructureScorer


def likeness_weights(natural_bits: np.ndarray, other_bits: np.ndarray) -> tuple[np.ndarray, float]:
    """Each bit's weight and the constant, from the two lists' fingerprint bits (one row a structure)."""
    natural_bits, other_bits = np.asarray(natural_bits), np.asarray(other_bits)
    if not len(natural_bits) or not len(other_bits):
        raise ValueError("the likeness needs structures of both kinds")
    natural_share = (natural_bits.sum(axis=0, dtype=np.float64) + 1.0) / (len(natural_bits) + 2.0)
    other_share = (other_bits.sum(axis=0, dtype=np.float64) + 1.0) / (len(other_bits) + 2.0)
    present = np.log(natural_share / other_share)
    missing = np.log((1.0 - natural_share) / (1.0 - other_share))
    return (present - missing).astype(np.float32), float(missing.sum())


class NaturalLikeness:
    """The likeness of structures, from the fitted weights of their fingerprint's bits."""

    def __init__(self, structure_fingerprinter: StructureFingerprinter, weights: np.ndarray, bias: float):
        if len(weights) != structure_fingerprinter.size:
            raise ValueError(
                f"the likeness has {len(weights)} weights and the fingerprint {structure_fingerprinter.size} bits"
            )
        self.structure_fingerprinter = structure_fingerprinter
        # One more place, of weight 0, for the padding of `StructureFingerprinter.set_bits`.
        self._weights = np.append(np.asarray(weights, dtype=np.float32), np.float32(0.0))
        self.bias = float(bias)

    def of(self, structures: Sequence[str]) -> np.ndarray:
        """The likeness of each of `structures` (SMILES): higher looks more like a natural product. A structure
        RDKit can't read has no bits and gets the constant alone."""
        if not len(structures):
            return np.zeros(0, dtype=np.float32)
        set_bits = self.structure_fingerprinter.set_bits(structures)
        return self._weights[set_bits].sum(axis=1) + np.float32(self.bias)


class NaturalLikenessScorer(BaseStructureScorer):
    """The likeness as a structure scorer: the same number whatever the spectra."""

    def __init__(self, natural_likeness: NaturalLikeness):
        self.natural_likeness = natural_likeness

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        return self.natural_likeness.of(structures).astype(np.float64)
