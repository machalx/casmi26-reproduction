
import multiprocessing
from collections.abc import Sequence

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Descriptors import ExactMolWt

from src.chem.formula import FORMULA_ELEMENTS, VALENCE_LESS_TWO

STRUCTURE_FEATURES = len(FORMULA_ELEMENTS) + 2
_GENERATOR: dict = {}


def structure_features(smiles: str) -> tuple[np.ndarray, np.ndarray] | None:
    """The set bits (Morgan, radius 2, 4,096 bits, as the towers read them) and the features of one structure;
    None when RDKit cannot read it or it holds an element outside `FORMULA_ELEMENTS`."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    counts = np.zeros(len(FORMULA_ELEMENTS))
    for atom in Chem.AddHs(molecule).GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in FORMULA_ELEMENTS:
            return None
        counts[FORMULA_ELEMENTS.index(symbol)] += 1
    if "morgan" not in _GENERATOR:
        _GENERATOR["morgan"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    bits = np.array(sorted(_GENERATOR["morgan"].GetFingerprint(molecule).GetOnBits()), dtype=np.int16)
    twice_unsaturation = 2 + float(VALENCE_LESS_TWO @ counts)
    features = np.concatenate([counts / 50.0, [ExactMolWt(molecule) / 1000.0, twice_unsaturation / 40.0]])
    return bits, features.astype(np.float32)


def structure_arrays(smiles: Sequence[str], workers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each SMILES: whether it was read, its set bits end to end with their offsets, and its features (zeros
    for one not read)."""
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        found = pool.map(structure_features, smiles, chunksize=2_048)
    readable = np.array([entry is not None for entry in found], dtype=bool)
    lengths = np.array([len(entry[0]) if entry is not None else 0 for entry in found], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    bits = np.concatenate([entry[0] for entry in found if entry is not None] or [np.zeros(0, dtype=np.int16)])
    features = np.zeros((len(smiles), STRUCTURE_FEATURES), dtype=np.float32)
    for position, entry in enumerate(found):
        if entry is not None:
            features[position] = entry[1]
    return readable, bits.astype(np.int16), offsets, features


def adduct_groups(
    owners: np.ndarray, adducts: np.ndarray, group_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.lexsort((np.arange(len(owners)), adducts, owners))
    spectra, offsets, group_owners = [], [0], []
    start = 0
    while start < len(order):
        end = start
        owner, adduct = owners[order[start]], adducts[order[start]]
        while end < len(order) and owners[order[end]] == owner and adducts[order[end]] == adduct:
            end += 1
        for first in range(start, end, group_size):
            part = order[first : min(first + group_size, end)]
            spectra += part.tolist()
            offsets.append(len(spectra))
            group_owners.append(owner)
        start = end
    return np.array(spectra, dtype=np.int64), np.array(offsets, dtype=np.int64), np.array(group_owners)
