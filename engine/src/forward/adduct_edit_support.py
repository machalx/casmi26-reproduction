"""Candidate-side exact precursor and proper fragment masses for the adduct-conditioned spectrum study."""

from functools import lru_cache

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem.Descriptors import ExactMolWt

from src.chem.adduct import HYDROGEN, TEST_ADDUCTS, WATER
from src.chem.adduct_notation import canonical_adduct
from src.chem.fragment_carriers import CARRIERS_BY_ADDUCT
from src.chem.structure_fragments import two_bond_piece_masses

MARGIN = 1.6
WITNESS_TOLERANCE = 0.01
WATER_LOSSES = {"[M-H2O+H]+": 1, "[M-H2O-H]-": 1, "[M-2H2O+H]+": 2}


@lru_cache(maxsize=256)
def _neutral_molecule(smiles: str) -> Chem.Mol | None:
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
        return None
    if any(atom.GetIsotope() or atom.GetAtomicNum() <= 1 or atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        return None
    return mol


@lru_cache(maxsize=65536)
def _neutral_mass(smiles: str) -> float:
    mol = _neutral_molecule(smiles)
    return float(ExactMolWt(mol)) if mol is not None else np.nan


def precursor(smiles: str, adduct: str) -> float:
    """Theoretical adduct m/z on the supplied neutral graph. Unsupported structures or adducts return NaN."""
    ion = canonical_adduct(adduct)
    if ion is None:
        return np.nan
    return TEST_ADDUCTS[ion].precursor_mz(_neutral_mass(smiles))


@lru_cache(maxsize=64)
def _pieces(smiles: str):
    mol = _neutral_molecule(smiles)
    if mol is None or mol.GetNumAtoms() > 96:
        return None
    masks, _, masses = two_bond_piece_masses(mol)
    if not masks:
        return None
    atoms = list(mol.GetAtoms())
    width = (len(atoms) + 7) // 8
    encoded = np.frombuffer(b"".join(mask.to_bytes(width, "little") for mask in masks), dtype=np.uint8)
    has = np.unpackbits(encoded.reshape(-1, width), axis=1, bitorder="little")[:, : len(atoms)]
    h = np.array([a.GetTotalNumHs() for a in atoms])
    o = np.array([a.GetAtomicNum() == 8 for a in atoms], dtype=int)
    charges = np.array([a.GetFormalCharge() for a in atoms])
    eligible = (has @ charges) == 0
    return masses[eligible], (has @ h)[eligible], (has @ o)[eligible], int(h.sum()), int(o.sum())


@lru_cache(maxsize=128)
def _ions(smiles: str, ion: str) -> np.ndarray:
    pieces = _pieces(smiles)
    if pieces is None:
        return np.empty(0)
    masses, h, o, total_h, total_o = pieces
    precursor_waters = WATER_LOSSES.get(ion, 0)
    upper = precursor(smiles, ion) - MARGIN
    result = []
    for waters in range(precursor_waters + 1):
        # The precursor can lose its waters from either side. Each must have enough O and H after the transfer.
        other_waters = precursor_waters - waters
        enough_o = (o >= waters) & (total_o - o >= other_waters)
        for shift in range(-2, 3):
            kept_h = h + shift - 2 * waters
            lost_h = total_h - h - shift - 2 * other_waters
            for carrier in CARRIERS_BY_ADDUCT[ion]:
                valid = enough_o & (kept_h >= int(carrier < 0)) & (lost_h >= 0)
                mz = masses[valid] + shift * HYDROGEN - waters * WATER + carrier
                result.append(mz[(mz > 0) & (mz < upper)])
    return np.unique(np.concatenate(result))


def witness(smiles: str, adduct: str, mzs: np.ndarray) -> np.ndarray:
    """Which m/z values match a neutral proper one/two-cut piece's ion within 0.01 Da (inclusive)."""
    values = np.asarray(mzs, dtype=float)
    ion = canonical_adduct(adduct)
    masses = _ions(smiles, ion) if ion else np.empty(0)
    if not len(masses):
        return np.zeros(values.shape, dtype=bool)
    i = np.searchsorted(masses, values)
    error = np.minimum(abs(values - masses[np.maximum(0, i - 1)]), abs(values - masses[np.minimum(i, len(masses) - 1)]))
    return (error <= WITNESS_TOLERANCE + 1e-12) & (values > 0) & (values < precursor(smiles, adduct) - MARGIN)
