
import math
from collections.abc import Sequence
from multiprocessing.pool import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolHash
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src.chem.connectivity_key import ConnectivityKeyer
from src.forward.datamodels import Exposure
from src.forward.record_batch import EXACT_MASS, FORMULA, SMILES, STRUCTURE_KEY

SOURCE = "source"
TRAINED = "trained"
SKELETON = "skeleton"
_connectivity_keyer: ConnectivityKeyer | None = None


def structure_identity(smiles: str) -> tuple[float, str, str]:
    """The exact mass, the formula and the skeleton of `smiles`; NaN and empty strings when RDKit cannot read it.

    Example: acetone `CC(C)=O` and its enol `CC(=C)O` share the skeleton `CC(C)O`."""
    try:
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            return math.nan, "", ""
        flat = Chem.Mol(molecule)
        Chem.RemoveStereochemistry(flat)
        skeleton = rdMolHash.MolHash(flat, rdMolHash.HashFunction.ElementGraph)
        return ExactMolWt(molecule), CalcMolFormula(molecule), skeleton
    except Exception:  # one structure never stops the plan; it is then unreadable
        return math.nan, "", ""


def connectivity_key_of(smiles: str) -> str | None:
    global _connectivity_keyer
    if _connectivity_keyer is None:
        _connectivity_keyer = ConnectivityKeyer(cache_size=0)
    try:
        return _connectivity_keyer.key(smiles)
    except Exception:  # a structure without a key is matched by its structure key alone
        return None


def joined_sources(sources: Sequence[tuple[str, pd.DataFrame]], excluded_keys: set[str]) -> pd.DataFrame:
    """The sources' structures (each a frame of key and SMILES), one row a structure key, the first source's SMILES
    kept; the keys of `excluded_keys` (an earlier table's) left out. Columns: key, SMILES, source."""
    frames = [
        frame[[STRUCTURE_KEY, SMILES]].dropna().astype(str).assign(**{SOURCE: name})
        for name, frame in sources
        if len(frame)
    ]
    if not frames:
        return pd.DataFrame({STRUCTURE_KEY: [], SMILES: [], SOURCE: []})
    joined = pd.concat(frames, ignore_index=True).drop_duplicates(STRUCTURE_KEY, keep="first")
    return joined[~joined[STRUCTURE_KEY].isin(excluded_keys)].reset_index(drop=True)


def identified(plan: pd.DataFrame, pool: Pool) -> pd.DataFrame:
    """`plan` with each structure's exact mass, formula and skeleton (computed by `pool`)."""
    found = pool.map(structure_identity, plan[SMILES].tolist(), chunksize=512)
    masses, formulas, skeletons = zip(*found, strict=True) if found else ((), (), ())
    return plan.assign(
        **{
            EXACT_MASS: np.array(masses, dtype=np.float64),
            FORMULA: list(formulas),
            SKELETON: list(skeletons),
        }
    )


def trained_flags(
    plan: pd.DataFrame, trained: pd.DataFrame, selection: pd.DataFrame, pool: Pool
) -> tuple[np.ndarray, int]:
    """The trained flag of each row of `plan` (key, SMILES, skeleton), given the structures the generator trained on
    and the ones its weights were chosen on (each key and SMILES). Also how many rows were marked by their
    connectivity key alone."""
    # Sets, not np.isin: on arrays of strings it compares element by element (6.7 million keys took hours).
    keys = plan[STRUCTURE_KEY]
    flags = np.full(len(plan), Exposure.UNSEEN, dtype=np.uint8)
    flags[keys.isin(set(selection[STRUCTURE_KEY])).to_numpy()] = Exposure.SELECTION
    flags[keys.isin(set(trained[STRUCTURE_KEY])).to_numpy()] = Exposure.TRAINED
    known = pd.concat(
        [trained.assign(**{TRAINED: int(Exposure.TRAINED)}), selection.assign(**{TRAINED: int(Exposure.SELECTION)})],
        ignore_index=True,
    )
    known_skeletons = [skeleton for _, _, skeleton in pool.map(structure_identity, known[SMILES].tolist(), 512)]
    known = known.assign(**{SKELETON: known_skeletons})
    known = known[known[SKELETON] != ""]
    candidates = np.flatnonzero(
        (flags == Exposure.UNSEEN) & plan[SKELETON].isin(set(known[SKELETON])).to_numpy() & (plan[SKELETON] != "")
    )
    if not len(candidates):
        return flags, 0
    known = known[known[SKELETON].isin(set(plan[SKELETON].to_numpy()[candidates]))]
    known_keys = pool.map(connectivity_key_of, known[SMILES].tolist(), chunksize=64)
    by_key: dict[str, int] = {}
    for key, flag in zip(known_keys, known[TRAINED], strict=True):
        if key is not None:
            by_key[key] = max(by_key.get(key, 0), int(flag))
    candidate_keys = pool.map(connectivity_key_of, plan[SMILES].to_numpy()[candidates].tolist(), chunksize=64)
    marked = 0
    for row, key in zip(candidates, candidate_keys, strict=True):
        if key is not None and key in by_key:
            flags[row] = by_key[key]
            marked += 1
    return flags, marked


def drawn(plan: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    """The first `limit` rows of `plan` after a seeded shuffle (`--limit`); all of it without a limit."""
    if limit is None or limit >= len(plan):
        return plan
    order = np.random.default_rng(seed).permutation(len(plan))[:limit]
    return plan.iloc[np.sort(order)].reset_index(drop=True)


def sorted_plan(plan: pd.DataFrame) -> pd.DataFrame:
    """`plan` sorted by exact mass (stable), an unreadable structure (no mass) last."""
    return plan.sort_values(EXACT_MASS, kind="stable", na_position="last").reset_index(drop=True)
