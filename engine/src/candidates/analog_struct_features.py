"""Opt-in non-NP `AnalogMaxEvidence` and tautomer-invariant element-graph structural features (`wide-v4.5`)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd
from pydantic import Field
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolHash
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.chem.fingerprint import StructureFingerprinter
from src.chem.formula import smiles_formula
from src.common.datamodels import FrozenModel

if TYPE_CHECKING:
    from src.candidates.analog_max_evidence import MoleculeAnalogs
    from src.candidates.datamodels import PooledCandidate

ANALOG_MAX_PRODUCT = "analog_max_product"
ANALOG_MAX_TANIMOTO = "analog_max_tanimoto"
ANALOG_BEST_TANIMOTO = "analog_best_tanimoto"
ANALOG_ISOMER_PRODUCT = "analog_isomer_product"
ANALOG_NP_MAX_PRODUCT = "analog_np_max_product"
ANALOG_NP_MAX_TANIMOTO = "analog_np_max_tanimoto"

# Strictly non-NP subset of `ANALOG_MAX_FIELDS` (never iterate over `ANALOG_MAX_FIELDS` in cal-weighted models!).
NON_NP_ANALOG_MAX_COLS: tuple[str, ...] = (
    ANALOG_MAX_PRODUCT,
    ANALOG_MAX_TANIMOTO,
    ANALOG_BEST_TANIMOTO,
    ANALOG_ISOMER_PRODUCT,
)
FORBIDDEN_NP_ANALOG_COLS: frozenset[str] = frozenset((ANALOG_NP_MAX_PRODUCT, ANALOG_NP_MAX_TANIMOTO))

NON_NP_ANALOG_MAX_FEATURE_COLS: tuple[str, ...] = (
    ANALOG_MAX_PRODUCT,
    ANALOG_MAX_TANIMOTO,
    ANALOG_BEST_TANIMOTO,
    ANALOG_ISOMER_PRODUCT,
    "best_analog_sim",
    "analog_max_product_z",
    "analog_max_product_margin_other",
    "analog_max_product_formula_lead",
    "analog_max_product_fmargin",
    "analog_isomer_product_fmargin",
)

ANALOG_GRAPH_STRUCT_COLS: tuple[str, ...] = (
    "sc_core_wsum",
    "sc_gen_wsum",
    "rs_jac_wmean",
    "rs_cov_wmean",
    "dr_ring_wabs",
    "sub_ca_max",
    "sub_ac_max",
    "tversky_ca_max",
    "tversky_ac_max",
    "st_ap",
    "st_ap_z",
    "st_ap_margin_other",
    "st_ap_formula_lead",
    "st_ap_fmargin",
    "sc_gen_wsum_fmargin",
    "rs_jac_wmean_fmargin",
    "sub_ca_max_fmargin",
    "sub_ac_max_fmargin",
)

ANALOG_STRUCT_COLS: tuple[str, ...] = (*NON_NP_ANALOG_MAX_FEATURE_COLS, *ANALOG_GRAPH_STRUCT_COLS)
_ANALOG_COL_INDEX: dict[str, int] = {name: i for i, name in enumerate(ANALOG_STRUCT_COLS)}

# 10-bin heavy-atom element indices for O(1) zero-false-negative VF2 pre-filtering.
_ELEM_BIN: dict[int, int] = {6: 0, 7: 1, 8: 2, 15: 3, 16: 4, 9: 5, 17: 6, 35: 7, 53: 8}
_EMPTY_ELEM_COUNTS: tuple[int, ...] = (0,) * 10

_DEFAULT_FINGERPRINTER: StructureFingerprinter | None = None


def _default_fingerprinter() -> StructureFingerprinter:
    """Lazy bounded Morgan-2 fingerprinter holding only compact NumPy bit arrays (zero `Chem.Mol`, fork-safe)."""
    global _DEFAULT_FINGERPRINTER
    if _DEFAULT_FINGERPRINTER is None:
        _DEFAULT_FINGERPRINTER = StructureFingerprinter(radius=2, size=2048, cache_size=65_536)
    return _DEFAULT_FINGERPRINTER


class AnalogStructConfig(FrozenModel):
    """Configuration for opt-in non-NP `AnalogMaxEvidence` and element-graph structural analog features."""

    struct_analogs: int = Field(default=15, ge=1)
    substruct_analogs: int = Field(default=5, ge=0)
    product_power: float = Field(default=4.0, gt=0.0)
    max_ring_systems: int = Field(default=6, ge=1)
    max_core_atoms_substruct: int = Field(default=60, ge=1)


class StructureSummary(NamedTuple):
    """Immutable pure-Python element-graph summary cached per SMILES (no retained C++ `Chem.Mol`)."""

    core_smiles: str
    generic_core_smiles: str
    ring_systems: frozenset[str]
    n_rings: int
    core_na: int
    core_nb: int
    core_nr: int
    core_max_deg: int
    core_elem_counts: tuple[int, ...]


def _slate_z(values: np.ndarray) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=np.float64)
    fin = np.isfinite(values)
    if not fin.any():
        return out
    vf = values[fin]
    sd = float(vf.std())
    out[fin] = (vf - float(vf.mean())) / sd if sd > 1e-12 else 0.0
    return out


def _margin_to_best_other(arr: np.ndarray) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    valid = np.flatnonzero(np.isfinite(arr))
    if len(valid) < 2:
        if len(valid) == 1:
            out[valid[0]] = 0.0
        return out
    vals = arr[valid]
    order = np.argsort(-vals)
    best_pos = order[0]
    best_val = float(vals[best_pos])
    second_val = float(vals[order[1]])
    margins = vals - best_val
    margins[best_pos] = best_val - second_val
    out[valid] = margins
    return out


def _formula_z_and_lead(values: np.ndarray, formula_groups: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    n = len(values)
    fz = np.full(n, np.nan, dtype=np.float64)
    fl = np.full(n, np.nan, dtype=np.float64)
    for pos in formula_groups:
        v = values[pos]
        fin = np.isfinite(v)
        if not fin.any():
            continue
        vf = v[fin]
        fl[pos[fin]] = vf - float(vf.max())
        if len(vf) >= 2:
            sd = float(vf.std())
            fz[pos[fin]] = (vf - float(vf.mean())) / sd if sd > 1e-12 else 0.0
        else:
            fz[pos[fin]] = 0.0
    return fz, fl


def _per_formula_margin_other(values: np.ndarray, formula_groups: list[np.ndarray]) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=np.float64)
    for pos in formula_groups:
        out[pos] = _margin_to_best_other(values[pos])
    return out


@lru_cache(maxsize=65_536)
def _cached_formula(smiles: str) -> str | None:
    return smiles_formula(smiles)


def _formula_groups_for_smiles(smiles_list: Sequence[str | None]) -> list[np.ndarray]:
    groups: dict[str, list[int]] = {}
    for idx, smi in enumerate(smiles_list):
        formula = _cached_formula(smi) if isinstance(smi, str) and smi else None
        key = formula if formula is not None else f"__unknown_{idx}"
        groups.setdefault(key, []).append(idx)
    return [np.asarray(idxs, dtype=np.int64) for idxs in groups.values()]


def _strip_to_element_graph(mol: Chem.Mol) -> Chem.Mol:
    """Strip `mol` in-place to its tautomer/charge/aromaticity/isotope/stereo-invariant heavy-atom element graph."""
    Chem.RemoveStereochemistry(mol)
    for atom in mol.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetIsAromatic(False)
        atom.SetIsotope(0)
        atom.SetNumRadicalElectrons(0)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        atom.SetHybridization(Chem.HybridizationType.UNSPECIFIED)
    for bond in mol.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    mol.UpdatePropertyCache(strict=False)
    return mol


def _ring_system_components(atom_rings: Sequence[Sequence[int]]) -> list[frozenset[int]]:
    """Connected components of ring atoms (unifies fused, bridged, and spiro ring systems)."""
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for ring in atom_rings:
        if not ring:
            continue
        first = int(ring[0])
        parent.setdefault(first, first)
        for atom_idx in ring[1:]:
            idx = int(atom_idx)
            parent.setdefault(idx, idx)
            union(first, idx)

    comps: dict[int, set[int]] = {}
    for atom_idx in parent:
        comps.setdefault(find(atom_idx), set()).add(atom_idx)
    return [frozenset(atoms) for atoms in comps.values()]


def _extract_ring_systems(
    core: Chem.Mol,
    core_smiles: str,
    core_na: int,
    max_ring_systems: int,
) -> frozenset[str]:
    """Canonical element-graph SMILES for up to `max_ring_systems` largest ring systems in `core`."""
    atom_rings = core.GetRingInfo().AtomRings()
    if not atom_rings:
        return frozenset()
    components = _ring_system_components(atom_rings)
    if len(components) == 1 and len(components[0]) == core_na:
        return frozenset((core_smiles,))
    components.sort(key=len, reverse=True)
    ring_smiles: set[str] = set()
    bonds = list(core.GetBonds())
    for comp in components[:max_ring_systems]:
        bond_ids = [b.GetIdx() for b in bonds if b.GetBeginAtomIdx() in comp and b.GetEndAtomIdx() in comp]
        if not bond_ids:
            continue
        sub = Chem.PathToSubmol(core, bond_ids)
        # Critical RDKit invariants: `MurckoScaffold` / `PathToSubmol` leave mixed `NoImplicit` flags across
        # atoms where substituents/linkers were cleaved, and `PathToSubmol` omits ring info until `FastFindRings`.
        _strip_to_element_graph(sub)
        Chem.FastFindRings(sub)
        ring_smiles.add(Chem.MolToSmiles(sub, canonical=True, isomericSmiles=False))
    return frozenset(ring_smiles)


@lru_cache(maxsize=65_536)
def structure_graph_summary(smiles: str, max_ring_systems: int = 6) -> StructureSummary | None:
    """Compute and cache the pure-Python tautomer-invariant element-graph descriptor of `smiles`."""
    if not isinstance(smiles, str) or not smiles:
        return None
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or mol.GetNumAtoms() == 0:
                return None
            el = _strip_to_element_graph(mol)
            na = el.GetNumAtoms()
            nb = el.GetNumBonds()
            n_frags = len(Chem.GetMolFrags(el))
            n_rings = max(0, nb - na + n_frags)
            if n_rings == 0:
                return StructureSummary(
                    core_smiles="",
                    generic_core_smiles="",
                    ring_systems=frozenset(),
                    n_rings=0,
                    core_na=0,
                    core_nb=0,
                    core_nr=0,
                    core_max_deg=0,
                    core_elem_counts=_EMPTY_ELEM_COUNTS,
                )
            core = MurckoScaffold.GetScaffoldForMol(el)
            if core is None or core.GetNumAtoms() == 0:
                return StructureSummary(
                    core_smiles="",
                    generic_core_smiles="",
                    ring_systems=frozenset(),
                    n_rings=n_rings,
                    core_na=0,
                    core_nb=0,
                    core_nr=0,
                    core_max_deg=0,
                    core_elem_counts=_EMPTY_ELEM_COUNTS,
                )
            # Re-strip `core` because `MurckoScaffold.GetScaffoldForMol` flips `NoImplicit` to False on cleaved atoms.
            _strip_to_element_graph(core)
            Chem.FastFindRings(core)
            core_na = core.GetNumAtoms()
            core_nb = core.GetNumBonds()
            core_nr = max(0, core_nb - core_na + len(Chem.GetMolFrags(core)))
            core_smiles = Chem.MolToSmiles(core, canonical=True, isomericSmiles=False)
            generic_core_smiles = rdMolHash.MolHash(core, rdMolHash.HashFunction.AnonymousGraph)
            ring_systems = _extract_ring_systems(core, core_smiles, core_na, max_ring_systems)
            counts = [0] * 10
            max_deg = 0
            for atom in core.GetAtoms():
                counts[_ELEM_BIN.get(atom.GetAtomicNum(), 9)] += 1
                deg = atom.GetDegree()
                if deg > max_deg:
                    max_deg = deg
            return StructureSummary(
                core_smiles=core_smiles,
                generic_core_smiles=generic_core_smiles,
                ring_systems=ring_systems,
                n_rings=n_rings,
                core_na=core_na,
                core_nb=core_nb,
                core_nr=core_nr,
                core_max_deg=max_deg,
                core_elem_counts=tuple(counts),
            )
    except Exception:
        return None


def _parse_core_mol(core_smiles: str, local_cache: dict[str, Chem.Mol | None]) -> Chem.Mol | None:
    """Parse an element-graph core SMILES into a short-lived local `Chem.Mol` for pruned core VF2."""
    if core_smiles in local_cache:
        return local_cache[core_smiles]
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(core_smiles, sanitize=False)
        if mol is not None and mol.GetNumAtoms() > 0:
            _strip_to_element_graph(mol)
            Chem.FastFindRings(mol)
        else:
            mol = None
    local_cache[core_smiles] = mol
    return mol


def _core_contains(
    query: StructureSummary,
    target: StructureSummary,
    local_cache: dict[str, Chem.Mol | None],
    max_core_atoms: int,
) -> bool:
    """Exact O(1)-pruned element-graph Murcko core containment (`query.core ⊑ target.core`)."""
    if query.core_na == 0 or target.core_na == 0:
        return False
    if query.core_smiles == target.core_smiles:
        return True
    if (
        query.core_na > target.core_na
        or query.core_nb > target.core_nb
        or query.core_nr > target.core_nr
        or query.core_max_deg > target.core_max_deg
        or query.core_na > max_core_atoms
        or target.core_na > max_core_atoms
    ):
        return False
    if any(q > t for q, t in zip(query.core_elem_counts, target.core_elem_counts, strict=True)):
        return False
    q_mol = _parse_core_mol(query.core_smiles, local_cache)
    t_mol = _parse_core_mol(target.core_smiles, local_cache)
    if q_mol is None or t_mol is None:
        return False
    return bool(t_mol.HasSubstructMatch(q_mol, useChirality=False))


def _extract_non_np_analog_pairs(
    analogs: MoleculeAnalogs | Sequence[tuple[str, float]] | None,
) -> tuple[tuple[tuple[str, float], ...], tuple[tuple[str, float], ...]] | None:
    """Extract strictly `(every, own_mass)` pairs; NEVER touches `natural_product`."""
    if analogs is None:
        return None
    if hasattr(analogs, "every") and hasattr(analogs, "own_mass"):
        return tuple(analogs.every), tuple(analogs.own_mass)
    return tuple((str(s), float(sim)) for s, sim in analogs), ()


def _fp_tanimoto_and_tversky(
    fingerprinter: StructureFingerprinter,
    candidate_smiles: Sequence[str],
    analog_smiles: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Morgan Tanimoto and both asymmetric Tversky containments in one BLAS matmul.

    Returns `(tanimoto, tversky_ca, tversky_ac)` each shaped `[K, M]`:
    - `tversky_ca[i, j] = |B(a_j) & B(c_i)| / |B(a_j)|` (analog bits contained in candidate)
    - `tversky_ac[i, j] = |B(a_j) & B(c_i)| / |B(c_i)|` (candidate bits contained in analog)
    """
    k = len(candidate_smiles)
    m = len(analog_smiles)
    if k == 0 or m == 0:
        empty = np.zeros((k, m), dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    # float32 holds exact integers up to 2^24 >> 2048 while running fast SGEMM.
    c_bits = fingerprinter.bits(candidate_smiles).astype(np.float32)
    a_bits = fingerprinter.bits(analog_smiles).astype(np.float32)
    inter = (c_bits @ a_bits.T).astype(np.float64)
    c_cnt = c_bits.sum(axis=1, dtype=np.float64)
    a_cnt = a_bits.sum(axis=1, dtype=np.float64)
    union = c_cnt[:, None] + a_cnt[None, :] - inter
    tanimoto = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)
    tversky_ca = np.divide(inter, a_cnt[None, :], out=np.zeros_like(inter), where=a_cnt[None, :] > 0.0)
    tversky_ac = np.divide(inter, c_cnt[:, None], out=np.zeros_like(inter), where=c_cnt[:, None] > 0.0)
    return tanimoto, tversky_ca, tversky_ac


def _prefilled_non_np_analog_max(candidates: Sequence[Any]) -> dict[str, np.ndarray] | None:
    """Read prefilled non-NP `AnalogMaxEvidence` fields if populated on `candidates`; never reads NP columns."""
    if not any(getattr(c, ANALOG_MAX_PRODUCT, None) is not None for c in candidates):
        return None
    return {
        field: np.asarray(
            [np.nan if getattr(c, field, None) is None else float(getattr(c, field)) for c in candidates],
            dtype=np.float64,
        )
        for field in NON_NP_ANALOG_MAX_COLS
    }


def _fill_analog_max_relative(
    mat: np.ndarray,
    amp: np.ndarray,
    iso: np.ndarray,
    f_arrays: list[np.ndarray],
) -> None:
    mat[:, _ANALOG_COL_INDEX["analog_max_product_z"]] = _slate_z(amp)
    mat[:, _ANALOG_COL_INDEX["analog_max_product_margin_other"]] = _margin_to_best_other(amp)
    _, amp_fl = _formula_z_and_lead(amp, f_arrays)
    mat[:, _ANALOG_COL_INDEX["analog_max_product_formula_lead"]] = amp_fl
    mat[:, _ANALOG_COL_INDEX["analog_max_product_fmargin"]] = _per_formula_margin_other(amp, f_arrays)
    mat[:, _ANALOG_COL_INDEX["analog_isomer_product_fmargin"]] = _per_formula_margin_other(iso, f_arrays)


def analog_struct_feature_matrix(
    candidates: Sequence[PooledCandidate | str],
    analogs: MoleculeAnalogs | Sequence[tuple[str, float]] | None = None,
    *,
    formula_groups: list[np.ndarray] | None = None,
    config: AnalogStructConfig | None = None,
    fingerprinter: StructureFingerprinter | None = None,
) -> np.ndarray:
    """Build the `[K, 28]` opt-in non-NP `AnalogMaxEvidence` + element-graph structural analog matrix.

    - Strictly ignores `analogs.natural_product`, `candidate.analog_np_max_product`, and `analog_np_max_tanimoto`.
    - Accepts either `Sequence[PooledCandidate]` or raw `Sequence[str]` candidate SMILES (for offline/unit parity).
    """
    k = len(candidates)
    n_cols = len(ANALOG_STRUCT_COLS)
    if k == 0:
        return np.empty((0, n_cols), dtype=np.float64)

    cfg = config or AnalogStructConfig()
    is_cand_objs = all(hasattr(c, "smiles") for c in candidates)
    cand_smiles = [str(c.smiles or "") for c in candidates] if is_cand_objs else [str(c or "") for c in candidates]
    f_arrays = formula_groups if formula_groups is not None else _formula_groups_for_smiles(cand_smiles)
    mat = np.full((k, n_cols), np.nan, dtype=np.float64)

    prefilled = _prefilled_non_np_analog_max(candidates) if is_cand_objs else None
    extracted = _extract_non_np_analog_pairs(analogs)
    if extracted is None or not extracted[0]:
        if prefilled is not None:
            for field in NON_NP_ANALOG_MAX_COLS:
                mat[:, _ANALOG_COL_INDEX[field]] = prefilled[field]
            _fill_analog_max_relative(mat, prefilled[ANALOG_MAX_PRODUCT], prefilled[ANALOG_ISOMER_PRODUCT], f_arrays)
        return mat

    # Strictly read ONLY `every` and `own_mass` (NEVER `natural_product`).
    every, own_mass = extracted
    struct_entries = every[: cfg.struct_analogs]

    # Single deduplicated Morgan-2 matmul across all referenced non-NP analogs.
    unique_analogs = list(dict.fromkeys(smiles for smiles, _ in (*every, *own_mass)))
    analog_pos = {smiles: idx for idx, smiles in enumerate(unique_analogs)}
    fp = fingerprinter or _default_fingerprinter()
    tanimoto, tversky_ca, tversky_ac = _fp_tanimoto_and_tversky(fp, cand_smiles, unique_analogs)

    # 1. Non-NP `AnalogMaxEvidence` (cols 0..9)
    if prefilled is not None:
        amp = prefilled[ANALOG_MAX_PRODUCT]
        amt = prefilled[ANALOG_MAX_TANIMOTO]
        abt = prefilled[ANALOG_BEST_TANIMOTO]
        iso = prefilled[ANALOG_ISOMER_PRODUCT]
    else:
        every_idx = [analog_pos[s] for s, _ in every]
        every_sims = np.asarray([float(sim) for _, sim in every], dtype=np.float64)
        tan_every = tanimoto[:, every_idx]
        amp = (tan_every * (every_sims**cfg.product_power)).max(axis=1)
        amt = tan_every.max(axis=1)
        abt = tan_every[:, 0].copy()
        if own_mass:
            own_idx = [analog_pos[s] for s, _ in own_mass]
            own_sims = np.asarray([float(sim) for _, sim in own_mass], dtype=np.float64)
            iso = (tanimoto[:, own_idx] * own_sims).max(axis=1)
        else:
            iso = np.zeros(k, dtype=np.float64)

    mat[:, _ANALOG_COL_INDEX[ANALOG_MAX_PRODUCT]] = amp
    mat[:, _ANALOG_COL_INDEX[ANALOG_MAX_TANIMOTO]] = amt
    mat[:, _ANALOG_COL_INDEX[ANALOG_BEST_TANIMOTO]] = abt
    mat[:, _ANALOG_COL_INDEX[ANALOG_ISOMER_PRODUCT]] = iso
    mat[:, _ANALOG_COL_INDEX["best_analog_sim"]] = float(every[0][1])
    _fill_analog_max_relative(mat, amp, iso, f_arrays)

    # 2. Element-graph Murcko / Ring-System / Pruned Core Containment / Tversky (cols 10..27)
    valid_analogs: list[tuple[int, float, float, StructureSummary]] = []
    for smiles, sim_raw in struct_entries:
        sim = float(sim_raw)
        if not np.isfinite(sim) or sim <= 0.0:
            continue
        rec = structure_graph_summary(smiles, cfg.max_ring_systems)
        if rec is None:
            continue
        valid_analogs.append((analog_pos[smiles], sim, sim**cfg.product_power, rec))

    if not valid_analogs:
        return mat

    w_sum = sum(w for _, _, w, _ in valid_analogs)
    if w_sum <= 1e-12:
        return mat

    cand_recs = [structure_graph_summary(s, cfg.max_ring_systems) for s in cand_smiles]
    n_sub = min(cfg.substruct_analogs, len(valid_analogs))
    local_mol_cache: dict[str, Chem.Mol | None] = {}

    sc_core = np.full(k, np.nan, dtype=np.float64)
    sc_gen = np.full(k, np.nan, dtype=np.float64)
    rs_jac = np.full(k, np.nan, dtype=np.float64)
    rs_cov = np.full(k, np.nan, dtype=np.float64)
    dr_ring = np.full(k, np.nan, dtype=np.float64)
    sub_ca = np.full(k, np.nan, dtype=np.float64)
    sub_ac = np.full(k, np.nan, dtype=np.float64)
    tv_ca_max = np.full(k, np.nan, dtype=np.float64)
    tv_ac_max = np.full(k, np.nan, dtype=np.float64)
    st_ap = np.full(k, np.nan, dtype=np.float64)

    for i, c_rec in enumerate(cand_recs):
        if c_rec is None:
            continue
        acc_core = 0.0
        acc_gen = 0.0
        acc_jac = 0.0
        acc_cov = 0.0
        acc_dr = 0.0
        best_sub_ca = 0.0
        best_sub_ac = 0.0
        best_tv_ca = 0.0
        best_tv_ac = 0.0
        best_st_ap = 0.0
        c_core = c_rec.core_smiles
        c_gen = c_rec.generic_core_smiles
        c_rs = c_rec.ring_systems
        c_nr = c_rec.n_rings
        c_nrs = len(c_rs)

        for j, (a_idx, sim, w, a_rec) in enumerate(valid_analogs):
            same_core = 1.0 if (c_core and c_core == a_rec.core_smiles) else 0.0
            same_gen = 1.0 if (c_gen and c_gen == a_rec.generic_core_smiles) else 0.0

            a_rs = a_rec.ring_systems
            a_nrs = len(a_rs)
            if c_nrs and a_nrs:
                inter_rs = len(c_rs & a_rs)
                jac = inter_rs / (c_nrs + a_nrs - inter_rs)
                cov = inter_rs / a_nrs
            else:
                jac = 0.0
                cov = 0.0

            acc_core += w * same_core
            acc_gen += w * same_gen
            acc_jac += w * jac
            acc_cov += w * cov
            acc_dr += w * abs(c_nr - a_rec.n_rings)

            t_ca = float(tversky_ca[i, a_idx])
            t_ac = float(tversky_ac[i, a_idx])

            s_ca = 0.0
            s_ac = 0.0
            if j < n_sub:
                if _core_contains(a_rec, c_rec, local_mol_cache, cfg.max_core_atoms_substruct):
                    s_ca = 1.0
                    if sim > best_sub_ca:
                        best_sub_ca = sim
                if _core_contains(c_rec, a_rec, local_mol_cache, cfg.max_core_atoms_substruct):
                    s_ac = 1.0
                    if sim > best_sub_ac:
                        best_sub_ac = sim
                if sim * t_ca > best_tv_ca:
                    best_tv_ca = sim * t_ca
                if sim * t_ac > best_tv_ac:
                    best_tv_ac = sim * t_ac

            pair_score = w * (same_core + same_gen + jac + cov + 0.5 * (s_ca + s_ac) + 0.5 * (t_ca + t_ac)) / 6.0
            if pair_score > best_st_ap:
                best_st_ap = pair_score

        inv_w = 1.0 / w_sum
        sc_core[i] = acc_core * inv_w
        sc_gen[i] = acc_gen * inv_w
        rs_jac[i] = acc_jac * inv_w
        rs_cov[i] = acc_cov * inv_w
        dr_ring[i] = acc_dr * inv_w
        sub_ca[i] = best_sub_ca
        sub_ac[i] = best_sub_ac
        tv_ca_max[i] = best_tv_ca
        tv_ac_max[i] = best_tv_ac
        st_ap[i] = best_st_ap

    mat[:, _ANALOG_COL_INDEX["sc_core_wsum"]] = sc_core
    mat[:, _ANALOG_COL_INDEX["sc_gen_wsum"]] = sc_gen
    mat[:, _ANALOG_COL_INDEX["rs_jac_wmean"]] = rs_jac
    mat[:, _ANALOG_COL_INDEX["rs_cov_wmean"]] = rs_cov
    mat[:, _ANALOG_COL_INDEX["dr_ring_wabs"]] = dr_ring
    mat[:, _ANALOG_COL_INDEX["sub_ca_max"]] = sub_ca
    mat[:, _ANALOG_COL_INDEX["sub_ac_max"]] = sub_ac
    mat[:, _ANALOG_COL_INDEX["tversky_ca_max"]] = tv_ca_max
    mat[:, _ANALOG_COL_INDEX["tversky_ac_max"]] = tv_ac_max
    mat[:, _ANALOG_COL_INDEX["st_ap"]] = st_ap
    mat[:, _ANALOG_COL_INDEX["st_ap_z"]] = _slate_z(st_ap)
    mat[:, _ANALOG_COL_INDEX["st_ap_margin_other"]] = _margin_to_best_other(st_ap)
    _, st_fl = _formula_z_and_lead(st_ap, f_arrays)
    mat[:, _ANALOG_COL_INDEX["st_ap_formula_lead"]] = st_fl
    mat[:, _ANALOG_COL_INDEX["st_ap_fmargin"]] = _per_formula_margin_other(st_ap, f_arrays)
    mat[:, _ANALOG_COL_INDEX["sc_gen_wsum_fmargin"]] = _per_formula_margin_other(sc_gen, f_arrays)
    mat[:, _ANALOG_COL_INDEX["rs_jac_wmean_fmargin"]] = _per_formula_margin_other(rs_jac, f_arrays)
    mat[:, _ANALOG_COL_INDEX["sub_ca_max_fmargin"]] = _per_formula_margin_other(sub_ca, f_arrays)
    mat[:, _ANALOG_COL_INDEX["sub_ac_max_fmargin"]] = _per_formula_margin_other(sub_ac, f_arrays)
    return mat


def analog_struct_feature_frame(
    candidates: Sequence[PooledCandidate | str],
    analogs: MoleculeAnalogs | Sequence[tuple[str, float]] | None = None,
    *,
    formula_groups: list[np.ndarray] | None = None,
    config: AnalogStructConfig | None = None,
    fingerprinter: StructureFingerprinter | None = None,
) -> pd.DataFrame:
    """Return `analog_struct_feature_matrix(...)` as a DataFrame with `ANALOG_STRUCT_COLS` (offline/online parity)."""
    mat = analog_struct_feature_matrix(
        candidates,
        analogs,
        formula_groups=formula_groups,
        config=config,
        fingerprinter=fingerprinter,
    )
    return pd.DataFrame(mat, columns=ANALOG_STRUCT_COLS)


def clear_structure_summary_cache() -> None:
    """Clear the pure-Python `structure_graph_summary` LRU cache (useful for clean cold benchmarks/tests)."""
    structure_graph_summary.cache_clear()


def structure_summary_cache_info() -> Any:
    """Expose `structure_graph_summary.cache_info()` for diagnostics and tests."""
    return structure_graph_summary.cache_info()
