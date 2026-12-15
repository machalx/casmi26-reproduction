
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import lru_cache
from itertools import islice
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import Field
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src.candidates.cross_arm_d_ranker import (
    BeamCandidateProvenance,
    CrossArmDRanker,
    extract_cross_arm_d_inputs,
)
from src.candidates.wide_v4_features import peak_evidence_prec_excl_net
from src.chem.adduct import HYDROGEN
from src.chem.attachment_relocation import attachment_relocations
from src.chem.connectivity_key import CONNECTIVITY_KEY_LENGTH, ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.fragment_crossover import crossed_structures_traced, parent_drawing
from src.chem.mass import exact_mass
from src.chem.regioisomers import ACTIVE_SHIFT_NAMES, RegioisomerEnumerator
from src.common.datamodels import FrozenModel
from src.decoder.base import BaseStructureJudge
from src.forward.atom_attribution import AtomAttribution, AtomResidualAttributor, UnexplainedPeak
from src.forward.datamodels import MatchConfig
from src.forward.ensemble_predictor import (
    EnsemblePeakResult,
    MeanSpectrumPredictor,
    ensemble_explained_by_peak,
    stitch_ensemble_peak_results,
)
from src.forward.forward_scorer import ForwardMatchScorer
from src.forward.predictor import FragmentGeneratorPredictor
from src.spectra.datamodels import Spectrum
from src.towers.base import BaseStructureScorer

RepairOperator = Literal["regioisomer", "attachment_relocation", "crossover"]
AuditedSource = Literal["base", "regioisomer", "attachment_relocation", "crossover"]

_HYDROGEN_SHIFTS = (-2, -1, 0, 1, 2)
_UNEXPLAINED_TOL_DA = 0.02
_UNEXPLAINED_TOL_PPM = 20.0
_PTABLE = Chem.GetPeriodicTable()

DEFAULT_WRITER_RELOCATIONS_CAP = 40
DEFAULT_WRITER_RELOCATIONS_MAX_LIB = 0.30
DEFAULT_WRITER_RELOCATIONS_MAX_HEAVY_ATOMS = 65


@lru_cache(maxsize=200_000)
def _fast_inchi_key(smiles: str) -> str | None:
    """Fast stereo-free InChIKey[:14] (~0.1 ms vs ~65 ms TautomerEnumerator on polyphenols) for pre-Stage-1 dedup."""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        Chem.RemoveStereochemistry(mol)
        ik = Chem.MolToInchiKey(mol)
        return ik[:CONNECTIVITY_KEY_LENGTH] if ik else None


class _FastInchiKeyer:
    """Drop-in fast keyer for pre-Stage-1 `crossed_structures` enumeration (exact tautomer dedup runs in Stage-1)."""

    def key(self, smiles: str) -> str | None:
        return _fast_inchi_key(smiles)


@lru_cache(maxsize=16)
def _cached_regio_enumerator(max_heavy_atoms: int, max_products_per_seed: int) -> RegioisomerEnumerator:
    return RegioisomerEnumerator(
        shift_names=ACTIVE_SHIFT_NAMES,
        max_heavy_atoms=max_heavy_atoms,
        max_products_per_seed=max_products_per_seed,
    )


class OptionZRepairConfig(FrozenModel):

    max_seeds: int = Field(default=5, ge=1, le=25)
    seed_diversity_tanimoto: float = Field(default=0.85, gt=0.0, le=1.0)

    enable_regioisomers: bool = True
    regio_max_per_seed: int = Field(default=60, ge=1, le=200)
    regio_max_total: int = Field(default=150, ge=1, le=300)
    regio_max_heavy_atoms: int = Field(default=65, ge=1)

    enable_attachment_relocations: bool = True
    att_reloc_max_per_seed: int = Field(default=35, ge=1, le=35)
    att_reloc_max_total: int = Field(default=150, ge=1, le=150)
    att_reloc_max_heavy_atoms: int = Field(default=65, ge=1)
    att_reloc_blind_order: bool = False

    enable_crossover: bool = True
    crossover_beam_k: int = Field(default=10, ge=1, le=50)
    crossover_pool_k: int = Field(default=15, ge=1, le=50)
    crossover_max_total: int = Field(default=100, ge=1, le=100)

    # Hard global budget across all repair operators.
    max_total_products: int = Field(default=300, ge=1, le=300)

    # Strict Option-Z Stage-1 Screen (FG-free: RTE/rtr-d2z + pt-fp-sep ONLY).
    stage1_top_k: int = Field(default=64, ge=1, le=300)
    stage1_fp_weight: float = Field(default=0.50, ge=0.0)

    # Fixed Untouched Stage-2 Final Auditor weights (pre-registered; zero dev tuning).
    stage2_fg_prec_weight: float = Field(default=0.30, ge=0.0)
    stage2_fg_excl_weight: float = Field(default=0.25, ge=0.0)
    stage2_dec_weight: float = Field(default=0.80, ge=0.0)
    stage2_dec_net_share: float = Field(default=0.60, ge=0.0, le=1.0)
    stage2_rte_weight: float = Field(default=0.25, ge=0.0)

    # Strict 3-Auditor Falsification Gate (Class-2 protection).
    falsify_min_delta_fg: float = 0.03
    falsify_min_delta_rte: float = 0.0
    falsify_min_delta_dec_net: float = 0.5


class RepairCandidate(FrozenModel):
    """One budgeted repair product emitted before Stage-1 screening."""

    connectivity_key: str
    smiles: str
    operator: RepairOperator
    parent_index: int = -1
    parent_smiles: str = ""
    priority: float = 0.0
    detail: str = ""
    cross_pair_type: str = ""
    cross_min_beam_rank: int = 99
    cross_min_pool_rank: int = 99
    cross_frag_balance: float | None = None


class Stage1ScreenedCandidate(FrozenModel):
    """One repair candidate surviving the FG-free Option-Z Stage-1 Screen (`<= 300 -> Top-64`)."""

    candidate: RepairCandidate
    rte_score: float
    fp_sep_score: float | None = None
    stage1_score: float


class AuditedCandidate(FrozenModel):
    """One candidate audited by the untouched Stage-2 Auditors (3-FG physics + echo-free ws-fp4)."""

    connectivity_key: str
    smiles: str
    source: AuditedSource
    fg_score: float | None = None
    fg_pred_prec: float | None = None
    fg_excl_net: float | None = None
    dec_spectra: float | None = None
    dec_formula: float | None = None
    dec_net: float | None = None
    rte_score: float
    fp_sep_score: float | None = None
    stage2_score: float
    pure_untouched_score: float
    passes_3auditor_falsification: bool = False


class Stage2BaseScores(FrozenModel):
    """Cached per-candidate Stage-2 modalities so `stage2_audit_untouched` skips redundant forward/judge/RTE calls."""

    fg_score: float | None = None
    fg_pred_prec: float | None = None
    fg_excl_net: float | None = None
    dec_spectra: float | None = None
    dec_formula: float | None = None
    rte_score: float | None = None
    fp_sep_score: float | None = None


class OptionZRepairResult(FrozenModel):
    """Full structured output of one molecule's Option-Z budgeted repair pass."""

    seeds: tuple[str, ...] = Field(default_factory=tuple)
    generated: tuple[RepairCandidate, ...] = Field(default_factory=tuple)
    stage1_top: tuple[Stage1ScreenedCandidate, ...] = Field(default_factory=tuple)
    audited: tuple[AuditedCandidate, ...] = Field(default_factory=tuple)
    operator_counts: dict[str, int] = Field(default_factory=dict)
    timing_ms: dict[str, float] = Field(default_factory=dict)
    # Per-scan `(given_spectra_per_scan, given_formula)` cached from Stage-2 `spectrum_log_probabilities`
    # so downstream `wide-v6` Arm-D scoring skips duplicate GPU judge passes on surviving crossovers.
    judge_per_scan: dict[str, tuple[tuple[float, ...], float]] = Field(default_factory=dict)


def _safe_z(values: np.ndarray, *, missing_fill: float = 0.0) -> np.ndarray:
    """Finite population z-score; non-finite entries map to `missing_fill` (zero NaNs guaranteed)."""
    arr = np.asarray(values, dtype=np.float64)
    if not len(arr):
        return np.zeros(0, dtype=np.float64)
    fin = np.isfinite(arr)
    if not fin.any():
        return np.full(len(arr), float(missing_fill), dtype=np.float64)
    mean = float(np.mean(arr[fin]))
    std = float(np.std(arr[fin]))
    if std <= 1e-8:
        out = np.zeros(len(arr), dtype=np.float64)
        out[~fin] = float(missing_fill)
        return out
    out = np.where(fin, (arr - mean) / std, float(missing_fill))
    return out


def select_diverse_seeds(
    candidate_smiles: Sequence[str],
    fingerprinter: StructureFingerprinter | None = None,
    *,
    max_seeds: int = 5,
    max_tanimoto: float = 0.85,
) -> list[str]:
    """Select up to `max_seeds` stereo-free canonical diverse seeds in priority order (backfilling if needed)."""
    if max_seeds <= 0 or not candidate_smiles:
        return []
    fp = fingerprinter or StructureFingerprinter(radius=2, size=2048)
    canonical_list: list[str] = []
    seen_canon: set[str] = set()
    for smi in candidate_smiles:
        drawing = parent_drawing(smi)
        if drawing is None:
            continue
        canon = drawing[0]
        if canon not in seen_canon:
            seen_canon.add(canon)
            canonical_list.append(canon)
    if len(canonical_list) <= max_seeds:
        return canonical_list

    chosen: list[str] = []
    chosen_fps: list = []
    deferred: list[str] = []
    for canon in canonical_list:
        cand_fp = fp.fingerprint(canon)
        if cand_fp is None:
            deferred.append(canon)
            continue
        if not chosen_fps or max(DataStructs.BulkTanimotoSimilarity(cand_fp, chosen_fps)) < max_tanimoto:
            chosen.append(canon)
            chosen_fps.append(cand_fp)
            if len(chosen) >= max_seeds:
                return chosen
        else:
            deferred.append(canon)
    for canon in deferred:
        if len(chosen) >= max_seeds:
            break
        chosen.append(canon)
    return chosen


def _atom_unit_masses(mol: Chem.Mol) -> np.ndarray:
    """Exact mass of each heavy atom plus its attached hydrogens so subset mass sums are O(1)."""
    masses = np.empty(mol.GetNumAtoms(), dtype=np.float64)
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        iso = atom.GetIsotope()
        z = atom.GetAtomicNum()
        heavy = _PTABLE.GetMassForIsotope(z, iso) if iso > 0 else _PTABLE.GetMostCommonIsotopeMass(z)
        masses[idx] = float(heavy) + float(atom.GetTotalNumHs()) * HYDROGEN
    return masses


def _precompute_single_bond_pieces(mol: Chem.Mol, atom_masses: np.ndarray) -> list[tuple[frozenset[int], float]]:
    """All 1-bond connected pieces `(atom_set, exact_mass)` of non-ring single bonds in `mol`."""
    pieces: list[tuple[frozenset[int], float]] = []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        cut = Chem.RWMol(mol)
        cut.RemoveBond(left, right)
        frags = Chem.GetMolFrags(cut)
        if len(frags) != 2:
            continue
        for frag in frags:
            aset = frozenset(frag)
            # Cutting one single bond turns a bond into 1 H conceptually; neutral fragment mass is sum(atom_masses).
            pieces.append((aset, float(atom_masses[list(frag)].sum())))
    return pieces


def _unexplained_match_bonus(
    branch_mass: float,
    old_idx: int,
    new_idx: int,
    parent_pieces: Sequence[tuple[frozenset[int], float]],
    unexplained: Sequence[UnexplainedPeak],
) -> float:
    """Soft bonus when moved branch neutral-loss or newly formed 1-bond fragment matches a top-3 unexplained peak."""
    if not unexplained:
        return 0.0
    # Newly created 1-bond fragment masses formed when moving branch_mass from old_idx to new_idx.
    new_frag_masses: list[float] = [branch_mass]
    for aset, pmass in parent_pieces:
        has_old = old_idx in aset
        has_new = new_idx in aset
        if has_new and not has_old:
            new_frag_masses.append(pmass + branch_mass)
        elif has_old and not has_new:
            rem = pmass - branch_mass
            if rem > 12.0:
                new_frag_masses.append(rem)

    matched_share = 0.0
    for peak in unexplained:
        tol = max(_UNEXPLAINED_TOL_DA, peak.mz * _UNEXPLAINED_TOL_PPM * 1e-6)
        hit = False
        # 1. Neutral-loss match: precursor - peak_mz ≈ branch_mass ± h * H
        if peak.neutral_loss > 0.0:
            for h in _HYDROGEN_SHIFTS:
                if abs((branch_mass + h * HYDROGEN) - peak.neutral_loss) <= tol:
                    hit = True
                    break
        # 2. Newly formed fragment ion match: frag_mass + carrier + h * H ≈ peak.mz
        if not hit:
            for fmass in new_frag_masses:
                base_mz = fmass + peak.carrier_mass
                for h in _HYDROGEN_SHIFTS:
                    if abs((base_mz + h * HYDROGEN) - peak.mz) <= tol:
                        hit = True
                        break
                if hit:
                    break
        if hit:
            matched_share += float(peak.measured_share)
    return 0.50 * matched_share


def prioritized_attachment_relocations(
    smiles: str,
    attribution: AtomAttribution | None,
    *,
    parent_index: int = 0,
    max_products: int = 35,
    max_heavy_atoms: int = 65,
    exclude_keys: Collection[str] = (),
    keyer: ConnectivityKeyer | None = None,
    blind_order: bool = False,
) -> list[RepairCandidate]:
    """Soft-prioritized single-bond `attachment_relocations` (`<= 35/seed`), NEVER hard-masking bottom atoms.

    Wraps `src.chem.attachment_relocation.attachment_relocations` semantics on canonical stereo-free `parent_drawing`.
    When `blind_order=False` and `attribution` aligns with `canonical`, scores each relocation by:
        0.50 * mean(err[old], err[keep]) + 0.35 * mean(err[branch]) + 0.15 * err[new] + unexp_peak_bonus
    where `err(v) = 1 - r(v)`. Every valid relocation remains eligible before the top-`max_products` cap.
    """
    if max_products <= 0:
        return []
    drawing = parent_drawing(smiles)
    if drawing is None:
        return []
    canonical, formula = drawing
    with rdBase.BlockLogs():
        original = Chem.MolFromSmiles(canonical)
    if original is None or original.GetNumAtoms() == 0 or original.GetNumHeavyAtoms() > max_heavy_atoms:
        return []

    key_fn = keyer.key if keyer is not None else _fast_inchi_key
    excluded = set(exclude_keys)
    seed_ck = key_fn(canonical)
    if seed_ck:
        excluded.add(seed_ck)

    if blind_order or attribution is None:
        raw_products = sorted(attachment_relocations(canonical))
        chosen: list[RepairCandidate] = []
        seen_cks: set[str] = set()
        for prod_smiles in raw_products:
            ck = key_fn(prod_smiles)
            if not ck or ck in excluded or ck in seen_cks:
                continue
            seen_cks.add(ck)
            chosen.append(
                RepairCandidate(
                    connectivity_key=ck,
                    smiles=prod_smiles,
                    operator="attachment_relocation",
                    parent_index=parent_index,
                    parent_smiles=canonical,
                    priority=0.0,
                    detail="blind_order",
                )
            )
            if len(chosen) >= max_products:
                break
        return chosen

    n_atoms = original.GetNumAtoms()
    if attribution.atom_count == n_atoms and len(attribution.atom_error) == n_atoms:
        err = np.asarray(attribution.atom_error, dtype=np.float64)
        err = np.where(np.isfinite(err), np.clip(err, 0.0, 1.0), 0.5)
    else:
        err = np.full(n_atoms, 0.5, dtype=np.float64)

    unexplained = attribution.unexplained_peaks
    atom_masses = _atom_unit_masses(original)
    parent_pieces = _precompute_single_bond_pieces(original, atom_masses) if unexplained else ()

    best_by_smiles: dict[str, float] = {}
    with rdBase.BlockLogs():
        for bond in original.GetBonds():
            if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            cut = Chem.RWMol(original)
            cut.RemoveBond(left, right)
            pieces = Chem.GetMolFrags(cut)
            if len(pieces) != 2:
                continue
            for old, keep in ((left, right), (right, left)):
                anchor = pieces[0] if old in pieces[0] else pieces[1]
                branch = pieces[1] if old in pieces[0] else pieces[0]
                branch_err = float(np.mean(err[list(branch)]))
                attach_err = 0.5 * (float(err[old]) + float(err[keep]))
                branch_mass = float(atom_masses[list(branch)].sum())
                for new in anchor:
                    if new == old or original.GetAtomWithIdx(new).GetTotalNumHs() == 0:
                        continue
                    candidate = Chem.RWMol(cut)
                    candidate.AddBond(keep, new, Chem.BondType.SINGLE)
                    if Chem.SanitizeMol(candidate, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
                        continue
                    if CalcMolFormula(candidate) != formula:
                        continue
                    prod_smiles = Chem.MolToSmiles(candidate)
                    if prod_smiles == canonical or "." in prod_smiles:
                        continue
                    atom_prio = 0.50 * attach_err + 0.35 * branch_err + 0.15 * float(err[new])
                    bonus = _unexplained_match_bonus(branch_mass, old, new, parent_pieces, unexplained)
                    score = float(atom_prio + bonus)
                    prev = best_by_smiles.get(prod_smiles)
                    if prev is None or score > prev:
                        best_by_smiles[prod_smiles] = score

    ordered = sorted(best_by_smiles.items(), key=lambda item: (-item[1], item[0]))
    chosen = []
    seen_cks = set()
    for prod_smiles, score in ordered:
        ck = key_fn(prod_smiles)
        if not ck or ck in excluded or ck in seen_cks:
            continue
        seen_cks.add(ck)
        chosen.append(
            RepairCandidate(
                connectivity_key=ck,
                smiles=prod_smiles,
                operator="attachment_relocation",
                parent_index=parent_index,
                parent_smiles=canonical,
                priority=float(score),
                detail="rv_prioritized",
            )
        )
        if len(chosen) >= max_products:
            break
    return chosen


def _allocate_budgeted_lists(
    op_lists: Mapping[RepairOperator, list[RepairCandidate]],
    *,
    max_total: int,
) -> list[RepairCandidate]:
    """Combine operator candidate lists under global `max_total <= 300` via fair reserved-quota + spill."""
    active_ops: list[RepairOperator] = [op for op, items in op_lists.items() if items]
    if not active_ops or max_total <= 0:
        return []
    total_avail = sum(len(op_lists[op]) for op in active_ops)
    if total_avail <= max_total:
        out: list[RepairCandidate] = []
        for op in active_ops:
            out.extend(op_lists[op])
        return out

    # Reserved shares matching (100 regio, 120 att_reloc, 80 crossover) when all 3 are active.
    base_weights: dict[RepairOperator, float] = {
        "regioisomer": 100.0,
        "attachment_relocation": 120.0,
        "crossover": 80.0,
    }
    w_sum = sum(base_weights[op] for op in active_ops)
    takes: dict[RepairOperator, int] = {
        op: min(len(op_lists[op]), int(max_total * base_weights[op] / w_sum)) for op in active_ops
    }
    remaining = max_total - sum(takes.values())
    # Distribute leftover slots deterministically round-robin across operators with spare candidates.
    while remaining > 0:
        progressed = False
        for op in active_ops:
            if takes[op] < len(op_lists[op]):
                takes[op] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break
    out = []
    for op in active_ops:
        out.extend(op_lists[op][: takes[op]])
    return out


def generate_budgeted_repairs(
    *,
    arm_d_smiles: Sequence[str],
    pool_smiles: Sequence[str] = (),
    attributions_by_canonical: Mapping[str, AtomAttribution | None] | None = None,
    exclude_keys: Collection[str] = (),
    config: OptionZRepairConfig | None = None,
    keyer: ConnectivityKeyer | None = None,
    fingerprinter: StructureFingerprinter | None = None,
) -> tuple[list[str], list[RepairCandidate], dict[str, int]]:
    """Run the strictly budgeted (`<= 300/mol`) single-pass repair suite across diverse top Arm-D seeds.

    Uses fast stereo-free InChIKey[:14] during enumeration (~0.1 ms/mol vs ~65 ms TautomerEnumerator on
    polyphenols), matching `RegioisomerCandidateGenerator`; exact tautomer-canonical deduplication via
    `ConnectivityKeyer` runs in `stage1_screen_fg_free` on the top survivors only.
    """
    cfg = config or OptionZRepairConfig()
    _ = keyer  # Exact tautomer dedup runs in Stage-1 on top survivors.
    fast_keyer = _FastInchiKeyer()
    attr_map = attributions_by_canonical or {}
    seeds = select_diverse_seeds(
        arm_d_smiles,
        fingerprinter,
        max_seeds=cfg.max_seeds,
        max_tanimoto=cfg.seed_diversity_tanimoto,
    )

    excluded: set[str] = set(exclude_keys)
    seed_pairs: list[tuple[str, str]] = []
    for smi in seeds:
        ck = _fast_inchi_key(smi)
        if ck:
            excluded.add(ck)
            seed_pairs.append((ck, smi))

    # Operator 1: RegioisomerEnumerator (v2 6 shifts, top-5 diverse seeds).
    regio_candidates: list[RepairCandidate] = []
    if cfg.enable_regioisomers and seed_pairs:
        enumerator = _cached_regio_enumerator(cfg.regio_max_heavy_atoms, cfg.regio_max_per_seed)
        per_seed_regio: list[list[RepairCandidate]] = []
        regio_seen = set(excluded)
        for p_idx, (p_key, p_smi) in enumerate(seed_pairs):
            raw = enumerator.enumerate_for_seed(
                p_smi,
                parent_index=p_idx,
                parent_key=p_key,
                exclude_keys=regio_seen,
            )
            bucket: list[RepairCandidate] = []
            for rank_i, item in enumerate(raw):
                ck = item.structure_key[:CONNECTIVITY_KEY_LENGTH]
                if not ck or ck in regio_seen:
                    continue
                regio_seen.add(ck)
                bucket.append(
                    RepairCandidate(
                        connectivity_key=ck,
                        smiles=item.smiles,
                        operator="regioisomer",
                        parent_index=p_idx,
                        parent_smiles=p_smi,
                        priority=float(-rank_i),
                        detail=item.shift_name,
                    )
                )
            per_seed_regio.append(bucket)
        # Round-robin across seeds up to `regio_max_total` so seed #0 never starves seeds #1..4.
        offsets = [0] * len(per_seed_regio)
        while len(regio_candidates) < cfg.regio_max_total:
            progressed = False
            for s_idx, bucket in enumerate(per_seed_regio):
                pos = offsets[s_idx]
                if pos < len(bucket):
                    regio_candidates.append(bucket[pos])
                    offsets[s_idx] = pos + 1
                    progressed = True
                    if len(regio_candidates) >= cfg.regio_max_total:
                        break
            if not progressed:
                break
        for cand in regio_candidates:
            excluded.add(cand.connectivity_key)

    # Operator 2: r(v)-soft-prioritized attachment_relocations (<= 35/seed, <= 150 total).
    att_candidates: list[RepairCandidate] = []
    if cfg.enable_attachment_relocations and seed_pairs:
        per_seed_att: list[list[RepairCandidate]] = []
        att_seen = set(excluded)
        for p_idx, (_, p_smi) in enumerate(seed_pairs):
            attr = attr_map.get(p_smi)
            seed_items = prioritized_attachment_relocations(
                p_smi,
                attr,
                parent_index=p_idx,
                max_products=cfg.att_reloc_max_per_seed,
                max_heavy_atoms=cfg.att_reloc_max_heavy_atoms,
                exclude_keys=att_seen,
                keyer=None,
                blind_order=cfg.att_reloc_blind_order,
            )
            for item in seed_items:
                att_seen.add(item.connectivity_key)
            per_seed_att.append(seed_items)
        # Round-robin across seeds up to `att_reloc_max_total` (<= 150), strictly preserving `<= 35/seed`.
        offsets = [0] * len(per_seed_att)
        while len(att_candidates) < cfg.att_reloc_max_total:
            progressed = False
            for s_idx, bucket in enumerate(per_seed_att):
                pos = offsets[s_idx]
                if pos < len(bucket):
                    att_candidates.append(bucket[pos])
                    offsets[s_idx] = pos + 1
                    progressed = True
                    if len(att_candidates) >= cfg.att_reloc_max_total:
                        break
            if not progressed:
                break
        for cand in att_candidates:
            excluded.add(cand.connectivity_key)

    # Operator 3: Tight `beam10 x pool15` 1-bond crossover (capped at <= 100 products).
    cross_candidates: list[RepairCandidate] = []
    if cfg.enable_crossover and (arm_d_smiles or pool_smiles):
        beam_slice = list(arm_d_smiles[: cfg.crossover_beam_k])
        pool_slice = list(pool_smiles[: cfg.crossover_pool_k])
        formulas: set[str] = set()
        for smi in (*beam_slice, *pool_slice):
            drawing = parent_drawing(smi)
            if drawing is not None:
                formulas.add(drawing[1])
        if formulas:
            cross_seen = set(excluded)
            for idx, crossed in enumerate(
                islice(
                    crossed_structures_traced(beam_slice, pool_slice, formulas, fast_keyer),
                    cfg.crossover_max_total * 4,
                )
            ):
                smi = crossed.smiles
                ck = _fast_inchi_key(smi)
                if not ck or ck in cross_seen:
                    continue
                cross_seen.add(ck)
                cross_candidates.append(
                    RepairCandidate(
                        connectivity_key=ck,
                        smiles=smi,
                        operator="crossover",
                        parent_index=-1,
                        parent_smiles="",
                        priority=float(-idx),
                        detail="beam10xpool15",
                        cross_pair_type=crossed.pair_type,
                        cross_min_beam_rank=crossed.min_beam_rank,
                        cross_min_pool_rank=crossed.min_pool_rank,
                        cross_frag_balance=crossed.frag_balance,
                    )
                )
                if len(cross_candidates) >= cfg.crossover_max_total:
                    break

    combined = _allocate_budgeted_lists(
        {
            "regioisomer": regio_candidates,
            "attachment_relocation": att_candidates,
            "crossover": cross_candidates,
        },
        max_total=cfg.max_total_products,
    )
    counts = {
        "regioisomer": sum(c.operator == "regioisomer" for c in combined),
        "attachment_relocation": sum(c.operator == "attachment_relocation" for c in combined),
        "crossover": sum(c.operator == "crossover" for c in combined),
        "total": len(combined),
    }
    return seeds, combined, counts


def generate_writer_relocation_candidates(
    spectra: Sequence[Spectrum],
    writer_beam_smiles: Sequence[str],
    *,
    top_k: int = 10,
    cap: int = DEFAULT_WRITER_RELOCATIONS_CAP,
    max_lib: float | None = None,
    max_lib_threshold: float = DEFAULT_WRITER_RELOCATIONS_MAX_LIB,
    exclude_keys: Collection[str] = (),
    rte_scorer: BaseStructureScorer | None = None,
    fp_sep_scorer: BaseStructureScorer | None = None,
    fp_weight: float = 0.50,
    keyer: ConnectivityKeyer | None = None,
    max_heavy_atoms: int = DEFAULT_WRITER_RELOCATIONS_MAX_HEAVY_ATOMS,
    max_raw_per_seed: int = 80,
    max_raw_total: int = 400,
    mass_and_rules_filter: Callable[[Sequence[RepairCandidate]], Sequence[RepairCandidate]] | None = None,
) -> list[Stage1ScreenedCandidate]:
    if top_k <= 0 or cap <= 0 or not writer_beam_smiles:
        return []
    if max_lib is not None and math.isfinite(max_lib) and max_lib >= max_lib_threshold:
        return []

    excluded: set[str] = set(exclude_keys)
    seeds: list[str] = []
    seen_seed_canon: set[str] = set()
    for smi in writer_beam_smiles:
        if len(seeds) >= top_k:
            break
        drawing = parent_drawing(smi)
        if drawing is None:
            continue
        canonical = drawing[0]
        if canonical in seen_seed_canon:
            continue
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(canonical)
        if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumHeavyAtoms() > max_heavy_atoms:
            continue
        seen_seed_canon.add(canonical)
        seeds.append(canonical)
        fast_ck = _fast_inchi_key(canonical)
        if fast_ck:
            excluded.add(fast_ck)
        if keyer is not None:
            exact_ck = keyer.key(canonical)
            if exact_ck:
                excluded.add(exact_ck)

    if not seeds:
        return []

    # Collect per-seed unique relocations and multi-seed consensus counts deterministically.
    by_fast_ck: dict[str, tuple[str, int, str, int]] = {}  # ck -> (smiles, first_seed_idx, parent_smi, seed_hits)
    per_seed_keys: list[list[str]] = []
    for s_idx, seed_smi in enumerate(seeds):
        seed_bucket: list[str] = []
        seen_in_seed: set[str] = set()
        for prod_smi in sorted(attachment_relocations(seed_smi)):
            if "." in prod_smi:
                continue
            fast_ck = _fast_inchi_key(prod_smi)
            if not fast_ck or fast_ck in excluded or fast_ck in seen_in_seed:
                continue
            seen_in_seed.add(fast_ck)
            prev = by_fast_ck.get(fast_ck)
            if prev is None:
                by_fast_ck[fast_ck] = (prod_smi, s_idx, seed_smi, 1)
            else:
                by_fast_ck[fast_ck] = (prev[0], prev[1], prev[2], prev[3] + 1)
            if len(seed_bucket) < max_raw_per_seed:
                seed_bucket.append(fast_ck)
        per_seed_keys.append(seed_bucket)

    if not by_fast_ck:
        return []

    # Prioritize multi-seed consensus relocations first, then round-robin across seeds up to `max_raw_total`.
    ordered_cks: list[str] = []
    picked: set[str] = set()
    consensus = sorted(
        (ck for ck, entry in by_fast_ck.items() if entry[3] >= 2),
        key=lambda ck: (-by_fast_ck[ck][3], by_fast_ck[ck][1], ck),
    )
    for ck in consensus:
        if len(ordered_cks) >= max_raw_total:
            break
        picked.add(ck)
        ordered_cks.append(ck)

    offsets = [0] * len(per_seed_keys)
    while len(ordered_cks) < max_raw_total:
        progressed = False
        for s_idx, bucket in enumerate(per_seed_keys):
            while offsets[s_idx] < len(bucket) and bucket[offsets[s_idx]] in picked:
                offsets[s_idx] += 1
            if offsets[s_idx] < len(bucket):
                ck = bucket[offsets[s_idx]]
                offsets[s_idx] += 1
                picked.add(ck)
                ordered_cks.append(ck)
                progressed = True
                if len(ordered_cks) >= max_raw_total:
                    break
        if not progressed:
            break

    candidates: list[RepairCandidate] = []
    for ck in ordered_cks:
        prod_smi, p_idx, p_smi, hits = by_fast_ck[ck]
        if exact_mass(prod_smi) is None:
            continue
        candidates.append(
            RepairCandidate(
                connectivity_key=ck,
                smiles=prod_smi,
                operator="attachment_relocation",
                parent_index=p_idx,
                parent_smiles=p_smi,
                priority=float(hits),
                detail="writer_beam_reloc",
            )
        )

    if mass_and_rules_filter is not None and candidates:
        candidates = list(mass_and_rules_filter(candidates))
    if not candidates:
        return []

    if rte_scorer is not None:
        screen_cfg = OptionZRepairConfig(stage1_top_k=min(cap, 300), stage1_fp_weight=fp_weight)
        return stage1_screen_fg_free(
            spectra,
            candidates,
            rte_scorer=rte_scorer,
            fp_sep_scorer=fp_sep_scorer,
            config=screen_cfg,
            keyer=keyer,
            exclude_keys=excluded,
        )

    # Deterministic scorer-free fallback (used only when no RTE scorer is supplied).
    screened: list[Stage1ScreenedCandidate] = []
    seen_cks: set[str] = set(excluded)
    for cand in candidates:
        ck = keyer.key(cand.smiles) if keyer is not None else cand.connectivity_key
        if not ck or ck in seen_cks:
            continue
        seen_cks.add(ck)
        if ck != cand.connectivity_key:
            cand = cand.model_copy(update={"connectivity_key": ck})
        screened.append(
            Stage1ScreenedCandidate(
                candidate=cand,
                rte_score=0.0,
                fp_sep_score=None,
                stage1_score=float(cand.priority),
            )
        )
        if len(screened) >= cap:
            break
    return screened


def stage1_screen_fg_free(
    spectra: Sequence[Spectrum],
    candidates: Sequence[RepairCandidate],
    *,
    rte_scorer: BaseStructureScorer,
    fp_sep_scorer: BaseStructureScorer | None = None,
    config: OptionZRepairConfig | None = None,
    keyer: ConnectivityKeyer | None = None,
    exclude_keys: Collection[str] = (),
) -> list[Stage1ScreenedCandidate]:
    """Strict Option-Z Stage-1 Screen (`<= 300 -> Top-64`): ONLY `RTE/rtr-d2z` + `pt-fp-sep`, ZERO FG!

    When `keyer` is provided, resolves exact tautomer-canonical `ConnectivityKeyer` keys ONLY on the top
    ranked survivors (avoiding O(300) polyphenol tautomer canonicalization during enumeration).
    """
    cfg = config or OptionZRepairConfig()
    if not candidates:
        return []
    smiles = [c.smiles for c in candidates]
    rte_raw = np.asarray(rte_scorer.scores(spectra, smiles), dtype=np.float64)
    if len(rte_raw) != len(candidates):
        raise ValueError(f"rte_scorer returned {len(rte_raw)} scores for {len(candidates)} candidates")
    rte_fin = np.isfinite(rte_raw)
    z_rte = _safe_z(rte_raw, missing_fill=-1e6)

    fp_raw: np.ndarray | None = None
    if fp_sep_scorer is not None:
        fp_raw = np.asarray(fp_sep_scorer.scores(spectra, smiles), dtype=np.float64)
        if len(fp_raw) != len(candidates):
            raise ValueError(f"fp_sep_scorer returned {len(fp_raw)} scores for {len(candidates)} candidates")
        z_fp = _safe_z(fp_raw, missing_fill=0.0)
        stage1 = np.where(rte_fin, z_rte + cfg.stage1_fp_weight * z_fp, -1e6 + cfg.stage1_fp_weight * z_fp)
    else:
        stage1 = z_rte

    stage1 = np.where(np.isfinite(stage1), stage1, -1e6)
    safe_rte = np.where(rte_fin, rte_raw, -1e9)

    order = sorted(
        range(len(candidates)),
        key=lambda i: (-float(stage1[i]), -float(safe_rte[i]), candidates[i].connectivity_key, candidates[i].smiles),
    )
    screened: list[Stage1ScreenedCandidate] = []
    seen_cks: set[str] = set(exclude_keys)
    for i in order:
        cand = candidates[i]
        if keyer is not None:
            ck = keyer.key(cand.smiles)
            if not ck or ck in seen_cks:
                continue
            if ck != cand.connectivity_key:
                cand = cand.model_copy(update={"connectivity_key": ck})
        else:
            ck = cand.connectivity_key
            if not ck or ck in seen_cks:
                continue
        seen_cks.add(ck)
        fp_val = float(fp_raw[i]) if (fp_raw is not None and np.isfinite(fp_raw[i])) else None
        rte_val = float(rte_raw[i]) if rte_fin[i] else 0.0
        screened.append(
            Stage1ScreenedCandidate(
                candidate=cand,
                rte_score=rte_val,
                fp_sep_score=fp_val,
                stage1_score=float(stage1[i]),
            )
        )
        if len(screened) >= cfg.stage1_top_k:
            break
    return screened


def _forward_scores_prec_excl(
    predictor: ForwardMatchScorer | FragmentGeneratorPredictor | MeanSpectrumPredictor,
    fg_config: MatchConfig,
    spectra: Sequence[Spectrum],
    smiles: Sequence[str],
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, EnsemblePeakResult | None]:
    """Compute `(fg_scores, fg_pred_prec, fg_excl_net, ens_peak_result)` in a single forward pass."""
    n = len(smiles)
    nan_arr = np.full(n, np.nan, dtype=np.float64)
    if not smiles or not spectra:
        return None, nan_arr, nan_arr.copy(), None
    ens_res: EnsemblePeakResult | None = None
    if isinstance(predictor, ForwardMatchScorer):
        if isinstance(predictor.predictor, MeanSpectrumPredictor) and predictor.fallback_predictor is None:
            ens_res = ensemble_explained_by_peak(predictor.predictor, fg_config, spectra, smiles)
            scores, ev = ens_res.scores, ens_res.evidence
        else:
            scores, ev = predictor.explained_by_peak(spectra, smiles)
    elif isinstance(predictor, MeanSpectrumPredictor):
        ens_res = ensemble_explained_by_peak(predictor, fg_config, spectra, smiles)
        scores, ev = ens_res.scores, ens_res.evidence
    else:
        scorer = ForwardMatchScorer(predictor, fg_config)
        scores, ev = scorer.explained_by_peak(spectra, smiles)
    if scores is None or ev is None:
        return None, nan_arr, nan_arr.copy(), ens_res
    prec, excl = peak_evidence_prec_excl_net(scores, ev)
    return np.asarray(scores, dtype=np.float64), prec, excl, ens_res


def _slice_ensemble_peak_result(ens_res: EnsemblePeakResult | None, n_slate: int) -> EnsemblePeakResult | None:
    if ens_res is None or ens_res.scores is None or len(ens_res.scores) <= n_slate:
        return ens_res
    ev = ens_res.evidence
    sliced_ev = (
        ev.model_copy(
            update={
                "landed": tuple(arr[:n_slate] for arr in ev.landed),
                "generated": ev.generated[:n_slate],
            }
        )
        if ev is not None
        else None
    )
    return EnsemblePeakResult(
        scores=ens_res.scores[:n_slate],
        evidence=sliced_ev,
        member_scores=tuple(m[:n_slate] if m is not None else None for m in ens_res.member_scores),
        min_scores=ens_res.min_scores[:n_slate] if ens_res.min_scores is not None else None,
        spread_scores=ens_res.spread_scores[:n_slate] if ens_res.spread_scores is not None else None,
    )


def stage2_audit_untouched(
    spectra: Sequence[Spectrum],
    base_candidates: Sequence[tuple[str, str]],
    repair_candidates: Sequence[Stage1ScreenedCandidate],
    *,
    fg_predictor: ForwardMatchScorer | FragmentGeneratorPredictor | MeanSpectrumPredictor,
    ws_judge: BaseStructureJudge,
    rte_scorer: BaseStructureScorer,
    fp_sep_scorer: BaseStructureScorer | None = None,
    fg_config: MatchConfig | None = None,
    config: OptionZRepairConfig | None = None,
    falsification_ref_smiles: str | None = None,
    cross_ranker: CrossArmDRanker | None = None,
    beam_provenance: Mapping[str, BeamCandidateProvenance] | None = None,
    pool_smiles: Sequence[str] = (),
    precomputed_base_by_smiles: Mapping[str, Stage2BaseScores] | None = None,
    precomputed_base_ens: tuple[Sequence[str], EnsemblePeakResult] | None = None,
    judge_per_scan_out: dict[str, tuple[tuple[float, ...], float]] | None = None,
) -> list[AuditedCandidate]:
    """Untouched Stage-2 Final Auditor: 3-FG Physics (`w=0.0` fallback + `fg_pred_prec` + `fg_excl_net`) + Echo-Free
    `ws-fp4` multi-scan LLR (`dec_net`) + Strict 3-Auditor Falsification (`ΔFG > 0.03, ΔRTE > 0, ΔDecNet > 0.5`).

    When `cross_ranker` is provided, replaces the hand-coded Stage-2 score with the calibrated Option-Z
    `CrossArmDRanker` score (`pure_untouched_score` remains preserved on every `AuditedCandidate`)."""
    cfg = config or OptionZRepairConfig()
    match_cfg = (
        fg_config if fg_config is not None else MatchConfig(nondirect_condition_weight=0.0, peak_weight_cap=None)
    )

    # Assemble deduplicated slate: base candidates first, then Stage-1 repair survivors.
    slate_keys: list[str] = []
    slate_smiles: list[str] = []
    slate_sources: list[AuditedSource] = []
    cross_prov: dict[str, tuple[str, int, int, float | None]] = {}
    seen_cks: set[str] = set()
    pre_rte: dict[int, float] = {}
    pre_fp: dict[int, float | None] = {}

    for ck, smi in base_candidates:
        if not ck or ck in seen_cks:
            continue
        seen_cks.add(ck)
        slate_keys.append(ck)
        slate_smiles.append(smi)
        slate_sources.append("base")

    for item in repair_candidates:
        ck = item.candidate.connectivity_key
        if not ck or ck in seen_cks:
            continue
        seen_cks.add(ck)
        pos = len(slate_keys)
        slate_keys.append(ck)
        slate_smiles.append(item.candidate.smiles)
        slate_sources.append(item.candidate.operator)
        pre_rte[pos] = item.rte_score
        pre_fp[pos] = item.fp_sep_score
        if item.candidate.operator == "crossover":
            cross_prov[ck] = (
                item.candidate.cross_pair_type or "other",
                item.candidate.cross_min_beam_rank,
                item.candidate.cross_min_pool_rank,
                item.candidate.cross_frag_balance,
            )

    n_slate = len(slate_smiles)
    if n_slate == 0:
        return []

    # Optional external reference (e.g. Class-2 incumbent leader) scored in the exact same batch for apples-to-apples
    # ΔFG / ΔRTE / ΔDecNet falsification checks without entering the returned slate.
    extra_ref = falsification_ref_smiles is not None and falsification_ref_smiles not in slate_smiles
    batch_smiles = [*slate_smiles, falsification_ref_smiles] if extra_ref else list(slate_smiles)
    n_batch = len(batch_smiles)
    pre_map = precomputed_base_by_smiles or {}
    base_ens_idx: dict[str, int] = (
        {smi: r_idx for r_idx, smi in enumerate(precomputed_base_ens[0])}
        if precomputed_base_ens is not None and precomputed_base_ens[1].scores is not None
        else {}
    )
    need_ens_cache = cross_ranker is not None and precomputed_base_ens is not None

    fg_arr = np.full(n_batch, np.nan, dtype=np.float64)
    prec_all = np.full(n_batch, np.nan, dtype=np.float64)
    excl_all = np.full(n_batch, np.nan, dtype=np.float64)
    dec_spec_all = np.full(n_batch, np.nan, dtype=np.float64)
    dec_form_all = np.full(n_batch, np.nan, dtype=np.float64)
    rte_all = np.full(n_batch, np.nan, dtype=np.float64)
    fp_all = np.full(n_batch, np.nan, dtype=np.float64)

    need_fg_pos: list[int] = []
    need_dec_pos: list[int] = []
    need_rte_pos: list[int] = []
    need_fp_pos: list[int] = []
    ens_hit_rows: list[int | None] = [None] * n_batch
    ens_miss_rows: list[int | None] = [None] * n_batch

    for i, smi in enumerate(batch_smiles):
        cached = pre_map.get(smi)
        has_pre_fg = (
            cached is not None
            and cached.fg_score is not None
            and cached.fg_pred_prec is not None
            and cached.fg_excl_net is not None
            and (not need_ens_cache or smi in base_ens_idx)
        )
        if has_pre_fg and cached is not None:
            fg_arr[i] = float(cached.fg_score)  # type: ignore[arg-type]
            prec_all[i] = float(cached.fg_pred_prec)  # type: ignore[arg-type]
            excl_all[i] = float(cached.fg_excl_net)  # type: ignore[arg-type]
            if smi in base_ens_idx:
                ens_hit_rows[i] = base_ens_idx[smi]
        else:
            ens_miss_rows[i] = len(need_fg_pos)
            need_fg_pos.append(i)

        if cached is not None and cached.dec_spectra is not None and cached.dec_formula is not None:
            dec_spec_all[i] = float(cached.dec_spectra)
            dec_form_all[i] = float(cached.dec_formula)
        else:
            need_dec_pos.append(i)

        if i in pre_rte:
            rte_all[i] = pre_rte[i]
        elif cached is not None and cached.rte_score is not None:
            rte_all[i] = float(cached.rte_score)
        else:
            need_rte_pos.append(i)

        if i in pre_fp:
            if pre_fp[i] is not None:
                fp_all[i] = float(pre_fp[i])  # type: ignore[arg-type]
        elif cached is not None and cached.fp_sep_score is not None:
            fp_all[i] = float(cached.fp_sep_score)
        else:
            need_fp_pos.append(i)

    miss_ens: EnsemblePeakResult | None = None
    if need_fg_pos:
        fg_miss, prec_miss, excl_miss, miss_ens = _forward_scores_prec_excl(
            fg_predictor, match_cfg, spectra, [batch_smiles[i] for i in need_fg_pos]
        )
        for loc, pos in enumerate(need_fg_pos):
            if fg_miss is not None:
                fg_arr[pos] = float(fg_miss[loc])
            prec_all[pos] = float(prec_miss[loc])
            excl_all[pos] = float(excl_miss[loc])
    fg_all: np.ndarray | None = fg_arr if np.isfinite(fg_arr).any() else None

    ens_res: EnsemblePeakResult | None
    if precomputed_base_ens is not None:
        ens_res = stitch_ensemble_peak_results(precomputed_base_ens[1], miss_ens, ens_hit_rows, ens_miss_rows)
    elif not pre_map or len(need_fg_pos) == n_batch:
        ens_res = miss_ens
    else:
        ens_res = None

    if need_dec_pos:
        dec_smiles = [batch_smiles[i] for i in need_dec_pos]
        net_cfg = getattr(getattr(ws_judge, "network", None), "config", None)
        can_use_per_scan = (
            bool(spectra)
            and hasattr(ws_judge, "spectrum_log_probabilities")
            and getattr(net_cfg, "spectra_per_reading", 1) == 1
        )
        sp_mat: np.ndarray | None = None
        if can_use_per_scan:
            raw_sp = np.asarray(ws_judge.spectrum_log_probabilities(spectra, dec_smiles), dtype=np.float64)
            if raw_sp.ndim == 2 and raw_sp.shape == (len(spectra) + 1, len(dec_smiles)):
                sp_mat = raw_sp
        if sp_mat is not None:
            spec_means = sp_mat[:-1].mean(axis=0)
            form_vals = sp_mat[-1]
            for loc, pos in enumerate(need_dec_pos):
                gs_val = float(spec_means[loc])
                gf_val = float(form_vals[loc])
                dec_spec_all[pos] = gs_val if np.isfinite(gs_val) else np.nan
                dec_form_all[pos] = gf_val if np.isfinite(gf_val) else np.nan
                if judge_per_scan_out is not None:
                    judge_per_scan_out[dec_smiles[loc]] = (
                        tuple(float(v) for v in sp_mat[:-1, loc]),
                        gf_val,
                    )
        else:
            dec_lp = ws_judge.log_probabilities(spectra, dec_smiles)
            for loc, pos in enumerate(need_dec_pos):
                gs = dec_lp.given_spectra[loc]
                gf = dec_lp.given_formula[loc]
                dec_spec_all[pos] = np.nan if gs is None else float(gs)
                dec_form_all[pos] = np.nan if gf is None else float(gf)
    dec_net_all = dec_spec_all - dec_form_all

    # Score RTE for any base/ref entries not already scored in Stage-1 (same scorer, identical scale).
    if need_rte_pos:
        scored_rte = np.asarray(rte_scorer.scores(spectra, [batch_smiles[i] for i in need_rte_pos]), dtype=np.float64)
        for loc, pos in enumerate(need_rte_pos):
            rte_all[pos] = float(scored_rte[loc])

    if fp_sep_scorer is not None and need_fp_pos:
        scored_fp = np.asarray(fp_sep_scorer.scores(spectra, [batch_smiles[i] for i in need_fp_pos]), dtype=np.float64)
        for loc, pos in enumerate(need_fp_pos):
            fp_all[pos] = float(scored_fp[loc])

    # Slice strictly to slate items for within-slate z-scoring (external ref never perturbs slate normalization).
    ens_res_s = _slice_ensemble_peak_result(ens_res, n_slate)
    fg_s = fg_all[:n_slate] if fg_all is not None else np.full(n_slate, np.nan, dtype=np.float64)
    if pre_map and ens_res_s is not None and ens_res_s.scores is not None and ens_res_s.evidence is not None:
        prec_s, excl_s = peak_evidence_prec_excl_net(ens_res_s.scores, ens_res_s.evidence)
    else:
        prec_s = prec_all[:n_slate]
        excl_s = excl_all[:n_slate]
    dec_spec_s = dec_spec_all[:n_slate]
    dec_form_s = dec_form_all[:n_slate]
    dec_net_s = dec_net_all[:n_slate]
    rte_s = rte_all[:n_slate]
    fp_s = fp_all[:n_slate]

    fg_block = (
        _safe_z(fg_s) + cfg.stage2_fg_prec_weight * _safe_z(prec_s) + cfg.stage2_fg_excl_weight * _safe_z(excl_s)
        if np.isfinite(fg_s).any()
        else np.zeros(n_slate, dtype=np.float64)
    )
    dec_block = (
        cfg.stage2_dec_net_share * _safe_z(dec_net_s) + (1.0 - cfg.stage2_dec_net_share) * _safe_z(dec_spec_s)
        if np.isfinite(dec_net_s).any() or np.isfinite(dec_spec_s).any()
        else np.zeros(n_slate, dtype=np.float64)
    )
    pure_untouched = fg_block + cfg.stage2_dec_weight * dec_block
    pure_untouched = np.where(np.isfinite(pure_untouched), pure_untouched, 0.0)
    if cross_ranker is not None:
        tok_fn = getattr(ws_judge, "written_tokens", None)
        ws_tok = (
            [float(t) if (t := tok_fn(smi)) is not None else float("nan") for smi in slate_smiles]
            if callable(tok_fn)
            else None
        )
        ranker_inputs = extract_cross_arm_d_inputs(
            connectivity_keys=slate_keys,
            smiles=slate_smiles,
            is_crossover=[src != "base" for src in slate_sources],
            pure_untouched_scores=pure_untouched,
            ens_peak_result=ens_res_s,
            fg_pred_prec=prec_s,
            dec_spectra=dec_spec_s,
            dec_formula=dec_form_s,
            dec_net=dec_net_s,
            ws_tokens=ws_tok,
            beam_provenance=beam_provenance,
            cross_provenance=cross_prov,
            pool_smiles=pool_smiles,
        )
        stage2_scores = cross_ranker.score_candidates(ranker_inputs)
    else:
        stage2_scores = pure_untouched + cfg.stage2_rte_weight * _safe_z(rte_s)
    stage2_scores = np.where(np.isfinite(stage2_scores), stage2_scores, 0.0)

    # Identify reference index for Strict 3-Auditor Falsification Gate.
    ref_idx: int | None = None
    if falsification_ref_smiles is not None:
        ref_idx = n_slate if extra_ref else slate_smiles.index(falsification_ref_smiles)
    else:
        base_indices = [i for i, src in enumerate(slate_sources) if src == "base"]
        if base_indices:
            ref_idx = max(base_indices, key=lambda i: (float(stage2_scores[i]), -i))

    ref_fg = (
        float(fg_all[ref_idx])
        if (ref_idx is not None and fg_all is not None and np.isfinite(fg_all[ref_idx]))
        else np.nan
    )
    ref_rte = float(rte_all[ref_idx]) if (ref_idx is not None and np.isfinite(rte_all[ref_idx])) else np.nan
    ref_dec_net = float(dec_net_all[ref_idx]) if (ref_idx is not None and np.isfinite(dec_net_all[ref_idx])) else np.nan

    audited: list[AuditedCandidate] = []
    for i in range(n_slate):
        fg_v = float(fg_s[i]) if np.isfinite(fg_s[i]) else None
        prec_v = float(prec_s[i]) if np.isfinite(prec_s[i]) else None
        excl_v = float(excl_s[i]) if np.isfinite(excl_s[i]) else None
        ds_v = float(dec_spec_s[i]) if np.isfinite(dec_spec_s[i]) else None
        df_v = float(dec_form_s[i]) if np.isfinite(dec_form_s[i]) else None
        dn_v = float(dec_net_s[i]) if np.isfinite(dec_net_s[i]) else None
        rte_v = float(rte_s[i]) if np.isfinite(rte_s[i]) else 0.0
        fp_v = float(fp_s[i]) if np.isfinite(fp_s[i]) else None

        falsified = False
        if (
            fg_v is not None
            and np.isfinite(ref_fg)
            and np.isfinite(rte_s[i])
            and np.isfinite(ref_rte)
            and dn_v is not None
            and np.isfinite(ref_dec_net)
        ):
            falsified = bool(
                (fg_v - ref_fg > cfg.falsify_min_delta_fg)
                and (rte_v - ref_rte > cfg.falsify_min_delta_rte)
                and (dn_v - ref_dec_net > cfg.falsify_min_delta_dec_net)
            )

        audited.append(
            AuditedCandidate(
                connectivity_key=slate_keys[i],
                smiles=slate_smiles[i],
                source=slate_sources[i],
                fg_score=fg_v,
                fg_pred_prec=prec_v,
                fg_excl_net=excl_v,
                dec_spectra=ds_v,
                dec_formula=df_v,
                dec_net=dn_v,
                rte_score=rte_v,
                fp_sep_score=fp_v,
                stage2_score=float(stage2_scores[i]),
                pure_untouched_score=float(pure_untouched[i]),
                passes_3auditor_falsification=falsified,
            )
        )

    audited.sort(key=lambda c: (-c.stage2_score, c.connectivity_key, c.smiles))
    return audited


class OptionZPostBeamRepairer:
    """End-to-end single-pass Option-Z budgeted post-beam repair runner for one query molecule."""

    def __init__(
        self,
        *,
        rte_scorer: BaseStructureScorer,
        fg_predictor: ForwardMatchScorer | FragmentGeneratorPredictor | MeanSpectrumPredictor,
        ws_judge: BaseStructureJudge,
        fp_sep_scorer: BaseStructureScorer | None = None,
        fg_config: MatchConfig | None = None,
        config: OptionZRepairConfig | None = None,
        keyer: ConnectivityKeyer | None = None,
        fingerprinter: StructureFingerprinter | None = None,
        cross_ranker: CrossArmDRanker | None = None,
    ):
        self.rte_scorer = rte_scorer
        self.fg_predictor = fg_predictor
        self.ws_judge = ws_judge
        self.fp_sep_scorer = fp_sep_scorer
        self.fg_config = (
            fg_config if fg_config is not None else MatchConfig(nondirect_condition_weight=0.0, peak_weight_cap=None)
        )
        self.config = config or OptionZRepairConfig()
        self.keyer = keyer or ConnectivityKeyer()
        self.fingerprinter = fingerprinter or StructureFingerprinter(radius=2, size=2048)
        self.cross_ranker = cross_ranker
        attr_pred = (
            self.fg_predictor.predictor if isinstance(self.fg_predictor, ForwardMatchScorer) else self.fg_predictor
        )
        self.attributor = AtomResidualAttributor(attr_pred, self.fg_config)  # type: ignore[arg-type]

    def repair_molecule(
        self,
        spectra: Sequence[Spectrum],
        *,
        base_candidates: Sequence[tuple[str, str]],
        arm_d_smiles: Sequence[str],
        pool_smiles: Sequence[str] = (),
        exclude_keys: Collection[str] = (),
        falsification_ref_smiles: str | None = None,
        beam_provenance: Mapping[str, BeamCandidateProvenance] | None = None,
        precomputed_base_by_smiles: Mapping[str, Stage2BaseScores] | None = None,
        precomputed_base_ens: tuple[Sequence[str], EnsemblePeakResult] | None = None,
        stage1_candidate_filter: Callable[[Sequence[Stage1ScreenedCandidate]], Sequence[Stage1ScreenedCandidate]]
        | None = None,
        extra_stage1_provider: Callable[[Collection[str]], Sequence[Stage1ScreenedCandidate]] | None = None,
    ) -> OptionZRepairResult:
        """Run atom attribution (top seeds only) -> budgeted repair (<=300) -> FG-free Stage-1 (<=64) -> untouched
        Stage-2 Audit."""
        timings: dict[str, float] = {}
        t_start = perf_counter()

        # 1. Select diverse top seeds and compute r(v) + Δm_unexp ONLY on those seeds (when att_reloc needs it).
        t0 = perf_counter()
        seeds = select_diverse_seeds(
            arm_d_smiles,
            self.fingerprinter,
            max_seeds=self.config.max_seeds,
            max_tanimoto=self.config.seed_diversity_tanimoto,
        )
        attributions: dict[str, AtomAttribution | None] = {}
        if self.config.enable_attachment_relocations and not self.config.att_reloc_blind_order and seeds and spectra:
            attrs = self.attributor.attribute_batch(spectra, seeds)
            attributions = dict(zip(seeds, attrs, strict=True))
        timings["attribution_ms"] = (perf_counter() - t0) * 1000.0

        # 2. Generate strictly budgeted repairs (<= 300/mol) excluding base keys and extra exclusions.
        t1 = perf_counter()
        all_excluded = set(exclude_keys)
        for ck, _ in base_candidates:
            if ck:
                all_excluded.add(ck)
        seeds_used, generated, op_counts = generate_budgeted_repairs(
            arm_d_smiles=arm_d_smiles,
            pool_smiles=pool_smiles,
            attributions_by_canonical=attributions,
            exclude_keys=all_excluded,
            config=self.config,
            keyer=self.keyer,
            fingerprinter=self.fingerprinter,
        )
        timings["generate_ms"] = (perf_counter() - t1) * 1000.0

        # 3. Strict FG-free Stage-1 Screen (<= 300 -> Top-64), resolving tautomer-canonical keys only on survivors.
        t2 = perf_counter()
        stage1_top = stage1_screen_fg_free(
            spectra,
            generated,
            rte_scorer=self.rte_scorer,
            fp_sep_scorer=self.fp_sep_scorer,
            config=self.config,
            keyer=self.keyer,
            exclude_keys=all_excluded,
        )
        if stage1_candidate_filter is not None and stage1_top:
            stage1_top = list(stage1_candidate_filter(stage1_top))
        if extra_stage1_provider is not None:
            cross_excluded = set(all_excluded) | {item.candidate.connectivity_key for item in stage1_top}
            extra_items = list(extra_stage1_provider(cross_excluded))
            seen_extra = set(cross_excluded)
            for item in extra_items:
                ck = item.candidate.connectivity_key
                if not ck or ck in seen_extra:
                    continue
                seen_extra.add(ck)
                stage1_top.append(item)
        timings["stage1_ms"] = (perf_counter() - t2) * 1000.0

        # 4. Untouched Stage-2 Final Auditor (Top-64 + base novel keys).
        t3 = perf_counter()
        judge_per_scan: dict[str, tuple[tuple[float, ...], float]] = {}
        audited = stage2_audit_untouched(
            spectra,
            base_candidates,
            stage1_top,
            fg_predictor=self.fg_predictor,
            ws_judge=self.ws_judge,
            rte_scorer=self.rte_scorer,
            fp_sep_scorer=self.fp_sep_scorer,
            fg_config=self.fg_config,
            config=self.config,
            falsification_ref_smiles=falsification_ref_smiles,
            cross_ranker=self.cross_ranker,
            beam_provenance=beam_provenance,
            pool_smiles=pool_smiles,
            precomputed_base_by_smiles=precomputed_base_by_smiles,
            precomputed_base_ens=precomputed_base_ens,
            judge_per_scan_out=judge_per_scan,
        )
        timings["stage2_ms"] = (perf_counter() - t3) * 1000.0
        timings["total_ms"] = (perf_counter() - t_start) * 1000.0

        return OptionZRepairResult(
            seeds=tuple(seeds_used),
            generated=tuple(generated),
            stage1_top=tuple(stage1_top),
            audited=tuple(audited),
            operator_counts=op_counts,
            timing_ms=timings,
            judge_per_scan=judge_per_scan,
        )
