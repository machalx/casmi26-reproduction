
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import lightgbm
import numpy as np
import torch
from rdkit import Chem, rdBase
from scipy.optimize import minimize
from torch import nn
from torch.nn import functional as F

from src.candidates.analog_generator import AnalogCandidateGenerator
from src.candidates.datamodels import FormulaScoringConfig, MassEvidence
from src.candidates.formula_spectrum_scorer import FormulaSpectrumScorer
from src.candidates.listwise_bagging import query_offsets, subsample_query_groups
from src.chem.adduct import TEST_ADDUCTS, adduct_named
from src.chem.fingerprint import StructureFingerprinter
from src.chem.formula import FORMULA_ELEMENTS, formula_vector, smiles_formula
from src.chem.fragment_formula import FragmentExplainer
from src.chem.mass import exact_mass
from src.chem.structure_edit import STRUCTURE_EDITS, StructureEditor
from src.joint.fingerprint_scorer import FingerprintSeparationScorer
from src.round_trip_encoder.formula_counts import FORMULA_COLUMNS, formula_counts, shifted_formula
from src.round_trip_encoder.fragment_leg import FRAGMENT_MASS_UNIT, one_bond_fragments, padded_fragments
from src.round_trip_encoder.scorer import LEG_CANDIDATES_AT_A_TIME, RoundTripScorer
from src.spectra.datamodels import ElementSignConfig
from src.spectra.element_signs import ElementSignReader
from src.spectra.fragment_peaks import FULL_WEIGHT_PEAKS, fragment_peak_count, peak_weights

if TYPE_CHECKING:
    from src.candidates.edit_generator import EditParent
    from src.candidates.round_trip_window_scorer import RoundTripWindowScorer
    from src.spectra.datamodels import Spectrum

EDIT_PARENT_RANKERS_DIRECTORY = Path("models") / "edit_parent_ranker"
EDIT_NAME_TO_ID: dict[str, int] = {edit.name: index for index, edit in enumerate(STRUCTURE_EDITS)}
N_EDITS = len(STRUCTURE_EDITS)
N_FP_BITS = 4096
ADDUCT_LIST: tuple[str, ...] = tuple(TEST_ADDUCTS)
ADDUCT_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(ADDUCT_LIST)}
DIRECT_ADDUCTS = frozenset(("[M+H]+", "[M-H]-"))
_ALLOWED_FORMULA_ELEMENTS = frozenset(FORMULA_ELEMENTS)
_FORMULA_RE = re.compile(r"([A-Z][a-z]*)(\d*)")

# Exact 78 pruned orthogonal features (zero `tw-b`, zero `mass_error_ppm`, zero documentation/NaturalLikeness).
RICH_EDIT_PARENT_FEATURES: tuple[str, ...] = (
    # RTE decomposed (19)
    "rte_own_whole_z",
    "rte_own_whole_gap",
    "rte_vp_whole_z",
    "rte_vp_whole_gap",
    "rte_vp_whole_lrank",
    "rte_vp_whole_pw_z",
    "rte_vp_whole_pw_gap",
    "rte_vp_cos_z",
    "rte_vp_cos_gap",
    "rte_vp_cos_pw_z",
    "rte_vp_cos_max_z",
    "rte_vp_leg_z",
    "rte_vp_leg_gap",
    "rte_vp_e1_z",
    "rte_vp_e2_z",
    "rte_shift_e1_z",
    "rte_vp_minus_own",
    "rte_vp_cos_minus_own",
    "rte_e1_gain",
    # pt-fp-sep single-pass (10)
    "fp_sep_z",
    "fp_sep_gap",
    "fp_sep_norm_z",
    "fp_sep_pw_z",
    "fp_tanimoto_z",
    "fp_precision_z",
    "fp_recall_z",
    "fp_dir_asym",
    "fp_logodds_z",
    "fp_conf_fp_z",
    # Pure-chemistry Virtual-Child transitions (9)
    "vc_rte_cos_z",
    "vc_rte_cos_gap",
    "vc_rte_cos_gain",
    "vc_fp_sep_z",
    "vc_fp_sep_gap",
    "vc_fp_sep_norm_gap",
    "vc_fp_sep_gain",
    "vc_fp_tan_z",
    "vc_fp_loglik_gap",
    # Compact neural adapter EditParentAdapterNetV2 (8)
    "epnet_score",
    "epnet_score_z",
    "epnet_score_gap",
    "epnet_score_lrank",
    "epnet_edit_bias",
    "epnet_edit_bias_z",
    "we_epnet_score_z",
    "we_epnet_score_gap",
    # Leak-screened modified-cosine analog library (12)
    "parent_direct_modcos",
    "parent_direct_modcos_z",
    "parent_in_analog_hits",
    "parent_analog_top5_z",
    "parent_analog_top5_gap",
    "parent_analog_max_tan_z",
    "parent_analog_max_tan_gap",
    "parent_analog_max_prod4_z",
    "parent_analog_max_prod2_z",
    "parent_same_mass_analog_sim",
    "parent_same_mass_analog_tan",
    "query_best_analog_sim",
    # Cross-modal agreement (3)
    "rte_vp_plus_fp_sep_z",
    "tri_rte_sep_ana_z",
    "quad_rte_sep_ana_ep_z",
    # Mass-error-free product formula physics (5)
    "prod_formula_explained_z",
    "prod_formula_explained_gap",
    "prod_formula_log_ways_z",
    "product_passes_adduct",
    "clbr_mismatch",
    # Within-edit competition (6)
    "we_rte_vp_whole_z",
    "we_rte_vp_whole_gap",
    "we_fp_sep_z",
    "we_vc_fp_sep_z",
    "we_vc_rte_cos_z",
    "we_parent_analog_top5_gap",
    # Edit & spectrum context (6)
    "edit_mass_change",
    "abs_edit_mass_change",
    "log_n_edit_sites",
    "log_n_parents_in_edit",
    "has_direct_ion",
    "few_peaks",
)


class BaseEditParentRanker:
    """Opt-in scorer over edit-parent feature matrices that ranks edit parents without legacy two-tower scores."""

    def scores(self, features: np.ndarray) -> np.ndarray:
        raise NotImplementedError


def _z_gap_lrank(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Within-group z-score, gap to max finite score, and `log1p(0-based rank)`; NaN where missing."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    z = np.full(n, np.nan, dtype=np.float64)
    gap = np.full(n, np.nan, dtype=np.float64)
    lrank = np.full(n, np.nan, dtype=np.float64)
    if not n:
        return z, gap, lrank
    valid = np.isfinite(arr)
    if not valid.any():
        return z, gap, lrank
    vv = arr[valid]
    best = float(vv.max())
    mu = float(vv.mean())
    sd = max(float(vv.std()), 1e-9)
    z[valid] = (vv - mu) / sd
    gap[valid] = best - vv
    order = np.argsort(-np.where(valid, arr, -np.inf), kind="stable")
    rk = np.empty(n, dtype=np.float64)
    rk[order] = np.arange(n, dtype=np.float64)
    lrank[:] = np.log1p(rk)
    return z, gap, lrank


def _within_edit_z_gap(values: np.ndarray, edit_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Within-(molecule, edit_id) z-score and gap to max finite score."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    z = np.full(n, np.nan, dtype=np.float64)
    gap = np.full(n, np.nan, dtype=np.float64)
    if not n:
        return z, gap
    for eid in np.unique(edit_ids):
        loc = np.flatnonzero(edit_ids == eid)
        ze, ge, _ = _z_gap_lrank(arr[loc])
        z[loc] = ze
        gap[loc] = ge
    return z, gap


def _formula_atoms(formula: str) -> dict[str, int]:
    return {el: int(cnt) if cnt else 1 for el, cnt in _FORMULA_RE.findall(formula)}


def _passes_adduct_atoms(atoms: dict[str, int], adducts: tuple) -> bool:
    for adduct in adducts:
        if all(atoms.get(elem, 0) + change >= 0 for elem, change in adduct.atom_change.items()):
            return True
    return False


def filter_applicable_parents(
    parents: Sequence[EditParent],
    editor: StructureEditor,
) -> tuple[list[EditParent], np.ndarray]:
    """Keep only `(parent, edit)` pairs whose parent matches the edit's RDKit reactant template at ≥ 1 site.

    Parses each distinct parent SMILES once. Verified 0 false negatives across 1,749 true dev product pairs
    while eliminating ~40% dead candidate pairs prior to scoring.
    """
    if not parents:
        return [], np.zeros(0, dtype=np.int32)
    mol_cache: dict[str, Chem.Mol | None] = {}
    kept: list[EditParent] = []
    site_counts: list[int] = []
    with rdBase.BlockLogs():
        for parent in parents:
            smi = parent.smiles
            if smi not in mol_cache:
                mol_cache[smi] = Chem.MolFromSmiles(smi)
            mol = mol_cache[smi]
            if mol is None:
                continue
            matches = mol.GetSubstructMatches(editor.reactant_template(parent.edit))
            if matches:
                kept.append(parent)
                site_counts.append(len(matches))
    return kept, np.asarray(site_counts, dtype=np.int32)


class EditBitTransitions:
    """Pure-chemistry Morgan bit transition probabilities `(alpha[e, j], beta[e, j])` for virtual-child scoring.

    For parent bit vector `b_P` under edit `e`, the expected virtual-child bit vector is:
        E[b_child | b_P, e] = b_P * (alpha[e] - beta[e]) + beta[e]
    where `alpha[e, j] = P(b_child[j]=1 | b_P[j]=1, e)` and `beta[e, j] = P(b_child[j]=1 | b_P[j]=0, e)`.
    """

    def __init__(self, alpha: np.ndarray, beta: np.ndarray, edit_names: Sequence[str] | None = None):
        alpha_arr = np.asarray(alpha, dtype=np.float32)
        beta_arr = np.asarray(beta, dtype=np.float32)
        if alpha_arr.shape != beta_arr.shape or alpha_arr.ndim != 2:
            raise ValueError(
                f"Expected matching 2D (n_edits, n_bits) arrays, got {alpha_arr.shape} and {beta_arr.shape}"
            )
        self.alpha = alpha_arr
        self.beta = beta_arr
        self.diff = (alpha_arr - beta_arr).astype(np.float32)
        self.edit_names = tuple(edit_names) if edit_names is not None else tuple(e.name for e in STRUCTURE_EDITS)

    @property
    def n_edits(self) -> int:
        return int(self.alpha.shape[0])

    @property
    def n_bits(self) -> int:
        return int(self.alpha.shape[1])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            alpha=self.alpha,
            beta=self.beta,
            edit_names=np.asarray(self.edit_names, dtype=object),
        )

    @classmethod
    def load(cls, path: Path) -> EditBitTransitions:
        data = np.load(path, allow_pickle=True)
        edit_names = [str(x) for x in data["edit_names"]] if "edit_names" in data else None
        return cls(data["alpha"], data["beta"], edit_names=edit_names)

    def fp_features(
        self,
        distinct_bits: np.ndarray,
        parent_smi_idx: np.ndarray,
        edit_ids: np.ndarray,
        sep_vec: np.ndarray,
        probs_vec: np.ndarray,
        raw_fp_sep: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Vectorized virtual-child fingerprint scores (`< 3 ms` per molecule on CPU)."""
        n = len(parent_smi_idx)
        out = {
            "vc_fp_sep": np.full(n, np.nan, dtype=np.float64),
            "vc_fp_sep_norm": np.full(n, np.nan, dtype=np.float64),
            "vc_fp_tan": np.full(n, np.nan, dtype=np.float64),
            "vc_fp_loglik": np.full(n, np.nan, dtype=np.float64),
            "vc_fp_sep_gain": np.full(n, np.nan, dtype=np.float64),
        }
        if not n or not np.isfinite(sep_vec).all() or not np.isfinite(probs_vec).all():
            return out

        alpha64 = self.alpha.astype(np.float64)
        beta64 = self.beta.astype(np.float64)
        diff64 = alpha64 - beta64
        sep64 = np.asarray(sep_vec, dtype=np.float64)
        p64 = np.asarray(probs_vec, dtype=np.float64)
        p_clip = np.clip(p64, 1e-5, 1.0 - 1e-5)
        p_sum = float(p64.sum())

        w_sep_e = diff64 * sep64[None, :]
        b_sep_e = beta64 @ sep64
        beta_sum_e = beta64.sum(axis=1)
        w_dotp_e = diff64 * p64[None, :]
        b_dotp_e = beta64 @ p64
        ll_1_e = np.log(np.clip(alpha64 * p_clip[None, :] + (1.0 - alpha64) * (1.0 - p_clip)[None, :], 1e-9, 1.0))
        ll_0_e = np.log(np.clip(beta64 * p_clip[None, :] + (1.0 - beta64) * (1.0 - p_clip)[None, :], 1e-9, 1.0))
        w_ll_e = ll_1_e - ll_0_e
        b_ll_e = ll_0_e.sum(axis=1)

        b_mat = distinct_bits.astype(np.float64, copy=False)
        for eid in np.unique(edit_ids):
            if eid < 0 or eid >= self.n_edits:
                continue
            loc = np.flatnonzero(edit_ids == eid)
            B = b_mat[parent_smi_idx[loc]]
            sep_s = B @ w_sep_e[eid] + b_sep_e[eid]
            vc_sum = np.maximum(B @ diff64[eid] + beta_sum_e[eid], 1.0)
            dot_p = B @ w_dotp_e[eid] + b_dotp_e[eid]
            ll_s = B @ w_ll_e[eid] + b_ll_e[eid]

            out["vc_fp_sep"][loc] = sep_s
            out["vc_fp_sep_norm"][loc] = sep_s / np.sqrt(vc_sum)
            out["vc_fp_tan"][loc] = dot_p / np.maximum(vc_sum + p_sum - dot_p, 1e-9)
            out["vc_fp_loglik"][loc] = ll_s
            out["vc_fp_sep_gain"][loc] = sep_s - raw_fp_sep[loc]
        return out

    def rte_virtual_child_cosine(
        self,
        rte_scorer: RoundTripScorer,
        z_spec: torch.Tensor,
        distinct_on_bits: Sequence[np.ndarray],
        parent_smi_idx: np.ndarray,
        edit_ids: np.ndarray,
        product_formulas: Sequence[str | None],
    ) -> np.ndarray:
        """Sparse `EmbeddingBag` virtual-child cosine through RTE's `StructureSide` (`< 10 ms` per molecule)."""
        n = len(parent_smi_idx)
        out = np.full(n, np.nan, dtype=np.float64)
        if not n or rte_scorer.network.structure_side.fragment_bag is not None:
            return out

        side = rte_scorer.network.structure_side
        device = rte_scorer.device
        w_bit = side.bit_vectors.weight.detach()  # (4096, bits_width)
        alpha_t = torch.as_tensor(self.alpha, dtype=w_bit.dtype, device=device)
        beta_t = torch.as_tensor(self.beta, dtype=w_bit.dtype, device=device)
        diff_t = alpha_t - beta_t
        beta_sum_t = beta_t.sum(dim=1)  # (E,)
        beta_emb_t = beta_t @ w_bit  # (E, bits_width)

        # Deduplicate formula vectors across unique product formulas
        f_mat = np.zeros((n, FORMULA_COLUMNS), dtype=np.float32)
        f_cache: dict[str, np.ndarray] = {}
        for i, pf in enumerate(product_formulas):
            if pf is None:
                continue
            if pf not in f_cache:
                cnts = formula_counts(pf)
                f_cache[pf] = np.zeros(FORMULA_COLUMNS, dtype=np.float32) if cnts is None else cnts.astype(np.float32)
            f_mat[i] = f_cache[pf]

        with torch.no_grad():
            f_all = side.formula_leg(torch.as_tensor(f_mat, dtype=w_bit.dtype, device=device))
            z_t = z_spec.to(device=device, dtype=w_bit.dtype)
            for eid in np.unique(edit_ids):
                if eid < 0 or eid >= self.n_edits:
                    continue
                loc = np.flatnonzero(edit_ids == eid)
                idx_parts: list[np.ndarray] = []
                offsets: list[int] = []
                cur = 0
                for si in parent_smi_idx[loc]:
                    offsets.append(cur)
                    bits_i = distinct_on_bits[int(si)]
                    idx_parts.append(bits_i)
                    cur += len(bits_i)
                if cur > 0:
                    flat_idx = torch.as_tensor(np.concatenate(idx_parts), dtype=torch.long, device=device)
                    off_t = torch.as_tensor(offsets, dtype=torch.long, device=device)
                    w_e = diff_t[int(eid), flat_idx]
                    bits_sum = (
                        F.embedding_bag(flat_idx, w_bit, off_t, mode="sum", per_sample_weights=w_e)
                        + beta_emb_t[int(eid)][None, :]
                    )
                    vc_cnt = (
                        F.embedding_bag(
                            flat_idx,
                            diff_t[int(eid)][:, None],
                            off_t,
                            mode="sum",
                        ).squeeze(-1)
                        + beta_sum_t[int(eid)]
                    ).clamp_min(1.0)
                else:
                    bits_sum = beta_emb_t[int(eid)][None, :].expand(len(loc), -1)
                    vc_cnt = beta_sum_t[int(eid)].clamp_min(1.0).expand(len(loc))
                bits_leg = bits_sum / vc_cnt.sqrt()[:, None]
                loc_t = torch.as_tensor(loc, dtype=torch.long, device=device)
                z_vc = F.normalize(side.joined(torch.cat([bits_leg, f_all[loc_t]], dim=-1)), dim=-1)
                cos = (z_vc @ z_t.T).mean(dim=1)
                out[loc] = cos.double().cpu().numpy()
        return out


class EditParentAdapterNetV2(nn.Module):
    """Anchor-regularized, low-rank factorized edit-conditioned neural adapter (~2.5 MB per seed)."""

    def __init__(
        self,
        alpha_minus_beta: np.ndarray,
        z_dim: int = 256,
        n_adducts: int = len(ADDUCT_LIST),
        rank: int = 64,
        n_edits: int = N_EDITS,
        n_bits: int = N_FP_BITS,
    ):
        super().__init__()
        self.n_edits = n_edits
        self.n_bits = n_bits
        self.z_dim = z_dim
        self.n_adducts = n_adducts
        self.rank = rank
        anchor = np.clip(np.asarray(alpha_minus_beta, dtype=np.float32), 0.1, 1.5)
        self.register_buffer("anchor", torch.from_numpy(anchor))

        self.a_sep_raw = nn.Parameter(torch.full((n_edits,), 0.5))
        self.a_sep_norm = nn.Parameter(torch.full((n_edits,), 0.5))
        self.a_bit_norm = nn.Parameter(torch.zeros((n_edits,)))
        self.a_anchor_mix = nn.Parameter(torch.zeros((n_edits,)))

        self.edit_u_gate = nn.Parameter(torch.zeros(n_edits, 32))
        self.edit_v_gate = nn.Parameter(torch.randn(32, n_bits) * 0.01)
        self.edit_u_bias = nn.Parameter(torch.zeros(n_edits, 32))
        self.edit_v_bias = nn.Parameter(torch.randn(32, n_bits) * 0.01)

        self.edit_emb = nn.Embedding(n_edits, 24)
        self.ctx_mlp = nn.Sequential(
            nn.Linear(z_dim + n_adducts + 24, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(192, rank),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.bit_proj = nn.Linear(rank, n_bits, bias=False)
        nn.init.normal_(self.bit_proj.weight, std=0.002)
        self.edit_bias_head = nn.Linear(rank, 1)
        nn.init.zeros_(self.edit_bias_head.weight)
        nn.init.zeros_(self.edit_bias_head.bias)

    def edit_weights(
        self,
        z_spec: torch.Tensor,
        fp_sep: torch.Tensor,
        fp_logits: torch.Tensor,
        adduct_frac: torch.Tensor,
        edit_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mix = torch.sigmoid(self.a_anchor_mix)[edit_ids, None]
        base_g = (1.0 - mix) + mix * self.anchor[edit_ids]
        delta_g = self.edit_u_gate[edit_ids] @ self.edit_v_gate
        c_bits = self.edit_u_bias[edit_ids] @ self.edit_v_bias

        e_vec = self.edit_emb(edit_ids)
        ctx = self.ctx_mlp(torch.cat([z_spec, adduct_frac, e_vec], dim=-1))
        spec_delta = self.bit_proj(ctx)
        bias = self.edit_bias_head(ctx).squeeze(-1)

        eff_g = (base_g + delta_g).clamp(0.0, 2.5)
        w_raw = self.a_sep_raw[edit_ids, None] * (eff_g * fp_sep)
        w_norm = (
            self.a_sep_norm[edit_ids, None] * (eff_g * fp_sep)
            + self.a_bit_norm[edit_ids, None] * fp_logits
            + c_bits
            + spec_delta
        )
        return w_raw, w_norm, bias

    def score_all_edits(
        self,
        z_spec: torch.Tensor,
        fp_sep: torch.Tensor,
        fp_logits: torch.Tensor,
        adduct_frac: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e_all = torch.arange(self.n_edits, device=z_spec.device, dtype=torch.long)
        return self.edit_weights(
            z_spec[None, :].expand(self.n_edits, -1),
            fp_sep[None, :].expand(self.n_edits, -1),
            fp_logits[None, :].expand(self.n_edits, -1),
            adduct_frac[None, :].expand(self.n_edits, -1),
            e_all,
        )


class EditParentAdapterEnsemble:
    """Multi-seed ensemble of `EditParentAdapterNetV2` scoring all `(parent, edit)` pairs in one sparse pass."""

    def __init__(self, models: Sequence[EditParentAdapterNetV2], device: torch.device | None = None):
        if not models:
            raise ValueError("EditParentAdapterEnsemble requires at least one model")
        self.device = device or torch.device("cpu")
        self.models = tuple(m.to(self.device).eval() for m in models)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        first = self.models[0]
        payload = {
            "version": 2,
            "n_edits": first.n_edits,
            "n_bits": first.n_bits,
            "z_dim": first.z_dim,
            "n_adducts": first.n_adducts,
            "rank": first.rank,
            "alpha_minus_beta": first.anchor.detach().cpu().numpy(),
            "states": [m.state_dict() for m in self.models],
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, device: torch.device | None = None) -> EditParentAdapterEnsemble:
        dev = device or torch.device("cpu")
        ckpt = torch.load(path, map_location=dev, weights_only=False)
        states = ckpt["states"]
        anchor = ckpt.get("alpha_minus_beta")
        if anchor is None:
            anchor = states[0]["anchor"].detach().cpu().numpy()
        n_edits = int(ckpt.get("n_edits", anchor.shape[0]))
        n_bits = int(ckpt.get("n_bits", anchor.shape[1]))
        z_dim = int(ckpt.get("z_dim", 256))
        n_adducts = int(ckpt.get("n_adducts", len(ADDUCT_LIST)))
        rank = int(ckpt.get("rank", 64))
        models: list[EditParentAdapterNetV2] = []
        for state in states:
            model = EditParentAdapterNetV2(
                alpha_minus_beta=anchor,
                z_dim=z_dim,
                n_adducts=n_adducts,
                rank=rank,
                n_edits=n_edits,
                n_bits=n_bits,
            )
            model.load_state_dict(state)
            models.append(model)
        return cls(models, device=dev)

    def score_parents(
        self,
        z_spec: np.ndarray,
        fp_sep: np.ndarray,
        fp_logits: np.ndarray,
        adduct_frac: np.ndarray,
        distinct_on_bits: Sequence[np.ndarray],
        parent_smi_idx: np.ndarray,
        edit_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(epnet_score, epnet_edit_bias)` averaged across seeds for all `(parent, edit)` rows."""
        n = len(parent_smi_idx)
        if not n or not (np.isfinite(z_spec).all() and np.isfinite(fp_sep).all() and np.isfinite(fp_logits).all()):
            empty = np.full(n, np.nan, dtype=np.float64)
            return empty, empty.copy()

        zt = torch.as_tensor(z_spec, dtype=torch.float32, device=self.device)
        fst = torch.as_tensor(fp_sep, dtype=torch.float32, device=self.device)
        flt = torch.as_tensor(fp_logits, dtype=torch.float32, device=self.device)
        adt = torch.as_tensor(adduct_frac, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            wr_sum = None
            wn_sum = None
            bi_sum = None
            for model in self.models:
                wr, wn, bi = model.score_all_edits(zt, fst, flt, adt)
                wr_sum = wr if wr_sum is None else wr_sum + wr
                wn_sum = wn if wn_sum is None else wn_sum + wn
                bi_sum = bi if bi_sum is None else bi_sum + bi
            inv_m = 1.0 / len(self.models)
            wr_avg = (wr_sum * inv_m).double().cpu().numpy()  # (E, 4096)
            wn_avg = (wn_sum * inv_m).double().cpu().numpy()  # (E, 4096)
            bi_avg = (bi_sum * inv_m).double().cpu().numpy()  # (E,)

        scores = np.full(n, np.nan, dtype=np.float64)
        biases = np.full(n, np.nan, dtype=np.float64)
        n_edits = wr_avg.shape[0]
        for i in range(n):
            eid = int(edit_ids[i])
            if eid < 0 or eid >= n_edits:
                continue
            bits = distinct_on_bits[int(parent_smi_idx[i])]
            cnt = len(bits)
            if cnt > 0:
                s_raw = float(wr_avg[eid, bits].sum())
                s_norm = float(wn_avg[eid, bits].sum()) / float(np.sqrt(cnt))
            else:
                s_raw, s_norm = 0.0, 0.0
            b_e = float(bi_avg[eid])
            scores[i] = s_raw + s_norm + b_e
            biases[i] = b_e
        return scores, biases


class ExtractedEditFeatures(NamedTuple):
    """Extracted rich parent feature matrix plus cached query separation logits for optional product expansion."""

    matrix: np.ndarray
    query_sep_logits: np.ndarray | None


def _compute_leg_parts(
    rte_scorer: RoundTripScorer,
    peaks: tuple[torch.Tensor, ...],
    smiles_list: Sequence[str],
    fragment_sets: Sequence[tuple[np.ndarray, float]],
    pw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(leg_mean, e1_mean, e2_mean, leg_pw)` for `fragment_sets`."""
    n = len(smiles_list)
    if not n:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z, z
    leg = rte_scorer.network.fragment_leg
    assert leg is not None
    _, vectors, mzs, heights, padding, adducts = peaks
    e1_chunks: list[np.ndarray] = []
    e2_chunks: list[np.ndarray] = []
    term_chunks: list[np.ndarray] = []
    with torch.no_grad():
        p_weights = leg.peak_weights(heights, vectors, padding)
        for start in range(0, n, LEG_CANDIDATES_AT_A_TIME):
            end = start + LEG_CANDIDATES_AT_A_TIME
            masses, kept, whole = padded_fragments(smiles_list[start:end], rte_scorer.device, fragment_sets[start:end])
            explained_list, share = leg.forward_shared_candidates(
                mzs, (p_weights,), padding, adducts, masses, kept, whole
            )
            e1_chunks.append(explained_list[0].double().cpu().numpy())
            e2_chunks.append(share.double().cpu().numpy())
            term_chunks.append(leg.term(explained_list[0], share).double().cpu().numpy())
    e1_all = np.concatenate(e1_chunks, axis=1)
    e2_all = np.concatenate(e2_chunks, axis=1)
    term_all = np.concatenate(term_chunks, axis=1)
    leg_mean = term_all.mean(axis=0)
    leg_pw = (pw @ term_all) if pw is not None else leg_mean
    return leg_mean, e1_all.mean(axis=0), e2_all.mean(axis=0), leg_pw


class RichEditParentFeatureExtractor:
    """Computes `RICH_EDIT_PARENT_FEATURES` `(len(parents), 78)` using already-loaded pipeline scorers."""

    def __init__(
        self,
        rte_scorer: RoundTripScorer,
        *,
        rte_window_scorer: RoundTripWindowScorer | None = None,
        separation_scorer: FingerprintSeparationScorer | None = None,
        analog_generator: AnalogCandidateGenerator | None = None,
        transitions: EditBitTransitions | None = None,
        adapter: EditParentAdapterEnsemble | None = None,
        formula_scorer: FormulaSpectrumScorer | None = None,
        sign_reader: ElementSignReader | None = None,
    ):
        self.rte_scorer = rte_scorer
        self.rte_window_scorer = rte_window_scorer
        self.separation_scorer = separation_scorer
        self.analog_generator = analog_generator
        self.transitions = transitions
        self.adapter = adapter
        self.formula_scorer = formula_scorer or FormulaSpectrumScorer(FragmentExplainer(), FormulaScoringConfig())
        self.sign_reader = sign_reader or ElementSignReader(ElementSignConfig())
        self.fingerprinter: StructureFingerprinter = rte_scorer.structure_fingerprinter
        self._obf_cache: dict[str, tuple[np.ndarray, float]] = {}
        self._formula_cache: dict[str, str | None] = {}
        self._mass_cache: dict[str, float | None] = {}

    def _active_rte_scorer(self, spectra: Sequence[Spectrum]) -> RoundTripScorer:
        """Route non-direct-only molecules through `rte_window_scorer.nondirect_scorer` (`rtr-d2z`) when configured
        and covering at least one query spectrum, leaving direct/mixed molecules bit-identical on `self.rte_scorer`."""
        window = self.rte_window_scorer
        if (
            window is not None
            and window.nondirect_scorer is not None
            and not any(s.adduct in DIRECT_ADDUCTS for s in spectra)
        ):
            nondirect = window.nondirect_scorer
            if any(s.adduct in nondirect.adducts for s in spectra):
                return getattr(nondirect, "primary", nondirect)
        return self.rte_scorer

    def _get_obf(self, smi: str) -> tuple[np.ndarray, float]:
        cached = self._obf_cache.get(smi)
        if cached is None:
            if len(self._obf_cache) > 50_000:
                self._obf_cache.clear()
            cached = one_bond_fragments(smi)
            self._obf_cache[smi] = cached
        return cached

    def _get_formula(self, smi: str) -> str | None:
        if smi not in self._formula_cache:
            if len(self._formula_cache) > 100_000:
                self._formula_cache.clear()
            self._formula_cache[smi] = smiles_formula(smi)
        return self._formula_cache[smi]

    def _get_mass(self, smi: str) -> float | None:
        if smi not in self._mass_cache:
            if len(self._mass_cache) > 100_000:
                self._mass_cache.clear()
            self._mass_cache[smi] = exact_mass(smi)
        return self._mass_cache[smi]

    def extract(
        self,
        evidence: MassEvidence,
        parents: Sequence[EditParent],
        site_counts: np.ndarray | None = None,
    ) -> ExtractedEditFeatures:
        """Build the `(len(parents), 78)` feature matrix matching `RICH_EDIT_PARENT_FEATURES`."""
        n_par = len(parents)
        if not n_par:
            return ExtractedEditFeatures(np.empty((0, len(RICH_EDIT_PARENT_FEATURES)), dtype=np.float64), None)

        edit_ids = np.array([EDIT_NAME_TO_ID.get(p.edit.name, -1) for p in parents], dtype=np.int32)
        edit_dmas = np.array([float(p.edit.mass_change) for p in parents], dtype=np.float64)
        edit_sign = np.sign(edit_dmas)
        sites = (
            np.asarray(site_counts, dtype=np.float64) if site_counts is not None else np.ones(n_par, dtype=np.float64)
        )
        edit_counts = Counter(p.edit.name for p in parents)
        n_in_edit = np.array([float(edit_counts[p.edit.name]) for p in parents], dtype=np.float64)

        distinct_smiles = list(dict.fromkeys(p.smiles for p in parents))
        smi_to_idx = {s: idx for idx, s in enumerate(distinct_smiles)}
        par_smi_idx = np.array([smi_to_idx[p.smiles] for p in parents], dtype=np.int32)

        # Shared 4096-bit Morgan matrix & sparse on-bit indices (computed ONCE!)
        bits_dist = self.fingerprinter.bits(distinct_smiles).astype(np.float32)
        n_bits_dist = bits_dist.sum(axis=1).astype(np.float64)
        distinct_on_bits = [np.flatnonzero(bits_dist[i] > 0.5).astype(np.int64) for i in range(len(distinct_smiles))]

        # Product formulas (used by RTE VP, VC RTE, and formula physics)
        ev_adducts = tuple(adduct_named(s.adduct) for s in evidence.spectra)
        prod_formulas: list[str | None] = []
        prod_pass_add = np.zeros(n_par, dtype=np.float64)
        for i, parent in enumerate(parents):
            pf = self._get_formula(parent.smiles)
            sf = shifted_formula(pf, parent.edit.atom_change) if pf else None
            prod_formulas.append(sf)
            if sf is not None:
                prod_pass_add[i] = float(_passes_adduct_atoms(_formula_atoms(sf), ev_adducts))

        # 1) Single-pass pt-fp-sep features
        fp_sep = np.full(n_par, np.nan, dtype=np.float64)
        fp_sep_norm = np.full(n_par, np.nan, dtype=np.float64)
        fp_sep_pw = np.full(n_par, np.nan, dtype=np.float64)
        fp_tan = np.full(n_par, np.nan, dtype=np.float64)
        fp_prec = np.full(n_par, np.nan, dtype=np.float64)
        fp_rec = np.full(n_par, np.nan, dtype=np.float64)
        fp_logodds = np.full(n_par, np.nan, dtype=np.float64)
        fp_conf_fp = np.full(n_par, np.nan, dtype=np.float64)
        mol_fp_sep: np.ndarray | None = None
        mol_fp_logits: np.ndarray | None = None
        mol_fp_probs: np.ndarray | None = None

        if self.separation_scorer is not None:
            readable_fp = [s for s in evidence.spectra if s.adduct in self.separation_scorer.adducts]
            if readable_fp:
                fp_pred = self.separation_scorer.fingerprint_predictor
                b_logits, s_logits = fp_pred.bits_and_separation_logits(readable_fp, None)
                b_probs = 1.0 / (1.0 + np.exp(-np.clip(b_logits, -30.0, 30.0)))
                fp_counts = [fragment_peak_count(s.precursor_mz, s.mzs) for s in readable_fp]
                fp_pw = peak_weights(fp_counts, FULL_WEIGHT_PEAKS)

                mean_probs = b_probs.mean(axis=0)
                mean_sep = s_logits.mean(axis=0)
                pw_sep = fp_pw @ s_logits
                mean_bl = b_logits.mean(axis=0)
                mol_fp_sep = mean_sep
                mol_fp_logits = mean_bl
                mol_fp_probs = mean_probs

                b64 = bits_dist.astype(np.float64)
                dot_p = b64 @ mean_probs
                p_sum = float(mean_probs.sum())
                b_sqrt = np.sqrt(np.maximum(n_bits_dist, 1.0))
                sep_d = b64 @ mean_sep
                sep_pw_d = b64 @ pw_sep
                clipped_p = np.clip(mean_probs, 1e-5, 1.0 - 1e-5)
                logodds_vec = np.log(clipped_p / (1.0 - clipped_p))
                lo_d = b64 @ logodds_vec
                conf_fp_d = b64 @ (mean_probs < 0.05).astype(np.float64)

                fp_sep = sep_d[par_smi_idx]
                fp_sep_norm = (sep_d / b_sqrt)[par_smi_idx]
                fp_sep_pw = sep_pw_d[par_smi_idx]
                fp_tan = (dot_p / np.maximum(n_bits_dist + p_sum - dot_p, 1e-9))[par_smi_idx]
                fp_prec = (dot_p / np.maximum(n_bits_dist, 1.0))[par_smi_idx]
                fp_rec = (dot_p / max(p_sum, 1e-6))[par_smi_idx]
                fp_logodds = lo_d[par_smi_idx]
                fp_conf_fp = conf_fp_d[par_smi_idx]

        # 2) Decomposed RTE features (OWN + VP + pure-shifted)
        rte_own_whole = np.full(n_par, np.nan, dtype=np.float64)
        rte_own_cos = np.full(n_par, np.nan, dtype=np.float64)
        rte_own_e1 = np.full(n_par, np.nan, dtype=np.float64)
        rte_vp_whole = np.full(n_par, np.nan, dtype=np.float64)
        rte_vp_whole_pw = np.full(n_par, np.nan, dtype=np.float64)
        rte_vp_cos = np.full(n_par, np.nan, dtype=np.float64)
        rte_vp_cos_pw = np.full(n_par, np.nan, dtype=np.float64)
        rte_vp_cos_max = np.full(n_par, np.nan, dtype=np.float64)
        rte_vp_leg = np.full(n_par, np.nan, dtype=np.float64)
        rte_vp_e1 = np.full(n_par, np.nan, dtype=np.float64)
        rte_vp_e2 = np.full(n_par, np.nan, dtype=np.float64)
        rte_shift_e1 = np.full(n_par, np.nan, dtype=np.float64)
        mol_z_spec: np.ndarray | None = None
        z_t: torch.Tensor | None = None

        active_rte = self._active_rte_scorer(evidence.spectra)
        peaks = active_rte.spectrum_peaks(evidence.spectra) if active_rte.has_leg else None
        if peaks is not None:
            z_t = peaks[0]
        elif not active_rte.has_leg:
            z_t = active_rte.spectrum_vectors(evidence.spectra)
        if z_t is None and active_rte is not self.rte_scorer:
            active_rte = self.rte_scorer
            peaks = active_rte.spectrum_peaks(evidence.spectra) if active_rte.has_leg else None
            if peaks is not None:
                z_t = peaks[0]
            elif not active_rte.has_leg:
                z_t = active_rte.spectrum_vectors(evidence.spectra)

        if z_t is not None:
            readable_rte = [s for s in evidence.spectra if s.adduct in active_rte.adducts]
            rte_counts = [fragment_peak_count(s.precursor_mz, s.mzs) for s in readable_rte]
            rte_pw = peak_weights(rte_counts, FULL_WEIGHT_PEAKS)
            temp = active_rte.network.config.identity_temperature
            mol_z_spec = z_t.double().mean(dim=0).cpu().numpy()

            active_fp = active_rte.structure_fingerprinter
            same_fp = active_fp.radius == self.fingerprinter.radius and active_fp.size == self.fingerprinter.size
            rte_on_bits = distinct_on_bits if same_fp else None

            obf_dist = [self._get_obf(s) for s in distinct_smiles]
            own_vecs = active_rte.structure_vectors(distinct_smiles, obf_dist, precomputed_on_bits=rte_on_bits)
            own_cos_mat = (own_vecs @ z_t.T).double().cpu().numpy()
            own_cos_d = own_cos_mat.mean(axis=1)
            rte_own_cos = own_cos_d[par_smi_idx]

            # VP cosines deduplicated by (smi_idx, prod_formula)
            sf_pairs = list(dict.fromkeys((int(par_smi_idx[i]), prod_formulas[i]) for i in range(n_par)))
            sf_map = {pair: idx for idx, pair in enumerate(sf_pairs)}
            par_sf_idx = np.array(
                [sf_map[(int(par_smi_idx[i]), prod_formulas[i])] for i in range(n_par)], dtype=np.int32
            )
            vp_cos_vecs = active_rte.structure_vectors(
                [distinct_smiles[si] for si, _ in sf_pairs],
                None,
                [pf for _, pf in sf_pairs],
                precomputed_on_bits=[distinct_on_bits[si] for si, _ in sf_pairs] if same_fp else None,
            )
            vp_cos_mat = (vp_cos_vecs @ z_t.T).double().cpu().numpy()
            rte_vp_cos = vp_cos_mat.mean(axis=1)[par_sf_idx]
            rte_vp_cos_pw = (vp_cos_mat @ rte_pw)[par_sf_idx]
            rte_vp_cos_max = vp_cos_mat.max(axis=1)[par_sf_idx]

            if peaks is not None:
                own_leg_d, own_e1_d, _, _ = _compute_leg_parts(active_rte, peaks, distinct_smiles, obf_dist, rte_pw)
                rte_own_e1 = own_e1_d[par_smi_idx]
                rte_own_whole = (own_cos_d / temp + own_leg_d)[par_smi_idx]

                dm_pairs = list(
                    dict.fromkeys((int(par_smi_idx[i]), round(float(edit_dmas[i]), 6)) for i in range(n_par))
                )
                dm_map = {pair: idx for idx, pair in enumerate(dm_pairs)}
                par_dm_idx = np.array(
                    [dm_map[(int(par_smi_idx[i]), round(float(edit_dmas[i]), 6))] for i in range(n_par)],
                    dtype=np.int32,
                )
                vp_fsets: list[tuple[np.ndarray, float]] = []
                shift_fsets: list[tuple[np.ndarray, float]] = []
                dm_smiles: list[str] = []
                for si, dm in dm_pairs:
                    masses, whole = obf_dist[si]
                    shifted = np.rint((masses + dm) / FRAGMENT_MASS_UNIT) * FRAGMENT_MASS_UNIT
                    shifted_pos = np.unique(shifted[shifted > 0])
                    both = np.unique(np.concatenate([masses, shifted_pos]))
                    prod_w = whole + dm if np.isfinite(whole) else whole
                    vp_fsets.append((both, prod_w))
                    shift_fsets.append((shifted_pos, prod_w))
                    dm_smiles.append(distinct_smiles[si])

                vp_leg_u, vp_e1_u, vp_e2_u, vp_leg_pw_u = _compute_leg_parts(
                    active_rte, peaks, dm_smiles, vp_fsets, rte_pw
                )
                _, sh_e1_u, _, _ = _compute_leg_parts(active_rte, peaks, dm_smiles, shift_fsets, rte_pw)
                rte_vp_leg = vp_leg_u[par_dm_idx]
                rte_vp_e1 = vp_e1_u[par_dm_idx]
                rte_vp_e2 = vp_e2_u[par_dm_idx]
                rte_shift_e1 = sh_e1_u[par_dm_idx]
                rte_vp_whole = rte_vp_cos / temp + rte_vp_leg
                rte_vp_whole_pw = rte_vp_cos_pw / temp + vp_leg_pw_u[par_dm_idx]
            else:
                rte_own_whole = rte_own_cos / temp
                rte_vp_whole = rte_vp_cos / temp
                rte_vp_whole_pw = rte_vp_cos_pw / temp

        # 3) Pure-chemistry Virtual-Child features
        vc_fp_sep = np.full(n_par, np.nan, dtype=np.float64)
        vc_fp_sep_norm = np.full(n_par, np.nan, dtype=np.float64)
        vc_fp_tan = np.full(n_par, np.nan, dtype=np.float64)
        vc_fp_loglik = np.full(n_par, np.nan, dtype=np.float64)
        vc_fp_sep_gain = np.full(n_par, np.nan, dtype=np.float64)
        vc_rte_cos = np.full(n_par, np.nan, dtype=np.float64)
        vc_rte_cos_gain = np.full(n_par, np.nan, dtype=np.float64)

        if self.transitions is not None:
            if mol_fp_sep is not None and mol_fp_probs is not None:
                vc_fp = self.transitions.fp_features(bits_dist, par_smi_idx, edit_ids, mol_fp_sep, mol_fp_probs, fp_sep)
                vc_fp_sep = vc_fp["vc_fp_sep"]
                vc_fp_sep_norm = vc_fp["vc_fp_sep_norm"]
                vc_fp_tan = vc_fp["vc_fp_tan"]
                vc_fp_loglik = vc_fp["vc_fp_loglik"]
                vc_fp_sep_gain = vc_fp["vc_fp_sep_gain"]
            if (
                z_t is not None
                and active_rte.network.structure_side.bit_vectors.weight.shape[0] == self.transitions.alpha.shape[1]
            ):
                vc_rte_cos = self.transitions.rte_virtual_child_cosine(
                    active_rte, z_t, distinct_on_bits, par_smi_idx, edit_ids, prod_formulas
                )
                vc_rte_cos_gain = vc_rte_cos - rte_vp_cos

        # 4) Compact Neural Adapter EditParentAdapterNetV2
        epnet_score = np.full(n_par, np.nan, dtype=np.float64)
        epnet_edit_bias = np.full(n_par, np.nan, dtype=np.float64)
        if (
            self.adapter is not None
            and mol_z_spec is not None
            and mol_fp_sep is not None
            and mol_fp_logits is not None
            and (not self.adapter.models or mol_z_spec.shape[0] == self.adapter.models[0].z_dim)
        ):
            add_frac = np.zeros(len(ADDUCT_LIST), dtype=np.float32)
            for s in evidence.spectra:
                ai = ADDUCT_TO_IDX.get(s.adduct)
                if ai is not None:
                    add_frac[ai] += 1.0
            if add_frac.sum() > 0:
                add_frac /= add_frac.sum()
            epnet_score, epnet_edit_bias = self.adapter.score_parents(
                mol_z_spec, mol_fp_sep, mol_fp_logits, add_frac, distinct_on_bits, par_smi_idx, edit_ids
            )

        # 5) Reused Cached Analog Spectral Library features (zero extra index search!)
        direct_modcos = np.zeros(n_par, dtype=np.float64)
        in_analog_hits = np.zeros(n_par, dtype=np.float64)
        analog_top5 = np.full(n_par, np.nan, dtype=np.float64)
        analog_max_tan = np.full(n_par, np.nan, dtype=np.float64)
        analog_max_prod4 = np.full(n_par, np.nan, dtype=np.float64)
        analog_max_prod2 = np.full(n_par, np.nan, dtype=np.float64)
        same_mass_sim = np.zeros(n_par, dtype=np.float64)
        same_mass_tan = np.zeros(n_par, dtype=np.float64)
        query_best_sim = np.zeros(n_par, dtype=np.float64)

        if self.analog_generator is not None and evidence.spectra:
            q_analogs = self.analog_generator._query_analogs(evidence)
            ana_fp = self.analog_generator.structure_fingerprinter
            p_bits_ana = (
                bits_dist
                if (ana_fp.radius == self.fingerprinter.radius and ana_fp.size == self.fingerprinter.size)
                else ana_fp.bits(distinct_smiles).astype(np.float32)
            )
            p_cnt_ana = p_bits_ana.sum(axis=1)

            spec_scores = np.zeros(len(distinct_smiles), dtype=np.float64)
            valid_specs = 0
            for spec_top in q_analogs.by_spectrum:
                if not spec_top:
                    continue
                top5 = spec_top[:5]
                a_bits = ana_fp.bits([smi for smi, _ in top5]).astype(np.float32)
                a_w = np.array([w for _, w in top5], dtype=np.float64)
                a_cnt = a_bits.sum(axis=1)
                inter = (p_bits_ana @ a_bits.T).astype(np.float64)
                union = np.maximum(p_cnt_ana[:, None] + a_cnt[None, :] - inter, 1e-9)
                spec_scores += ((inter / union) @ a_w) / max(float(a_w.sum()), 1e-9)
                valid_specs += 1
            if valid_specs:
                analog_top5 = (spec_scores / valid_specs)[par_smi_idx]

            if q_analogs.pooled is not None and q_analogs.pooled.every:
                top_hits = list(q_analogs.pooled.every)
            else:
                pooled_map: dict[str, float] = {}
                for spec_top in q_analogs.by_spectrum:
                    for smi, w in spec_top:
                        if w > pooled_map.get(smi, 0.0):
                            pooled_map[smi] = float(w)
                top_hits = sorted(pooled_map.items(), key=lambda kv: -kv[1])

            if top_hits:
                query_best_sim[:] = float(top_hits[0][1])
                sim_by_smiles = dict(top_hits)
                lib_smiles = self.analog_generator.library_smiles
                for i, parent in enumerate(parents):
                    lib_smi = lib_smiles.get(parent.structure_key)
                    sv = sim_by_smiles.get(lib_smi, 0.0) if lib_smi is not None else 0.0
                    if sv <= 0.0:
                        sv = sim_by_smiles.get(parent.smiles, 0.0)
                    if sv > 0.0:
                        direct_modcos[i] = sv
                        in_analog_hits[i] = 1.0

                top20 = top_hits[:20]
                a20_bits = ana_fp.bits([smi for smi, _ in top20]).astype(np.float32)
                a20_cnt = a20_bits.sum(axis=1)
                a20_w = np.array([w for _, w in top20], dtype=np.float64)
                inter20 = (p_bits_ana @ a20_bits.T).astype(np.float64)
                union20 = np.maximum(p_cnt_ana[:, None] + a20_cnt[None, :] - inter20, 1e-9)
                tan20 = inter20 / union20
                analog_max_tan = tan20.max(axis=1)[par_smi_idx]
                analog_max_prod4 = (tan20 * (a20_w[None, :] ** 4)).max(axis=1)[par_smi_idx]
                analog_max_prod2 = (tan20 * (a20_w[None, :] ** 2)).max(axis=1)[par_smi_idx]

                h100 = [(smi, w, self._get_mass(smi)) for smi, w in top_hits[:100]]
                h100 = [(smi, w, m) for smi, w, m in h100 if m is not None]
                if h100:
                    h_masses = np.array([m for _, _, m in h100], dtype=np.float64)
                    h_sims = np.array([w for _, w, _ in h100], dtype=np.float64)
                    h_bits = ana_fp.bits([smi for smi, _, _ in h100]).astype(np.float32)
                    h_cnt = h_bits.sum(axis=1)
                    for i, parent in enumerate(parents):
                        pm = parent.exact_mass if parent.exact_mass is not None else self._get_mass(parent.smiles)
                        if pm is None or not np.isfinite(pm) or pm <= 0.0:
                            continue
                        close = np.abs(h_masses - pm) <= pm * 1e-5
                        if close.any():
                            best_h = int(np.flatnonzero(close)[np.argmax(h_sims[close])])
                            same_mass_sim[i] = float(h_sims[best_h])
                            di = int(par_smi_idx[i])
                            inter_h = float(p_bits_ana[di] @ h_bits[best_h])
                            same_mass_tan[i] = float(
                                inter_h / max(float(p_cnt_ana[di] + h_cnt[best_h] - inter_h), 1e-9)
                            )

        # 6) Mass-error-free product formula physics
        pf_expl = np.full(n_par, np.nan, dtype=np.float64)
        pf_lways = np.full(n_par, np.nan, dtype=np.float64)
        prod_has_clbr = np.zeros(n_par, dtype=np.float64)
        signs = self.sign_reader.signs(evidence.measured_spectra or evidence.spectra)
        spec_clbr = float(signs.chlorine_or_bromine)

        uniq_pfs = list(dict.fromkeys(pf for pf in prod_formulas if pf is not None))
        atoms_by_pf = {pf: _formula_atoms(pf) for pf in uniq_pfs}
        valid_pfs = [pf for pf in uniq_pfs if set(atoms_by_pf[pf]).issubset(_ALLOWED_FORMULA_ELEMENTS)]
        if valid_pfs:
            fvecs = np.vstack([formula_vector(atoms_by_pf[pf]) for pf in valid_pfs])
            fscores = self.formula_scorer.scores(evidence, fvecs)
            pf_to_u = {pf: idx for idx, pf in enumerate(valid_pfs)}
        else:
            fscores, pf_to_u = None, {}
        for i, pf in enumerate(prod_formulas):
            if pf is None:
                continue
            at = atoms_by_pf[pf]
            prod_has_clbr[i] = float(at.get("Cl", 0) > 0 or at.get("Br", 0) > 0)
            u = pf_to_u.get(pf)
            if u is not None and fscores is not None:
                pf_expl[i] = float(fscores.explained[u])
                pf_lways[i] = float(fscores.log_ways[u])

        # 7) Assemble exact 78-column matrix matching RICH_EDIT_PARENT_FEATURES
        cols: dict[str, np.ndarray] = {}

        def add_zgr(name: str, arr: np.ndarray, *, with_rank: bool = False) -> None:
            z, g, lr = _z_gap_lrank(arr)
            cols[f"{name}_z"] = z
            cols[f"{name}_gap"] = g
            if with_rank:
                cols[f"{name}_lrank"] = lr

        add_zgr("rte_own_whole", rte_own_whole)
        add_zgr("rte_vp_whole", rte_vp_whole, with_rank=True)
        add_zgr("rte_vp_whole_pw", rte_vp_whole_pw)
        add_zgr("rte_vp_cos", rte_vp_cos)
        add_zgr("rte_vp_cos_pw", rte_vp_cos_pw)
        add_zgr("rte_vp_cos_max", rte_vp_cos_max)
        add_zgr("rte_vp_leg", rte_vp_leg)
        add_zgr("rte_vp_e1", rte_vp_e1)
        add_zgr("rte_vp_e2", rte_vp_e2)
        add_zgr("rte_shift_e1", rte_shift_e1)
        cols["rte_vp_minus_own"] = rte_vp_whole - rte_own_whole
        cols["rte_vp_cos_minus_own"] = rte_vp_cos - rte_own_cos
        cols["rte_e1_gain"] = rte_vp_e1 - rte_own_e1

        add_zgr("fp_sep", fp_sep)
        add_zgr("fp_sep_norm", fp_sep_norm)
        add_zgr("fp_sep_pw", fp_sep_pw)
        add_zgr("fp_tanimoto", fp_tan)
        add_zgr("fp_precision", fp_prec)
        add_zgr("fp_recall", fp_rec)
        cols["fp_dir_asym"] = edit_sign * (fp_prec - fp_rec)
        add_zgr("fp_logodds", fp_logodds)
        add_zgr("fp_conf_fp", fp_conf_fp)

        add_zgr("vc_rte_cos", vc_rte_cos)
        cols["vc_rte_cos_gain"] = vc_rte_cos_gain
        add_zgr("vc_fp_sep", vc_fp_sep)
        add_zgr("vc_fp_sep_norm", vc_fp_sep_norm)
        cols["vc_fp_sep_gain"] = vc_fp_sep_gain
        add_zgr("vc_fp_tan", vc_fp_tan)
        add_zgr("vc_fp_loglik", vc_fp_loglik)

        cols["epnet_score"] = epnet_score
        add_zgr("epnet_score", epnet_score, with_rank=True)
        cols["epnet_edit_bias"] = epnet_edit_bias
        add_zgr("epnet_edit_bias", epnet_edit_bias)
        cols["we_epnet_score_z"], cols["we_epnet_score_gap"] = _within_edit_z_gap(epnet_score, edit_ids)

        cols["parent_direct_modcos"] = direct_modcos
        add_zgr("parent_direct_modcos", direct_modcos)
        cols["parent_in_analog_hits"] = in_analog_hits
        add_zgr("parent_analog_top5", analog_top5)
        add_zgr("parent_analog_max_tan", analog_max_tan)
        add_zgr("parent_analog_max_prod4", analog_max_prod4)
        add_zgr("parent_analog_max_prod2", analog_max_prod2)
        cols["parent_same_mass_analog_sim"] = same_mass_sim
        cols["parent_same_mass_analog_tan"] = same_mass_tan
        cols["query_best_analog_sim"] = query_best_sim

        cols["rte_vp_plus_fp_sep_z"] = cols["rte_vp_whole_z"] + cols["fp_sep_z"]
        cols["tri_rte_sep_ana_z"] = (
            cols["rte_vp_whole_z"] + cols["fp_sep_z"] + np.nan_to_num(cols["parent_analog_max_prod4_z"], nan=0.0)
        )
        cols["quad_rte_sep_ana_ep_z"] = (
            cols["rte_vp_whole_z"]
            + cols["fp_sep_z"]
            + np.nan_to_num(cols["parent_analog_max_prod4_z"], nan=0.0)
            + np.nan_to_num(cols["epnet_score_z"], nan=0.0)
        )

        add_zgr("prod_formula_explained", pf_expl)
        add_zgr("prod_formula_log_ways", pf_lways)
        cols["product_passes_adduct"] = prod_pass_add
        cols["clbr_mismatch"] = spec_clbr * (1.0 - prod_has_clbr)

        cols["we_rte_vp_whole_z"], cols["we_rte_vp_whole_gap"] = _within_edit_z_gap(rte_vp_whole, edit_ids)
        cols["we_fp_sep_z"], _ = _within_edit_z_gap(fp_sep, edit_ids)
        cols["we_vc_fp_sep_z"], _ = _within_edit_z_gap(vc_fp_sep, edit_ids)
        cols["we_vc_rte_cos_z"], _ = _within_edit_z_gap(vc_rte_cos, edit_ids)
        _, cols["we_parent_analog_top5_gap"] = _within_edit_z_gap(analog_top5, edit_ids)

        has_direct = float(any(s.adduct in DIRECT_ADDUCTS for s in evidence.spectra))
        few_peaks = float(max((len(s.mzs) for s in evidence.spectra), default=0) < 5)
        cols["edit_mass_change"] = edit_dmas
        cols["abs_edit_mass_change"] = np.abs(edit_dmas)
        cols["log_n_edit_sites"] = np.log1p(sites)
        cols["log_n_parents_in_edit"] = np.log1p(n_in_edit)
        cols["has_direct_ion"] = np.full(n_par, has_direct, dtype=np.float64)
        cols["few_peaks"] = np.full(n_par, few_peaks, dtype=np.float64)

        matrix = np.column_stack([cols[name] for name in RICH_EDIT_PARENT_FEATURES])
        return ExtractedEditFeatures(matrix=matrix, query_sep_logits=mol_fp_sep)


class ConditionalLogitRanker:
    """L2-regularized listwise conditional logistic regression (softmax cross-entropy per molecule)."""

    def __init__(
        self,
        medians: Sequence[float],
        means: Sequence[float],
        stds: Sequence[float],
        weights: Sequence[float],
    ):
        self.medians = np.asarray(medians, dtype=np.float64)
        self.means = np.asarray(means, dtype=np.float64)
        self.stds = np.maximum(np.asarray(stds, dtype=np.float64), 1e-6)
        self.weights = np.asarray(weights, dtype=np.float64)

    def scores(self, features: np.ndarray) -> np.ndarray:
        if not len(features):
            return np.zeros(0, dtype=np.float64)
        x = np.asarray(features, dtype=np.float64)
        imputed = np.where(np.isfinite(x), x, self.medians[None, :])
        normed = (imputed - self.means[None, :]) / self.stds[None, :]
        return normed @ self.weights

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "medians": self.medians.tolist(),
            "means": self.means.tolist(),
            "stds": self.stds.tolist(),
            "weights": self.weights.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> ConditionalLogitRanker:
        return cls(data["medians"], data["means"], data["stds"], data["weights"])

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        labels: np.ndarray,
        group_sizes: np.ndarray,
        *,
        l2: float = 45.0,
        maxiter: int = 200,
    ) -> ConditionalLogitRanker:
        """Fit conditional logit with ghost-row filtering (groups with zero positives dropped)."""
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        sizes = np.asarray(group_sizes, dtype=np.int64)
        med = np.nanmedian(x, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        x_imp = np.where(np.isfinite(x), x, med[None, :])
        mu = x_imp.mean(axis=0)
        sd = np.maximum(x_imp.std(axis=0), 1e-6)
        x_norm = (x_imp - mu[None, :]) / sd[None, :]

        starts = np.cumsum(np.concatenate(([0], sizes[:-1]))) if len(sizes) else np.empty(0, dtype=np.int64)
        has_pos = np.add.reduceat(y, starts) > 0.0 if len(sizes) else np.zeros(0, dtype=bool)
        keep = np.repeat(has_pos, sizes) if len(sizes) else np.zeros(0, dtype=bool)
        xa, ya = x_norm[keep], y[keep]
        asizes = sizes[has_pos]
        if not len(asizes):
            return cls(med, mu, sd, np.zeros(x.shape[1], dtype=np.float64))
        astarts = np.cumsum(np.concatenate(([0], asizes[:-1])))
        y_sums = np.add.reduceat(ya, astarts)
        y_norm = ya / np.repeat(np.where(y_sums > 0.0, y_sums, 1.0), asizes)
        n_q = float(len(asizes))

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            s = xa @ w
            row_max = np.repeat(np.maximum.reduceat(s, astarts), asizes)
            s_sh = s - row_max
            exp_s = np.exp(s_sh)
            sum_exp = np.add.reduceat(exp_s, astarts)
            probs = exp_s / np.repeat(sum_exp, asizes)
            nll = -(np.sum(y_norm * s_sh) - np.sum(np.log(sum_exp))) / n_q
            grad = (xa.T @ (probs - y_norm)) / n_q + (l2 / n_q) * w
            return float(nll + 0.5 * (l2 / n_q) * float(w @ w)), grad

        res = minimize(loss_and_grad, np.zeros(xa.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        return cls(med, mu, sd, res.x)


def _train_listwise_lgb_texts(
    features: np.ndarray,
    labels: np.ndarray,
    group_sizes: np.ndarray,
    *,
    rounds: int,
    num_leaves: int,
    min_data_in_leaf: int,
    lambda_l2: float,
    learning_rate: float = 0.04,
    bag: int = 5,
    extra_trees: bool = False,
    feature_fraction: float = 0.7,
    threads: int = 4,
    seed_base: int = 2026,
) -> tuple[str, ...]:
    """Train bagged `listwise-softmax` LightGBM / ExtraTrees boosters with ghost-row filtering and query bagging."""
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float64)
    sizes = np.asarray(group_sizes, dtype=np.int64)
    starts = np.cumsum(np.concatenate(([0], sizes[:-1]))) if len(sizes) else np.empty(0, dtype=np.int64)
    has_pos = np.add.reduceat(y, starts) > 0.0 if len(sizes) else np.zeros(0, dtype=bool)
    keep = np.repeat(has_pos, sizes) if len(sizes) else np.zeros(0, dtype=bool)
    xa, ya = x[keep], y[keep]
    asizes = sizes[has_pos]
    astarts = np.cumsum(np.concatenate(([0], asizes[:-1]))) if len(asizes) else np.empty(0, dtype=np.int64)
    y_sums = np.add.reduceat(ya, astarts) if len(asizes) else np.empty(0, dtype=np.float64)
    y_norm = ya / np.repeat(np.where(y_sums > 0.0, y_sums, 1.0), asizes) if len(asizes) else ya

    def _make_fobj(member_sizes: np.ndarray, member_starts: np.ndarray, member_y_norm: np.ndarray):
        def fobj(preds: np.ndarray, dataset: lightgbm.Dataset) -> tuple[np.ndarray, np.ndarray]:
            del dataset
            row_max = np.repeat(np.maximum.reduceat(preds, member_starts), member_sizes)
            exp_v = np.exp(preds - row_max)
            probs = exp_v / np.repeat(np.add.reduceat(exp_v, member_starts), member_sizes)
            return probs - member_y_norm, np.maximum(probs * (1.0 - probs), 1e-6)

        return fobj

    texts: list[str] = []
    for member in range(bag):
        seed = seed_base + member * 13
        q_idx, r_idx = subsample_query_groups(asizes, fraction=0.8, seed=seed + 19)
        m_sizes = asizes[q_idx]
        m_starts = query_offsets(m_sizes)
        ds = lightgbm.Dataset(xa[r_idx], ya[r_idx], free_raw_data=False)
        ds.set_group(m_sizes)
        params = {
            "objective": _make_fobj(m_sizes, m_starts, y_norm[r_idx]),
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "min_data_in_leaf": min_data_in_leaf,
            "lambda_l2": lambda_l2,
            "feature_fraction": feature_fraction,
            "feature_fraction_bynode": 0.7 if extra_trees else 1.0,
            "extra_trees": extra_trees,
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "seed": seed,
            "feature_fraction_seed": seed + 7,
            "bagging_seed": seed + 19,
            "num_threads": threads,
            "force_col_wise": True,
            "deterministic": True,
            "verbosity": -1,
        }
        booster = lightgbm.train(params, ds, num_boost_round=rounds)
        texts.append(booster.model_to_string())
    return tuple(texts)


def _validate_companion_filename(name: str | None, field: str) -> str | None:
    """Require a companion asset filename to be a plain sibling filename with no directory components."""
    if name is None:
        return None
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in {".", ".."}:
        raise ValueError(f"{field} must be a relative sibling filename without path separators, got {name!r}")
    return name


def edit_parent_ranker_companion_files(model_path: Path) -> tuple[str, ...]:
    """Return the deduplicated relative companion filenames (`.transitions.npz`, `.adapter_v2.pt`) named by a
    `CompositeEditParentRanker` JSON file."""
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    companions: list[str] = []
    for field in ("transitions_file", "adapter_file"):
        filename = _validate_companion_filename(payload.get(field), field)
        if filename is not None and filename not in companions:
            companions.append(filename)
    return tuple(companions)


def edit_parent_ranker_trained_on_everything(path: Path) -> bool:
    """Whether a saved composite edit-parent ranker saw all validation folds `{0..4}` (`--everything`)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    meta = payload.get("metadata")
    if isinstance(meta, dict):
        flag = meta.get("trained_on_everything")
        if isinstance(flag, bool):
            return flag
        everything = meta.get("everything")
        if isinstance(everything, bool):
            return everything
        if meta.get("stage") == "everything_serving":
            return True
    return path.stem.endswith("-everything")


class CompositeEditParentRanker(BaseEditParentRanker):

    def __init__(
        self,
        cond_logit: ConditionalLogitRanker,
        lgb_model_texts: Sequence[str],
        et_model_texts: Sequence[str],
        *,
        features: Sequence[str] = RICH_EDIT_PARENT_FEATURES,
        weights: tuple[float, float, float] = (0.35, 0.30, 0.35),
        transitions_file: str | None = None,
        adapter_file: str | None = None,
        transitions: EditBitTransitions | None = None,
        adapter: EditParentAdapterEnsemble | None = None,
        metadata: dict[str, object] | None = None,
        threads: int = 1,
    ):
        if not lgb_model_texts or not et_model_texts:
            raise ValueError("CompositeEditParentRanker requires both LightGBM and ExtraTrees boosters")
        unknown = [name for name in features if name not in RICH_EDIT_PARENT_FEATURES]
        if unknown:
            raise ValueError(f"Unknown rich edit-parent features: {unknown}")
        self.cond_logit = cond_logit
        self.lgb_model_texts = tuple(lgb_model_texts)
        self.et_model_texts = tuple(et_model_texts)
        self.lgb_boosters = tuple(lightgbm.Booster(model_str=t) for t in self.lgb_model_texts)
        self.et_boosters = tuple(lightgbm.Booster(model_str=t) for t in self.et_model_texts)
        self.features = tuple(features)
        self.columns = [RICH_EDIT_PARENT_FEATURES.index(name) for name in self.features]
        self.weights = (float(weights[0]), float(weights[1]), float(weights[2]))
        self.transitions_file = _validate_companion_filename(transitions_file, "transitions_file")
        self.adapter_file = _validate_companion_filename(adapter_file, "adapter_file")
        self.transitions = transitions
        self.adapter = adapter
        self.metadata = dict(metadata or {})
        self.threads = threads

    @staticmethod
    def _norm(values: np.ndarray) -> np.ndarray:
        z, _, _ = _z_gap_lrank(values)
        return np.nan_to_num(z, nan=-10.0)

    def scores(self, features: np.ndarray) -> np.ndarray:
        """Within-molecule z-normalized weighted ensemble score over one molecule's parent matrix."""
        if not len(features):
            return np.zeros(0, dtype=np.float64)
        sel = np.asarray(features, dtype=np.float64)[:, self.columns]
        s_lr = self.cond_logit.scores(sel)
        sel32 = sel.astype(np.float32)
        s_lgb = np.mean(
            [np.asarray(b.predict(sel32, num_threads=self.threads), dtype=np.float64) for b in self.lgb_boosters],
            axis=0,
        )
        s_et = np.mean(
            [np.asarray(b.predict(sel32, num_threads=self.threads), dtype=np.float64) for b in self.et_boosters],
            axis=0,
        )
        w_lr, w_lgb, w_et = self.weights
        return w_lr * self._norm(s_lr) + w_lgb * self._norm(s_lgb) + w_et * self._norm(s_et)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "features": list(self.features),
            "weights": list(self.weights),
            "cond_logit": self.cond_logit.to_dict(),
            "lgb_model_texts": list(self.lgb_model_texts),
            "et_model_texts": list(self.et_model_texts),
            "transitions_file": self.transitions_file,
            "adapter_file": self.adapter_file,
            "metadata": self.metadata,
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        device: torch.device | None = None,
        threads: int = 1,
        local_scoring: bool = False,
    ) -> CompositeEditParentRanker:
        if local_scoring and edit_parent_ranker_trained_on_everything(path):
            raise ValueError(
                f"the edit-parent ranker {path.stem} was trained on every validation fold: score it on Kaggle only"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        t_file = _validate_companion_filename(payload.get("transitions_file"), "transitions_file")
        a_file = _validate_companion_filename(payload.get("adapter_file"), "adapter_file")
        transitions = EditBitTransitions.load(path.parent / t_file) if t_file else None
        adapter = EditParentAdapterEnsemble.load(path.parent / a_file, device=device) if a_file else None
        w = payload.get("weights", [0.35, 0.30, 0.35])
        return cls(
            cond_logit=ConditionalLogitRanker.from_dict(payload["cond_logit"]),
            lgb_model_texts=payload["lgb_model_texts"],
            et_model_texts=payload["et_model_texts"],
            features=payload["features"],
            weights=(float(w[0]), float(w[1]), float(w[2])),
            transitions_file=t_file,
            adapter_file=a_file,
            transitions=transitions,
            adapter=adapter,
            metadata=payload.get("metadata"),
            threads=threads,
        )


def fit_composite_edit_parent_ranker(
    features: np.ndarray,
    labels: np.ndarray,
    group_sizes: np.ndarray,
    *,
    feature_names: Sequence[str] = RICH_EDIT_PARENT_FEATURES,
    weights: tuple[float, float, float] = (0.35, 0.30, 0.35),
    logit_l2: float = 45.0,
    lgb_rounds: int = 140,
    lgb_num_leaves: int = 11,
    lgb_min_data_in_leaf: int = 50,
    et_rounds: int = 180,
    et_num_leaves: int = 15,
    et_min_data_in_leaf: int = 40,
    lambda_l2: float = 15.0,
    learning_rate: float = 0.04,
    bag: int = 5,
    threads: int = 4,
    transitions_file: str | None = None,
    adapter_file: str | None = None,
    transitions: EditBitTransitions | None = None,
    adapter: EditParentAdapterEnsemble | None = None,
    metadata: dict[str, object] | None = None,
) -> CompositeEditParentRanker:
    """Fit the full 3-family composite edit-parent ranker (`CondLogit` + bagged `LGB` + bagged `ExtraTrees`)."""
    cond_logit = ConditionalLogitRanker.fit(features, labels, group_sizes, l2=logit_l2)
    lgb_texts = _train_listwise_lgb_texts(
        features,
        labels,
        group_sizes,
        rounds=lgb_rounds,
        num_leaves=lgb_num_leaves,
        min_data_in_leaf=lgb_min_data_in_leaf,
        lambda_l2=lambda_l2,
        learning_rate=learning_rate,
        bag=bag,
        extra_trees=False,
        threads=threads,
        seed_base=2026,
    )
    et_texts = _train_listwise_lgb_texts(
        features,
        labels,
        group_sizes,
        rounds=et_rounds,
        num_leaves=et_num_leaves,
        min_data_in_leaf=et_min_data_in_leaf,
        lambda_l2=lambda_l2,
        learning_rate=learning_rate,
        bag=bag,
        extra_trees=True,
        threads=threads,
        seed_base=2026,
    )
    return CompositeEditParentRanker(
        cond_logit=cond_logit,
        lgb_model_texts=lgb_texts,
        et_model_texts=et_texts,
        features=feature_names,
        weights=weights,
        transitions_file=transitions_file,
        adapter_file=adapter_file,
        transitions=transitions,
        adapter=adapter,
        metadata=metadata,
        threads=1,
    )
