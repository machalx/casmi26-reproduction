
from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import lightgbm as lgb
import numpy as np
from pydantic import AliasChoices, Field, model_validator
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.candidates.astra_duel import SERVING_DUEL, duel_features, writer_wins
from src.candidates.astra_retrieval import recover_retrieval_order
from src.candidates.astra_vote import (
    VOTE_COLUMNS,
    RetrievalSignals,
    promote_generated,
    retrieval_signals,
)
from src.candidates.datamodels import PooledCandidate, PoolGroupName
from src.candidates.dual_arm_fusion import (
    DEFAULT_FALSIFY_DELTA_DEC_NET,
    DEFAULT_FALSIFY_DELTA_FG,
    DEFAULT_FALSIFY_DELTA_RTE,
    DEFAULT_TIER0_GV5_THRESHOLD,
    DEFAULT_TIER0_MAX_LIB_THRESHOLD,
    ROUND_TRIP_PLACE_SCALE,
    FalsificationVerdict,
    morgan2_fingerprint,
    morgan2_fp_and_formula,
)
from src.candidates.dual_arm_promotion import compute_three_action_gains, sigmoid, softmax_over_tau
from src.common.datamodels import FrozenModel

if TYPE_CHECKING:
    from src.candidates.wide_v6_arbitrator import WideV6ArbitratorResult

NEON_FUSION_SCHEMA_VERSION = 1

# Batch-4..6 single-source-of-truth live donor extra columns (0% NaN skew on o-new-held; ZERO Trap #5 cols!).
NEON_R_EXTRA_COLS: tuple[str, ...] = (
    # 18 library-match-quality & reliability cols (B4-1 g_eff + B5-2 Family B)
    "lib_margin_other",
    "slate_max_lib",
    "slate_second_lib",
    "is_lib_leader",
    "rr_matched_log",
    "rr_entropy",
    "rr_query_explained",
    "rr_top3_covered",
    "rr_few_pairs",
    "rr_named_twice",
    "rr_gap",
    "rr_library_covered",
    "rr_library_covered_gap",
    "rr_library_covered_margin",
    "rr_coverage",
    "leader_spec_margin_z",
    "library_score_z",
    "library_score_group_lead",
    # Group & Family C clean consensus / formula / spectral cols (B5-1, B5-3)
    "is_edits",
    "is_regioisomer",
    "is_pubchem_edit",
    "nbr_spec_weighted_tan",
    "tan_to_spec_leader",
    "same_murcko_spec_lead",
    "cluster_local_fg_margin",
    "cluster_local_judge_margin",
    "analog_score",
    "analog_score_z",
    "formula_explained",
    "formula_explained_gap",
    "formula_log_ways",
    "j_net_per_heavy_z",
    "cl_br_iso_ratio",
    "br_neg_ion",
)
_NEON_R_EXTRA_IDX: dict[str, int] = {name: i for i, name in enumerate(NEON_R_EXTRA_COLS)}

NEON_D_EXTRA_COLS: tuple[str, ...] = (
    "fg_idf_cosine",
    "fg_min_scan",
    "fg_pred_prec",
    "fg_excl_net",
    "writer_member_share",
    "writer_seq_score",
    "seq_z",
    "seq_gap_norm",
    "stage2_pure_untouched_z",
    "dec_formula_z",
    "dec_spec_minus_net_z",
    "dec_spec_min",
    "dec_spec_std",
    "dec_spec_range",
    "j_spec_range_norm",
    "rtr_d2z",
    "rdkit_heavy_atoms",
    "rdkit_ring_count",
    "rdkit_aromatic_rings",
)
_NEON_D_EXTRA_IDX: dict[str, int] = {name: i for i, name in enumerate(NEON_D_EXTRA_COLS)}

# Strictly library-match-quality 19-column schema for one-sided false-library gate (`[B4-1]`).
FALSE_LIB_GATE_COLUMNS: tuple[str, ...] = (
    "slate_max_lib",
    "slate_second_lib",
    "lib_gap_12",
    "lib_lead_margin_other",
    "rr_matched_log",
    "rr_entropy",
    "rr_query_explained",
    "rr_top3_covered",
    "rr_few_pairs",
    "rr_named_twice",
    "rr_gap",
    "rr_library_covered",
    "rr_library_covered_margin",
    "rr_coverage",
    "lib_lead_fg",
    "lib_lead_rte",
    "lib_lead_dec_net",
    "lib_lead_is_r1",
    "old_g_v5",
)

# Batch-2 zero-GPU parity-verified live donor columns appended to `VOTE_COLUMNS` (`[B2-1]..[B2-3]`).
NEON_B2_EXTRA_COLUMNS: tuple[str, ...] = (
    # B2-1: struct_tan (+4; Trap-1 exact `tan_to_r_star` vs R1, RTE-free `tan_to_pure_base1`)
    "d1_tan_to_r_star",
    "d1_tan_to_pure_base1",
    "d1_max_tan_pool15",
    "d1_max_tan_beam5_other",
    # B2-2: CrossArmDRanker (+3)
    "d1_stage2_cross_score_z",
    "d1_is_crossover",
    "d1_cross_frag_balance",
    # B2-3: judge_multiscan (+4)
    "r1_j_spec_min_z",
    "d1_j_spec_min_z",
    "d1_j_spec_std_z",
    "d1_dec_net_per_heavy",
)
NEON_B2_VOTE_COLUMNS: tuple[str, ...] = VOTE_COLUMNS + NEON_B2_EXTRA_COLUMNS

# Batch-5 curated zero-GPU live donor columns (ZERO Trap #5, ZERO fg2_spread, Parity #6 fixed!).
NEON_B5_CUR_A_COLUMNS: tuple[str, ...] = (
    "h_pr",
    "top5_mass_pr",
    "h_pd",
    "top5_mass_pd",
    "s_r0_raw",
    "s_c1_0_raw",
    "s_d0_raw",
    "same_formula_r1_d1",
    "r1_is_edits_or_regio",
    "r1_is_regioisomer",
    "count_dual_beam_arm_d",
    "frac_echo_arm_d",
)
NEON_B5_CUR_B_COLUMNS: tuple[str, ...] = (
    "r1_rr_matched_log",
    "r1_rr_coverage",
    "r1_rr_library_covered",
    "r1_rr_query_explained",
    "r1_rr_entropy",
    "r1_lib_margin_other",
    "r1_leader_spec_margin_z",
)
NEON_B5_CUR_C_COLUMNS: tuple[str, ...] = (
    "r1_nbr_spec_weighted_tan",
    "r1_cluster_local_judge_margin",
    "r1_cluster_local_fg_margin",
    "r1_pr_z",
    "r1_analog_score",
    "r1_formula_explained",
)
NEON_B5_CUR_D_COLUMNS: tuple[str, ...] = (
    "d1_fg_pred_prec",
    "d1_fg_excl_net",
    "d1_dec_spec_z",
    "d1_dec_formula_z",
    "d1_dec_spec_minus_net_z",
    "d1_rtr_minus_rte_z",
    "d1_penta_with_rtr_z",
    "d1_writer_member_share",
    "d1_seq_gap_norm",
    "d1_d_decs_vs_base_max",
    "d1_rdkit_heavy_atoms",
    "d1_fp_sep_gap",
)
# CurStrict25 (65f) for Batch-5 3-view NeonVote; CurStrict37 (77f) for Batch-5/6 CalibratedPiD.
NEON_B5_VOTE_COLUMNS: tuple[str, ...] = (
    NEON_B2_VOTE_COLUMNS + NEON_B5_CUR_A_COLUMNS + NEON_B5_CUR_B_COLUMNS + NEON_B5_CUR_C_COLUMNS
)
NEON_B5_PID_COLUMNS: tuple[str, ...] = NEON_B5_VOTE_COLUMNS + NEON_B5_CUR_D_COLUMNS
_VOTE_SCHEMAS = (VOTE_COLUMNS, NEON_B2_VOTE_COLUMNS, NEON_B5_VOTE_COLUMNS, NEON_B5_PID_COLUMNS)

# Compact parity-verified within-Arm-D pairwise columns for `D1 vs D2..D5` reranking (`[B2-4]`).
WITHIN_ARM_D_COLUMNS: tuple[str, ...] = (
    "d_cross_z",
    "d_s_d",
    "d_fg",
    "d_fg_z",
    "d_fg_gap",
    "d_rte",
    "d_rte_z",
    "d_fp_sep",
    "d_fp_sep_z",
    "d_dec_net",
    "d_dec_spec_z",
    "d_dec_net_z",
    "d_j_spec_min_z",
    "d_j_spec_std_z",
    "d_dec_net_per_heavy",
    "d_tan_to_r_star",
    "d_tan_to_pure_base1",
    "d_max_tan_pool15",
    "d_max_tan_beam5_other",
    "d_zipf",
    "d_seq_inv_rank",
    "inc_cross",
    "ch_cross",
    "inc_both",
    "ch_both",
    "ch_log_rank",
)

# Strictly doc-free 18-column schema for guarded same-catalog `R1 vs SelR1` leg judge (`[B3-3]`).
# ZERO `arm_r_pos`, ZERO `raw_selector_score`, ZERO documentation features.
ARM_R_SEL1_COLUMNS: tuple[str, ...] = (
    "s_r_gap",
    "s_r_a",
    "lib_a",
    "lib_b",
    "lib_delta",
    "fg_a",
    "fg_delta",
    "fg_idf_delta",
    "rte_a",
    "rte_delta",
    "fp_sep_delta",
    "dec_net_delta",
    "rtr_z_delta",
    "spec_sel_z_delta",
    "pr_z_delta",
    "db_a",
    "pc_a",
    "g_v5",
)
# Batch-5 strictly doc-free Family-C clean Arm-R extension (`+9fClean`, ZERO `fg2_spread`!).
ARM_R_SEL1_B5_EXTRA_COLUMNS: tuple[str, ...] = (
    "r1_rtr_d2z_z",
    "r1_analog_score",
    "r1_j_net_per_heavy_z",
    "r1_same_murcko_spec_lead",
    "delta_tan_to_spec_leader",
    "r1_formula_explained",
    "r1_formula_log_ways",
    "r1_fg_idf_cosine",
    "r1_nbr_spec_weighted_tan",
)
ARM_R_SEL1_B5_COLUMNS: tuple[str, ...] = ARM_R_SEL1_COLUMNS + ARM_R_SEL1_B5_EXTRA_COLUMNS

# Batch-9 (`[B9-1..2]`): Catalog-blind, 0.00% NaN-skew Arm-R cross-arm formula & Morgan2 consensus schema.
ARM_R_CONSENSUS_5_COLUMNS: tuple[str, ...] = (
    "f_mass_d",
    "same_f_d1",
    "w_tan_d",
    "tan_d1",
    "w_tan_r",
)

# Batch-12 (`[B12-4]`): Catalog-blind, doc-free, zero-`tan_to_r1`, 0.00% NaN-skew joint union 2..25 calibrator schema.
SLOT_CALIB_16_COLUMNS: tuple[str, ...] = (
    "beats_r1_n_mod",
    "d_fg_vs_r1",
    "d_rte_vs_r1",
    "d_fps_vs_r1",
    "d_dec_vs_r1",
    "d_fg_idf_vs_r1",
    "u_fg_z",
    "u_dec_z",
    "u_spec_comp_z",
    "arm_n_mod_best",
    "w_tan_other_ex_lock",
    "f_mass_other",
    "self_cluster_size70_w_spec",
    "self_cluster_max_tan_better_spec",
    "d_both_writers",
    "log_k_arm",
)

SLOT_CALIB_18_COLUMNS: tuple[str, ...] = (
    *SLOT_CALIB_16_COLUMNS,
    "gap_to_arm_leader",
    "is_arm_d",
)

# Clean 12-feature query-level columns for calibrated pi_D(q) (`[B1-3]`).
# Every column is computable identically from WideV6ArbitratorResult + RetrievalSignals + NeonArmDSignals.
PI_D_CAL_COLUMNS: tuple[str, ...] = (
    "top1_in_cat",
    "r_evt_top1_z",
    "r_max_fg",
    "r_max_rte",
    "r_max_dec_net",
    "duel_delta_fg",
    "duel_delta_rte",
    "duel_delta_dec_net",
    "d_top_consensus_ok",
    "g_v5",
    "max_lib",
    "both_writers",
)

# Exact 20-column schema matching `src.candidates.astra_duel.duel_features` order.
DUEL_COLUMNS: tuple[str, ...] = (
    "both_writers",
    "in_wr1",
    "in_fp4",
    "delta_fg",
    "delta_rte",
    "delta_dec_net",
    "pi_d",
    "g_v5",
    "max_lib",
    "log_prob_ratio",
    "pr",
    "pd",
    "r_is_pubchem",
    "r_is_database",
    "r_fg",
    "r_rte",
    "r_lib",
    "r_fp_sep",
    "r_dec_net",
    "d_dec_net",
)


# Batch-8 (`[B8-1..B8-5]`): 100% live-parity within-Arm-D candidate-level EMRR schemas.
# Every column extracts cleanly from existing `NeonArmDSignals` + `PooledCandidate` + `result.s_d`:
# ZERO `tan_to_r1`/`max_tan_pool15`, ZERO Trap #5, ZERO unscaled 20x RTE, 0.00% NaN skew.
ARM_D_LR_26_COLUMNS: tuple[str, ...] = (
    "sd_z",
    "sd_gap",
    "cross_uz",
    "cross_ugap",
    "fg_uz",
    "fg_ugap",
    "fg_pred_prec",
    "fg_excl_net",
    "rte_uz",
    "rte_ugap",
    "rtr_uz",
    "rtr_ugap",
    "rtr_minus_rte_z",
    "fps_uz",
    "fps_ugap",
    "decn_uz",
    "decn_ugap",
    "decs_uz",
    "dec_net_per_heavy",
    "j_spec_min_z",
    "dec_formula_z",
    "writer_zipf_weight",
    "writer_seq_inv_rank",
    "writer_member_share",
    "tan_to_pure_base1",
    "max_tan_beam5_other",
)
ARM_D_LR_32_COLUMNS: tuple[str, ...] = (
    *ARM_D_LR_26_COLUMNS,
    "fg_idf_uz",
    "fg_min_uz",
    "spec_comp_z",
    "nonfg_comp_z",
    "min_mod_z",
    "n_mod_best",
)
ARM_D_LR_40_COLUMNS: tuple[str, ...] = (
    *ARM_D_LR_32_COLUMNS,
    "d_tan_mean_top5_sd",
    "d_tan_mean_top10_sd",
    "d_nbr_tan_w_spec",
    "d_cluster_size70_w_spec",
    "d_cluster_spec_margin",
    "d_cluster_sd_margin",
    "d_cluster_max_tan_better_spec",
    "d_cluster_max_tan_better_sd",
)
ARM_D_LR_43_COLUMNS: tuple[str, ...] = (
    *ARM_D_LR_40_COLUMNS,
    "d_form_spec_rk_inv",
    "d_form_w_spec",
    "d_form_sd_margin",
)
ARM_D_TREE_92_COLUMNS: tuple[str, ...] = (
    # Raw & formula-grouped live signals (40f; ZERO s_d, ZERO tan_to_r1/max_tan_pool15)
    "fg_score",
    "fg_pred_prec",
    "fg_excl_net",
    "fg_z",
    "fg_gap",
    "rte_scaled",
    "rtr_d2z",
    "rte_z",
    "rtr_minus_rte_z",
    "penta_with_rtr_z",
    "fp_sep_score",
    "fp_sep_z",
    "fp_sep_gap",
    "dec_net",
    "dec_spectra",
    "dec_formula",
    "dec_spec_z",
    "dec_net_z",
    "dec_formula_z",
    "dec_spec_minus_net_z",
    "dec_net_per_heavy",
    "j_spec_min_z",
    "j_spec_std_z",
    "j_spec_range_norm",
    "stage2_cross_score_z",
    "stage2_pure_untouched_z",
    "writer_seq_inv_rank",
    "writer_zipf_weight",
    "writer_member_share",
    "in_wr1",
    "in_fp4",
    "both_writers",
    "is_crossover",
    "is_cbw_echo",
    "d_decs_vs_base_max",
    "tan_to_pure_base1",
    "max_tan_beam5_other",
    "rdkit_heavy_atoms",
    "rdkit_ring_count",
    "rdkit_aromatic_rings",
    # Within-union.arm_d z/gap/tie-avg-rank & multi-modal composites (36f)
    "fg_idf_cosine",
    "fg_min_scan",
    "fg_uz",
    "fg_ugap",
    "fg_urkn",
    "rte_uz",
    "rte_ugap",
    "rte_urkn",
    "rtr_uz",
    "rtr_ugap",
    "rtr_urkn",
    "fps_uz",
    "fps_ugap",
    "fps_urkn",
    "decn_uz",
    "decn_ugap",
    "decn_urkn",
    "decs_uz",
    "decs_ugap",
    "fg_idf_uz",
    "fg_idf_ugap",
    "fg_min_uz",
    "fg_min_ugap",
    "cross_uz",
    "cross_ugap",
    "zipf_uz",
    "zipf_ugap",
    "spec_comp_z",
    "spec_comp_gap",
    "spec_comp_rkn",
    "nonfg_comp_z",
    "nonfg_comp_gap",
    "nonfg_comp_rkn",
    "n_mod_best",
    "min_mod_z",
    "max_mod_z",
    # s_d-FREE Morgan2 beam-cluster self-consensus (10f)
    "d_tan_mean_top5_spec",
    "d_tan_max_top5_spec",
    "d_tan_mean_top10_spec",
    "d_nbr_tan_w_spec",
    "d_cnt_tan70",
    "d_cnt_tan85",
    "d_cluster_spec_margin",
    "d_cluster_is_spec_leader",
    "d_cluster_max_tan_better_spec",
    "d_cluster_size70_w_spec",
    # s_d-FREE Hill formula-group consensus (6f)
    "d_form_share_all",
    "d_form_share_top10_sp",
    "d_form_w_spec",
    "d_is_top_form",
    "d_form_spec_rk_inv",
    "d_n_unique_forms",
)
# Batch 11 (`[B11-3..4]`): Zero-GPU Bemis/Generic Murcko scaffold + Cluster85/robust spectral Arm-D features (12f).
ARM_D_MURCKO_6_COLUMNS: tuple[str, ...] = (
    "d_murcko_w_spec",
    "d_murcko_w_sd",
    "d_murcko_share",
    "d_murcko_spec_rk_inv",
    "d_murcko_sd_margin",
    "d_gen_murcko_sd_margin",
)
ARM_D_ROBUST_6_COLUMNS: tuple[str, ...] = (
    "d_cluster_size85_w_spec",
    "d_form_spec_margin",
    "d_trimmed_spec_z",
    "d_median_mod_z",
    "d_spec_std",
    "d_nbr_tan_w_sd",
)
ARM_D_LR_55_MR_COLUMNS: tuple[str, ...] = (
    *ARM_D_LR_43_COLUMNS,
    *ARM_D_MURCKO_6_COLUMNS,
    *ARM_D_ROBUST_6_COLUMNS,
)

ARM_D_LR_54_MR_COLUMNS: tuple[str, ...] = tuple(c for c in ARM_D_LR_55_MR_COLUMNS if c != "dec_formula_z")
# Batch 17 (`[B17-1]`, `[B17-2]`): Formula-free 56f ordering + 59f 3-judge tail-probability calibration.
ARM_D_LR_56_MR_COLUMNS: tuple[str, ...] = (*ARM_D_LR_54_MR_COLUMNS, "d_cnt_tan85", "stage2_pure_untouched_z")
ARM_D_SM_J3_59_COLUMNS: tuple[str, ...] = (*ARM_D_LR_56_MR_COLUMNS, "wf_f_ex_s", "wf_spec8_j3", "gf_disc_s")
ARM_D_SM_J3_EXTRA_COLUMNS_SET: frozenset[str] = frozenset({"wf_f_ex_s", "wf_spec7_j3", "wf_spec8_j3", "gf_disc_s"})
ARM_D_J3_RESID_COLUMNS_SET: frozenset[str] = frozenset({"wf_f_ex_s", "wf_spec7_j3", "d_cl80_m_j3v2", "d_cl85_m_j3v2"})
ARM_R_R1_MH_J3_2_COLUMNS: tuple[str, ...] = ("r_cl80_m_j3", "wf_f_ex_s")
SLOT_CALIB_J3_V3_COLUMNS_SET: frozenset[str] = frozenset(
    {"r_disc_z", "orth_rtr10", "r_fg_z", "wf_f_rtr_s", "wf_f_ex_s", "r_cl80_m_wf_f_ex", "r_cl80_m_j3"}
)
TAIL_CALIB_J3_4_COLUMNS: tuple[str, ...] = (
    "d_max_disc_m_r",
    "d_max_rtr_m_r",
    "d_top3_u_j3_m_r",
    "frac_top5_u_d_j3",
)
_ARM_D_MURCKO_COLUMNS_SET: frozenset[str] = frozenset(ARM_D_MURCKO_6_COLUMNS)
ARM_D_EMRR_ALL_COLUMNS_SET: frozenset[str] = frozenset(ARM_D_LR_55_MR_COLUMNS) | frozenset(ARM_D_TREE_92_COLUMNS)


def _finite(value: float | None) -> float:
    if value is None:
        return math.nan
    f = float(value)
    return f if math.isfinite(f) else math.nan


def _gap(a: float, b: float) -> float:
    return float(np.clip(np.log((a + 1e-8) / (b + 1e-8)), -8.0, 8.0))


def _prob_entropy(probs: np.ndarray) -> float:
    q = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return float(-np.sum(q * np.log(q)))


def _apply_platt(p: float, params: tuple[float, float] | None) -> float:
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    if params is None:
        return pc
    a, b = params
    return sigmoid(a * math.log(pc / (1.0 - pc)) + b)


def _shift_prob(p: float, offset: float) -> float:
    if offset == 0.0:
        return p
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return sigmoid(math.log(pc / (1.0 - pc)) + offset)


def hill_formula(smiles: str) -> str:
    """Return canonical Hill molecular formula for `smiles`, or `""` if unparseable (`[B12-1]` single-parse)."""
    return morgan2_fp_and_formula(smiles)[1]


@lru_cache(maxsize=65536)
def murcko_scaffold_smiles(smiles: str) -> tuple[str, str]:
    """Return `(bemis_murcko_smiles, generic_murcko_smiles)` for `smiles`, or `("", "")` if acyclic/invalid."""
    if not smiles:
        return "", ""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return "", ""
        try:
            scaf = MurckoScaffold.GetScaffoldForMol(mol)
            if scaf is None or scaf.GetNumAtoms() == 0:
                return "", ""
            bm = Chem.MolToSmiles(scaf, isomericSmiles=False)
            gen = MurckoScaffold.MakeScaffoldGeneric(scaf)
            gm = Chem.MolToSmiles(gen, isomericSmiles=False) if (gen is not None and gen.GetNumAtoms() > 0) else ""
            return bm, gm
        except Exception:
            return "", ""


def scale_offline_crossover_rte(rte_score: float | None, is_crossover: bool) -> float:
    """Convert offline capture crossover `rte_score` (20x unscaled) to live `RoundTripPlaceScorer` units."""
    val = _finite(rte_score)
    if not math.isfinite(val):
        return math.nan
    return val * ROUND_TRIP_PLACE_SCALE if is_crossover else val


def normalize_serving_rte(rte_score: float | None, is_crossover: bool = False) -> float:
    """Guard against accidental 20x unscaled crossover RTE while preserving live cosine-scaled values."""
    val = _finite(rte_score)
    if not math.isfinite(val):
        return math.nan
    if is_crossover and abs(val) > 2.0:
        return val * ROUND_TRIP_PLACE_SCALE
    return val


def resolve_fg2_mean(
    fg_score: float | None,
    fg_np: float | None = None,
    fg_gen: float | None = None,
) -> float:
    """Return unified `0.5 * (fg_np + fg_gen)` matching Arm R's `fragment_explanation`, falling back to `fg_score`."""
    np_v = _finite(fg_np)
    gen_v = _finite(fg_gen)
    if math.isfinite(np_v) and math.isfinite(gen_v):
        return 0.5 * (np_v + gen_v)
    return _finite(fg_score)


class NeonRetrievalSignals(RetrievalSignals):
    """Extended live-to-offline parity-aligned Arm-R signals for Neon-Astra Batches 2-6."""

    j_spec_min_z: float = math.nan
    fg_idf_cosine: float = math.nan
    rtr_d2z_z: float = math.nan
    spec_sel_z: float = math.nan
    pr_z: float = math.nan
    s_c1: float = math.nan
    s_r: float = math.nan
    smiles: str = ""
    extra: tuple[float, ...] = ()

    def extra_value(self, col: str) -> float:
        idx = _NEON_R_EXTRA_IDX.get(col)
        if idx is None or idx >= len(self.extra):
            return math.nan
        return _finite(self.extra[idx])


def neon_retrieval_signals(
    candidates: Sequence[PooledCandidate],
    matrix: np.ndarray,
    indices: Mapping[str, int],
    scans: np.ndarray | None,
    formulas: np.ndarray | None,
    *,
    s_c1: Sequence[float] | np.ndarray | None = None,
    s_r: Sequence[float] | np.ndarray | None = None,
) -> dict[str, NeonRetrievalSignals]:
    """Build `NeonRetrievalSignals` directly from live `X_r` matrix + scan-wise judge arrays."""
    base_map = retrieval_signals(candidates, matrix, indices, scans, formulas)
    idx_jmin = indices.get("j_spec_min_z")
    idx_fg_idf = indices.get("fg_idf_cosine")
    idx_rtr = indices.get("rtr_d2z_z")
    idx_spec_sel = indices.get("spec_sel_z")
    idx_pr = indices.get("pr_z")
    extra_indices = tuple(indices.get(name) for name in NEON_R_EXTRA_COLS)

    def _col(row_i: int, col_i: int | None) -> float:
        if col_i is None or row_i >= matrix.shape[0] or col_i >= matrix.shape[1]:
            return math.nan
        return _finite(float(matrix[row_i, col_i]))

    out: dict[str, NeonRetrievalSignals] = {}
    for i, c in enumerate(candidates):
        base = base_map[c.smiles]
        out[c.smiles] = NeonRetrievalSignals(
            position=base.position,
            decoder_score=base.decoder_score,
            dec_net=base.dec_net,
            fragment_explanation=base.fragment_explanation,
            tower_score=base.tower_score,
            fingerprint_separation_score=base.fingerprint_separation_score,
            library_score=base.library_score,
            is_database=base.is_database,
            is_pubchem=base.is_pubchem,
            j_spec_min_z=_col(i, idx_jmin),
            fg_idf_cosine=_col(i, idx_fg_idf),
            rtr_d2z_z=_col(i, idx_rtr),
            spec_sel_z=_col(i, idx_spec_sel),
            pr_z=_col(i, idx_pr),
            s_c1=_finite(s_c1[i]) if (s_c1 is not None and i < len(s_c1)) else math.nan,
            s_r=_finite(s_r[i]) if (s_r is not None and i < len(s_r)) else math.nan,
            smiles=c.smiles,
            extra=tuple(_col(i, col_i) for col_i in extra_indices),
        )
    return out


def restore_neon_selector_positions(
    signals: Mapping[str, NeonRetrievalSignals],
    selector: Sequence[PooledCandidate],
) -> dict[str, NeonRetrievalSignals]:
    """Restore selector rank positions onto `NeonRetrievalSignals` (0 = absent from selector)."""
    positions = {c.smiles: i + 1 for i, c in enumerate(selector)}
    return {s: v.model_copy(update={"position": positions.get(s, 0)}) for s, v in signals.items()}


class NeonArmDSignals(FrozenModel):
    """Parity-aligned Arm-D candidate signals keyed by `candidate.smiles` for all `union.arm_d`."""

    fg2_mean: float = math.nan
    tan_to_r_star: float = math.nan
    tan_to_pure_base1: float = math.nan
    max_tan_pool15: float = math.nan
    max_tan_beam5_other: float = math.nan
    stage2_cross_score_z: float = math.nan
    is_crossover: float = 0.0
    cross_frag_balance: float = math.nan
    j_spec_min_z: float = math.nan
    j_spec_std_z: float = math.nan
    dec_net_per_heavy: float = math.nan
    fg_z: float = math.nan
    fg_gap: float = math.nan
    rte_z: float = math.nan
    fp_sep_z: float = math.nan
    dec_spec_z: float = math.nan
    dec_net_z: float = math.nan
    writer_seq_inv_rank: float = math.nan
    arm_d_score: float = math.nan
    # Batch-5 Parity-#6 live `WIDE_V6_D_COLS` fields (keeps `len(NEON_D_EXTRA_COLS) == 19`).
    rtr_minus_rte_z: float = math.nan
    penta_with_rtr_z: float = math.nan
    d_decs_vs_base_max: float = math.nan
    fp_sep_gap: float = math.nan
    # Scaled RTE (live `RoundTripPlaceScorer` units; computed automatically by `neon_arm_d_signals`).
    rte_scaled: float = math.nan
    smiles: str = ""
    extra: tuple[float, ...] = ()

    def extra_value(self, col: str) -> float:
        idx = _NEON_D_EXTRA_IDX.get(col)
        if idx is None or idx >= len(self.extra):
            return math.nan
        return _finite(self.extra[idx])


def neon_arm_d_signals(
    arm_d_candidates: Sequence[PooledCandidate],
    x_d_raw: np.ndarray,
    d_col_idx: Mapping[str, int],
    s_d_scores: Sequence[float] | np.ndarray,
    *,
    is_crossover: Sequence[bool] | np.ndarray | None = None,
    fg_np: Sequence[float] | None = None,
    fg_gen: Sequence[float] | None = None,
    tan_to_pure_base1: Sequence[float] | None = None,
    max_tan_pool15: Sequence[float] | None = None,
    max_tan_beam5_other: Sequence[float] | None = None,
    cross_frag_balance: Sequence[float] | None = None,
) -> dict[str, NeonArmDSignals]:
    """Extract `NeonArmDSignals` keyed by `candidate.smiles` directly from live `X_d_raw` + `s_d`."""
    if not arm_d_candidates:
        return {}
    mat = np.asarray(x_d_raw, dtype=np.float64)

    def _col(row_i: int, name: str) -> float:
        col_i = d_col_idx.get(name)
        if col_i is None or mat.ndim != 2 or row_i >= mat.shape[0] or col_i >= mat.shape[1]:
            return math.nan
        return _finite(float(mat[row_i, col_i]))

    def _seq_or_col(seq: Sequence[float] | None, row_i: int, name: str) -> float:
        if seq is not None and row_i < len(seq):
            v = _finite(seq[row_i])
            if math.isfinite(v):
                return v
        return _col(row_i, name)

    out: dict[str, NeonArmDSignals] = {}
    for i, c in enumerate(arm_d_candidates):
        if is_crossover is not None and i < len(is_crossover):
            cross_f = 1.0 if bool(is_crossover[i]) else 0.0
        else:
            raw_c = _col(i, "is_crossover")
            cross_f = 1.0 if (math.isfinite(raw_c) and raw_c > 0.5) else 0.0
        fnp = fg_np[i] if (fg_np is not None and i < len(fg_np)) else None
        fgen = fg_gen[i] if (fg_gen is not None and i < len(fg_gen)) else None
        tower_mat = _col(i, "tower_score")
        tower_val = tower_mat if math.isfinite(tower_mat) else _finite(c.tower_score)
        out[c.smiles] = NeonArmDSignals(
            fg2_mean=resolve_fg2_mean(c.fragment_explanation, fnp, fgen),
            tan_to_r_star=_col(i, "tan_to_r_star"),
            tan_to_pure_base1=_seq_or_col(tan_to_pure_base1, i, "tan_to_pure_base1"),
            max_tan_pool15=_seq_or_col(max_tan_pool15, i, "max_tan_pool15"),
            max_tan_beam5_other=_seq_or_col(max_tan_beam5_other, i, "max_tan_beam5_other"),
            stage2_cross_score_z=_col(i, "stage2_cross_score_z"),
            is_crossover=cross_f,
            cross_frag_balance=_seq_or_col(cross_frag_balance, i, "cross_frag_balance"),
            j_spec_min_z=_col(i, "j_spec_min_z"),
            j_spec_std_z=_col(i, "j_spec_std_z"),
            dec_net_per_heavy=_col(i, "dec_net_per_heavy"),
            fg_z=_col(i, "fg_z"),
            fg_gap=_col(i, "fg_gap"),
            rte_z=_col(i, "rte_z"),
            fp_sep_z=_col(i, "fp_sep_z"),
            dec_spec_z=_col(i, "dec_spec_z"),
            dec_net_z=_col(i, "dec_net_z"),
            writer_seq_inv_rank=_col(i, "writer_seq_inv_rank"),
            arm_d_score=_finite(s_d_scores[i]) if i < len(s_d_scores) else math.nan,
            rtr_minus_rte_z=_col(i, "rtr_minus_rte_z"),
            penta_with_rtr_z=_col(i, "penta_with_rtr_z"),
            d_decs_vs_base_max=_col(i, "d_decs_vs_base_max"),
            fp_sep_gap=_col(i, "fp_sep_gap"),
            rte_scaled=normalize_serving_rte(tower_val, is_crossover=bool(cross_f > 0.5)),
            smiles=c.smiles,
            extra=tuple(_col(i, name) for name in NEON_D_EXTRA_COLS),
        )
    return out


class PairClassifierSpec(FrozenModel):
    """Serialized standardized L2 Logistic Regression + shallow LightGBM (`num_threads=1`) pair."""

    columns: tuple[str, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    intercept: float
    coefficients: tuple[float, ...]
    booster: str

    @model_validator(mode="after")
    def _check_schema(self) -> PairClassifierSpec:
        n = len(self.columns)
        if n == 0:
            raise ValueError("PairClassifierSpec requires at least one feature column")
        for vec in (self.center, self.scale, self.coefficients):
            if len(vec) != n or not all(map(math.isfinite, vec)):
                raise ValueError(f"PairClassifierSpec parameter length/finiteness mismatch (expected {n})")
        if min(self.scale) <= 0.0 or not math.isfinite(self.intercept):
            raise ValueError("Invalid PairClassifierSpec standardization or intercept")
        if not self.booster.strip():
            raise ValueError("PairClassifierSpec requires a non-empty LightGBM booster string")
        return self


class PairClassifier:
    """Fork-safe (`num_threads=1`) LR + LightGBM agreement classifier."""

    def __init__(self, spec: PairClassifierSpec):
        self.spec = spec
        self.center = np.asarray(spec.center, dtype=np.float64)
        self.scale = np.asarray(spec.scale, dtype=np.float64)
        self.beta = np.asarray(spec.coefficients, dtype=np.float64)
        self.intercept = float(spec.intercept)
        self.model = lgb.Booster(model_str=spec.booster)
        if self.model.num_feature() != len(spec.columns):
            raise ValueError(f"LightGBM feature count {self.model.num_feature()} != spec columns {len(spec.columns)}")

    def predict_proba(self, row: np.ndarray) -> tuple[float, float]:
        """Return `(p_lr, p_gb)` in `(0, 1)` for a single 1D feature row."""
        arr = np.asarray(row, dtype=np.float64)
        if arr.shape != (len(self.spec.columns),):
            raise ValueError(f"Expected 1D feature vector of len {len(self.spec.columns)}, got {arr.shape}")
        logit = self.intercept + float(((arr - self.center) / self.scale) @ self.beta)
        p_lr = sigmoid(logit)
        p_gb = float(self.model.predict(arr[None, :], num_threads=1)[0])
        return p_lr, p_gb

    def predict_score(self, row: np.ndarray) -> float:
        """Return conservative 2-classifier agreement score `min(p_lr, p_gb)`."""
        p_lr, p_gb = self.predict_proba(row)
        return min(p_lr, p_gb)

    def accepts(self, row: np.ndarray, *, threshold: float = 0.5) -> bool:
        p_lr, p_gb = self.predict_proba(row)
        return p_lr > threshold and p_gb > threshold


class LinearModelSpec(FrozenModel):
    """Serialized standardized L2 Logistic Regression head inside `ThreeViewClassifierSpec`."""

    center: tuple[float, ...]
    scale: tuple[float, ...]
    intercept: float
    coefficients: tuple[float, ...]


class ThreeViewClassifierSpec(FrozenModel):
    """Fork-safe 3-view ensemble: multi-L2 LR + bagged LightGBM + bagged ExtraTrees LightGBM (`[B4-2]`, `[B4-3]`)."""

    columns: tuple[str, ...]
    lr_models: tuple[LinearModelSpec, ...]
    gb_boosters: tuple[str, ...]
    et_boosters: tuple[str, ...]
    combine_mode: Literal["min_lr_tree_mean", "min3", "geom3", "mean3"] = "min_lr_tree_mean"

    @model_validator(mode="after")
    def _check_schema(self) -> ThreeViewClassifierSpec:
        n = len(self.columns)
        if n == 0:
            raise ValueError("ThreeViewClassifierSpec requires at least one feature column")
        if not self.lr_models or not self.gb_boosters or not self.et_boosters:
            raise ValueError("ThreeViewClassifierSpec requires non-empty lr_models, gb_boosters, and et_boosters")
        for lm in self.lr_models:
            for vec in (lm.center, lm.scale, lm.coefficients):
                if len(vec) != n or not all(map(math.isfinite, vec)):
                    raise ValueError(f"ThreeViewClassifierSpec LR length/finiteness mismatch (expected {n})")
            if min(lm.scale) <= 0.0 or not math.isfinite(lm.intercept):
                raise ValueError("Invalid ThreeViewClassifierSpec LR standardization or intercept")
        for booster in (*self.gb_boosters, *self.et_boosters):
            if not booster.strip():
                raise ValueError("ThreeViewClassifierSpec requires non-empty LightGBM booster strings")
        return self


class ThreeViewClassifier:
    """Fork-safe (`num_threads=1`) 3-view classifier: multi-L2 LR + bagged GB + bagged ExtraTrees."""

    def __init__(self, spec: ThreeViewClassifierSpec):
        self.spec = spec
        self.n_features = len(spec.columns)
        self.lr_params = [
            (
                np.asarray(m.center, dtype=np.float64),
                np.asarray(m.scale, dtype=np.float64),
                float(m.intercept),
                np.asarray(m.coefficients, dtype=np.float64),
            )
            for m in spec.lr_models
        ]
        self.gb_models = [lgb.Booster(model_str=b) for b in spec.gb_boosters]
        self.et_models = [lgb.Booster(model_str=b) for b in spec.et_boosters]
        for model in (*self.gb_models, *self.et_models):
            if model.num_feature() != self.n_features:
                raise ValueError(f"LightGBM feature count {model.num_feature()} != spec columns {self.n_features}")

    def predict_views(self, row: np.ndarray) -> tuple[float, float, float]:
        """Return `(p_lr_mean, p_gb_mean, p_et_mean)` in `(0, 1)` for a single 1D feature row."""
        arr = np.asarray(row, dtype=np.float64)
        if arr.shape != (self.n_features,):
            raise ValueError(f"Expected 1D feature vector of len {self.n_features}, got {arr.shape}")
        p_lr = float(np.mean([sigmoid(b0 + float(((arr - c) / s) @ w)) for c, s, b0, w in self.lr_params]))
        row2d = arr[None, :]
        p_gb = float(np.mean([float(m.predict(row2d, num_threads=1)[0]) for m in self.gb_models]))
        p_et = float(np.mean([float(m.predict(row2d, num_threads=1)[0]) for m in self.et_models]))
        return p_lr, p_gb, p_et

    def predict_proba(self, row: np.ndarray) -> tuple[float, float]:
        """Return `(p_lr_mean, 0.5 * (p_gb_mean + p_et_mean))` for 2-view compatibility."""
        p_lr, p_gb, p_et = self.predict_views(row)
        return p_lr, 0.5 * (p_gb + p_et)

    def predict_score(self, row: np.ndarray) -> float:
        """Return combined 3-view score according to `spec.combine_mode`."""
        p_lr, p_gb, p_et = self.predict_views(row)
        mode = self.spec.combine_mode
        if mode == "min_lr_tree_mean":
            return min(p_lr, 0.5 * (p_gb + p_et))
        if mode == "min3":
            return min(p_lr, p_gb, p_et)
        if mode == "geom3":
            return float(math.cbrt(max(0.0, min(1.0, p_lr * p_gb * p_et))))
        return (p_lr + p_gb + p_et) / 3.0

    def accepts(self, row: np.ndarray, *, threshold: float = 0.5) -> bool:
        return self.predict_score(row) > threshold


BinaryClassifierSpec = PairClassifierSpec | ThreeViewClassifierSpec
BinaryClassifier = PairClassifier | ThreeViewClassifier


def build_classifier(spec: BinaryClassifierSpec) -> BinaryClassifier:
    """Instantiate the fork-safe runtime classifier matching `spec`."""
    if isinstance(spec, ThreeViewClassifierSpec):
        return ThreeViewClassifier(spec)
    return PairClassifier(spec)


class CalibratedThreeViewSpec(FrozenModel):
    """Nested-OOF Platt-calibrated 3-view binary probability model (`[B7-5]`)."""

    model: ThreeViewClassifierSpec
    platt_lr: tuple[float, float]
    platt_gb: tuple[float, float]
    platt_et: tuple[float, float]
    combine_mode: Literal["platt_geom3", "platt_mean3"] = "platt_geom3"

    @model_validator(mode="after")
    def _check_platt(self) -> CalibratedThreeViewSpec:
        for pair in (self.platt_lr, self.platt_gb, self.platt_et):
            if len(pair) != 2 or not all(map(math.isfinite, pair)):
                raise ValueError("CalibratedThreeViewSpec Platt parameters must be finite 2-tuples")
        return self


class CalibratedThreeView:
    """Fork-safe runtime evaluator for `CalibratedThreeViewSpec` (`num_threads=1`)."""

    def __init__(self, spec: CalibratedThreeViewSpec):
        self.spec = spec
        self.three_view = ThreeViewClassifier(spec.model)

    def predict_proba(self, row: np.ndarray) -> float:
        p_lr, p_gb, p_et = self.three_view.predict_views(row)
        lp = _apply_platt(p_lr, self.spec.platt_lr)
        gp = _apply_platt(p_gb, self.spec.platt_gb)
        ep = _apply_platt(p_et, self.spec.platt_et)
        if self.spec.combine_mode == "platt_geom3":
            return float(math.cbrt(max(0.0, min(1.0, lp * gp * ep))))
        return float((lp + gp + ep) / 3.0)


class DirectLeaderAnchorSpec(FrozenModel):
    """Direct candidate-level `P_dir(D1)` & `P_dir(R1)` local EMRR anchor & R1 controls (`[B7-5]`, `[B10-1..4]`)."""

    d1_model: CalibratedThreeViewSpec
    r1_model: CalibratedThreeViewSpec
    emrr_alpha: float = Field(default=0.25, ge=0.0, le=1.0)
    # Batch 10 (`[B10-1]`, `[B10-2]`): Step-D clipping fix & library-mass leakage fix.
    anchor_scale_d_on_drop: bool = False
    anchor_exclude_lib_mass: bool = False
    anchor_max_g_eff: float | None = Field(default=None, ge=0.0, le=1.0)
    # Batch 10 (`[B10-3]`): 2-model consensus direct-head veto (direct `~cross` head_t1/t2).
    direct_head_veto_vote_max: float | None = Field(default=None, gt=0.0, lt=1.0)
    direct_head_veto_prat_max: float | None = Field(default=None, gt=0.0, lt=1.0)
    # Batch 10 (`[B10-4]`): Nested-OOF Shrunk-1D-Platt (`L2=0.05`, `(a, b)`) + conservative Bayes Abs-EMRR Rescue.
    d1_post_platt: tuple[float, float] | None = None
    r1_post_platt: tuple[float, float] | None = None
    rescue_min_margin: float | None = Field(default=None, gt=0.0, lt=1.0)
    rescue_min_pd1: float = Field(default=0.40, ge=0.0, le=1.0)
    rescue_min_prat: float | None = Field(default=None, gt=0.0, lt=1.0)
    rescue_max_g_cal: float = Field(default=0.50, ge=0.0, le=1.0)
    rescue_exclude_fp4_only: bool = True
    # Batch 13 (`[B13-4]`, `[B13-5]`): 3-Judge NeonVote view-disagreement tie-breaker & Direct-Rescue break-even.
    vote_j3_min_vmean: float | None = Field(default=None, gt=0.0, lt=1.0, exclude_if=lambda value: value is None)
    vote_j3_min_vmin: float | None = Field(default=None, gt=0.0, lt=1.0, exclude_if=lambda value: value is None)
    vote_j3_min_dd_net: float | None = Field(default=None, exclude_if=lambda value: value is None)
    vote_j3_min_dr_net: float | None = Field(default=None, exclude_if=lambda value: value is None)
    vote_j3_require_dd_gt_df: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    vote_j3_require_mh: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    vote_j3_max_r0_lib: float | None = Field(default=None, ge=0.0, le=1.0, exclude_if=lambda value: value is None)
    vote_j3_max_g: float | None = Field(default=None, ge=0.0, le=1.0, exclude_if=lambda value: value is None)
    direct_j3_enable: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    direct_j3_require_dd_gt_df: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    # Batch 16 (`[B16-3]`, `[B16-5]`): All-Arm-R twin-judge falsification guard, non-MH rtr10 D1 rescue,
    # and post-Platt Step-D anchor calibration consistency.
    vote_j3_max_r_falsify_nats: float | None = Field(default=None, exclude_if=lambda value: value is None)
    vote_j3_nonmh_min_dr_net: float | None = Field(default=None, exclude_if=lambda value: value is None)
    vote_j3_nonmh_min_dr_spec: float | None = Field(default=None, exclude_if=lambda value: value is None)
    vote_j3_nonmh_min_vmean: float | None = Field(default=None, gt=0.0, lt=1.0, exclude_if=lambda value: value is None)
    anchor_apply_post_platt: bool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _check_schemas(self) -> DirectLeaderAnchorSpec:
        d_cols = self.d1_model.model.columns
        r_cols = self.r1_model.model.columns
        if d_cols != r_cols or d_cols not in _VOTE_SCHEMAS:
            raise ValueError(
                f"DirectLeaderAnchorSpec models must share a supported _VOTE_SCHEMAS schema, "
                f"got len(d1)={len(d_cols)}, len(r1)={len(r_cols)}"
            )
        if (self.direct_head_veto_vote_max is None) != (self.direct_head_veto_prat_max is None):
            raise ValueError(
                "DirectLeaderAnchorSpec direct_head_veto_vote_max and direct_head_veto_prat_max "
                "must both be set or both be None"
            )
        for name, pair in (("d1_post_platt", self.d1_post_platt), ("r1_post_platt", self.r1_post_platt)):
            if pair is not None and (len(pair) != 2 or not all(map(math.isfinite, pair)) or pair[0] <= 0.0):
                raise ValueError(f"DirectLeaderAnchorSpec.{name} must be a finite (a > 0, b) 2-tuple")
        return self


class ArmDJ3ResidualSpec(FrozenModel):
    """Non-negative rank-bounded 3-judge `D2+` Residual-PL & unanimous Mode-2 (`[B14-2..3]`, `[B14-5]`)."""

    columns: tuple[str, ...] = ("wf_f_ex_s", "wf_spec7_j3", "d_cl80_m_j3v2")
    base_scale: float = Field(gt=0.0, le=20.0)
    model: LinearModelSpec
    cl_tan_threshold: float = Field(default=0.80, gt=0.0, le=1.0)
    clip_z: float = Field(default=8.0, gt=0.0)
    mode2_min_dcomb: float | None = Field(default=None, ge=0.0, exclude_if=lambda value: value is None)
    mode2_min_dsc_j3: float | None = Field(default=None, ge=0.0, exclude_if=lambda value: value is None)
    mode2_min_dwf_min_ex: float | None = Field(default=None, ge=0.0, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _check_schema(self) -> ArmDJ3ResidualSpec:
        n_c = len(self.columns)
        if n_c == 0 or any(c not in ARM_D_J3_RESID_COLUMNS_SET for c in self.columns):
            raise ValueError(f"ArmDJ3ResidualSpec.columns invalid: {self.columns}")
        for vec in (self.model.center, self.model.scale, self.model.coefficients):
            if len(vec) != n_c or not all(map(math.isfinite, vec)):
                raise ValueError(f"ArmDJ3ResidualSpec.model length/finiteness mismatch (expected {n_c})")
        if min(self.model.scale) <= 0.0 or not math.isfinite(self.model.intercept):
            raise ValueError("Invalid ArmDJ3ResidualSpec.model scale or intercept")
        return self


class ArmDEmrrScorerSpec(FrozenModel):
    """Within-Arm-D candidate-level EMRR scorer (`[B8-1..B8-5]`): Plackett-Luce LR + optional s_d-free LGBM/ET."""

    lr_columns: tuple[str, ...] = ARM_D_LR_43_COLUMNS
    lr_model: LinearModelSpec
    lr_clip_z: float = Field(default=8.0, gt=0.0)
    tree_columns: tuple[str, ...] = ()
    gb_boosters: tuple[str, ...] = ()
    et_boosters: tuple[str, ...] = ()
    lr_weight: float = Field(default=1.0, ge=0.0)
    gb_weight: float = Field(default=0.0, ge=0.0)
    et_weight: float = Field(default=0.0, ge=0.0)
    blend_weight: float = Field(default=0.50, ge=0.0, le=1.0)
    pi_eff_sat: float | None = Field(default=None, gt=0.0, le=1.0)
    mode2_margin: float | None = Field(default=None, ge=0.0)
    mode2_pi_min: float = Field(default=0.0, ge=0.0, le=1.0)
    # Batch 11 (`[B11-3..5]`): Decoupled `ORD-ONLY` ordering scorer (`comb_sm` stays frozen on B8 `lr_model`)
    # + extreme-conviction non-Rank-1 Mode-2 overtaking (`ORD-ONLY`, `R1 +/- = 0/0`).
    ord_lr_columns: tuple[str, ...] = ()
    ord_linear_model: LinearModelSpec | None = None
    ord_mode2_dz_threshold: float | None = Field(default=None, ge=0.0)
    ord_mode2_dcomb_threshold: float | None = Field(default=None, ge=0.0)
    # Batch 14 (`[B14-2..3]`, `[B14-5]`): 3-Judge non-negative D2+ Residual-PL & unanimous Mode-2.
    j3_residual: ArmDJ3ResidualSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    # Batch 17 (`[B17-2]`): Formula-free 3-judge `comb_sm` tail-probability calibration (`ej`-guarded fallback).
    sm_j3_columns: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    sm_j3_linear_model: LinearModelSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    sm_j3_blend: float = Field(default=0.0, ge=0.0, le=1.0, exclude_if=lambda value: value == 0.0)

    @model_validator(mode="after")
    def _check_schema(self) -> ArmDEmrrScorerSpec:
        n_lr = len(self.lr_columns)
        if n_lr == 0 or any(c not in ARM_D_EMRR_ALL_COLUMNS_SET for c in self.lr_columns):
            raise ValueError("ArmDEmrrScorerSpec.lr_columns contains unsupported or empty columns")
        for vec in (self.lr_model.center, self.lr_model.scale, self.lr_model.coefficients):
            if len(vec) != n_lr or not all(map(math.isfinite, vec)):
                raise ValueError(f"ArmDEmrrScorerSpec.lr_model length/finiteness mismatch (expected {n_lr})")
        if min(self.lr_model.scale) <= 0.0 or not math.isfinite(self.lr_model.intercept):
            raise ValueError("Invalid ArmDEmrrScorerSpec.lr_model scale or intercept")
        if self.ord_linear_model is not None:
            n_ord = len(self.ord_lr_columns)
            if n_ord == 0 or any(c not in ARM_D_EMRR_ALL_COLUMNS_SET for c in self.ord_lr_columns):
                raise ValueError("ArmDEmrrScorerSpec.ord_lr_columns contains unsupported or empty columns")
            for vec in (
                self.ord_linear_model.center,
                self.ord_linear_model.scale,
                self.ord_linear_model.coefficients,
            ):
                if len(vec) != n_ord or not all(map(math.isfinite, vec)):
                    raise ValueError(
                        f"ArmDEmrrScorerSpec.ord_linear_model length/finiteness mismatch (expected {n_ord})"
                    )
            if min(self.ord_linear_model.scale) <= 0.0 or not math.isfinite(self.ord_linear_model.intercept):
                raise ValueError("Invalid ArmDEmrrScorerSpec.ord_linear_model scale or intercept")
        elif self.ord_lr_columns:
            raise ValueError("ArmDEmrrScorerSpec.ord_lr_columns set without ord_linear_model")
        if self.sm_j3_linear_model is not None:
            n_sm = len(self.sm_j3_columns)
            allowed_sm = ARM_D_EMRR_ALL_COLUMNS_SET | ARM_D_SM_J3_EXTRA_COLUMNS_SET
            if n_sm == 0 or any(c not in allowed_sm for c in self.sm_j3_columns):
                raise ValueError("ArmDEmrrScorerSpec.sm_j3_columns contains unsupported or empty columns")
            for vec in (
                self.sm_j3_linear_model.center,
                self.sm_j3_linear_model.scale,
                self.sm_j3_linear_model.coefficients,
            ):
                if len(vec) != n_sm or not all(map(math.isfinite, vec)):
                    raise ValueError(
                        f"ArmDEmrrScorerSpec.sm_j3_linear_model length/finiteness mismatch (expected {n_sm})"
                    )
            if min(self.sm_j3_linear_model.scale) <= 0.0 or not math.isfinite(self.sm_j3_linear_model.intercept):
                raise ValueError("Invalid ArmDEmrrScorerSpec.sm_j3_linear_model scale or intercept")
        elif self.sm_j3_columns:
            raise ValueError("ArmDEmrrScorerSpec.sm_j3_columns set without sm_j3_linear_model")
        has_trees = bool(self.gb_boosters or self.et_boosters)
        if has_trees:
            if not self.tree_columns or any(c not in ARM_D_EMRR_ALL_COLUMNS_SET for c in self.tree_columns):
                raise ValueError("ArmDEmrrScorerSpec.tree_columns invalid or empty with boosters present")
            for booster in (*self.gb_boosters, *self.et_boosters):
                if not booster.strip():
                    raise ValueError("ArmDEmrrScorerSpec requires non-empty LightGBM booster strings")
        if self.gb_weight > 0.0 and not self.gb_boosters:
            raise ValueError("ArmDEmrrScorerSpec gb_weight > 0 requires non-empty gb_boosters")
        if self.et_weight > 0.0 and not self.et_boosters:
            raise ValueError("ArmDEmrrScorerSpec et_weight > 0 requires non-empty et_boosters")
        if (self.lr_weight + self.gb_weight + self.et_weight) <= 0.0:
            raise ValueError("ArmDEmrrScorerSpec view weights must sum > 0")
        return self


def _mol_z_scores(scores: np.ndarray) -> np.ndarray:
    a = np.asarray(scores, dtype=np.float64)
    if len(a) == 0:
        return a
    sd = float(a.std())
    return (a - float(a.mean())) / sd if sd > 1e-9 else np.zeros_like(a)


def _z_gap_rank_perm_inv(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Within-`union.arm_d` population z-score, gap-to-max, and permutation-invariant tie-averaged rank."""
    k = len(arr)
    z = np.full(k, math.nan, dtype=np.float64)
    gap = np.full(k, math.nan, dtype=np.float64)
    rk_norm = np.full(k, math.nan, dtype=np.float64)
    fin = np.isfinite(arr)
    n_fin = int(fin.sum())
    if n_fin == 0:
        return z, gap, rk_norm
    vals = arr[fin]
    gap[fin] = vals - float(vals.max())
    if n_fin >= 2:
        sd = float(vals.std())
        mu = float(vals.mean())
        z[fin] = (vals - mu) / sd if sd > 1e-9 else 0.0
        order = np.argsort(-vals, kind="mergesort")
        ranks = np.empty(n_fin, dtype=np.float64)
        ranks[order] = np.arange(n_fin, dtype=np.float64)
        sorted_v = vals[order]
        i = 0
        while i < n_fin:
            j = i + 1
            while j < n_fin and sorted_v[j] == sorted_v[i]:
                j += 1
            if j > i + 1:
                ranks[order[i:j]] = 0.5 * (i + j - 1)
            i = j
        rk_norm[fin] = 1.0 - ranks / max(n_fin - 1, 1)
    else:
        z[fin] = 0.0
        rk_norm[fin] = 1.0
    return z, gap, rk_norm


def _softmax_finite(x: np.ndarray, tau: float = 0.8) -> np.ndarray:
    fin = np.isfinite(x)
    out = np.zeros(len(x), dtype=np.float64)
    if not fin.any():
        return out
    v = (x[fin] - float(np.max(x[fin]))) / max(tau, 1e-6)
    e = np.exp(np.clip(v, -40.0, 0.0))
    s = float(e.sum())
    if s > 0.0:
        out[fin] = e / s
    return out


def extract_arm_d_emrr_features(
    result: WideV6ArbitratorResult,
    arm_d_signals: Mapping[str, NeonArmDSignals] | None,
    *,
    s_d_override: np.ndarray | None = None,
    include_murcko: bool = True,
) -> dict[str, np.ndarray]:
    """Extract live-parity within-Arm-D candidate features (`[B8-1..B8-5]`, `[B11-3..4]`) over `result.union.arm_d`."""
    arm_d = result.union.arm_d
    n_d = len(arm_d)
    if n_d == 0:
        return {}

    sigs: list[NeonArmDSignals | None] = []
    smis: list[str] = []
    for c in arm_d:
        dsig = (
            (arm_d_signals.get(c.smiles) or arm_d_signals.get(c.structure_key)) if arm_d_signals is not None else None
        )
        sigs.append(dsig)
        smis.append(dsig.smiles if (dsig is not None and dsig.smiles) else c.smiles)

    if s_d_override is not None:
        s_d = np.asarray(s_d_override, dtype=np.float64)
    elif len(result.s_d) == n_d and np.isfinite(result.s_d).any():
        s_d = np.asarray(result.s_d, dtype=np.float64)
    else:
        s_d = np.asarray([_finite(ds.arm_d_score) if ds is not None else math.nan for ds in sigs], dtype=np.float64)

    def _sattr(attr: str) -> np.ndarray:
        return np.asarray([_finite(getattr(ds, attr)) if ds is not None else math.nan for ds in sigs], dtype=np.float64)

    def _sextra(col: str, default: float = math.nan) -> np.ndarray:
        vals = []
        for ds in sigs:
            v = ds.extra_value(col) if ds is not None else math.nan
            vals.append(v if math.isfinite(v) else default)
        return np.asarray(vals, dtype=np.float64)

    def _cand_rte_scaled(idx: int) -> float:
        ds = sigs[idx]
        cand = arm_d[idx]
        if ds is not None and math.isfinite(ds.rte_scaled):
            return float(ds.rte_scaled)
        is_c = bool(ds.is_crossover > 0.5) if ds is not None else (not (cand.in_wr1 or cand.in_fp4))
        return normalize_serving_rte(cand.tower_score, is_crossover=is_c)

    fg_arr = np.asarray([_finite(c.fragment_explanation) for c in arm_d], dtype=np.float64)
    fg_prec_arr = _sextra("fg_pred_prec")
    fg_excl_arr = _sextra("fg_excl_net")
    fg_idf_arr = _sextra("fg_idf_cosine")
    fg_min_arr = _sextra("fg_min_scan")
    rte_arr = np.asarray([_cand_rte_scaled(i) for i in range(n_d)], dtype=np.float64)
    rtr_arr = _sextra("rtr_d2z")
    fps_arr = np.asarray([_finite(c.fingerprint_separation_score) for c in arm_d], dtype=np.float64)
    dec_spec_arr = np.asarray([_finite(c.decoder_score) for c in arm_d], dtype=np.float64)
    dec_form_arr = np.asarray([_finite(c.decoder_formula_score) for c in arm_d], dtype=np.float64)
    dec_net_arr = dec_spec_arr - dec_form_arr
    dec_nph_arr = _sattr("dec_net_per_heavy")
    j_min_z_arr = _sattr("j_spec_min_z")
    j_std_z_arr = _sattr("j_spec_std_z")
    j_rng_n_arr = _sextra("j_spec_range_norm")
    cross_z_arr = _sattr("stage2_cross_score_z")
    pure_z_arr = _sextra("stage2_pure_untouched_z")
    seq_inv_arr = _sattr("writer_seq_inv_rank")
    zipf_arr = np.asarray(
        [
            float(c.writer_zipf_weight)
            if (c.writer_zipf_weight is not None and math.isfinite(c.writer_zipf_weight))
            else 0.0
            for c in arm_d
        ],
        dtype=np.float64,
    )
    mshare_arr = _sextra("writer_member_share", default=0.0)
    tan_base1_arr = _sattr("tan_to_pure_base1")
    tan_beam5_arr = _sattr("max_tan_beam5_other")
    in_wr1_arr = np.asarray([1.0 if c.in_wr1 else 0.0 for c in arm_d], dtype=np.float64)
    in_fp4_arr = np.asarray([1.0 if c.in_fp4 else 0.0 for c in arm_d], dtype=np.float64)
    both_arr = in_wr1_arr * in_fp4_arr
    is_cross_arr = np.asarray(
        [
            (1.0 if (ds.is_crossover > 0.5) else 0.0) if ds is not None else (0.0 if (c.in_wr1 or c.in_fp4) else 1.0)
            for c, ds in zip(arm_d, sigs, strict=True)
        ],
        dtype=np.float64,
    )
    echo_arr = np.asarray([1.0 if bool(c.is_cbw_echo) else 0.0 for c in arm_d], dtype=np.float64)

    fg_z_arr = _sattr("fg_z")
    fg_gap_arr = _sattr("fg_gap")
    rte_z_arr = _sattr("rte_z")
    rtr_m_rte_arr = _sattr("rtr_minus_rte_z")
    penta_arr = _sattr("penta_with_rtr_z")
    fps_z_arr = _sattr("fp_sep_z")
    fps_gap_arr = _sattr("fp_sep_gap")
    decs_z_arr = _sattr("dec_spec_z")
    decn_z_arr = _sattr("dec_net_z")
    decf_z_arr = _sextra("dec_formula_z")
    decs_m_n_arr = _sextra("dec_spec_minus_net_z")
    ddecs_bmax_arr = _sattr("d_decs_vs_base_max")
    heavy_arr = _sextra("rdkit_heavy_atoms")
    rings_arr = _sextra("rdkit_ring_count")
    arom_arr = _sextra("rdkit_aromatic_rings")

    sd_z, sd_gap, _ = _z_gap_rank_perm_inv(s_d)
    fg_uz, fg_ugap, fg_urkn = _z_gap_rank_perm_inv(fg_arr)
    rte_uz, rte_ugap, rte_urkn = _z_gap_rank_perm_inv(rte_arr)
    rtr_uz, rtr_ugap, rtr_urkn = _z_gap_rank_perm_inv(rtr_arr)
    fps_uz, fps_ugap, fps_urkn = _z_gap_rank_perm_inv(fps_arr)
    decn_uz, decn_ugap, decn_urkn = _z_gap_rank_perm_inv(dec_net_arr)
    decs_uz, decs_ugap, _ = _z_gap_rank_perm_inv(dec_spec_arr)
    fg_idf_uz, fg_idf_ugap, _ = _z_gap_rank_perm_inv(fg_idf_arr)
    fg_min_uz, fg_min_ugap, _ = _z_gap_rank_perm_inv(fg_min_arr)
    cross_uz, cross_ugap, _ = _z_gap_rank_perm_inv(cross_z_arr)
    zipf_uz, zipf_ugap, _ = _z_gap_rank_perm_inv(zipf_arr)

    spec_stack = np.vstack([fg_uz, rte_uz, rtr_uz, fps_uz, decn_uz])
    spec_cnt = np.isfinite(spec_stack).sum(axis=0)
    spec_comp = np.where(spec_cnt > 0, np.nansum(spec_stack, axis=0) / np.maximum(spec_cnt, 1), math.nan)
    spec_comp_z, spec_comp_gap, spec_comp_rkn = _z_gap_rank_perm_inv(spec_comp)

    nonfg_stack = np.vstack([rte_uz, rtr_uz, fps_uz, decn_uz])
    nonfg_cnt = np.isfinite(nonfg_stack).sum(axis=0)
    nonfg_comp = np.where(nonfg_cnt > 0, np.nansum(nonfg_stack, axis=0) / np.maximum(nonfg_cnt, 1), math.nan)
    nonfg_comp_z, nonfg_comp_gap, nonfg_comp_rkn = _z_gap_rank_perm_inv(nonfg_comp)

    n_mod_best = (
        (fg_ugap >= -1e-9).astype(np.float64)
        + (rte_ugap >= -1e-9).astype(np.float64)
        + (rtr_ugap >= -1e-9).astype(np.float64)
        + (fps_ugap >= -1e-9).astype(np.float64)
        + (decn_ugap >= -1e-9).astype(np.float64)
    )
    min_mod_z = np.min(np.where(np.isfinite(spec_stack), spec_stack, np.inf), axis=0)
    min_mod_z = np.where(np.isfinite(min_mod_z), min_mod_z, math.nan)
    max_mod_z = np.max(np.where(np.isfinite(spec_stack), spec_stack, -np.inf), axis=0)
    max_mod_z = np.where(np.isfinite(max_mod_z), max_mod_z, math.nan)

    # Batch 11 (`[B11-4]`): Robust 5-modality spectral composites (`0.00%` NaN skew, permutation-invariant).
    d_trimmed_spec_z = np.zeros(n_d, dtype=np.float64)
    d_median_mod_z = np.zeros(n_d, dtype=np.float64)
    d_spec_std = np.zeros(n_d, dtype=np.float64)
    for j in range(n_d):
        col = spec_stack[:, j]
        fin = col[np.isfinite(col)]
        if len(fin) >= 1:
            d_median_mod_z[j] = float(np.median(fin))
            d_spec_std[j] = float(np.std(fin)) if len(fin) >= 2 else 0.0
            if len(fin) >= 3:
                sfin = np.sort(fin)
                d_trimmed_spec_z[j] = float(np.mean(sfin[1:-1]))
            else:
                d_trimmed_spec_z[j] = float(np.mean(fin))

    # Zero-GPU Arm-D Morgan2 beam-cluster self-consensus (`[B8-3]`, `[B11-4]`).
    fps = [morgan2_fingerprint(s) if s else None for s in smis]
    valid_fp = [fp is not None for fp in fps]
    tan_mat = np.zeros((n_d, n_d), dtype=np.float64)
    for j in range(n_d):
        if fps[j] is not None:
            rest_idx = [m for m in range(j + 1, n_d) if fps[m] is not None]
            if rest_idx:
                sims = DataStructs.BulkTanimotoSimilarity(fps[j], [fps[m] for m in rest_idx])
                for m, sim in zip(rest_idx, sims, strict=True):
                    tan_mat[j, m] = sim
                    tan_mat[m, j] = sim

    w_spec = _softmax_finite(spec_comp_z, tau=0.8)
    w_sd = _softmax_finite(s_d, tau=0.8)
    top5_sd_idx = list(range(min(5, n_d)))
    top10_sd_idx = list(range(min(10, n_d)))
    spec_order = sorted(
        range(n_d),
        key=lambda m: (-(spec_comp_z[m] if math.isfinite(spec_comp_z[m]) else -1e9), smis[m]),
    )
    top5_spec_idx = spec_order[: min(5, n_d)]
    top10_spec_idx = spec_order[: min(10, n_d)]

    d_tan_mean_top5_sd = np.zeros(n_d, dtype=np.float64)
    d_tan_mean_top10_sd = np.zeros(n_d, dtype=np.float64)
    d_tan_mean_top5_spec = np.zeros(n_d, dtype=np.float64)
    d_tan_max_top5_spec = np.zeros(n_d, dtype=np.float64)
    d_tan_mean_top10_spec = np.zeros(n_d, dtype=np.float64)
    d_nbr_tan_w_spec = np.zeros(n_d, dtype=np.float64)
    d_nbr_tan_w_sd = np.zeros(n_d, dtype=np.float64)
    d_cnt_tan70 = np.zeros(n_d, dtype=np.float64)
    d_cnt_tan85 = np.zeros(n_d, dtype=np.float64)
    d_cluster_spec_margin = np.zeros(n_d, dtype=np.float64)
    d_cluster_sd_margin = np.zeros(n_d, dtype=np.float64)
    d_cluster_is_spec_leader = np.ones(n_d, dtype=np.float64)
    d_cluster_max_tan_better_spec = np.zeros(n_d, dtype=np.float64)
    d_cluster_max_tan_better_sd = np.zeros(n_d, dtype=np.float64)
    d_cluster_size70_w_spec = np.zeros(n_d, dtype=np.float64)
    d_cluster_size85_w_spec = np.zeros(n_d, dtype=np.float64)

    for j in range(n_d):
        if not valid_fp[j]:
            continue
        row_t = tan_mat[j]
        o5_sd = [m for m in top5_sd_idx if m != j and valid_fp[m]]
        if o5_sd:
            d_tan_mean_top5_sd[j] = float(np.mean(row_t[o5_sd]))
        o10_sd = [m for m in top10_sd_idx if m != j and valid_fp[m]]
        if o10_sd:
            d_tan_mean_top10_sd[j] = float(np.mean(row_t[o10_sd]))
        o5_sp = [m for m in top5_spec_idx if m != j and valid_fp[m]]
        if o5_sp:
            d_tan_mean_top5_spec[j] = float(np.mean(row_t[o5_sp]))
            d_tan_max_top5_spec[j] = float(np.max(row_t[o5_sp]))
        o10_sp = [m for m in top10_spec_idx if m != j and valid_fp[m]]
        if o10_sp:
            d_tan_mean_top10_spec[j] = float(np.mean(row_t[o10_sp]))

        denom_sp = max(1.0 - float(w_spec[j]), 1e-9)
        d_nbr_tan_w_spec[j] = float(np.dot(w_spec, row_t)) / denom_sp
        denom_sd = max(1.0 - float(w_sd[j]), 1e-9)
        d_nbr_tan_w_sd[j] = float(np.dot(w_sd, row_t)) / denom_sd

        nbr70 = [m for m in range(n_d) if m != j and row_t[m] >= 0.70]
        nbr85 = [m for m in range(n_d) if m != j and row_t[m] >= 0.85]
        d_cnt_tan70[j] = float(len(nbr70))
        d_cnt_tan85[j] = float(len(nbr85))
        d_cluster_size70_w_spec[j] = float(w_spec[j] + sum(w_spec[m] for m in nbr70))
        d_cluster_size85_w_spec[j] = float(w_spec[j] + sum(w_spec[m] for m in nbr85))

        sj = float(spec_comp_z[j]) if math.isfinite(spec_comp_z[j]) else -9.0
        if nbr70:
            best_nbr_sp = max(float(spec_comp_z[m]) if math.isfinite(spec_comp_z[m]) else -9.0 for m in nbr70)
            d_cluster_spec_margin[j] = sj - best_nbr_sp
            d_cluster_is_spec_leader[j] = 1.0 if sj >= best_nbr_sp - 1e-9 else 0.0
            best_nbr_sd = max(float(s_d[m]) for m in nbr70)
            d_cluster_sd_margin[j] = float(s_d[j]) - best_nbr_sd

        better_sp = [
            m for m in range(n_d) if m != j and math.isfinite(spec_comp_z[m]) and float(spec_comp_z[m]) > sj + 1e-9
        ]
        if better_sp:
            d_cluster_max_tan_better_spec[j] = float(np.max(row_t[better_sp]))
        better_sd = [m for m in range(n_d) if m != j and float(s_d[m]) > float(s_d[j]) + 1e-9]
        if better_sd:
            d_cluster_max_tan_better_sd[j] = float(np.max(row_t[better_sd]))

    # Zero-GPU Arm-D Hill formula-group consensus (`[B8-4]`, `[B11-4]`).
    formulas = [hill_formula(s) if s else "" for s in smis]
    f_cnt_all = Counter(f for f in formulas if f)
    f_cnt_top10_sp = Counter(formulas[m] for m in top10_spec_idx if formulas[m])
    f_w_spec: dict[str, float] = {}
    for m, fm in enumerate(formulas):
        if fm:
            f_w_spec[fm] = f_w_spec.get(fm, 0.0) + float(w_spec[m])
    top_formula = max(f_w_spec, key=lambda fm: (f_w_spec[fm], fm)) if f_w_spec else ""

    f_groups: dict[str, list[int]] = {}
    for m, fm in enumerate(formulas):
        if fm:
            f_groups.setdefault(fm, []).append(m)

    d_form_share_all = np.zeros(n_d, dtype=np.float64)
    d_form_share_top10_sp = np.zeros(n_d, dtype=np.float64)
    d_form_w_spec = np.zeros(n_d, dtype=np.float64)
    d_is_top_form = np.zeros(n_d, dtype=np.float64)
    d_form_spec_rk_inv = np.zeros(n_d, dtype=np.float64)
    d_form_sd_margin = np.zeros(n_d, dtype=np.float64)
    d_form_spec_margin = np.zeros(n_d, dtype=np.float64)
    d_n_unique_forms = np.full(n_d, float(len(f_cnt_all)), dtype=np.float64)

    for j, fm in enumerate(formulas):
        if not fm:
            continue
        d_form_share_all[j] = f_cnt_all[fm] / max(n_d, 1)
        d_form_share_top10_sp[j] = f_cnt_top10_sp[fm] / max(len(top10_spec_idx), 1)
        d_form_w_spec[j] = f_w_spec.get(fm, 0.0)
        d_is_top_form[j] = 1.0 if fm == top_formula else 0.0
        grp_idx = f_groups[fm]
        sj = float(spec_comp_z[j]) if math.isfinite(spec_comp_z[j]) else -9.0
        better_in_f = sum(
            1 for m in grp_idx if (float(spec_comp_z[m]) if math.isfinite(spec_comp_z[m]) else -9.0) > sj + 1e-9
        )
        d_form_spec_rk_inv[j] = 1.0 / (better_in_f + 1.0)
        others_f = [m for m in grp_idx if m != j]
        if others_f:
            d_form_sd_margin[j] = float(s_d[j]) - max(float(s_d[m]) for m in others_f)
            d_form_spec_margin[j] = sj - max(
                float(spec_comp_z[m]) if math.isfinite(spec_comp_z[m]) else -9.0 for m in others_f
            )

    # Batch 11 (`[B11-3]`): Zero-GPU Bemis-Murcko & Generic-Murcko scaffold self-consensus inside Arm D.
    d_murcko_w_spec = np.zeros(n_d, dtype=np.float64)
    d_murcko_w_sd = np.zeros(n_d, dtype=np.float64)
    d_murcko_share = np.zeros(n_d, dtype=np.float64)
    d_murcko_spec_rk_inv = np.zeros(n_d, dtype=np.float64)
    d_murcko_sd_margin = np.zeros(n_d, dtype=np.float64)
    d_gen_murcko_sd_margin = np.zeros(n_d, dtype=np.float64)
    if include_murcko:
        scaf_pairs = [murcko_scaffold_smiles(s) for s in smis]
        bm_eff = [p[0] if p[0] else "__ACYCLIC__" for p in scaf_pairs]
        gm_eff = [p[1] if p[1] else "__ACYCLIC__" for p in scaf_pairs]

        bm_cnt = Counter(bm_eff)
        bm_w_spec_map: dict[str, float] = {}
        bm_w_sd_map: dict[str, float] = {}
        bm_groups: dict[str, list[int]] = {}
        for m, lb in enumerate(bm_eff):
            bm_w_spec_map[lb] = bm_w_spec_map.get(lb, 0.0) + float(w_spec[m])
            bm_w_sd_map[lb] = bm_w_sd_map.get(lb, 0.0) + float(w_sd[m])
            bm_groups.setdefault(lb, []).append(m)

        gm_groups: dict[str, list[int]] = {}
        for m, lb in enumerate(gm_eff):
            gm_groups.setdefault(lb, []).append(m)

        for j in range(n_d):
            lb = bm_eff[j]
            d_murcko_w_spec[j] = bm_w_spec_map[lb]
            d_murcko_w_sd[j] = bm_w_sd_map[lb]
            d_murcko_share[j] = bm_cnt[lb] / max(n_d, 1)
            gidx = bm_groups[lb]
            sj = float(spec_comp_z[j]) if math.isfinite(spec_comp_z[j]) else -9.0
            better_bm = sum(
                1 for m in gidx if (float(spec_comp_z[m]) if math.isfinite(spec_comp_z[m]) else -9.0) > sj + 1e-9
            )
            d_murcko_spec_rk_inv[j] = 1.0 / (better_bm + 1.0)
            others_bm = [m for m in gidx if m != j]
            if others_bm:
                d_murcko_sd_margin[j] = float(s_d[j]) - max(float(s_d[m]) for m in others_bm)
            others_gm = [m for m in gm_groups[gm_eff[j]] if m != j]
            if others_gm:
                d_gen_murcko_sd_margin[j] = float(s_d[j]) - max(float(s_d[m]) for m in others_gm)

    return {
        "sd_z": sd_z,
        "sd_gap": sd_gap,
        "cross_uz": cross_uz,
        "cross_ugap": cross_ugap,
        "fg_score": fg_arr,
        "fg_uz": fg_uz,
        "fg_ugap": fg_ugap,
        "fg_urkn": fg_urkn,
        "fg_pred_prec": fg_prec_arr,
        "fg_excl_net": fg_excl_arr,
        "fg_z": fg_z_arr,
        "fg_gap": fg_gap_arr,
        "rte_scaled": rte_arr,
        "rte_uz": rte_uz,
        "rte_ugap": rte_ugap,
        "rte_urkn": rte_urkn,
        "rte_z": rte_z_arr,
        "rtr_d2z": rtr_arr,
        "rtr_uz": rtr_uz,
        "rtr_ugap": rtr_ugap,
        "rtr_urkn": rtr_urkn,
        "rtr_minus_rte_z": rtr_m_rte_arr,
        "penta_with_rtr_z": penta_arr,
        "fp_sep_score": fps_arr,
        "fps_uz": fps_uz,
        "fps_ugap": fps_ugap,
        "fps_urkn": fps_urkn,
        "fp_sep_z": fps_z_arr,
        "fp_sep_gap": fps_gap_arr,
        "dec_net": dec_net_arr,
        "decn_uz": decn_uz,
        "decn_ugap": decn_ugap,
        "decn_urkn": decn_urkn,
        "dec_spectra": dec_spec_arr,
        "decs_uz": decs_uz,
        "decs_ugap": decs_ugap,
        "dec_formula": dec_form_arr,
        "dec_spec_z": decs_z_arr,
        "dec_net_z": decn_z_arr,
        "dec_formula_z": decf_z_arr,
        "dec_spec_minus_net_z": decs_m_n_arr,
        "dec_net_per_heavy": dec_nph_arr,
        "j_spec_min_z": j_min_z_arr,
        "j_spec_std_z": j_std_z_arr,
        "j_spec_range_norm": j_rng_n_arr,
        "stage2_cross_score_z": cross_z_arr,
        "stage2_pure_untouched_z": pure_z_arr,
        "writer_zipf_weight": zipf_arr,
        "zipf_uz": zipf_uz,
        "zipf_ugap": zipf_ugap,
        "writer_seq_inv_rank": seq_inv_arr,
        "writer_member_share": mshare_arr,
        "in_wr1": in_wr1_arr,
        "in_fp4": in_fp4_arr,
        "both_writers": both_arr,
        "is_crossover": is_cross_arr,
        "is_cbw_echo": echo_arr,
        "d_decs_vs_base_max": ddecs_bmax_arr,
        "tan_to_pure_base1": tan_base1_arr,
        "max_tan_beam5_other": tan_beam5_arr,
        "rdkit_heavy_atoms": heavy_arr,
        "rdkit_ring_count": rings_arr,
        "rdkit_aromatic_rings": arom_arr,
        "fg_idf_cosine": fg_idf_arr,
        "fg_min_scan": fg_min_arr,
        "fg_idf_uz": fg_idf_uz,
        "fg_idf_ugap": fg_idf_ugap,
        "fg_min_uz": fg_min_uz,
        "fg_min_ugap": fg_min_ugap,
        "spec_comp_z": spec_comp_z,
        "spec_comp_gap": spec_comp_gap,
        "spec_comp_rkn": spec_comp_rkn,
        "nonfg_comp_z": nonfg_comp_z,
        "nonfg_comp_gap": nonfg_comp_gap,
        "nonfg_comp_rkn": nonfg_comp_rkn,
        "min_mod_z": min_mod_z,
        "max_mod_z": max_mod_z,
        "n_mod_best": n_mod_best,
        "d_tan_mean_top5_sd": d_tan_mean_top5_sd,
        "d_tan_mean_top10_sd": d_tan_mean_top10_sd,
        "d_tan_mean_top5_spec": d_tan_mean_top5_spec,
        "d_tan_max_top5_spec": d_tan_max_top5_spec,
        "d_tan_mean_top10_spec": d_tan_mean_top10_spec,
        "d_nbr_tan_w_spec": d_nbr_tan_w_spec,
        "d_cnt_tan70": d_cnt_tan70,
        "d_cnt_tan85": d_cnt_tan85,
        "d_cluster_spec_margin": d_cluster_spec_margin,
        "d_cluster_sd_margin": d_cluster_sd_margin,
        "d_cluster_is_spec_leader": d_cluster_is_spec_leader,
        "d_cluster_max_tan_better_spec": d_cluster_max_tan_better_spec,
        "d_cluster_max_tan_better_sd": d_cluster_max_tan_better_sd,
        "d_cluster_size70_w_spec": d_cluster_size70_w_spec,
        "d_form_share_all": d_form_share_all,
        "d_form_share_top10_sp": d_form_share_top10_sp,
        "d_form_w_spec": d_form_w_spec,
        "d_is_top_form": d_is_top_form,
        "d_form_spec_rk_inv": d_form_spec_rk_inv,
        "d_form_sd_margin": d_form_sd_margin,
        "d_form_spec_margin": d_form_spec_margin,
        "d_n_unique_forms": d_n_unique_forms,
        "d_trimmed_spec_z": d_trimmed_spec_z,
        "d_median_mod_z": d_median_mod_z,
        "d_spec_std": d_spec_std,
        "d_nbr_tan_w_sd": d_nbr_tan_w_sd,
        "d_cluster_size85_w_spec": d_cluster_size85_w_spec,
        "d_murcko_w_spec": d_murcko_w_spec,
        "d_murcko_w_sd": d_murcko_w_sd,
        "d_murcko_share": d_murcko_share,
        "d_murcko_spec_rk_inv": d_murcko_spec_rk_inv,
        "d_murcko_sd_margin": d_murcko_sd_margin,
        "d_gen_murcko_sd_margin": d_gen_murcko_sd_margin,
    }


def _win_frac(values: np.ndarray) -> np.ndarray:
    """Outlier-proof within-query rank-bounded win fraction in [0, 1] (`[B14-2]`)."""
    a = np.asarray(values, dtype=np.float64)
    out = np.full(len(a), 0.5, dtype=np.float64)
    fin = np.isfinite(a)
    if int(fin.sum()) < 2:
        return out
    vals = a[fin]
    out[fin] = np.mean(vals[:, None] > vals[None, :], axis=1) + 0.5 * np.mean(vals[:, None] == vals[None, :], axis=1)
    return out


def _lookup_extra_judge_pair(
    judge_map: Mapping[str, tuple[float, float]],
    cand: PooledCandidate,
    sig: RetrievalSignals | NeonArmDSignals | None = None,
) -> tuple[float, float]:
    """Resolve `(dec_spectra, dec_net)` from live or offline `extra_judge_scores[alias]`."""
    real_smi = getattr(sig, "smiles", "") if sig is not None else ""
    pair = judge_map.get(real_smi) if real_smi else None
    if pair is None:
        pair = judge_map.get(cand.smiles)
    if pair is None:
        pair = judge_map.get(cand.structure_key)
    if pair is None or len(pair) < 2:
        return math.nan, math.nan
    return _finite(pair[0]), _finite(pair[1])


def extract_arm_d_j3_features(
    result: WideV6ArbitratorResult,
    arm_d_signals: Mapping[str, NeonArmDSignals] | None,
    d_feat: Mapping[str, np.ndarray],
    extra_judge_scores: Mapping[str, Mapping[str, tuple[float, float]]] | None,
    *,
    cl_tan_thresholds: tuple[float, ...] = (0.80,),
) -> dict[str, np.ndarray] | None:
    """Extract live-servable B14 3-judge + near-isomer cluster features over Arm D (`[B14-2..3]`, `[B14-5]`)."""
    if extra_judge_scores is None:
        return None
    disc_map = extra_judge_scores.get("disc")
    rtr10_map = extra_judge_scores.get("rtr10")
    if not disc_map or not rtr10_map:
        return None
    arm_d = result.union.arm_d
    n_d = len(arm_d)
    if n_d < 2:
        return None

    disc_spec = np.full(n_d, math.nan, dtype=np.float64)
    disc_net = np.full(n_d, math.nan, dtype=np.float64)
    rtr10_spec = np.full(n_d, math.nan, dtype=np.float64)
    rtr10_net = np.full(n_d, math.nan, dtype=np.float64)
    d_fps: list[Any] = [None] * n_d
    d_forms: list[str] = [""] * n_d

    for j, c in enumerate(arm_d):
        ds = (arm_d_signals.get(c.smiles) or arm_d_signals.get(c.structure_key)) if arm_d_signals is not None else None
        disc_spec[j], disc_net[j] = _lookup_extra_judge_pair(disc_map, c, ds)
        rtr10_spec[j], rtr10_net[j] = _lookup_extra_judge_pair(rtr10_map, c, ds)
        smi = ds.smiles if (ds is not None and ds.smiles) else c.smiles
        if smi:
            fp, fm = morgan2_fp_and_formula(smi)
            d_fps[j] = fp
            d_forms[j] = fm

    if int(np.isfinite(disc_net).sum()) < 2 or int(np.isfinite(rtr10_net).sum()) < 2:
        return None

    # 1. Within-Hill-formula twin-judge raw-spectrum win fraction & disc gap-to-max (100% formula-prior-free).
    f_grp: dict[str, list[int]] = {}
    for j, fm in enumerate(d_forms):
        f_grp.setdefault(fm if fm else f"__UNK_{j}", []).append(j)
    wf_f_ex_s = np.full(n_d, 0.5, dtype=np.float64)
    gf_disc_s = np.full(n_d, -7.5, dtype=np.float64)
    for idxs in f_grp.values():
        if len(idxs) < 2:
            continue
        ia = np.asarray(idxs, dtype=np.int64)
        wf_f_ex_s[ia] = 0.5 * (_win_frac(disc_spec[ia]) + _win_frac(rtr10_spec[ia]))
        ds_sub = disc_spec[ia]
        fin_sub = np.isfinite(ds_sub)
        n_fin_sub = int(fin_sub.sum())
        if n_fin_sub == 1:
            gf_disc_s[ia[fin_sub]] = 0.0
        elif n_fin_sub >= 2:
            gf_disc_s[ia[fin_sub]] = np.clip(ds_sub[fin_sub] - float(np.max(ds_sub[fin_sub])), -15.0, 0.0)

    # 2. 7-/8-modality rank-bounded consensus across all 3 neural judges + 4/5 spectral/FP scorers.
    wf_disc = _win_frac(disc_net)
    wf_rtr10 = _win_frac(rtr10_net)
    wf_spec7_j3 = (
        _win_frac(d_feat["fg_score"])
        + _win_frac(d_feat["rte_scaled"])
        + _win_frac(d_feat["rtr_d2z"])
        + _win_frac(d_feat["fp_sep_score"])
        + _win_frac(d_feat["dec_net"])
        + wf_disc
        + wf_rtr10
    ) / 7.0
    wf_spec8_j3 = (7.0 * wf_spec7_j3 + _win_frac(d_feat["fg_idf_cosine"])) / 8.0
    wf_min_ex = np.minimum(wf_disc, wf_rtr10)
    sc_j3 = 0.5 * wf_f_ex_s + 0.5 * wf_spec7_j3

    out: dict[str, np.ndarray] = {
        "wf_f_ex_s": wf_f_ex_s,
        "wf_spec7_j3": wf_spec7_j3,
        "wf_spec8_j3": wf_spec8_j3,
        "gf_disc_s": gf_disc_s,
        "wf_min_ex": wf_min_ex,
        "sc_j3": sc_j3,
    }

    # 3. Within-near-isomer cluster (Morgan2 Tanimoto >= thr) 3-judge margin (reuses LRU FP cache).
    if cl_tan_thresholds:
        tan_dd = np.zeros((n_d, n_d), dtype=np.float32)
        for j in range(n_d):
            if d_fps[j] is not None:
                rest = [m for m in range(j + 1, n_d) if d_fps[m] is not None]
                if rest:
                    sims = DataStructs.BulkTanimotoSimilarity(d_fps[j], [d_fps[m] for m in rest])
                    for m, sim in zip(rest, sims, strict=True):
                        tan_dd[j, m] = sim
                        tan_dd[m, j] = sim
        for thr in cl_tan_thresholds:
            tag = f"{round(thr * 100):02d}"
            m_arr = np.zeros(n_d, dtype=np.float64)
            for j in range(n_d):
                if d_fps[j] is None:
                    continue
                nb = [m for m in range(n_d) if m != j and tan_dd[j, m] >= thr]
                if nb:
                    m_arr[j] = float(sc_j3[j] - max(sc_j3[m] for m in nb))
            out[f"d_cl{tag}_m_j3v2"] = m_arr

    return out


class ArmDEmrrScorer:
    """Fork-safe (`num_threads=1`) within-Arm-D candidate-level EMRR reranker (`[B8]`, `[B11]`, `[B14]`)."""

    def __init__(self, spec: ArmDEmrrScorerSpec):
        self.spec = spec
        self.center = np.asarray(spec.lr_model.center, dtype=np.float64)
        self.scale = np.asarray(spec.lr_model.scale, dtype=np.float64)
        self.beta = np.asarray(spec.lr_model.coefficients, dtype=np.float64)
        self.clip_z = float(spec.lr_clip_z)
        self.gb_models = [lgb.Booster(model_str=s) for s in spec.gb_boosters]
        self.et_models = [lgb.Booster(model_str=s) for s in spec.et_boosters]
        n_tree = len(spec.tree_columns)
        for model in (*self.gb_models, *self.et_models):
            if model.num_feature() != n_tree:
                raise ValueError(f"ArmDEmrrScorer booster feature count {model.num_feature()} != {n_tree}")
        self._lr_needs_murcko = any(c in _ARM_D_MURCKO_COLUMNS_SET for c in (*spec.lr_columns, *spec.tree_columns))
        self._needs_murcko = self._lr_needs_murcko or any(
            c in _ARM_D_MURCKO_COLUMNS_SET for c in (*spec.ord_lr_columns, *spec.sm_j3_columns)
        )
        if spec.ord_linear_model is not None:
            self.ord_center: np.ndarray | None = np.asarray(spec.ord_linear_model.center, dtype=np.float64)
            self.ord_scale: np.ndarray | None = np.asarray(spec.ord_linear_model.scale, dtype=np.float64)
            self.ord_beta: np.ndarray | None = np.asarray(spec.ord_linear_model.coefficients, dtype=np.float64)
        else:
            self.ord_center = None
            self.ord_scale = None
            self.ord_beta = None
        if spec.sm_j3_linear_model is not None and spec.sm_j3_blend > 0.0:
            self.sm_j3_center: np.ndarray | None = np.asarray(spec.sm_j3_linear_model.center, dtype=np.float64)
            self.sm_j3_scale: np.ndarray | None = np.asarray(spec.sm_j3_linear_model.scale, dtype=np.float64)
            self.sm_j3_beta: np.ndarray | None = np.asarray(spec.sm_j3_linear_model.coefficients, dtype=np.float64)
        else:
            self.sm_j3_center = None
            self.sm_j3_scale = None
            self.sm_j3_beta = None
        if spec.j3_residual is not None:
            jr = spec.j3_residual
            self.j3_center: np.ndarray | None = np.asarray(jr.model.center, dtype=np.float64)
            self.j3_scale: np.ndarray | None = np.asarray(jr.model.scale, dtype=np.float64)
            self.j3_beta: np.ndarray | None = np.asarray(jr.model.coefficients, dtype=np.float64)
            self._j3_needs_cl = any(c.startswith("d_cl") for c in jr.columns)
        else:
            self.j3_center = None
            self.j3_scale = None
            self.j3_beta = None
            self._j3_needs_cl = False

    def score_from_features(self, feat_dict: Mapping[str, np.ndarray], n_d: int) -> np.ndarray:
        if n_d == 0:
            return np.empty(0, dtype=np.float64)
        x_lr = np.column_stack([feat_dict[c] for c in self.spec.lr_columns])
        x_std = np.clip(
            (np.where(np.isfinite(x_lr), x_lr, self.center) - self.center) / self.scale, -self.clip_z, self.clip_z
        )
        s_lr = _mol_z_scores(x_std @ self.beta)
        comb = float(self.spec.lr_weight) * s_lr
        if self.gb_models or self.et_models:
            x_tree = np.column_stack([feat_dict[c] for c in self.spec.tree_columns]).astype(np.float32)
            if self.gb_models and self.spec.gb_weight > 0.0:
                s_gb = _mol_z_scores(
                    np.mean([m.predict(x_tree, raw_score=True, num_threads=1) for m in self.gb_models], axis=0)
                )
                comb = comb + float(self.spec.gb_weight) * s_gb
            if self.et_models and self.spec.et_weight > 0.0:
                s_et = _mol_z_scores(
                    np.mean([m.predict(x_tree, raw_score=True, num_threads=1) for m in self.et_models], axis=0)
                )
                comb = comb + float(self.spec.et_weight) * s_et
        return _mol_z_scores(comb)

    def score_ord_from_features(self, feat_dict: Mapping[str, np.ndarray], n_d: int) -> np.ndarray | None:
        """Score optional Batch-11 `ORD-ONLY` linear ordering head (`[B11-3..4]`)."""
        if self.ord_beta is None or self.ord_center is None or self.ord_scale is None:
            return None
        if n_d == 0:
            return np.empty(0, dtype=np.float64)
        x_ord = np.column_stack([feat_dict[c] for c in self.spec.ord_lr_columns])
        x_std = np.clip(
            (np.where(np.isfinite(x_ord), x_ord, self.ord_center) - self.ord_center) / self.ord_scale,
            -self.clip_z,
            self.clip_z,
        )
        return _mol_z_scores(x_std @ self.ord_beta)

    def score(
        self,
        result: WideV6ArbitratorResult,
        arm_d_signals: Mapping[str, NeonArmDSignals] | None,
        *,
        s_d_override: np.ndarray | None = None,
    ) -> np.ndarray:
        n_d = len(result.union.arm_d)
        if n_d == 0:
            return np.empty(0, dtype=np.float64)
        feat_dict = extract_arm_d_emrr_features(
            result, arm_d_signals, s_d_override=s_d_override, include_murcko=self._lr_needs_murcko
        )
        return self.score_from_features(feat_dict, n_d)

    def score_pair(
        self,
        result: WideV6ArbitratorResult,
        arm_d_signals: Mapping[str, NeonArmDSignals] | None,
        *,
        s_d_override: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return `(sm_z, ord_z)` via single-pass extraction (delegates to `score` if `ord_linear_model` is None)."""
        if self.ord_beta is None:
            return self.score(result, arm_d_signals, s_d_override=s_d_override), None
        n_d = len(result.union.arm_d)
        if n_d == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        feat_dict = extract_arm_d_emrr_features(
            result, arm_d_signals, s_d_override=s_d_override, include_murcko=self._needs_murcko
        )
        return self.score_from_features(feat_dict, n_d), self.score_ord_from_features(feat_dict, n_d)

    def score_pair_with_j3(
        self,
        result: WideV6ArbitratorResult,
        arm_d_signals: Mapping[str, NeonArmDSignals] | None,
        *,
        s_d_override: np.ndarray | None = None,
        extra_judge_scores: Mapping[str, Mapping[str, tuple[float, float]]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, np.ndarray] | None]:
        """Single-pass extraction returning `(sm_z, ord_z, j3_feat)` for `[B14-2..5]` & `[B17-2]`."""
        jr = self.spec.j3_residual
        has_sm_j3 = self.sm_j3_beta is not None and self.spec.sm_j3_blend > 0.0
        if (jr is None and not has_sm_j3) or not extra_judge_scores:
            sm_z, ord_z = self.score_pair(result, arm_d_signals, s_d_override=s_d_override)
            return sm_z, ord_z, None
        n_d = len(result.union.arm_d)
        if n_d == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), None
        feat_dict = extract_arm_d_emrr_features(
            result, arm_d_signals, s_d_override=s_d_override, include_murcko=self._needs_murcko
        )
        cl_thrs = (jr.cl_tan_threshold,) if (jr is not None and self._j3_needs_cl) else ()
        j3_feat = extract_arm_d_j3_features(
            result, arm_d_signals, feat_dict, extra_judge_scores, cl_tan_thresholds=cl_thrs
        )
        sm_z = self.score_from_features(feat_dict, n_d)
        ord_z = self.score_ord_from_features(feat_dict, n_d)
        if (
            has_sm_j3
            and j3_feat is not None
            and n_d >= 2
            and self.sm_j3_center is not None
            and self.sm_j3_scale is not None
            and self.sm_j3_beta is not None
        ):
            x_sm = np.column_stack([j3_feat[c] if c in j3_feat else feat_dict[c] for c in self.spec.sm_j3_columns])
            x_sm_std = np.clip(
                (np.where(np.isfinite(x_sm), x_sm, self.sm_j3_center) - self.sm_j3_center) / self.sm_j3_scale,
                -self.clip_z,
                self.clip_z,
            )
            sm_j3_z = _mol_z_scores(x_sm_std @ self.sm_j3_beta)
            b_sm = float(self.spec.sm_j3_blend)
            sm_z = (1.0 - b_sm) * sm_z + b_sm * sm_j3_z
        return sm_z, ord_z, j3_feat

    def compute_comb_ord(
        self,
        s_d: np.ndarray,
        new_z: np.ndarray,
        ord_z: np.ndarray | None = None,
        j3_feat: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Compute ordering score `comb_ord` (`LR54/56` + optional B14 `ArmDJ3ResidualSpec`)."""
        cur_sd = np.asarray(s_d, dtype=np.float64)
        n_d = len(cur_sd)
        if n_d < 2:
            return np.zeros(n_d, dtype=np.float64)
        sd_sd = float(cur_sd.std())
        cur_sd_z = (cur_sd - float(cur_sd.mean())) / sd_sd if sd_sd > 1e-9 else np.zeros_like(cur_sd)
        w = float(self.spec.blend_weight)
        z_ord = new_z if ord_z is None else np.asarray(ord_z, dtype=np.float64)
        comb_base = (1.0 - w) * cur_sd_z + w * z_ord
        jr = self.spec.j3_residual
        if (
            jr is not None
            and j3_feat is not None
            and self.j3_center is not None
            and self.j3_scale is not None
            and self.j3_beta is not None
        ):
            xr = np.column_stack([j3_feat[c] for c in jr.columns])
            xr_std = np.clip(
                (np.where(np.isfinite(xr), xr, self.j3_center) - self.j3_center) / self.j3_scale,
                -float(jr.clip_z),
                float(jr.clip_z),
            )
            return _mol_z_scores(float(jr.base_scale) * comb_base + xr_std @ self.j3_beta)
        return comb_base

    def blend_and_order(
        self,
        s_d: np.ndarray,
        new_z: np.ndarray,
        *,
        pi_eff: float,
        ord_z: np.ndarray | None = None,
        d_echo: Sequence[bool] | None = None,
        j3_feat: Mapping[str, np.ndarray] | None = None,
        r1_is_d1: bool = False,
    ) -> tuple[np.ndarray, list[int]]:
        """Blend `s_d` with `new_z` (`comb_sm`) and optional `ord_z`/`j3_feat` (`comb_ord`) -> `(comb_sc, perm)`."""
        cur_sd = np.asarray(s_d, dtype=np.float64)
        n_d = len(cur_sd)
        if n_d < 2:
            return cur_sd.copy(), list(range(n_d))
        sd_sd = float(cur_sd.std())
        cur_sd_z = (cur_sd - float(cur_sd.mean())) / sd_sd if sd_sd > 1e-9 else np.zeros_like(cur_sd)
        w = float(self.spec.blend_weight)
        w_sm = w * float(np.clip(pi_eff / self.spec.pi_eff_sat, 0.0, 1.0)) if self.spec.pi_eff_sat is not None else w
        z_ord = new_z if ord_z is None else np.asarray(ord_z, dtype=np.float64)
        comb_base = (1.0 - w) * cur_sd_z + w * z_ord
        comb_sm = (1.0 - w_sm) * cur_sd_z + w_sm * new_z
        c_sd = float(comb_sm.std())
        if c_sd > 1e-9 and sd_sd > 1e-9:
            comb_sc = float(cur_sd.mean()) + ((comb_sm - float(comb_sm.mean())) / c_sd) * sd_sd
        else:
            comb_sc = cur_sd.copy()

        jr = self.spec.j3_residual
        if (
            jr is not None
            and j3_feat is not None
            and self.j3_center is not None
            and self.j3_scale is not None
            and self.j3_beta is not None
        ):
            xr = np.column_stack([j3_feat[c] for c in jr.columns])
            xr_std = np.clip(
                (np.where(np.isfinite(xr), xr, self.j3_center) - self.j3_center) / self.j3_scale,
                -float(jr.clip_z),
                float(jr.clip_z),
            )
            comb_ord = _mol_z_scores(float(jr.base_scale) * comb_base + xr_std @ self.j3_beta)
        else:
            comb_ord = comb_base

        if self.spec.mode2_margin is not None and pi_eff >= self.spec.mode2_pi_min:
            best_chall = max(range(1, n_d), key=lambda j: float(comb_ord[j]))
            if float(comb_ord[best_chall] - comb_ord[0]) > self.spec.mode2_margin:
                perm = sorted(range(n_d), key=lambda j: (-float(comb_ord[j]), j))
                return comb_sc, perm

        echo_flags = (
            tuple(bool(d_echo[j]) for j in range(n_d))
            if (d_echo is not None and len(d_echo) == n_d)
            else (False,) * n_d
        )
        unpin_d1 = False
        if self.spec.ord_mode2_dz_threshold is not None or self.spec.ord_mode2_dcomb_threshold is not None:
            best_chall = max(range(1, n_d), key=lambda j: float(comb_base[j]))
            if not echo_flags[best_chall]:
                cond_dz = (
                    self.spec.ord_mode2_dz_threshold is not None
                    and float(z_ord[best_chall] - z_ord[0]) > self.spec.ord_mode2_dz_threshold
                    and float(comb_base[best_chall] - comb_base[0]) > 0.0
                )
                cond_dc = (
                    self.spec.ord_mode2_dcomb_threshold is not None
                    and float(comb_base[best_chall] - comb_base[0]) > self.spec.ord_mode2_dcomb_threshold
                )
                if cond_dz or cond_dc:
                    unpin_d1 = True

        # Batch 14 (`[B14-5]`): 3-Judge unanimous consensus Mode-2 (`R1 != D1` strictly preserves `R1 +/- = 0/0`).
        if (
            not unpin_d1
            and jr is not None
            and jr.mode2_min_dcomb is not None
            and jr.mode2_min_dsc_j3 is not None
            and jr.mode2_min_dwf_min_ex is not None
            and j3_feat is not None
            and not r1_is_d1
        ):
            ne_ks = [j for j in range(1, n_d) if not echo_flags[j]]
            if ne_ks:
                bc_v3 = max(ne_ks, key=lambda j: float(comb_ord[j]))
                if (
                    float(comb_ord[bc_v3] - comb_ord[0]) > jr.mode2_min_dcomb
                    and float(j3_feat["sc_j3"][bc_v3] - j3_feat["sc_j3"][0]) > jr.mode2_min_dsc_j3
                    and float(j3_feat["wf_min_ex"][bc_v3] - j3_feat["wf_min_ex"][0]) > jr.mode2_min_dwf_min_ex
                ):
                    unpin_d1 = True

        if unpin_d1:
            if jr is not None:
                perm = sorted(range(n_d), key=lambda j: (echo_flags[j], -float(comb_ord[j]), j))
            else:
                perm = sorted(range(n_d), key=lambda j: (-float(comb_ord[j]), j))
            return comb_sc, perm

        perm = [0, *sorted(range(1, n_d), key=lambda j: (-float(comb_ord[j]), j))]
        return comb_sc, perm


class FalseLibraryGateSpec(FrozenModel):
    """One-sided calibrated false-library gate `g_eff = min(old_g_v5, g_cal)` (`[B4-1]`)."""

    model: PairClassifierSpec | ThreeViewClassifierSpec
    min_library_score: float = Field(default=0.05, ge=0.0, le=1.0)
    combine_mode: Literal["min", "mean"] = "min"

    @model_validator(mode="after")
    def _check_columns(self) -> FalseLibraryGateSpec:
        if self.model.columns != FALSE_LIB_GATE_COLUMNS:
            raise ValueError(
                f"FalseLibraryGateSpec expects FALSE_LIB_GATE_COLUMNS ({len(FALSE_LIB_GATE_COLUMNS)}), "
                f"got {len(self.model.columns)}"
            )
        return self


class CalibratedPiDSpec(FrozenModel):
    """Calibrated cross-arm prior `pi_D(q)` + refitted (optional regime-specific) arm temperatures."""

    columns: tuple[str, ...] = PI_D_CAL_COLUMNS
    center: tuple[float, ...]
    scale: tuple[float, ...]
    intercept: float
    coefficients: tuple[float, ...]
    prior_offset: float = 0.0
    booster: str | None = None
    blend_mode: Literal["lr", "min", "mean", "platt_geom2", "platt_geom3", "platt_mean3"] = "lr"
    three_view: ThreeViewClassifierSpec | None = None
    platt_lr: tuple[float, float] | None = None
    platt_gb: tuple[float, float] | None = None
    platt_et: tuple[float, float] | None = None
    platt_lr_has_lib: tuple[float, float] | None = None
    platt_gb_has_lib: tuple[float, float] | None = None
    platt_et_has_lib: tuple[float, float] | None = None
    regime_platt_min_r1_lib: float = Field(default=0.05, ge=0.0, le=1.0)
    tau_c1: float = Field(default=0.68, gt=0.0)
    tau_r: float = Field(default=0.58, gt=0.0)
    tau_d: float = Field(default=0.80, gt=0.0)
    tau_r_db: float | None = Field(default=None, gt=0.0)
    tau_r_pc: float | None = Field(default=None, gt=0.0)
    tau_r_other: float | None = Field(default=None, gt=0.0)
    tau_d_dual: float | None = Field(default=None, gt=0.0)
    tau_d_nondual: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _check_schema(self) -> CalibratedPiDSpec:
        n = len(self.columns)
        if n == 0:
            raise ValueError("CalibratedPiDSpec requires at least one column")
        for vec in (self.center, self.scale, self.coefficients):
            if len(vec) != n or not all(map(math.isfinite, vec)):
                raise ValueError(f"CalibratedPiDSpec parameter mismatch (expected {n})")
        if min(self.scale) <= 0.0 or not math.isfinite(self.intercept) or not math.isfinite(self.prior_offset):
            raise ValueError("Invalid CalibratedPiDSpec parameters")
        if self.three_view is not None and self.three_view.columns != self.columns:
            raise ValueError("CalibratedPiDSpec.three_view.columns must match CalibratedPiDSpec.columns")
        for pair in (
            self.platt_lr,
            self.platt_gb,
            self.platt_et,
            self.platt_lr_has_lib,
            self.platt_gb_has_lib,
            self.platt_et_has_lib,
        ):
            if pair is not None and (len(pair) != 2 or not all(map(math.isfinite, pair))):
                raise ValueError("CalibratedPiDSpec Platt parameters must be finite 2-tuples")
        hl_flags = (
            self.platt_lr_has_lib is not None,
            self.platt_gb_has_lib is not None,
            self.platt_et_has_lib is not None,
        )
        if any(hl_flags):
            if self.blend_mode in ("platt_geom3", "platt_mean3") and not all(hl_flags):
                raise ValueError("Regime Platt in 3-view mode requires platt_{lr,gb,et}_has_lib")
            if self.blend_mode == "platt_geom2" and not (hl_flags[0] and hl_flags[1]):
                raise ValueError("Regime Platt in 2-view mode requires platt_{lr,gb}_has_lib")
        if self.blend_mode in ("min", "mean", "platt_geom2") and not self.booster:
            raise ValueError(f"blend_mode={self.blend_mode!r} requires a serialized LightGBM booster")
        if self.blend_mode == "platt_geom2" and (self.platt_lr is None or self.platt_gb is None):
            raise ValueError("blend_mode='platt_geom2' requires platt_lr and platt_gb")
        if self.blend_mode in ("platt_geom3", "platt_mean3"):
            if self.three_view is None:
                raise ValueError(f"blend_mode={self.blend_mode!r} requires three_view")
            if self.platt_lr is None or self.platt_gb is None or self.platt_et is None:
                raise ValueError(f"blend_mode={self.blend_mode!r} requires platt_lr, platt_gb, and platt_et")
        return self


class CalibratedPiD:
    """Runtime evaluator for calibrated `pi_D(q)` and disjoint Bayes union probabilities."""

    def __init__(self, spec: CalibratedPiDSpec):
        self.spec = spec
        self.center = np.asarray(spec.center, dtype=np.float64)
        self.scale = np.asarray(spec.scale, dtype=np.float64)
        self.beta = np.asarray(spec.coefficients, dtype=np.float64)
        self.intercept = float(spec.intercept)
        self.prior_offset = float(spec.prior_offset)
        self.model = lgb.Booster(model_str=spec.booster) if spec.booster else None
        if self.model is not None and self.model.num_feature() != len(spec.columns):
            raise ValueError("CalibratedPiD booster feature mismatch")
        self.three_view = ThreeViewClassifier(spec.three_view) if spec.three_view is not None else None

    def _validate_row(self, row: np.ndarray) -> np.ndarray:
        arr = np.asarray(row, dtype=np.float64)
        if arr.shape != (len(self.spec.columns),):
            raise ValueError(f"Expected 1D vector of len {len(self.spec.columns)}, got {arr.shape}")
        return arr

    def predict_pi_d(self, row: np.ndarray, *, r1_lib: float | None = None) -> float:
        arr = self._validate_row(row)
        mode = self.spec.blend_mode
        use_hl = (
            r1_lib is not None
            and math.isfinite(r1_lib)
            and r1_lib > self.spec.regime_platt_min_r1_lib
            and self.spec.platt_lr_has_lib is not None
            and self.spec.platt_gb_has_lib is not None
        )
        if mode in ("platt_geom3", "platt_mean3"):
            assert self.three_view is not None
            p_lr, p_gb, p_et = self.three_view.predict_views(arr)
            use_hl3 = use_hl and self.spec.platt_et_has_lib is not None
            lp = _apply_platt(p_lr, self.spec.platt_lr_has_lib if use_hl3 else self.spec.platt_lr)
            gp = _apply_platt(p_gb, self.spec.platt_gb_has_lib if use_hl3 else self.spec.platt_gb)
            ep = _apply_platt(p_et, self.spec.platt_et_has_lib if use_hl3 else self.spec.platt_et)
            out = float(math.cbrt(max(0.0, min(1.0, lp * gp * ep)))) if mode == "platt_geom3" else (lp + gp + ep) / 3.0
            return _shift_prob(out, self.prior_offset)
        z = self.intercept + float(((arr - self.center) / self.scale) @ self.beta)
        if mode == "platt_geom2":
            assert self.model is not None
            p_lr_raw = sigmoid(z)
            p_gb_raw = float(self.model.predict(arr[None, :], num_threads=1)[0])
            lp = _apply_platt(p_lr_raw, self.spec.platt_lr_has_lib if use_hl else self.spec.platt_lr)
            gp = _apply_platt(p_gb_raw, self.spec.platt_gb_has_lib if use_hl else self.spec.platt_gb)
            return _shift_prob(math.sqrt(max(0.0, min(1.0, lp * gp))), self.prior_offset)
        p_lr = sigmoid(z + self.prior_offset)
        if self.model is None or mode == "lr":
            return p_lr
        p_gb_raw = float(self.model.predict(arr[None, :], num_threads=1)[0])
        p_gb = _shift_prob(p_gb_raw, self.prior_offset)
        if mode == "min":
            return min(p_lr, p_gb)
        return 0.5 * (p_lr + p_gb)

    def predict_pi_d_conservative(self, row: np.ndarray) -> float:
        """Return uncalibrated conservative cross-arm prior (`pi_min`) reusing the same trees (`[B6-4]`)."""
        arr = self._validate_row(row)
        if self.three_view is not None:
            return self.three_view.predict_score(arr)
        z = self.intercept + float(((arr - self.center) / self.scale) @ self.beta)
        p_lr = sigmoid(z)
        if self.model is None:
            return p_lr
        p_gb = float(self.model.predict(arr[None, :], num_threads=1)[0])
        return min(p_lr, p_gb)

    def resolve_temps(
        self,
        result: WideV6ArbitratorResult,
        signals: Mapping[str, RetrievalSignals],
    ) -> tuple[float, float, float]:
        """Return effective `(tau_c1, tau_r, tau_d)` with regime overrides when configured (`[B6-2]`)."""
        sp = self.spec
        tau_c1 = sp.tau_c1
        tau_r = sp.tau_r
        if result.union.arm_r and (sp.tau_r_db is not None or sp.tau_r_pc is not None or sp.tau_r_other is not None):
            s0 = signals.get(result.union.arm_r[0].smiles)
            if s0 is not None and _finite(s0.is_database) >= 0.5:
                if sp.tau_r_db is not None:
                    tau_r = sp.tau_r_db
            elif s0 is not None and _finite(s0.is_pubchem) >= 0.5:
                if sp.tau_r_pc is not None:
                    tau_r = sp.tau_r_pc
            elif sp.tau_r_other is not None:
                tau_r = sp.tau_r_other
        tau_d = sp.tau_d
        if result.union.arm_d and (sp.tau_d_dual is not None or sp.tau_d_nondual is not None):
            d0 = result.union.arm_d[0]
            if bool(d0.in_wr1 and d0.in_fp4):
                if sp.tau_d_dual is not None:
                    tau_d = sp.tau_d_dual
            elif sp.tau_d_nondual is not None:
                tau_d = sp.tau_d_nondual
        return tau_c1, tau_r, tau_d

    def union_probabilities(
        self,
        s_c1: Sequence[float] | np.ndarray,
        s_r: Sequence[float] | np.ndarray,
        s_d: Sequence[float] | np.ndarray,
        *,
        g_v5: float,
        pi_d: float,
        tau_c1_override: float | None = None,
        tau_r_override: float | None = None,
        tau_d_override: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact `g_v5`-damped disjoint-arm Bayes probabilities summing to 1.0."""
        c1 = np.asarray(s_c1, dtype=np.float64)
        r = np.asarray(s_r, dtype=np.float64)
        d = np.asarray(s_d, dtype=np.float64)
        n_r, n_d = len(r), len(d)
        if len(c1) != n_r:
            raise ValueError(f"s_c1 length {len(c1)} != s_r length {n_r}")
        if n_r == 0 and n_d == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        g = float(np.clip(g_v5 if math.isfinite(g_v5) else 0.0, 0.0, 1.0))
        pi = float(np.clip(pi_d if math.isfinite(pi_d) else 0.0, 0.0, 1.0))
        tc = self.spec.tau_c1 if tau_c1_override is None else float(tau_c1_override)
        tr = self.spec.tau_r if tau_r_override is None else float(tau_r_override)
        td = self.spec.tau_d if tau_d_override is None else float(tau_d_override)
        if n_r == 0:
            return np.empty(0, dtype=np.float64), softmax_over_tau(d, td)
        if n_d == 0:
            p_c1 = softmax_over_tau(c1, tc)
            p_r = softmax_over_tau(r, tr)
            return g * p_c1 + (1.0 - g) * p_r, np.empty(0, dtype=np.float64)
        p_c1 = softmax_over_tau(c1, tc)
        p_r = softmax_over_tau(r, tr)
        p_d = softmax_over_tau(d, td)
        return g * p_c1 + (1.0 - g) * (1.0 - pi) * p_r, (1.0 - g) * pi * p_d


class NeonHeadConfig(FrozenModel):
    """Surgical Astra head configuration (`[B1-4]`, `[B4-4]`)."""

    prune_tier1_prob_rule: bool = False
    prune_tier1_duel_rule: bool = False
    prune_tier1_cross_rule: bool = False
    tier1_duel_threshold: float = Field(default=0.40, gt=0.0, lt=1.0)
    tier2_require_both_writers: bool = True
    use_unified_fg2_mean_in_head: bool = False
    prune_dead_emrr_head_rules: bool = False


class NeonVoteConfig(FrozenModel):
    """Unified 2-classifier LR+LGBM agreement vote configuration (`[B1-2]`, `[B1-4]`, `[B1-5]`)."""

    use_unified_fg2_mean: bool = False
    tier0_threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    tier1_threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    tier2_threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    tier1_rank2_direct_threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    tier2_single_writer_threshold: float | None = Field(default=0.40, gt=0.0, lt=1.0)
    max_r1_library_tier0: float = Field(default=0.95, ge=0.0, le=1.0)
    max_r1_library_other: float = Field(default=0.95, ge=0.0, le=1.0)
    max_r1_library_non_dual: float = Field(default=0.90, ge=0.0, le=1.0)
    tier0_require_orth_guard: bool = False
    tier0_min_delta_rte: float = -0.02
    tier0_min_delta_dec_net: float = 0.0
    apply_tier1_pubchem_guard: bool = True
    require_both_writers: bool = True
    # Fixed-RTE crossover & single-writer rank-1 expansion (`[B1-5]`).
    allow_single_writer: bool = True
    allow_crossover: bool = True
    crossover_threshold: float = Field(default=0.55, gt=0.0, lt=1.0)
    single_writer_threshold: float = Field(default=0.65, gt=0.0, lt=1.0)
    # Batch 7 (`[B7-1]`, `[B7-2]`): calibrated false-lib guard unlock & provenance-split thresholds.
    false_lib_gate_unlock_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    wr1_only_threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    fp4_only_threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    false_lib_threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    false_lib_min_r1_library: float = Field(default=0.85, ge=0.0, le=1.0)


class WithinArmDRerankSpec(FrozenModel):
    """Compact 2-/3-classifier (`D1 vs D2..D5`) within-Arm-D leader reranking judge (`[B2-4]`, `[B4-2]`)."""

    model: PairClassifierSpec | ThreeViewClassifierSpec
    max_challenger_rank: int = Field(default=5, ge=2, le=25)
    threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    use_unified_fg2_mean: bool = False
    require_both_writers_consistent: bool = False
    sync_tier_on_swap: bool = False
    # Batch 11 (`[B11-2]`): Causally valid pre-WAD extreme-disagreement veto using `ArmDEmrrScorer` `lr_model`.
    prewad_lr_veto_threshold: float | None = Field(default=None, le=0.0)
    # Batch 13 (`[B13-3]`): 3-Judge + B11 dual-over-single-writer high-conviction swap fallback.
    j3_dual_over_single_min_wad: float | None = Field(
        default=None, gt=0.0, lt=1.0, exclude_if=lambda value: value is None
    )
    j3_dual_over_single_min_b11: float | None = Field(default=None, exclude_if=lambda value: value is None)
    j3_dual_over_single_min_ez: float | None = Field(default=None, exclude_if=lambda value: value is None)
    # Batch 16 (`[B16-4]`): Post-B14 unanimous 3-judge single-over-single fallback (`R1` / `D1`).
    j3_single_over_single_enable: bool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _check_columns(self) -> WithinArmDRerankSpec:
        if self.model.columns != WITHIN_ARM_D_COLUMNS:
            raise ValueError(
                f"WithinArmDRerankSpec expects WITHIN_ARM_D_COLUMNS ({len(WITHIN_ARM_D_COLUMNS)}), "
                f"got {len(self.model.columns)}"
            )
        return self


class EMRRConfig(FrozenModel):
    """Order-preserving monotone cross-arm Expected-MRR interleaving (`[B3]`, `[B6]`, `[B7]`, `[B9]`)."""

    enabled: bool = True
    prior_shift_nats: float = 0.0
    lock_tier1_dfg_threshold: float = DEFAULT_FALSIFY_DELTA_FG
    lock_d2_under_d1: bool = True
    zero_cbw_echoes: bool = True
    preserve_within_arm_order: bool = True
    diversity_tanimoto_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    diversity_alpha: float = Field(default=0.0, ge=0.0, lt=1.0)
    joint_bayes_r1_threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    joint_bayes_r1_max_r1_lib: float = Field(default=0.90, ge=0.0, le=1.0)
    joint_bayes_r1_use_regime_temps: bool = True
    # Batch 7 (`[B7-1]`, `[B7-4]`): calibrated false-lib guard & s_d monotone inversion fix inside JointBayesR1.
    joint_bayes_r1_false_lib_unlock_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    joint_bayes_r1_sort_s_d: bool = False
    # Batch 9 (`[B9-4]`, `[B9-5]`): Arm-D heavy-tail Zipf floor (post-DirectAnchor) & surgical tail reserve.
    d_zipf_eps: float = Field(default=0.0, ge=0.0, lt=1.0)
    d_zipf_gamma: float = Field(default=1.5, gt=0.0, le=5.0)
    d_zipf_min_pi: float = Field(default=0.05, ge=0.0, le=1.0)
    d_zipf_max_g: float = Field(default=0.20, ge=0.0, le=1.0)
    stable_reserve: bool = Field(default=False, exclude_if=lambda value: not value)
    match_direct_leader: bool = Field(default=False, exclude_if=lambda value: not value)
    min_d_tail: int = Field(default=0, ge=0, le=10)
    min_d_tail_min_pi: float = Field(default=0.03, ge=0.0, le=1.0)
    min_d_tail_max_g: float = Field(default=0.20, ge=0.0, le=1.0)
    min_d_tail_replace_after: int = Field(default=18, ge=5, le=24)
    # Batch 10 (`[B10-5]`): Surgical Tier-0 `(1 - g_eff)` Arm-D seat control (`S115` finding).
    tier0_damp_min_g_eff: float | None = Field(default=None, ge=0.0, le=1.0)
    tier0_damp_max_pi_d: float | None = Field(default=None, ge=0.0, le=1.0)
    tier0_damp_factor: float = Field(default=1.0, gt=0.0, le=1.0)
    # Batch 11 (`[B11-1]`): Post-B8 non-dual `tau_d` softening (applied in EMRR Steps B/C only; Step A unchanged).
    tau_d_nondual_scale: float = Field(default=1.0, gt=0.0, le=5.0)
    # Batch 17 (`[B17-3]`, `[B17-4]`): Decoupled two-tier Arm-D Morgan2 structural-diversity penalties in Step I.
    diversity_alpha_d: float | None = Field(default=None, ge=0.0, lt=1.0, exclude_if=lambda value: value is None)
    diversity_tanimoto_threshold_d2: float = Field(default=0.0, ge=0.0, le=1.0, exclude_if=lambda value: value == 0.0)
    diversity_alpha_d2: float = Field(default=0.0, ge=0.0, lt=1.0, exclude_if=lambda value: value == 0.0)


class ArmRConsensusSpec(FrozenModel):
    """Catalog-blind non-lib Arm-R cross-arm formula & Morgan2 consensus residual (`[B9-1..2]`, `[B12-2]`)."""

    columns: tuple[str, ...] = ARM_R_CONSENSUS_5_COLUMNS
    model: LinearModelSpec
    lam: float = Field(default=1.25, ge=0.0, le=5.0)
    tau_base: float = Field(default=0.55, gt=0.0, le=5.0)
    max_r1_library: float = Field(default=0.30, ge=0.0, le=1.0)
    max_g_eff: float = Field(default=0.20, ge=0.0, le=1.0)
    top_d_k: int = Field(default=15, ge=1, le=50)
    tau_r_w: float = Field(default=0.55, gt=0.0, le=5.0)
    tau_d_w: float = Field(default=0.80, gt=0.0, le=5.0)
    clip_logit: float = Field(default=5.0, gt=0.0, le=20.0)
    # Batch 12 (`[B12-2]`): Frozen-C1 `R2..R40` `r_fg_idf_cosine` scalar residual (`pi_q`-gated; C1-5f ungated).
    fg_idf_beta: float = Field(default=0.0)
    fg_idf_scale: float = Field(default=1.0, gt=0.0)
    fg_idf_min_pi_d: float = Field(default=0.03, ge=0.0, le=1.0)
    # Batch 15 (`[B15-3]`): 1-feature cross-arm 3-judge Hill-formula mass residual on `R2..R40` (R1 pinned).
    j3_fmass_beta: float | None = Field(default=None, exclude_if=lambda value: value is None)
    j3_fmass_scale: float | None = Field(default=None, gt=0.0, exclude_if=lambda value: value is None)
    j3_fmass_max_g_eff: float | None = Field(default=None, ge=0.0, le=1.0, exclude_if=lambda value: value is None)
    j3_fmass_min_pi_d: float | None = Field(default=None, ge=0.0, le=1.0, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _check_schema(self) -> ArmRConsensusSpec:
        if self.columns != ARM_R_CONSENSUS_5_COLUMNS:
            raise ValueError(
                f"ArmRConsensusSpec expects ARM_R_CONSENSUS_5_COLUMNS ({len(ARM_R_CONSENSUS_5_COLUMNS)}), "
                f"got {self.columns}"
            )
        n_c = len(self.columns)
        for vec in (self.model.center, self.model.scale, self.model.coefficients):
            if len(vec) != n_c or not all(map(math.isfinite, vec)):
                raise ValueError(f"ArmRConsensusSpec.model length/finiteness mismatch (expected {n_c})")
        if min(self.model.scale) <= 0.0 or not math.isfinite(self.model.intercept):
            raise ValueError("Invalid ArmRConsensusSpec.model scale or intercept")
        if not (math.isfinite(self.fg_idf_beta) and math.isfinite(self.fg_idf_scale)):
            raise ValueError("ArmRConsensusSpec fg_idf_beta and fg_idf_scale must be finite")
        return self


class TailCalibJ3Spec(FrozenModel):
    """Strictly catalog-blind 3-judge query-level cross-arm union-mass `TailCalib v2` (`[B15-4]`)."""

    columns: tuple[str, ...] = TAIL_CALIB_J3_4_COLUMNS
    a_d_bias: float = 0.0
    a_d_r1d: float = 0.0
    b_r: float = 0.0
    b_d: float = 0.0
    model: LinearModelSpec
    max_g_eff: float = Field(default=0.10, ge=0.0, le=1.0)
    min_pi_d: float = Field(default=0.18, ge=0.0, le=1.0)
    clip_ad: float = Field(default=3.0, gt=0.0, le=10.0)

    @model_validator(mode="after")
    def _check_schema(self) -> TailCalibJ3Spec:
        if self.columns != TAIL_CALIB_J3_4_COLUMNS:
            raise ValueError(f"TailCalibJ3Spec expects {TAIL_CALIB_J3_4_COLUMNS}, got {self.columns}")
        n_c = len(self.columns)
        for val in (self.a_d_bias, self.a_d_r1d, self.b_r, self.b_d):
            if not math.isfinite(val):
                raise ValueError("TailCalibJ3Spec scalar parameters must be finite")
        for vec in (self.model.center, self.model.scale, self.model.coefficients):
            if len(vec) != n_c or not all(map(math.isfinite, vec)):
                raise ValueError(f"TailCalibJ3Spec.model length/finiteness mismatch (expected {n_c})")
        if min(self.model.scale) <= 0.0 or not math.isfinite(self.model.intercept):
            raise ValueError("Invalid TailCalibJ3Spec.model scale or intercept")
        return self


class TailCalibSpec(FrozenModel):
    """Gated smooth rank-reliability & R1=D tail calibration inside EMRR 2..25 (`[B9-3]`, `[B12-3]`, `[B15-4]`)."""

    mode: Literal["regime_a_r1d", "r1d_a_and_slope", "slope_only"] = "regime_a_r1d"
    a_d_db: float = 0.0
    a_d_pc: float = 0.0
    a_d_other: float = 0.0
    a_d_r1d: float = 0.0
    b_r: float = 0.0
    b_d: float = 0.0
    damp: float = Field(default=0.75, ge=0.0, le=2.0)
    max_g_eff: float = Field(default=0.10, ge=0.0, le=1.0)
    min_pi_d: float = Field(default=0.15, ge=0.0, le=1.0)
    # Batch 15 (`[B15-4]`): Catalog-blind 3-judge cross-arm union-mass TailCalib v2 (fallback to B12 when None).
    j3_calib: TailCalibJ3Spec | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _check_finite(self) -> TailCalibSpec:
        for val in (self.a_d_db, self.a_d_pc, self.a_d_other, self.a_d_r1d, self.b_r, self.b_d):
            if not math.isfinite(val):
                raise ValueError("TailCalibSpec parameters must be finite")
        return self


class SlotCalibJ3SubModelSpec(FrozenModel):
    """Non-negative standardized linear Arm-R residual sub-model for 2x2 slot-preserving `Slot-PL v3` (`[B18-2..5]`)."""

    columns: tuple[str, ...]
    model: LinearModelSpec
    scale_r: float = Field(default=1.0, gt=0.0, le=5.0)
    pin_top1: bool = False
    clip_z: float = Field(default=5.0, gt=0.0, le=20.0)

    @model_validator(mode="after")
    def _check_schema(self) -> SlotCalibJ3SubModelSpec:
        n_c = len(self.columns)
        if n_c == 0 or any(c not in SLOT_CALIB_J3_V3_COLUMNS_SET for c in self.columns):
            raise ValueError(f"SlotCalibJ3SubModelSpec.columns invalid: {self.columns}")
        for vec in (self.model.center, self.model.scale, self.model.coefficients):
            if len(vec) != n_c or not all(map(math.isfinite, vec)):
                raise ValueError(f"SlotCalibJ3SubModelSpec.model length/finiteness mismatch (expected {n_c})")
        if min(self.model.scale) <= 0.0 or not math.isfinite(self.model.intercept):
            raise ValueError("Invalid SlotCalibJ3SubModelSpec.model scale or intercept")
        return self


class SlotCalibJ3ResidualSpec(FrozenModel):
    """Arm-mass-conserving `orth_disc` + Batch-18 2x2 slot-preserving Arm-R residual (`[B15-2/5]`, `[B18]`)."""

    center: float
    scale: float = Field(gt=0.0)
    beta: float
    scale_r: float = Field(default=1.50, gt=0.0, le=5.0)
    max_g_eff: float = Field(default=0.20, ge=0.0, le=1.0)
    min_pi_d: float = Field(default=0.03, ge=0.0, le=1.0)
    max_cand_library: float = Field(default=0.05, ge=0.0, le=1.0)
    clip_z: float = Field(default=5.0, gt=0.0, le=20.0)
    # Batch 18 (`[B18-1..5]`): Slot-preserving rank permutation + adduct x pi_q 2x2 Arm-R v3 sub-models.
    slot_preserving: bool = Field(default=False, exclude_if=lambda value: not value)
    lp_nmh_model: SlotCalibJ3SubModelSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    b15_mh_model: SlotCalibJ3SubModelSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    b15_nmh_model: SlotCalibJ3SubModelSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    lp_mh_model: SlotCalibJ3SubModelSpec | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _check_finite(self) -> SlotCalibJ3ResidualSpec:
        if not (math.isfinite(self.center) and math.isfinite(self.scale) and math.isfinite(self.beta)):
            raise ValueError("SlotCalibJ3ResidualSpec center, scale, beta must be finite")
        return self


class SlotCalibSpec(FrozenModel):
    """Catalog-blind, doc-free convex Plackett-Luce joint multi-slot 2..25 calibrator (`[B12-4]`, `[B15-2/5]`)."""

    columns: tuple[str, ...] = SLOT_CALIB_16_COLUMNS
    model: LinearModelSpec
    blend_weight: float = Field(default=0.40, ge=0.0, le=1.0)
    max_g_eff: float = Field(default=0.50, ge=0.0, le=1.0)
    min_pi_d: float = Field(default=0.03, ge=0.0, le=1.0)
    top_other_k: int = Field(default=15, ge=1, le=50)
    tau_r_w: float = Field(default=0.55, gt=0.0, le=5.0)
    tau_d_w: float = Field(default=0.80, gt=0.0, le=5.0)
    tau_r_spec: float = Field(default=0.80, gt=0.0, le=5.0)
    clip_logit: float = Field(default=5.0, gt=0.0, le=20.0)
    preserve_arm_r_order: bool = False
    # Batch 15 (`[B15-2]`, `[B15-5]`): Joint-union orthogonal `orth_disc` ARM-CONS Arm-R non-lib residual.
    j3_residual: SlotCalibJ3ResidualSpec | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _check_schema(self) -> SlotCalibSpec:
        if self.columns not in (SLOT_CALIB_16_COLUMNS, SLOT_CALIB_18_COLUMNS):
            raise ValueError(
                f"SlotCalibSpec expects SLOT_CALIB_16_COLUMNS or SLOT_CALIB_18_COLUMNS, got len={len(self.columns)}"
            )
        n_c = len(self.columns)
        for vec in (self.model.center, self.model.scale, self.model.coefficients):
            if len(vec) != n_c or not all(map(math.isfinite, vec)):
                raise ValueError(f"SlotCalibSpec.model length/finiteness mismatch (expected {n_c})")
        if min(self.model.scale) <= 0.0 or not math.isfinite(self.model.intercept):
            raise ValueError("Invalid SlotCalibSpec.model scale or intercept")
        return self


class ArmRSelJudgeSpec(FrozenModel):
    """Strictly doc-free guarded same-catalog `R1 vs SelR1` 2-/3-classifier leg judge (`[B3-3]`, `[B4-3]`)."""

    model: PairClassifierSpec | ThreeViewClassifierSpec
    threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    max_sel1_rank: int = Field(default=10, ge=2, le=25)
    max_r1_fg: float = 0.75
    max_r1_library: float | None = Field(default=None, ge=0.0, le=1.0)
    min_delta_dec_net: float = -1.0
    min_delta_fg: float = -0.08
    min_delta_rte: float = -0.08

    @model_validator(mode="after")
    def _check_columns(self) -> ArmRSelJudgeSpec:
        if self.model.columns not in (ARM_R_SEL1_COLUMNS, ARM_R_SEL1_B5_COLUMNS):
            raise ValueError(
                f"ArmRSelJudgeSpec expects ARM_R_SEL1_COLUMNS ({len(ARM_R_SEL1_COLUMNS)}) or "
                f"ARM_R_SEL1_B5_COLUMNS ({len(ARM_R_SEL1_B5_COLUMNS)}), got {len(self.model.columns)}"
            )
        return self


CalibratedPiD2ClfSpec = CalibratedPiDSpec


class ExtraJudgeReorderSpec(FrozenModel):

    aliases: tuple[str, ...] = ("disc", "rtr10")
    alpha_arm_r: float = Field(default=0.45, ge=0.0, le=2.0)
    alpha_arm_d: float = Field(default=0.25, ge=0.0, le=2.0)
    arm_r_agg: Literal["min_extra", "mean_extra", "min_all3", "mean_all3"] = "min_extra"
    arm_d_agg: Literal["mean_extra", "min_extra", "min_all3", "mean_all3"] = "mean_extra"
    max_lib_arm_r: float = Field(default=0.30, ge=0.0, le=1.0)
    max_g_v5_arm_r: float = Field(default=0.15, ge=0.0, le=1.0)
    max_r0_lib_arm_r: float = Field(default=0.05, ge=0.0, le=1.0)
    # Batch 13 (`[B13-1]`, `[B13-2]`) & Batch 14 (`[B14-1]`): Arm-R R1 outlier guard, adduct-aware non-MH rtr10
    # upweighting + catalog-blind C1-5f R1 selection, and optional s_d permutation alignment.
    r1_guard_min_ds_r: float | None = Field(default=None, exclude_if=lambda value: value is None)
    r1_guard_min_dfg: float | None = Field(default=None, exclude_if=lambda value: value is None)
    r1_c1_lam: float | None = Field(default=None, ge=0.0, le=5.0, exclude_if=lambda value: value is None)
    nonmh_w_min: float | None = Field(default=None, ge=0.0, le=2.0, exclude_if=lambda value: value is None)
    nonmh_w_rtr: float | None = Field(default=None, ge=0.0, le=2.0, exclude_if=lambda value: value is None)
    permute_s_d: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    # Batch 16 (`[B16-1]`, `[B16-2]`): MH-only 2f PL R1 residual & `g_cal`-gated strict R1-ONLY false-lib unlock.
    r1_mh_j3_columns: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    r1_mh_j3_model: LinearModelSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    r1_unlock_max_g_cal: float | None = Field(default=None, ge=0.0, le=1.0, exclude_if=lambda value: value is None)
    r1_unlock_max_r0_lib: float | None = Field(default=None, ge=0.0, le=1.0, exclude_if=lambda value: value is None)
    r1_unlock_min_ds_r: float | None = Field(default=None, exclude_if=lambda value: value is None)
    r1_unlock_min_dfg: float | None = Field(default=None, exclude_if=lambda value: value is None)
    r1_unlock_min_ez: float | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _check_aliases(self) -> ExtraJudgeReorderSpec:
        if not self.aliases or len(set(self.aliases)) != len(self.aliases):
            raise ValueError("ExtraJudgeReorderSpec.aliases must be non-empty and unique")
        if self.r1_mh_j3_model is not None:
            if self.r1_mh_j3_columns != ARM_R_R1_MH_J3_2_COLUMNS:
                raise ValueError(
                    f"ExtraJudgeReorderSpec.r1_mh_j3_columns must be {ARM_R_R1_MH_J3_2_COLUMNS}, "
                    f"got {self.r1_mh_j3_columns}"
                )
            n_c = len(self.r1_mh_j3_columns)
            for vec in (self.r1_mh_j3_model.center, self.r1_mh_j3_model.scale, self.r1_mh_j3_model.coefficients):
                if len(vec) != n_c or not all(map(math.isfinite, vec)):
                    raise ValueError("ExtraJudgeReorderSpec.r1_mh_j3_model length/finiteness mismatch")
            if min(self.r1_mh_j3_model.scale) <= 0.0 or not math.isfinite(self.r1_mh_j3_model.intercept):
                raise ValueError("Invalid ExtraJudgeReorderSpec.r1_mh_j3_model scale or intercept")
        return self


class NeonFusionSpec(FrozenModel):
    """Top-level JSON-serializable Neon-Astra Fusion specification (Batches 1-6 / NeonFusion-V2)."""

    schema_version: int = NEON_FUSION_SCHEMA_VERSION
    head: NeonHeadConfig = Field(default_factory=NeonHeadConfig)
    vote_config: NeonVoteConfig = Field(default_factory=NeonVoteConfig)
    vote_model: PairClassifierSpec | ThreeViewClassifierSpec = Field(
        validation_alias=AliasChoices("vote_model", "vote")
    )
    duel_weights: tuple[float, ...] = SERVING_DUEL
    tier1_duel_model: PairClassifierSpec | None = None
    tier1_duel_veto_threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    tier1_head_veto_threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    tier1_direct_head_veto_threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    false_lib_gate: FalseLibraryGateSpec | None = None
    pi_d_cal: CalibratedPiDSpec | None = None
    direct_leader_anchor: DirectLeaderAnchorSpec | None = None
    arm_d_emrr_scorer: ArmDEmrrScorerSpec | None = None
    arm_r_consensus: ArmRConsensusSpec | None = None
    tail_calib: TailCalibSpec | None = None
    slot_calib: SlotCalibSpec | None = None
    arm_d_rerank: WithinArmDRerankSpec | None = None
    emrr: EMRRConfig | None = None
    arm_r_leg: ArmRSelJudgeSpec | None = None
    extra_judge_reorder: ExtraJudgeReorderSpec | None = Field(default=None, exclude_if=lambda value: value is None)

    @property
    def uses_adduct_flag(self) -> bool:
        """True when any active Batch 13+ gate uses the live query `[M+H]+` adduct flag (`has_mh`)."""
        ej = self.extra_judge_reorder
        if ej is not None and (
            ej.nonmh_w_rtr is not None or ej.r1_mh_j3_model is not None or ej.r1_unlock_max_g_cal is not None
        ):
            return True
        anc = self.direct_leader_anchor
        if anc is not None and (
            anc.vote_j3_min_vmean is not None or anc.direct_j3_enable or anc.vote_j3_nonmh_min_dr_net is not None
        ):
            return True
        jr = self.slot_calib.j3_residual if self.slot_calib is not None else None
        return jr is not None and (
            jr.lp_nmh_model is not None
            or jr.b15_mh_model is not None
            or jr.b15_nmh_model is not None
            or jr.lp_mh_model is not None
        )

    @model_validator(mode="after")
    def _check_vote_schema(self) -> NeonFusionSpec:
        if self.vote_model.columns not in _VOTE_SCHEMAS:
            raise ValueError(
                f"NeonFusionSpec.vote_model.columns must match VOTE_COLUMNS (29), NEON_B2_VOTE_COLUMNS (40), "
                f"NEON_B5_VOTE_COLUMNS (65), or NEON_B5_PID_COLUMNS (77), got len={len(self.vote_model.columns)}"
            )
        return self

    @property
    def vote(self) -> PairClassifierSpec | ThreeViewClassifierSpec:
        """Canonical alias for `vote_model` supporting Batch 1-5 schemas."""
        return self.vote_model

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.model_dump(mode="json")), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> NeonFusionSpec:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def _is_cross_flag(d1_signals: NeonArmDSignals | None, cand: PooledCandidate) -> bool:
    if d1_signals is not None:
        return bool(d1_signals.is_crossover > 0.5)
    return not (cand.in_wr1 or cand.in_fp4)


def _resolve_d1_signal(
    result: WideV6ArbitratorResult,
    arm_d_signals: Mapping[str, NeonArmDSignals] | NeonArmDSignals | None,
) -> NeonArmDSignals | None:
    if arm_d_signals is None:
        return None
    if isinstance(arm_d_signals, NeonArmDSignals):
        return arm_d_signals
    if not result.union.arm_d:
        return None
    d0 = result.union.arm_d[0]
    return arm_d_signals.get(d0.smiles) or arm_d_signals.get(d0.structure_key)


def _effective_d1_fg(
    result: WideV6ArbitratorResult,
    d1_signals: NeonArmDSignals | None,
    *,
    use_unified_fg2_mean: bool,
) -> float:
    if use_unified_fg2_mean and d1_signals is not None and math.isfinite(d1_signals.fg2_mean):
        return float(d1_signals.fg2_mean)
    return _finite(result.union.arm_d[0].fragment_explanation)


def _effective_d1_rte(
    result: WideV6ArbitratorResult,
    d1_signals: NeonArmDSignals | None,
) -> float:
    d = result.union.arm_d[0]
    is_cross = _is_cross_flag(d1_signals, d)
    if d1_signals is not None and math.isfinite(d1_signals.rte_scaled):
        return normalize_serving_rte(d1_signals.rte_scaled, is_cross)
    return normalize_serving_rte(d.tower_score, is_cross)


def _max_arm_r_signal(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    attr: Literal["fragment_explanation", "tower_score", "dec_net"],
) -> float:
    vals = [_finite(getattr(signals[c.smiles], attr)) for c in result.union.arm_r if c.smiles in signals]
    finite_vals = [v for v in vals if math.isfinite(v)]
    return max(finite_vals) if finite_vals else math.nan


def compute_clean_deltas(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    d1_signals: NeonArmDSignals | None = None,
    *,
    use_unified_fg2_mean: bool = False,
) -> tuple[float, float, float]:
    """Compute parity-clean `(delta_fg, delta_rte, delta_dec_net)` using scaled RTE (and optional `fg2_mean`)."""
    if not result.union.arm_d:
        return math.nan, math.nan, math.nan
    d_fg = _effective_d1_fg(result, d1_signals, use_unified_fg2_mean=use_unified_fg2_mean)
    r_max_fg = _max_arm_r_signal(result, signals, "fragment_explanation")
    if math.isfinite(d_fg) and math.isfinite(r_max_fg):
        delta_fg = d_fg - r_max_fg
    else:
        delta_fg = _finite(result.falsification.delta_fg)

    d_rte = _effective_d1_rte(result, d1_signals)
    r_max_rte = _max_arm_r_signal(result, signals, "tower_score")
    if math.isfinite(d_rte) and math.isfinite(r_max_rte):
        delta_rte = d_rte - r_max_rte
    else:
        raw_drte = _finite(result.falsification.delta_rte)
        is_cross = _is_cross_flag(d1_signals, result.union.arm_d[0])
        delta_rte = math.nan if (is_cross and math.isfinite(raw_drte) and abs(raw_drte) > 2.0) else raw_drte

    delta_dec_net = _finite(result.falsification.delta_dec_net)
    return delta_fg, delta_rte, delta_dec_net


def pi_d_cal_features(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    d1_signals: NeonArmDSignals | None = None,
    *,
    use_unified_fg2_mean: bool = True,
) -> np.ndarray:
    """Extract the 12 clean query-level features in `PI_D_CAL_COLUMNS` order."""
    top1_in_cat = 1.0 if "top1_in_cat" in result.tier_reason else 0.0
    sr = np.asarray(result.s_r, dtype=np.float64)
    sr_fin = sr[np.isfinite(sr)]
    if len(sr_fin) >= 2:
        sd = float(sr_fin.std())
        r_evt_top1_z = (float(sr_fin.max()) - float(sr_fin.mean())) / sd if sd > 1e-9 else 0.0
    else:
        r_evt_top1_z = 0.0

    r_max_fg = _max_arm_r_signal(result, signals, "fragment_explanation")
    r_max_rte = _max_arm_r_signal(result, signals, "tower_score")
    r_max_dec = _max_arm_r_signal(result, signals, "dec_net")
    delta_fg, delta_rte, delta_dec = compute_clean_deltas(
        result, signals, d1_signals, use_unified_fg2_mean=use_unified_fg2_mean
    )
    d_fg_clip = float(np.clip(delta_fg, -0.15, 0.15)) if math.isfinite(delta_fg) else math.nan
    d_rte_clip = float(np.clip(delta_rte, -0.30, 0.30)) if math.isfinite(delta_rte) else math.nan
    d_dec_clip = float(np.clip(delta_dec, -8.0, 8.0)) if math.isfinite(delta_dec) else math.nan

    is_echo = bool(result.falsification.is_cbw_echo) or (
        bool(result.union.arm_d) and bool(result.union.arm_d[0].is_cbw_echo)
    )
    cons_ok = float(
        (not is_echo)
        and math.isfinite(delta_fg)
        and delta_fg > DEFAULT_FALSIFY_DELTA_FG
        and math.isfinite(delta_rte)
        and delta_rte > DEFAULT_FALSIFY_DELTA_RTE
        and math.isfinite(delta_dec)
        and delta_dec > DEFAULT_FALSIFY_DELTA_DEC_NET
    )
    both_writers = (
        float(bool(result.union.arm_d[0].in_wr1 and result.union.arm_d[0].in_fp4)) if result.union.arm_d else 0.0
    )
    vals = [
        top1_in_cat,
        r_evt_top1_z,
        r_max_fg,
        r_max_rte,
        r_max_dec,
        d_fg_clip,
        d_rte_clip,
        d_dec_clip,
        cons_ok,
        _finite(result.g_v5),
        _finite(result.max_lib),
        both_writers,
    ]
    return np.nan_to_num(np.asarray(vals, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def neon_vote_features(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    d1_signals: NeonArmDSignals | None = None,
    *,
    columns: tuple[str, ...] = VOTE_COLUMNS,
    use_unified_fg2_mean: bool = False,
    pi_d_override: float | None = None,
) -> np.ndarray:
    """Return 29f (B1), 40f (B2), 65f (`CurStrict25`, B5 Vote), or 77f (`CurStrict37`, B5 PiD) feature row."""
    if columns not in _VOTE_SCHEMAS:
        raise ValueError(f"Unsupported neon_vote_features schema of length {len(columns)}")
    retrieval, generated = result.union.arm_r, result.union.arm_d
    r, d = signals[retrieval[0].smiles], generated[0]
    n = len(retrieval)
    probs = result.union_probabilities
    pr, pd = probs[0], probs[n]

    d_score = _finite(d.decoder_score)
    d_fg = _effective_d1_fg(result, d1_signals, use_unified_fg2_mean=use_unified_fg2_mean)
    d_rte_raw = _effective_d1_rte(result, d1_signals)
    r_tower = float(np.clip(r.tower_score, -1.0, 1.2))
    d_tower = float(np.clip(d_rte_raw, -1.0, 1.2))

    delta_fg, delta_rte, delta_dec = compute_clean_deltas(
        result, signals, d1_signals, use_unified_fg2_mean=use_unified_fg2_mean
    )
    pi_val = float(pi_d_override) if (pi_d_override is not None and math.isfinite(pi_d_override)) else result.pi_d

    values = [
        r.decoder_score,
        d_score - r.decoder_score,
        r.dec_net,
        d_score - _finite(d.decoder_formula_score) - r.dec_net,
        r.fragment_explanation,
        d_fg - r.fragment_explanation,
        r_tower,
        d_tower - r_tower,
        r.fingerprint_separation_score,
        _finite(d.fingerprint_separation_score) - r.fingerprint_separation_score,
        r.library_score,
        r.is_database,
        r.is_pubchem,
        pr,
        pd,
        _gap(pd, pr),
        result.g_v5,
        result.max_lib,
        pi_val,
        math.log1p(r.position),
        float(bool(d.in_wr1)),
        float(bool(d.in_fp4)),
        _finite(d.writer_zipf_weight),
        _finite(d.cbw_max_tan),
        float(np.clip(delta_fg, -0.15, 0.15)) if math.isfinite(delta_fg) else math.nan,
        float(np.clip(delta_rte, -0.30, 0.30)) if math.isfinite(delta_rte) else math.nan,
        float(np.clip(delta_dec, -8.0, 8.0)) if math.isfinite(delta_dec) else math.nan,
        _gap(pd, probs[n + 1]) if len(generated) > 1 else 0.0,
        _gap(pr, probs[1]) if n > 1 else 0.0,
    ]
    if columns in (NEON_B2_VOTE_COLUMNS, NEON_B5_VOTE_COLUMNS, NEON_B5_PID_COLUMNS):
        r1_jmin = _finite(getattr(r, "j_spec_min_z", math.nan))
        if d1_signals is not None:
            values.extend(
                [
                    _finite(d1_signals.tan_to_r_star),
                    _finite(d1_signals.tan_to_pure_base1),
                    _finite(d1_signals.max_tan_pool15),
                    _finite(d1_signals.max_tan_beam5_other),
                    _finite(d1_signals.stage2_cross_score_z),
                    1.0 if d1_signals.is_crossover > 0.5 else 0.0,
                    _finite(d1_signals.cross_frag_balance),
                    r1_jmin,
                    _finite(d1_signals.j_spec_min_z),
                    _finite(d1_signals.j_spec_std_z),
                    _finite(d1_signals.dec_net_per_heavy),
                ]
            )
        else:
            values.extend(
                [
                    math.nan,
                    math.nan,
                    math.nan,
                    math.nan,
                    math.nan,
                    1.0 if not (d.in_wr1 or d.in_fp4) else 0.0,
                    math.nan,
                    r1_jmin,
                    math.nan,
                    math.nan,
                    math.nan,
                ]
            )
    if columns in (NEON_B5_VOTE_COLUMNS, NEON_B5_PID_COLUMNS):

        def _r_ex(col: str) -> float:
            return r.extra_value(col) if isinstance(r, NeonRetrievalSignals) else math.nan

        def _d_ex(col: str) -> float:
            return d1_signals.extra_value(col) if d1_signals is not None else math.nan

        # Family A (12f): query-level score distributions, real-SMILES formula match, group/beam counts.
        g = float(np.clip(_finite(result.g_v5) if math.isfinite(_finite(result.g_v5)) else 0.0, 0.0, 1.0))
        s_c1 = np.asarray(result.s_c1, dtype=np.float64)
        s_r = np.asarray(result.s_r, dtype=np.float64)
        s_d = np.asarray(result.s_d, dtype=np.float64)
        if n and len(s_r) == n and len(s_c1) == n:
            p_r_dist = g * softmax_over_tau(s_c1, 0.65) + (1.0 - g) * softmax_over_tau(s_r, 0.58)
            h_pr = _prob_entropy(p_r_dist)
            top5_pr = float(p_r_dist[:5].sum())
            sr0 = float(s_r[0])
            sc10 = float(s_c1[0])
        else:
            h_pr = top5_pr = sr0 = sc10 = 0.0
        n_d = len(generated)
        if n_d and len(s_d) == n_d:
            p_d_dist = softmax_over_tau(s_d, 0.80)
            h_pd = _prob_entropy(p_d_dist)
            top5_pd = float(p_d_dist[:5].sum())
            sd0 = float(s_d[0])
        else:
            h_pd = top5_pd = sd0 = 0.0

        r1_smi = r.smiles if (isinstance(r, NeonRetrievalSignals) and r.smiles) else retrieval[0].smiles
        d1_smi = d1_signals.smiles if (d1_signals is not None and d1_signals.smiles) else generated[0].smiles
        f_r1 = hill_formula(r1_smi)
        f_d1 = hill_formula(d1_smi)
        same_f = 1.0 if (f_r1 and f_d1 and f_r1 == f_d1) else 0.0

        is_ed = _r_ex("is_edits")
        is_rg = _r_ex("is_regioisomer")
        is_pe = _r_ex("is_pubchem_edit")
        r1_ed_rg = (
            1.0
            if (
                (math.isfinite(is_ed) and is_ed >= 0.5)
                or (math.isfinite(is_rg) and is_rg >= 0.5)
                or (math.isfinite(is_pe) and is_pe >= 0.5)
            )
            else 0.0
        )
        n_dual = float(sum(1 for c in generated if c.in_wr1 and c.in_fp4))
        frac_echo = float(sum(1 for c in generated if c.is_cbw_echo)) / max(1, n_d)

        values.extend(
            [
                # CurA (12f)
                h_pr,
                top5_pr,
                h_pd,
                top5_pd,
                sr0,
                sc10,
                sd0,
                same_f,
                r1_ed_rg,
                is_rg,
                n_dual,
                frac_echo,
                # CurB (7f)
                _r_ex("rr_matched_log"),
                _r_ex("rr_coverage"),
                _r_ex("rr_library_covered"),
                _r_ex("rr_query_explained"),
                _r_ex("rr_entropy"),
                _r_ex("lib_margin_other"),
                _r_ex("leader_spec_margin_z"),
                # CurC_Strict (6f; ZERO fg2_spread!)
                _r_ex("nbr_spec_weighted_tan"),
                _r_ex("cluster_local_judge_margin"),
                _r_ex("cluster_local_fg_margin"),
                _finite(getattr(r, "pr_z", math.nan)),
                _r_ex("analog_score"),
                _r_ex("formula_explained"),
            ]
        )
        if columns == NEON_B5_PID_COLUMNS:
            # CurD_Clean (12f; Parity #6 fixed rtr_minus_rte_z & penta_with_rtr_z!)
            values.extend(
                [
                    _d_ex("fg_pred_prec"),
                    _d_ex("fg_excl_net"),
                    _finite(d1_signals.dec_spec_z) if d1_signals is not None else math.nan,
                    _d_ex("dec_formula_z"),
                    _d_ex("dec_spec_minus_net_z"),
                    _finite(d1_signals.rtr_minus_rte_z) if d1_signals is not None else math.nan,
                    _finite(d1_signals.penta_with_rtr_z) if d1_signals is not None else math.nan,
                    _d_ex("writer_member_share"),
                    _d_ex("seq_gap_norm"),
                    _finite(d1_signals.d_decs_vs_base_max) if d1_signals is not None else math.nan,
                    _d_ex("rdkit_heavy_atoms"),
                    _finite(d1_signals.fp_sep_gap) if d1_signals is not None else math.nan,
                ]
            )
    return np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def within_arm_d_pair_features(
    result: WideV6ArbitratorResult,
    challenger_index: int,
    arm_d_signals: Mapping[str, NeonArmDSignals],
    *,
    use_unified_fg2_mean: bool = False,
) -> np.ndarray:
    """Build the `WITHIN_ARM_D_COLUMNS` feature row comparing `arm_d[challenger_index]` vs `arm_d[0]`."""
    arm_d = result.union.arm_d
    inc_c = arm_d[0]
    ch_c = arm_d[challenger_index]
    inc_s = arm_d_signals.get(inc_c.smiles) or arm_d_signals.get(inc_c.structure_key)
    ch_s = arm_d_signals.get(ch_c.smiles) or arm_d_signals.get(ch_c.structure_key)

    def _sig_val(sig: NeonArmDSignals | None, attr: str) -> float:
        return _finite(getattr(sig, attr)) if sig is not None else math.nan

    def _cand_fg(cand: PooledCandidate, sig: NeonArmDSignals | None) -> float:
        if use_unified_fg2_mean and sig is not None and math.isfinite(sig.fg2_mean):
            return float(sig.fg2_mean)
        return _finite(cand.fragment_explanation)

    def _cand_rte(cand: PooledCandidate, sig: NeonArmDSignals | None) -> float:
        is_c = _is_cross_flag(sig, cand)
        if sig is not None and math.isfinite(sig.rte_scaled):
            return normalize_serving_rte(sig.rte_scaled, is_c)
        return normalize_serving_rte(cand.tower_score, is_c)

    def _cand_dec_net(cand: PooledCandidate) -> float:
        return _finite(cand.decoder_score) - _finite(cand.decoder_formula_score)

    inc_sd = float(result.s_d[0]) if len(result.s_d) > 0 else _sig_val(inc_s, "arm_d_score")
    ch_sd = float(result.s_d[challenger_index]) if challenger_index < len(result.s_d) else _sig_val(ch_s, "arm_d_score")

    values = [
        _sig_val(ch_s, "stage2_cross_score_z") - _sig_val(inc_s, "stage2_cross_score_z"),
        ch_sd - inc_sd,
        _cand_fg(ch_c, ch_s) - _cand_fg(inc_c, inc_s),
        _sig_val(ch_s, "fg_z") - _sig_val(inc_s, "fg_z"),
        _sig_val(ch_s, "fg_gap") - _sig_val(inc_s, "fg_gap"),
        _cand_rte(ch_c, ch_s) - _cand_rte(inc_c, inc_s),
        _sig_val(ch_s, "rte_z") - _sig_val(inc_s, "rte_z"),
        _finite(ch_c.fingerprint_separation_score) - _finite(inc_c.fingerprint_separation_score),
        _sig_val(ch_s, "fp_sep_z") - _sig_val(inc_s, "fp_sep_z"),
        _cand_dec_net(ch_c) - _cand_dec_net(inc_c),
        _sig_val(ch_s, "dec_spec_z") - _sig_val(inc_s, "dec_spec_z"),
        _sig_val(ch_s, "dec_net_z") - _sig_val(inc_s, "dec_net_z"),
        _sig_val(ch_s, "j_spec_min_z") - _sig_val(inc_s, "j_spec_min_z"),
        _sig_val(ch_s, "j_spec_std_z") - _sig_val(inc_s, "j_spec_std_z"),
        _sig_val(ch_s, "dec_net_per_heavy") - _sig_val(inc_s, "dec_net_per_heavy"),
        _sig_val(ch_s, "tan_to_r_star") - _sig_val(inc_s, "tan_to_r_star"),
        _sig_val(ch_s, "tan_to_pure_base1") - _sig_val(inc_s, "tan_to_pure_base1"),
        _sig_val(ch_s, "max_tan_pool15") - _sig_val(inc_s, "max_tan_pool15"),
        _sig_val(ch_s, "max_tan_beam5_other") - _sig_val(inc_s, "max_tan_beam5_other"),
        _finite(ch_c.writer_zipf_weight) - _finite(inc_c.writer_zipf_weight),
        _sig_val(ch_s, "writer_seq_inv_rank") - _sig_val(inc_s, "writer_seq_inv_rank"),
        1.0 if _is_cross_flag(inc_s, inc_c) else 0.0,
        1.0 if _is_cross_flag(ch_s, ch_c) else 0.0,
        1.0 if (inc_c.in_wr1 and inc_c.in_fp4) else 0.0,
        1.0 if (ch_c.in_wr1 and ch_c.in_fp4) else 0.0,
        math.log1p(challenger_index + 1),
    ]
    return np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def false_lib_gate_features(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    *,
    min_library_score: float = 0.05,
) -> tuple[np.ndarray, bool]:
    """Extract 19 pure library-match-quality features (`FALSE_LIB_GATE_COLUMNS`) and `has_lib` flag (`[B4-1]`)."""
    arm_r = result.union.arm_r
    if not arm_r:
        return np.zeros(len(FALSE_LIB_GATE_COLUMNS), dtype=np.float64), False

    libs: list[float] = []
    for cand in arm_r:
        sig = signals.get(cand.smiles)
        raw_lib = _finite(sig.library_score) if sig is not None else _finite(cand.library_score)
        libs.append(raw_lib if math.isfinite(raw_lib) else 0.0)
    ml = max(libs)
    if ml <= min_library_score:
        return np.zeros(len(FALSE_LIB_GATE_COLUMNS), dtype=np.float64), False

    li = int(np.argmax(libs))
    lead_sig = signals.get(arm_r[li].smiles)
    if lead_sig is None:
        return np.zeros(len(FALSE_LIB_GATE_COLUMNS), dtype=np.float64), False

    def _extra(col: str) -> float:
        if isinstance(lead_sig, NeonRetrievalSignals):
            return lead_sig.extra_value(col)
        return math.nan

    sl2_raw = _extra("slate_second_lib")
    sl2 = sl2_raw if math.isfinite(sl2_raw) else 0.0
    rte_raw = _finite(lead_sig.tower_score)
    rte_clip = float(np.clip(rte_raw, -1.0, 1.2)) if math.isfinite(rte_raw) else math.nan

    vals = [
        ml,
        sl2,
        ml - sl2,
        _extra("lib_margin_other"),
        _extra("rr_matched_log"),
        _extra("rr_entropy"),
        _extra("rr_query_explained"),
        _extra("rr_top3_covered"),
        _extra("rr_few_pairs"),
        _extra("rr_named_twice"),
        _extra("rr_gap"),
        _extra("rr_library_covered"),
        _extra("rr_library_covered_margin"),
        _extra("rr_coverage"),
        _finite(lead_sig.fragment_explanation),
        rte_clip,
        _finite(lead_sig.dec_net),
        1.0 if li == 0 else 0.0,
        _finite(result.g_v5),
    ]
    return np.nan_to_num(np.asarray(vals, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), True


def score_false_lib_gate(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    spec: FalseLibraryGateSpec,
    classifier: BinaryClassifier,
) -> float:
    """Compute calibrated `g_cal = P(true_lib | has_lib)` in `[0, 1]` before `min(old_g, g_cal)` (`[B7-1]`)."""
    row, has_lib = false_lib_gate_features(result, signals, min_library_score=spec.min_library_score)
    if not has_lib:
        return 0.0
    if spec.combine_mode == "min":
        g_cal = classifier.predict_score(row)
    else:
        p_a, p_b = classifier.predict_proba(row)
        g_cal = 0.5 * (p_a + p_b)
    return float(np.clip(g_cal if math.isfinite(g_cal) else 0.0, 0.0, 1.0))


def apply_false_lib_gate(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    spec: FalseLibraryGateSpec,
    classifier: BinaryClassifier,
    *,
    g_cal_override: float | None = None,
) -> WideV6ArbitratorResult:
    """Apply strictly one-sided calibrated false-library veto `g_eff = min(old_g_v5, g_cal)` (`[B4-1]`)."""
    old_g = _finite(result.g_v5)
    if not math.isfinite(old_g) or old_g <= 0.0:
        return result
    g_cal = (
        float(np.clip(g_cal_override, 0.0, 1.0))
        if (g_cal_override is not None and math.isfinite(g_cal_override))
        else score_false_lib_gate(result, signals, spec, classifier)
    )
    g_eff = float(min(old_g, g_cal))
    if g_eff >= old_g:
        return result
    return result.model_copy(update={"g_v5": g_eff})


def apply_within_arm_d_rerank(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    arm_d_signals: Mapping[str, NeonArmDSignals],
    spec: WithinArmDRerankSpec,
    classifier: BinaryClassifier,
    *,
    arm_d_emrr_scorer: ArmDEmrrScorer | None = None,
    extra_judge_scores: Mapping[str, Mapping[str, tuple[float, float]]] | None = None,
    _arm_d_j3_cache: dict[str, Any] | None = None,
) -> WideV6ArbitratorResult:
    """Promote strongest non-echo Arm-D challenger (`D2..D5`) to `arm_d[0]` (`[B2..B16]`)."""
    union = result.union
    if len(union.arm_d) < 2:
        return result

    n_r = len(union.arm_r)
    d1_old_key = union.connectivity_keys[n_r]
    # Only swap when D1 is already placed in ranked_keys; avoids evicting D1 on Tier-0 single-slot admission.
    if d1_old_key not in result.ranked_keys:
        return result

    inc_c = union.arm_d[0]
    limit = min(spec.max_challenger_rank, len(union.arm_d))
    best_k: int | None = None
    swap_tag = "neon_arm_d_rerank"
    if not (spec.require_both_writers_consistent and not (inc_c.in_wr1 and inc_c.in_fp4)):
        best_score = spec.threshold
        for k in range(1, limit):
            cand_k = union.arm_d[k]
            if cand_k.is_cbw_echo is not False:
                continue
            if spec.require_both_writers_consistent and not (cand_k.in_wr1 and cand_k.in_fp4):
                continue
            row = within_arm_d_pair_features(result, k, arm_d_signals, use_unified_fg2_mean=spec.use_unified_fg2_mean)
            score = classifier.predict_score(row)
            if score > best_score:
                best_score = score
                best_k = k

        # Batch 11 (`[B11-2]`): Causally valid pre-WAD extreme-disagreement veto using `ArmDEmrrScorer` `lr_model`.
        if best_k is not None and spec.prewad_lr_veto_threshold is not None and arm_d_emrr_scorer is not None:
            z_pre = arm_d_emrr_scorer.score(result, arm_d_signals)
            if len(z_pre) == len(union.arm_d) and float(z_pre[best_k] - z_pre[0]) < spec.prewad_lr_veto_threshold:
                best_k = None

    # Batch 13 (`[B13-3]`): Lazy-guarded 3-Judge + B11 dual-over-single-writer high-conviction fallback.
    if (
        best_k is None
        and spec.j3_dual_over_single_min_wad is not None
        and spec.j3_dual_over_single_min_b11 is not None
        and spec.j3_dual_over_single_min_ez is not None
        and not (inc_c.in_wr1 and inc_c.in_fp4)
        and extra_judge_scores
        and extra_judge_scores.get("disc")
        and extra_judge_scores.get("rtr10")
        and arm_d_emrr_scorer is not None
    ):
        cand_ks = [
            k
            for k in range(1, limit)
            if union.arm_d[k].is_cbw_echo is False and (union.arm_d[k].in_wr1 and union.arm_d[k].in_fp4)
        ]
        if cand_ks:
            d_sigs_res = [arm_d_signals.get(c.smiles) or arm_d_signals.get(c.structure_key) for c in union.arm_d]
            dz = _zscore_finite(
                [
                    _lookup_extra_judge_net(extra_judge_scores["disc"], c, s)
                    for c, s in zip(union.arm_d, d_sigs_res, strict=True)
                ]
            )
            rz = _zscore_finite(
                [
                    _lookup_extra_judge_net(extra_judge_scores["rtr10"], c, s)
                    for c, s in zip(union.arm_d, d_sigs_res, strict=True)
                ]
            )
            ez_pass: list[tuple[int, float, float]] = []
            for k in cand_ks:
                min_ez = min(float(dz[k] - dz[0]), float(rz[k] - rz[0]))
                if min_ez <= spec.j3_dual_over_single_min_ez:
                    continue
                row = within_arm_d_pair_features(
                    result, k, arm_d_signals, use_unified_fg2_mean=spec.use_unified_fg2_mean
                )
                sc = float(classifier.predict_score(row))
                if sc > spec.j3_dual_over_single_min_wad:
                    ez_pass.append((k, sc, min_ez))
            if ez_pass:
                z_pre = arm_d_emrr_scorer.score(result, arm_d_signals)
                if len(z_pre) == len(union.arm_d):
                    best_obj = -1e9
                    for k, sc, min_ez in ez_pass:
                        db11 = float(z_pre[k] - z_pre[0])
                        if db11 <= spec.j3_dual_over_single_min_b11:
                            continue
                        obj = sc + 0.25 * db11 + 0.20 * min_ez
                        if obj > best_obj:
                            best_obj = obj
                            best_k = k
                            swap_tag = "neon_arm_d_rerank_j3"

    # Batch 16 (`[B16-4]`): Post-B14 unanimous 3-judge single-over-single fallback (with per-query J3 cache reuse).
    if (
        best_k is None
        and spec.j3_single_over_single_enable
        and not (inc_c.in_wr1 and inc_c.in_fp4)
        and extra_judge_scores
        and extra_judge_scores.get("disc")
        and extra_judge_scores.get("rtr10")
        and arm_d_emrr_scorer is not None
        and arm_d_emrr_scorer.spec.j3_residual is not None
    ):
        ss_ks = [
            k
            for k in range(1, limit)
            if union.arm_d[k].is_cbw_echo is False and not (union.arm_d[k].in_wr1 and union.arm_d[k].in_fp4)
        ]
        if ss_ks:
            s_d_arr = np.asarray(result.s_d, dtype=np.float64)
            if len(s_d_arr) == len(union.arm_d) and bool(np.all(np.isfinite(s_d_arr))):
                sm_z, ord_z, j3_feat = arm_d_emrr_scorer.score_pair_with_j3(
                    result, arm_d_signals, s_d_override=s_d_arr, extra_judge_scores=extra_judge_scores
                )
                if j3_feat is not None:
                    comb_ord = arm_d_emrr_scorer.compute_comb_ord(s_d_arr, sm_z, ord_z, j3_feat)
                    jr = arm_d_emrr_scorer.spec.j3_residual
                    min_dc = float(jr.mode2_min_dcomb) if jr.mode2_min_dcomb is not None else 0.25
                    min_sc = float(jr.mode2_min_dsc_j3) if jr.mode2_min_dsc_j3 is not None else 0.15
                    min_wf = float(jr.mode2_min_dwf_min_ex) if jr.mode2_min_dwf_min_ex is not None else 0.05
                    best_dc = min_dc
                    for k in ss_ks:
                        dc = float(comb_ord[k] - comb_ord[0])
                        if (
                            dc > best_dc
                            and float(j3_feat["sc_j3"][k] - j3_feat["sc_j3"][0]) > min_sc
                            and float(j3_feat["wf_min_ex"][k] - j3_feat["wf_min_ex"][0]) > min_wf
                        ):
                            best_dc = dc
                            best_k = k
                            swap_tag = "neon_arm_d_rerank_b16_ss"
                if best_k is None and _arm_d_j3_cache is not None:
                    _arm_d_j3_cache["key"] = (union.connectivity_keys[n_r:], tuple(float(v) for v in s_d_arr))
                    _arm_d_j3_cache["val"] = (sm_z, ord_z, j3_feat)

    if best_k is None:
        return result

    k = best_k
    arm_d = union.arm_d
    cand_k = arm_d[k]
    dk_key = union.connectivity_keys[n_r + k]
    dk_prob = result.union_probabilities[n_r + k]

    new_arm_d = (cand_k, *arm_d[:k], *arm_d[k + 1 :])
    new_u_cands = (*union.arm_r, *new_arm_d)
    new_u_keys = (
        *union.connectivity_keys[:n_r],
        dk_key,
        *union.connectivity_keys[n_r : n_r + k],
        *union.connectivity_keys[n_r + k + 1 :],
    )
    new_u_mask = (
        *union.arm_d_mask[:n_r],
        union.arm_d_mask[n_r + k],
        *union.arm_d_mask[n_r : n_r + k],
        *union.arm_d_mask[n_r + k + 1 :],
    )
    new_u_probs = (
        *result.union_probabilities[:n_r],
        dk_prob,
        *result.union_probabilities[n_r : n_r + k],
        *result.union_probabilities[n_r + k + 1 :],
    )
    s_d = np.asarray(result.s_d, dtype=np.float64)
    new_s_d = np.concatenate(([s_d[k]], s_d[:k], s_d[k + 1 :])) if len(s_d) == len(arm_d) else s_d

    new_union = union.model_copy(
        update={
            "arm_d": new_arm_d,
            "candidates": new_u_cands,
            "connectivity_keys": new_u_keys,
            "arm_d_mask": new_u_mask,
        }
    )

    # Update ranked_* consistently if old d1 was placed in ranked_keys.
    rk_keys = list(result.ranked_keys)
    rk_cands = list(result.ranked_candidates)
    rk_flags = list(result.ranked_is_arm_d)
    rk_probs = list(result.ranked_probabilities)
    if d1_old_key in rk_keys:
        max_len = len(rk_keys)
        if dk_key in rk_keys:
            old_idx = rk_keys.index(dk_key)
            rk_keys.pop(old_idx)
            rk_cands.pop(old_idx)
            rk_flags.pop(old_idx)
            rk_probs.pop(old_idx)
        p0 = rk_keys.index(d1_old_key)
        rk_keys.insert(p0, dk_key)
        rk_cands.insert(p0, cand_k)
        rk_flags.insert(p0, True)
        rk_probs.insert(p0, dk_prob)
        rk_keys = rk_keys[:max_len]
        rk_cands = rk_cands[:max_len]
        rk_flags = rk_flags[:max_len]
        rk_probs = rk_probs[:max_len]

    # Recompute falsification deltas cleanly for the new arm_d[0] = cand_k.
    dk_sig = arm_d_signals.get(cand_k.smiles) or arm_d_signals.get(cand_k.structure_key)
    prelim = result.model_copy(
        update={
            "union": new_union,
            "union_probabilities": new_u_probs,
            "s_d": new_s_d,
        }
    )
    d_fg = _effective_d1_fg(prelim, dk_sig, use_unified_fg2_mean=spec.use_unified_fg2_mean)
    d_rte = _effective_d1_rte(prelim, dk_sig)
    d_dec = _finite(cand_k.decoder_score) - _finite(cand_k.decoder_formula_score)
    r_max_fg = _max_arm_r_signal(prelim, signals, "fragment_explanation")
    r_max_rte = _max_arm_r_signal(prelim, signals, "tower_score")
    r_max_dec = _max_arm_r_signal(prelim, signals, "dec_net")
    delta_fg = d_fg - r_max_fg if (math.isfinite(d_fg) and math.isfinite(r_max_fg)) else math.nan
    delta_rte = d_rte - r_max_rte if (math.isfinite(d_rte) and math.isfinite(r_max_rte)) else math.nan
    delta_dec = d_dec - r_max_dec if (math.isfinite(d_dec) and math.isfinite(r_max_dec)) else math.nan
    passed = bool(
        result.max_lib < DEFAULT_TIER0_MAX_LIB_THRESHOLD
        and math.isfinite(delta_fg)
        and delta_fg > DEFAULT_FALSIFY_DELTA_FG
        and math.isfinite(delta_rte)
        and delta_rte > DEFAULT_FALSIFY_DELTA_RTE
        and math.isfinite(delta_dec)
        and delta_dec > DEFAULT_FALSIFY_DELTA_DEC_NET
    )
    new_falsification = FalsificationVerdict(
        passed=passed,
        delta_fg=delta_fg,
        delta_rte=delta_rte,
        delta_dec_net=delta_dec,
        is_cbw_echo=False,
        max_lib=result.max_lib,
        reason=f"passed:{swap_tag}" if passed else f"failed:{swap_tag}",
    )
    new_flags_t = tuple(rk_flags)
    update: dict[str, Any] = {
        "ranked_candidates": tuple(rk_cands),
        "ranked_keys": tuple(rk_keys),
        "ranked_is_arm_d": new_flags_t,
        "ranked_probabilities": tuple(rk_probs),
        "falsification": new_falsification,
        "arm_d_in_top5": sum(new_flags_t[:5]),
        "arm_d_in_top20": sum(new_flags_t[:20]),
        "arm_d_in_top25": sum(new_flags_t[:25]),
        "tier_reason": f"{result.tier_reason},{swap_tag}",
    }
    if (
        spec.sync_tier_on_swap
        and result.tier != 0
        and result.max_lib < DEFAULT_TIER0_MAX_LIB_THRESHOLD
        and result.g_v5 < DEFAULT_TIER0_GV5_THRESHOLD
    ):
        update["tier"] = 2 if passed else 1
    return prelim.model_copy(update=update)


def _protected_challenger_neon(
    result: WideV6ArbitratorResult,
    *,
    delta_fg: float,
) -> WideV6ArbitratorResult:
    """Admit one independently written challenger into rank 2 or 3 under Tier-0 catalog lock."""
    gate = result.falsification
    union = result.union
    if (
        not union.arm_d
        or not result.ranked_keys
        or any(result.ranked_is_arm_d)
        or gate.is_cbw_echo
        or not math.isfinite(delta_fg)
        or delta_fg <= 0.0
    ):
        return result
    candidate = union.arm_d[0]
    offset = len(union.arm_r)
    key = union.connectivity_keys[offset]
    if candidate.is_cbw_echo or not (candidate.in_wr1 or candidate.in_fp4) or key in result.ranked_keys:
        return result
    index = 1
    if delta_fg <= DEFAULT_FALSIFY_DELTA_FG:
        if not (candidate.in_wr1 and candidate.in_fp4) or len(result.ranked_keys) < 2:
            return result
        index = 2
    probability = result.union_probabilities[offset]
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        return result

    def insert(values: tuple[Any, ...], value: Any) -> tuple[Any, ...]:
        return (*values[:index], value, *values[index:24])

    return result.model_copy(
        update={
            "ranked_candidates": insert(result.ranked_candidates, candidate),
            "ranked_keys": insert(result.ranked_keys, key),
            "ranked_probabilities": insert(result.ranked_probabilities, probability),
            "ranked_is_arm_d": insert(result.ranked_is_arm_d, True),
            "arm_d_in_top5": 1,
            "arm_d_in_top20": 1,
            "arm_d_in_top25": 1,
            "tier_reason": f"{result.tier_reason},neon_challenger",
        }
    )


def neon_duel_features(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    d1_signals: NeonArmDSignals | None = None,
    *,
    use_unified_fg2_mean: bool = True,
) -> np.ndarray:
    """Compute the 20-column `DUEL_COLUMNS` vector with clean unified `fg2_mean` and fixed RTE."""
    delta_fg, delta_rte, _ = compute_clean_deltas(
        result, signals, d1_signals, use_unified_fg2_mean=use_unified_fg2_mean
    )
    clean_res = result.model_copy(
        update={"falsification": result.falsification.model_copy(update={"delta_fg": delta_fg, "delta_rte": delta_rte})}
    )
    return np.asarray(duel_features(clean_res), dtype=np.float64)


def apply_neon_head(
    result: WideV6ArbitratorResult,
    selector_smiles: Sequence[str],
    config: NeonHeadConfig,
    *,
    signals: Mapping[str, RetrievalSignals] | None = None,
    d1_signals: NeonArmDSignals | None = None,
    duel_weights: tuple[float, ...] = SERVING_DUEL,
    tier1_duel_classifier: PairClassifier | None = None,
    tier2_single_writer_ok: bool = False,
    tier1_duel_vetoed: bool = False,
    tier1_head_vetoed: bool = False,
) -> WideV6ArbitratorResult:
    """Apply surgical Astra head rules (Tier-2 guard + `[B2-5]`/`[B4-4]` Tier-1 safety vetoes)."""
    gate = result.falsification
    if config.use_unified_fg2_mean_in_head and signals is not None and result.union.arm_d:
        delta_fg, delta_rte, _ = compute_clean_deltas(result, signals, d1_signals, use_unified_fg2_mean=True)
    else:
        delta_fg = _finite(gate.delta_fg)
        delta_rte = _finite(gate.delta_rte)

    if result.tier == 0:
        if config.prune_dead_emrr_head_rules:
            return result
        return _protected_challenger_neon(result, delta_fg=delta_fg)

    if (
        not result.max_lib < DEFAULT_TIER0_MAX_LIB_THRESHOLD
        or not result.g_v5 < DEFAULT_TIER0_GV5_THRESHOLD
        or gate.is_cbw_echo
        or not result.union.arm_d
        or not result.union.arm_r
    ):
        return result

    keys = result.ranked_keys
    flags = result.ranked_is_arm_d
    positions = [i for i, is_d in enumerate(flags[:25]) if is_d]
    if not positions or len(set(keys)) != len(keys):
        return result
    first = positions[0]
    d_start = len(result.union.arm_r)
    if keys[first] != result.union.connectivity_keys[d_start]:
        return result
    if not all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in result.ranked_probabilities):
        return result

    leader = result.ranked_candidates[first]
    if leader.is_cbw_echo or leader.in_wr1 is None or leader.in_fp4 is None:
        return result
    direct = bool(leader.in_wr1 or leader.in_fp4)
    both = bool(leader.in_wr1 and leader.in_fp4)
    if leader.in_wr1 and not leader.in_fp4 and (leader.cbw_max_tan is None or not math.isfinite(leader.cbw_max_tan)):
        return result

    if result.tier == 2:
        if not gate.passed or not direct:
            return result
        if config.tier2_require_both_writers and not both and not tier2_single_writer_ok:
            # Guard single-writer Tier-2 against false promotions (e.g., o-new-held wr1_only loss);
            # keep `d1` at rank 2 (behind R1) unless 2-classifier vote approves rank 1!
            target = 1 if first > 1 else first
            promote_next = False
            next_target = 1
        else:
            target = 0
            promote_next = both
            next_target = 1
    else:
        # Tier 1: only promote to rank 2 here; rank-1 decisions route through NeonVote 2-classifier!
        if first < 5 or not math.isfinite(delta_fg) or delta_fg <= 0.0:
            return result
        probs = result.ranked_probabilities
        second_gain, _ = compute_three_action_gains(probs, first + 1, probs[first])
        if delta_fg <= DEFAULT_FALSIFY_DELTA_FG and not (direct and second_gain > 0.0):
            return result
        target = 1
        if (not config.prune_tier1_cross_rule and not direct and delta_fg > 0.10) or (
            not config.prune_tier1_prob_rule and direct and (both or delta_fg > 0.01) and probs[first] > 0.40 * probs[0]
        ):
            target = 0
        if target == 1 and direct and math.isfinite(delta_fg) and math.isfinite(delta_rte):
            if tier1_duel_classifier is not None and signals is not None:
                duel_vec = neon_duel_features(result, signals, d1_signals, use_unified_fg2_mean=True)
                if tier1_duel_classifier.accepts(duel_vec, threshold=config.tier1_duel_threshold):
                    target = 0
            elif not config.prune_tier1_duel_rule and not tier1_duel_vetoed and writer_wins(result, duel_weights):
                target = 0
        if target == 0 and tier1_head_vetoed:
            target = 1
        selector_leader = selector_smiles[0] if selector_smiles else None
        if (
            target == 0
            and selector_leader == result.ranked_candidates[0].smiles
            and PoolGroupName.PUBCHEM in result.ranked_candidates[0].groups
            and not (delta_rte > 0.0)
            and probs[first] < probs[0]
        ):
            target = 1
        promote_next = (not config.prune_dead_emrr_head_rules) and both and delta_fg > DEFAULT_FALSIFY_DELTA_FG
        next_target = 2

    order = list(range(len(keys)))
    order.insert(target, order.pop(first))
    if promote_next and len(positions) > 1:
        second = positions[1]
        if (
            second > next_target
            and keys[second] == result.union.connectivity_keys[d_start + 1]
            and not result.ranked_candidates[second].is_cbw_echo
        ):
            order.insert(next_target, order.pop(second))
    if order == list(range(len(keys))):
        return result

    new_flags = tuple(flags[i] for i in order)
    return result.model_copy(
        update={
            "ranked_candidates": tuple(result.ranked_candidates[i] for i in order),
            "ranked_keys": tuple(keys[i] for i in order),
            "ranked_is_arm_d": new_flags,
            "ranked_probabilities": tuple(result.ranked_probabilities[i] for i in order),
            "arm_d_in_top5": sum(new_flags[:5]),
            "arm_d_in_top20": sum(new_flags[:20]),
            "arm_d_in_top25": sum(new_flags[:25]),
            "tier_reason": f"{result.tier_reason},neon_head",
        }
    )


def neon_vote_eligible(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    config: NeonVoteConfig,
    *,
    d1_signals: NeonArmDSignals | None = None,
    g_cal: float | None = None,
) -> tuple[bool, float]:
    """Check whether `result` is eligible for `NeonVote` and return `(eligible, threshold)`."""
    union = result.union
    if not union.arm_r or not union.arm_d or not result.ranked_keys:
        return False, 1.0
    if result.ranked_keys[0] != union.connectivity_keys[0]:
        return False, 1.0
    d = union.arm_d[0]
    if d.is_cbw_echo is not False or result.falsification.is_cbw_echo:
        return False, 1.0
    if not all(c.smiles in signals for c in union.arm_r):
        return False, 1.0
    r0_sig = signals[union.arm_r[0].smiles]
    if r0_sig.position <= 0:
        return False, 1.0

    r0_lib = _finite(r0_sig.library_score)
    false_lib_unlocked = bool(
        config.false_lib_gate_unlock_threshold is not None
        and g_cal is not None
        and math.isfinite(g_cal)
        and g_cal < config.false_lib_gate_unlock_threshold
    )
    max_lib_allowed = config.max_r1_library_tier0 if result.tier == 0 else config.max_r1_library_other
    if not false_lib_unlocked and math.isfinite(r0_lib) and r0_lib >= max_lib_allowed:
        return False, 1.0

    # Tier-0 orthogonal non-contradiction guard (`[B1-5]`).
    _, delta_rte, delta_dec = compute_clean_deltas(
        result, signals, d1_signals, use_unified_fg2_mean=config.use_unified_fg2_mean
    )
    if result.tier == 0 and config.tier0_require_orth_guard:
        if math.isfinite(delta_rte) and delta_rte < config.tier0_min_delta_rte:
            return False, 1.0
        if math.isfinite(delta_dec) and delta_dec < config.tier0_min_delta_dec_net:
            return False, 1.0

    dual = bool(d.in_wr1 and d.in_fp4)
    direct = bool(d.in_wr1 or d.in_fp4)
    is_wr1_only = bool(d.in_wr1 and not d.in_fp4)
    is_fp4_only = bool(d.in_fp4 and not d.in_wr1)
    is_cross = _is_cross_flag(d1_signals, d)

    def _apply_false_lib_thr(base_thr: float) -> float:
        if (
            false_lib_unlocked
            and config.false_lib_threshold is not None
            and not is_fp4_only
            and math.isfinite(r0_lib)
            and r0_lib >= config.false_lib_min_r1_library
        ):
            return min(base_thr, config.false_lib_threshold)
        return base_thr

    if dual:
        if result.tier == 0:
            return True, _apply_false_lib_thr(config.tier0_threshold)
        if result.tier == 1:
            # If d1 already earned rank 2 via Tier-1 fragment screen, allow tier1_rank2_direct_threshold if set.
            if (
                config.tier1_rank2_direct_threshold is not None
                and len(result.ranked_keys) >= 2
                and result.ranked_keys[1] == union.connectivity_keys[len(union.arm_r)]
            ):
                return True, _apply_false_lib_thr(config.tier1_rank2_direct_threshold)
            return True, _apply_false_lib_thr(config.tier1_threshold)
        return True, _apply_false_lib_thr(config.tier2_threshold)

    # Non-dual candidates: single-writer in Tier 1/2 (if routed) or fixed-RTE expansion (`[B1-5]`, `[B7-2]`).
    if direct and not is_cross:
        if (
            result.tier == 1
            and config.tier1_rank2_direct_threshold is not None
            and len(result.ranked_keys) >= 2
            and result.ranked_keys[1] == union.connectivity_keys[len(union.arm_r)]
        ):
            return True, _apply_false_lib_thr(config.tier1_rank2_direct_threshold)
        if result.tier == 2 and result.falsification.passed and config.tier2_single_writer_threshold is not None:
            return True, _apply_false_lib_thr(config.tier2_single_writer_threshold)
        if config.allow_single_writer and (
            false_lib_unlocked or not (math.isfinite(r0_lib) and r0_lib >= config.max_r1_library_non_dual)
        ):
            if is_wr1_only and config.wr1_only_threshold is not None:
                sw_thr = config.wr1_only_threshold
            elif is_fp4_only and config.fp4_only_threshold is not None:
                sw_thr = config.fp4_only_threshold
            else:
                sw_thr = config.single_writer_threshold
            return True, _apply_false_lib_thr(sw_thr)
        return False, 1.0

    if (
        is_cross
        and config.allow_crossover
        and (false_lib_unlocked or not (math.isfinite(r0_lib) and r0_lib >= config.max_r1_library_non_dual))
    ):
        return True, _apply_false_lib_thr(config.crossover_threshold)

    return False, 1.0


def arm_r_sel_features(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    r1_cand: PooledCandidate,
    sel1_cand: PooledCandidate,
    *,
    columns: tuple[str, ...] = ARM_R_SEL1_COLUMNS,
) -> np.ndarray:
    """Build strictly doc-free 18f (`[B3-3]`) or 27f (`[B5]`, ZERO `fg2_spread`) `R1 vs SelR1` vector."""
    if columns not in (ARM_R_SEL1_COLUMNS, ARM_R_SEL1_B5_COLUMNS):
        raise ValueError(f"Unsupported arm_r_sel_features schema of length {len(columns)}")
    ra = signals[r1_cand.smiles]
    rb = signals[sel1_cand.smiles]
    n_r = len(result.union.arm_r)
    r_keys = result.union.connectivity_keys[:n_r]
    sr_arr = np.asarray(result.s_r, dtype=np.float64)

    def _sr_of(cand: PooledCandidate, sig: RetrievalSignals) -> float:
        if len(sr_arr) == n_r and cand.structure_key in r_keys:
            val = float(sr_arr[r_keys.index(cand.structure_key)])
            if math.isfinite(val):
                return val
        return _finite(getattr(sig, "s_r", math.nan))

    sr_a = _sr_of(r1_cand, ra)
    sr_b = _sr_of(sel1_cand, rb)
    lib_a_raw = _finite(ra.library_score)
    lib_b_raw = _finite(rb.library_score)
    lib_a = lib_a_raw if math.isfinite(lib_a_raw) else 0.0
    lib_b = lib_b_raw if math.isfinite(lib_b_raw) else 0.0

    fg_a = _finite(ra.fragment_explanation)
    fg_b = _finite(rb.fragment_explanation)
    fg_idf_a = _finite(getattr(ra, "fg_idf_cosine", math.nan))
    fg_idf_b = _finite(getattr(rb, "fg_idf_cosine", math.nan))

    rte_a_raw = _finite(ra.tower_score)
    rte_b_raw = _finite(rb.tower_score)
    rte_a = float(np.clip(rte_a_raw, -1.0, 1.2)) if math.isfinite(rte_a_raw) else math.nan
    rte_b = float(np.clip(rte_b_raw, -1.0, 1.2)) if math.isfinite(rte_b_raw) else math.nan

    vals = [
        sr_b - sr_a,
        sr_a,
        lib_a,
        lib_b,
        lib_b - lib_a,
        fg_a,
        fg_b - fg_a,
        fg_idf_b - fg_idf_a,
        rte_a,
        rte_b - rte_a,
        _finite(rb.fingerprint_separation_score) - _finite(ra.fingerprint_separation_score),
        _finite(rb.dec_net) - _finite(ra.dec_net),
        _finite(getattr(rb, "rtr_d2z_z", math.nan)) - _finite(getattr(ra, "rtr_d2z_z", math.nan)),
        _finite(getattr(rb, "spec_sel_z", math.nan)) - _finite(getattr(ra, "spec_sel_z", math.nan)),
        _finite(getattr(rb, "pr_z", math.nan)) - _finite(getattr(ra, "pr_z", math.nan)),
        _finite(ra.is_database),
        _finite(ra.is_pubchem),
        _finite(result.g_v5),
    ]
    if columns == ARM_R_SEL1_B5_COLUMNS:

        def _ex(sig: RetrievalSignals, col: str) -> float:
            return sig.extra_value(col) if isinstance(sig, NeonRetrievalSignals) else math.nan

        tan_a = _ex(ra, "tan_to_spec_leader")
        tan_b = _ex(rb, "tan_to_spec_leader")
        d_tan = (tan_b - tan_a) if (math.isfinite(tan_a) and math.isfinite(tan_b)) else 0.0
        vals.extend(
            [
                _finite(getattr(ra, "rtr_d2z_z", math.nan)),
                _ex(ra, "analog_score"),
                _ex(ra, "j_net_per_heavy_z"),
                _ex(ra, "same_murcko_spec_lead"),
                d_tan,
                _ex(ra, "formula_explained"),
                _ex(ra, "formula_log_ways"),
                fg_idf_a,
                _ex(ra, "nbr_spec_weighted_tan"),
            ]
        )
    return np.nan_to_num(np.asarray(vals, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def apply_arm_r_sel_judge(
    result: WideV6ArbitratorResult,
    selector_smiles: Sequence[str],
    signals: Mapping[str, RetrievalSignals],
    spec: ArmRSelJudgeSpec,
    classifier: BinaryClassifier,
) -> WideV6ArbitratorResult:
    """Promote `SelR1` to rank 1 over `R1` under strict doc-free same-catalog + spectral guards (`[B3-3]`, `[B4-3]`)."""
    cands = result.ranked_candidates
    if not cands or not selector_smiles or result.ranked_is_arm_d[0] or not result.union.arm_r:
        return result
    if result.ranked_keys[0] != result.union.connectivity_keys[0]:
        return result

    r1 = cands[0]
    sel1_smi = selector_smiles[0]
    if r1.smiles == sel1_smi:
        return result
    depth = min(spec.max_sel1_rank, len(cands))
    sel_pos = next(
        (i for i in range(1, depth) if not result.ranked_is_arm_d[i] and cands[i].smiles == sel1_smi),
        None,
    )
    if sel_pos is None or r1.smiles not in signals or sel1_smi not in signals:
        return result

    sel1 = cands[sel_pos]
    ra, rb = signals[r1.smiles], signals[sel1_smi]
    same_db = _finite(ra.is_database) >= 0.5 and _finite(rb.is_database) >= 0.5
    same_pc = _finite(ra.is_pubchem) >= 0.5 and _finite(rb.is_pubchem) >= 0.5
    if not (same_db or same_pc):
        return result

    # Weak-incumbent & spectral non-contradiction guards.
    if spec.max_r1_library is not None:
        r1_lib = _finite(ra.library_score)
        if math.isfinite(r1_lib) and r1_lib >= spec.max_r1_library:
            return result
    r1_fg = _finite(ra.fragment_explanation)
    if not (math.isfinite(r1_fg) and r1_fg < spec.max_r1_fg):
        return result
    d_dec = _finite(rb.dec_net) - _finite(ra.dec_net)
    if not (math.isfinite(d_dec) and d_dec >= spec.min_delta_dec_net):
        return result
    d_fg = _finite(rb.fragment_explanation) - r1_fg
    if math.isfinite(d_fg) and d_fg < spec.min_delta_fg:
        return result
    d_rte = _finite(rb.tower_score) - _finite(ra.tower_score)
    if math.isfinite(d_rte) and d_rte < spec.min_delta_rte:
        return result

    row = arm_r_sel_features(result, signals, r1, sel1, columns=spec.model.columns)
    if not classifier.accepts(row, threshold=spec.threshold):
        return result

    order = [sel_pos, *(i for i in range(len(cands)) if i != sel_pos)]
    new_flags = tuple(result.ranked_is_arm_d[i] for i in order)
    return result.model_copy(
        update={
            "ranked_candidates": tuple(cands[i] for i in order),
            "ranked_keys": tuple(result.ranked_keys[i] for i in order),
            "ranked_is_arm_d": new_flags,
            "ranked_probabilities": tuple(result.ranked_probabilities[i] for i in order),
            "arm_d_in_top5": sum(new_flags[:5]),
            "arm_d_in_top20": sum(new_flags[:20]),
            "arm_d_in_top25": sum(new_flags[:25]),
            "tier_reason": f"{result.tier_reason},neon_arm_r_sel",
        }
    )


def _extract_arm_scores(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    arm_d_signals: Mapping[str, NeonArmDSignals] | None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Return `(s_c1, s_r, s_d)` from `result`, falling back to `NeonRetrievalSignals` / `NeonArmDSignals`."""
    n_r = len(result.union.arm_r)
    n_d = len(result.union.arm_d)

    s_c1 = np.asarray(result.s_c1, dtype=np.float64)
    if len(s_c1) != n_r or not np.isfinite(s_c1).any():
        alt = np.asarray(
            [_finite(getattr(signals.get(c.smiles), "s_c1", math.nan)) for c in result.union.arm_r],
            dtype=np.float64,
        )
        s_c1 = alt if (len(alt) == n_r and np.isfinite(alt).any()) else None

    s_r = np.asarray(result.s_r, dtype=np.float64)
    if len(s_r) != n_r or not np.isfinite(s_r).any():
        alt = np.asarray(
            [_finite(getattr(signals.get(c.smiles), "s_r", math.nan)) for c in result.union.arm_r],
            dtype=np.float64,
        )
        s_r = alt if (len(alt) == n_r and np.isfinite(alt).any()) else None

    s_d = np.asarray(result.s_d, dtype=np.float64)
    if len(s_d) != n_d or not np.isfinite(s_d).any():
        if arm_d_signals is not None:
            alt = np.asarray(
                [
                    _finite(
                        getattr(
                            arm_d_signals.get(c.smiles) or arm_d_signals.get(c.structure_key),
                            "arm_d_score",
                            math.nan,
                        )
                    )
                    for c in result.union.arm_d
                ],
                dtype=np.float64,
            )
            s_d = alt if (len(alt) == n_d and np.isfinite(alt).any()) else None
        else:
            s_d = None
    return s_c1, s_r, s_d


def _arm_r_regime(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
) -> Literal["db", "pc", "other"]:
    """Classify Arm-R leader catalog regime (`db`, `pc`, or `other`), matching `CalibratedPiD.resolve_temps`."""
    if not result.union.arm_r:
        return "other"
    s0 = signals.get(result.union.arm_r[0].smiles)
    if s0 is not None and _finite(s0.is_database) >= 0.5:
        return "db"
    if s0 is not None and _finite(s0.is_pubchem) >= 0.5:
        return "pc"
    return "other"


def _resolve_candidate_smiles(
    cand: PooledCandidate | None,
    *,
    is_arm_r: bool,
    signals: Mapping[str, RetrievalSignals],
    arm_d_signals: Mapping[str, NeonArmDSignals] | None,
) -> str:
    if cand is None:
        return ""
    if is_arm_r:
        sig = signals.get(cand.smiles)
        if isinstance(sig, NeonRetrievalSignals) and sig.smiles:
            return sig.smiles
    elif arm_d_signals is not None:
        dsig = arm_d_signals.get(cand.smiles) or arm_d_signals.get(cand.structure_key)
        if dsig is not None and dsig.smiles:
            return dsig.smiles
    return cand.smiles


def extract_arm_r_consensus_features(
    r_smis: Sequence[str],
    r_scores: Sequence[float] | np.ndarray,
    d_smis: Sequence[str],
    d_scores: Sequence[float] | np.ndarray,
    d_echo_mask: Sequence[bool] | np.ndarray,
    *,
    fps_cache: dict[str, Any] | None = None,
    top_d_k: int = 15,
    tau_r_w: float = 0.55,
    tau_d_w: float = 0.80,
) -> np.ndarray:
    """Build catalog-blind 5-column Arm-R cross-arm formula & Morgan2 consensus matrix (`ARM_R_CONSENSUS_5_COLUMNS`)."""
    n_r = len(r_smis)
    out = np.zeros((n_r, len(ARM_R_CONSENSUS_5_COLUMNS)), dtype=np.float64)
    if n_r == 0:
        return out

    def _get_fp_and_form(smi: str) -> tuple[Any, str]:
        if not smi:
            return None, ""
        fp, fm = morgan2_fp_and_formula(smi)
        if fps_cache is not None and smi not in fps_cache:
            fps_cache[smi] = fp
        return fp, fm

    p_r = softmax_over_tau(np.asarray(r_scores, dtype=np.float64), tau_r_w)
    r_fp_fm = [_get_fp_and_form(s) for s in r_smis]
    r_fps = [pair[0] for pair in r_fp_fm]
    r_forms = [pair[1] for pair in r_fp_fm]

    n_d = len(d_smis)
    d_scores_arr = np.asarray(d_scores, dtype=np.float64)
    d_echo_arr = np.asarray(d_echo_mask, dtype=bool)
    d_fp_list: list[Any] = []
    d_wt_list: list[float] = []
    d_forms_all: list[str] = []
    d_wts_all: list[float] = []
    if n_d > 0 and len(d_scores_arr) == n_d:
        p_d = softmax_over_tau(d_scores_arr, tau_d_w)
        if len(d_echo_arr) == n_d:
            p_d = np.where(d_echo_arr, 0.0, p_d)
        pd_sum = float(p_d.sum())
        if pd_sum > 1e-12:
            p_d = p_d / pd_sum
        lim = min(top_d_k, n_d)
        for j in range(lim):
            if len(d_echo_arr) == n_d and bool(d_echo_arr[j]):
                continue
            fp_d, fm_d = _get_fp_and_form(d_smis[j])
            w_j = float(p_d[j])
            d_forms_all.append(fm_d)
            d_wts_all.append(w_j)
            if fp_d is not None:
                d_fp_list.append(fp_d)
                d_wt_list.append(w_j)

    d_wt_arr = np.asarray(d_wt_list, dtype=np.float64)
    d_wt_norm = d_wt_arr / max(float(d_wt_arr.sum()), 1e-12) if len(d_wt_arr) > 0 else d_wt_arr

    d_form_mass: dict[str, float] = {}
    for fm, w in zip(d_forms_all, d_wts_all, strict=True):
        if fm:
            d_form_mass[fm] = d_form_mass.get(fm, 0.0) + w
    d1_form = d_forms_all[0] if d_forms_all else ""

    valid_r_idx = [idx for idx, fp in enumerate(r_fps) if fp is not None]
    valid_r_fps = [r_fps[idx] for idx in valid_r_idx]
    valid_r_wts = np.asarray([float(p_r[idx]) for idx in valid_r_idx], dtype=np.float64)
    r_tot_w = float(valid_r_wts.sum())

    for j in range(n_r):
        f_r = r_forms[j]
        if f_r and d_forms_all:
            out[j, 0] = d_form_mass.get(f_r, 0.0)
            out[j, 1] = 1.0 if f_r == d1_form else 0.0

        fp_r = r_fps[j]
        if fp_r is not None:
            if d_fp_list:
                sims_d = np.asarray(DataStructs.BulkTanimotoSimilarity(fp_r, d_fp_list), dtype=np.float64)
                out[j, 2] = float(sims_d @ d_wt_norm)
                out[j, 3] = float(sims_d[0])
            if len(valid_r_fps) > 1:
                denom_r = r_tot_w - float(p_r[j])
                if denom_r > 1e-12:
                    sims_r = np.asarray(DataStructs.BulkTanimotoSimilarity(fp_r, valid_r_fps), dtype=np.float64)
                    num_r = float(sims_r @ valid_r_wts) - float(p_r[j])
                    out[j, 4] = max(0.0, num_r / denom_r)
    return out


def score_arm_r_consensus(features: np.ndarray, spec: ArmRConsensusSpec) -> np.ndarray:
    """Compute per-query demeaned linear consensus score deltas (`tau_base * ((X_ctr / scale) @ beta)`)."""
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(ARM_R_CONSENSUS_5_COLUMNS):
        raise ValueError(f"Expected (n_r, {len(ARM_R_CONSENSUS_5_COLUMNS)}) array, got {arr.shape}")
    if arr.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    x_ctr = arr - arr.mean(axis=0, keepdims=True)
    scale = np.asarray(spec.model.scale, dtype=np.float64)
    beta = np.asarray(spec.model.coefficients, dtype=np.float64)
    return float(spec.tau_base) * ((x_ctr / scale) @ beta)


def arm_r_cons_features(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    *,
    arm_d_signals: Mapping[str, NeonArmDSignals] | None = None,
    spec: NeonFusionSpec | None = None,
) -> np.ndarray:
    """Return 5-column Arm-R consensus feature vector for `union.arm_r[0]` (live parity verification helper)."""
    union = result.union
    if not union.arm_r or not union.arm_d:
        return np.full(len(ARM_R_CONSENSUS_5_COLUMNS), math.nan, dtype=np.float64)
    _, s_r, s_d = _extract_arm_scores(result, signals, arm_d_signals)
    if s_r is None or s_d is None:
        return np.full(len(ARM_R_CONSENSUS_5_COLUMNS), math.nan, dtype=np.float64)
    r_smis = [
        _resolve_candidate_smiles(c, is_arm_r=True, signals=signals, arm_d_signals=arm_d_signals) for c in union.arm_r
    ]
    d_smis = [
        _resolve_candidate_smiles(c, is_arm_r=False, signals=signals, arm_d_signals=arm_d_signals) for c in union.arm_d
    ]
    d_echo = np.asarray([bool(c.is_cbw_echo) for c in union.arm_d], dtype=bool)
    cons_spec = spec.arm_r_consensus if spec is not None else None
    mat = extract_arm_r_consensus_features(
        r_smis,
        s_r,
        d_smis,
        s_d,
        d_echo,
        top_d_k=cons_spec.top_d_k if cons_spec is not None else 15,
        tau_r_w=cons_spec.tau_r_w if cons_spec is not None else 0.55,
        tau_d_w=cons_spec.tau_d_w if cons_spec is not None else 0.80,
    )
    return mat[0].copy()


def _z_finite_slot(arr: np.ndarray) -> np.ndarray:
    """Within-query z-score preserving NaN on non-finite entries (0.0 if <2 finite or zero variance)."""
    fin = np.isfinite(arr)
    out = np.full(len(arr), math.nan, dtype=np.float64)
    if int(fin.sum()) < 2:
        out[fin] = 0.0
        return out
    mu = float(arr[fin].mean())
    sd = float(arr[fin].std())
    out[fin] = (arr[fin] - mu) / sd if sd > 1e-9 else 0.0
    return out


def _resolve_r_fg_idf_cosine(cand: PooledCandidate | None, signals: Mapping[str, RetrievalSignals]) -> float:
    if cand is None:
        return math.nan
    sig = signals.get(cand.smiles)
    if sig is None:
        return math.nan
    return _finite(getattr(sig, "fg_idf_cosine", math.nan))


def _cached_vote_row(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    d1_sig: NeonArmDSignals | None,
    *,
    columns: tuple[str, ...],
    use_unified_fg2_mean: bool,
    cache: dict[tuple[Any, ...], np.ndarray] | None,
    prefetch_pid_77: bool = False,
) -> np.ndarray:
    """Per-query deduplicated `neon_vote_features` with 65f-from-77f prefix reuse (`[B12-1]`)."""
    if cache is None:
        return neon_vote_features(result, signals, d1_sig, columns=columns, use_unified_fg2_mean=use_unified_fg2_mean)
    g_key = None if math.isnan(float(result.g_v5)) else float(result.g_v5)
    pi_key = None if math.isnan(float(result.pi_d)) else float(result.pi_d)
    lib_key = None if math.isnan(float(result.max_lib)) else float(result.max_lib)
    state_key = (
        id(result.union),
        id(result.union_probabilities),
        g_key,
        pi_key,
        lib_key,
        id(result.s_c1),
        id(result.s_r),
        id(result.s_d),
        id(d1_sig),
        bool(use_unified_fg2_mean),
    )
    hit = cache.get((state_key, columns))
    if hit is not None:
        return hit
    if columns == NEON_B5_VOTE_COLUMNS:
        hit77 = cache.get((state_key, NEON_B5_PID_COLUMNS))
        if hit77 is not None:
            out = hit77[: len(NEON_B5_VOTE_COLUMNS)]
            cache[(state_key, columns)] = out
            return out
        if prefetch_pid_77:
            row77 = neon_vote_features(
                result, signals, d1_sig, columns=NEON_B5_PID_COLUMNS, use_unified_fg2_mean=use_unified_fg2_mean
            )
            cache[(state_key, NEON_B5_PID_COLUMNS)] = row77
            out = row77[: len(NEON_B5_VOTE_COLUMNS)]
            cache[(state_key, columns)] = out
            return out
    row = neon_vote_features(result, signals, d1_sig, columns=columns, use_unified_fg2_mean=use_unified_fg2_mean)
    cache[(state_key, columns)] = row
    return row


def extract_slot_calib_features(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    arm_d_signals: Mapping[str, NeonArmDSignals] | None,
    ordered_r_bk: Sequence[str],
    non_echo_d: Sequence[str],
    locked: Sequence[str],
    *,
    r_keys: Sequence[str],
    d_keys: Sequence[str],
    cur_d_keys: Sequence[str],
    s_r: np.ndarray | None,
    cur_s_d: np.ndarray | None,
    cand_by_key: Mapping[str, PooledCandidate],
    columns: tuple[str, ...] = SLOT_CALIB_16_COLUMNS,
    d_feat_dict: Mapping[str, np.ndarray] | None = None,
    fps_cache: dict[str, Any] | None = None,
    top_other_k: int = 15,
    tau_r_w: float = 0.55,
    tau_d_w: float = 0.80,
    tau_r_spec: float = 0.80,
) -> tuple[list[tuple[str, bool, int]], np.ndarray]:
    """Build catalog-blind, zero-`tan_to_r1` feature matrix over non-locked `U_rem = (R\\lock) U (D_ne\\lock)`."""
    n_r = len(ordered_r_bk)
    n_d = len(non_echo_d)
    lset = set(locked)
    rem_items: list[tuple[str, bool, int, int]] = []
    for j, k in enumerate(ordered_r_bk):
        if k not in lset:
            rem_items.append((k, False, j, j))
    for j, k in enumerate(non_echo_d):
        if k not in lset:
            rem_items.append((k, True, j, n_r + j))
    if not rem_items:
        return [], np.empty((0, len(columns)), dtype=np.float64)

    lock0 = locked[0] if locked else ""
    r_pos_u = {k: idx for idx, k in enumerate(r_keys)}
    orig_d_pos = {k: idx for idx, k in enumerate(d_keys)}
    cur_d_pos = {k: idx for idx, k in enumerate(cur_d_keys)}

    r_smis = [
        _resolve_candidate_smiles(cand_by_key.get(k), is_arm_r=True, signals=signals, arm_d_signals=arm_d_signals)
        for k in ordered_r_bk
    ]
    d_smis = [
        _resolve_candidate_smiles(cand_by_key.get(k), is_arm_r=False, signals=signals, arm_d_signals=arm_d_signals)
        for k in non_echo_d
    ]
    s_r_ord = (
        np.asarray([float(s_r[r_pos_u[k]]) for k in ordered_r_bk], dtype=np.float64)
        if (s_r is not None and n_r > 0)
        else np.zeros(n_r, dtype=np.float64)
    )
    d_sd = (
        np.asarray([float(cur_s_d[cur_d_pos[k]]) for k in non_echo_d], dtype=np.float64)
        if (cur_s_d is not None and n_d > 0)
        else np.zeros(n_d, dtype=np.float64)
    )

    def _fp_and_form(smi: str) -> tuple[Any, str]:
        if not smi:
            return None, ""
        fp, fm = morgan2_fp_and_formula(smi)
        if fps_cache is not None and smi not in fps_cache:
            fps_cache[smi] = fp
        return fp, fm

    r_fp_fm = [_fp_and_form(s) for s in r_smis]
    d_fp_fm = [_fp_and_form(s) for s in d_smis]
    r_fps_obj = [p[0] for p in r_fp_fm]
    r_forms = [p[1] for p in r_fp_fm]
    d_fps_obj = [p[0] for p in d_fp_fm]
    d_forms = [p[1] for p in d_fp_fm]

    # Arm-R physical arrays
    r_fg = np.full(n_r, math.nan, dtype=np.float64)
    r_rte = np.full(n_r, math.nan, dtype=np.float64)
    r_fps = np.full(n_r, math.nan, dtype=np.float64)
    r_dec = np.full(n_r, math.nan, dtype=np.float64)
    r_fg_idf = np.full(n_r, math.nan, dtype=np.float64)
    r_rtr_z = np.full(n_r, math.nan, dtype=np.float64)
    for j, (k, smi) in enumerate(zip(ordered_r_bk, r_smis, strict=True)):
        cand = cand_by_key.get(k)
        s_obj = signals.get(cand.smiles) if cand is not None else None
        if s_obj is None and smi:
            s_obj = signals.get(smi)
        if s_obj is not None:
            r_fg[j] = _finite(s_obj.fragment_explanation)
            r_rte[j] = _finite(s_obj.tower_score)
            r_fps[j] = _finite(s_obj.fingerprint_separation_score)
            r_dec[j] = _finite(s_obj.dec_net)
            r_fg_idf[j] = _finite(getattr(s_obj, "fg_idf_cosine", math.nan))
            r_rtr_z[j] = _finite(getattr(s_obj, "rtr_d2z_z", math.nan))

    # Arm-D (non-echo) physical arrays + permutation-invariant lookup into `d_feat_dict`
    if d_feat_dict is None and len(result.union.arm_d) > 0:
        d_feat_dict = extract_arm_d_emrr_features(result, arm_d_signals, include_murcko=False)
    has_d_cache = d_feat_dict is not None and len(d_feat_dict.get("n_mod_best", ())) == len(result.union.arm_d)

    d_fg = np.full(n_d, math.nan, dtype=np.float64)
    d_rte = np.full(n_d, math.nan, dtype=np.float64)
    d_fps = np.full(n_d, math.nan, dtype=np.float64)
    d_dec = np.full(n_d, math.nan, dtype=np.float64)
    d_fg_idf = np.full(n_d, math.nan, dtype=np.float64)
    d_both = np.zeros(n_d, dtype=np.float64)
    d_n_mod_best = np.zeros(n_d, dtype=np.float64)
    d_self_cl70 = np.zeros(n_d, dtype=np.float64)
    d_self_max_bet = np.zeros(n_d, dtype=np.float64)
    for j, k in enumerate(non_echo_d):
        orig_j = orig_d_pos[k]
        cand = result.union.arm_d[orig_j]
        dsig = (arm_d_signals.get(cand.smiles) or arm_d_signals.get(cand.structure_key)) if arm_d_signals else None
        d_both[j] = 1.0 if (cand.in_wr1 and cand.in_fp4) else 0.0
        fg_v = _finite(dsig.fg2_mean) if dsig is not None else math.nan
        if not math.isfinite(fg_v):
            fg_v = _finite(cand.fragment_explanation)
        d_fg[j] = fg_v
        d_rte[j] = (
            _finite(dsig.rte_scaled)
            if dsig is not None
            else normalize_serving_rte(cand.tower_score, is_crossover=not (cand.in_wr1 or cand.in_fp4))
        )
        d_fps[j] = _finite(cand.fingerprint_separation_score)
        d_dec[j] = _finite(cand.decoder_score) - _finite(cand.decoder_formula_score)
        d_fg_idf[j] = dsig.extra_value("fg_idf_cosine") if dsig is not None else math.nan
        if has_d_cache and d_feat_dict is not None:
            d_n_mod_best[j] = float(d_feat_dict["n_mod_best"][orig_j])
            d_self_cl70[j] = float(d_feat_dict["d_cluster_size70_w_spec"][orig_j])
            d_self_max_bet[j] = float(d_feat_dict["d_cluster_max_tan_better_spec"][orig_j])

    # Within-Arm-R symmetric self-cluster & modality consensus
    r_fg_z, r_rte_z = _z_finite_slot(r_fg), _z_finite_slot(r_rte)
    r_fps_z, r_dec_z = _z_finite_slot(r_fps), _z_finite_slot(r_dec)
    r_rtr_zf = _z_finite_slot(r_rtr_z)
    if n_r > 0:
        r_st = np.vstack([r_fg_z, r_rte_z, r_rtr_zf, r_fps_z, r_dec_z])
        r_cnt = np.isfinite(r_st).sum(axis=0)
        r_spec_comp = _z_finite_slot(np.where(r_cnt > 0, np.nansum(r_st, axis=0) / np.maximum(r_cnt, 1), 0.0))
        r_spec_comp = np.where(np.isfinite(r_spec_comp), r_spec_comp, 0.0)
        r_n_mod_best = np.zeros(n_r, dtype=np.float64)
        for v in (r_fg_z, r_rte_z, r_rtr_zf, r_fps_z, r_dec_z):
            fin = np.isfinite(v)
            if fin.any():
                r_n_mod_best += np.where(fin & (v >= float(np.nanmax(v)) - 1e-9), 1.0, 0.0)
        w_r_spec = softmax_over_tau(r_spec_comp, tau_r_spec)
    else:
        r_spec_comp = np.empty(0, dtype=np.float64)
        r_n_mod_best = np.empty(0, dtype=np.float64)
        w_r_spec = np.empty(0, dtype=np.float64)

    r_self_cl70 = np.zeros(n_r, dtype=np.float64)
    r_self_max_bet = np.zeros(n_r, dtype=np.float64)
    tan_rr = np.zeros((n_r, n_r), dtype=np.float64)
    for j in range(n_r):
        if r_fps_obj[j] is not None:
            rest = [m for m in range(j + 1, n_r) if r_fps_obj[m] is not None]
            if rest:
                sims = DataStructs.BulkTanimotoSimilarity(r_fps_obj[j], [r_fps_obj[m] for m in rest])
                for m, sim in zip(rest, sims, strict=True):
                    tan_rr[j, m] = sim
                    tan_rr[m, j] = sim
    for j in range(n_r):
        if r_fps_obj[j] is not None:
            row_t = tan_rr[j]
            nbr70 = [m for m in range(n_r) if m != j and row_t[m] >= 0.70]
            r_self_cl70[j] = float(w_r_spec[j] + sum(w_r_spec[m] for m in nbr70))
            bet = [m for m in range(n_r) if m != j and float(r_spec_comp[m]) > float(r_spec_comp[j]) + 1e-9]
            if bet:
                r_self_max_bet[j] = float(np.max(row_t[bet]))

    # Cross-arm consensus STRICTLY EXCLUDING `lock0` (zero `tan_to_r1` guarantee!)
    p_r_soft = softmax_over_tau(s_r_ord, tau_r_w) if n_r > 0 else np.empty(0, dtype=np.float64)
    p_d_soft = softmax_over_tau(d_sd, tau_d_w) if n_d > 0 else np.empty(0, dtype=np.float64)
    lim_r = min(top_other_k, n_r)
    lim_d = min(top_other_k, n_d)

    r_other_idx = [m for m in range(lim_r) if ordered_r_bk[m] != lock0 and r_fps_obj[m] is not None]
    r_other_fps = [r_fps_obj[m] for m in r_other_idx]
    r_other_w = np.asarray([float(p_r_soft[m]) for m in r_other_idx], dtype=np.float64)
    if len(r_other_w) and float(r_other_w.sum()) > 1e-12:
        r_other_w /= float(r_other_w.sum())

    d_other_idx = [m for m in range(lim_d) if non_echo_d[m] != lock0 and d_fps_obj[m] is not None]
    d_other_fps = [d_fps_obj[m] for m in d_other_idx]
    d_other_w = np.asarray([float(p_d_soft[m]) for m in d_other_idx], dtype=np.float64)
    if len(d_other_w) and float(d_other_w.sum()) > 1e-12:
        d_other_w /= float(d_other_w.sum())

    r_fmass_ex: dict[str, float] = {}
    for m in range(lim_r):
        if ordered_r_bk[m] != lock0 and r_forms[m]:
            r_fmass_ex[r_forms[m]] = r_fmass_ex.get(r_forms[m], 0.0) + float(p_r_soft[m])
    r_fsum = sum(r_fmass_ex.values())
    if r_fsum > 1e-12:
        r_fmass_ex = {fk: fv / r_fsum for fk, fv in r_fmass_ex.items()}

    d_fmass_ex: dict[str, float] = {}
    for m in range(lim_d):
        if non_echo_d[m] != lock0 and d_forms[m]:
            d_fmass_ex[d_forms[m]] = d_fmass_ex.get(d_forms[m], 0.0) + float(p_d_soft[m])
    d_fsum = sum(d_fmass_ex.values())
    if d_fsum > 1e-12:
        d_fmass_ex = {fk: fv / d_fsum for fk, fv in d_fmass_ex.items()}

    # Joint union physical arrays (including `lock0` for exact union z-scores & `lock0` margins)
    all_fg = np.concatenate([r_fg, d_fg])
    all_rte = np.concatenate([r_rte, d_rte])
    all_fps = np.concatenate([r_fps, d_fps])
    all_dec = np.concatenate([r_dec, d_dec])
    all_fg_idf = np.concatenate([r_fg_idf, d_fg_idf])
    u_fg_z_all = _z_finite_slot(all_fg)
    u_rte_z_all = _z_finite_slot(all_rte)
    u_fps_z_all = _z_finite_slot(all_fps)
    u_dec_z_all = _z_finite_slot(all_dec)
    u_st = np.vstack([u_fg_z_all, u_rte_z_all, u_fps_z_all, u_dec_z_all])
    u_cnt = np.isfinite(u_st).sum(axis=0)
    u_spec_all = np.where(u_cnt > 0, np.nansum(u_st, axis=0) / np.maximum(u_cnt, 1), 0.0)

    if lock0 in ordered_r_bk:
        l0_idx = ordered_r_bk.index(lock0)
    elif lock0 in non_echo_d:
        l0_idx = n_r + non_echo_d.index(lock0)
    else:
        l0_idx = 0
    fg_l0 = float(all_fg[l0_idx])
    rte_l0 = float(all_rte[l0_idx])
    fps_l0 = float(all_fps[l0_idx])
    dec_l0 = float(all_dec[l0_idx])
    fg_idf_l0 = float(all_fg_idf[l0_idx])

    col_i = {c: idx for idx, c in enumerate(columns)}
    x_mat = np.full((len(rem_items), len(columns)), math.nan, dtype=np.float64)
    meta_out: list[tuple[str, bool, int]] = []
    for q, (k, is_d, apos, uidx) in enumerate(rem_items):
        meta_out.append((k, is_d, apos))
        fg_v, rte_v, fps_v, dec_v, fgi_v = (
            float(all_fg[uidx]),
            float(all_rte[uidx]),
            float(all_fps[uidx]),
            float(all_dec[uidx]),
            float(all_fg_idf[uidx]),
        )
        d_fg_m = fg_v - fg_l0 if (math.isfinite(fg_v) and math.isfinite(fg_l0)) else math.nan
        d_rte_m = rte_v - rte_l0 if (math.isfinite(rte_v) and math.isfinite(rte_l0)) else math.nan
        d_fps_m = fps_v - fps_l0 if (math.isfinite(fps_v) and math.isfinite(fps_l0)) else math.nan
        d_dec_m = dec_v - dec_l0 if (math.isfinite(dec_v) and math.isfinite(dec_l0)) else math.nan
        d_fgi_m = fgi_v - fg_idf_l0 if (math.isfinite(fgi_v) and math.isfinite(fg_idf_l0)) else math.nan

        if is_d:
            arm_nb = float(d_n_mod_best[apos])
            f_mo = r_fmass_ex.get(d_forms[apos], 0.0) if d_forms[apos] else 0.0
            fp_j = d_fps_obj[apos]
            w_to = (
                float(np.asarray(DataStructs.BulkTanimotoSimilarity(fp_j, r_other_fps), dtype=np.float64) @ r_other_w)
                if (fp_j is not None and r_other_fps)
                else 0.0
            )
            cl70 = float(d_self_cl70[apos])
            max_bet = float(d_self_max_bet[apos])
            both_w = float(d_both[apos])
            gap_ldr = float(d_sd[apos] - d_sd[0]) if n_d > 0 else 0.0
        else:
            arm_nb = float(r_n_mod_best[apos])
            f_mo = d_fmass_ex.get(r_forms[apos], 0.0) if r_forms[apos] else 0.0
            fp_j = r_fps_obj[apos]
            w_to = (
                float(np.asarray(DataStructs.BulkTanimotoSimilarity(fp_j, d_other_fps), dtype=np.float64) @ d_other_w)
                if (fp_j is not None and d_other_fps)
                else 0.0
            )
            cl70 = float(r_self_cl70[apos])
            max_bet = float(r_self_max_bet[apos])
            both_w = 0.0
            gap_ldr = float(s_r_ord[apos] - s_r_ord[0]) if n_r > 0 else 0.0

        vals: dict[str, float] = {
            "beats_r1_n_mod": float(
                int(math.isfinite(d_fg_m) and d_fg_m > 0.0)
                + int(math.isfinite(d_rte_m) and d_rte_m > 0.0)
                + int(math.isfinite(d_fps_m) and d_fps_m > 0.0)
                + int(math.isfinite(d_dec_m) and d_dec_m > 0.0)
            ),
            "d_fg_vs_r1": d_fg_m,
            "d_rte_vs_r1": d_rte_m,
            "d_fps_vs_r1": d_fps_m,
            "d_dec_vs_r1": d_dec_m,
            "d_fg_idf_vs_r1": d_fgi_m,
            "u_fg_z": float(u_fg_z_all[uidx]),
            "u_dec_z": float(u_dec_z_all[uidx]),
            "u_spec_comp_z": float(u_spec_all[uidx]),
            "arm_n_mod_best": arm_nb,
            "w_tan_other_ex_lock": w_to,
            "f_mass_other": f_mo,
            "self_cluster_size70_w_spec": cl70,
            "self_cluster_max_tan_better_spec": max_bet,
            "d_both_writers": both_w,
            "log_k_arm": math.log(apos + 1.0),
            "gap_to_arm_leader": gap_ldr,
            "is_arm_d": 1.0 if is_d else 0.0,
        }
        for cname, idx_c in col_i.items():
            x_mat[q, idx_c] = vals[cname]
    return meta_out, x_mat


def score_slot_calib(features: np.ndarray, spec: SlotCalibSpec) -> np.ndarray:
    """Compute clipped Plackett-Luce linear residual logits for `SlotCalibSpec` (`[B12-4]`)."""
    arr = np.asarray(features, dtype=np.float64)
    n_c = len(spec.columns)
    if arr.ndim != 2 or arr.shape[1] != n_c:
        raise ValueError(f"Expected (m_rem, {n_c}) array, got {arr.shape}")
    if arr.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    center = np.asarray(spec.model.center, dtype=np.float64)
    scale = np.asarray(spec.model.scale, dtype=np.float64)
    beta = np.asarray(spec.model.coefficients, dtype=np.float64)
    x_fill = np.where(np.isfinite(arr), arr, center)
    z = float(spec.model.intercept) + ((x_fill - center) / scale) @ beta
    return np.clip(z, -float(spec.clip_logit), float(spec.clip_logit))


def _prepare_emrr_state(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    arm_d_signals: Mapping[str, NeonArmDSignals] | None,
    pi_d_cal: CalibratedPiD,
    config: EMRRConfig,
    *,
    use_unified_fg2_mean: bool = False,
    g_cal: float | None = None,
    direct_d1_cal: CalibratedThreeView | None = None,
    direct_r1_cal: CalibratedThreeView | None = None,
    direct_emrr_alpha: float = 0.0,
    direct_anchor_max_g_eff: float | None = None,
    direct_anchor_exclude_lib_mass: bool = False,
    direct_anchor_scale_d_on_drop: bool = False,
    direct_d1_post_platt: tuple[float, float] | None = None,
    direct_r1_post_platt: tuple[float, float] | None = None,
    arm_d_emrr_scorer: ArmDEmrrScorer | None = None,
    arm_r_consensus: ArmRConsensusSpec | None = None,
    extra_judge_scores: Mapping[str, Mapping[str, tuple[float, float]]] | None = None,
    fps_cache: dict[str, Any] | None = None,
    _vote_row_cache: dict[tuple[Any, ...], np.ndarray] | None = None,
    _arm_d_j3_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run EMRR Steps A-G (JointBayesR1, `s_d_neon`, Tier-0 seat control, DirectLeaderAnchor, echo, Zipf, C1-5f)."""
    union = result.union
    n_r = len(union.arm_r)
    r_keys = union.connectivity_keys[:n_r]
    d_keys = union.connectivity_keys[n_r:]
    d1_sig = _resolve_d1_signal(result, arm_d_signals)
    r0_sig = signals.get(union.arm_r[0].smiles)
    r0_lib = _finite(r0_sig.library_score) if r0_sig is not None else _finite(union.arm_r[0].library_score)
    r0_lib_eff = float(r0_lib) if math.isfinite(r0_lib) else 0.0

    cols = pi_d_cal.spec.columns
    can_score_vote = all(c.smiles in signals for c in union.arm_r)
    row: np.ndarray | None = None
    if cols == PI_D_CAL_COLUMNS:
        row = pi_d_cal_features(result, signals, d1_sig, use_unified_fg2_mean=use_unified_fg2_mean)
        pi_raw = pi_d_cal.predict_pi_d(row, r1_lib=r0_lib)
    elif cols in _VOTE_SCHEMAS and can_score_vote:
        row = _cached_vote_row(
            result,
            signals,
            d1_sig,
            columns=cols,
            use_unified_fg2_mean=use_unified_fg2_mean,
            cache=_vote_row_cache,
        )
        pi_raw = pi_d_cal.predict_pi_d(row, r1_lib=r0_lib)
    else:
        pi_raw = float(result.pi_d)

    if config.prior_shift_nats != 0.0:
        pc = float(np.clip(pi_raw, 1e-6, 1.0 - 1e-6))
        pi_q = sigmoid(math.log(pc / (1.0 - pc)) + config.prior_shift_nats)
    else:
        pi_q = float(np.clip(pi_raw if math.isfinite(pi_raw) else 0.0, 0.0, 1.0))

    s_c1, s_r, s_d = _extract_arm_scores(result, signals, arm_d_signals)
    tau_c1_eff, tau_r_eff, tau_d_eff = pi_d_cal.resolve_temps(result, signals)
    d_dual = bool(union.arm_d[0].in_wr1 and union.arm_d[0].in_fp4)
    tau_d_emrr = (
        tau_d_eff if (d_dual or config.tau_d_nondual_scale == 1.0) else tau_d_eff * float(config.tau_d_nondual_scale)
    )
    g_eff = float(np.clip(result.g_v5 if math.isfinite(result.g_v5) else 0.0, 0.0, 1.0))

    # Step A (Batch 6/7 `[B6-4]`, `[B7-1]`, `[B7-4]`): Conservative Joint-Bayes Rank-1 rescue on original `s_d`.
    if (
        config.joint_bayes_r1_threshold is not None
        and row is not None
        and s_c1 is not None
        and s_r is not None
        and s_d is not None
        and not result.ranked_is_arm_d[0]
        and result.ranked_keys[0] == union.connectivity_keys[0]
        and union.arm_d[0].is_cbw_echo is False
        and not result.falsification.is_cbw_echo
    ):
        if config.joint_bayes_r1_false_lib_unlock_threshold is not None and g_cal is not None and math.isfinite(g_cal):
            lib_ok = g_cal < config.joint_bayes_r1_false_lib_unlock_threshold
        else:
            lib_ok = not (math.isfinite(r0_lib) and r0_lib >= config.joint_bayes_r1_max_r1_lib)
        if lib_ok:
            pi_cons = pi_d_cal.predict_pi_d_conservative(row)
            s_d_jb = np.sort(s_d)[::-1] if config.joint_bayes_r1_sort_s_d else s_d
            if config.joint_bayes_r1_use_regime_temps:
                pr_c, pd_c = pi_d_cal.union_probabilities(
                    s_c1,
                    s_r,
                    s_d_jb,
                    g_v5=result.g_v5,
                    pi_d=pi_cons,
                    tau_c1_override=tau_c1_eff,
                    tau_r_override=tau_r_eff,
                    tau_d_override=tau_d_eff,
                )
            else:
                pr_c, pd_c = pi_d_cal.union_probabilities(s_c1, s_r, s_d_jb, g_v5=result.g_v5, pi_d=pi_cons)
            if float(pd_c[0]) / max(float(pd_c[0] + pr_c[0]), 1e-12) > config.joint_bayes_r1_threshold:
                base_reason = result.tier_reason
                result = promote_generated(result).model_copy(update={"tier_reason": f"{base_reason},neon_bayes_r1"})

    # Step B & C (Batch 6 union probs + Batch 8 within-Arm-D candidate-level scorer `s_d_neon`).
    cur_d_keys: tuple[str, ...] = d_keys
    cur_arm_d: tuple[PooledCandidate, ...] = union.arm_d
    cur_s_d: np.ndarray | None = s_d
    arm_d_reordered = False
    if s_c1 is not None and s_r is not None and s_d is not None:
        pr_arr, pd_arr = pi_d_cal.union_probabilities(
            s_c1,
            s_r,
            s_d,
            g_v5=result.g_v5,
            pi_d=pi_q,
            tau_c1_override=tau_c1_eff,
            tau_r_override=tau_r_eff,
            tau_d_override=tau_d_emrr,
        )
        if arm_d_emrr_scorer is not None and len(d_keys) >= 2:
            pi_eff = (1.0 - g_eff) * pi_q
            cache_key = (d_keys, tuple(float(v) for v in s_d))
            if _arm_d_j3_cache is not None and _arm_d_j3_cache.get("key") == cache_key:
                new_z, ord_z, d_j3_feat = _arm_d_j3_cache["val"]
            else:
                new_z, ord_z, d_j3_feat = arm_d_emrr_scorer.score_pair_with_j3(
                    result, arm_d_signals, s_d_override=s_d, extra_judge_scores=extra_judge_scores
                )
            d_echo_flags = tuple(bool(c.is_cbw_echo) for c in union.arm_d)
            r1_is_d1 = bool(result.ranked_keys and d_keys and result.ranked_keys[0] == d_keys[0])
            comb_sc, perm = arm_d_emrr_scorer.blend_and_order(
                s_d,
                new_z,
                pi_eff=pi_eff,
                ord_z=ord_z,
                d_echo=d_echo_flags,
                j3_feat=d_j3_feat,
                r1_is_d1=r1_is_d1,
            )
            cur_d_keys = tuple(d_keys[j] for j in perm)
            cur_arm_d = tuple(union.arm_d[j] for j in perm)
            cur_s_d = comb_sc[perm]
            pd_arr = (1.0 - g_eff) * pi_q * softmax_over_tau(cur_s_d, tau_d_emrr)
            arm_d_reordered = True
    else:
        u_probs = np.asarray(result.union_probabilities, dtype=np.float64)
        pr_arr = u_probs[:n_r].copy()
        pd_arr = u_probs[n_r:].copy()

    # Batch 10 (`[B10-5]`): Surgical Tier-0 `(1 - g_eff)` Arm-D seat control (preserves false-lib `pi_q >= max_pi_d`).
    if (
        config.tier0_damp_min_g_eff is not None
        and config.tier0_damp_factor < 1.0
        and g_eff >= config.tier0_damp_min_g_eff
        and (config.tier0_damp_max_pi_d is None or pi_q < config.tier0_damp_max_pi_d)
    ):
        pd_arr = pd_arr * float(config.tier0_damp_factor)

    # Step D (Batch 7 `[B7-5]`, Batch 10 `[B10-1]`, `[B10-2]`): Mass-conserving direct `P_dir(D1)/P_dir(R1)` anchor.
    anchor_g_ok = direct_anchor_max_g_eff is None or g_eff < direct_anchor_max_g_eff
    if (
        direct_d1_cal is not None
        and direct_r1_cal is not None
        and direct_emrr_alpha > 0.0
        and anchor_g_ok
        # The direct comparison was fitted on the original generated winner.
        and (not config.match_direct_leader or cur_d_keys[:1] == d_keys[:1])
        and len(pr_arr) > 0
        and len(pd_arr) > 0
        and can_score_vote
    ):
        dir_cols = direct_d1_cal.spec.model.columns
        dir_row = (
            row
            if (row is not None and cols == dir_cols)
            else _cached_vote_row(
                result,
                signals,
                d1_sig,
                columns=dir_cols,
                use_unified_fg2_mean=use_unified_fg2_mean,
                cache=_vote_row_cache,
            )
        )
        p_d1_dir = direct_d1_cal.predict_proba(dir_row)
        p_r1_dir = direct_r1_cal.predict_proba(dir_row)
        if direct_d1_post_platt is not None:
            p_d1_dir = _apply_platt(p_d1_dir, direct_d1_post_platt)
        if direct_r1_post_platt is not None:
            p_r1_dir = _apply_platt(p_r1_dir, direct_r1_post_platt)
        dir_denom = max(p_r1_dir + p_d1_dir, 1e-12)
        lib_mass0 = 0.0
        if direct_anchor_exclude_lib_mass and g_eff > 0.0 and s_c1 is not None and len(s_c1) == n_r:
            lib_mass0 = float(g_eff * softmax_over_tau(s_c1, tau_c1_eff)[0])
        pr0_nonlib = max(float(pr_arr[0]) - lib_mass0, 0.0)
        loc_mass = pr0_nonlib + float(pd_arr[0])
        a = float(direct_emrr_alpha)
        pr_arr = pr_arr.copy()
        pd_arr = pd_arr.copy()
        new_pr0 = lib_mass0 + (1.0 - a) * pr0_nonlib + a * (loc_mass * (p_r1_dir / dir_denom))
        new_pd0 = (1.0 - a) * float(pd_arr[0]) + a * (loc_mass * (p_d1_dir / dir_denom))
        if (
            direct_anchor_scale_d_on_drop
            and len(pd_arr) >= 2
            and new_pd0 < float(pd_arr[1])
            and float(pd_arr[0]) > 1e-12
        ):
            pd_arr = pd_arr * (new_pd0 / float(pd_arr[0]))
        else:
            pd_arr[0] = new_pd0
        pr_arr[0] = new_pr0

    # Step E: Zero CBW echoes, compute rank-2 `lock_n`, and align within-arm monotone distributions.
    echo_d_keys: set[str] = set()
    if config.zero_cbw_echoes:
        for j, (dk, cand) in enumerate(zip(cur_d_keys, cur_arm_d, strict=True)):
            if bool(cand.is_cbw_echo):
                pd_arr[j] = 0.0
                echo_d_keys.add(dk)

    bk = result.ranked_keys
    d1_key = cur_d_keys[0]
    d2_key = cur_d_keys[1] if len(cur_d_keys) >= 2 else None
    lock_n = 1
    if len(bk) >= 2:
        d1_echo = bool(result.falsification.is_cbw_echo) or bool(cur_arm_d[0].is_cbw_echo)
        dfg = _finite(result.falsification.delta_fg)
        t1_dfg_lock = (
            result.tier == 1
            and bk[1] == d1_key
            and math.isfinite(dfg)
            and dfg > config.lock_tier1_dfg_threshold
            and not d1_echo
        )
        d2_lock = (
            config.lock_d2_under_d1
            and d2_key is not None
            and bk[0] == d1_key
            and bk[1] == d2_key
            and d2_key not in echo_d_keys
        )
        if t1_dfg_lock or d2_lock:
            lock_n = 2

    r_set = set(r_keys)
    d_set = set(d_keys)
    ordered_r_bk = [k for k in bk if k in r_set]
    seen_r = set(ordered_r_bk)
    ordered_r_bk.extend(k for k in r_keys if k not in seen_r)

    if arm_d_reordered:
        ordered_d_bk = list(cur_d_keys)
    else:
        ordered_d_bk = [k for k in bk if k in d_set]
        seen_d = set(ordered_d_bk)
        ordered_d_bk.extend(k for k in d_keys if k not in seen_d)

    non_echo_d = [k for k in ordered_d_bk if k not in echo_d_keys]
    cand_by_key = dict(zip(bk, result.ranked_candidates, strict=True))
    cand_by_key.update(dict(zip(union.connectivity_keys, union.candidates, strict=True)))
    fps_smi_cache: dict[str, Any] = fps_cache if fps_cache is not None else {}

    pr_mono: np.ndarray | None = None
    pd_ne: np.ndarray | None = None
    if config.preserve_within_arm_order:
        pr_mono = np.sort(pr_arr)[::-1].copy()
        pd_raw_map = {k: float(p) for k, p in zip(cur_d_keys, pd_arr, strict=True)}
        pd_ne = np.asarray(sorted((pd_raw_map[k] for k in non_echo_d), reverse=True), dtype=np.float64)

        # Step F (Batch 9 `[B9-4]`): Arm-D heavy-tail Zipf floor on non-echo `pd_ne` (conserving `sum(pd_ne)`).
        if config.d_zipf_eps > 0.0 and len(pd_ne) >= 2 and pi_q >= config.d_zipf_min_pi and g_eff < config.d_zipf_max_g:
            pd_sum = float(pd_ne.sum())
            if pd_sum > 1e-12:
                z = np.power(np.arange(1, len(pd_ne) + 1, dtype=np.float64), -config.d_zipf_gamma)
                z /= float(z.sum())
                eps = float(config.d_zipf_eps)
                pd_ne = (1.0 - eps) * pd_ne + eps * pd_sum * z

        # Step G (Batch 9 `[B9-1..2]`): Catalog-blind non-lib Arm-R cross-arm formula & Morgan2 consensus (`C1-5f`).
        if (
            arm_r_consensus is not None
            and arm_r_consensus.lam > 0.0
            and r0_lib_eff < arm_r_consensus.max_r1_library
            and g_eff < arm_r_consensus.max_g_eff
            and len(pr_mono) >= 2
            and s_r is not None
            and cur_s_d is not None
        ):
            r_pos_in_union = {k: idx for idx, k in enumerate(r_keys)}
            r_smis_ord = [
                _resolve_candidate_smiles(
                    cand_by_key.get(k), is_arm_r=True, signals=signals, arm_d_signals=arm_d_signals
                )
                for k in ordered_r_bk
            ]
            s_r_ord = np.asarray([float(s_r[r_pos_in_union[k]]) for k in ordered_r_bk], dtype=np.float64)
            d_smis_cur = [
                _resolve_candidate_smiles(c, is_arm_r=False, signals=signals, arm_d_signals=arm_d_signals)
                for c in cur_arm_d
            ]
            d_echo_cur = np.asarray([bool(c.is_cbw_echo) for c in cur_arm_d], dtype=bool)
            c1_mat = extract_arm_r_consensus_features(
                r_smis_ord,
                s_r_ord,
                d_smis_cur,
                cur_s_d,
                d_echo_cur,
                fps_cache=fps_smi_cache,
                top_d_k=arm_r_consensus.top_d_k,
                tau_r_w=arm_r_consensus.tau_r_w,
                tau_d_w=arm_r_consensus.tau_d_w,
            )
            deltas_r = score_arm_r_consensus(c1_mat, arm_r_consensus)
            total_delta_r = float(arm_r_consensus.lam) * deltas_r
            if arm_r_consensus.fg_idf_beta != 0.0 and pi_q >= arm_r_consensus.fg_idf_min_pi_d:
                fg_idf_r = np.asarray(
                    [_resolve_r_fg_idf_cosine(cand_by_key.get(k), signals) for k in ordered_r_bk],
                    dtype=np.float64,
                )
                fg_idf_clean = np.nan_to_num(fg_idf_r, nan=0.0, posinf=0.0, neginf=0.0)
                fg_idf_ctr = fg_idf_clean - float(fg_idf_clean.mean())
                total_delta_r = total_delta_r + (
                    float(arm_r_consensus.tau_base)
                    * (fg_idf_ctr / float(arm_r_consensus.fg_idf_scale))
                    * float(arm_r_consensus.fg_idf_beta)
                )
            mult_r = np.exp(
                np.clip(
                    total_delta_r / max(tau_r_eff, 0.1),
                    -arm_r_consensus.clip_logit,
                    arm_r_consensus.clip_logit,
                )
            )
            pr_sum = float(pr_mono.sum())
            pr_mono = pr_mono * mult_r
            new_pr_sum = float(pr_mono.sum())
            if new_pr_sum > 1e-12:
                pr_mono *= pr_sum / new_pr_sum

    return {
        "result": result,
        "g_eff": g_eff,
        "pi_q": pi_q,
        "r_keys": r_keys,
        "d_keys": d_keys,
        "cur_d_keys": cur_d_keys,
        "r_set": r_set,
        "d_set": d_set,
        "ordered_r_bk": ordered_r_bk,
        "ordered_d_bk": ordered_d_bk,
        "non_echo_d": non_echo_d,
        "s_r": s_r,
        "cur_s_d": cur_s_d,
        "pr_arr": pr_arr,
        "pd_arr": pd_arr,
        "pr_mono": pr_mono,
        "pd_ne": pd_ne,
        "lock_n": lock_n,
        "cand_by_key": cand_by_key,
        "fps_smi_cache": fps_smi_cache,
    }


def _extract_emrr_j3_arrays(
    st: Mapping[str, Any],
    signals: Mapping[str, RetrievalSignals],
    arm_d_signals: Mapping[str, NeonArmDSignals] | None,
    extra_judge_scores: Mapping[str, Mapping[str, tuple[float, float]]],
) -> dict[str, Any]:
    """Extract aligned 3-judge arrays & Hill formulas over `ordered_r_bk` and `non_echo_d` (`[B15-2..5]`)."""
    ordered_r_bk: list[str] = st["ordered_r_bk"]
    non_echo_d: list[str] = st["non_echo_d"]
    cand_by_key: dict[str, PooledCandidate] = st["cand_by_key"]
    fps_cache: dict[str, Any] = st["fps_smi_cache"]
    disc_map = extra_judge_scores.get("disc") or {}
    rtr_map = extra_judge_scores.get("rtr10") or {}

    n_r = len(ordered_r_bk)
    n_d = len(non_echo_d)
    r_fp4 = np.full(n_r, math.nan, dtype=np.float64)
    r_disc = np.full(n_r, math.nan, dtype=np.float64)
    r_rtr = np.full(n_r, math.nan, dtype=np.float64)
    r_libs = np.zeros(n_r, dtype=np.float64)
    r_forms: list[str] = [""] * n_r

    for j, k in enumerate(ordered_r_bk):
        c = cand_by_key.get(k)
        s_obj = signals.get(c.smiles) if c is not None else None
        if s_obj is not None:
            r_fp4[j] = _finite(s_obj.dec_net)
            lv = _finite(s_obj.library_score)
            r_libs[j] = lv if math.isfinite(lv) else 0.0
        elif c is not None:
            lv = _finite(c.library_score)
            r_libs[j] = lv if math.isfinite(lv) else 0.0
        if c is not None:
            r_disc[j] = _lookup_extra_judge_net(disc_map, c, s_obj)
            r_rtr[j] = _lookup_extra_judge_net(rtr_map, c, s_obj)
        smi = _resolve_candidate_smiles(c, is_arm_r=True, signals=signals, arm_d_signals=arm_d_signals)
        if smi:
            fp, fm = morgan2_fp_and_formula(smi)
            if smi not in fps_cache:
                fps_cache[smi] = fp
            r_forms[j] = fm

    d_fp4 = np.full(n_d, math.nan, dtype=np.float64)
    d_disc = np.full(n_d, math.nan, dtype=np.float64)
    d_rtr = np.full(n_d, math.nan, dtype=np.float64)
    d_forms: list[str] = [""] * n_d

    for j, k in enumerate(non_echo_d):
        c = cand_by_key.get(k)
        ds = (
            (arm_d_signals.get(c.smiles) or arm_d_signals.get(c.structure_key))
            if (arm_d_signals is not None and c is not None)
            else None
        )
        if c is not None:
            d_fp4[j] = _finite(c.decoder_score) - _finite(c.decoder_formula_score)
            d_disc[j] = _lookup_extra_judge_net(disc_map, c, ds)
            d_rtr[j] = _lookup_extra_judge_net(rtr_map, c, ds)
        smi = _resolve_candidate_smiles(c, is_arm_r=False, signals=signals, arm_d_signals=arm_d_signals)
        if smi:
            fp, fm = morgan2_fp_and_formula(smi)
            if smi not in fps_cache:
                fps_cache[smi] = fp
            d_forms[j] = fm

    cur_d_pos = {k: idx for idx, k in enumerate(st["cur_d_keys"])}
    cur_s_d = st["cur_s_d"]
    d_sd_ne = np.asarray(
        [float(cur_s_d[cur_d_pos[k]]) for k in non_echo_d] if (cur_s_d is not None and n_d > 0) else [],
        dtype=np.float64,
    )
    return {
        "r_fp4": r_fp4,
        "r_disc": r_disc,
        "r_rtr": r_rtr,
        "r_libs": r_libs,
        "r_forms": r_forms,
        "d_fp4": d_fp4,
        "d_disc": d_disc,
        "d_rtr": d_rtr,
        "d_sd_ne": d_sd_ne,
        "d_forms": d_forms,
    }


def extract_arm_r_j3_fmass(j3: Mapping[str, Any]) -> np.ndarray:
    """Catalog-blind 1-feature cross-arm 3-judge Hill-formula mass over `ordered_r_bk` (`[B15-3]`)."""
    n_r = len(j3["r_disc"])
    n_d = len(j3["d_disc"])
    out = np.zeros(n_r, dtype=np.float64)
    if n_d > 0:
        d_z_disc = _zscore_finite(j3["d_disc"])
        d_z_rtr = _zscore_finite(j3["d_rtr"])
        d_sd_z = _zscore_finite(j3["d_sd_ne"])
        d_j3_sc = d_sd_z + 0.5 * (d_z_disc + d_z_rtr)
        w_d = softmax_over_tau(d_j3_sc, 0.80)
        top_idx = np.argsort(-d_j3_sc)[: min(15, n_d)]
        w_top = w_d[top_idx]
        w_top = w_top / max(float(w_top.sum()), 1e-12)
        fmass_by_fm: dict[str, float] = {}
        for idx_d, w in zip(top_idx, w_top, strict=True):
            fm = j3["d_forms"][int(idx_d)]
            if fm:
                fmass_by_fm[fm] = fmass_by_fm.get(fm, 0.0) + float(w)
        for j in range(n_r):
            fm_r = j3["r_forms"][j]
            if fm_r:
                out[j] = fmass_by_fm.get(fm_r, 0.0)
    return out


def extract_tail_calib_j3_features(j3: Mapping[str, Any]) -> np.ndarray:
    """Catalog-blind 4-feature query-level 3-judge cross-arm union-mass vector (`[B15-4]`)."""
    n_r = len(j3["r_disc"])
    n_d = len(j3["d_disc"])
    if n_r == 0 or n_d == 0:
        return np.zeros(4, dtype=np.float64)

    def _safe_max(a: np.ndarray) -> float:
        fin = a[np.isfinite(a)]
        return float(fin.max()) if len(fin) else 0.0

    d_max_disc_m_r = _safe_max(j3["d_disc"]) - _safe_max(j3["r_disc"])
    d_max_rtr_m_r = _safe_max(j3["d_rtr"]) - _safe_max(j3["r_rtr"])
    ud = _zscore_finite(np.concatenate([j3["r_disc"], j3["d_disc"]]))
    ur = _zscore_finite(np.concatenate([j3["r_rtr"], j3["d_rtr"]]))
    u_mean = 0.5 * (ud + ur)
    um_r, um_d = u_mean[:n_r], u_mean[n_r:]
    top3_d = float(np.mean(np.sort(um_d)[::-1][: min(3, n_d)]))
    top3_r = float(np.mean(np.sort(um_r)[::-1][: min(3, n_r)]))
    k5 = min(5, n_r + n_d)
    frac_top5_u_d_j3 = float(np.mean(np.argsort(-u_mean)[:k5] >= n_r))
    return np.asarray([d_max_disc_m_r, d_max_rtr_m_r, top3_d - top3_r, frac_top5_u_d_j3], dtype=np.float64)


def extract_union_orth_disc(j3: Mapping[str, Any], slot_meta: Sequence[tuple[str, bool, int]]) -> np.ndarray:
    """Joint-union orthogonal `orth_disc = z_union(disc_net) - z_union(fp4_net)` over `U_rem` (`[B15-2/5]`)."""
    n_r = len(j3["r_disc"])
    uf = _zscore_finite(np.concatenate([j3["r_fp4"], j3["d_fp4"]]))
    ud = _zscore_finite(np.concatenate([j3["r_disc"], j3["d_disc"]]))
    od_all = ud - uf
    uids = np.asarray([(n_r + m[2]) if m[1] else m[2] for m in slot_meta], dtype=np.int32)
    return od_all[uids]


def extract_slot_arm_r_v3_features(
    st: Mapping[str, Any],
    j3_emrr: Mapping[str, Any],
    signals: Mapping[str, RetrievalSignals],
    arm_d_signals: Mapping[str, NeonArmDSignals] | None,
    extra_judge_scores: Mapping[str, Mapping[str, tuple[float, float]]],
    *,
    need_cols: set[str],
) -> dict[str, np.ndarray]:
    """Compute requested live Batch-18 Arm-R v3 features over `ordered_r_bk` (reuses `fps_smi_cache` & `j3_emrr`)."""
    ordered_r_bk: list[str] = st["ordered_r_bk"]
    cand_by_key = st["cand_by_key"]
    fps_cache: dict[str, Any] = st["fps_smi_cache"]
    n_r = len(ordered_r_bk)
    out: dict[str, np.ndarray] = {}

    if "r_disc_z" in need_cols:
        out["r_disc_z"] = _zscore_finite(j3_emrr["r_disc"])

    if "orth_rtr10" in need_cols:
        uf = _zscore_finite(np.concatenate([j3_emrr["r_fp4"], j3_emrr["d_fp4"]]))[:n_r]
        ur = _zscore_finite(np.concatenate([j3_emrr["r_rtr"], j3_emrr["d_rtr"]]))[:n_r]
        out["orth_rtr10"] = ur - uf

    need_spec = bool(need_cols & {"wf_f_rtr_s", "wf_f_ex_s", "r_cl80_m_wf_f_ex", "r_cl80_m_j3"})
    need_fg = "r_fg_z" in need_cols
    need_spec7 = "r_cl80_m_j3" in need_cols

    r_disc_spec = np.full(n_r, math.nan, dtype=np.float64) if need_spec else None
    r_rtr_spec = np.full(n_r, math.nan, dtype=np.float64) if need_spec else None
    r_fg = np.full(n_r, math.nan, dtype=np.float64) if (need_fg or need_spec7) else None
    r_rte = np.full(n_r, math.nan, dtype=np.float64) if need_spec7 else None
    r_rtr_z = np.full(n_r, math.nan, dtype=np.float64) if need_spec7 else None
    r_fps_sc = np.full(n_r, math.nan, dtype=np.float64) if need_spec7 else None

    disc_map = extra_judge_scores.get("disc") or {}
    rtr_map = extra_judge_scores.get("rtr10") or {}

    if need_spec or need_fg or need_spec7:
        for j, k in enumerate(ordered_r_bk):
            c = cand_by_key.get(k)
            s_obj = signals.get(c.smiles) if c is not None else None
            if need_spec and c is not None:
                assert r_disc_spec is not None and r_rtr_spec is not None
                r_disc_spec[j] = _lookup_extra_judge_pair(disc_map, c, s_obj)[0]
                r_rtr_spec[j] = _lookup_extra_judge_pair(rtr_map, c, s_obj)[0]
            if s_obj is not None:
                if r_fg is not None:
                    r_fg[j] = _finite(s_obj.fragment_explanation)
                if need_spec7:
                    assert r_rte is not None and r_rtr_z is not None and r_fps_sc is not None
                    r_rte[j] = _finite(s_obj.tower_score)
                    r_rtr_z[j] = _finite(getattr(s_obj, "rtr_d2z_z", math.nan))
                    r_fps_sc[j] = _finite(s_obj.fingerprint_separation_score)

    if need_fg:
        assert r_fg is not None
        out["r_fg_z"] = _zscore_finite(r_fg)

    wf_f_rtr_s = None
    wf_f_ex_s = None
    if need_spec:
        assert r_disc_spec is not None and r_rtr_spec is not None
        f_grp: dict[str, list[int]] = {}
        for j, fm in enumerate(j3_emrr["r_forms"]):
            f_grp.setdefault(fm if fm else f"__U_{j}", []).append(j)
        wf_f_rtr_s = np.full(n_r, 0.5, dtype=np.float64)
        wf_f_ex_s = np.full(n_r, 0.5, dtype=np.float64)
        for idxs in f_grp.values():
            if len(idxs) < 2:
                continue
            ia = np.asarray(idxs, dtype=np.int64)
            w_rs = _win_frac(r_rtr_spec[ia])
            wf_f_rtr_s[ia] = w_rs
            if need_cols & {"wf_f_ex_s", "r_cl80_m_wf_f_ex", "r_cl80_m_j3"}:
                w_ds = _win_frac(r_disc_spec[ia])
                wf_f_ex_s[ia] = 0.5 * (w_ds + w_rs)
        if "wf_f_rtr_s" in need_cols:
            out["wf_f_rtr_s"] = wf_f_rtr_s
        if "wf_f_ex_s" in need_cols:
            out["wf_f_ex_s"] = wf_f_ex_s

    if need_cols & {"r_cl80_m_wf_f_ex", "r_cl80_m_j3"}:
        assert wf_f_ex_s is not None
        r_fps: list[Any] = []
        valid_idx: list[int] = []
        for j, k in enumerate(ordered_r_bk):
            c = cand_by_key.get(k)
            smi = _resolve_candidate_smiles(c, is_arm_r=True, signals=signals, arm_d_signals=arm_d_signals)
            fp = None
            if smi:
                if smi in fps_cache:
                    fp = fps_cache[smi]
                else:
                    fp = morgan2_fingerprint(smi)
                    fps_cache[smi] = fp
            if fp is not None:
                valid_idx.append(j)
                r_fps.append(fp)

        sc_j3_r = None
        if "r_cl80_m_j3" in need_cols:
            assert r_fg is not None and r_rte is not None and r_rtr_z is not None and r_fps_sc is not None
            wf_spec7_r = (
                _win_frac(r_fg)
                + _win_frac(r_rte)
                + _win_frac(r_rtr_z)
                + _win_frac(r_fps_sc)
                + _win_frac(j3_emrr["r_fp4"])
                + _win_frac(j3_emrr["r_disc"])
                + _win_frac(j3_emrr["r_rtr"])
            ) / 7.0
            sc_j3_r = 0.5 * wf_f_ex_s + 0.5 * wf_spec7_r

        cl80_wf_ex = np.zeros(n_r, dtype=np.float64)
        cl80_j3 = np.zeros(n_r, dtype=np.float64)
        if len(valid_idx) >= 2:
            for pos_a, ja in enumerate(valid_idx):
                sims = DataStructs.BulkTanimotoSimilarity(r_fps[pos_a], r_fps)
                best_wf = -1e9
                best_j3 = -1e9
                found = False
                for pos_b, sim in enumerate(sims):
                    if pos_b != pos_a and sim >= 0.80:
                        jb = valid_idx[pos_b]
                        found = True
                        if wf_f_ex_s[jb] > best_wf:
                            best_wf = float(wf_f_ex_s[jb])
                        if sc_j3_r is not None and sc_j3_r[jb] > best_j3:
                            best_j3 = float(sc_j3_r[jb])
                if found:
                    cl80_wf_ex[ja] = float(wf_f_ex_s[ja]) - best_wf
                    if sc_j3_r is not None:
                        cl80_j3[ja] = float(sc_j3_r[ja]) - best_j3
        if "r_cl80_m_wf_f_ex" in need_cols:
            out["r_cl80_m_wf_f_ex"] = cl80_wf_ex
        if "r_cl80_m_j3" in need_cols:
            out["r_cl80_m_j3"] = cl80_j3

    return out


def _apply_slot_j3_submodel(
    lg_base: np.ndarray,
    fd: Mapping[str, np.ndarray],
    r_apos: np.ndarray,
    sub: SlotCalibJ3SubModelSpec,
) -> np.ndarray:
    """Add bounded standardized linear Arm-R residual with optional R2/top-1 non-lib pinning (`[B18-2..5]`)."""
    mu = np.asarray(sub.model.center, dtype=np.float64)
    sd = np.asarray(sub.model.scale, dtype=np.float64)
    beta = np.asarray(sub.model.coefficients, dtype=np.float64)
    xq = np.column_stack([fd[c][r_apos] for c in sub.columns])
    xs = np.clip((np.where(np.isfinite(xq), xq, mu) - mu) / sd, -float(sub.clip_z), float(sub.clip_z))
    add = float(sub.scale_r) * np.clip(xs @ beta, -float(sub.clip_z), float(sub.clip_z))
    if sub.pin_top1:
        top_i = int(np.argmax(lg_base))
        add[top_i] = 0.0
        lg_out = lg_base + add
        lg_out[top_i] = float(lg_out.max()) + 1.0
        return lg_out
    return lg_base + add


def apply_emrr_2_25(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    arm_d_signals: Mapping[str, NeonArmDSignals] | None,
    pi_d_cal: CalibratedPiD,
    config: EMRRConfig,
    *,
    use_unified_fg2_mean: bool = False,
    g_cal: float | None = None,
    direct_d1_cal: CalibratedThreeView | None = None,
    direct_r1_cal: CalibratedThreeView | None = None,
    direct_emrr_alpha: float = 0.0,
    direct_anchor_max_g_eff: float | None = None,
    direct_anchor_exclude_lib_mass: bool = False,
    direct_anchor_scale_d_on_drop: bool = False,
    direct_d1_post_platt: tuple[float, float] | None = None,
    direct_r1_post_platt: tuple[float, float] | None = None,
    arm_d_emrr_scorer: ArmDEmrrScorer | None = None,
    arm_r_consensus: ArmRConsensusSpec | None = None,
    tail_calib: TailCalibSpec | None = None,
    slot_calib: SlotCalibSpec | None = None,
    extra_judge_scores: Mapping[str, Mapping[str, tuple[float, float]]] | None = None,
    has_mh: bool = True,
    fps_cache: dict[str, Any] | None = None,
    _vote_row_cache: dict[tuple[Any, ...], np.ndarray] | None = None,
    _arm_d_j3_cache: dict[str, Any] | None = None,
) -> WideV6ArbitratorResult:
    """Order-preserving monotone Expected-MRR interleaving (`[B3]`, `[B6..B18]`)."""
    union = result.union
    if not config.enabled or not union.arm_r or not union.arm_d or not result.ranked_keys:
        return result

    st = _prepare_emrr_state(
        result,
        signals,
        arm_d_signals,
        pi_d_cal,
        config,
        use_unified_fg2_mean=use_unified_fg2_mean,
        g_cal=g_cal,
        direct_d1_cal=direct_d1_cal,
        direct_r1_cal=direct_r1_cal,
        direct_emrr_alpha=direct_emrr_alpha,
        direct_anchor_max_g_eff=direct_anchor_max_g_eff,
        direct_anchor_exclude_lib_mass=direct_anchor_exclude_lib_mass,
        direct_anchor_scale_d_on_drop=direct_anchor_scale_d_on_drop,
        direct_d1_post_platt=direct_d1_post_platt,
        direct_r1_post_platt=direct_r1_post_platt,
        arm_d_emrr_scorer=arm_d_emrr_scorer,
        arm_r_consensus=arm_r_consensus,
        extra_judge_scores=extra_judge_scores,
        fps_cache=fps_cache,
        _vote_row_cache=_vote_row_cache,
        _arm_d_j3_cache=_arm_d_j3_cache,
    )
    result = st["result"]
    g_eff: float = st["g_eff"]
    pi_q: float = st["pi_q"]
    r_keys: tuple[str, ...] = st["r_keys"]
    cur_d_keys: tuple[str, ...] = st["cur_d_keys"]
    r_set: set[str] = st["r_set"]
    d_set: set[str] = st["d_set"]
    ordered_r_bk: list[str] = st["ordered_r_bk"]
    ordered_d_bk: list[str] = st["ordered_d_bk"]
    non_echo_d: list[str] = st["non_echo_d"]
    pr_mono: np.ndarray | None = st["pr_mono"]
    pd_ne: np.ndarray | None = st["pd_ne"]
    lock_n: int = st["lock_n"]
    cand_by_key: dict[str, PooledCandidate] = st["cand_by_key"]
    fps_smi_cache: dict[str, Any] = st["fps_smi_cache"]

    bk = result.ranked_keys
    has_ej = bool(extra_judge_scores is not None and extra_judge_scores.get("disc") and extra_judge_scores.get("rtr10"))
    want_j3_emrr = bool(
        has_ej
        and (
            (arm_r_consensus is not None and arm_r_consensus.j3_fmass_beta is not None)
            or (tail_calib is not None and tail_calib.j3_calib is not None)
            or (slot_calib is not None and slot_calib.j3_residual is not None)
        )
    )
    j3_emrr: dict[str, Any] | None = (
        _extract_emrr_j3_arrays(st, signals, arm_d_signals, extra_judge_scores)
        if (want_j3_emrr and extra_judge_scores is not None)
        else None
    )

    prob_map: dict[str, float] = {}
    if config.preserve_within_arm_order:
        assert pr_mono is not None and pd_ne is not None
        # Step G.5 (Batch 15 `[B15-3]`): 1-feature cross-arm 3-judge Hill-formula mass on `R2..R40` (R1 pinned).
        if (
            j3_emrr is not None
            and arm_r_consensus is not None
            and arm_r_consensus.j3_fmass_beta is not None
            and arm_r_consensus.j3_fmass_scale is not None
            and len(pr_mono) >= 3
            and g_eff < (arm_r_consensus.j3_fmass_max_g_eff if arm_r_consensus.j3_fmass_max_g_eff is not None else 0.20)
            and pi_q >= (arm_r_consensus.j3_fmass_min_pi_d if arm_r_consensus.j3_fmass_min_pi_d is not None else 0.03)
        ):
            x2 = extract_arm_r_j3_fmass(j3_emrr)[1:]
            x2_ctr = x2 - float(x2.mean())
            d2 = np.clip(
                (x2_ctr / float(arm_r_consensus.j3_fmass_scale)) * float(arm_r_consensus.j3_fmass_beta), -5.0, 5.0
            )
            s1 = float(pr_mono[1:].sum())
            if s1 > 1e-12:
                pr_mono = pr_mono.copy()
                pr_mono[1:] = pr_mono[1:] * np.exp(d2)
                pr_mono[1:] *= s1 / max(float(pr_mono[1:].sum()), 1e-12)

        # Step H (Batch 9 `[B9-3]`, Batch 15 `[B15-4]`): TailCalib (catalog-blind J3 when active, else B12 fallback).
        r1_is_d = bool(bk and bk[0] in d_set)
        if j3_emrr is not None and tail_calib is not None and tail_calib.j3_calib is not None:
            jc = tail_calib.j3_calib
            if g_eff < jc.max_g_eff and pi_q >= jc.min_pi_d:
                lrk_r = np.log(np.arange(1, len(pr_mono) + 1, dtype=np.float64))
                lrk_d = np.log(np.arange(1, len(pd_ne) + 1, dtype=np.float64))
                qf4 = extract_tail_calib_j3_features(j3_emrr)
                mu4 = np.asarray(jc.model.center, dtype=np.float64)
                sd4 = np.asarray(jc.model.scale, dtype=np.float64)
                w4 = np.asarray(jc.model.coefficients, dtype=np.float64)
                ad = float(jc.a_d_bias) + (float(jc.a_d_r1d) if r1_is_d else 0.0) + float(((qf4 - mu4) / sd4) @ w4)
                ad = float(np.clip(ad, -float(jc.clip_ad), float(jc.clip_ad)))
                pr_mono = pr_mono * np.exp(float(jc.b_r) * lrk_r)
                pd_ne = pd_ne * np.exp(ad + float(jc.b_d) * lrk_d)
        elif tail_calib is not None and g_eff < tail_calib.max_g_eff and pi_q >= tail_calib.min_pi_d:
            lrk_r = np.log(np.arange(1, len(pr_mono) + 1, dtype=np.float64))
            lrk_d = np.log(np.arange(1, len(pd_ne) + 1, dtype=np.float64))
            if tail_calib.mode == "regime_a_r1d":
                reg = _arm_r_regime(result, signals)
                ad_reg = (
                    tail_calib.a_d_db if reg == "db" else (tail_calib.a_d_pc if reg == "pc" else tail_calib.a_d_other)
                )
                ad = ad_reg + (tail_calib.a_d_r1d if r1_is_d else 0.0)
            elif tail_calib.mode == "r1d_a_and_slope":
                ad = tail_calib.a_d_r1d if r1_is_d else 0.0
            else:
                ad = 0.0
            pr_mono = pr_mono * np.exp(tail_calib.damp * tail_calib.b_r * lrk_r)
            pd_ne = pd_ne * np.exp(tail_calib.damp * (ad + tail_calib.b_d * lrk_d))

        for pos_r, k in enumerate(ordered_r_bk):
            prob_map[k] = float(pr_mono[pos_r])
        for pos_d, k in enumerate(non_echo_d):
            prob_map[k] = float(pd_ne[pos_d])
        for k in ordered_d_bk:
            prob_map.setdefault(k, 0.0)
    else:
        for k, p in zip(r_keys, st["pr_arr"], strict=True):
            prob_map[k] = float(p)
        for k, p in zip(cur_d_keys, st["pd_arr"], strict=True):
            prob_map[k] = float(p)

    orig_prob_by_key = dict(zip(bk, result.ranked_probabilities, strict=True))
    locked = list(bk[:lock_n])
    lset = set(locked)

    # Step H.5 (Batch 12 `[B12-4]`, Batch 15 `[B15-2/5]`, Batch 18 `[B18-1..5]`):
    # Slot-PL16 + slot-preserving 2x2 adduct x pi_q 3-judge Arm-R residual (`Slot-PL v3`).
    b12_slot_on = bool(
        slot_calib is not None
        and slot_calib.blend_weight > 0.0
        and g_eff < slot_calib.max_g_eff
        and pi_q >= slot_calib.min_pi_d
    )
    jr_slot = slot_calib.j3_residual if slot_calib is not None else None
    in_b15_gate = bool(
        j3_emrr is not None and jr_slot is not None and g_eff < jr_slot.max_g_eff and pi_q >= jr_slot.min_pi_d
    )
    in_lp_gate = bool(
        j3_emrr is not None
        and jr_slot is not None
        and g_eff < jr_slot.max_g_eff
        and pi_q < jr_slot.min_pi_d
        and ((not has_mh and jr_slot.lp_nmh_model is not None) or (has_mh and jr_slot.lp_mh_model is not None))
    )
    j3_slot_on = in_b15_gate or in_lp_gate
    if (b12_slot_on or j3_slot_on) and slot_calib is not None:
        if b12_slot_on:
            slot_meta, x_slot = extract_slot_calib_features(
                result,
                signals,
                arm_d_signals,
                ordered_r_bk,
                non_echo_d,
                locked,
                r_keys=r_keys,
                d_keys=st["d_keys"],
                cur_d_keys=cur_d_keys,
                s_r=st["s_r"],
                cur_s_d=st["cur_s_d"],
                cand_by_key=cand_by_key,
                columns=slot_calib.columns,
                fps_cache=fps_smi_cache,
                top_other_k=slot_calib.top_other_k,
                tau_r_w=slot_calib.tau_r_w,
                tau_d_w=slot_calib.tau_d_w,
                tau_r_spec=slot_calib.tau_r_spec,
            )
        else:
            slot_meta = [(k, False, j) for j, k in enumerate(ordered_r_bk) if k not in lset] + [
                (k, True, j) for j, k in enumerate(non_echo_d) if k not in lset
            ]
            x_slot = None
        if len(slot_meta) >= 2:
            p_cur = np.asarray([prob_map[m[0]] for m in slot_meta], dtype=np.float64)
            p_sum = float(p_cur.sum())
            if p_sum > 1e-12:
                p_norm = p_cur / p_sum
                if b12_slot_on and x_slot is not None:
                    log_p_norm = np.log(np.maximum(p_norm, 1e-9))
                    z_slot = score_slot_calib(x_slot, slot_calib)
                    if slot_calib.preserve_arm_r_order:
                        is_r_mask = np.asarray([not m[1] for m in slot_meta], dtype=bool)
                        if is_r_mask.any():
                            z_slot = z_slot.copy()
                            z_slot[is_r_mask] = float(z_slot[is_r_mask].mean())
                    logits = log_p_norm + z_slot
                    logits = logits - float(logits.max())
                    ex = np.exp(logits)
                    p_slot = ex / max(float(ex.sum()), 1e-12)
                    b_slot = float(slot_calib.blend_weight)
                    p_blend = (1.0 - b_slot) * p_norm + b_slot * p_slot
                else:
                    p_blend = p_norm

                p_final = p_blend
                if j3_slot_on and jr_slot is not None and j3_emrr is not None and extra_judge_scores is not None:
                    r_libs = j3_emrr["r_libs"]
                    mask_r = np.asarray(
                        [
                            (not m[1]) and m[2] < len(r_libs) and r_libs[m[2]] < jr_slot.max_cand_library
                            for m in slot_meta
                        ],
                        dtype=bool,
                    )
                    if int(mask_r.sum()) >= 2:
                        msum = float(p_blend[mask_r].sum())
                        if msum > 1e-12:
                            r_apos = np.asarray(
                                [slot_meta[j][2] for j in range(len(slot_meta)) if mask_r[j]], dtype=np.int64
                            )
                            use_slot_pres = bool(jr_slot.slot_preserving)
                            if in_b15_gate:
                                od = extract_union_orth_disc(j3_emrr, slot_meta)
                                od_r = od[mask_r]
                                od_r = np.where(np.isfinite(od_r), od_r, float(jr_slot.center))
                                z_r = np.clip(
                                    ((od_r - float(jr_slot.center)) / float(jr_slot.scale)) * float(jr_slot.beta),
                                    -float(jr_slot.clip_z),
                                    float(jr_slot.clip_z),
                                )
                                lg_r = np.log(np.maximum(p_blend[mask_r], 1e-9)) + float(jr_slot.scale_r) * z_r
                                sub = jr_slot.b15_mh_model if has_mh else jr_slot.b15_nmh_model
                                if sub is not None:
                                    fd = extract_slot_arm_r_v3_features(
                                        st,
                                        j3_emrr,
                                        signals,
                                        arm_d_signals,
                                        extra_judge_scores,
                                        need_cols=set(sub.columns),
                                    )
                                    lg_r = _apply_slot_j3_submodel(lg_r, fd, r_apos, sub)
                            else:
                                sub = jr_slot.lp_mh_model if has_mh else jr_slot.lp_nmh_model
                                assert sub is not None
                                lg_r = np.log(np.maximum(p_blend[mask_r], 1e-9))
                                fd = extract_slot_arm_r_v3_features(
                                    st,
                                    j3_emrr,
                                    signals,
                                    arm_d_signals,
                                    extra_judge_scores,
                                    need_cols=set(sub.columns),
                                )
                                lg_r = _apply_slot_j3_submodel(lg_r, fd, r_apos, sub)
                                use_slot_pres = True

                            p_final = p_blend.copy()
                            if use_slot_pres:
                                idx_r = np.where(mask_r)[0]
                                slots = np.sort(p_blend[mask_r])[::-1]
                                ord_r = np.argsort(-lg_r, kind="mergesort")
                                p_final[idx_r[ord_r]] = slots
                            else:
                                ex_r = np.exp(lg_r - float(lg_r.max()))
                                p_final[mask_r] = msum * (ex_r / max(float(ex_r.sum()), 1e-12))

                for q, (k_rem, _, _) in enumerate(slot_meta):
                    prob_map[k_rem] = float(p_sum * p_final[q])

    rem_r = [(k, prob_map[k], 0, idx) for idx, k in enumerate(ordered_r_bk) if k not in lset]
    rem_d = [(k, prob_map[k], 1, idx) for idx, k in enumerate(ordered_d_bk) if k not in lset]
    rem = rem_r + rem_d

    # Step I (Batch 6 `[B6-3]`, Batch 17 `[B17-3..4]`): Soft / Two-Tier Arm-D Morgan2 structural-diversity discount.
    thr_r = config.diversity_tanimoto_threshold
    alp_r = config.diversity_alpha
    alp_d1 = config.diversity_alpha_d if config.diversity_alpha_d is not None else alp_r
    thr_d2 = config.diversity_tanimoto_threshold_d2
    alp_d2 = config.diversity_alpha_d2
    has_div = bool((alp_r > 0.0 and thr_r > 0.0) or (alp_d1 > 0.0 and thr_r > 0.0) or (alp_d2 > 0.0 and thr_d2 > 0.0))
    if has_div:
        fps: dict[str, Any] = {}
        for k in (*locked, *(t[0] for t in rem)):
            smi = _resolve_candidate_smiles(
                cand_by_key.get(k), is_arm_r=(k in r_set), signals=signals, arm_d_signals=arm_d_signals
            )
            if not smi:
                continue
            if smi in fps_smi_cache:
                fp = fps_smi_cache[smi]
            else:
                fp = morgan2_fingerprint(smi)
                fps_smi_cache[smi] = fp
            if fp is not None:
                fps[k] = fp
        selected = list(locked)
        sel_fps = [fps[k] for k in selected if k in fps]
        max_sim = {
            k: (max(DataStructs.BulkTanimotoSimilarity(fps[k], sel_fps)) if (k in fps and sel_fps) else 0.0)
            for k, _, _, _ in rem
        }
        target_len = min(25, len(selected) + len(rem))
        mult_r = 1.0 - alp_r
        mult_d1 = 1.0 - alp_d1
        mult_d2 = 1.0 - alp_d2

        def _div_mult(rarm: int, sim: float) -> float:
            if rarm == 0:
                return mult_r if (alp_r > 0.0 and thr_r > 0.0 and sim >= thr_r) else 1.0
            if alp_d2 > 0.0 and thr_d2 > 0.0 and sim >= thr_d2:
                return mult_d2
            if alp_d1 > 0.0 and thr_r > 0.0 and sim >= thr_r:
                return mult_d1
            return 1.0

        while len(selected) < target_len and rem:
            bi = min(
                range(len(rem)),
                key=lambda j: (
                    -(rem[j][1] * _div_mult(rem[j][2], max_sim[rem[j][0]])),
                    rem[j][2],
                    rem[j][3],
                ),
            )
            kp = rem.pop(bi)[0]
            selected.append(kp)
            if kp in fps:
                rfps = [fps[t[0]] for t in rem if t[0] in fps]
                if rfps:
                    sims = DataStructs.BulkTanimotoSimilarity(fps[kp], rfps)
                    js = 0
                    for t in rem:
                        if t[0] in fps:
                            if sims[js] > max_sim[t[0]]:
                                max_sim[t[0]] = sims[js]
                            js += 1
    else:
        rem.sort(key=lambda t: (-t[1], t[2], t[3]))
        selected = list(dict.fromkeys((*locked, *(t[0] for t in rem))))[:25]

    # Step J (Batch 9 `[B9-5]`): Surgical T3 Arm-D tail reserve (replace only Arm-R slots > min_d_tail_replace_after).
    if config.min_d_tail > 0 and pi_q >= config.min_d_tail_min_pi and g_eff < config.min_d_tail_max_g:
        n_d_sel = sum(1 for k in selected if k in d_set)
        need = config.min_d_tail - n_d_sel
        if need > 0:
            sel_set = set(selected)
            add_d = [k for k in non_echo_d if k not in sel_set][:need]
            if add_d:
                r_pos = [
                    pos
                    for pos in range(len(selected) - 1, config.min_d_tail_replace_after - 1, -1)
                    if selected[pos] in r_set
                ]
                if config.stable_reserve:
                    # Keep the same insertions and evictions. Give the best available
                    # writer the earliest of the chosen seats, even if space runs out.
                    r_pos = sorted(r_pos[: len(add_d)])
                for k_add, pos_rep in zip(add_d, r_pos, strict=False):
                    selected[pos_rep] = k_add

    merged_keys = list(dict.fromkeys((*selected, *bk)))[:25]
    new_flags = tuple(k in d_set for k in merged_keys)
    return result.model_copy(
        update={
            "ranked_candidates": tuple(cand_by_key[k] for k in merged_keys),
            "ranked_keys": tuple(merged_keys),
            "ranked_is_arm_d": new_flags,
            "ranked_probabilities": tuple(prob_map.get(k, orig_prob_by_key.get(k, 0.0)) for k in merged_keys),
            "arm_d_in_top5": sum(new_flags[:5]),
            "arm_d_in_top20": sum(new_flags[:20]),
            "arm_d_in_top25": sum(new_flags[:25]),
            "tier_reason": f"{result.tier_reason},neon_emrr",
        }
    )


def _zscore_finite(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Query-normalize finite entries to zero mean / unit std, mapping non-finite entries to neutral 0.0."""
    arr = np.asarray(values, dtype=np.float64)
    fin = np.isfinite(arr)
    if int(fin.sum()) < 2:
        return np.zeros_like(arr)
    mu = float(arr[fin].mean())
    sd = float(arr[fin].std())
    if sd <= 1e-6:
        return np.zeros_like(arr)
    out = np.zeros_like(arr)
    out[fin] = (arr[fin] - mu) / sd
    return out


def _lookup_extra_judge_net(
    judge_map: Mapping[str, tuple[float, float]],
    cand: PooledCandidate,
    sig: RetrievalSignals | NeonArmDSignals | None = None,
) -> float:
    """Resolve candidate `(dec_spectra, dec_net)` from live or offline `extra_judge_scores[alias]`."""
    real_smi = getattr(sig, "smiles", "") if sig is not None else ""
    pair = judge_map.get(real_smi) if real_smi else None
    if pair is None:
        pair = judge_map.get(cand.smiles)
    if pair is None:
        pair = judge_map.get(cand.structure_key)
    if pair is None or len(pair) < 2:
        return math.nan
    return _finite(pair[1])


def _aggregate_judge_z(
    extra_zs: list[np.ndarray],
    fp4_z: np.ndarray,
    agg: Literal["min_extra", "mean_extra", "min_all3", "mean_all3"],
) -> np.ndarray:
    if agg == "mean_extra":
        return np.mean(extra_zs, axis=0)
    if agg == "min_extra":
        return np.min(extra_zs, axis=0)
    all_zs = [fp4_z, *extra_zs]
    if agg == "min_all3":
        return np.min(all_zs, axis=0)
    return np.mean(all_zs, axis=0)


def _extract_r1_mh_j3_features(
    arm_r: Sequence[PooledCandidate],
    r_sigs: Sequence[RetrievalSignals | None],
    r_smis: Sequence[str],
    extra_judge_scores: Mapping[str, Mapping[str, tuple[float, float]]],
    dz: np.ndarray,
    rz: np.ndarray,
    fp4_r_z: np.ndarray,
    *,
    fps_cache: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute `(r_cl80_m_j3, wf_f_ex_s)` for `[B16-1]` MH-only R1 2f PL residual (zero extra RDKit parses)."""
    n_r = len(arm_r)
    r_fps: list[Any] = [None] * n_r
    r_forms: list[str] = [""] * n_r
    valid_idx: list[int] = []
    valid_fps: list[Any] = []
    for j, smi in enumerate(r_smis):
        if not smi:
            continue
        fp, fm = morgan2_fp_and_formula(smi)
        if fps_cache is not None and smi not in fps_cache:
            fps_cache[smi] = fp
        r_fps[j] = fp
        r_forms[j] = fm
        if fp is not None:
            valid_idx.append(j)
            valid_fps.append(fp)

    disc_map = extra_judge_scores["disc"]
    rtr_map = extra_judge_scores["rtr10"]
    d_sp = np.asarray([_lookup_extra_judge_pair(disc_map, c, s)[0] for c, s in zip(arm_r, r_sigs, strict=True)])
    r_sp = np.asarray([_lookup_extra_judge_pair(rtr_map, c, s)[0] for c, s in zip(arm_r, r_sigs, strict=True)])

    def _wf_centered(vals: np.ndarray) -> np.ndarray:
        out = np.zeros(n_r, dtype=np.float64)
        by_f: dict[str, list[int]] = {}
        for j, fm in enumerate(r_forms):
            if fm:
                by_f.setdefault(fm, []).append(j)
        for idxs in by_f.values():
            fin = [j for j in idxs if math.isfinite(vals[j])]
            if len(fin) < 2:
                continue
            wf = _win_frac(vals[fin]) - 0.5
            for k_i, j in enumerate(fin):
                out[j] = float(wf[k_i])
        return out

    wf_avg = 0.5 * (_wf_centered(d_sp) + _wf_centered(r_sp))
    j3_val = 0.5 * (dz + rz) + 0.25 * fp4_r_z
    cl80 = np.zeros(n_r, dtype=np.float64)
    if len(valid_idx) >= 2:
        for pos_a, ja in enumerate(valid_idx):
            if not math.isfinite(j3_val[ja]):
                continue
            sims = DataStructs.BulkTanimotoSimilarity(valid_fps[pos_a], valid_fps)
            nbr_sum = 0.0
            nbr_cnt = 0
            for pos_b, sim in enumerate(sims):
                if pos_b != pos_a and sim >= 0.80:
                    jb = valid_idx[pos_b]
                    if math.isfinite(j3_val[jb]):
                        nbr_sum += float(j3_val[jb])
                        nbr_cnt += 1
            if nbr_cnt > 0:
                cl80[ja] = float(j3_val[ja]) - (nbr_sum / float(nbr_cnt))
    return np.column_stack([cl80, wf_avg])


def apply_extra_judge_reorder(
    result: WideV6ArbitratorResult,
    signals: Mapping[str, RetrievalSignals],
    arm_d_signals: Mapping[str, NeonArmDSignals] | None,
    extra_judge_scores: Mapping[str, Mapping[str, tuple[float, float]]],
    spec: ExtraJudgeReorderSpec,
    *,
    arm_r_consensus: ArmRConsensusSpec | None = None,
    has_mh: bool = True,
    fps_cache: dict[str, Any] | None = None,
    false_lib_gate: FalseLibraryGateSpec | None = None,
    false_lib_gate_classifier: BinaryClassifier | None = None,
    _g_cal_out: list[float | None] | None = None,
) -> WideV6ArbitratorResult:
    """Apply guarded slot-preserving 3-judge orthogonal within-arm reordering (`S116`, `[B13]`, `[B14]`, `[B16]`)."""
    active_aliases = tuple(a for a in spec.aliases if extra_judge_scores.get(a))
    if not active_aliases:
        return result

    union = result.union
    n_r = len(union.arm_r)
    n_d = len(union.arm_d)

    # 1. Arm R: strictly non-library guarded, slot-preserving reorder using query-z-normalized `dec_net`.
    if (
        n_r >= 2
        and spec.alpha_arm_r > 0.0
        and len(result.s_r) == n_r
        and bool(np.all(np.isfinite(result.s_r)))
        and float(result.g_v5) < spec.max_g_v5_arm_r
    ):
        r0 = union.arm_r[0]
        r0_sig = signals.get(r0.smiles)
        r0_lib = _finite(r0_sig.library_score) if r0_sig is not None else _finite(r0.library_score)
        r0_lib = r0_lib if math.isfinite(r0_lib) else 0.0
        if float(result.max_lib) < spec.max_lib_arm_r and r0_lib < spec.max_r0_lib_arm_r:
            r_sigs = [signals.get(c.smiles) for c in union.arm_r]
            s_r_arr = np.asarray(result.s_r, dtype=np.float64)
            z_by_alias = {
                a: _zscore_finite(
                    [
                        _lookup_extra_judge_net(extra_judge_scores[a], c, s)
                        for c, s in zip(union.arm_r, r_sigs, strict=True)
                    ]
                )
                for a in active_aliases
            }
            extra_r_zs = [z_by_alias[a] for a in active_aliases]
            fp4_r_z = _zscore_finite([_finite(s.dec_net) if s is not None else math.nan for s in r_sigs])
            delta_r = _aggregate_judge_z(extra_r_zs, fp4_r_z, spec.arm_r_agg)
            s_r_new = s_r_arr + spec.alpha_arm_r * delta_r
            base_ord = sorted(range(n_r), key=lambda j: (-float(s_r_new[j]), j))

            # Batch 13 (`[B13-2]`) & Batch 16 (`[B16-1]`): Adduct-aware non-MH rtr10 + C1-5f + MH 2f PL R1 selection.
            if spec.r1_c1_lam is not None or spec.nonmh_w_rtr is not None or spec.r1_mh_j3_model is not None:
                if (
                    not has_mh
                    and spec.nonmh_w_min is not None
                    and spec.nonmh_w_rtr is not None
                    and "rtr10" in z_by_alias
                ):
                    r1_j3 = float(spec.nonmh_w_min) * delta_r + float(spec.nonmh_w_rtr) * z_by_alias["rtr10"]
                else:
                    r1_j3 = spec.alpha_arm_r * delta_r
                arm_d = union.arm_d
                r_smis: list[str] | None = None
                if (
                    spec.r1_c1_lam is not None
                    and spec.r1_c1_lam > 0.0
                    and arm_r_consensus is not None
                    and len(arm_d) >= 1
                    and len(result.s_d) == len(arm_d)
                    and bool(np.all(np.isfinite(result.s_d)))
                ):
                    r_smis = [
                        _resolve_candidate_smiles(c, is_arm_r=True, signals=signals, arm_d_signals=arm_d_signals)
                        for c in union.arm_r
                    ]
                    d_smis = [
                        _resolve_candidate_smiles(c, is_arm_r=False, signals=signals, arm_d_signals=arm_d_signals)
                        for c in arm_d
                    ]
                    d_echo = np.asarray([bool(c.is_cbw_echo) for c in arm_d], dtype=bool)
                    c1_mat = extract_arm_r_consensus_features(
                        r_smis,
                        s_r_arr,
                        d_smis,
                        np.asarray(result.s_d, dtype=np.float64),
                        d_echo,
                        fps_cache=fps_cache,
                        top_d_k=arm_r_consensus.top_d_k,
                        tau_r_w=arm_r_consensus.tau_r_w,
                        tau_d_w=arm_r_consensus.tau_d_w,
                    )
                    c1_sc = score_arm_r_consensus(c1_mat, arm_r_consensus)
                else:
                    c1_sc = np.zeros(n_r, dtype=np.float64)
                r1_sn = s_r_arr + r1_j3 + (float(spec.r1_c1_lam) if spec.r1_c1_lam is not None else 0.0) * c1_sc
                if spec.r1_mh_j3_model is not None and has_mh and "disc" in z_by_alias and "rtr10" in z_by_alias:
                    if r_smis is None:
                        r_smis = [
                            _resolve_candidate_smiles(c, is_arm_r=True, signals=signals, arm_d_signals=arm_d_signals)
                            for c in union.arm_r
                        ]
                    x_r1 = _extract_r1_mh_j3_features(
                        union.arm_r,
                        r_sigs,
                        r_smis,
                        extra_judge_scores,
                        z_by_alias["disc"],
                        z_by_alias["rtr10"],
                        fp4_r_z,
                        fps_cache=fps_cache,
                    )
                    mu_b1 = np.asarray(spec.r1_mh_j3_model.center, dtype=np.float64)
                    sd_b1 = np.asarray(spec.r1_mh_j3_model.scale, dtype=np.float64)
                    w_b1 = np.asarray(spec.r1_mh_j3_model.coefficients, dtype=np.float64)
                    x_b1 = np.clip((np.where(np.isfinite(x_r1), x_r1, mu_b1) - mu_b1) / sd_b1, -5.0, 5.0)
                    r1_sn = r1_sn + x_b1 @ w_b1
                top_j = int(sorted(range(n_r), key=lambda j: (-float(r1_sn[j]), j))[0])
            else:
                top_j = base_ord[0]

            # Batch 13 (`[B13-1]`): R1 hallucination outlier guard (reverts R1 only; keeps 2..N_R in J3 order).
            if top_j != 0 and (spec.r1_guard_min_ds_r is not None or spec.r1_guard_min_dfg is not None):
                bad_dsr = (
                    spec.r1_guard_min_ds_r is not None and float(s_r_arr[top_j] - s_r_arr[0]) < spec.r1_guard_min_ds_r
                )
                fg0 = _finite(r_sigs[0].fragment_explanation) if r_sigs[0] is not None else math.nan
                fgj = _finite(r_sigs[top_j].fragment_explanation) if r_sigs[top_j] is not None else math.nan
                bad_dfg = (
                    spec.r1_guard_min_dfg is not None
                    and math.isfinite(fg0)
                    and math.isfinite(fgj)
                    and float(fgj - fg0) < spec.r1_guard_min_dfg
                )
                if bad_dsr or bad_dfg:
                    top_j = 0

            order_r = [top_j, *(j for j in base_ord if j != top_j)] if top_j != base_ord[0] else base_ord
            if order_r != list(range(n_r)):
                new_arm_r = tuple(union.arm_r[j] for j in order_r)
                new_r_keys = tuple(union.connectivity_keys[j] for j in order_r)
                new_u_cands = (*new_arm_r, *union.arm_d)
                new_u_keys = (*new_r_keys, *union.connectivity_keys[n_r:])
                new_union = union.model_copy(
                    update={
                        "arm_r": new_arm_r,
                        "candidates": new_u_cands,
                        "connectivity_keys": new_u_keys,
                    }
                )
                new_s_c1 = (
                    np.asarray(result.s_c1, dtype=np.float64)[order_r] if len(result.s_c1) == n_r else result.s_c1
                )
                cand_by_key = dict(zip(new_u_keys, new_u_cands, strict=True))
                rk_keys = list(result.ranked_keys)
                rk_cands = list(result.ranked_candidates)
                r_slots = [idx for idx, is_d in enumerate(result.ranked_is_arm_d) if not is_d]
                for slot_pos, new_k in zip(r_slots, new_r_keys, strict=False):
                    rk_keys[slot_pos] = new_k
                    rk_cands[slot_pos] = cand_by_key[new_k]
                result = result.model_copy(
                    update={
                        "union": new_union,
                        "s_c1": new_s_c1,
                        "ranked_keys": tuple(rk_keys),
                        "ranked_candidates": tuple(rk_cands),
                        "tier_reason": f"{result.tier_reason},s116_arm_r_j3",
                    }
                )
                union = result.union

        # Batch 16 (`[B16-2]`): `g_cal`-gated strict R1-ONLY Arm-R 3-Judge unlock on false-lib queries.
        elif (
            spec.r1_unlock_max_g_cal is not None
            and float(result.max_lib) >= spec.max_lib_arm_r
            and r0_lib < (spec.r1_unlock_max_r0_lib if spec.r1_unlock_max_r0_lib is not None else 0.05)
            and false_lib_gate is not None
            and false_lib_gate_classifier is not None
            and "disc" in active_aliases
            and "rtr10" in active_aliases
        ):
            g_cal_pre = score_false_lib_gate(result, signals, false_lib_gate, false_lib_gate_classifier)
            swapped_r1 = False
            if math.isfinite(g_cal_pre) and g_cal_pre < spec.r1_unlock_max_g_cal:
                r_sigs = [signals.get(c.smiles) for c in union.arm_r]
                s_r_arr = np.asarray(result.s_r, dtype=np.float64)
                r_libs = np.asarray(
                    [
                        _finite(s.library_score) if s is not None else _finite(c.library_score)
                        for c, s in zip(union.arm_r, r_sigs, strict=True)
                    ],
                    dtype=np.float64,
                )
                r_libs = np.where(np.isfinite(r_libs), r_libs, 0.0)
                dz = _zscore_finite(
                    [
                        _lookup_extra_judge_net(extra_judge_scores["disc"], c, s)
                        for c, s in zip(union.arm_r, r_sigs, strict=True)
                    ]
                )
                rz = _zscore_finite(
                    [
                        _lookup_extra_judge_net(extra_judge_scores["rtr10"], c, s)
                        for c, s in zip(union.arm_r, r_sigs, strict=True)
                    ]
                )
                dr = np.minimum(dz, rz)
                r1_j3 = (
                    float(spec.nonmh_w_min) * dr + float(spec.nonmh_w_rtr) * rz
                    if (not has_mh and spec.nonmh_w_min is not None and spec.nonmh_w_rtr is not None)
                    else spec.alpha_arm_r * dr
                )
                r1_sn = s_r_arr + r1_j3
                top_j = int(sorted(range(n_r), key=lambda j: (-float(r1_sn[j]), j))[0])
                max_cand_lib = spec.r1_unlock_max_r0_lib if spec.r1_unlock_max_r0_lib is not None else 0.05
                if top_j != 0 and r_libs[top_j] < max_cand_lib:
                    fg0 = _finite(r_sigs[0].fragment_explanation) if r_sigs[0] is not None else math.nan
                    fgj = _finite(r_sigs[top_j].fragment_explanation) if r_sigs[top_j] is not None else math.nan
                    ez_v = (
                        float(rz[top_j] - rz[0])
                        if not has_mh
                        else min(float(dz[top_j] - dz[0]), float(rz[top_j] - rz[0]))
                    )
                    min_dsr = spec.r1_unlock_min_ds_r if spec.r1_unlock_min_ds_r is not None else -0.30
                    min_dfg = spec.r1_unlock_min_dfg if spec.r1_unlock_min_dfg is not None else -0.05
                    min_ez = spec.r1_unlock_min_ez if spec.r1_unlock_min_ez is not None else 0.50
                    ok_dsr = float(s_r_arr[top_j] - s_r_arr[0]) >= min_dsr
                    ok_dfg = (not (math.isfinite(fg0) and math.isfinite(fgj))) or float(fgj - fg0) >= min_dfg
                    if ok_dsr and ok_dfg and ez_v >= min_ez:
                        order_r = [top_j, *(j for j in range(n_r) if j != top_j)]
                        new_arm_r = tuple(union.arm_r[j] for j in order_r)
                        new_r_keys = tuple(union.connectivity_keys[j] for j in order_r)
                        new_u_cands = (*new_arm_r, *union.arm_d)
                        new_u_keys = (*new_r_keys, *union.connectivity_keys[n_r:])
                        new_union = union.model_copy(
                            update={
                                "arm_r": new_arm_r,
                                "candidates": new_u_cands,
                                "connectivity_keys": new_u_keys,
                            }
                        )
                        new_s_c1 = (
                            np.asarray(result.s_c1, dtype=np.float64)[order_r]
                            if len(result.s_c1) == n_r
                            else result.s_c1
                        )
                        cand_by_key = dict(zip(new_u_keys, new_u_cands, strict=True))
                        rk_keys = list(result.ranked_keys)
                        rk_cands = list(result.ranked_candidates)
                        r_slots = [idx for idx, is_d in enumerate(result.ranked_is_arm_d) if not is_d]
                        for slot_pos, new_k in zip(r_slots, new_r_keys, strict=False):
                            rk_keys[slot_pos] = new_k
                            rk_cands[slot_pos] = cand_by_key[new_k]
                        result = result.model_copy(
                            update={
                                "union": new_union,
                                "s_c1": new_s_c1,
                                "ranked_keys": tuple(rk_keys),
                                "ranked_candidates": tuple(rk_cands),
                                "tier_reason": f"{result.tier_reason},b16_arm_r_r1_unlock",
                            }
                        )
                        union = result.union
                        swapped_r1 = True
            if _g_cal_out is not None and not swapped_r1:
                _g_cal_out.append(g_cal_pre)

    # 2. Arm D (`D2..D_end`): pin `D1` at index 0, keep CBW echoes below non-echoes, refine `2..25`.
    if n_d >= 3 and spec.alpha_arm_d > 0.0 and len(result.s_d) == n_d and bool(np.all(np.isfinite(result.s_d))):
        d_sigs_resolved = [
            (arm_d_signals.get(c.smiles) or arm_d_signals.get(c.structure_key)) if arm_d_signals is not None else None
            for c in union.arm_d
        ]
        extra_d_zs = [
            _zscore_finite(
                [
                    _lookup_extra_judge_net(extra_judge_scores[a], c, ds)
                    for c, ds in zip(union.arm_d, d_sigs_resolved, strict=True)
                ]
            )
            for a in active_aliases
        ]
        fp4_d_z = _zscore_finite([_finite(c.decoder_score) - _finite(c.decoder_formula_score) for c in union.arm_d])
        delta_d = _aggregate_judge_z(extra_d_zs, fp4_d_z, spec.arm_d_agg)
        s_d_new = np.asarray(result.s_d, dtype=np.float64) + spec.alpha_arm_d * delta_d
        echo = [bool(c.is_cbw_echo) for c in union.arm_d]
        sub_order = sorted(range(1, n_d), key=lambda j: (echo[j], -float(s_d_new[j]), j))
        order_d = [0, *sub_order]
        if order_d != list(range(n_d)):
            new_arm_d = tuple(union.arm_d[j] for j in order_d)
            new_d_keys = tuple(union.connectivity_keys[n_r + j] for j in order_d)
            new_u_cands = (*union.arm_r, *new_arm_d)
            new_u_keys = (*union.connectivity_keys[:n_r], *new_d_keys)
            new_union = union.model_copy(
                update={
                    "arm_d": new_arm_d,
                    "candidates": new_u_cands,
                    "connectivity_keys": new_u_keys,
                }
            )
            cand_by_key = dict(zip(new_u_keys, new_u_cands, strict=True))
            rk_keys = list(result.ranked_keys)
            rk_cands = list(result.ranked_candidates)
            d_slots = [idx for idx, is_d in enumerate(result.ranked_is_arm_d) if is_d]
            for slot_pos, new_k in zip(d_slots, new_d_keys, strict=False):
                rk_keys[slot_pos] = new_k
                rk_cands[slot_pos] = cand_by_key[new_k]
            upd_d: dict[str, Any] = {
                "union": new_union,
                "ranked_keys": tuple(rk_keys),
                "ranked_candidates": tuple(rk_cands),
                "tier_reason": f"{result.tier_reason},s116_arm_d_j3",
            }
            if spec.permute_s_d:
                upd_d["s_d"] = np.asarray(result.s_d, dtype=np.float64)[order_d]
            result = result.model_copy(update=upd_d)

    return result


class NeonFusionRuntime:
    """Stateless, fork-safe serving runtime for `NeonFusionSpec` (Batches 1-12+ / NeonFusion-V2)."""

    def __init__(self, spec: NeonFusionSpec):
        self.spec = spec
        self.false_lib_gate_classifier = (
            build_classifier(spec.false_lib_gate.model) if spec.false_lib_gate is not None else None
        )
        self.vote_classifier = build_classifier(spec.vote_model)
        self.tier1_duel_classifier = (
            PairClassifier(spec.tier1_duel_model) if spec.tier1_duel_model is not None else None
        )
        self.pi_d_cal = CalibratedPiD(spec.pi_d_cal) if spec.pi_d_cal is not None else None
        self.direct_d1_cal = (
            CalibratedThreeView(spec.direct_leader_anchor.d1_model) if spec.direct_leader_anchor is not None else None
        )
        self.direct_r1_cal = (
            CalibratedThreeView(spec.direct_leader_anchor.r1_model) if spec.direct_leader_anchor is not None else None
        )
        self.arm_d_emrr_scorer = ArmDEmrrScorer(spec.arm_d_emrr_scorer) if spec.arm_d_emrr_scorer is not None else None
        self.arm_d_rerank_classifier = (
            build_classifier(spec.arm_d_rerank.model) if spec.arm_d_rerank is not None else None
        )
        self.arm_r_classifier = build_classifier(spec.arm_r_leg.model) if spec.arm_r_leg is not None else None

    def predict_calibrated_pi_d(
        self,
        result: WideV6ArbitratorResult,
        signals: Mapping[str, RetrievalSignals],
        arm_d_signals: Mapping[str, NeonArmDSignals] | NeonArmDSignals | None = None,
    ) -> float:
        if self.pi_d_cal is None:
            return float(result.pi_d)
        d1_sig = _resolve_d1_signal(result, arm_d_signals)
        cols = self.pi_d_cal.spec.columns
        if cols == PI_D_CAL_COLUMNS:
            row = pi_d_cal_features(
                result,
                signals,
                d1_sig,
                use_unified_fg2_mean=self.spec.vote_config.use_unified_fg2_mean,
            )
        elif cols in _VOTE_SCHEMAS:
            row = neon_vote_features(
                result,
                signals,
                d1_sig,
                columns=cols,
                use_unified_fg2_mean=self.spec.vote_config.use_unified_fg2_mean,
            )
        else:
            raise ValueError(f"Unsupported CalibratedPiDSpec columns: {cols[:4]}")
        r0_lib: float | None = None
        if result.union.arm_r:
            r0_sig = signals.get(result.union.arm_r[0].smiles)
            r0_lib = (
                _finite(r0_sig.library_score) if r0_sig is not None else _finite(result.union.arm_r[0].library_score)
            )
        return self.pi_d_cal.predict_pi_d(row, r1_lib=r0_lib)

    def apply_pre_emrr(
        self,
        result: WideV6ArbitratorResult,
        signals: Mapping[str, RetrievalSignals],
        selector_smiles: Sequence[str] = (),
        *,
        arm_d_signals: Mapping[str, NeonArmDSignals] | None = None,
        extra_judge_scores: Mapping[str, Mapping[str, tuple[float, float]]] | None = None,
        has_mh: bool = True,
        _vote_row_cache: dict[tuple[Any, ...], np.ndarray] | None = None,
        _fps_cache: dict[str, Any] | None = None,
        _arm_d_j3_cache: dict[str, Any] | None = None,
    ) -> tuple[WideV6ArbitratorResult, float | None]:
        """Run extra-judge -> false-lib -> Arm-D -> head -> recovery -> NeonVote -> B10/B13/B16 R1 -> Arm-R SelR1."""
        cfg_v = self.spec.vote_config
        cfg_h = self.spec.head
        vote_cols = self.spec.vote_model.columns
        prefetch_77 = bool(
            vote_cols == NEON_B5_VOTE_COLUMNS
            and (
                (self.pi_d_cal is not None and self.pi_d_cal.spec.columns == NEON_B5_PID_COLUMNS)
                or (self.direct_d1_cal is not None and self.direct_d1_cal.spec.model.columns == NEON_B5_PID_COLUMNS)
            )
        )

        # S116 + Batch 13 `[B13-1..2]` + Batch 16 `[B16-1..2]`: guarded 3-judge orthogonal within-arm reordering.
        g_cal_pre_box: list[float | None] = []
        if self.spec.extra_judge_reorder is not None and extra_judge_scores:
            result = apply_extra_judge_reorder(
                result,
                signals,
                arm_d_signals,
                extra_judge_scores,
                self.spec.extra_judge_reorder,
                arm_r_consensus=self.spec.arm_r_consensus,
                has_mh=has_mh,
                fps_cache=_fps_cache,
                false_lib_gate=self.spec.false_lib_gate,
                false_lib_gate_classifier=self.false_lib_gate_classifier,
                _g_cal_out=g_cal_pre_box,
            )

        # Batch 4/7/10 `[B4-1]`, `[B7-1]`, `[B10-4]`: calibrated `g_cal` + one-sided veto `min(old_g_v5, g_cal)`.
        g_cal: float | None = g_cal_pre_box[0] if g_cal_pre_box else None
        anc = self.spec.direct_leader_anchor
        if self.spec.false_lib_gate is not None and self.false_lib_gate_classifier is not None:
            need_g_cal = bool(
                cfg_v.false_lib_gate_unlock_threshold is not None
                or (self.spec.emrr is not None and self.spec.emrr.joint_bayes_r1_false_lib_unlock_threshold is not None)
                or (
                    anc is not None
                    and (
                        anc.rescue_min_margin is not None
                        or anc.vote_j3_min_vmean is not None
                        or anc.direct_j3_enable
                        or anc.vote_j3_nonmh_min_dr_net is not None
                    )
                )
            )
            if need_g_cal and g_cal is None:
                g_cal = score_false_lib_gate(result, signals, self.spec.false_lib_gate, self.false_lib_gate_classifier)
            result = apply_false_lib_gate(
                result,
                signals,
                self.spec.false_lib_gate,
                self.false_lib_gate_classifier,
                g_cal_override=g_cal,
            )

        # Optional `[B2-4]`/`[B4-2]`/`[B11-2]`/`[B13-3]`/`[B16-4]` within-Arm-D leader swap (`D1 vs D2..D5`).
        if (
            self.spec.arm_d_rerank is not None
            and self.arm_d_rerank_classifier is not None
            and arm_d_signals is not None
        ):
            result = apply_within_arm_d_rerank(
                result,
                signals,
                arm_d_signals,
                self.spec.arm_d_rerank,
                self.arm_d_rerank_classifier,
                arm_d_emrr_scorer=self.arm_d_emrr_scorer,
                extra_judge_scores=extra_judge_scores,
                _arm_d_j3_cache=_arm_d_j3_cache,
            )

        d1_signals = _resolve_d1_signal(result, arm_d_signals)

        # Pre-head checks for Tier-2 single-writer (`[B1-4]`) and Tier-1 vetoes (`[B2-5]`, `[B4-4]`, `[B7-3]`).
        tier2_1w_ok = False
        tier1_duel_vetoed = False
        tier1_head_vetoed = False
        has_both_arms = bool(
            result.union.arm_r and result.union.arm_d and all(c.smiles in signals for c in result.union.arm_r)
        )
        if has_both_arms:
            d0 = result.union.arm_d[0]
            if (
                result.tier == 2
                and cfg_h.tier2_require_both_writers
                and cfg_v.tier2_single_writer_threshold is not None
                and (d0.in_wr1 or d0.in_fp4)
                and not (d0.in_wr1 and d0.in_fp4)
                and d0.is_cbw_echo is False
            ):
                feat = _cached_vote_row(
                    result,
                    signals,
                    d1_signals,
                    columns=vote_cols,
                    use_unified_fg2_mean=cfg_v.use_unified_fg2_mean,
                    cache=_vote_row_cache,
                    prefetch_pid_77=prefetch_77,
                )
                tier2_1w_ok = self.vote_classifier.accepts(feat, threshold=cfg_v.tier2_single_writer_threshold)

            if result.tier == 1 and (
                self.spec.tier1_duel_veto_threshold is not None
                or self.spec.tier1_head_veto_threshold is not None
                or self.spec.tier1_direct_head_veto_threshold is not None
            ):
                feat = _cached_vote_row(
                    result,
                    signals,
                    d1_signals,
                    columns=vote_cols,
                    use_unified_fg2_mean=cfg_v.use_unified_fg2_mean,
                    cache=_vote_row_cache,
                    prefetch_pid_77=prefetch_77,
                )
                vote_min_t1 = self.vote_classifier.predict_score(feat)
                if self.spec.tier1_duel_veto_threshold is not None:
                    tier1_duel_vetoed = vote_min_t1 < self.spec.tier1_duel_veto_threshold
                if self.spec.tier1_head_veto_threshold is not None:
                    tier1_head_vetoed = vote_min_t1 < self.spec.tier1_head_veto_threshold
                if (
                    self.spec.tier1_direct_head_veto_threshold is not None
                    and bool(d0.in_wr1 or d0.in_fp4)
                    and vote_min_t1 < self.spec.tier1_direct_head_veto_threshold
                ):
                    tier1_head_vetoed = True

        after = apply_neon_head(
            result,
            selector_smiles,
            cfg_h,
            signals=signals,
            d1_signals=d1_signals,
            duel_weights=self.spec.duel_weights,
            tier1_duel_classifier=self.tier1_duel_classifier,
            tier2_single_writer_ok=tier2_1w_ok,
            tier1_duel_vetoed=tier1_duel_vetoed,
            tier1_head_vetoed=tier1_head_vetoed,
        )
        head_promoted_d1 = bool(
            result.ranked_is_arm_d
            and not result.ranked_is_arm_d[0]
            and after.ranked_is_arm_d
            and after.ranked_is_arm_d[0]
            and after.tier in (1, 2)
        )
        after = recover_retrieval_order(after, selector_smiles, batch=3)

        is_elig, thr = neon_vote_eligible(after, signals, cfg_v, d1_signals=d1_signals, g_cal=g_cal)
        if is_elig:
            blocked = (
                after.tier == 1
                and thr < 0.50
                and cfg_v.apply_tier1_pubchem_guard
                and selector_smiles
                and selector_smiles[0] == after.ranked_candidates[0].smiles
                and PoolGroupName.PUBCHEM in after.ranked_candidates[0].groups
            )
            if blocked:
                _, delta_rte, _ = compute_clean_deltas(
                    after, signals, d1_signals, use_unified_fg2_mean=cfg_v.use_unified_fg2_mean
                )
                n_r = len(after.union.arm_r)
                blocked = (not (delta_rte > 0.0)) and after.union_probabilities[n_r] < after.union_probabilities[0]
            if not blocked:
                row = _cached_vote_row(
                    after,
                    signals,
                    d1_signals,
                    columns=vote_cols,
                    use_unified_fg2_mean=cfg_v.use_unified_fg2_mean,
                    cache=_vote_row_cache,
                    prefetch_pid_77=prefetch_77,
                )
                if self.vote_classifier.accepts(row, threshold=thr):
                    after = promote_generated(after).model_copy(
                        update={"tier_reason": after.tier_reason + ",neon_vote"}
                    )

        # Batch 10 (`[B10-3]`): 2-model consensus direct-head veto on `head_t1/t2 & direct (~cross)`.
        vetoed_by_b10 = False
        if (
            anc is not None
            and anc.direct_head_veto_vote_max is not None
            and anc.direct_head_veto_prat_max is not None
            and self.direct_d1_cal is not None
            and self.direct_r1_cal is not None
            and head_promoted_d1
            and has_both_arms
            and after.ranked_is_arm_d
            and after.ranked_is_arm_d[0]
        ):
            d0_v = after.union.arm_d[0]
            is_direct_v = bool(d0_v.in_wr1 or d0_v.in_fp4) and not _is_cross_flag(d1_signals, d0_v)
            if is_direct_v:
                vote_row_v = _cached_vote_row(
                    after,
                    signals,
                    d1_signals,
                    columns=vote_cols,
                    use_unified_fg2_mean=cfg_v.use_unified_fg2_mean,
                    cache=_vote_row_cache,
                    prefetch_pid_77=prefetch_77,
                )
                if self.vote_classifier.predict_score(vote_row_v) < anc.direct_head_veto_vote_max:
                    dir_cols_v = self.direct_d1_cal.spec.model.columns
                    dir_row_v = (
                        vote_row_v
                        if dir_cols_v == vote_cols
                        else _cached_vote_row(
                            after,
                            signals,
                            d1_signals,
                            columns=dir_cols_v,
                            use_unified_fg2_mean=cfg_v.use_unified_fg2_mean,
                            cache=_vote_row_cache,
                        )
                    )
                    p_d1_v = self.direct_d1_cal.predict_proba(dir_row_v)
                    p_r1_v = self.direct_r1_cal.predict_proba(dir_row_v)
                    if p_d1_v / max(p_d1_v + p_r1_v, 1e-12) < anc.direct_head_veto_prat_max:
                        r1_k = after.union.connectivity_keys[0]
                        ks_a = list(after.ranked_keys)
                        if r1_k in ks_a:
                            pos_r1 = ks_a.index(r1_k)
                            ord_v = [pos_r1, *(j for j in range(len(ks_a)) if j != pos_r1)]
                            nf = tuple(after.ranked_is_arm_d[j] for j in ord_v)
                            after = after.model_copy(
                                update={
                                    "ranked_candidates": tuple(after.ranked_candidates[j] for j in ord_v),
                                    "ranked_keys": tuple(after.ranked_keys[j] for j in ord_v),
                                    "ranked_is_arm_d": nf,
                                    "ranked_probabilities": tuple(after.ranked_probabilities[j] for j in ord_v),
                                    "arm_d_in_top5": sum(nf[:5]),
                                    "arm_d_in_top20": sum(nf[:20]),
                                    "arm_d_in_top25": sum(nf[:25]),
                                    "tier_reason": after.tier_reason + ",direct_head_veto",
                                }
                            )
                            vetoed_by_b10 = True

        # Batch 10 (`[B10-4]`): Shrunk-1D-Platt conservative Bayes Abs-EMRR Rank-1 Rescue.
        p_d1_cal_cached: float | None = None
        p_r1_cal_cached: float | None = None
        if (
            anc is not None
            and anc.rescue_min_margin is not None
            and not vetoed_by_b10
            and self.direct_d1_cal is not None
            and self.direct_r1_cal is not None
            and has_both_arms
            and after.ranked_keys
            and not after.ranked_is_arm_d[0]
            and after.ranked_keys[0] == after.union.connectivity_keys[0]
        ):
            d0_r = after.union.arm_d[0]
            fp4_only_r = bool(d0_r.in_fp4) and not bool(d0_r.in_wr1)
            g_check = (
                float(g_cal)
                if (g_cal is not None and math.isfinite(g_cal))
                else (float(after.g_v5) if math.isfinite(after.g_v5) else 0.0)
            )
            if (
                d0_r.is_cbw_echo is False
                and not after.falsification.is_cbw_echo
                and not (anc.rescue_exclude_fp4_only and fp4_only_r)
                and g_check < anc.rescue_max_g_cal
            ):
                dir_cols_r = self.direct_d1_cal.spec.model.columns
                dir_row_r = _cached_vote_row(
                    after,
                    signals,
                    d1_signals,
                    columns=dir_cols_r,
                    use_unified_fg2_mean=cfg_v.use_unified_fg2_mean,
                    cache=_vote_row_cache,
                )
                p_d1_raw = self.direct_d1_cal.predict_proba(dir_row_r)
                p_r1_raw = self.direct_r1_cal.predict_proba(dir_row_r)
                p_d1_cal_cached = (
                    _apply_platt(p_d1_raw, anc.d1_post_platt) if anc.d1_post_platt is not None else p_d1_raw
                )
                p_r1_cal_cached = (
                    _apply_platt(p_r1_raw, anc.r1_post_platt) if anc.r1_post_platt is not None else p_r1_raw
                )
                prat_cal = p_d1_cal_cached / max(p_d1_cal_cached + p_r1_cal_cached, 1e-12)
                if (
                    (p_d1_cal_cached - p_r1_cal_cached) > anc.rescue_min_margin
                    and p_d1_cal_cached > anc.rescue_min_pd1
                    and (anc.rescue_min_prat is None or prat_cal > anc.rescue_min_prat)
                ):
                    after = promote_generated(after).model_copy(
                        update={"tier_reason": after.tier_reason + ",neon_direct_rescue"}
                    )

        # Batch 13 (`[B13-4]`, `[B13-5]`) & Batch 16 (`[B16-3]`): 3-Judge NeonVote tie-breaker,
        # Direct-Rescue break-even, All-Arm-R twin-judge falsification guard, & non-MH rtr10 D1 rescue.
        if (
            anc is not None
            and (anc.vote_j3_min_vmean is not None or anc.direct_j3_enable or anc.vote_j3_nonmh_min_dr_net is not None)
            and extra_judge_scores
            and extra_judge_scores.get("disc")
            and extra_judge_scores.get("rtr10")
            and not vetoed_by_b10
            and has_both_arms
            and after.ranked_keys
            and not after.ranked_is_arm_d[0]
            and after.ranked_keys[0] == after.union.connectivity_keys[0]
        ):
            d0_j = after.union.arm_d[0]
            r0_j = after.union.arm_r[0]
            fp4_only_j = bool(d0_j.in_fp4) and not bool(d0_j.in_wr1)
            g_cal_j = float(g_cal) if (g_cal is not None and math.isfinite(g_cal)) else 0.0
            g_eff_j = float(after.g_v5) if math.isfinite(after.g_v5) else 0.0
            r0_sig_j = signals.get(r0_j.smiles)
            r0_lib_j = _finite(r0_sig_j.library_score) if r0_sig_j is not None else _finite(r0_j.library_score)
            r0_lib_j = r0_lib_j if math.isfinite(r0_lib_j) else 0.0
            max_g_j = float(anc.vote_j3_max_g) if anc.vote_j3_max_g is not None else 0.50
            max_r0_lib_j = float(anc.vote_j3_max_r0_lib) if anc.vote_j3_max_r0_lib is not None else 0.30
            req_mh = True if anc.vote_j3_require_mh is None else bool(anc.vote_j3_require_mh)
            min_dd_j = float(anc.vote_j3_min_dd_net) if anc.vote_j3_min_dd_net is not None else 2.0
            min_dr_j = float(anc.vote_j3_min_dr_net) if anc.vote_j3_min_dr_net is not None else 1.0
            if (
                d0_j.is_cbw_echo is False
                and not after.falsification.is_cbw_echo
                and not fp4_only_j
                and g_cal_j < max_g_j
                and g_eff_j < max_g_j
                and r0_lib_j < max_r0_lib_j
            ):
                if (has_mh or not req_mh) and (anc.vote_j3_min_vmean is not None or anc.direct_j3_enable):
                    dfg_j, _, _ = compute_clean_deltas(
                        after, signals, d1_signals, use_unified_fg2_mean=cfg_v.use_unified_fg2_mean
                    )
                    if math.isfinite(dfg_j) and dfg_j > 0.0:
                        d_disc = _lookup_extra_judge_net(extra_judge_scores["disc"], d0_j, d1_signals)
                        r_disc = _lookup_extra_judge_net(extra_judge_scores["disc"], r0_j, r0_sig_j)
                        d_rtr = _lookup_extra_judge_net(extra_judge_scores["rtr10"], d0_j, d1_signals)
                        r_rtr = _lookup_extra_judge_net(extra_judge_scores["rtr10"], r0_j, r0_sig_j)
                        if (
                            math.isfinite(d_disc)
                            and math.isfinite(r_disc)
                            and math.isfinite(d_rtr)
                            and math.isfinite(r_rtr)
                        ):
                            dd_n = float(d_disc - r_disc)
                            dr_n = float(d_rtr - r_rtr)
                            falsified_by_arm_r = False
                            if anc.vote_j3_max_r_falsify_nats is not None and dd_n > min_dd_j and dr_n > min_dr_j:
                                r_dns = [
                                    _lookup_extra_judge_net(extra_judge_scores["disc"], c, signals.get(c.smiles))
                                    for c in after.union.arm_r
                                ]
                                r_rns = [
                                    _lookup_extra_judge_net(extra_judge_scores["rtr10"], c, signals.get(c.smiles))
                                    for c in after.union.arm_r
                                ]
                                max_rd = max((v for v in r_dns if math.isfinite(v)), default=r_disc)
                                max_rr = max((v for v in r_rns if math.isfinite(v)), default=r_rtr)
                                thr_f = float(anc.vote_j3_max_r_falsify_nats)
                                if (d_disc - max_rd) < thr_f and (d_rtr - max_rr) < thr_f:
                                    falsified_by_arm_r = True
                            if not falsified_by_arm_r:
                                d_fp4 = _finite(d0_j.decoder_score) - _finite(d0_j.decoder_formula_score)
                                r_fp4 = _finite(r0_sig_j.dec_net) if r0_sig_j is not None else math.nan
                                df_n = float(d_fp4 - r_fp4) if (math.isfinite(d_fp4) and math.isfinite(r_fp4)) else 0.0
                                promoted_j3 = False
                                req_dd_gt_df_v = (
                                    True if anc.vote_j3_require_dd_gt_df is None else bool(anc.vote_j3_require_dd_gt_df)
                                )
                                if (
                                    anc.vote_j3_min_vmean is not None
                                    and dd_n > min_dd_j
                                    and dr_n > min_dr_j
                                    and ((not req_dd_gt_df_v) or (dd_n > df_n))
                                ):
                                    vrow = _cached_vote_row(
                                        after,
                                        signals,
                                        d1_signals,
                                        columns=vote_cols,
                                        use_unified_fg2_mean=cfg_v.use_unified_fg2_mean,
                                        cache=_vote_row_cache,
                                        prefetch_pid_77=prefetch_77,
                                    )
                                    v_views = self.vote_classifier.predict_views(vrow)
                                    v_mean = float(sum(v_views) / len(v_views))
                                    v_min = float(min(v_views))
                                    if v_mean > anc.vote_j3_min_vmean and (
                                        anc.vote_j3_min_vmin is None or v_min >= anc.vote_j3_min_vmin
                                    ):
                                        after = promote_generated(after).model_copy(
                                            update={"tier_reason": after.tier_reason + ",neon_vote_j3"}
                                        )
                                        promoted_j3 = True
                                req_dd_gt_df_d = (
                                    False
                                    if anc.direct_j3_require_dd_gt_df is None
                                    else bool(anc.direct_j3_require_dd_gt_df)
                                )
                                if (
                                    not promoted_j3
                                    and anc.direct_j3_enable
                                    and dd_n > min_dd_j
                                    and dr_n > min_dr_j
                                    and ((not req_dd_gt_df_d) or (dd_n > df_n))
                                    and p_d1_cal_cached is not None
                                    and p_r1_cal_cached is not None
                                    and p_d1_cal_cached > p_r1_cal_cached
                                ):
                                    after = promote_generated(after).model_copy(
                                        update={"tier_reason": after.tier_reason + ",neon_direct_rescue_j3"}
                                    )
                elif not has_mh and anc.vote_j3_nonmh_min_dr_net is not None and bool(d0_j.in_wr1 and d0_j.in_fp4):
                    d_rs, d_rn = _lookup_extra_judge_pair(extra_judge_scores["rtr10"], d0_j, d1_signals)
                    r_rs, r_rn = _lookup_extra_judge_pair(extra_judge_scores["rtr10"], r0_j, r0_sig_j)
                    min_dr_sp = (
                        float(anc.vote_j3_nonmh_min_dr_spec)
                        if anc.vote_j3_nonmh_min_dr_spec is not None
                        else float(anc.vote_j3_nonmh_min_dr_net)
                    )
                    min_vm = float(anc.vote_j3_nonmh_min_vmean) if anc.vote_j3_nonmh_min_vmean is not None else 0.25
                    if (
                        math.isfinite(d_rs)
                        and math.isfinite(d_rn)
                        and math.isfinite(r_rs)
                        and math.isfinite(r_rn)
                        and (d_rn - r_rn) > float(anc.vote_j3_nonmh_min_dr_net)
                        and (d_rs - r_rs) > min_dr_sp
                    ):
                        r_rns = [
                            _lookup_extra_judge_net(extra_judge_scores["rtr10"], c, signals.get(c.smiles))
                            for c in after.union.arm_r
                        ]
                        if d_rn > max((v for v in r_rns if math.isfinite(v)), default=r_rn):
                            vrow = _cached_vote_row(
                                after,
                                signals,
                                d1_signals,
                                columns=vote_cols,
                                use_unified_fg2_mean=cfg_v.use_unified_fg2_mean,
                                cache=_vote_row_cache,
                                prefetch_pid_77=prefetch_77,
                            )
                            v_views = self.vote_classifier.predict_views(vrow)
                            if float(sum(v_views) / len(v_views)) > min_vm:
                                after = promote_generated(after).model_copy(
                                    update={"tier_reason": after.tier_reason + ",neon_vote_j3_nonmh"}
                                )

        # Batch 3 [B3-3]: Strictly doc-free guarded same-catalog `R1 vs SelR1` leg judge.
        if self.spec.arm_r_leg is not None and self.arm_r_classifier is not None:
            after = apply_arm_r_sel_judge(after, selector_smiles, signals, self.spec.arm_r_leg, self.arm_r_classifier)
        return after, g_cal

    def apply(
        self,
        result: WideV6ArbitratorResult,
        signals: Mapping[str, RetrievalSignals],
        selector_smiles: Sequence[str] = (),
        *,
        arm_d_signals: Mapping[str, NeonArmDSignals] | None = None,
        stable_reserve: bool = False,
        extra_judge_scores: Mapping[str, Mapping[str, tuple[float, float]]] | None = None,
        has_mh: bool = True,
    ) -> WideV6ArbitratorResult:
        """Apply extra-judge -> false-lib -> Arm-D -> head/vetoes -> recovery -> NeonVote -> B10/B13/B16 R1 -> EMRR."""
        vote_row_cache: dict[tuple[Any, ...], np.ndarray] = {}
        fps_cache: dict[str, Any] = {}
        arm_d_j3_cache: dict[str, Any] = {}
        after, g_cal = self.apply_pre_emrr(
            result,
            signals,
            selector_smiles,
            arm_d_signals=arm_d_signals,
            extra_judge_scores=extra_judge_scores,
            has_mh=has_mh,
            _vote_row_cache=vote_row_cache,
            _fps_cache=fps_cache,
            _arm_d_j3_cache=arm_d_j3_cache,
        )
        # Batch 3..18: Order-preserving monotone Expected-MRR ranks 2..25.
        if self.spec.emrr is not None and self.spec.emrr.enabled and self.pi_d_cal is not None:
            anc = self.spec.direct_leader_anchor
            use_platt_step_d = bool(anc is not None and anc.anchor_apply_post_platt)
            after = apply_emrr_2_25(
                after,
                signals,
                arm_d_signals,
                self.pi_d_cal,
                self.spec.emrr.model_copy(update={"stable_reserve": True}) if stable_reserve else self.spec.emrr,
                use_unified_fg2_mean=self.spec.vote_config.use_unified_fg2_mean,
                g_cal=g_cal,
                direct_d1_cal=self.direct_d1_cal,
                direct_r1_cal=self.direct_r1_cal,
                direct_emrr_alpha=anc.emrr_alpha if anc is not None else 0.0,
                direct_anchor_max_g_eff=anc.anchor_max_g_eff if anc is not None else None,
                direct_anchor_exclude_lib_mass=anc.anchor_exclude_lib_mass if anc is not None else False,
                direct_anchor_scale_d_on_drop=anc.anchor_scale_d_on_drop if anc is not None else False,
                direct_d1_post_platt=anc.d1_post_platt if use_platt_step_d else None,
                direct_r1_post_platt=anc.r1_post_platt if use_platt_step_d else None,
                arm_d_emrr_scorer=self.arm_d_emrr_scorer,
                arm_r_consensus=self.spec.arm_r_consensus,
                tail_calib=self.spec.tail_calib,
                slot_calib=self.spec.slot_calib,
                extra_judge_scores=extra_judge_scores,
                has_mh=has_mh,
                fps_cache=fps_cache,
                _vote_row_cache=vote_row_cache,
                _arm_d_j3_cache=arm_d_j3_cache,
            )
        return after
