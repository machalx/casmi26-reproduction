
from __future__ import annotations

import io
import logging
import math
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import ConfigDict, Field
from torch.nn import functional

from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.common.datamodels import FrozenModel
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.decoder.action_limiter import ActionLimiter
from src.decoder.analog_bank import BankAnalogRetriever, compute_connectivity_keys
from src.decoder.bit_trainer import identity_differences
from src.decoder.conditioning import ConditioningReader
from src.decoder.datamodels import (
    DecoderPrecision,
    FormulaHypothesis,
    StructureDecoderConfig,
    StructureWriterConfig,
)
from src.decoder.network import StructureDecoderNetwork
from src.decoder.peak_groups import reads_under_formula
from src.decoder.structure_tokens import END_TOKEN, PADDING_TOKEN, START_TOKEN
from src.decoder.trainer import GRADIENT_NORM, step_with_scaler, training_autocast_dtype
from src.decoder.writer import DecoderStructureWriter

logger = logging.getLogger(__name__)

PACKED_MASK_BITS = 8
VERIFY_PARALLEL_THRESHOLD = 2_000


class LeakError(ValueError):
    """Raised when any rollout query or mined negative overlaps held validation/tuning structures or tautomers."""


class ValidationExclusions(FrozenModel):
    """Strict held-out exclusion sets (`structure_key` and RDKit tautomer-canonical connectivity keys)."""

    structure_keys: frozenset[str] = Field(default_factory=frozenset)
    connectivity_keys: frozenset[str] = Field(default_factory=frozenset)

    def overlaps_structure(self, structure_key: str) -> bool:
        return bool(structure_key) and structure_key in self.structure_keys

    def overlaps_connectivity(self, connectivity_key: str) -> bool:
        return bool(connectivity_key) and connectivity_key in self.connectivity_keys


class RolloutConfig(FrozenModel):
    """Settings for leak-free offline beam rollout generation and hard-negative mining."""

    num_queries: int = Field(default=30_000, ge=1)
    beam_width: int = Field(default=16, ge=2, le=128)
    finished_per_beam_place: int = Field(default=2, ge=1, le=8)
    max_negatives: int = Field(default=6, ge=1, le=32)
    hard_tanimoto_threshold: float = Field(default=0.4, ge=0.0, le=1.0)
    organizer_share: float = Field(default=0.5, ge=0.0, le=1.0)
    min_fragment_peaks: int = Field(default=2, ge=1)
    chunk_size: int = Field(default=1_000, ge=1)
    read_batch_size: int = Field(default=256, ge=1)
    beam_workers: int = Field(default=4, ge=1, le=16)
    seed: int = 20261211
    calibrate_queries: bool = True
    precompute_action_masks: bool = True


class ListwiseDpoConfig(FrozenModel):
    """Hyperparameters for SFT-anchored hard-negative listwise DPO training."""

    steps: int = Field(default=3_000, ge=1)
    batch_size: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=1.5e-5, gt=0.0)
    min_learning_rate_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    warmup_steps: int = Field(default=150, ge=0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    adam_beta2: float = Field(default=0.999, gt=0.0, lt=1.0)
    grad_clip: float = Field(default=GRADIENT_NORM, gt=0.0)
    beta: float = Field(default=0.1, gt=0.0)
    lambda_sft: float = Field(default=1.0, ge=0.5)
    lambda_kl: float = Field(default=0.5, ge=0.0)
    prior_sft_weight: float = Field(default=0.1, ge=0.0)
    length_normalize: bool = False
    use_action_mask: bool = True
    fp_dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    rte_dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    analog_slot_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    snapshot_every: int = Field(default=500, ge=1)
    checkpoint_every: int = Field(default=500, ge=1)
    checkpoint_minutes: float = Field(default=15.0, gt=0.0)
    log_every: int = Field(default=50, ge=1)
    seed: int = 42


class DpoGroupRecord(FrozenModel):
    """One offline rollout query paired with ground truth `y*` and mined hard negatives `{y_neg}`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    query_id: str
    structure_key: str
    connectivity_key: str
    source: str
    adduct_code: int
    precursor_mz: float
    formula_ion_mz: float
    mzs: np.ndarray
    intensities: np.ndarray
    truth_smiles: str
    truth_tokens: tuple[int, ...]
    heavy_atoms: tuple[int, ...]
    hydrogens: int
    neg_smiles: tuple[str, ...]
    neg_connectivity_keys: tuple[str, ...]
    neg_tokens: tuple[tuple[int, ...], ...]
    neg_beam_scores: tuple[float, ...]
    neg_tanimotos: tuple[float, ...]
    truth_beam_rank: int
    truth_beam_score: float | None = None
    rte_vector: np.ndarray | None = None
    fp_vector: np.ndarray | None = None
    analog_struct_indices: np.ndarray | None = None
    analog_catalog_indices: np.ndarray | None = None
    analog_sims: np.ndarray | None = None
    packed_action_masks: bytes | None = None
    mask_vocab_size: int = 0
    cand_lengths: tuple[int, ...] = ()


class SftDpoLossOutput(FrozenModel):
    """Differentiable total loss and detached diagnostics for one DPO + SFT + KL step."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    total_loss: torch.Tensor
    dpo_loss: float
    sft_loss: float
    kl_loss: float
    prior_sft_loss: float
    reward_margin: float
    policy_margin: float
    win_rate: float
    reward_accuracy: float
    active_queries: int


def verify_zero_leak(
    groups: Sequence[DpoGroupRecord],
    exclusions: ValidationExclusions,
    *,
    recheck_connectivity: bool = False,
    workers: int | None = None,
) -> None:
    """Assert strictly 0 overlap between rollout queries / mined negatives and `exclusions`."""
    for group in groups:
        if exclusions.overlaps_structure(group.structure_key):
            raise LeakError(f"rollout query {group.query_id} leaks held structure_key {group.structure_key!r}")
        if exclusions.overlaps_connectivity(group.connectivity_key):
            raise LeakError(f"rollout query {group.query_id} leaks held connectivity_key {group.connectivity_key!r}")
        for idx, (neg_smi, neg_ckey) in enumerate(zip(group.neg_smiles, group.neg_connectivity_keys, strict=True)):
            if not neg_ckey:
                raise LeakError(f"negative {idx} of {group.query_id} has empty connectivity key ({neg_smi!r})")
            if neg_ckey == group.connectivity_key:
                raise LeakError(f"negative {idx} of {group.query_id} matches truth tautomer connectivity {neg_ckey!r}")
            if exclusions.overlaps_connectivity(neg_ckey):
                raise LeakError(
                    f"negative {idx} of {group.query_id} ({neg_smi!r}) leaks held connectivity {neg_ckey!r}"
                )

    if not recheck_connectivity or not groups:
        return

    unique_smiles = list(
        dict.fromkeys([g.truth_smiles for g in groups] + [smi for g in groups for smi in g.neg_smiles])
    )
    resolved_workers = workers if workers is not None else min(8, os.cpu_count() or 4)
    logger.info(
        "Verifying zero leak with RDKit tautomer canonicalization across %d groups (%d unique SMILES, workers=%d)...",
        len(groups),
        len(unique_smiles),
        resolved_workers,
    )
    if resolved_workers > 1 and len(unique_smiles) >= VERIFY_PARALLEL_THRESHOLD:
        checked_keys = compute_connectivity_keys(unique_smiles, workers=resolved_workers)
    else:
        keyer = ConnectivityKeyer(cache_size=200_000)
        checked_keys = [keyer.key(smi) or "" for smi in unique_smiles]
    ckey_of = dict(zip(unique_smiles, checked_keys, strict=True))

    for group in groups:
        checked_truth = ckey_of.get(group.truth_smiles, "")
        if not checked_truth or exclusions.overlaps_connectivity(checked_truth):
            raise LeakError(f"rollout truth {group.query_id} leaks held connectivity {checked_truth!r}")
        for neg_smi in group.neg_smiles:
            checked_neg = ckey_of.get(neg_smi, "")
            if (
                not checked_neg
                or checked_neg == group.connectivity_key
                or exclusions.overlaps_connectivity(checked_neg)
            ):
                raise LeakError(f"rechecked negative {neg_smi!r} leaks truth or held key {checked_neg!r}")
    logger.info("Zero-leak RDKit SMILES verification passed for %d unique SMILES.", len(unique_smiles))


def pack_action_masks(masks: np.ndarray) -> bytes:
    """Pack boolean action-limiter masks `[num_cands, max_steps, vocab_size]` into uint8 bytes."""
    return np.packbits(np.asarray(masks, dtype=np.bool_), axis=-1).tobytes()


def unpack_action_masks(
    raw: bytes, num_cands: int, max_steps: int, vocab_size: int, device: torch.device | None = None
) -> torch.Tensor:
    """Unpack uint8 bytes from `pack_action_masks` back into bool tensor `[num_cands, max_steps, vocab_size]`."""
    packed_width = (vocab_size + PACKED_MASK_BITS - 1) // PACKED_MASK_BITS
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(num_cands, max_steps, packed_width)
    unpacked = np.unpackbits(arr, axis=-1)[..., :vocab_size].astype(np.bool_, copy=False)
    tensor = torch.from_numpy(unpacked.copy())
    return tensor if device is None else tensor.to(device)


def sequence_action_masks(
    writer: DecoderStructureWriter,
    token_numbers: Sequence[int],
    formula: FormulaHypothesis,
) -> np.ndarray | None:
    """Compute exact `ActionLimiter` allowed-token masks `[len(token_numbers) - 1, vocab_size]` for `token_numbers`
    (`START_TOKEN, ..., END_TOKEN`). Returns None if any token violates `ActionLimiter` or length bounds."""
    if len(token_numbers) < 2 or token_numbers[0] != START_TOKEN or token_numbers[-1] != END_TOKEN:
        return None
    body_plus_end = list(token_numbers[1:])
    if len(body_plus_end) > writer._length_limit(formula):
        return None
    limiter = ActionLimiter(formula, writer.atom_kinds, writer.connections)
    vocab = writer.vocabulary
    vocab_size = len(vocab)
    masks = np.zeros((len(body_plus_end), vocab_size), dtype=np.bool_)
    text = ""
    for step, number in enumerate(body_plus_end):
        writer._fill_allowed_mask(limiter, None, formula, masks[step], text=text)
        if not masks[step, number]:
            return None
        if number != END_TOKEN:
            tok = vocab[number]
            limiter.write(tok)
            text += tok
    return masks


def mine_hard_negatives(
    *,
    finished: Sequence[tuple[str, float, tuple[int, ...]]],
    truth_smiles: str,
    truth_ckey: str,
    exclusions: ValidationExclusions,
    fingerprinter: StructureFingerprinter,
    keyer: ConnectivityKeyer,
    max_negatives: int = 6,
    hard_tanimoto_threshold: float = 0.4,
    action_mask_fn: Callable[[Sequence[int]], np.ndarray | None] | None = None,
) -> tuple[
    list[tuple[str, str, tuple[int, ...], float, float, np.ndarray | None]],
    int,
    float | None,
]:
    """Select up to `max_negatives` hard negatives from beam-finished `(smiles, logp, tokens)` rollouts."""
    truth_beam_rank = 0
    truth_beam_score: float | None = None
    deduped_neg: list[tuple[str, str, tuple[int, ...], float, int]] = []
    seen_conns: set[str] = {truth_ckey}

    rank = 0
    for smi, score, seq_nums in finished:
        ckey = keyer.key(smi)
        if not ckey or ckey in exclusions.connectivity_keys:
            continue
        if ckey == truth_ckey:
            if truth_beam_rank == 0:
                rank += 1
                truth_beam_rank = rank
                truth_beam_score = float(score)
            continue
        if ckey in seen_conns:
            continue
        seen_conns.add(ckey)
        rank += 1
        deduped_neg.append((smi, ckey, tuple(seq_nums), float(score), rank))

    if not deduped_neg:
        return [], truth_beam_rank, truth_beam_score

    neg_smiles_list = [item[0] for item in deduped_neg]
    truth_bits = fingerprinter.bits([truth_smiles])[0].astype(bool)
    neg_bits = fingerprinter.bits(neg_smiles_list).astype(bool)
    inter = (neg_bits & truth_bits[None]).sum(axis=1)
    union = np.maximum((neg_bits | truth_bits[None]).sum(axis=1), 1)
    tanimotos = (inter / union).tolist()

    truth_cut = truth_beam_rank if truth_beam_rank > 0 else len(finished) + 1
    candidates = []
    for (smi, ckey, seq_nums, score, r), tan in zip(deduped_neg, tanimotos, strict=True):
        above_truth = 0 if r < truth_cut else 1
        high_sim = 0 if tan >= hard_tanimoto_threshold else 1
        # Prioritize mistakes above truth with high Tanimoto, then mistakes above truth, then near-misses.
        priority = (above_truth, high_sim, r, -tan)
        candidates.append((priority, smi, ckey, seq_nums, score, float(tan)))
    candidates.sort(key=lambda item: item[0])

    selected: list[tuple[str, str, tuple[int, ...], float, float, np.ndarray | None]] = []
    for _, smi, ckey, seq_nums, score, tan in candidates:
        masks = action_mask_fn(seq_nums) if action_mask_fn is not None else None
        if action_mask_fn is not None and masks is None:
            continue
        selected.append((smi, ckey, seq_nums, score, tan, masks))
        if len(selected) >= max_negatives:
            break
    return selected, truth_beam_rank, truth_beam_score


def masked_sequence_log_probabilities(
    logits: torch.Tensor,
    targets: torch.Tensor,
    allowed_masks: torch.Tensor | None = None,
    *,
    length_normalize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sequence target log-probabilities over non-padding targets `[..., T]`.

    Uses a NaN-safe mask guarantee on padding / degenerate positions so `log_softmax` never emits `NaN` in either
    forward or backward passes even under mixed precision.
    """
    valid_tok = targets != PADDING_TOKEN
    logits_f = logits.float()
    if allowed_masks is not None:
        safe_mask = allowed_masks.bool()
        # Ensure padded positions (and any unexpectedly all-False row) retain >=1 unmasked slot for finite log_softmax.
        no_valid_slot = (~safe_mask).all(dim=-1, keepdim=True)
        safe_mask = safe_mask | (~valid_tok[..., None]) | no_valid_slot
        logits_f = logits_f.masked_fill(~safe_mask, float("-inf"))
    log_probs = logits_f.log_softmax(dim=-1)
    safe_targets = targets.clamp_min(0).long()
    gathered = log_probs.gather(-1, safe_targets[..., None])[..., 0]
    tok_counts = valid_tok.sum(dim=-1)
    seq_logp = (gathered * valid_tok.to(gathered.dtype)).sum(dim=-1)
    if length_normalize:
        seq_logp = seq_logp / tok_counts.to(seq_logp.dtype).clamp_min(1.0)
    return seq_logp, tok_counts


def sft_anchored_listwise_dpo_loss(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    targets: torch.Tensor,
    cand_valid: torch.Tensor,
    *,
    allowed_masks: torch.Tensor | None = None,
    beta: float = 0.1,
    lambda_sft: float = 0.75,
    lambda_kl: float = 0.25,
    prior_truth_logits: torch.Tensor | None = None,
    prior_sft_weight: float = 0.0,
    length_normalize: bool = False,
) -> SftDpoLossOutput:
    """Compute SFT-anchored listwise DPO loss from `[B, G, T, V]` policy & reference logits.

    Candidate `0` along axis `G` is the exact canonical ground truth `y*`; `1..G-1` are mined hard negatives padded
    with `cand_valid[:, g] == False`.
    """
    batch, num_cands, seq_len, _vocab = policy_logits.shape
    if ref_logits.shape != policy_logits.shape:
        raise ValueError(
            f"ref_logits shape {tuple(ref_logits.shape)} != policy_logits shape {tuple(policy_logits.shape)}"
        )
    if targets.shape != (batch, num_cands, seq_len):
        raise ValueError(f"targets shape {tuple(targets.shape)} != {(batch, num_cands, seq_len)}")
    if cand_valid.shape != (batch, num_cands):
        raise ValueError(f"cand_valid shape {tuple(cand_valid.shape)} != {(batch, num_cands)}")
    if not bool(cand_valid[:, 0].all()):
        raise ValueError("ground-truth candidate 0 must be valid for every group row")

    ref_seq_logp, _ = masked_sequence_log_probabilities(
        ref_logits.detach(), targets, allowed_masks, length_normalize=length_normalize
    )
    truth_ref_logits = ref_logits[:, 0].float().detach()
    return sft_anchored_listwise_dpo_loss_from_ref_scores(
        policy_logits=policy_logits,
        ref_seq_logp=ref_seq_logp,
        ref_truth_logits=truth_ref_logits,
        targets=targets,
        cand_valid=cand_valid,
        allowed_masks=allowed_masks,
        beta=beta,
        lambda_sft=lambda_sft,
        lambda_kl=lambda_kl,
        prior_truth_logits=prior_truth_logits,
        prior_sft_weight=prior_sft_weight,
        length_normalize=length_normalize,
    )


def sft_anchored_listwise_dpo_loss_from_ref_scores(
    *,
    policy_logits: torch.Tensor,
    ref_seq_logp: torch.Tensor,
    ref_truth_logits: torch.Tensor,
    targets: torch.Tensor,
    cand_valid: torch.Tensor,
    allowed_masks: torch.Tensor | None = None,
    beta: float = 0.1,
    lambda_sft: float = 0.75,
    lambda_kl: float = 0.25,
    prior_truth_logits: torch.Tensor | None = None,
    prior_sft_weight: float = 0.0,
    length_normalize: bool = False,
) -> SftDpoLossOutput:
    """Memory-lean variant accepting precomputed detached `ref_seq_logp [B, G]` and `ref_truth_logits [B, T, V]`."""
    _batch, _num_cands, _seq_len, vocab = policy_logits.shape
    pi_seq_logp, _ = masked_sequence_log_probabilities(
        policy_logits, targets, allowed_masks, length_normalize=length_normalize
    )
    rewards = pi_seq_logp - ref_seq_logp.detach()

    neg_valid = cand_valid[:, 1:]
    has_neg = neg_valid.any(dim=1)
    active_queries = int(has_neg.sum().item())

    if active_queries > 0:
        scaled = (beta * rewards).masked_fill(~cand_valid, float("-inf"))
        log_denom = torch.logsumexp(scaled, dim=1)
        dpo_per_row = -(scaled[:, 0] - log_denom)
        dpo_loss = (dpo_per_row * has_neg.to(dpo_per_row.dtype)).sum() / has_neg.sum().clamp_min(1)
    else:
        dpo_loss = policy_logits.sum() * 0.0

    # Ground-truth SFT anchor & KL guard operate on full unmasked vocabulary logits matching SFT training & judging.
    truth_logits = policy_logits[:, 0].float()
    truth_targets = targets[:, 0].long()
    truth_valid = truth_targets != PADDING_TOKEN
    truth_tok_count = truth_valid.sum().to(truth_logits.dtype).clamp_min(1.0)

    sft_sum = functional.cross_entropy(
        truth_logits.reshape(-1, vocab),
        truth_targets.reshape(-1),
        ignore_index=PADDING_TOKEN,
        reduction="sum",
    )
    sft_loss = sft_sum / truth_tok_count

    if lambda_kl > 0.0:
        log_p_pol = truth_logits.log_softmax(dim=-1)
        log_p_ref = ref_truth_logits.float().detach().log_softmax(dim=-1)
        # Forward KL(p_ref || p_pol) = sum p_ref * (log p_ref - log p_pol) >= 0; exactly 0 when logits match.
        kl_per_tok = (log_p_ref.exp() * (log_p_ref - log_p_pol)).sum(dim=-1)
        kl_loss = (kl_per_tok * truth_valid.to(kl_per_tok.dtype)).sum() / truth_tok_count
    else:
        kl_loss = truth_logits.new_zeros(())

    if prior_truth_logits is not None and prior_sft_weight > 0.0:
        prior_sum = functional.cross_entropy(
            prior_truth_logits.float().reshape(-1, vocab),
            truth_targets.reshape(-1),
            ignore_index=PADDING_TOKEN,
            reduction="sum",
        )
        prior_sft_loss = prior_sum / truth_tok_count
    else:
        prior_sft_loss = truth_logits.new_zeros(())

    total_loss = dpo_loss + lambda_sft * sft_loss + lambda_kl * kl_loss + prior_sft_weight * prior_sft_loss

    with torch.no_grad():
        if active_queries > 0:
            neg_rewards = rewards[:, 1:].masked_fill(~neg_valid, float("-inf"))
            best_neg_rew = neg_rewards.max(dim=1).values[has_neg]
            rew_margins = rewards[has_neg, 0] - best_neg_rew
            neg_pi = pi_seq_logp[:, 1:].masked_fill(~neg_valid, float("-inf"))
            best_neg_pi = neg_pi.max(dim=1).values[has_neg]
            pi_margins = pi_seq_logp[has_neg, 0] - best_neg_pi
            reward_margin = float(rew_margins.mean())
            policy_margin = float(pi_margins.mean())
            win_rate = float((pi_margins > 0).float().mean())
            reward_accuracy = float((rew_margins > 0).float().mean())
        else:
            reward_margin = 0.0
            policy_margin = 0.0
            win_rate = 0.0
            reward_accuracy = 0.0

    return SftDpoLossOutput(
        total_loss=total_loss,
        dpo_loss=float(dpo_loss.detach()),
        sft_loss=float(sft_loss.detach()),
        kl_loss=float(kl_loss.detach()),
        prior_sft_loss=float(prior_sft_loss.detach()),
        reward_margin=reward_margin,
        policy_margin=policy_margin,
        win_rate=win_rate,
        reward_accuracy=reward_accuracy,
        active_queries=active_queries,
    )


def assemble_analog_inputs_from_indices(
    *,
    bank,
    analog_config,
    p1_struct_ids: np.ndarray,
    p2_catalog_ids: np.ndarray | None,
    sims: np.ndarray,
    precursor_mzs: torch.Tensor,
    adduct_codes: torch.Tensor,
    target_heavy_atoms: torch.Tensor,
    target_hydrogens: torch.Tensor,
    adducts: Sequence[str],
    device: torch.device,
) -> dict[str, torch.Tensor | None]:
    """Reassemble exact `AnalogStream` keyword args for `StructureDecoderNetwork.read` from cached slot indices.

    Avoids re-running 2.4M-spectrum cosine matmuls during DPO training while keeping 100% parity with
    `BankAnalogRetriever._assemble_batch`.
    """
    from src.decoder.analog_bank import _neutral_mass_constants, unpack_morgan_bits
    from src.decoder.structure_tokens import BUDGET_ELEMENTS

    batch = len(p1_struct_ids)
    cat_k = analog_config.catalog_top_k
    charges, shifts, counts = _neutral_mass_constants(adducts, device)
    codes = adduct_codes.long()
    query_neutral = (charges[codes] * precursor_mzs.double() - shifts[codes]) / counts[codes]

    def _gather_path(ids_np: np.ndarray, source_id: int, is_catalog: bool) -> dict[str, torch.Tensor | None]:
        present_np = ids_np >= 0
        safe_ids = np.maximum(ids_np, 0)
        present = torch.as_tensor(present_np, dtype=torch.bool, device=device)
        mask_f = present.float()

        if is_catalog:
            masses_src = bank.catalog_exact_masses
            morgan_src = bank.catalog_morgan_packed
            graph_src = bank.catalog_graph_vectors
            heavy_src = bank.catalog_heavy_atoms
            hyd_src = bank.catalog_hydrogens
        else:
            masses_src = bank.exact_masses
            morgan_src = bank.morgan_packed
            graph_src = bank.graph_vectors
            heavy_src = bank.heavy_atoms
            hyd_src = bank.hydrogens

        parts: list[torch.Tensor] = []
        if analog_config.fingerprint_bits > 0:
            packed = torch.as_tensor(np.asarray(morgan_src[safe_ids]), device=device, dtype=torch.uint8)
            parts.append(unpack_morgan_bits(packed, analog_config.fingerprint_bits))
        if analog_config.graph_dim > 0:
            parts.append(torch.as_tensor(np.asarray(graph_src[safe_ids]), device=device, dtype=torch.float32))
        vectors = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

        masses = torch.as_tensor(np.asarray(masses_src[safe_ids]), device=device, dtype=torch.float64)
        deltas = query_neutral[:, None] - masses
        rounded_deltas = torch.round(deltas / analog_config.mass_round_da) * analog_config.mass_round_da

        heavy = (
            torch.as_tensor(np.asarray(heavy_src[safe_ids]), device=device, dtype=torch.int16)
            * present[..., None].to(torch.int16)
            if analog_config.formula_deltas
            else None
        )
        hyd = (
            torch.as_tensor(np.asarray(hyd_src[safe_ids]), device=device, dtype=torch.int16) * present.to(torch.int16)
            if analog_config.formula_deltas
            else None
        )
        return {
            "vectors": vectors * mask_f[..., None],
            "masses": masses.float() * mask_f,
            "mass_deltas": rounded_deltas.float() * mask_f,
            "present": present,
            "heavy_atoms": heavy,
            "hydrogens": hyd,
            "sources": torch.full((batch, ids_np.shape[1]), source_id, dtype=torch.long, device=device),
        }

    p1 = _gather_path(p1_struct_ids, 0, is_catalog=False)
    if cat_k > 0 and p2_catalog_ids is not None:
        p2 = _gather_path(p2_catalog_ids, 1, is_catalog=True)
        vectors = torch.cat([p1["vectors"], p2["vectors"]], dim=1)
        masses = torch.cat([p1["masses"], p2["masses"]], dim=1)
        mass_deltas = torch.cat([p1["mass_deltas"], p2["mass_deltas"]], dim=1)
        present = torch.cat([p1["present"], p2["present"]], dim=1)
        sources = torch.cat([p1["sources"], p2["sources"]], dim=1)
        heavy_atoms = torch.cat([p1["heavy_atoms"], p2["heavy_atoms"]], dim=1) if analog_config.formula_deltas else None
        hydrogens = torch.cat([p1["hydrogens"], p2["hydrogens"]], dim=1) if analog_config.formula_deltas else None
    elif cat_k > 0:
        vectors = torch.cat(
            [p1["vectors"], torch.zeros((batch, cat_k, analog_config.feature_dim), device=device)], dim=1
        )
        masses = torch.cat([p1["masses"], torch.zeros((batch, cat_k), device=device)], dim=1)
        mass_deltas = torch.cat([p1["mass_deltas"], torch.zeros((batch, cat_k), device=device)], dim=1)
        present = torch.cat([p1["present"], torch.zeros((batch, cat_k), dtype=torch.bool, device=device)], dim=1)
        sources = torch.cat([p1["sources"], torch.ones((batch, cat_k), dtype=torch.long, device=device)], dim=1)
        heavy_atoms = (
            torch.cat(
                [
                    p1["heavy_atoms"],
                    torch.zeros((batch, cat_k, len(BUDGET_ELEMENTS) + 1), dtype=torch.int16, device=device),
                ],
                dim=1,
            )
            if analog_config.formula_deltas
            else None
        )
        hydrogens = (
            torch.cat([p1["hydrogens"], torch.zeros((batch, cat_k), dtype=torch.int16, device=device)], dim=1)
            if analog_config.formula_deltas
            else None
        )
    else:
        vectors = p1["vectors"]
        masses = p1["masses"]
        mass_deltas = p1["mass_deltas"]
        present = p1["present"]
        sources = None
        heavy_atoms = p1["heavy_atoms"]
        hydrogens = p1["hydrogens"]

    sims_t = torch.as_tensor(sims, device=device, dtype=torch.float32)
    sims_t = torch.where(present, sims_t, torch.zeros_like(sims_t))
    return {
        "analog_vectors": vectors,
        "analog_similarities": sims_t,
        "analog_masses": masses,
        "analog_mass_deltas": mass_deltas,
        "analog_present": present,
        "analog_heavy_atoms": heavy_atoms,
        "analog_hydrogens": hydrogens,
        "analog_sources": sources,
        "target_heavy_atoms": target_heavy_atoms if analog_config.formula_deltas else None,
        "target_hydrogens": target_hydrogens if analog_config.formula_deltas else None,
    }


def rollout_worker_run(args: tuple) -> list[dict[str, Any]]:
    """Worker entrypoint for parallel GPU/CPU rollout beam decoding of one pre-encoded memory shard."""
    (
        _worker_idx,
        items,
        weights_path_str,
        network_config_dict,
        connections_list,
        device_str,
        beam_width,
        finished_per_beam_place,
        max_negatives,
        hard_tanimoto_threshold,
        exclusions_dict,
        precompute_masks,
    ) = args

    device = torch.device(device_str)
    config = StructureDecoderConfig.model_validate(network_config_dict)
    network = StructureDecoderNetwork(config)
    state = torch.load(weights_path_str, map_location=device, weights_only=True)
    network.load_state_dict(state)
    network = network.to(device).eval()

    connections = frozenset((a, b, c) for a, b, c in connections_list)
    writer_cfg = StructureWriterConfig(
        beam_width=beam_width,
        finished_per_beam_place=finished_per_beam_place,
        state_cache=True,
    )
    precision = DecoderPrecision.AUTO_FP16 if device.type == "cuda" else DecoderPrecision.FLOAT32
    writer = DecoderStructureWriter(network, connections, device, writer_cfg, precision)
    exclusions = ValidationExclusions(
        structure_keys=frozenset(exclusions_dict["structure_keys"]),
        connectivity_keys=frozenset(exclusions_dict["connectivity_keys"]),
    )
    fingerprinter = StructureFingerprinter(radius=2, size=2048, cache_size=0)
    keyer = ConnectivityKeyer(cache_size=20_000)

    def _mask_fn(seq_nums: Sequence[int], formula: FormulaHypothesis) -> np.ndarray | None:
        return sequence_action_masks(writer, seq_nums, formula)

    results: list[dict[str, Any]] = []
    for item in items:
        mem = torch.as_tensor(item["memory"], device=device, dtype=torch.float32)
        pad = torch.as_tensor(item["memory_padding"], device=device, dtype=torch.bool)
        formula = FormulaHypothesis.of_structure(item["truth_smiles"])
        if formula is None:
            continue
        truth_tokens = tuple(int(x) for x in item["truth_tokens"])
        truth_mask = _mask_fn(truth_tokens, formula) if precompute_masks else None
        if precompute_masks and truth_mask is None:
            continue

        ranked = writer._ranked_finished(mem, pad, formula, ())
        finished = [(smi, prob, (START_TOKEN, *toks, END_TOKEN)) for smi, prob, toks in ranked]
        selected, truth_rank, truth_score = mine_hard_negatives(
            finished=finished,
            truth_smiles=item["truth_smiles"],
            truth_ckey=item["connectivity_key"],
            exclusions=exclusions,
            fingerprinter=fingerprinter,
            keyer=keyer,
            max_negatives=max_negatives,
            hard_tanimoto_threshold=hard_tanimoto_threshold,
            action_mask_fn=(lambda seq, f=formula: _mask_fn(seq, f)) if precompute_masks else None,
        )
        if not selected:
            continue

        packed_masks: bytes | None = None
        cand_lengths: tuple[int, ...] = ()
        if precompute_masks:
            assert truth_mask is not None
            all_masks_list = [truth_mask, *[m for *_, m in selected if m is not None]]
            max_steps = max(m.shape[0] for m in all_masks_list)
            vocab_size = truth_mask.shape[1]
            padded_masks = np.zeros((len(all_masks_list), max_steps, vocab_size), dtype=np.bool_)
            for idx_m, m in enumerate(all_masks_list):
                padded_masks[idx_m, : m.shape[0]] = m
            packed_masks = pack_action_masks(padded_masks)
            cand_lengths = tuple(m.shape[0] for m in all_masks_list)

        results.append(
            {
                "query_idx": item["query_idx"],
                "truth_tokens": truth_tokens,
                "neg_smiles": tuple(s[0] for s in selected),
                "neg_connectivity_keys": tuple(s[1] for s in selected),
                "neg_tokens": tuple(s[2] for s in selected),
                "neg_beam_scores": tuple(s[3] for s in selected),
                "neg_tanimotos": tuple(s[4] for s in selected),
                "truth_beam_rank": truth_rank,
                "truth_beam_score": truth_score,
                "packed_action_masks": packed_masks,
                "mask_vocab_size": len(writer.vocabulary) if precompute_masks else 0,
                "cand_lengths": cand_lengths,
            }
        )
    return results


def _group_to_dict(group: DpoGroupRecord) -> dict[str, Any]:
    return {
        "query_id": group.query_id,
        "structure_key": group.structure_key,
        "connectivity_key": group.connectivity_key,
        "source": group.source,
        "adduct_code": int(group.adduct_code),
        "precursor_mz": float(group.precursor_mz),
        "formula_ion_mz": float(group.formula_ion_mz),
        "mzs": group.mzs.astype(np.float32),
        "intensities": group.intensities.astype(np.float32),
        "truth_smiles": group.truth_smiles,
        "truth_tokens": list(group.truth_tokens),
        "heavy_atoms": list(group.heavy_atoms),
        "hydrogens": int(group.hydrogens),
        "neg_smiles": list(group.neg_smiles),
        "neg_connectivity_keys": list(group.neg_connectivity_keys),
        "neg_tokens": [list(t) for t in group.neg_tokens],
        "neg_beam_scores": list(group.neg_beam_scores),
        "neg_tanimotos": list(group.neg_tanimotos),
        "truth_beam_rank": int(group.truth_beam_rank),
        "truth_beam_score": group.truth_beam_score,
        "rte_vector": None if group.rte_vector is None else group.rte_vector.astype(np.float32),
        "fp_vector": None if group.fp_vector is None else group.fp_vector.astype(np.float16),
        "analog_struct_indices": None
        if group.analog_struct_indices is None
        else group.analog_struct_indices.astype(np.int32),
        "analog_catalog_indices": None
        if group.analog_catalog_indices is None
        else group.analog_catalog_indices.astype(np.int32),
        "analog_sims": None if group.analog_sims is None else group.analog_sims.astype(np.float32),
        "packed_action_masks": group.packed_action_masks,
        "mask_vocab_size": int(group.mask_vocab_size),
        "cand_lengths": list(group.cand_lengths),
    }


def _dict_to_group(d: dict[str, Any]) -> DpoGroupRecord:
    return DpoGroupRecord(
        query_id=d["query_id"],
        structure_key=d["structure_key"],
        connectivity_key=d["connectivity_key"],
        source=d["source"],
        adduct_code=int(d["adduct_code"]),
        precursor_mz=float(d["precursor_mz"]),
        formula_ion_mz=float(d["formula_ion_mz"]),
        mzs=np.asarray(d["mzs"], dtype=np.float32),
        intensities=np.asarray(d["intensities"], dtype=np.float32),
        truth_smiles=d["truth_smiles"],
        truth_tokens=tuple(int(x) for x in d["truth_tokens"]),
        heavy_atoms=tuple(int(x) for x in d["heavy_atoms"]),
        hydrogens=int(d["hydrogens"]),
        neg_smiles=tuple(d["neg_smiles"]),
        neg_connectivity_keys=tuple(d["neg_connectivity_keys"]),
        neg_tokens=tuple(tuple(int(x) for x in t) for t in d["neg_tokens"]),
        neg_beam_scores=tuple(float(x) for x in d["neg_beam_scores"]),
        neg_tanimotos=tuple(float(x) for x in d["neg_tanimotos"]),
        truth_beam_rank=int(d["truth_beam_rank"]),
        truth_beam_score=None if d["truth_beam_score"] is None else float(d["truth_beam_score"]),
        rte_vector=None if d["rte_vector"] is None else np.asarray(d["rte_vector"], dtype=np.float32),
        fp_vector=None if d["fp_vector"] is None else np.asarray(d["fp_vector"], dtype=np.float16),
        analog_struct_indices=None
        if d["analog_struct_indices"] is None
        else np.asarray(d["analog_struct_indices"], dtype=np.int32),
        analog_catalog_indices=None
        if d["analog_catalog_indices"] is None
        else np.asarray(d["analog_catalog_indices"], dtype=np.int32),
        analog_sims=None if d["analog_sims"] is None else np.asarray(d["analog_sims"], dtype=np.float32),
        packed_action_masks=d["packed_action_masks"],
        mask_vocab_size=int(d.get("mask_vocab_size", 0)),
        cand_lengths=tuple(int(x) for x in d.get("cand_lengths", ())),
    )


def save_rollout_shard(path: Path, groups: Sequence[DpoGroupRecord], exclusions: ValidationExclusions) -> Path:
    """Verify zero validation overlap on `groups`, then atomically save a compact torch rollout shard."""
    verify_zero_leak(groups, exclusions, recheck_connectivity=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.partial")
    torch.save([_group_to_dict(g) for g in groups], tmp)
    tmp.replace(path)
    return path


def load_rollout_shards(directory: Path) -> list[DpoGroupRecord]:
    """Load and merge all completed `shard_*.pt` rollout files in sorted order."""
    paths = sorted(directory.glob("shard_*.pt"))
    if not paths:
        raise FileNotFoundError(f"no rollout shards matching shard_*.pt in {directory}")
    groups: list[DpoGroupRecord] = []
    for path in paths:
        rows = torch.load(io.BytesIO(path.read_bytes()), map_location="cpu", weights_only=False)
        groups.extend(_dict_to_group(row) for row in rows)
    return groups


def retrieve_with_indices(
    retriever: BankAnalogRetriever,
    mzs: torch.Tensor,
    intensities: torch.Tensor,
    precursor_mzs: torch.Tensor,
    adduct_codes: torch.Tensor,
    *,
    excluded_connectivity_keys: Sequence[str | None],
    excluded_structure_keys: Sequence[str | None],
    query_vectors: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, Any]:
    """Retrieve analog slots using `retriever` and also return exact Path-1/Path-2 representative structure indices."""
    from src.decoder.analog_bank import _concat_analog_batches

    cfg = retriever.config
    batch = len(mzs)
    query_z = retriever._query_z(mzs, intensities, precursor_mzs, adduct_codes, query_vectors)

    def _path_with_ids(index, top_k: int, threshold: float):
        if batch == 0 or top_k <= 0 or len(index.unique_connectivity_keys) == 0 or len(index._tensors["vectors"]) == 0:
            ab = index._empty_batch(batch, max(top_k, 0))
            return ab, np.full((batch, max(top_k, 0)), -1, dtype=np.int32)
        row_excluded = index._row_excluded_ids(batch, excluded_connectivity_keys, excluded_structure_keys)
        top_sims, top_conns = index._search_connectivity(query_z, row_excluded, top_k)
        ab = index._assemble_batch(top_sims, top_conns, precursor_mzs, adduct_codes, threshold)
        rep = index._tensors["representative_structure"][top_conns.clamp_min(0)]
        rep = torch.where(ab.present, rep, torch.full_like(rep, -1))
        return ab, rep.cpu().numpy().astype(np.int32)

    p1_batch, p1_rep = _path_with_ids(retriever._primary, cfg.top_k, cfg.min_similarity)
    if cfg.catalog_top_k > 0 and retriever._catalog is not None:
        p2_batch, p2_rep = _path_with_ids(retriever._catalog, cfg.catalog_top_k, cfg.catalog_min_similarity)
        combined = _concat_analog_batches(p1_batch, p2_batch)
        all_sims = combined.similarities.float().cpu().numpy().astype(np.float32)
        return p1_rep, p2_rep, all_sims, combined
    all_sims = p1_batch.similarities.float().cpu().numpy().astype(np.float32)
    return (
        p1_rep,
        None,
        all_sims,
        p1_batch.model_copy(update={"sources": None}) if cfg.catalog_top_k == 0 else p1_batch,
    )


def _optimizer_step(
    network: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    grad_clip: float,
) -> torch.Tensor:
    if grad_clip == GRADIENT_NORM:
        return step_with_scaler(network, optimizer, scheduler, scaler)
    if scaler.is_enabled():
        scaler.unscale_(optimizer)
    gradient = torch.nn.utils.clip_grad_norm_(network.parameters(), grad_clip)
    if scaler.is_enabled():
        prev_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= prev_scale:
            scheduler.step()
    else:
        optimizer.step()
        scheduler.step()
    return gradient


class SftDpoTrainer:
    """Trains `wr1-analog-rag-v2` with SFT-anchored hard-negative listwise DPO and full Spot checkpointing."""

    def __init__(
        self,
        config: ListwiseDpoConfig,
        device: torch.device,
        checkpoint_repository: TrainingCheckpointRepository,
        identity: dict[str, Any],
    ):
        self.config = config
        self.device = device
        self.checkpoint_repository = checkpoint_repository
        self.identity = {"settings": config.model_dump(mode="json"), **identity}
        self.stopped = False
        self.last_step = 0

    def _lr_factor(self, step: int) -> float:
        cfg = self.config
        if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
            return float(step + 1) / float(max(cfg.warmup_steps, 1))
        progress = float(step - cfg.warmup_steps) / float(max(cfg.steps - cfg.warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_learning_rate_ratio + (1.0 - cfg.min_learning_rate_ratio) * cosine

    def train(
        self,
        *,
        policy: StructureDecoderNetwork,
        reference: StructureDecoderNetwork,
        groups: Sequence[DpoGroupRecord],
        exclusions: ValidationExclusions,
        bank=None,
        conditioners: dict[str, ConditioningReader] | None = None,
        resume: bool = False,
        stop_after: int | None = None,
        recheck_connectivity: bool = True,
        on_snapshot: Callable[[StructureDecoderNetwork, int, dict[str, float]], None] | None = None,
    ) -> tuple[StructureDecoderNetwork, list[dict[str, float]]]:
        if not groups:
            raise ValueError("SFT-DPO requires at least 1 rollout group")
        verify_zero_leak(groups, exclusions, recheck_connectivity=recheck_connectivity)
        logger.info(
            "Zero-leak verification passed (%d groups, recheck_connectivity=%s); moving networks to %s...",
            len(groups),
            recheck_connectivity,
            self.device,
        )

        cfg = self.config
        net_cfg = policy.config
        has_analog = net_cfg.analog_stream is not None
        if has_analog and bank is None:
            raise ValueError("analog-conditioned decoder requires `bank` during SFT-DPO training")

        reference = reference.to(self.device).eval()
        for p in reference.parameters():
            p.requires_grad_(False)
        # Keep policy dropout off (eval mode) so log pi_theta == log pi_ref at step 0 and aligns with beam eval.
        policy = policy.to(self.device).eval()
        for p in policy.parameters():
            p.requires_grad_(True)

        optimizer = torch.optim.AdamW(
            [p for p in policy.parameters() if p.requires_grad],
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            betas=(0.9, cfg.adam_beta2),
            fused=self.device.type == "cuda",
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self._lr_factor)
        amp_dtype = training_autocast_dtype(self.device)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

        torch.manual_seed(cfg.seed)
        cpu_gen = torch.Generator().manual_seed(cfg.seed)
        gen = torch.Generator(device=self.device).manual_seed(cfg.seed)

        start_step = 0
        history: list[dict[str, float]] = []
        if resume and self.checkpoint_repository.exists():
            ckpt = self.checkpoint_repository.latest()
            if ckpt is not None:
                differences = identity_differences(ckpt["identity"], self.identity)
                if differences:
                    raise ValueError("SFT-DPO checkpoint identity mismatch: " + "; ".join(differences))
                policy.load_state_dict(ckpt["network_state"])
                optimizer.load_state_dict(ckpt["optimizer_state"])
                scheduler.load_state_dict(ckpt["scheduler_state"])
                if scaler.is_enabled() and ckpt.get("scaler_state") is not None:
                    scaler.load_state_dict(ckpt["scaler_state"])
                cpu_gen.set_state(ckpt["cpu_gen"])
                gen.set_state(ckpt["torch_gen"])
                torch.set_rng_state(ckpt["torch_rng"])
                if torch.cuda.is_available() and ckpt.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
                start_step = int(ckpt["step"])
                self.last_step = start_step
                history = list(ckpt.get("history", []))
                logger.info("Resumed SFT-DPO from step %d", start_step)
        elif self.checkpoint_repository.exists() and not resume:
            raise ValueError(f"checkpoint already exists in {self.checkpoint_repository.directory}; pass resume=True")

        n_groups = len(groups)
        last_ckpt_time = time.perf_counter()
        acc = {
            "dpo": 0.0,
            "sft": 0.0,
            "kl": 0.0,
            "prior": 0.0,
            "win": 0.0,
            "rew_acc": 0.0,
            "margin": 0.0,
            "n": 0,
        }
        on_cuda = self.device.type == "cuda"
        if on_cuda:
            torch.set_float32_matmul_precision("high")
        logger.info(
            "Models ready on %s; entering SFT-DPO step loop (%d -> %d, batch_size=%d)...",
            self.device,
            start_step + 1,
            cfg.steps,
            cfg.batch_size,
        )

        for step in range(start_step + 1, cfg.steps + 1):
            step_t0 = time.perf_counter()
            batch_indices = torch.randint(0, n_groups, (cfg.batch_size,), generator=cpu_gen).tolist()
            batch_groups = [groups[idx] for idx in batch_indices]

            # Build per-step deterministic dropout masks shared identically between reference and policy.
            mzs = torch.as_tensor(np.stack([g.mzs for g in batch_groups]), device=self.device, dtype=torch.float32)
            intensities = torch.as_tensor(
                np.stack([g.intensities for g in batch_groups]), device=self.device, dtype=torch.float32
            )
            precursors = torch.as_tensor(
                [g.precursor_mz for g in batch_groups], device=self.device, dtype=torch.float32
            )
            adduct_codes = torch.as_tensor([g.adduct_code for g in batch_groups], device=self.device, dtype=torch.long)
            formula_ion_mzs = torch.as_tensor(
                [g.formula_ion_mz for g in batch_groups], device=self.device, dtype=torch.float32
            )
            heavy_atoms = torch.as_tensor(
                np.stack([g.heavy_atoms for g in batch_groups]), device=self.device, dtype=torch.long
            )
            hydrogens = torch.as_tensor([g.hydrogens for g in batch_groups], device=self.device, dtype=torch.long)
            origins = (
                torch.zeros(len(batch_groups), device=self.device, dtype=torch.long) if net_cfg.reads_origin else None
            )

            streams: dict[str, torch.Tensor] = {}
            streams_hidden: dict[str, torch.Tensor] = {}
            for s_cfg in net_cfg.streams:
                if s_cfg.name == "fp":
                    if all(g.fp_vector is not None for g in batch_groups):
                        vec = torch.as_tensor(
                            np.stack([g.fp_vector for g in batch_groups]), device=self.device, dtype=torch.float32
                        )
                    else:
                        if conditioners is None or "fp" not in conditioners:
                            raise ValueError("missing cached fp_vector and live 'fp' conditioner")
                        with torch.no_grad():
                            vec = conditioners["fp"].read(mzs, intensities, precursors, adduct_codes).float()
                    streams["fp"] = vec[:, None, :].expand(-1, s_cfg.tokens, -1)
                    if cfg.fp_dropout > 0.0:
                        streams_hidden["fp"] = (
                            torch.rand(len(batch_groups), device=self.device, generator=gen) < cfg.fp_dropout
                        )
                elif s_cfg.name == "rte":
                    if all(g.rte_vector is not None for g in batch_groups):
                        vec = torch.as_tensor(
                            np.stack([g.rte_vector for g in batch_groups]), device=self.device, dtype=torch.float32
                        )
                    else:
                        if conditioners is None or "rte" not in conditioners:
                            raise ValueError("missing cached rte_vector and live 'rte' conditioner")
                        with torch.no_grad():
                            vec = conditioners["rte"].read(mzs, intensities, precursors, adduct_codes).float()
                    streams["rte"] = vec[:, None, :].expand(-1, s_cfg.tokens, -1)
                    if cfg.rte_dropout > 0.0:
                        streams_hidden["rte"] = (
                            torch.rand(len(batch_groups), device=self.device, generator=gen) < cfg.rte_dropout
                        )

            analog_args: dict[str, torch.Tensor | None] = {}
            if has_analog:
                p1_ids = np.stack([g.analog_struct_indices for g in batch_groups])
                p2_ids = (
                    np.stack([g.analog_catalog_indices for g in batch_groups])
                    if all(g.analog_catalog_indices is not None for g in batch_groups)
                    else None
                )
                sims_np = np.stack([g.analog_sims for g in batch_groups])
                analog_args = assemble_analog_inputs_from_indices(
                    bank=bank,
                    analog_config=net_cfg.analog_stream,
                    p1_struct_ids=p1_ids,
                    p2_catalog_ids=p2_ids,
                    sims=sims_np,
                    precursor_mzs=precursors,
                    adduct_codes=adduct_codes,
                    target_heavy_atoms=heavy_atoms,
                    target_hydrogens=hydrogens,
                    adducts=net_cfg.adducts,
                    device=self.device,
                )
                if cfg.analog_slot_dropout > 0.0 and analog_args["analog_present"] is not None:
                    keep_slot = (
                        torch.rand(analog_args["analog_present"].shape, device=self.device, generator=gen)
                        >= cfg.analog_slot_dropout
                    )
                    analog_args["analog_present"] = analog_args["analog_present"] & keep_slot
            elif reads_under_formula(net_cfg, include_analogs=False):
                analog_args["target_heavy_atoms"] = heavy_atoms
                analog_args["target_hydrogens"] = hydrogens

            read_kwargs = {
                "mzs": mzs,
                "intensities": intensities,
                "precursor_mzs": precursors,
                "adduct_codes": adduct_codes,
                "streams": streams or None,
                "streams_hidden": streams_hidden or None,
                "origins": origins,
                "formula_ion_mzs": formula_ion_mzs if net_cfg.reads_formula_ion else None,
                **analog_args,
            }

            # Collate group sequences `[B, G, T]` and optional precomputed ActionLimiter masks `[B, G, T-1, V]`.
            max_cands = max(1 + len(g.neg_tokens) for g in batch_groups)
            all_seqs = [list(g.truth_tokens) for g in batch_groups] + [
                list(t) for g in batch_groups for t in g.neg_tokens
            ]
            max_seq_len = max(len(s) for s in all_seqs)
            seq_tensor = torch.full((len(batch_groups), max_cands, max_seq_len), PADDING_TOKEN, dtype=torch.long)
            cand_valid = torch.zeros((len(batch_groups), max_cands), dtype=torch.bool)
            for row, g in enumerate(batch_groups):
                seq_tensor[row, 0, : len(g.truth_tokens)] = torch.as_tensor(g.truth_tokens, dtype=torch.long)
                cand_valid[row, 0] = True
                for j, neg_tok in enumerate(g.neg_tokens, start=1):
                    seq_tensor[row, j, : len(neg_tok)] = torch.as_tensor(neg_tok, dtype=torch.long)
                    cand_valid[row, j] = True
            seq_tensor = seq_tensor.to(self.device)
            cand_valid = cand_valid.to(self.device)
            inputs = seq_tensor[:, :, :-1]
            targets = seq_tensor[:, :, 1:]

            allowed_masks: torch.Tensor | None = None
            has_masks = [g.packed_action_masks is not None for g in batch_groups]
            if cfg.use_action_mask:
                if not all(has_masks):
                    raise ValueError(
                        "use_action_mask=True requires packed_action_masks on all rollout groups "
                        "(or pass use_action_mask=False)"
                    )
                vocab_size = batch_groups[0].mask_vocab_size or len(net_cfg.vocabulary)
                allowed_masks = torch.zeros(
                    (len(batch_groups), max_cands, max_seq_len - 1, vocab_size), dtype=torch.bool
                )
                for row, g in enumerate(batch_groups):
                    assert g.packed_action_masks is not None
                    n_c = 1 + len(g.neg_tokens)
                    max_s = max(g.cand_lengths)
                    unpacked = unpack_action_masks(g.packed_action_masks, n_c, max_s, vocab_size, device=None)
                    allowed_masks[row, :n_c, :max_s] = unpacked
                allowed_masks = allowed_masks.to(self.device)

            flat_inputs = inputs.reshape(len(batch_groups) * max_cands, max_seq_len - 1)
            flat_heavy = heavy_atoms[:, None, :].expand(-1, max_cands, -1).reshape(len(batch_groups) * max_cands, -1)
            flat_hyd = hydrogens[:, None].expand(-1, max_cands).reshape(len(batch_groups) * max_cands)
            if step == start_step + 1:
                logger.info(
                    "Step %d: batch & analog inputs ready (%.2fs, seq_len=%d, cands=%d)",
                    step,
                    time.perf_counter() - step_t0,
                    max_seq_len,
                    max_cands,
                )

            # 1) Frozen reference pass under identical conditioning & autocast.
            with (
                torch.no_grad(),
                torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None),
            ):
                ref_mem, ref_pad = reference.read(**read_kwargs)
                ref_mem_exp = (
                    ref_mem[:, None]
                    .expand(-1, max_cands, -1, -1)
                    .reshape(len(batch_groups) * max_cands, ref_mem.shape[1], ref_mem.shape[2])
                )
                ref_pad_exp = (
                    ref_pad[:, None].expand(-1, max_cands, -1).reshape(len(batch_groups) * max_cands, ref_pad.shape[1])
                )
                ref_logits_flat = reference.write(flat_inputs, flat_heavy, flat_hyd, ref_mem_exp, ref_pad_exp)
                ref_logits = ref_logits_flat.view(len(batch_groups), max_cands, max_seq_len - 1, -1)
                ref_seq_logp, _ = masked_sequence_log_probabilities(
                    ref_logits, targets, allowed_masks, length_normalize=cfg.length_normalize
                )
                ref_truth_logits = ref_logits[:, 0].float()
            if step == start_step + 1:
                logger.info("Step %d: frozen reference pass done (%.2fs)", step, time.perf_counter() - step_t0)

            # 2) Trainable policy pass & optimization.
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
                pol_mem, pol_pad = policy.read(**read_kwargs)
                pol_mem_exp = (
                    pol_mem[:, None]
                    .expand(-1, max_cands, -1, -1)
                    .reshape(len(batch_groups) * max_cands, pol_mem.shape[1], pol_mem.shape[2])
                )
                pol_pad_exp = (
                    pol_pad[:, None].expand(-1, max_cands, -1).reshape(len(batch_groups) * max_cands, pol_pad.shape[1])
                )
                pol_logits_flat = policy.write(flat_inputs, flat_heavy, flat_hyd, pol_mem_exp, pol_pad_exp)
                pol_logits = pol_logits_flat.view(len(batch_groups), max_cands, max_seq_len - 1, -1)
                prior_truth_logits = None
                if cfg.prior_sft_weight > 0.0:
                    p_mem, p_pad = policy.prior_memory(len(batch_groups))
                    prior_truth_logits = policy.write(inputs[:, 0], heavy_atoms, hydrogens, p_mem, p_pad)

            loss_out = sft_anchored_listwise_dpo_loss_from_ref_scores(
                policy_logits=pol_logits,
                ref_seq_logp=ref_seq_logp,
                ref_truth_logits=ref_truth_logits,
                targets=targets,
                cand_valid=cand_valid,
                allowed_masks=allowed_masks,
                beta=cfg.beta,
                lambda_sft=cfg.lambda_sft,
                lambda_kl=cfg.lambda_kl,
                prior_truth_logits=prior_truth_logits,
                prior_sft_weight=cfg.prior_sft_weight,
                length_normalize=cfg.length_normalize,
            )
            if not torch.isfinite(loss_out.total_loss):
                raise RuntimeError(f"non-finite SFT-DPO loss at step {step}: {loss_out.total_loss}")
            (scaler.scale(loss_out.total_loss) if scaler.is_enabled() else loss_out.total_loss).backward()
            grad_norm = _optimizer_step(policy, optimizer, scheduler, scaler, cfg.grad_clip)
            if step == start_step + 1:
                logger.info("Step %d: policy+backward+optimizer done (%.2fs)", step, time.perf_counter() - step_t0)
            if not math.isfinite(float(grad_norm)):
                logger.warning("Step %d: non-finite gradient norm (skipped/scaled)", step)

            acc["dpo"] += loss_out.dpo_loss
            acc["sft"] += loss_out.sft_loss
            acc["kl"] += loss_out.kl_loss
            acc["prior"] += loss_out.prior_sft_loss
            acc["win"] += loss_out.win_rate
            acc["rew_acc"] += loss_out.reward_accuracy
            acc["margin"] += loss_out.policy_margin
            acc["n"] += 1
            self.last_step = step

            if step == 1 or step % cfg.log_every == 0 or step == cfg.steps:
                d = max(acc["n"], 1)
                row = {
                    "step": step,
                    "dpo_loss": acc["dpo"] / d,
                    "sft_loss": acc["sft"] / d,
                    "kl_loss": acc["kl"] / d,
                    "prior_sft_loss": acc["prior"] / d,
                    "win_rate": acc["win"] / d,
                    "reward_accuracy": acc["rew_acc"] / d,
                    "policy_margin": acc["margin"] / d,
                    "lr": float(scheduler.get_last_lr()[0]),
                }
                history.append(row)
                logger.info(
                    "SFT-DPO step %d/%d | dpo=%.4f sft=%.4f kl=%.5f prior=%.4f | "
                    "win=%.3f rew_acc=%.3f margin=%+.3f | lr=%.2e",
                    step,
                    cfg.steps,
                    row["dpo_loss"],
                    row["sft_loss"],
                    row["kl_loss"],
                    row["prior_sft_loss"],
                    row["win_rate"],
                    row["reward_accuracy"],
                    row["policy_margin"],
                    row["lr"],
                )
                acc = {
                    "dpo": 0.0,
                    "sft": 0.0,
                    "kl": 0.0,
                    "prior": 0.0,
                    "win": 0.0,
                    "rew_acc": 0.0,
                    "margin": 0.0,
                    "n": 0,
                }

            if on_snapshot is not None and (step % cfg.snapshot_every == 0 or step == cfg.steps):
                metrics = history[-1] if history else {"step": step}
                on_snapshot(policy, step, metrics)

            if (
                step % cfg.checkpoint_every == 0
                or step == cfg.steps
                or step == stop_after
                or (time.perf_counter() - last_ckpt_time > 60.0 * cfg.checkpoint_minutes)
            ):
                self.checkpoint_repository.save(
                    {
                        "identity": self.identity,
                        "step": step,
                        "network_state": {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        **({"scaler_state": scaler.state_dict()} if scaler.is_enabled() else {}),
                        "cpu_gen": cpu_gen.get_state(),
                        "torch_gen": gen.get_state(),
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                        "history": history,
                    },
                    step,
                )
                last_ckpt_time = time.perf_counter()

            if stop_after is not None and step >= stop_after:
                self.stopped = True
                break

        return policy.eval(), history
