
from __future__ import annotations

import logging
import math
import multiprocessing as mp
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from pydantic import ConfigDict, Field
from torch.nn import functional

from src.common.datamodels import FrozenModel
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.decoder.bit_trainer import identity_differences
from src.decoder.conditioning import ConditioningReader
from src.decoder.datamodels import StructureDecoderConfig
from src.decoder.network import StructureDecoderNetwork
from src.decoder.peak_groups import reads_under_formula
from src.decoder.sft_dpo import DpoGroupRecord, ValidationExclusions, verify_zero_leak
from src.decoder.structure_tokens import (
    PADDING_TOKEN,
    UNKNOWN_TOKEN,
    StructureVocabulary,
    structure_description,
)
from src.decoder.trainer import GRADIENT_NORM, step_with_scaler, training_autocast_dtype

logger = logging.getLogger(__name__)


class JudgeDiscConfig(FrozenModel):

    steps: int = Field(default=3_000, ge=1)
    batch_size: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=1.5e-5, gt=0.0)
    warmup_steps: int = Field(default=150, ge=0)
    min_learning_rate_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    adam_beta2: float = Field(default=0.999, gt=0.0, lt=1.0)
    grad_clip: float = Field(default=1.0, gt=0.0)

    # Discriminative objective: length-normalized DPO + dec_spectra-matched listwise CE.
    beta_norm: float = Field(default=2.0, gt=0.0)
    w_dpo_norm: float = Field(default=0.5, ge=0.0)
    tau_judge: float = Field(default=2.5, gt=0.0)
    w_ce_judge: float = Field(default=0.2, ge=0.0)

    # Anti-drift / scale-preservation SFT + full-candidate KL lock across spectra and formula prior.
    lambda_sft: float = Field(default=1.0, ge=0.5)
    lambda_kl_spec: float = Field(default=1.0, ge=0.0)
    lambda_kl_prior: float = Field(default=1.0, ge=0.0)
    prior_sft_weight: float = Field(default=0.2, ge=0.0)

    snapshot_every: int = Field(default=500, ge=1)
    checkpoint_every: int = Field(default=500, ge=1)
    checkpoint_minutes: float = Field(default=20.0, gt=0.0)
    log_every: int = Field(default=50, ge=1)
    seed: int = 42


class JudgeDiscLossResult(FrozenModel):
    """Differentiable total loss and detached diagnostic telemetry for one Judge-discriminative batch."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    total_loss: torch.Tensor
    dpo_norm_loss: float
    ce_judge_loss: float
    sft_loss: float
    prior_sft_loss: float
    kl_spec_loss: float
    kl_prior_loss: float
    spec_win_rate: float
    net_win_rate: float
    spec_margin: float
    net_margin: float
    active_queries: int


def unmasked_sequence_log_probabilities(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    length_normalize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact unmasked token `log_softmax` sequence log-probs matching `StructureDecoderNetwork.log_probabilities`.

    Args:
        logits: `[..., T, V]` unnormalized vocabulary logits.
        targets: `[..., T]` target token IDs (shifted targets `seq[:, 1:]`), padded with `PADDING_TOKEN`.
        length_normalize: When True, divide each sequence total by its non-padding token count.

    Returns:
        `(seq_logp, valid_counts)` where padded token positions contribute strictly 0 loss and 0 gradient.
    """
    valid_mask = targets != PADDING_TOKEN
    safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))
    log_probs = functional.log_softmax(logits.float(), dim=-1)
    token_logp = log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    token_logp = torch.where(valid_mask, token_logp, torch.zeros_like(token_logp))
    seq_logp = token_logp.sum(dim=-1)
    counts = valid_mask.sum(dim=-1)
    if length_normalize:
        seq_logp = seq_logp / counts.clamp_min(1).to(seq_logp.dtype)
    return seq_logp, counts


def token_forward_kl(
    ref_logits: torch.Tensor,
    pol_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    cand_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean token-level forward `KL(pi_ref || pi_theta)` over non-padding positions across active candidates."""
    valid_tok = targets != PADDING_TOKEN
    if cand_valid is not None:
        valid_tok = valid_tok & cand_valid[..., None]
    n_tok = valid_tok.sum().clamp_min(1).to(torch.float32)
    ref_lp = functional.log_softmax(ref_logits.float(), dim=-1)
    pol_lp = functional.log_softmax(pol_logits.float(), dim=-1)
    tok_kl = (ref_lp.exp() * (ref_lp - pol_lp)).sum(dim=-1)
    tok_kl = torch.where(valid_tok, tok_kl, torch.zeros_like(tok_kl))
    return tok_kl.sum() / n_tok


def _listwise_softmax_nll(scores: torch.Tensor, cand_valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Listwise cross-entropy placing index 0 (`truth`) over `cand_valid` candidates (`[B, G]`)."""
    has_neg = (cand_valid[:, 0]) & (cand_valid[:, 1:].sum(dim=-1) >= 1)
    masked = scores.masked_fill(~cand_valid, -1e9)
    log_z = torch.logsumexp(masked, dim=-1)
    loss_per_query = -(scores[:, 0] - log_z)
    loss_per_query = torch.where(has_neg, loss_per_query, torch.zeros_like(loss_per_query))
    return loss_per_query, has_neg


def judge_discriminative_loss_from_ref_scores(
    *,
    policy_spec_logits: torch.Tensor,
    ref_spec_sum: torch.Tensor,
    ref_spec_mean: torch.Tensor,
    ref_spec_logits: torch.Tensor,
    policy_prior_logits: torch.Tensor,
    ref_prior_sum: torch.Tensor,
    ref_prior_logits: torch.Tensor,
    targets: torch.Tensor,
    cand_valid: torch.Tensor,
    beta_norm: float = 2.0,
    w_dpo_norm: float = 0.5,
    tau_judge: float = 2.5,
    w_ce_judge: float = 0.2,
    lambda_sft: float = 1.0,
    lambda_kl_spec: float = 1.0,
    lambda_kl_prior: float = 1.0,
    prior_sft_weight: float = 0.2,
) -> JudgeDiscLossResult:
    """Compute pure discriminative Judge loss aligning `dec_spectra` & `dec_net` without length bias or drift.

    Arguments follow `[B, G, T, V]` for candidate logits (`G=0` ground truth `y*`, `G>=1` beam hard negatives).
    """
    if policy_spec_logits.ndim != 4 or policy_prior_logits.ndim != 4:
        raise ValueError("expected 4D [B, G, T, V] logits")

    pol_spec_sum, counts = unmasked_sequence_log_probabilities(policy_spec_logits, targets, length_normalize=False)
    pol_spec_mean = pol_spec_sum / counts.clamp_min(1).to(pol_spec_sum.dtype)

    pol_prior_sum, _ = unmasked_sequence_log_probabilities(policy_prior_logits, targets, length_normalize=False)

    # 1) Length-normalized reference-anchored listwise DPO (cancels SMILES length diffs via pol - ref per token).
    delta_norm = pol_spec_mean - ref_spec_mean.float()
    dpo_per_q, has_neg = _listwise_softmax_nll(beta_norm * delta_norm, cand_valid)
    n_active = int(has_neg.sum().item())
    dpo_norm_loss = dpo_per_q.sum() / max(n_active, 1)

    # 2) Exact `judge.score()` (`dec_spectra`) listwise softmax CE (focuses updates on flipped/near-margin pairs).
    ce_per_q, _ = _listwise_softmax_nll(pol_spec_sum / tau_judge, cand_valid)
    ce_judge_loss = ce_per_q.sum() / max(n_active, 1)

    # 3) Ground-truth SFT token NLL anchors (spectra-conditioned + formula-prior).
    truth_counts = counts[:, 0].clamp_min(1).to(pol_spec_sum.dtype)
    sft_loss = (-pol_spec_sum[:, 0] / truth_counts).mean()
    prior_sft_loss = (-pol_prior_sum[:, 0] / truth_counts).mean()

    # 4) Full-candidate forward KL trust region on BOTH `spectra` and `prior_memory` across `y*` + `{y_neg}`.
    kl_spec_loss = token_forward_kl(ref_spec_logits, policy_spec_logits, targets, cand_valid=cand_valid)
    kl_prior_loss = token_forward_kl(ref_prior_logits, policy_prior_logits, targets, cand_valid=cand_valid)

    total = (
        w_dpo_norm * dpo_norm_loss
        + w_ce_judge * ce_judge_loss
        + lambda_sft * sft_loss
        + prior_sft_weight * prior_sft_loss
        + lambda_kl_spec * kl_spec_loss
        + lambda_kl_prior * kl_prior_loss
    )

    with torch.no_grad():
        pol_net = pol_spec_sum - pol_prior_sum
        if n_active > 0:
            neg_valid = cand_valid[:, 1:]
            spec_neg_max = pol_spec_sum[:, 1:].masked_fill(~neg_valid, -1e9).max(dim=-1).values
            net_neg_max = pol_net[:, 1:].masked_fill(~neg_valid, -1e9).max(dim=-1).values
            spec_margin_t = pol_spec_sum[:, 0] - spec_neg_max
            net_margin_t = pol_net[:, 0] - net_neg_max
            spec_margin = float(spec_margin_t[has_neg].mean().item())
            net_margin = float(net_margin_t[has_neg].mean().item())
            spec_win = float((spec_margin_t[has_neg] > 0).float().mean().item())
            net_win = float((net_margin_t[has_neg] > 0).float().mean().item())
        else:
            spec_margin = 0.0
            net_margin = 0.0
            spec_win = 0.0
            net_win = 0.0
        _ = (ref_spec_sum, ref_prior_sum)

    return JudgeDiscLossResult(
        total_loss=total,
        dpo_norm_loss=float(dpo_norm_loss.detach()),
        ce_judge_loss=float(ce_judge_loss.detach()),
        sft_loss=float(sft_loss.detach()),
        prior_sft_loss=float(prior_sft_loss.detach()),
        kl_spec_loss=float(kl_spec_loss.detach()),
        kl_prior_loss=float(kl_prior_loss.detach()),
        spec_win_rate=spec_win,
        net_win_rate=net_win,
        spec_margin=spec_margin,
        net_margin=net_margin,
        active_queries=n_active,
    )


SUPPORTED_CONDITIONING_STREAMS: frozenset[str] = frozenset(("fp", "rte"))
CANONICALIZE_PARALLEL_THRESHOLD = 2_000


def _canonical_token_worker(args: tuple[list[str], tuple[str, ...], int]) -> list[tuple[int, ...] | None]:
    smiles_chunk, vocabulary_tokens, max_tokens = args
    vocab = StructureVocabulary(vocabulary_tokens)
    out: list[tuple[int, ...] | None] = []
    for smi in smiles_chunk:
        desc = structure_description(smi)
        if desc is None or len(desc.tokens) > max_tokens:
            out.append(None)
            continue
        nums = tuple(vocab.numbers(desc))
        out.append(None if UNKNOWN_TOKEN in nums else nums)
    return out


def canonicalize_rollout_groups(
    groups: Sequence[DpoGroupRecord],
    network_config: StructureDecoderConfig,
    *,
    workers: int = 1,
) -> list[DpoGroupRecord]:
    """Re-tokenize all `truth_smiles` and `neg_smiles` via RDKit canonical `structure_description` matching
    `DecoderStructureJudge._sequence` bit-for-bit.

    Crucial because beam rollouts emit non-canonical token spellings (`~12.5%` of negatives across `42.9%` of groups),
    whereas `DecoderStructureJudge` always scores canonical SMILES spellings at inference time.
    """
    if not groups:
        return []
    unique_smiles = list(
        dict.fromkeys([g.truth_smiles for g in groups] + [smi for g in groups for smi in g.neg_smiles])
    )
    vocab_tokens = tuple(network_config.vocabulary)
    max_tokens = int(network_config.max_tokens)
    if workers > 1 and len(unique_smiles) >= CANONICALIZE_PARALLEL_THRESHOLD:
        chunk_size = max(1, (len(unique_smiles) + workers - 1) // workers)
        tasks = [
            (unique_smiles[i : i + chunk_size], vocab_tokens, max_tokens)
            for i in range(0, len(unique_smiles), chunk_size)
        ]
        encoded_list: list[tuple[int, ...] | None] = []
        with mp.get_context("spawn").Pool(workers) as pool:
            for part in pool.map(_canonical_token_worker, tasks):
                encoded_list.extend(part)
    else:
        encoded_list = _canonical_token_worker((unique_smiles, vocab_tokens, max_tokens))

    token_map = dict(zip(unique_smiles, encoded_list, strict=True))
    changed_truth = 0
    changed_neg = 0
    affected_groups = 0
    dropped_neg = 0
    total_neg = 0
    updated: list[DpoGroupRecord] = []

    for g in groups:
        canon_truth = token_map.get(g.truth_smiles)
        if canon_truth is None:
            raise ValueError(f"rollout truth {g.query_id} ({g.truth_smiles!r}) is not scorable by target Judge")
        if canon_truth != g.truth_tokens:
            changed_truth += 1

        new_neg_smiles: list[str] = []
        new_neg_cks: list[str] = []
        new_neg_tokens: list[tuple[int, ...]] = []
        new_neg_scores: list[float] = []
        new_neg_tans: list[float] = []
        group_neg_changed = False
        for smi, ckey, orig_tok, bscore, tan in zip(
            g.neg_smiles, g.neg_connectivity_keys, g.neg_tokens, g.neg_beam_scores, g.neg_tanimotos, strict=True
        ):
            total_neg += 1
            ctok = token_map.get(smi)
            if ctok is None:
                dropped_neg += 1
                continue
            if ctok != orig_tok:
                changed_neg += 1
                group_neg_changed = True
            new_neg_smiles.append(smi)
            new_neg_cks.append(ckey)
            new_neg_tokens.append(ctok)
            new_neg_scores.append(bscore)
            new_neg_tans.append(tan)

        if group_neg_changed or canon_truth != g.truth_tokens:
            affected_groups += 1
        updated.append(
            g.model_copy(
                update={
                    "truth_tokens": canon_truth,
                    "neg_smiles": tuple(new_neg_smiles),
                    "neg_connectivity_keys": tuple(new_neg_cks),
                    "neg_tokens": tuple(new_neg_tokens),
                    "neg_beam_scores": tuple(new_neg_scores),
                    "neg_tanimotos": tuple(new_neg_tans),
                }
            )
        )

    logger.info(
        "Canonicalized rollout tokens (%d groups): truth_changed=%d, neg_changed=%d/%d (affected=%d, dropped=%d)",
        len(groups),
        changed_truth,
        changed_neg,
        total_neg,
        affected_groups,
        dropped_neg,
    )
    return updated


def precompute_raw_conditioner_streams(
    groups: Sequence[DpoGroupRecord],
    network_config: StructureDecoderConfig,
    conditioners: dict[str, ConditioningReader] | None,
    device: torch.device,
    *,
    batch_size: int = 256,
) -> list[DpoGroupRecord]:
    """Recompute raw uncalibrated `ConditioningReader` vectors (`pt-fp-sep`, `rte-1b-all`) matching Judge inference.

    Crucial because `wr1` rollout shards stored calibrated `rte_vector` (`calibration.npz`), whereas echo-free
    `ws-fp4-rte4-cd30` reads raw uncalibrated `rte-1b-all` and fp32 `pt-fp-sep` at Judge time.
    """
    stream_names = [s.name for s in network_config.streams]
    unsupported = [s for s in stream_names if s not in SUPPORTED_CONDITIONING_STREAMS]
    if unsupported:
        raise ValueError(f"unsupported Judge-disc conditioning stream(s): {unsupported}")
    if not stream_names or not groups:
        return list(groups)
    if conditioners is None:
        raise ValueError("conditioners required to recompute raw uncalibrated conditioning streams")
    for s_name in stream_names:
        if s_name not in conditioners:
            raise ValueError(f"missing conditioning reader {s_name!r} for {stream_names}")

    n = len(groups)
    raw_vecs: dict[str, np.ndarray] = {}
    for s_cfg in network_config.streams:
        raw_vecs[s_cfg.name] = np.zeros((n, s_cfg.features), dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sub = groups[start:end]
        mzs = torch.as_tensor(np.stack([g.mzs for g in sub]), device=device, dtype=torch.float32)
        ints = torch.as_tensor(np.stack([g.intensities for g in sub]), device=device, dtype=torch.float32)
        prec = torch.as_tensor([g.precursor_mz for g in sub], device=device, dtype=torch.float32)
        add = torch.as_tensor([g.adduct_code for g in sub], device=device, dtype=torch.long)
        with torch.no_grad():
            for s_cfg in network_config.streams:
                vec = conditioners[s_cfg.name].read(mzs, ints, prec, add).float().cpu().numpy().astype(np.float32)
                raw_vecs[s_cfg.name][start:end] = vec

    has_fp = "fp" in raw_vecs
    has_rte = "rte" in raw_vecs
    return [
        g.model_copy(
            update={
                "fp_vector": raw_vecs["fp"][idx] if has_fp else g.fp_vector,
                "rte_vector": raw_vecs["rte"][idx] if has_rte else g.rte_vector,
            }
        )
        for idx, g in enumerate(groups)
    ]


def _write_valid_candidates(
    net: StructureDecoderNetwork,
    mem: torch.Tensor,
    pad: torch.Tensor,
    flat_inputs: torch.Tensor,
    flat_heavy: torch.Tensor,
    flat_hyd: torch.Tensor,
    cand_valid: torch.Tensor,
) -> torch.Tensor:
    """Run `net.write` strictly over `cand_valid` rows so empty candidate slots never enter Transformer attention."""
    bsz, max_cands = cand_valid.shape
    seq_len = flat_inputs.shape[1]
    vocab_size = len(net.config.vocabulary)
    mem_exp = mem[:, None].expand(-1, max_cands, -1, -1).reshape(bsz * max_cands, mem.shape[1], mem.shape[2])
    pad_exp = pad[:, None].expand(-1, max_cands, -1).reshape(bsz * max_cands, pad.shape[1])
    if bool(cand_valid.all()):
        return net.write(flat_inputs, flat_heavy, flat_hyd, mem_exp, pad_exp).view(bsz, max_cands, seq_len, vocab_size)
    valid_flat = cand_valid.reshape(-1)
    valid_logits = net.write(
        flat_inputs[valid_flat],
        flat_heavy[valid_flat],
        flat_hyd[valid_flat],
        mem_exp[valid_flat],
        pad_exp[valid_flat],
    )
    out = valid_logits.new_zeros((bsz * max_cands, seq_len, vocab_size))
    out[valid_flat] = valid_logits
    return out.view(bsz, max_cands, seq_len, vocab_size)


class JudgeDiscTrainer:
    """Resumable Judge-only discriminative trainer for `ws-fp4-rte4-cd30`."""

    def __init__(
        self,
        config: JudgeDiscConfig,
        device: torch.device,
        checkpoint_repository: TrainingCheckpointRepository,
        identity: dict[str, Any],
    ):
        self.config = config
        self.device = device
        self.checkpoint_repository = checkpoint_repository
        self.identity = {**identity, "config": config.model_dump(mode="json")}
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
        resume: bool = False,
        stop_after: int | None = None,
        recheck_connectivity: bool = True,
        on_snapshot: Callable[[StructureDecoderNetwork, int, dict[str, float]], None] | None = None,
    ) -> tuple[StructureDecoderNetwork, list[dict[str, float]]]:
        if not groups:
            raise ValueError("Judge-discriminative training requires at least 1 rollout group")
        if policy.config.analog_stream is not None:
            raise ValueError("EXP-ws-fp4-judge-disc targets echo-free analog_stream=None decoders only")
        verify_zero_leak(groups, exclusions, recheck_connectivity=recheck_connectivity)
        logger.info(
            "Zero-leak verification passed (%d groups, recheck_connectivity=%s); moving networks to %s...",
            len(groups),
            recheck_connectivity,
            self.device,
        )

        cfg = self.config
        net_cfg = policy.config

        reference = reference.to(self.device).eval()
        for p in reference.parameters():
            p.requires_grad_(False)
        # Keep policy in .eval() so dropout=0 aligns 100% with DecoderStructureJudge inference and step-0 KL==0.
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
                    raise ValueError("Judge-disc checkpoint identity mismatch: " + "; ".join(differences))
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
                logger.info("Resumed Judge-discriminative trainer from step %d", start_step)
        elif self.checkpoint_repository.exists() and not resume:
            raise ValueError(f"checkpoint already exists in {self.checkpoint_repository.directory}; pass resume=True")

        n_groups = len(groups)
        last_ckpt_time = time.perf_counter()
        acc = {
            "dpo": 0.0,
            "ce": 0.0,
            "sft": 0.0,
            "prior_sft": 0.0,
            "kl_spec": 0.0,
            "kl_prior": 0.0,
            "spec_win": 0.0,
            "net_win": 0.0,
            "spec_margin": 0.0,
            "net_margin": 0.0,
            "n": 0,
        }
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        logger.info(
            "Models ready on %s; entering Judge-discriminative step loop (%d -> %d, batch_size=%d)...",
            self.device,
            start_step + 1,
            cfg.steps,
            cfg.batch_size,
        )

        under_formula = reads_under_formula(net_cfg, include_analogs=False)
        for step in range(start_step + 1, cfg.steps + 1):
            step_t0 = time.perf_counter()
            batch_indices = torch.randint(0, n_groups, (cfg.batch_size,), generator=cpu_gen).tolist()
            batch_groups = [groups[idx] for idx in batch_indices]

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
            for s_cfg in net_cfg.streams:
                if s_cfg.name == "fp":
                    if not all(g.fp_vector is not None for g in batch_groups):
                        raise ValueError("missing raw fp_vector in rollout group")
                    vec = torch.as_tensor(
                        np.stack([g.fp_vector for g in batch_groups]), device=self.device, dtype=torch.float32
                    )
                    streams["fp"] = vec[:, None, :].expand(-1, s_cfg.tokens, -1)
                elif s_cfg.name == "rte":
                    if not all(g.rte_vector is not None for g in batch_groups):
                        raise ValueError("missing raw rte_vector in rollout group")
                    vec = torch.as_tensor(
                        np.stack([g.rte_vector for g in batch_groups]), device=self.device, dtype=torch.float32
                    )
                    streams["rte"] = vec[:, None, :].expand(-1, s_cfg.tokens, -1)
                else:
                    raise ValueError(f"unsupported Judge-disc conditioning stream {s_cfg.name!r}")

            read_kwargs: dict[str, Any] = {
                "mzs": mzs,
                "intensities": intensities,
                "precursor_mzs": precursors,
                "adduct_codes": adduct_codes,
                "streams": streams or None,
                "streams_hidden": None,
                "origins": origins,
                "formula_ion_mzs": formula_ion_mzs if net_cfg.reads_formula_ion else None,
            }
            if under_formula:
                read_kwargs["target_heavy_atoms"] = heavy_atoms
                read_kwargs["target_hydrogens"] = hydrogens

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

            flat_inputs = inputs.reshape(len(batch_groups) * max_cands, max_seq_len - 1)
            flat_heavy = heavy_atoms[:, None, :].expand(-1, max_cands, -1).reshape(len(batch_groups) * max_cands, -1)
            flat_hyd = hydrogens[:, None].expand(-1, max_cands).reshape(len(batch_groups) * max_cands)

            # 1) Frozen reference pass for both `spectra` (`dec_spectra`) and `prior_memory` (`dec_formula`).
            with (
                torch.no_grad(),
                torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None),
            ):
                ref_mem, ref_pad = reference.read(**read_kwargs)
                ref_spec_logits = _write_valid_candidates(
                    reference, ref_mem, ref_pad, flat_inputs, flat_heavy, flat_hyd, cand_valid
                )
                ref_spec_sum, _ = unmasked_sequence_log_probabilities(ref_spec_logits, targets, length_normalize=False)
                ref_spec_mean, _ = unmasked_sequence_log_probabilities(ref_spec_logits, targets, length_normalize=True)

                ref_pmem, ref_ppad = reference.prior_memory(len(batch_groups))
                ref_prior_logits = _write_valid_candidates(
                    reference, ref_pmem, ref_ppad, flat_inputs, flat_heavy, flat_hyd, cand_valid
                )
                ref_prior_sum, _ = unmasked_sequence_log_probabilities(
                    ref_prior_logits, targets, length_normalize=False
                )

            if step == start_step + 1:
                logger.info(
                    "Step %d: frozen reference spectra+prior done (%.2fs, seq_len=%d, cands=%d)",
                    step,
                    time.perf_counter() - step_t0,
                    max_seq_len,
                    max_cands,
                )

            # 2) Trainable policy pass & optimization.
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
                pol_mem, pol_pad = policy.read(**read_kwargs)
                pol_spec_logits = _write_valid_candidates(
                    policy, pol_mem, pol_pad, flat_inputs, flat_heavy, flat_hyd, cand_valid
                )

                pol_pmem, pol_ppad = policy.prior_memory(len(batch_groups))
                pol_prior_logits = _write_valid_candidates(
                    policy, pol_pmem, pol_ppad, flat_inputs, flat_heavy, flat_hyd, cand_valid
                )

            loss_out = judge_discriminative_loss_from_ref_scores(
                policy_spec_logits=pol_spec_logits,
                ref_spec_sum=ref_spec_sum,
                ref_spec_mean=ref_spec_mean,
                ref_spec_logits=ref_spec_logits,
                policy_prior_logits=pol_prior_logits,
                ref_prior_sum=ref_prior_sum,
                ref_prior_logits=ref_prior_logits,
                targets=targets,
                cand_valid=cand_valid,
                beta_norm=cfg.beta_norm,
                w_dpo_norm=cfg.w_dpo_norm,
                tau_judge=cfg.tau_judge,
                w_ce_judge=cfg.w_ce_judge,
                lambda_sft=cfg.lambda_sft,
                lambda_kl_spec=cfg.lambda_kl_spec,
                lambda_kl_prior=cfg.lambda_kl_prior,
                prior_sft_weight=cfg.prior_sft_weight,
            )
            if not torch.isfinite(loss_out.total_loss):
                raise RuntimeError(f"non-finite Judge-disc loss at step {step}: {loss_out.total_loss}")
            (scaler.scale(loss_out.total_loss) if scaler.is_enabled() else loss_out.total_loss).backward()
            if cfg.grad_clip == GRADIENT_NORM:
                grad_norm = step_with_scaler(policy, optimizer, scheduler, scaler)
            else:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
                if scaler.is_enabled():
                    prev_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= prev_scale:
                        scheduler.step()
                else:
                    optimizer.step()
                    scheduler.step()
            if not math.isfinite(float(grad_norm)):
                logger.warning("Step %d: non-finite gradient norm (skipped/scaled)", step)

            if step == start_step + 1:
                logger.info("Step %d: policy+backward+optimizer done (%.2fs)", step, time.perf_counter() - step_t0)

            acc["dpo"] += loss_out.dpo_norm_loss
            acc["ce"] += loss_out.ce_judge_loss
            acc["sft"] += loss_out.sft_loss
            acc["prior_sft"] += loss_out.prior_sft_loss
            acc["kl_spec"] += loss_out.kl_spec_loss
            acc["kl_prior"] += loss_out.kl_prior_loss
            acc["spec_win"] += loss_out.spec_win_rate
            acc["net_win"] += loss_out.net_win_rate
            acc["spec_margin"] += loss_out.spec_margin
            acc["net_margin"] += loss_out.net_margin
            acc["n"] += 1
            self.last_step = step

            if step == 1 or step % cfg.log_every == 0 or step == cfg.steps:
                d = max(acc["n"], 1)
                row = {
                    "step": step,
                    "dpo_norm_loss": acc["dpo"] / d,
                    "ce_judge_loss": acc["ce"] / d,
                    "sft_loss": acc["sft"] / d,
                    "prior_sft_loss": acc["prior_sft"] / d,
                    "kl_spec_loss": acc["kl_spec"] / d,
                    "kl_prior_loss": acc["kl_prior"] / d,
                    "spec_win_rate": acc["spec_win"] / d,
                    "net_win_rate": acc["net_win"] / d,
                    "spec_margin": acc["spec_margin"] / d,
                    "net_margin": acc["net_margin"] / d,
                    "lr": float(scheduler.get_last_lr()[0]),
                }
                history.append(row)
                logger.info(
                    "Judge-Disc step %d/%d | dpo=%.4f ce=%.4f sft=%.4f kl_s=%.5f kl_p=%.5f | "
                    "spec_win=%.3f net_win=%.3f spec_m=%+.3f net_m=%+.3f | lr=%.2e",
                    step,
                    cfg.steps,
                    row["dpo_norm_loss"],
                    row["ce_judge_loss"],
                    row["sft_loss"],
                    row["kl_spec_loss"],
                    row["kl_prior_loss"],
                    row["spec_win_rate"],
                    row["net_win_rate"],
                    row["spec_margin"],
                    row["net_margin"],
                    row["lr"],
                )
                acc = dict.fromkeys(acc, 0.0) | {"n": 0}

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
