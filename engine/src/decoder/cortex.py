
import math

import torch
from pydantic import ConfigDict
from torch import nn

from src.common.datamodels import FrozenModel
from src.decoder.attention import QueryKeyNormAttention, QueryKeyNormCrossAttention
from src.decoder.datamodels import CortexConfig
from src.decoder.structure_tokens import BUDGET_ELEMENTS

# Target formula budget features: 10 heavy elements + other + H + DBE = 13.
TARGET_FORMULA_FEATURES = len(BUDGET_ELEMENTS) + 3
HEAVY_ATOM_SCALE = 10.0
HYDROGEN_SCALE = 20.0
DBE_SCALE = 10.0
# Initial exit gate bias so lambda^(t) ~= 0.25 at initialization (encourages multi-step exploration early).
INITIAL_EXIT_BIAS = -1.1


class CortexTrajectory(FrozenModel):
    """Per-step outputs of `BasalCortexModule` across recurrent depths `t = 1..R`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    memories: tuple[torch.Tensor, ...]
    memory_padding: torch.Tensor
    exit_logits: torch.Tensor
    halting_probs: torch.Tensor
    effective_steps: torch.Tensor


def target_formula_features(heavy_atoms: torch.Tensor, hydrogens: torch.Tensor) -> torch.Tensor:
    """Scaled `(heavy_atoms / 10, hydrogens / 20, dbe / 10)` tensor of shape `(rows, TARGET_FORMULA_FEATURES)`."""
    heavy = heavy_atoms.float()
    hyd = hydrogens.float()
    # F, Cl, Br, I occupy indices 5..8 in `BUDGET_ELEMENTS`; N is 1 and P is 4.
    dbe = heavy[..., 0] + 0.5 * (heavy[..., 1] + heavy[..., 4]) - 0.5 * (hyd + heavy[..., 5:9].sum(dim=-1)) + 1.0
    return torch.cat(
        [heavy / HEAVY_ATOM_SCALE, (hyd / HYDROGEN_SCALE)[..., None], (dbe / DBE_SCALE)[..., None]], dim=-1
    )


class CortexBlock(nn.Module):
    """One Pre-LN QK-Norm workspace block: bidirectional self-attention over K workspace slots, cached-KV
    cross-attention to all multimodal memory tokens, and a GELU feed-forward block."""

    def __init__(self, size: int, heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(size)
        self.self_attn = QueryKeyNormAttention(size, heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(size)
        self.cross_attn = QueryKeyNormCrossAttention(size, heads, dropout)
        self.drop2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(size)
        self.ff = nn.Sequential(
            nn.Linear(size, 4 * size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * size, size),
            nn.Dropout(dropout),
        )

    def project_kv(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cross_attn.project_kv(context)

    def forward(
        self,
        workspace: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        memory_padding: torch.Tensor,
    ) -> torch.Tensor:
        attended, _ = self.self_attn(self.norm1(workspace), workspace, workspace, is_causal=False)
        workspace = workspace + self.drop1(attended)
        workspace = workspace + self.drop2(
            self.cross_attn.forward_with_kv(self.norm2(workspace), keys, values, key_padding_mask=memory_padding)
        )
        workspace = workspace + self.ff(self.norm3(workspace))
        return workspace


class BasalCortexModule(nn.Module):
    """Weight-shared recurrent multimodal deliberation module with Basal exit gate and zero-init Coda."""

    def __init__(self, config: CortexConfig, size: int, heads: int):
        super().__init__()
        self.config = config
        self.size = size
        self.workspace_init = nn.Parameter(torch.randn(config.workspace_tokens, size) * 0.02)
        self.formula_proj = nn.Linear(TARGET_FORMULA_FEATURES, size)
        nn.init.zeros_(self.formula_proj.weight)
        nn.init.zeros_(self.formula_proj.bias)
        self.ctx_norm = nn.LayerNorm(size)
        self.init_norm = nn.LayerNorm(size)
        self.step_proj = nn.Linear(size, size)
        nn.init.xavier_uniform_(self.step_proj.weight)
        nn.init.zeros_(self.step_proj.bias)
        self.alpha_inj = nn.Parameter(torch.tensor(0.5))
        self.gamma_loop = nn.Parameter(torch.tensor(1.0 / math.sqrt(max(config.train_steps, 1))))
        self.core_layers = nn.ModuleList(CortexBlock(size, heads, config.dropout) for _ in range(config.core_layers))
        self.step_norm = nn.LayerNorm(size)
        self.gate_norm = nn.LayerNorm(size)
        self.gate_head = nn.Linear(size, 1)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, INITIAL_EXIT_BIAS)
        # Zero-perturbation Coda: Xavier-init attention output multiplied by `tanh(coda_gate)` starting at 0, so
        # step 0 perturbation is bit-identically 0 while `dL/d(coda_gate)` is non-zero on step 1.
        self.coda_gate = nn.Parameter(torch.zeros(()))
        if config.coda_mode == "refine_semantic":
            self.coda_q_norm = nn.LayerNorm(size)
            self.coda_kv_norm = nn.LayerNorm(size)
            self.coda_attn = QueryKeyNormCrossAttention(size, heads, config.dropout)
            self.coda_append_norm = None
        else:
            self.coda_q_norm = None
            self.coda_kv_norm = None
            self.coda_attn = None
            self.coda_append_norm = nn.LayerNorm(size)
        half = size // 2
        freqs = torch.exp(torch.arange(half, dtype=torch.float32) * (-math.log(10_000.0) / max(half, 1)))
        self.register_buffer("step_freqs", freqs, persistent=False)

    def _step_encoding(self, step: int, dtype: torch.dtype) -> torch.Tensor:
        """Extrapolatable sinusoidal step vector for any integer `step >= 1`."""
        angles = float(step) * self.step_freqs
        encoded = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if encoded.shape[-1] < self.size:
            encoded = torch.nn.functional.pad(encoded, (0, self.size - encoded.shape[-1]))
        return self.step_proj(encoded.to(dtype))

    def _apply_coda(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        workspace: torch.Tensor,
        peak_count: int,
        hidden: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate = torch.tanh(self.coda_gate).to(memory.dtype)
        if self.config.coda_mode == "refine_semantic":
            if peak_count > 0:
                sem = torch.cat([memory[:, :1], memory[:, 1 + peak_count :]], dim=1)
                sem_pad = torch.cat([memory_padding[:, :1], memory_padding[:, 1 + peak_count :]], dim=1)
            else:
                sem = memory
                sem_pad = memory_padding
            delta = self.coda_attn(self.coda_q_norm(sem), self.coda_kv_norm(workspace))
            active = ~sem_pad
            if hidden is not None:
                active = active & ~hidden[:, None]
            refined = sem + (gate * delta.to(memory.dtype)) * active[..., None].to(memory.dtype)
            if peak_count > 0:
                out = torch.cat([refined[:, :1], memory[:, 1 : 1 + peak_count], refined[:, 1:]], dim=1)
            else:
                out = refined
            return out, memory_padding
        appended = gate * self.coda_append_norm(workspace).to(memory.dtype)
        appended_pad = (
            torch.zeros((memory.shape[0], workspace.shape[1]), dtype=torch.bool, device=memory.device)
            if hidden is None
            else hidden[:, None].expand(-1, workspace.shape[1])
        )
        if hidden is not None:
            appended = appended.masked_fill(appended_pad[..., None], 0.0)
        return torch.cat([memory, appended], dim=1), torch.cat([memory_padding, appended_pad], dim=1)

    def forward(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        peak_count: int,
        *,
        target_heavy_atoms: torch.Tensor | None = None,
        target_hydrogens: torch.Tensor | None = None,
        hidden: torch.Tensor | None = None,
        steps: int | None = None,
        exit_threshold: float | None = None,
        return_trajectory: bool = False,
    ) -> CortexTrajectory:
        """Run `steps` (default `train_steps` in training, `eval_steps` in eval) recurrent deliberation loops."""
        num_steps = (
            steps if steps is not None else (self.config.train_steps if self.training else self.config.eval_steps)
        )
        if num_steps < 1:
            raise ValueError(f"cortex steps must be >= 1, got {num_steps}")
        rows = memory.shape[0]
        device, dtype = memory.device, memory.dtype
        context = self.ctx_norm(memory)
        cached_kv = [block.project_kv(context) for block in self.core_layers]

        base = self.workspace_init[None, :, :].to(dtype).expand(rows, -1, -1)
        if target_heavy_atoms is not None and target_hydrogens is not None:
            formula_vec = target_formula_features(target_heavy_atoms, target_hydrogens).to(
                self.formula_proj.weight.dtype
            )
            formula_bias = self.formula_proj(formula_vec).to(dtype)[:, None, :]
            if hidden is not None:
                formula_bias = formula_bias * (~hidden)[:, None, None].to(dtype)
            base = base + formula_bias
        z0 = self.init_norm(base)
        z = z0

        threshold = self.config.exit_threshold if exit_threshold is None else exit_threshold
        adaptive_eval = (not self.training) and (not return_trajectory) and (threshold is not None)
        survival = torch.ones((rows,), device=device, dtype=torch.float32)
        exit_logits_list: list[torch.Tensor] = []
        halting_probs_list: list[torch.Tensor] = []
        memories: list[torch.Tensor] = []
        out_padding = memory_padding
        selected_z = z
        exited = torch.zeros((rows,), dtype=torch.bool, device=device)
        effective_steps = torch.full((rows,), float(num_steps), device=device, dtype=torch.float32)

        for step_idx in range(1, num_steps + 1):
            step_vec = self._step_encoding(step_idx, dtype)
            u_in = z + self.alpha_inj.to(dtype) * z0 + step_vec[None, None, :]
            u = u_in
            for block, (k_ctx, v_ctx) in zip(self.core_layers, cached_kv, strict=True):
                u = block(u, k_ctx, v_ctx, memory_padding)
            z = z + self.gamma_loop.to(dtype) * self.step_norm(u - u_in)

            # Detached from `z` so gate loss cannot distort workspace representations.
            pooled = self.gate_norm(z.detach()).mean(dim=1)
            exit_logit = self.gate_head(pooled).squeeze(-1).float()
            exit_logits_list.append(exit_logit)
            if step_idx < num_steps:
                lam = torch.sigmoid(exit_logit)
                p_step = survival * lam
                survival = survival * (1.0 - lam)
            else:
                p_step = survival
                survival = torch.zeros_like(survival)
            halting_probs_list.append(p_step)

            if return_trajectory:
                mem_t, out_padding = self._apply_coda(memory, memory_padding, z, peak_count, hidden)
                memories.append(mem_t)
            elif adaptive_eval:
                cum_halt = 1.0 - survival
                newly_exited = (~exited) & ((cum_halt >= threshold) | (step_idx == num_steps))
                if bool(newly_exited.any()):
                    selected_z = torch.where(newly_exited[:, None, None], z, selected_z)
                    effective_steps = torch.where(newly_exited, float(step_idx), effective_steps)
                    exited = exited | newly_exited
                if bool(exited.all()):
                    break
            else:
                selected_z = z

        if not return_trajectory:
            final_mem, out_padding = self._apply_coda(memory, memory_padding, selected_z, peak_count, hidden)
            memories.append(final_mem)

        return CortexTrajectory(
            memories=tuple(memories),
            memory_padding=out_padding,
            exit_logits=torch.stack(exit_logits_list, dim=1),
            halting_probs=torch.stack(halting_probs_list, dim=1),
            effective_steps=effective_steps,
        )
