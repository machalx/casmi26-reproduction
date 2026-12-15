"""Guard-anchored 2-layer Set-Transformer reranker (`FormulaBiasedSetTransformer`) for `wide-v4`.

Training uses PyTorch on CPU with weighted listwise softmax cross-entropy anchored at `-log_place`.
Serving inference (`NumpySetTransformer` / `SetRerankerSpec.predict_single`) is implemented in pure NumPy
with zero PyTorch runtime calls so `SelectorRankCorrectionStage` stays 100% fork-safe and runs in `< 0.5 ms/mol`.
"""

from __future__ import annotations

import base64
import io
import math
import zlib
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from src.candidates.selector_rank_correction import _cached_smiles_formula
from src.common.datamodels import FrozenModel

LAYER_COUNT = 2
DEFAULT_D_MODEL = 64
DEFAULT_N_HEADS = 4


def _gelu_np(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian Error Linear Unit matching PyTorch `nn.GELU(approximate='none')`."""
    # Use math.erf vectorized via np.frompyfunc? Faster & exact to 1e-7 via scipy.special.erf!
    from scipy.special import erf

    return 0.5 * x * (1.0 + erf(x * (1.0 / math.sqrt(2.0))))


def _layer_norm_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _same_formula_matrix(smiles_list: Sequence[str | None]) -> np.ndarray:
    k = len(smiles_list)
    mat = np.zeros((k, k), dtype=np.float32)
    forms = [_cached_smiles_formula(s) if isinstance(s, str) and s else None for s in smiles_list]
    for i in range(k):
        fi = forms[i]
        if fi is not None:
            for j in range(k):
                if forms[j] == fi:
                    mat[i, j] = 1.0
        else:
            mat[i, i] = 1.0
    return mat


def _pack_weights_b64(arrays: dict[str, np.ndarray]) -> str:
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()})
    return base64.b64encode(zlib.compress(buf.getvalue(), level=6)).decode("ascii")


def _unpack_weights_b64(encoded: str) -> dict[str, np.ndarray]:
    raw = zlib.decompress(base64.b64decode(encoded.encode("ascii")))
    with np.load(io.BytesIO(raw)) as data:
        return {k: data[k].astype(np.float32, copy=True) for k in data.files}


def _forward_numpy(
    x: np.ndarray,
    same_formula: np.ndarray,
    weights: dict[str, np.ndarray],
    n_heads: int = DEFAULT_N_HEADS,
) -> np.ndarray:
    """Pure-NumPy forward pass for one molecule `[K, in_dim]` -> `[K]` residual logits (0 PyTorch calls)."""
    k, _ = x.shape
    if k == 0:
        return np.empty(0, dtype=np.float64)
    # in_proj: Linear -> LayerNorm -> GELU
    h = x @ weights["in_proj.0.weight"].T + weights["in_proj.0.bias"]
    h = _layer_norm_np(h, weights["in_proj.1.weight"], weights["in_proj.1.bias"])
    h = _gelu_np(h)
    d_model = h.shape[1]
    head_dim = d_model // n_heads
    inv_scale = 1.0 / math.sqrt(head_dim)

    for idx in range(LAYER_COUNT):
        prefix = f"layers.{idx}"
        u = _layer_norm_np(h, weights[f"{prefix}.ln1.weight"], weights[f"{prefix}.ln1.bias"])
        qkv = u @ weights[f"{prefix}.qkv.weight"].T + weights[f"{prefix}.qkv.bias"]
        qkv = qkv.reshape(k, 3, n_heads, head_dim)
        q = np.transpose(qkv[:, 0], (1, 0, 2))  # [H, K, D]
        k_t = np.transpose(qkv[:, 1], (1, 2, 0))  # [H, D, K]
        v = np.transpose(qkv[:, 2], (1, 0, 2))  # [H, K, D]

        scores = (q @ k_t) * inv_scale
        fb = weights[f"formula_biases.{idx}"][:, None, None] * same_formula[None, :, :]
        scores = scores + fb
        scores = scores - scores.max(axis=-1, keepdims=True)
        exp_s = np.exp(scores)
        attn = exp_s / exp_s.sum(axis=-1, keepdims=True)
        ctx = np.transpose(attn @ v, (1, 0, 2)).reshape(k, d_model)
        h = h + (ctx @ weights[f"{prefix}.proj.weight"].T + weights[f"{prefix}.proj.bias"])

        u2 = _layer_norm_np(h, weights[f"{prefix}.ln2.weight"], weights[f"{prefix}.ln2.bias"])
        f1 = _gelu_np(u2 @ weights[f"{prefix}.ffn.0.weight"].T + weights[f"{prefix}.ffn.0.bias"])
        f2 = f1 @ weights[f"{prefix}.ffn.3.weight"].T + weights[f"{prefix}.ffn.3.bias"]
        h = h + f2

    out_h = _layer_norm_np(h, weights["out_norm.weight"], weights["out_norm.bias"])
    logits = (out_h @ weights["head.weight"].T + weights["head.bias"]).reshape(k)
    return logits.astype(np.float64)


class SerializedSetReranker(FrozenModel):
    """Self-contained JSON-serializable bagged `FormulaBiasedSetTransformer` with fork-safe pure-NumPy serving."""

    columns: tuple[str, ...]
    medians: tuple[float, ...]
    scales: tuple[float, ...]
    n_heads: int = DEFAULT_N_HEADS
    member_weights_b64: tuple[str, ...]

    def to_runtime(self) -> NumpySetReranker:
        return NumpySetReranker(
            columns=self.columns,
            medians=np.asarray(self.medians, dtype=np.float64),
            scales=np.asarray(self.scales, dtype=np.float64),
            n_heads=self.n_heads,
            member_weights=tuple(_unpack_weights_b64(b) for b in self.member_weights_b64),
        )


class NumpySetReranker:
    """Fork-safe pure-NumPy runtime for a bagged `FormulaBiasedSetTransformer` (`< 0.5 ms/mol`)."""

    def __init__(
        self,
        columns: tuple[str, ...],
        medians: np.ndarray,
        scales: np.ndarray,
        n_heads: int,
        member_weights: tuple[dict[str, np.ndarray], ...],
    ):
        self.columns = columns
        self.medians = np.asarray(medians, dtype=np.float64)
        self.scales = np.asarray(scales, dtype=np.float64)
        self.n_heads = n_heads
        self.member_weights = member_weights

    def _transform_raw(self, raw_x: np.ndarray) -> np.ndarray:
        missing = (~np.isfinite(raw_x)).astype(np.float32)
        filled = np.where(np.isfinite(raw_x), raw_x, self.medians[None, :])
        norm = np.clip((filled - self.medians[None, :]) / self.scales[None, :], -8.0, 8.0).astype(np.float32)
        return np.concatenate([norm, missing], axis=1)

    def predict_single(self, raw_x: np.ndarray, smiles_list: Sequence[str | None]) -> np.ndarray:
        """Predict residual margins `[K]` for one molecule's shortlist matrix `[K, len(columns)]`."""
        if not len(raw_x):
            return np.empty(0, dtype=np.float64)
        x = self._transform_raw(np.asarray(raw_x, dtype=np.float64))
        sf = _same_formula_matrix(smiles_list)
        preds = [_forward_numpy(x, sf, w, self.n_heads) for w in self.member_weights]
        return np.mean(preds, axis=0)

    def predict_frame(self, df: pd.DataFrame) -> np.ndarray:
        """Predict residual margins aligned with `df` rows (`0.0` for `place <= 0`)."""
        n = len(df)
        out = np.zeros(n, dtype=np.float64)
        place_all = df["place"].to_numpy()
        if not (place_all > 0).any():
            return out
        raw_all = df[list(self.columns)].to_numpy(dtype=np.float64)
        smiles_all = df["smiles"].tolist()
        group_cols = [c for c in ("panel", "split", "molecule_id") if c in df.columns]
        for idx in df.groupby(group_cols, sort=False).indices.values():
            r = idx[place_all[idx] > 0]
            if len(r):
                out[r] = self.predict_single(raw_all[r], [smiles_all[i] for i in r])
        return out


def fit_serialized_set_reranker(
    train: pd.DataFrame,
    columns: tuple[str, ...],
    grp_weights_fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
    *,
    bag: int = 3,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 2e-3,
    weight_decay: float = 5e-2,
    d_model: int = DEFAULT_D_MODEL,
    n_heads: int = DEFAULT_N_HEADS,
    use_init_score: bool = True,
    num_threads: int = 4,
) -> SerializedSetReranker:
    """Fit a bagged 2-layer `FormulaBiasedSetTransformer` on CPU with PyTorch and serialize for NumPy serving."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class _FormulaBiasedSetTransformer(nn.Module):
        def __init__(self, in_dim: int):
            super().__init__()
            self.in_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
            self.head_dim = d_model // n_heads
            self.formula_biases = nn.ParameterList([nn.Parameter(torch.zeros(n_heads)) for _ in range(LAYER_COUNT)])
            self.layers = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "ln1": nn.LayerNorm(d_model),
                            "qkv": nn.Linear(d_model, 3 * d_model),
                            "proj": nn.Linear(d_model, d_model),
                            "drop1": nn.Dropout(0.15),
                            "ln2": nn.LayerNorm(d_model),
                            "ffn": nn.Sequential(
                                nn.Linear(d_model, d_model * 2),
                                nn.GELU(),
                                nn.Dropout(0.15),
                                nn.Linear(d_model * 2, d_model),
                                nn.Dropout(0.15),
                            ),
                        }
                    )
                    for _ in range(LAYER_COUNT)
                ]
            )
            self.out_norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        def forward(self, x: torch.Tensor, mask: torch.Tensor, same_formula: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            bsz, seq, dim = h.shape
            attn_mask = (~mask)[:, None, None, :]
            for layer, formula_bias in zip(self.layers, self.formula_biases, strict=True):
                u = layer["ln1"](h)
                qkv = layer["qkv"](u).view(bsz, seq, 3, n_heads, self.head_dim)
                q, k_t, v = qkv.unbind(dim=2)
                q = q.transpose(1, 2)
                k_t = k_t.transpose(1, 2)
                v = v.transpose(1, 2)
                scores = torch.matmul(q, k_t.transpose(-2, -1)) / math.sqrt(self.head_dim)
                scores = scores + formula_bias[None, :, None, None] * same_formula[:, None, :, :]
                scores = scores.masked_fill(attn_mask, -1e4)
                attn = torch.softmax(scores, dim=-1)
                attn = torch.where(mask[:, None, :, None], attn, torch.zeros_like(attn))
                ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq, dim)
                h = h + layer["drop1"](layer["proj"](ctx))
                h = h + layer["ffn"](layer["ln2"](h))
            return self.head(self.out_norm(h)).squeeze(-1)

    torch.set_num_threads(num_threads)
    real = train[train.place > 0].reset_index(drop=True)
    has_pos = real.groupby(["panel", "split", "molecule_id"], sort=False)["label"].transform("sum").to_numpy() > 0
    real_pos = real.loc[has_pos].reset_index(drop=True)
    grp_weights = grp_weights_fn(train, real_pos)

    raw_vals = real_pos[list(columns)].to_numpy(dtype=np.float64)
    medians = np.nanmedian(raw_vals, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    q75 = np.nanpercentile(raw_vals, 75, axis=0)
    q25 = np.nanpercentile(raw_vals, 25, axis=0)
    iqr = q75 - q25
    stds = np.nanstd(raw_vals, axis=0)
    scales = np.where(np.isfinite(iqr) & (iqr > 1e-6), iqr, np.where(np.isfinite(stds) & (stds > 1e-6), stds, 1.0))

    missing = (~np.isfinite(raw_vals)).astype(np.float32)
    filled = np.where(np.isfinite(raw_vals), raw_vals, medians[None, :])
    norm = np.clip((filled - medians[None, :]) / scales[None, :], -8.0, 8.0).astype(np.float32)
    x_all = np.concatenate([norm, missing], axis=1)

    labels_all = real_pos["label"].to_numpy(dtype=np.float32)
    logp_all = real_pos["log_place"].to_numpy(dtype=np.float32)
    smiles_all = real_pos["smiles"].tolist()
    grp_indices = list(real_pos.groupby(["panel", "split", "molecule_id"], sort=False).indices.values())
    m = len(grp_indices)
    k_max = max(len(r) for r in grp_indices)
    in_dim = x_all.shape[1]

    x_pad = np.zeros((m, k_max, in_dim), dtype=np.float32)
    m_pad = np.zeros((m, k_max), dtype=bool)
    s_pad = np.zeros((m, k_max, k_max), dtype=np.float32)
    y_pad = np.zeros((m, k_max), dtype=np.float32)
    i_pad = np.zeros((m, k_max), dtype=np.float32)
    for b, r in enumerate(grp_indices):
        k = len(r)
        x_pad[b, :k] = x_all[r]
        m_pad[b, :k] = True
        y_pad[b, :k] = labels_all[r]
        i_pad[b, :k] = -logp_all[r]
        s_pad[b, :k, :k] = _same_formula_matrix([smiles_all[i] for i in r])

    xt = torch.from_numpy(x_pad)
    mt = torch.from_numpy(m_pad)
    st = torch.from_numpy(s_pad)
    yt = torch.from_numpy(y_pad)
    it = torch.from_numpy(i_pad) if use_init_score else torch.zeros_like(yt)
    wt = torch.from_numpy(grp_weights.astype(np.float32))

    encoded_members: list[str] = []
    for seed in range(bag):
        torch.manual_seed(100 + seed)
        rng = np.random.default_rng(100 + seed)
        model = _FormulaBiasedSetTransformer(in_dim=in_dim)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        model.train()
        for _ in range(epochs):
            perm = rng.permutation(m)
            for s_idx in range(0, m, batch_size):
                b = perm[s_idx : s_idx + batch_size]
                bt = torch.from_numpy(b)
                logits = model(xt[bt], mt[bt], st[bt]) + it[bt]
                logits = logits.masked_fill(~mt[bt], -1e9)
                log_p = F.log_softmax(logits, dim=-1)
                y_b = yt[bt]
                y_sum = y_b.sum(dim=-1, keepdim=True).clamp(min=1.0)
                y_norm = y_b / y_sum
                loss_mol = -(y_norm * log_p).sum(dim=-1)
                w_b = wt[bt]
                loss = (loss_mol * w_b).sum() / w_b.sum().clamp(min=1e-8)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        model.eval()
        state_np: dict[str, np.ndarray] = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        encoded_members.append(_pack_weights_b64(state_np))

    return SerializedSetReranker(
        columns=tuple(columns),
        medians=tuple(float(v) for v in medians),
        scales=tuple(float(v) for v in scales),
        n_heads=n_heads,
        member_weights_b64=tuple(encoded_members),
    )
