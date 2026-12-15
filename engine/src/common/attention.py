"""Shared QK-Norm attention building blocks (layer 0, `src.common`)."""

import torch
from torch import nn
from torch.nn import functional


def _blocked(mask: torch.Tensor) -> torch.Tensor:
    """A mask as True where attention is blocked: a boolean mask as it is, a float one where it is minus infinity."""
    return mask if mask.dtype == torch.bool else torch.isneginf(mask)


class QueryKeyNormAttention(nn.Module):
    """Multi-head self-attention whose queries and keys pass through a LayerNorm of a head's width."""

    def __init__(self, size: int, heads: int, dropout: float):
        super().__init__()
        if size % heads:
            raise ValueError("the width is a whole number of heads")
        # Read by `nn.TransformerDecoder`, as of `nn.MultiheadAttention`.
        self.batch_first = True
        self.heads = heads
        self.head_size = size // heads
        self.dropout = dropout
        self.in_proj = nn.Linear(size, 3 * size)
        self.out_proj = nn.Linear(size, size)
        self.query_norm = nn.LayerNorm(self.head_size)
        self.key_norm = nn.LayerNorm(self.head_size)
        nn.init.xavier_uniform_(self.in_proj.weight)
        nn.init.zeros_(self.in_proj.bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = False,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, None]:
        """The attention of `query` over itself (`key` and `value` are the same tensor in self-attention).
        `attn_mask` (places, places) and `key_padding_mask` (rows, places) block where they are True, or minus
        infinity for a float mask. The weights are never returned."""
        rows, places, size = query.shape
        projected = self.in_proj(query).view(rows, places, 3, self.heads, self.head_size).permute(2, 0, 3, 1, 4)
        queries, keys, values = projected[0], projected[1], projected[2]
        queries, keys = self.query_norm(queries).to(values.dtype), self.key_norm(keys).to(values.dtype)
        if is_causal and query.device.type == "cuda":
            # Right-padded causal sequences never attend to padding from any non-padding position, so native
            # causal FlashAttention/SDPA is mathematically equivalent on all active positions without materialising
            # a 4D boolean mask.
            attended = functional.scaled_dot_product_attention(
                queries, keys, values, is_causal=True, dropout_p=self.dropout if self.training else 0.0
            )
            return self.out_proj(attended.transpose(1, 2).reshape(rows, places, size)), None
        blocked = torch.zeros((rows, 1, places, places), dtype=torch.bool, device=query.device)
        if attn_mask is not None:
            blocked = blocked | _blocked(attn_mask)[None, None]
        if key_padding_mask is not None:
            blocked = blocked | _blocked(key_padding_mask)[:, None, None, :]
        attended = functional.scaled_dot_product_attention(
            queries, keys, values, attn_mask=~blocked, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out_proj(attended.transpose(1, 2).reshape(rows, places, size)), None


class QueryKeyNormCrossAttention(nn.Module):
    """Multi-head cross-attention whose queries and keys pass through a head-wise LayerNorm, supporting precomputed
    `(keys, values)` reuse across recurrent loop steps with zero-sync NaN-safe all-pad masking."""

    def __init__(self, size: int, heads: int, dropout: float):
        super().__init__()
        if size % heads:
            raise ValueError("the width is a whole number of heads")
        self.heads = heads
        self.head_size = size // heads
        self.dropout = dropout
        self.q_proj = nn.Linear(size, size)
        self.kv_proj = nn.Linear(size, 2 * size)
        self.out_proj = nn.Linear(size, size)
        self.query_norm = nn.LayerNorm(self.head_size)
        self.key_norm = nn.LayerNorm(self.head_size)
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.zeros_(self.q_proj.bias)
        nn.init.xavier_uniform_(self.kv_proj.weight)
        nn.init.zeros_(self.kv_proj.bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def project_kv(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project `memory` `(rows, places, size)` once into `(keys, values)` of `(rows, heads, places, head_size)`."""
        rows, places, _ = memory.shape
        projected = self.kv_proj(memory).view(rows, places, 2, self.heads, self.head_size).permute(2, 0, 3, 1, 4)
        keys, values = projected[0], projected[1]
        keys = self.key_norm(keys).to(values.dtype)
        return keys, values

    def forward_with_kv(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend `query` `(rows, q_places, size)` over precomputed `(keys, values)` with optional padding mask."""
        rows, places, size = query.shape
        queries = self.q_proj(query).view(rows, places, self.heads, self.head_size).transpose(1, 2)
        queries = self.query_norm(queries).to(values.dtype)
        attn_mask = None
        all_blocked = None
        if key_padding_mask is not None:
            blocked = _blocked(key_padding_mask)
            all_blocked = blocked.all(dim=1)
            safe_blocked = blocked.clone()
            safe_blocked[:, 0] = safe_blocked[:, 0] & ~all_blocked
            attn_mask = (~safe_blocked)[:, None, None, :]
        attended = functional.scaled_dot_product_attention(
            queries, keys, values, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        out = self.out_proj(attended.transpose(1, 2).reshape(rows, places, size))
        if all_blocked is not None:
            out = out * (~all_blocked)[:, None, None].to(out.dtype)
        return out

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        keys, values = self.project_kv(memory)
        return self.forward_with_kv(query, keys, values, key_padding_mask=key_padding_mask)
