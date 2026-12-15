
import torch
from torch import nn

from src.common.attention import QueryKeyNormAttention, QueryKeyNormCrossAttention, _blocked

__all__ = [
    "GatedMultiheadAttention",
    "QueryKeyNormAttention",
    "QueryKeyNormCrossAttention",
    "StreamApartAttention",
]


class GatedMultiheadAttention(nn.MultiheadAttention):

    def __init__(self, size: int, heads: int, dropout: float):
        super().__init__(size, heads, dropout=dropout, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, *arguments, **keywords) -> tuple[torch.Tensor, torch.Tensor | None]:
        attended, weights = super().forward(*arguments, **keywords)
        return attended * self.gate.to(attended.dtype), weights


class StreamApartAttention(nn.MultiheadAttention):

    def __init__(self, size: int, heads: int, dropout: float, stream_places: int):
        super().__init__(size, heads, dropout=dropout, batch_first=True)
        self.stream_places = stream_places
        self.stream_attention = nn.MultiheadAttention(size, heads, dropout=dropout, batch_first=True)
        nn.init.zeros_(self.stream_attention.out_proj.weight)
        nn.init.zeros_(self.stream_attention.out_proj.bias)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = True,
        attn_mask: torch.Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, None]:
        places = self.stream_places
        before, _ = super().forward(
            query,
            key[:, :-places],
            value[:, :-places],
            key_padding_mask=None if key_padding_mask is None else key_padding_mask[:, :-places],
            need_weights=False,
            attn_mask=None if attn_mask is None else attn_mask[..., :-places],
        )
        if key_padding_mask is None:
            off = torch.zeros((key.shape[0], places), dtype=torch.bool, device=key.device)
        else:
            off = _blocked(key_padding_mask[:, -places:])
        closed = off.all(dim=1)
        # A closed stream's first place is opened, so that its softmax is defined; its output is then dropped.
        first = torch.zeros_like(off)
        first[:, 0] = True
        stream, _ = self.stream_attention(
            query,
            key[:, -places:],
            value[:, -places:],
            key_padding_mask=off & ~(closed[:, None] & first),
            need_weights=False,
        )
        return before + stream * (~closed)[:, None, None].to(stream.dtype), None
