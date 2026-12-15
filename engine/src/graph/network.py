
import torch
from torch import nn
from torch.nn import functional

from src.graph.datamodels import GraphEncoderConfig
from src.graph.features import ATOM_FEATURE_SIZES, BOND_KINDS, DISTANCE_VALUES


class GraphBatch:
    """Padded graphs: `atom_features` [B, N, 6], `atom_mask` [B, N], `distances` and `bonds` [B, N, N]."""

    def __init__(
        self, atom_features: torch.Tensor, atom_mask: torch.Tensor, distances: torch.Tensor, bonds: torch.Tensor
    ):
        self.atom_features = atom_features
        self.atom_mask = atom_mask
        self.distances = distances
        self.bonds = bonds

    def to(self, device: torch.device) -> "GraphBatch":
        return GraphBatch(*(tensor.to(device, non_blocking=True) for tensor in self.tensors))

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        return self.atom_features, self.atom_mask, self.distances, self.bonds


class PreNormBlock(nn.Module):
    """Attention with an additive bias, then a feed-forward layer four times as wide, each pre-norm and residual."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.query_key_value = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.feed_forward_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * width, width)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        batch, length, width = tokens.shape
        query, key, value = (
            self.query_key_value(self.attention_norm(tokens))
            .view(batch, length, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        attended = functional.scaled_dot_product_attention(
            query, key, value, attn_mask=bias.to(query.dtype), dropout_p=self.dropout.p if self.training else 0.0
        )
        tokens = tokens + self.dropout(self.out(attended.transpose(1, 2).reshape(batch, length, width)))
        return tokens + self.dropout(self.feed_forward(self.feed_forward_norm(tokens)))


class GraphEncoderNetwork(nn.Module):
    """Atoms and a graph token in; the graph vector [B, width] and the atom states [B, N, width] out."""

    def __init__(self, config: GraphEncoderConfig):
        super().__init__()
        self.config = config
        self.atom_embeddings = nn.ModuleList(nn.Embedding(size, config.width) for size in ATOM_FEATURE_SIZES)
        self.graph_token = nn.Parameter(torch.zeros(1, 1, config.width))
        self.distance_bias = nn.Embedding(DISTANCE_VALUES, config.heads)
        self.bond_bias = nn.Embedding(BOND_KINDS, config.heads)
        # The graph token's bias to an atom and an atom's to the graph token.
        self.token_bias = nn.Parameter(torch.zeros(2, config.heads))
        self.blocks = nn.ModuleList(
            PreNormBlock(config.width, config.heads, config.dropout) for _ in range(config.layers)
        )
        self.final_norm = nn.LayerNorm(config.width)

    def forward(self, graphs: GraphBatch) -> tuple[torch.Tensor, torch.Tensor]:
        atoms = sum(embedding(graphs.atom_features[..., i]) for i, embedding in enumerate(self.atom_embeddings))
        batch, count, _ = atoms.shape
        tokens = torch.cat([self.graph_token.expand(batch, 1, -1), atoms], dim=1)
        tokens = self.final_norm(self._encoded(tokens, self._bias(graphs, batch, count)))
        return tokens[:, 0], tokens[:, 1:]

    def _encoded(self, tokens: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            tokens = block(tokens, bias)
        return tokens

    def _bias(self, graphs: GraphBatch, batch: int, count: int) -> torch.Tensor:
        heads = self.config.heads
        pairs = self.distance_bias(graphs.distances) + self.bond_bias(graphs.bonds)  # [B, N, N, H]
        bias = torch.zeros(batch, heads, count + 1, count + 1, device=pairs.device, dtype=pairs.dtype)
        bias[:, :, 1:, 1:] = pairs.permute(0, 3, 1, 2)
        bias[:, :, 0, 1:] = self.token_bias[0][None, :, None]
        bias[:, :, 1:, 0] = self.token_bias[1][None, :, None]
        blocked = torch.zeros(batch, 1, count + 1, count + 1, dtype=torch.bool, device=pairs.device)
        padding = ~graphs.atom_mask.bool()
        blocked[:, 0, :, 1:] |= padding[:, None, :]
        if self.config.within_bonds is not None:
            blocked[:, 0, 1:, 1:] |= graphs.distances > self.config.within_bonds
        return bias.masked_fill(blocked, float("-inf"))
