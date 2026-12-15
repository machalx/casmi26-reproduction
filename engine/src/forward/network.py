
from itertools import pairwise

import numpy as np
import torch
from torch import nn

from src.forward.candidate_features import FORMULA_FEATURES, CandidateFeatures
from src.forward.datamodels import ConditionMode, FragmentGeneratorConfig, FragmentPooling
from src.forward.fragment_channels import HYDROGEN_SHIFTS, channel_slots
from src.graph.features import BOND_KINDS
from src.graph.network import GraphBatch, GraphEncoderNetwork, PreNormBlock
from src.spectra.acquisition import CONDITION_FEATURES

# Under the square root a share of zero would give an infinite gradient: sqrt(P) is computed as P / sqrt(P + this),
# exact at zero and within 1% above a share of 1e-4.
MATCH_EPSILON = 1e-6


class GeneratorBatch:
    """Padded candidates, each under one condition, as the generator reads them. Integer tensors are stored as int16
    (a batch waits in shared memory between the loader's workers and the trainer) and read as int64."""

    def __init__(self, **tensors: torch.Tensor):
        self.tensors = tensors

    def __getattr__(self, name: str) -> torch.Tensor:
        try:
            tensor = self.__dict__["tensors"][name]
        except KeyError as error:
            raise AttributeError(name) from error
        return tensor.long() if tensor.dtype == torch.int16 else tensor

    def to(self, device: torch.device) -> "GeneratorBatch":
        return GeneratorBatch(**{name: tensor.to(device, non_blocking=True) for name, tensor in self.tensors.items()})

    @property
    def graphs(self) -> GraphBatch:
        return GraphBatch(self.atom_features, self.atom_mask, self.distances, self.bonds)


def generator_batch(
    candidates: list[CandidateFeatures], channel_valid: list[np.ndarray], conditions: np.ndarray
) -> GeneratorBatch:
    """Candidates (their features, each one's valid channels [F, 10]) and one condition row each, padded."""
    count = len(candidates)
    atoms = max(candidate.graph.atom_count for candidate in candidates)
    fragments = max(candidate.fragments.fragment_count for candidate in candidates)
    atom_features = np.zeros((count, atoms, candidates[0].graph.atom_features.shape[1]), dtype=np.int16)
    atom_mask = np.zeros((count, atoms), dtype=bool)
    distances = np.zeros((count, atoms, atoms), dtype=np.int16)
    bonds = np.zeros((count, atoms, atoms), dtype=np.int16)
    members = np.zeros((count, fragments, atoms), dtype=bool)
    fragment_mask = np.zeros((count, fragments), dtype=bool)
    formula = np.zeros((count, fragments, FORMULA_FEATURES), dtype=np.float32)
    cut_kept = np.zeros((count, fragments, 2), dtype=np.int16)
    cut_lost = np.zeros((count, fragments, 2), dtype=np.int16)
    cut_codes = np.zeros((count, fragments, 2), dtype=np.int16)
    cut_rings = np.zeros((count, fragments, 2), dtype=np.int16)
    cut_mask = np.zeros((count, fragments, 2), dtype=bool)
    # Ten channels a fragment, or more under neutral losses (`FragmentGeneratorConfig.channel_losses`).
    valid = np.zeros((count, fragments, channel_valid[0].shape[1]), dtype=bool)
    for row, candidate in enumerate(candidates):
        graph, n, f = candidate.graph, candidate.graph.atom_count, candidate.fragments.fragment_count
        atom_features[row, :n] = graph.atom_features
        atom_mask[row, :n] = True
        distances[row, :n, :n] = graph.distances
        bonds[row, graph.bond_atoms[:, 0], graph.bond_atoms[:, 1]] = graph.bond_codes
        bonds[row, graph.bond_atoms[:, 1], graph.bond_atoms[:, 0]] = graph.bond_codes
        members[row, :f, :n] = candidate.fragments.members
        fragment_mask[row, :f] = True
        formula[row, :f] = candidate.formula
        present = candidate.cut_kept >= 0
        cut_kept[row, :f] = np.where(present, candidate.cut_kept, 0)
        cut_lost[row, :f] = np.where(present, candidate.cut_lost, 0)
        cut_codes[row, :f] = candidate.cut_codes
        cut_rings[row, :f] = candidate.cut_rings
        cut_mask[row, :f] = present
        valid[row, :f] = channel_valid[row]
    arrays = {
        "atom_features": atom_features,
        "atom_mask": atom_mask,
        "distances": distances,
        "bonds": bonds,
        "members": members,
        "fragment_mask": fragment_mask,
        "formula": formula,
        "cut_kept": cut_kept,
        "cut_lost": cut_lost,
        "cut_codes": cut_codes,
        "cut_rings": cut_rings,
        "cut_mask": cut_mask,
        "channel_valid": valid.reshape(count, -1),
        "conditions": np.asarray(conditions, dtype=np.float32),
    }
    return GeneratorBatch(**{name: torch.from_numpy(array) for name, array in arrays.items()})


class EncodedFragments:

    def __init__(
        self,
        fragments: torch.Tensor,
        cut: torch.Tensor,
        channel_valid: torch.Tensor,
        graph_vector: torch.Tensor | None = None,
        fragment_mask: torch.Tensor | None = None,
        depth: torch.Tensor | None = None,
    ):
        self.fragments = fragments
        self.cut = cut
        self.channel_valid = channel_valid
        self.graph_vector = graph_vector
        self.fragment_mask = fragment_mask
        self.depth = depth


def _mlp(sizes: list[int], dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for position, (size_in, size_out) in enumerate(pairwise(sizes)):
        layers.append(nn.Linear(size_in, size_out))
        if position < len(sizes) - 2:
            layers += [nn.GELU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers)


class FragmentGeneratorNetwork(nn.Module):
    """Candidates under conditions in; each candidate's log-shares over its channels [C, F x 10] out, -inf where a
    channel cannot exist."""

    def __init__(self, graph_encoder: GraphEncoderNetwork, config: FragmentGeneratorConfig):
        super().__init__()
        self.graph_encoder = graph_encoder
        self.config = config
        width = config.graph.width
        condition_size = len(config.adducts) + CONDITION_FEATURES
        self.condition = _mlp([condition_size, width, width], config.dropout)
        self.kept_end = nn.Linear(width, width)
        self.lost_end = nn.Linear(width, width)
        self.cut_bond = nn.Embedding(BOND_KINDS * 2, width)
        self.formula = nn.Linear(FORMULA_FEATURES, width)
        self.builder = _mlp([4 * width, config.builder_hidden, width], config.dropout)
        self.builder_norm = nn.LayerNorm(width)
        self.channels = len(HYDROGEN_SHIFTS) * channel_slots(config.channel_losses)
        self.head = _mlp([3 * width, *config.head_hidden, self.channels], config.dropout)

        # modules above, so the default network keeps `fg-s1-a`'s weights and their initial draw.
        if config.graph_context:
            self.graph_context = nn.Linear(width, width)
        if config.pooling == FragmentPooling.ATTENTION:
            self.pool_score = nn.Linear(width, 1)
        if config.interaction_layers:
            self.graph_token = nn.Linear(width, width)
            # Half the graph encoder's heads: a candidate has up to ten times as many fragments as atoms, and each
            # head keeps a fragments-by-fragments attention map for the backward pass.
            heads = max(1, config.graph.heads // 2)
            self.interaction = nn.ModuleList(
                PreNormBlock(width, heads, config.dropout) for _ in range(config.interaction_layers)
            )
            self.interaction_norm = nn.LayerNorm(width)
        rank = config.condition_rank
        if config.condition_mode == ConditionMode.FILM:
            self.film_scale = nn.Linear(width, width)
        if config.condition_mode == ConditionMode.LATE:
            self.late_fragment = nn.Linear(width, self.channels * rank)
            self.late_condition = _mlp([CONDITION_FEATURES, width, rank], config.dropout)
        if config.condition_mode == ConditionMode.DEPTH:
            self.depth_table = nn.Parameter(torch.zeros(2, self.channels * rank))
            self.depth_condition = _mlp([CONDITION_FEATURES, width, rank], config.dropout)

    def forward(self, batch: GeneratorBatch) -> torch.Tensor:
        return self.shares(self.encode(batch), batch.conditions)

    def encode(self, batch: GeneratorBatch) -> "EncodedFragments":
        """What does not read the condition: the graph encoder, the fragment state builder and the cut bonds."""
        graph_vector, atom_states = self.graph_encoder(batch.graphs)
        if self.config.detach_atom_states:
            atom_states = atom_states.detach()
        members = batch.members.to(atom_states.dtype)
        atom_mask = batch.atom_mask.to(atom_states.dtype)
        rest = atom_mask[:, None, :] - members
        kept_mean = members @ atom_states / members.sum(-1, keepdim=True).clamp(min=1.0)
        lost_mean = rest @ atom_states / rest.sum(-1, keepdim=True).clamp(min=1.0)
        if self.config.pooling == FragmentPooling.ATTENTION:
            kept_mean = self._attention_pooled(atom_states, batch.members)
        elif self.config.pooling == FragmentPooling.CUT_ONLY:
            kept_mean, lost_mean = torch.zeros_like(kept_mean), torch.zeros_like(lost_mean)
        cut = self._cut_bonds(atom_states, batch)
        fragment = self.builder(torch.cat([kept_mean, lost_mean, cut, self.formula(batch.formula)], dim=-1))
        if self.config.graph_context:
            fragment = fragment + self.graph_context(graph_vector)[:, None, :]
        return EncodedFragments(
            self.builder_norm(fragment),
            cut,
            batch.channel_valid,
            graph_vector,
            batch.fragment_mask,
            # The formula's last two features: one bond broken, two bonds broken.
            batch.formula[..., -2:],
        )

    def shares(self, encoded: "EncodedFragments", conditions: torch.Tensor) -> torch.Tensor:
        """Each candidate's log-shares under its condition row (`conditions` [C, adducts + condition features]):
        the condition's vector, the interaction layers when the network has them, and the intensity head."""
        mode = self.config.condition_mode
        acquisition = conditions[:, len(self.config.adducts) :]
        if mode in (ConditionMode.NONE, ConditionMode.LATE, ConditionMode.DEPTH):
            # Only the adduct enters the state and the head.
            conditions = torch.cat([conditions[:, : len(self.config.adducts)], torch.zeros_like(acquisition)], dim=1)
        condition = self.condition(conditions)[:, None, :].expand_as(encoded.fragments)
        fragment = encoded.fragments
        if mode == ConditionMode.FILM:
            fragment = fragment * (1.0 + torch.tanh(self.film_scale(condition)))
        fragment = fragment + condition
        if self.config.interaction_layers:
            fragment = self._interacted(fragment, encoded)
        logits = self.head(torch.cat([fragment, condition, encoded.cut], dim=-1)).float()
        rank = self.config.condition_rank
        if mode == ConditionMode.LATE:
            factors = self.late_fragment(fragment).float().unflatten(-1, (self.channels, rank))
            logits = logits + (factors * self.late_condition(acquisition).float()[:, None, None, :]).sum(-1)
        elif mode == ConditionMode.DEPTH:
            factors = (encoded.depth.float() @ self.depth_table.float()).unflatten(-1, (self.channels, rank))
            logits = logits + (factors * self.depth_condition(acquisition).float()[:, None, None, :]).sum(-1)
        logits = logits.reshape(len(logits), -1).masked_fill(~encoded.channel_valid, float("-inf"))
        return torch.log_softmax(logits, dim=-1)

    def _attention_pooled(self, atom_states: torch.Tensor, members: torch.Tensor) -> torch.Tensor:
        """Each fragment's atoms weighted by a softmax of a learned score over its own atoms [C, F, width]; a padded
        fragment, which has no atom, pools to zero."""
        scores = self.pool_score(atom_states).squeeze(-1)[:, None, :].float()
        weights = torch.softmax(scores.masked_fill(~members, float("-inf")), dim=-1).nan_to_num(0.0)
        return weights.to(atom_states.dtype) @ atom_states

    def _interacted(self, fragment: torch.Tensor, encoded: "EncodedFragments") -> torch.Tensor:
        tokens = torch.cat([self.graph_token(encoded.graph_vector)[:, None, :], fragment], dim=1)
        real = torch.cat([torch.ones_like(encoded.fragment_mask[:, :1]), encoded.fragment_mask], dim=1)
        bias = torch.zeros(real.shape, device=tokens.device).masked_fill(~real, float("-inf"))[:, None, None, :]
        for block in self.interaction:
            tokens = block(tokens, bias)
        return self.interaction_norm(tokens)[:, 1:]

    def _cut_bonds(self, atom_states: torch.Tensor, batch: GeneratorBatch) -> torch.Tensor:
        """Each fragment's cut bonds, summed: their kept and lost ends' states through two maps, and the bond's kind."""
        candidates, fragments, _ = batch.cut_kept.shape
        width = atom_states.shape[-1]

        def ends(indices: torch.Tensor) -> torch.Tensor:
            flat = indices.reshape(candidates, fragments * 2, 1).expand(-1, -1, width)
            return torch.gather(atom_states, 1, flat).reshape(candidates, fragments, 2, width)

        bonds = self.kept_end(ends(batch.cut_kept)) + self.lost_end(ends(batch.cut_lost))
        bonds = bonds + self.cut_bond(batch.cut_codes * 2 + batch.cut_rings)
        return (bonds * batch.cut_mask[..., None].to(bonds.dtype)).sum(dim=2)


def match_scores(log_shares: torch.Tensor, assignment: torch.Tensor, peak_shares: torch.Tensor) -> torch.Tensor:
    """`m(c, S)` of each candidate row: `log_shares` [C, J] its channels' log-shares, `assignment` [C, J] the peak
    each channel lands on (K, the last slot of `peak_shares` [C, K + 1], for none), `peak_shares` the measured shares
    with 0 in the last slot."""
    shares = log_shares.exp()
    landed = torch.zeros_like(peak_shares).scatter_add_(1, assignment, shares)
    root = torch.sqrt(peak_shares) * landed / torch.sqrt(landed + MATCH_EPSILON)
    return root[:, :-1].sum(dim=1)
