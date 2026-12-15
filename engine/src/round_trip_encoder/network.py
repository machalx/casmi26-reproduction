
import math

import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional

from src.round_trip_encoder.datamodels import RoundTripEncoderConfig
from src.round_trip_encoder.formula_counts import FORMULA_LEG_FEATURES, formula_leg_inputs
from src.round_trip_encoder.fragment_leg import FragmentLeg
from src.spectra.peak_transformer import PeakTransformerNetwork, fourier_features, fourier_wavelengths, kept_peaks

# The weights of `pt-fp`'s bits head, which E_s does not keep: what is decoded is z (section 1.3).
READER_HEAD = "output."
# E_s's weights that `pt-fp` does not hold: the projection to z and the optional reader additions.
NEW_READER_PREFIXES = ("projection", "extra_layers.", "peak_context_projection")
# E_c's, D_fp's and D_f's weights in a network's state: what `--structure-side-from` reads (section 12.4).
STRUCTURE_PART_PREFIXES = ("structure_side.", "fingerprint_head.", "formula_head.")
PEAK_CONTEXT_FEATURES = 4


def peak_context_features(mzs: torch.Tensor, heights: torch.Tensor) -> torch.Tensor:
    """Each kept peak's log(1 + gap in Da) and neighbour's share of their summed square-root heights, first
    for its lower and then for its higher m/z neighbour. An absent neighbour gives two zeros. No precursor or
    acquisition metadata is read. Inputs are the measured peaks in m/z order with padding last (`kept_peaks`)."""
    lower, higher = heights[:, :-1].float(), heights[:, 1:].float()
    paired = (lower > 0) & (higher > 0)
    differences = mzs[:, 1:].float() - mzs[:, :-1].float()
    gaps = torch.log1p(torch.where(paired, differences, 0.0))
    combined = (lower + higher).clamp_min(torch.finfo(torch.float32).tiny)
    lower_share = torch.where(paired, lower / combined, 0.0)
    higher_share = torch.where(paired, higher / combined, 0.0)
    return torch.stack(
        (
            functional.pad(gaps, (1, 0)),
            functional.pad(lower_share, (1, 0)),
            functional.pad(gaps, (0, 1)),
            functional.pad(higher_share, (0, 1)),
        ),
        dim=-1,
    )


class SpectrumSide(PeakTransformerNetwork):
    """E_s: one z of length 1 for each spectrum."""

    def __init__(self, config: RoundTripEncoderConfig):
        super().__init__(config.reader, config.reader.peak_transformer)
        self.projection = nn.Linear(config.reader.hidden_size, config.embedding_size)
        self.projection_norm = nn.LayerNorm(config.embedding_size)
        self.extra_layers = identity_layers(config) if config.reader_extra_layers else None
        self.peak_context_projection = (
            nn.Parameter(torch.zeros(config.reader.peak_transformer.width, PEAK_CONTEXT_FEATURES))
            if config.reader_peak_context
            else None
        )

    def _kept_peak_vectors(
        self, mzs: torch.Tensor, heights: torch.Tensor, precursor_mzs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vectors, is_padding = super()._kept_peak_vectors(mzs, heights, precursor_mzs)
        if self.extra_layers is not None:
            vectors = self.extra_layers(vectors, src_key_padding_mask=is_padding)
        return vectors, is_padding

    def _token_vectors(self, tokens: torch.Tensor, mzs: torch.Tensor, heights: torch.Tensor) -> torch.Tensor:
        vectors = super()._token_vectors(tokens, mzs, heights)
        if self.peak_context_projection is None:
            return vectors
        residual = functional.linear(peak_context_features(mzs, heights), self.peak_context_projection)
        return vectors + residual.to(vectors.dtype)

    def forward(
        self, mzs: torch.Tensor, intensities: torch.Tensor, precursor_mzs: torch.Tensor, adduct_codes: torch.Tensor
    ) -> torch.Tensor:
        hidden = self.read(mzs, intensities, precursor_mzs, adduct_codes)
        return functional.normalize(self.projection_norm(self.projection(hidden)), dim=-1)

    def forward_with_peaks(
        self, mzs: torch.Tensor, intensities: torch.Tensor, precursor_mzs: torch.Tensor, adduct_codes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """z, as `forward` makes it, and from the same pass the reader's peaks (section 12.10): their vectors after the
        transformer (spectra, peaks, width), their m/z and heights (spectra, peaks; by m/z, padding last) and which are
        padding. The fragment leg reads them, so it costs no second pass."""
        peak_mzs, peak_heights = kept_peaks(mzs, intensities, self.transformer)
        vectors, attention_padding = self._kept_peak_vectors(peak_mzs, peak_heights, precursor_mzs)
        hidden = self.hidden(self.spectrum_input(vectors, attention_padding, precursor_mzs, adduct_codes))
        z = functional.normalize(self.projection_norm(self.projection(hidden)), dim=-1)
        return z, vectors, peak_mzs, peak_heights, peak_heights <= 0

    def load_reader(self, state: dict[str, torch.Tensor]) -> None:
        """The reader's weights from a peak-transformer fingerprint network's state (`pt-fp`): every weight but the
        round-trip reader additions must be there, and only the bits head may be left over. Refused otherwise."""
        missing, unexpected = self.load_state_dict(state, strict=False)
        lacking = [key for key in missing if not key.startswith(NEW_READER_PREFIXES)]
        left_over = [key for key in unexpected if not key.startswith(READER_HEAD)]
        if lacking or left_over:
            raise ValueError(f"the reader's weights do not fit E_s: it lacks {lacking}, holds {left_over}")


def identity_layers(config: RoundTripEncoderConfig) -> nn.TransformerEncoder:
    transformer = config.reader.peak_transformer
    state = torch.get_rng_state()
    layer = nn.TransformerEncoderLayer(
        transformer.width,
        transformer.heads,
        dim_feedforward=4 * transformer.width,
        dropout=transformer.dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    layers = nn.TransformerEncoder(layer, config.reader_extra_layers, enable_nested_tensor=False)
    torch.set_rng_state(state)
    for added in layers.layers:
        for projection in (added.self_attn.out_proj, added.linear2):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
    return layers


class FormulaLeg(nn.Module):
    """E_f: a formula's counts (`src.round_trip_encoder.formula_counts`) to a vector of `formula_width`."""

    def __init__(self, config: RoundTripEncoderConfig):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(FORMULA_LEG_FEATURES, config.formula_width),
            nn.ReLU(),
            nn.Linear(config.formula_width, config.formula_width),
        )

    def forward(self, counts: torch.Tensor) -> torch.Tensor:
        return self.layers(formula_leg_inputs(counts))


class FragmentBag(nn.Module):
    """E_c's fragment leg of the joint embedding (`fragment_input`): a structure's one-bond fragments, each read from
    its neutral mass m, the rest M - m (M the structure's neutral mass) as Fourier features of the reader's wavelengths
    and m / M, through two layers; summed over the square root of their count. It reads fragments one at a time, never a
    structure as a whole (the fault of part 1, section 12.4)."""

    def __init__(self, config: RoundTripEncoderConfig):
        super().__init__()
        transformer = config.reader.peak_transformer
        self.register_buffer("wavelengths", fourier_wavelengths(transformer), persistent=False)
        self.width = config.fragment_input_width
        self.layers = nn.Sequential(
            nn.Linear(4 * transformer.frequencies + 1, config.fragment_input_hidden),
            nn.ReLU(),
            nn.Linear(config.fragment_input_hidden, config.fragment_input_width),
        )

    def forward(self, masses: torch.Tensor, kept: torch.Tensor, whole: torch.Tensor) -> torch.Tensor:
        """The vector (structures, width) of each structure's fragments: `masses` (structures, fragments; Da), `kept`
        (which are fragments) and `whole` (structures; Da). A structure without a fragment gets zeros."""
        where = kept.nonzero(as_tuple=True)
        fragment = masses[where]
        rest = whole[where[0]] - fragment
        inputs = torch.cat(
            [
                fourier_features(fragment, self.wavelengths),
                fourier_features(rest, self.wavelengths),
                (fragment / whole[where[0]].clamp_min(1e-6)).float()[:, None],
            ],
            dim=-1,
        )
        vectors = self.layers(inputs)
        summed = torch.zeros((len(masses), self.width), dtype=vectors.dtype, device=vectors.device)
        summed = summed.index_add(0, where[0], vectors)
        return summed / kept.sum(dim=1).float().clamp_min(1.0).sqrt()[:, None]


class StructureSide(nn.Module):
    """E_c: one z' of length 1 for each structure, from its set bits and its formula's counts (and with
    `fragment_input`, its one-bond fragments: the joint embedding)."""

    def __init__(self, config: RoundTripEncoderConfig):
        super().__init__()
        self.bit_vectors = nn.EmbeddingBag(config.fingerprint_size, config.bits_width, mode="sum")
        self.formula_leg = FormulaLeg(config)
        self.fragment_bag = FragmentBag(config) if config.fragment_input else None
        joined_input = config.bits_width + config.formula_width
        joined_input += config.fragment_input_width if config.fragment_input else 0
        if config.structure_side == "linear":
            self.joined = nn.Sequential(
                nn.Linear(joined_input, config.embedding_size), nn.LayerNorm(config.embedding_size)
            )
        else:
            self.joined = nn.Sequential(
                nn.Linear(joined_input, config.joined_width),
                nn.ReLU(),
                nn.Linear(config.joined_width, config.embedding_size),
                nn.LayerNorm(config.embedding_size),
            )

    def forward(
        self,
        bit_indices: torch.Tensor,
        bag_offsets: torch.Tensor,
        bit_counts: torch.Tensor,
        counts: torch.Tensor,
        fragments: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """z' of each structure: its set bits flat (`bit_indices`), where each structure's start (`bag_offsets`), how
        many each has (`bit_counts`), and its formula's counts (`counts`, structures by `FORMULA_COLUMNS`); with the
        joint embedding also its one-bond fragments (`fragments`: masses, kept, the structure's mass, as
        `FragmentCatalogue.padded` gives them)."""
        bag = self.bit_vectors(bit_indices, bag_offsets) / bit_counts.float().clamp_min(1.0).sqrt()[:, None]
        if self.fragment_bag is None:
            return self.encode(bag, self.formula_leg(counts))
        if fragments is None:
            raise ValueError("a joint embedding reads each structure's fragments: give them")
        return self.encode(bag, self.formula_leg(counts), self.fragment_bag(*fragments))

    def encode(
        self, bag: torch.Tensor, formula_vectors: torch.Tensor, fragment_vectors: torch.Tensor | None = None
    ) -> torch.Tensor:
        """z' from the bits leg's vector and the formula leg's (and the fragments', for the joint embedding)."""
        parts = [bag, formula_vectors] if fragment_vectors is None else [bag, formula_vectors, fragment_vectors]
        return functional.normalize(self.joined(torch.cat(parts, dim=-1)), dim=-1)

    def soft_bag(self, probabilities: torch.Tensor) -> torch.Tensor:
        """The bits leg of soft bits (section 1.6): Σ_b p_b e_b over the square root of Σ_b p_b."""
        return probabilities @ self.bit_vectors.weight / probabilities.sum(dim=-1, keepdim=True).clamp_min(1.0).sqrt()

    def fixed(self) -> "FixedStructureSide":
        """This E_c with its weights cut from the gradient: what the cycle reads (section 1.6)."""
        return FixedStructureSide(self)


class FixedStructureSide:
    """E_c whose weights get no gradient: its inputs still do. The cycle's E_c (section 1.6)."""

    def __init__(self, structure_side: StructureSide):
        self.structure_side = structure_side
        self.weights = {name: weight.detach() for name, weight in structure_side.named_parameters()}

    def formula_vectors(self, counts: torch.Tensor) -> torch.Tensor:
        leg = self.structure_side.formula_leg
        prefix = "formula_leg."
        own = {name[len(prefix) :]: value for name, value in self.weights.items() if name.startswith(prefix)}
        return functional_call(leg, own, (counts,))

    def encode_soft(self, probabilities: torch.Tensor, formula_vectors: torch.Tensor) -> torch.Tensor:
        """z~ of soft bits and a soft formula vector (no cycle for a joint embedding: D reads no fragments)."""
        if self.structure_side.fragment_bag is not None:
            raise ValueError("the cycle re-encodes bits and a formula: a joint embedding also reads fragments")
        bit_vectors = self.weights["bit_vectors.weight"]
        bag = probabilities @ bit_vectors / probabilities.sum(dim=-1, keepdim=True).clamp_min(1.0).sqrt()
        prefix = "joined."
        own = {name[len(prefix) :]: value for name, value in self.weights.items() if name.startswith(prefix)}
        joined = functional_call(self.structure_side.joined, own, (torch.cat([bag, formula_vectors], dim=-1),))
        return functional.normalize(joined, dim=-1)


class FingerprintHead(nn.Module):
    """D_fp: z to a logit for each bit."""

    def __init__(self, config: RoundTripEncoderConfig):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(config.embedding_size, config.fingerprint_head_width),
            nn.ReLU(),
            nn.Linear(config.fingerprint_head_width, config.fingerprint_size),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.layers(z)


class FormulaHead(nn.Module):
    """D_f: a logit for each candidate formula, `<W_f z, E_f(f)> / t_f`, the formula vectors given."""

    def __init__(self, config: RoundTripEncoderConfig):
        super().__init__()
        self.projection = nn.Linear(config.embedding_size, config.formula_width, bias=False)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(config.formula_temperature)))

    def forward(self, z: torch.Tensor, formula_vectors: torch.Tensor) -> torch.Tensor:
        """`z` (rows, embedding), `formula_vectors` (rows, candidates, width): (rows, candidates)."""
        return torch.einsum("rw,rcw->rc", self.projection(z), formula_vectors) / self.log_temperature.exp()


class ConfirmingCritic(nn.Module):
    """One logit for each pair (z, z'): is it one molecule? (section 1.5)"""

    def __init__(self, config: RoundTripEncoderConfig):
        super().__init__()
        layers: list[nn.Module] = []
        width = 4 * config.embedding_size
        for hidden in config.critic_widths:
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, z_prime: torch.Tensor) -> torch.Tensor:
        """`z` and `z_prime` of one shape (..., embedding), broadcast: (...)."""
        z, z_prime = torch.broadcast_tensors(z, z_prime)
        return self.layers(torch.cat([z, z_prime, z * z_prime, (z - z_prime).abs()], dim=-1)).squeeze(-1)


class RoundTripEncoderNetwork(nn.Module):
    """E_s, E_c, D_fp, D_f and the critic."""

    def __init__(self, config: RoundTripEncoderConfig):
        super().__init__()
        self.config = config
        self.spectrum_side = SpectrumSide(config)
        self.structure_side = StructureSide(config)
        self.fingerprint_head = FingerprintHead(config)
        self.formula_head = FormulaHead(config)
        self.critic = ConfirmingCritic(config)
        self.fragment_leg = FragmentLeg(config) if config.fragment_leg else None

    def structure_part_parameters(self) -> list[nn.Parameter]:
        """E_c's, D_fp's and D_f's weights: what stage S trains and `--structure-side-from` fixes (section 12.4)."""
        return [
            *self.structure_side.parameters(),
            *self.fingerprint_head.parameters(),
            *self.formula_head.parameters(),
        ]

    def reader_parameters(self) -> list[nn.Parameter]:
        """E_s's weights that start trained (`pt-fp`'s reader): taught at the lower rate (section 9)."""
        return [
            weight for name, weight in self.spectrum_side.named_parameters() if not name.startswith(NEW_READER_PREFIXES)
        ]

    def new_parameters(self) -> list[nn.Parameter]:
        """Every other weight."""
        reader = {id(weight) for weight in self.reader_parameters()}
        return [weight for weight in self.parameters() if id(weight) not in reader]
