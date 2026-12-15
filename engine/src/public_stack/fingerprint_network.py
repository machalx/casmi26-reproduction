
import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional

# The heads' hidden sizes, the elements the second head estimates, and the feed-forward layers' widening.
BIT_HEAD_HIDDEN = 2048
ELEMENT_HEAD_HIDDEN = 256
ELEMENTS = 10
FEED_FORWARD_FACTOR = 4
# The wavelengths a mass is read at: 10^-2 to 10^3.3 Da. An energy's: 10^0 to 10^2.2, a quarter as many.
MASS_EXPONENTS = (-2.0, 3.3)
ENERGY_EXPONENTS = (0.0, 2.2)
ENERGY_WAVES_SHARE = 4
# The four plain numbers of the spectrum's token: energy known, merged count, mode, the precursor's logarithm.
ACQUISITION_NUMBERS = 4
# Our module names by theirs, at the network's top and inside a block; a wave table's one buffer.
OUR_NAMES = {
    "mz_emb": "peak_mz_waves",
    "nl_emb": "loss_waves",
    "int_emb": "intensity_layer",
    "pk": "peak_layer",
    "prec_emb": "precursor_waves",
    "ad": "adduct_embedding",
    "ce_emb": "energy_waves",
    "gl": "acquisition_layer",
    "blocks": "attention_blocks",
    "norm": "summary_norm",
    "head": "bit_head",
    "elem_head": "element_head",
}
OUR_BLOCK_NAMES = {
    "n1": "attention_norm",
    "qkv": "query_key_value",
    "o": "attention_output",
    "n2": "feed_forward_norm",
    "ff": "feed_forward",
}
OUR_WAVE_BUFFER = {"inv": "angular_rates"}


class WaveEmbedding(nn.Module):
    """A number written as its sine and cosine at `size / 2` wavelengths, spaced evenly on a logarithmic scale
    between 10 to the two exponents.

    Example: with `size` 8 and the exponents (-2, 3) the m/z 100.0 becomes the sines, then the cosines, of
    2 pi x 100 over the four wavelengths 0.01, 0.464, 21.5 and 1,000."""

    def __init__(self, size: int, exponents: tuple[float, float]):
        super().__init__()
        lowest, highest = exponents
        wavelengths = torch.pow(10.0, (highest - lowest) * torch.linspace(0, 1, size // 2) + lowest)
        self.register_buffer("angular_rates", (2 * math.pi) / wavelengths)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        angles = values.unsqueeze(-1) * self.angular_rates
        return torch.cat([torch.sin(angles), torch.cos(angles)], -1)


class AttentionBlock(nn.Module):
    """One pre-norm transformer block: every token attends to every real token, then a feed-forward layer; each
    half is added to what it was given."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.query_key_value = nn.Linear(width, 3 * width)
        self.attention_output = nn.Linear(width, width)
        self.feed_forward_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, FEED_FORWARD_FACTOR * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(FEED_FORWARD_FACTOR * width, width),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        spectra, count, width = tokens.shape
        queries, keys, values = (
            self.query_key_value(self.attention_norm(tokens))
            .view(spectra, count, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        attended = functional.scaled_dot_product_attention(
            queries, keys, values, attn_mask=(~padding)[:, None, None, :]
        )
        tokens = tokens + self.dropout(self.attention_output(attended.transpose(1, 2).reshape(spectra, count, width)))
        return tokens + self.dropout(self.feed_forward(self.feed_forward_norm(tokens)))


class SpectrumFingerprintNetwork(nn.Module):
    """Predicts a spectrum's fingerprint logits and element estimates.

    Example: for 3 spectra padded to 160 peaks, of a network with 10,226 bits, `forward` gives 3 x 10,226 logits and
    3 x 10 element estimates."""

    def __init__(
        self, bits: int, adducts: int, width: int = 512, layers: int = 8, heads: int = 8, dropout: float = 0.1
    ):
        super().__init__()
        self.bits = bits
        self.peak_mz_waves = WaveEmbedding(width, MASS_EXPONENTS)
        self.loss_waves = WaveEmbedding(width, MASS_EXPONENTS)
        self.intensity_layer = nn.Linear(2, width)
        self.peak_layer = nn.Linear(3 * width, width)
        self.precursor_waves = WaveEmbedding(width, MASS_EXPONENTS)
        self.adduct_embedding = nn.Embedding(adducts, width)
        energy_waves = width // ENERGY_WAVES_SHARE
        self.energy_waves = WaveEmbedding(energy_waves, ENERGY_EXPONENTS)
        self.acquisition_layer = nn.Linear(width + energy_waves + ACQUISITION_NUMBERS, width)
        self.attention_blocks = nn.ModuleList([AttentionBlock(width, heads, dropout) for _ in range(layers)])
        self.summary_norm = nn.LayerNorm(width)
        self.bit_head = nn.Sequential(
            nn.Linear(2 * width, BIT_HEAD_HIDDEN), nn.GELU(), nn.Dropout(dropout), nn.Linear(BIT_HEAD_HIDDEN, bits)
        )
        self.element_head = nn.Sequential(
            nn.Linear(2 * width, ELEMENT_HEAD_HIDDEN), nn.GELU(), nn.Linear(ELEMENT_HEAD_HIDDEN, ELEMENTS)
        )

    def forward(
        self,
        peak_mzs: torch.Tensor,
        peak_intensities: torch.Tensor,
        padding: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_indices: torch.Tensor,
        energies: torch.Tensor,
        energy_known: torch.Tensor,
        merged_counts: torch.Tensor,
        modes: torch.Tensor,
        *,
        spectrum_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The bit logits and the element estimates of each spectrum.

        `peak_mzs` and `peak_intensities` are spectra x peaks, float; `padding` the same shape, True where a row has
        no peak. The other six hold a value a spectrum: the precursor's m/z, the adduct's place in the table, the
        collision energy in eV, 1.0 where it is known, the merged count over 4, and the mode as +1.0 or -1.0.
        `spectrum_context`, when supplied, adds one learned vector per spectrum to the acquisition token."""
        losses = (precursor_mzs[:, None] - peak_mzs).clamp(min=0)
        peaks = self.peak_layer(
            torch.cat(
                [
                    self.peak_mz_waves(peak_mzs),
                    self.loss_waves(losses),
                    self.intensity_layer(torch.stack([peak_intensities, peak_intensities * peak_intensities], -1)),
                ],
                -1,
            )
        )
        spectrum = self.acquisition_layer(
            torch.cat(
                [
                    self.precursor_waves(precursor_mzs),
                    self.energy_waves(energies / 10.0 + 1.0),
                    energy_known.unsqueeze(-1),
                    merged_counts.unsqueeze(-1),
                    modes.unsqueeze(-1),
                    torch.log1p(precursor_mzs).unsqueeze(-1) / 10.0,
                ],
                -1,
            )
        ) + self.adduct_embedding(adduct_indices)
        if spectrum_context is not None:
            spectrum = spectrum + spectrum_context
        tokens = torch.cat([spectrum.unsqueeze(1), peaks], 1)
        # The spectrum's own token is never padding.
        padding = torch.cat([torch.zeros(len(padding), 1, dtype=torch.bool, device=padding.device), padding], 1)
        for block in self.attention_blocks:
            tokens = block(tokens, padding)
        tokens = self.summary_norm(tokens)
        real = (~padding[:, 1:]).float().unsqueeze(-1)
        peak_mean = (tokens[:, 1:] * real).sum(1) / real.sum(1).clamp(min=1)
        summary = torch.cat([tokens[:, 0], peak_mean], -1)
        return self.bit_head(summary), self.element_head(summary)


def our_state_dict(
    their_state: Mapping[str, torch.Tensor], names: Mapping[str, str] = OUR_NAMES
) -> dict[str, torch.Tensor]:
    """A checkpoint's tensors under our module names. Raises KeyError for a tensor of a module their architecture
    does not have. `names` are our top-level names by theirs: this network's, or another architecture's that is
    built of the same blocks and wave tables (the second engine's).

    Example: `blocks.3.qkv.weight` becomes `attention_blocks.3.query_key_value.weight`, `mz_emb.inv` becomes
    `peak_mz_waves.angular_rates`, `head.3.bias` becomes `bit_head.3.bias`."""
    renamed = {}
    for name, tensor in their_state.items():
        module, _, rest = name.partition(".")
        ours = names[module]
        if module == "blocks":
            block, part, tail = rest.split(".", 2)
            rest = f"{block}.{OUR_BLOCK_NAMES[part]}.{tail}"
        elif rest in OUR_WAVE_BUFFER:
            rest = OUR_WAVE_BUFFER[rest]
        renamed[f"{ours}.{rest}"] = tensor
    return renamed


def their_state_dict(our_state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """`our_state_dict` reversed: this network's tensors under their module names, as their checkpoints store them.

    Example: `attention_blocks.3.query_key_value.weight` becomes `blocks.3.qkv.weight`, and
    `peak_mz_waves.angular_rates` becomes `mz_emb.inv`."""
    names = {ours: theirs for theirs, ours in OUR_NAMES.items()}
    block_names = {ours: theirs for theirs, ours in OUR_BLOCK_NAMES.items()}
    wave_buffers = {ours: theirs for theirs, ours in OUR_WAVE_BUFFER.items()}
    renamed = {}
    for name, tensor in our_state.items():
        module, _, rest = name.partition(".")
        theirs = names[module]
        if theirs == "blocks":
            block, part, tail = rest.split(".", 2)
            rest = f"{block}.{block_names[part]}.{tail}"
        elif rest in wave_buffers:
            rest = wave_buffers[rest]
        renamed[f"{theirs}.{rest}"] = tensor
    return renamed
