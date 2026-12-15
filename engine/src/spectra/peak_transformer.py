
import math

import torch
from torch import nn

from src.spectra.bag_of_peaks import PRECURSOR_SCALE
from src.spectra.base import BaseSpectrumReader
from src.spectra.datamodels import BagOfPeaksConfig, PeakTransformerConfig


def fourier_wavelengths(config: PeakTransformerConfig) -> torch.Tensor:
    """The wavelengths (Da) of the Fourier features, evenly spaced in log from the shortest to the longest."""
    return torch.logspace(
        math.log10(config.shortest_wavelength),
        math.log10(config.longest_wavelength),
        config.frequencies,
        dtype=torch.float64,
    )


def fourier_features(masses: torch.Tensor, wavelengths: torch.Tensor) -> torch.Tensor:
    """The cosine and sine of 2π · mass / wavelength (..., 2 · wavelengths) as float32, the phase taken in float64."""
    phases = torch.frac(masses.double()[..., None] / wavelengths) * (2.0 * math.pi)
    return torch.cat([torch.cos(phases), torch.sin(phases)], dim=-1).float()


def kept_peaks(
    mzs: torch.Tensor, intensities: torch.Tensor, config: PeakTransformerConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """The m/z and heights (spectra, `config.peaks`) of the peaks a spectrum is read by (step 1): the tallest, then in     the order of their m/z, padding last with m/z 0 and height 0."""
    heights = intensities.float()
    mzs = torch.where(heights > 0, mzs.float(), torch.zeros_like(heights))
    if heights.shape[1] < config.peaks:
        padding = config.peaks - heights.shape[1]
        heights = nn.functional.pad(heights, (0, padding))
        mzs = nn.functional.pad(mzs, (0, padding))
    # The tallest first; among equal heights, the lower m/z.
    by_mz = torch.argsort(mzs, dim=1, stable=True)
    by_height = torch.argsort(torch.gather(heights, 1, by_mz), dim=1, descending=True, stable=True)
    places = torch.gather(by_mz, 1, by_height[:, : config.peaks])
    kept_heights, kept_mzs = torch.gather(heights, 1, places), torch.gather(mzs, 1, places)
    # Then in the order of m/z, padding last: the same peaks in any order make the same tokens in the same order.
    order = torch.argsort(torch.where(kept_heights > 0, kept_mzs, torch.full_like(kept_mzs, math.inf)), dim=1)
    return torch.gather(kept_mzs, 1, order), torch.gather(kept_heights, 1, order)


def peak_tokens(
    mzs: torch.Tensor,
    intensities: torch.Tensor,
    precursor_mzs: torch.Tensor,
    config: PeakTransformerConfig,
    wavelengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each spectrum's tokens (spectra, `config.peaks`, `config.token_features`) and which of them are padding
    (spectra, `config.peaks`), from padded peak arrays whose intensities are square roots scaled to a unit length:
    the tallest peaks, in the order of their m/z. A spectrum without a peak keeps its first token unmasked (a token of
    zeros), so that its attention has a key."""
    kept_mzs, kept_heights = kept_peaks(mzs, intensities, config)
    return _kept_peak_tokens(kept_mzs, kept_heights, precursor_mzs, wavelengths)


def _kept_peak_tokens(
    kept_mzs: torch.Tensor,
    kept_heights: torch.Tensor,
    precursor_mzs: torch.Tensor,
    wavelengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    is_padding = kept_heights <= 0
    # The stored values are square roots of the intensities, so this is the square root of the relative intensity.
    relative = kept_heights / kept_heights.max(dim=1, keepdim=True).values.clamp_min(torch.finfo(torch.float32).tiny)
    gaps = precursor_mzs.float()[:, None] - kept_mzs
    tokens = torch.cat(
        [fourier_features(kept_mzs, wavelengths), fourier_features(gaps, wavelengths), relative[..., None]], dim=-1
    )
    tokens = tokens * ~is_padding[..., None]
    is_padding[:, 0] = False
    return tokens, is_padding


class PeakTransformerNetwork(BaseSpectrumReader):
    """One hidden vector for each spectrum, from its peaks read by a transformer, its precursor and its adduct."""

    def __init__(self, config: BagOfPeaksConfig, transformer: PeakTransformerConfig):
        super().__init__()
        self.config = config
        self.transformer = transformer
        self.register_buffer("wavelengths", fourier_wavelengths(transformer), persistent=False)
        self.token_layer = nn.Linear(transformer.token_features, transformer.width)
        layer = nn.TransformerEncoderLayer(
            transformer.width,
            transformer.heads,
            dim_feedforward=4 * transformer.width,
            dropout=transformer.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, transformer.layers, enable_nested_tensor=False)
        self.last_norm = nn.LayerNorm(transformer.width)
        self.pooled_layer = nn.Linear(transformer.width, config.hidden_size)
        self.adduct_vectors = nn.Embedding(len(config.adducts), config.hidden_size)
        self.precursor_layer = nn.Linear(1, config.hidden_size)
        layers: list[nn.Module] = [nn.LayerNorm(config.hidden_size), nn.ReLU()]
        for _ in range(config.hidden_layers):
            layers += [nn.Linear(config.hidden_size, config.hidden_size), nn.ReLU(), nn.Dropout(config.dropout)]
        self.hidden = nn.Sequential(*layers)

    def read(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        added: torch.Tensor | None = None,
    ) -> torch.Tensor:
        peak_vectors, is_padding = self.peak_vectors(mzs, intensities, precursor_mzs)
        inputs = self.spectrum_input(peak_vectors, is_padding, precursor_mzs, adduct_codes)
        if added is not None:
            inputs = inputs + added
        return self.hidden(inputs)

    def peak_vectors(
        self, mzs: torch.Tensor, intensities: torch.Tensor, precursor_mzs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each spectrum's peaks after the transformer's last layer (spectra, `peaks`, width), and which of them are         padding (spectra, `peaks`): step 3 of the module's reading."""
        peak_mzs, peak_heights = kept_peaks(mzs, intensities, self.transformer)
        return self._kept_peak_vectors(peak_mzs, peak_heights, precursor_mzs)

    def _kept_peak_vectors(
        self, mzs: torch.Tensor, heights: torch.Tensor, precursor_mzs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, is_padding = _kept_peak_tokens(mzs, heights, precursor_mzs, self.wavelengths)
        vectors = self._token_vectors(tokens, mzs, heights)
        return self.last_norm(self.encoder(vectors, src_key_padding_mask=is_padding)), is_padding

    def _token_vectors(self, tokens: torch.Tensor, mzs: torch.Tensor, heights: torch.Tensor) -> torch.Tensor:
        """Project each token before attention. Subclasses can add features from the same kept peaks."""
        return self.token_layer(tokens)

    def spectrum_input(
        self,
        peak_vectors: torch.Tensor,
        is_padding: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
    ) -> torch.Tensor:
        """The hidden layers' input before anything is added (step 4): the peaks' mean through one linear layer, plus
        the adduct's vector and the precursor's."""
        kept = (~is_padding).to(peak_vectors.dtype)[..., None]
        pooled = (peak_vectors * kept).sum(dim=1) / kept.sum(dim=1)
        return (
            self.pooled_layer(pooled)
            + self.adduct_vectors(adduct_codes)
            + self.precursor_layer(precursor_mzs[:, None].float() / PRECURSOR_SCALE)
        )
