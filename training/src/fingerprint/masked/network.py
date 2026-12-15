
import torch
from pydantic import ConfigDict
from torch import nn

from src.common.datamodels import FrozenModel
from src.fingerprint.masked.datamodels import MaskedFingerprintConfig
from src.fingerprint.network import PeakNameTensors
from src.fingerprint.peak_transformer_network import PeakTransformerFingerprintNetwork
from src.spectra.acquisition import INSTRUMENT_KINDS


class PeakMemory(FrozenModel):
    """What the bit reader and the head read of a spectrum, one row an example: the peaks' vectors (rows, peaks,
    width), which of them are padding (rows, peaks), and the hidden layers' input from the spectrum (rows, hidden)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vectors: torch.Tensor
    is_padding: torch.Tensor
    spectrum_input: torch.Tensor

    def __len__(self) -> int:
        return len(self.vectors)

    def take(self, rows: torch.Tensor) -> "PeakMemory":
        """The memory of `rows` (positions, repeated as often as wanted)."""
        return PeakMemory(
            vectors=self.vectors[rows], is_padding=self.is_padding[rows], spectrum_input=self.spectrum_input[rows]
        )

    @staticmethod
    def joined(first: "PeakMemory", second: "PeakMemory") -> "PeakMemory":
        """`first`'s rows, then `second`'s; the one of fewer peaks padded to the other's."""
        peaks = max(first.vectors.shape[1], second.vectors.shape[1])
        vectors, padding = [], []
        for memory in (first, second):
            missing = peaks - memory.vectors.shape[1]
            vectors.append(nn.functional.pad(memory.vectors, (0, 0, 0, missing)))
            padding.append(nn.functional.pad(memory.is_padding, (0, missing), value=True))
        return PeakMemory(
            vectors=torch.cat(vectors),
            is_padding=torch.cat(padding),
            spectrum_input=torch.cat([first.spectrum_input, second.spectrum_input]),
        )


class MaskedFingerprintNetwork(nn.Module):
    """Logits of a structure's bits from its peaks (or the no-spectrum token) and the bits shown of it."""

    def __init__(self, config: MaskedFingerprintConfig):
        super().__init__()
        self.config = config
        network = config.network
        # Made first, so that its weights are drawn as `pt-fp`'s are; a training starts from `pt-fp`'s anyway.
        self.spectrum_network = PeakTransformerFingerprintNetwork(network)
        width = config.reader_width
        # One vector a bit, and the reader token after the last bit.
        self.bit_vectors = nn.Embedding(network.fingerprint_size + 1, width)
        layer = nn.TransformerDecoderLayer(
            width,
            config.reader_heads,
            dim_feedforward=4 * width,
            dropout=config.reader_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.bit_reader = nn.TransformerDecoder(layer, config.reader_layers, norm=nn.LayerNorm(width))
        self.bits_layer = nn.Linear(width, network.hidden_size)
        nn.init.zeros_(self.bits_layer.weight)
        nn.init.zeros_(self.bits_layer.bias)
        self.no_spectrum_token = nn.Parameter(torch.randn(width) * 0.02)

    @property
    def fingerprint_size(self) -> int:
        return self.config.network.fingerprint_size

    def peak_memory(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        conditions: torch.Tensor | None = None,
    ) -> PeakMemory:
        """The memory of spectra (padded peak arrays, as `PeakTransformerFingerprintNetwork` reads them); `conditions`
        for a network that reads the collision energy."""
        spectrum_network = self.spectrum_network
        vectors, is_padding = spectrum_network.peak_vectors(mzs, intensities, precursor_mzs)
        spectrum_input = spectrum_network.spectrum_input(vectors, is_padding, precursor_mzs, adduct_codes)
        if self.config.network.collision_energy:
            if conditions is None:
                raise ValueError("a network that reads the collision energy is given each spectrum's conditions")
            energy = conditions[:, len(INSTRUMENT_KINDS) :].to(spectrum_network.energy_layer.weight.dtype)
            spectrum_input = spectrum_input + spectrum_network.energy_layer(energy)
        return PeakMemory(vectors=vectors, is_padding=is_padding, spectrum_input=spectrum_input)

    def no_spectrum_memory(self, count: int) -> PeakMemory:
        """The memory of `count` structures without a spectrum: the learned token in the peaks' place."""
        token = self.no_spectrum_token
        return PeakMemory(
            vectors=token.expand(count, 1, -1),
            is_padding=torch.zeros((count, 1), dtype=torch.bool, device=token.device),
            spectrum_input=self.spectrum_network.pooled_layer(token).expand(count, -1),
        )

    def logits(self, memory: PeakMemory, shown_positions: torch.Tensor) -> torch.Tensor:
        """One row of bit logits for each row of `memory`, shown the bits of `shown_positions` (rows, at most bits;
        -1 after a row's last)."""
        count = len(memory)
        reader_token = torch.full((count, 1), self.fingerprint_size, dtype=torch.long, device=shown_positions.device)
        tokens = torch.cat([reader_token, shown_positions.clamp_min(0).long()], dim=1)
        is_padding = torch.cat(
            [torch.zeros((count, 1), dtype=torch.bool, device=tokens.device), shown_positions < 0], dim=1
        )
        read = self.bit_reader(
            self.bit_vectors(tokens),
            memory.vectors,
            tgt_key_padding_mask=is_padding,
            memory_key_padding_mask=memory.is_padding,
        )
        kept = (~is_padding).to(read.dtype)[..., None]
        pooled = (read * kept).sum(dim=1) / kept.sum(dim=1)
        hidden = self.spectrum_network.hidden(memory.spectrum_input + self.bits_layer(pooled))
        return self.spectrum_network.output(hidden)

    def forward(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        formulas: torch.Tensor | None = None,
        formula_shown: torch.Tensor | None = None,
        peak_names: PeakNameTensors | None = None,
        conditions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The plain reading, no bit shown: one row of bit logits for each spectrum, called as a fingerprint network is
        (`formulas`, `formula_shown` and `peak_names` are not read)."""
        memory = self.peak_memory(mzs, intensities, precursor_mzs, adduct_codes, conditions)
        nothing = torch.full((len(memory), 0), -1, dtype=torch.long, device=mzs.device)
        return self.logits(memory, nothing)
