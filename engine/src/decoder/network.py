
import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional

from src.decoder.attention import GatedMultiheadAttention, QueryKeyNormAttention, StreamApartAttention
from src.decoder.cortex import BasalCortexModule, CortexTrajectory
from src.decoder.datamodels import StructureDecoderConfig
from src.decoder.structure_tokens import BUDGET_ELEMENTS, PADDING_TOKEN, StructureVocabulary
from src.decoder.writing_state import WritingState

# The budget a step sees: the heavy atoms left of each counted element, of the others, and the hydrogens. The scales
# bring an ordinary molecule's counts near 1.
BUDGET_SIZE = len(BUDGET_ELEMENTS) + 2
HEAVY_ATOM_SCALE = 10.0
HYDROGEN_SCALE = 20.0
# Discrete chemical edit features for analog tokens: 10 heavy-atom deltas + dH + dDBE, each raw (/10) and asinh.
FORMULA_DELTA_FEATURES = 2 * (len(BUDGET_ELEMENTS) + 3)


def _formula_delta_features(
    analog_heavy_atoms: torch.Tensor,
    analog_hydrogens: torch.Tensor,
    target_heavy_atoms: torch.Tensor,
    target_hydrogens: torch.Tensor,
) -> torch.Tensor:
    """Discrete `(dC..dOther, dH, dDBE)` + `asinh` features between target formula and retrieved analogs."""
    dh = target_heavy_atoms[:, None, :].float() - analog_heavy_atoms.float()
    dhyd = target_hydrogens[:, None].float() - analog_hydrogens.float()
    # F, Cl, Br, I occupy indices 5..8 in `BUDGET_ELEMENTS`; N is 1 and P is 4.
    ddbe = dh[..., 0] + 0.5 * (dh[..., 1] + dh[..., 4]) - 0.5 * (dhyd + dh[..., 5:9].sum(dim=-1))
    raw = torch.cat([dh, dhyd[..., None], ddbe[..., None]], dim=-1)
    return torch.cat([raw / HEAVY_ATOM_SCALE, torch.asinh(raw)], dim=-1)



# output. Not the cross-attention blocks, their norms, the memory token or the memory norm.
PRETRAINED_WRITER_PARTS = frozenset({"token", "position", "budget", "decoder", "norm", "out"})
# The neutral losses a peak is flagged for (`neutral_loss_flags`), their monoisotopic masses in Da: the generator's
# five (`src.forward.fragment_channels.NEUTRAL_LOSSES`), ketene and the sugars natural products lose.
NEUTRAL_LOSSES = {
    "water": 18.010565,
    "ammonia": 17.026549,
    "carbon-monoxide": 27.994915,
    "carbon-dioxide": 43.989829,
    "methanol": 32.026215,
    "ketene": 42.010565,
    "pentose": 132.042259,
    "deoxyhexose": 146.057909,
    "hexose": 162.052824,
    "glucuronide": 176.032088,
}
# A loss matches within the project's peak tolerance (`src.spectra.adduct_peak_routing.MATCH_DA`).
NEUTRAL_LOSS_DA = 0.01
# Three flags a loss (the formula's ion less the peak; another peak one loss above; one below) and the mass defect.
NEUTRAL_LOSS_FEATURES = 3 * len(NEUTRAL_LOSSES) + 1


def neutral_loss_features(mzs: torch.Tensor, intensities: torch.Tensor, formula_ion_mzs: torch.Tensor) -> torch.Tensor:
    with torch.autocast(mzs.device.type, enabled=False):
        mzs = mzs.double()
        present = intensities > 0
        others = present[:, :, None] & present[:, None, :]
        others = others & ~torch.eye(mzs.shape[1], dtype=torch.bool, device=mzs.device)[None]
        # gaps[r, i, j]: peak j's m/z less peak i's.
        gaps = mzs[:, None, :] - mzs[:, :, None]
        below_ion = formula_ion_mzs.double()[:, None] - mzs
        flags = []
        for loss in NEUTRAL_LOSSES.values():
            flags.append((below_ion - loss).abs() <= NEUTRAL_LOSS_DA)
            flags.append((((gaps - loss).abs() <= NEUTRAL_LOSS_DA) & others).any(dim=2))
            flags.append((((gaps + loss).abs() <= NEUTRAL_LOSS_DA) & others).any(dim=2))
        defect = mzs - mzs.round()
        features = torch.cat([torch.stack(flags, dim=-1).double(), defect[..., None]], dim=-1)
        return (features * present[..., None]).float()


def pretrained_writer_parameter(name: str) -> bool:
    """Whether the parameter `name` (as `named_parameters` gives it) is one that phase A trained."""
    in_cross_attention = ".multihead_attn." in name or ".norm2." in name
    return name.split(".")[0] in PRETRAINED_WRITER_PARTS and not in_cross_attention


def cortex_parameter(name: str) -> bool:
    return name.startswith("cortex.")


class StructureDecoderNetwork(nn.Module):
    """Scores of every next token of a structure, given what is written and a spectrum."""

    def __init__(self, config: StructureDecoderConfig):
        super().__init__()
        self.config = config
        vocabulary = StructureVocabulary(config.vocabulary)
        size = config.size
        # The reader's width: the writer's unless the sweep's `reader_size` gives it its own.
        reading = config.reader_size or size
        wavelengths = torch.logspace(
            math.log10(config.shortest_wavelength), math.log10(config.longest_wavelength), config.mass_wavelengths
        )
        self.register_buffer("omega", 2 * math.pi / wavelengths)
        self.register_buffer("element_of_token", torch.as_tensor(vocabulary.token_elements, dtype=torch.long))
        # A peak: its m/z and its neutral loss as sines and cosines, its intensity and the intensity's square root.
        self.peak = nn.Linear(4 * config.mass_wavelengths + 2, reading)
        self.precursor = nn.Linear(2 * config.mass_wavelengths, reading)
        self.adduct = nn.Embedding(len(config.adducts), reading)
        # The memory with the peaks off. Normalised (`memory_norm`), a token near zero sits where the norm divides by
        # its epsilon: there an optimiser's step of 4e-4 an element is as large as the token itself and turns the

        # the norm it starts at the size of a normalised token; without it (`g0`, `g1`), at zero.
        self.no_spectrum = nn.Parameter(torch.randn(size) if config.memory_norm else torch.zeros(size))
        # How the spectrum was measured, added to the precursor's token. It starts at zero, so a decoder trained
        # without it is the same network until it has learned something from it.
        self.acquisition = nn.Linear(config.acquisition_features, reading) if config.acquisition_features else None
        if self.acquisition is not None:
            nn.init.zeros_(self.acquisition.weight)
            nn.init.zeros_(self.acquisition.bias)

        # (measured or simulated) and the share of its intensity that is named. Each starts at zero.
        self.peak_condition = self._zero_linear(config.peak_condition_features, reading)
        self.peak_name = self._zero_linear(config.name_features, reading)
        self.named_share = self._zero_linear(1, reading) if config.name_features else None
        self.origin = nn.Embedding(2, reading) if config.reads_origin else None
        if self.origin is not None:
            nn.init.zeros_(self.origin.weight)
        self.fingerprint_head = (
            nn.Sequential(
                nn.Linear(size, config.fingerprint_hidden),
                nn.ReLU(),
                nn.Linear(config.fingerprint_hidden, config.fingerprint_bits),
            )
            if config.fingerprint_bits
            else None
        )

        # The streams beside the peaks: one layer a token, since each token has numbers of its own kind (each tower

        # (`Linear -> LayerNorm -> GELU -> Linear`) for nonlinear composition; when off, bare `nn.Linear` keeps exact
        # weight draw order and checkpoint compatibility.
        def _stream_projection(features: int) -> nn.Module:
            if config.stream_mlp:
                return nn.Sequential(
                    nn.Linear(features, size),
                    nn.LayerNorm(size),
                    nn.GELU(),
                    nn.Linear(size, size),
                )
            return nn.Linear(features, size)

        self.streams = nn.ModuleDict(
            {
                stream.name: nn.ModuleList(_stream_projection(stream.features) for _ in range(stream.tokens))
                for stream in config.streams
            }
        )
        peak_layer = nn.TransformerEncoderLayer(
            reading, config.reader_heads or config.heads, 4 * reading, config.dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(peak_layer, config.peak_layers, enable_nested_tensor=False)
        # The peaks' tokens leave their layers at whatever size training gave them, and a stream's tokens at
        # another; the norm brings every token of the memory to one size.
        self.memory_norm = nn.LayerNorm(size) if config.memory_norm else None
        self.token = nn.Embedding(len(vocabulary), size, padding_idx=PADDING_TOKEN)
        # A sequence is a structure's tokens between the start and the end.
        self.position = nn.Embedding(config.max_tokens + 2, size)
        self.budget = nn.Linear(BUDGET_SIZE, size)
        structure_layer = nn.TransformerDecoderLayer(
            size, config.heads, 4 * size, config.dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(structure_layer, config.structure_layers)
        if config.query_key_norm:
            for layer in self.decoder.layers:
                layer.self_attn = QueryKeyNormAttention(size, config.heads, config.dropout)
        if config.cross_attention_gate:
            if config.bit_stream is not None and config.bit_stream.apart:
                raise ValueError("a stream read apart and a gated cross-attention are not built together")
            for layer in self.decoder.layers:
                layer.multihead_attn = GatedMultiheadAttention(size, config.heads, config.dropout)
        if config.bit_stream is not None and config.bit_stream.apart:
            for layer in self.decoder.layers:
                layer.multihead_attn = StreamApartAttention(
                    size, config.heads, config.dropout, config.bit_stream.tokens
                )
        self.norm = nn.LayerNorm(size)
        self.out = nn.Linear(size, len(vocabulary))

        # so that a decoder without it draws its other weights as before.
        self.bit_embedding = nn.Embedding(config.bit_stream.bits, size) if config.bit_stream else None
        self.bit_probability = nn.Linear(1, size) if config.bit_stream else None

        # its other weights as before. The distance of each peak to the formula's ion, through a layer at zero.
        self.formula_ion = self._zero_linear(2 * config.mass_wavelengths, reading) if config.formula_ion_loss else None
        # A reader of its own width: its tokens brought to the writer's after its layers.
        self.reader_out = nn.Linear(reading, size) if reading != size else None
        # Cross-attention of its own heads; phase B trains it from its start, so the prior's weights are not lost.
        if config.cross_attention_heads is not None:
            if config.cross_attention_gate or (config.bit_stream is not None and config.bit_stream.apart):
                raise ValueError("cross-attention heads of their own are built for the plain cross-attention only")
            for layer in self.decoder.layers:
                layer.multihead_attn = nn.MultiheadAttention(
                    size, config.cross_attention_heads, dropout=config.dropout, batch_first=True
                )
        if reading != size and not config.prior_skips_reader:
            raise ValueError("a reader of its own width needs a prior that skips the reader (`prior_skips_reader`)")

        if config.analog_stream is not None:
            analog = config.analog_stream
            self.analog_morgan = nn.Linear(analog.fingerprint_bits, size) if analog.fingerprint_bits > 0 else None
            self.analog_graph = (
                nn.Sequential(nn.LayerNorm(analog.graph_dim), nn.Linear(analog.graph_dim, size))
                if analog.graph_dim > 0
                else None
            )
            self.analog_mass = nn.Linear(2 * config.mass_wavelengths, size)
            delta_dim = FORMULA_DELTA_FEATURES if analog.formula_deltas else 2 * config.mass_wavelengths + 1
            self.analog_delta = nn.Linear(delta_dim, size)
            self.analog_similarity = nn.Linear(1, size)
            self.analog_rank = nn.Embedding(max(analog.top_k, analog.catalog_top_k), size)
            self.analog_source = nn.Embedding(2, size) if analog.catalog_top_k > 0 else None
            self.analog_mlp = nn.Sequential(nn.SiLU(), nn.Linear(size, size), nn.LayerNorm(size))
        else:
            self.analog_morgan = None
            self.analog_graph = None
            self.analog_mass = None
            self.analog_delta = None
            self.analog_similarity = None
            self.analog_rank = None
            self.analog_source = None
            self.analog_mlp = None

        # and mass defect, through a layer at zero.
        self.neutral_loss = self._zero_linear(NEUTRAL_LOSS_FEATURES, reading) if config.neutral_loss_flags else None
        # The streams' mean token added to the start token, through a layer at zero without a bias: a memory without
        # the streams' tokens (the formula alone, a hidden stream) adds nothing.
        self.start_summary = None
        if config.stream_start_token:
            if not config.streams or config.bit_stream is not None:
                raise ValueError("the start token's summary reads the conditioning streams, the memory's last places")
            self.start_summary = nn.Linear(size, size, bias=False)
            nn.init.zeros_(self.start_summary.weight)

        # weight draw order for every existing decoder.
        self.cortex = BasalCortexModule(config.cortex, size, config.heads) if config.cortex is not None else None

    @staticmethod
    def _zero_linear(features: int, size: int) -> nn.Linear | None:
        """A layer from `features` numbers to a token that adds nothing until trained; None for no numbers."""
        if not features:
            return None
        layer = nn.Linear(features, size)
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        return layer

    def fourier(self, masses: torch.Tensor) -> torch.Tensor:
        """Each mass as a sine and a cosine at every wavelength: two masses 0.003 Da apart look alike, and the
        difference of two masses can be read from the two."""
        angles = masses.float()[..., None] * self.omega
        return torch.cat([angles.sin(), angles.cos()], dim=-1)

    def read(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        hidden: torch.Tensor | None = None,
        streams: Mapping[str, torch.Tensor] | None = None,
        streams_hidden: Mapping[str, torch.Tensor] | None = None,
        acquisition: torch.Tensor | None = None,
        peak_conditions: torch.Tensor | None = None,
        peak_names: torch.Tensor | None = None,
        named_shares: torch.Tensor | None = None,
        origins: torch.Tensor | None = None,
        bit_indices: torch.Tensor | None = None,
        bit_probabilities: torch.Tensor | None = None,
        bits_hidden: torch.Tensor | None = None,
        formula_ion_mzs: torch.Tensor | None = None,
        analog_vectors: torch.Tensor | None = None,
        analog_similarities: torch.Tensor | None = None,
        analog_masses: torch.Tensor | None = None,
        analog_mass_deltas: torch.Tensor | None = None,
        analog_present: torch.Tensor | None = None,
        analog_hidden: torch.Tensor | None = None,
        analog_heavy_atoms: torch.Tensor | None = None,
        analog_hydrogens: torch.Tensor | None = None,
        analog_sources: torch.Tensor | None = None,
        target_heavy_atoms: torch.Tensor | None = None,
        target_hydrogens: torch.Tensor | None = None,
        cortex_steps: int | None = None,
        cortex_exit_threshold: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The memory a decoder attends to, one row a spectrum, and which of its places are padding."""
        memory, memory_padding, peak_count = self._read_raw(
            mzs=mzs,
            intensities=intensities,
            precursor_mzs=precursor_mzs,
            adduct_codes=adduct_codes,
            hidden=hidden,
            streams=streams,
            streams_hidden=streams_hidden,
            acquisition=acquisition,
            peak_conditions=peak_conditions,
            peak_names=peak_names,
            named_shares=named_shares,
            origins=origins,
            formula_ion_mzs=formula_ion_mzs,
            analog_vectors=analog_vectors,
            analog_similarities=analog_similarities,
            analog_masses=analog_masses,
            analog_mass_deltas=analog_mass_deltas,
            analog_present=analog_present,
            analog_hidden=analog_hidden,
            analog_heavy_atoms=analog_heavy_atoms,
            analog_hydrogens=analog_hydrogens,
            analog_sources=analog_sources,
            target_heavy_atoms=target_heavy_atoms,
            target_hydrogens=target_hydrogens,
        )
        if self.cortex is not None:
            trajectory = self.cortex(
                memory,
                memory_padding,
                peak_count,
                target_heavy_atoms=target_heavy_atoms,
                target_hydrogens=target_hydrogens,
                hidden=hidden,
                steps=cortex_steps,
                exit_threshold=cortex_exit_threshold,
                return_trajectory=False,
            )
            memory, memory_padding = trajectory.memories[-1], trajectory.memory_padding
        return self._finalize_memory(memory, memory_padding, hidden, bit_indices, bit_probabilities, bits_hidden)

    def read_with_cortex(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        hidden: torch.Tensor | None = None,
        streams: Mapping[str, torch.Tensor] | None = None,
        streams_hidden: Mapping[str, torch.Tensor] | None = None,
        acquisition: torch.Tensor | None = None,
        peak_conditions: torch.Tensor | None = None,
        peak_names: torch.Tensor | None = None,
        named_shares: torch.Tensor | None = None,
        origins: torch.Tensor | None = None,
        bit_indices: torch.Tensor | None = None,
        bit_probabilities: torch.Tensor | None = None,
        bits_hidden: torch.Tensor | None = None,
        formula_ion_mzs: torch.Tensor | None = None,
        analog_vectors: torch.Tensor | None = None,
        analog_similarities: torch.Tensor | None = None,
        analog_masses: torch.Tensor | None = None,
        analog_mass_deltas: torch.Tensor | None = None,
        analog_present: torch.Tensor | None = None,
        analog_hidden: torch.Tensor | None = None,
        analog_heavy_atoms: torch.Tensor | None = None,
        analog_hydrogens: torch.Tensor | None = None,
        analog_sources: torch.Tensor | None = None,
        target_heavy_atoms: torch.Tensor | None = None,
        target_hydrogens: torch.Tensor | None = None,
        cortex_steps: int | None = None,
        cortex_exit_threshold: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, CortexTrajectory]:
        """Like `read`, also returning the full per-step `CortexTrajectory` (every step finalized with
        `prior_skips_reader`, stream G, and `memory_norm`) for multi-step supervision and depth diagnostics."""
        if self.cortex is None:
            raise ValueError("this decoder has no Basal-Cortex module")
        memory, memory_padding, peak_count = self._read_raw(
            mzs=mzs,
            intensities=intensities,
            precursor_mzs=precursor_mzs,
            adduct_codes=adduct_codes,
            hidden=hidden,
            streams=streams,
            streams_hidden=streams_hidden,
            acquisition=acquisition,
            peak_conditions=peak_conditions,
            peak_names=peak_names,
            named_shares=named_shares,
            origins=origins,
            formula_ion_mzs=formula_ion_mzs,
            analog_vectors=analog_vectors,
            analog_similarities=analog_similarities,
            analog_masses=analog_masses,
            analog_mass_deltas=analog_mass_deltas,
            analog_present=analog_present,
            analog_hidden=analog_hidden,
            analog_heavy_atoms=analog_heavy_atoms,
            analog_hydrogens=analog_hydrogens,
            analog_sources=analog_sources,
            target_heavy_atoms=target_heavy_atoms,
            target_hydrogens=target_hydrogens,
        )
        raw_traj = self.cortex(
            memory,
            memory_padding,
            peak_count,
            target_heavy_atoms=target_heavy_atoms,
            target_hydrogens=target_hydrogens,
            hidden=hidden,
            steps=cortex_steps,
            exit_threshold=cortex_exit_threshold,
            return_trajectory=True,
        )
        finalized_memories: list[torch.Tensor] = []
        final_padding = raw_traj.memory_padding
        for mem_t in raw_traj.memories:
            fin_mem, final_padding = self._finalize_memory(
                mem_t, raw_traj.memory_padding, hidden, bit_indices, bit_probabilities, bits_hidden
            )
            finalized_memories.append(fin_mem)
        trajectory = CortexTrajectory(
            memories=tuple(finalized_memories),
            memory_padding=final_padding,
            exit_logits=raw_traj.exit_logits,
            halting_probs=raw_traj.halting_probs,
            effective_steps=raw_traj.effective_steps,
        )
        return finalized_memories[-1], final_padding, trajectory

    def _read_raw(
        self,
        *,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        hidden: torch.Tensor | None = None,
        streams: Mapping[str, torch.Tensor] | None = None,
        streams_hidden: Mapping[str, torch.Tensor] | None = None,
        acquisition: torch.Tensor | None = None,
        peak_conditions: torch.Tensor | None = None,
        peak_names: torch.Tensor | None = None,
        named_shares: torch.Tensor | None = None,
        origins: torch.Tensor | None = None,
        formula_ion_mzs: torch.Tensor | None = None,
        analog_vectors: torch.Tensor | None = None,
        analog_similarities: torch.Tensor | None = None,
        analog_masses: torch.Tensor | None = None,
        analog_mass_deltas: torch.Tensor | None = None,
        analog_present: torch.Tensor | None = None,
        analog_hidden: torch.Tensor | None = None,
        analog_heavy_atoms: torch.Tensor | None = None,
        analog_hydrogens: torch.Tensor | None = None,
        analog_sources: torch.Tensor | None = None,
        target_heavy_atoms: torch.Tensor | None = None,
        target_hydrogens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        padding = intensities <= 0
        # The sines of a mass times a short wavelength need full precision.
        with torch.autocast(mzs.device.type, enabled=False):
            intensities = intensities.float()
            peak_features = torch.cat(
                [
                    self.fourier(mzs),
                    self.fourier(precursor_mzs[:, None] - mzs),
                    intensities[..., None],
                    intensities.clamp_min(0).sqrt()[..., None],
                ],
                dim=-1,
            )
            precursor_features = self.fourier(precursor_mzs)
            ion_features = None
            if self.formula_ion is not None and formula_ion_mzs is not None:
                ion_features = self.fourier(formula_ion_mzs.double()[:, None] - mzs.double())
            loss_features = None
            if self.neutral_loss is not None:
                if formula_ion_mzs is None:
                    raise ValueError("a decoder that flags neutral losses reads them under the formula's ion")
                loss_features = neutral_loss_features(mzs, intensities, formula_ion_mzs)
        first = self.precursor(precursor_features) + self.adduct(adduct_codes)
        if self.acquisition is not None and acquisition is not None:
            first = first + self.acquisition(acquisition.to(self.acquisition.weight.dtype))
        if self.origin is not None and origins is not None:
            first = first + self.origin(origins).to(first.dtype)
        if self.named_share is not None and named_shares is not None:
            first = first + self.named_share(named_shares[:, None].to(self.named_share.weight.dtype))
        peaks = self.peak(peak_features)
        if self.peak_condition is not None and peak_conditions is not None:
            peaks = peaks + self.peak_condition(peak_conditions.to(self.peak_condition.weight.dtype))
        if self.peak_name is not None and peak_names is not None:
            peaks = peaks + self.peak_name(peak_names.to(self.peak_name.weight.dtype))
        if ion_features is not None:
            peaks = peaks + self.formula_ion(ion_features.to(self.formula_ion.weight.dtype))
        if loss_features is not None:
            peaks = peaks + self.neutral_loss(loss_features.to(self.neutral_loss.weight.dtype))
        if hidden is not None:
            # A reader of its own width has no learned token of its width: the token is replaced after the layers
            # (`prior_skips_reader`), and a zero stands in before them.
            stand_in = self.no_spectrum if self.reader_out is None else first.new_zeros(first.shape[1])
            first = torch.where(hidden[:, None], stand_in.to(first.dtype)[None, :], first)
            padding = padding | hidden[:, None]
        peak_count = peaks.shape[1]
        memory = torch.cat([first[:, None, :], peaks], dim=1)
        memory_padding = torch.cat([torch.zeros_like(padding[:, :1]), padding], dim=1)
        memory = self.encoder(memory, src_key_padding_mask=memory_padding)
        if self.reader_out is not None:
            memory = self.reader_out(memory)
        for stream in self.config.streams:
            layers = self.streams[stream.name]
            if streams is None or stream.name not in streams:
                tokens = memory.new_zeros((memory.shape[0], stream.tokens, memory.shape[2]))
                off = torch.ones((memory.shape[0], stream.tokens), dtype=torch.bool, device=memory.device)
            else:
                first_weight = next(layers[0].parameters())
                numbers = streams[stream.name].to(first_weight.dtype)
                tokens = torch.stack([layer(numbers[:, place]) for place, layer in enumerate(layers)], dim=1)
                off = torch.zeros((memory.shape[0], stream.tokens), dtype=torch.bool, device=memory.device)
                if streams_hidden is not None and stream.name in streams_hidden:
                    off = off | streams_hidden[stream.name][:, None]
            memory = torch.cat([memory, tokens.to(memory.dtype)], dim=1)
            memory_padding = torch.cat([memory_padding, off], dim=1)
        if self.config.analog_stream is not None:
            effective_analog_hidden = analog_hidden
            if hidden is not None:
                effective_analog_hidden = (
                    hidden if effective_analog_hidden is None else (effective_analog_hidden | hidden)
                )
            tokens, off = self.analog_tokens(
                memory.shape[0],
                analog_vectors,
                analog_similarities,
                analog_masses,
                analog_mass_deltas,
                analog_present,
                effective_analog_hidden,
                analog_heavy_atoms,
                analog_hydrogens,
                analog_sources,
                target_heavy_atoms,
                target_hydrogens,
            )
            memory = torch.cat([memory, tokens.to(memory.dtype)], dim=1)
            memory_padding = torch.cat([memory_padding, off], dim=1)
        return memory, memory_padding, peak_count

    def _finalize_memory(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        hidden: torch.Tensor | None,
        bit_indices: torch.Tensor | None,
        bit_probabilities: torch.Tensor | None,
        bits_hidden: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.prior_skips_reader and hidden is not None:
            # A hidden spectrum's memory is the learned token alone, as the prior saw it in phase A.
            memory = memory.clone()
            memory[:, 0] = torch.where(hidden[:, None], self.no_spectrum.to(memory.dtype)[None, :], memory[:, 0])
            memory_padding = memory_padding.clone()
            memory_padding[:, 1:] |= hidden[:, None]
        bit_indices, bit_probabilities = self._stream_places(bit_indices, bit_probabilities, memory.shape[0])
        if bit_indices is not None:

            tokens, off = self.bit_tokens(bit_indices, bit_probabilities, bits_hidden)
            memory = torch.cat([memory, tokens.to(memory.dtype)], dim=1)
            memory_padding = torch.cat([memory_padding, off], dim=1)
        if self.memory_norm is not None:
            memory = self.memory_norm(memory)
        return memory, memory_padding

    def bit_tokens(
        self,
        bit_indices: torch.Tensor,
        bit_probabilities: torch.Tensor | None = None,
        bits_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stream G's tokens (rows, places, size) and which places are padding: a place whose index is -1, and every
        place of a row in `bits_hidden`. A bit's token is its learned vector plus the layer of its probability (1 when
        `bit_probabilities` is None). Raises ValueError for a decoder without the stream or a row wider than it."""
        if self.bit_embedding is None:
            raise ValueError("this decoder has no bit stream (stream G)")
        if bit_indices.shape[1] > self.config.bit_stream.tokens:
            raise ValueError(f"{bit_indices.shape[1]} places of bits; the stream holds {self.config.bit_stream.tokens}")
        off = bit_indices < 0
        if bits_hidden is not None:
            off = off | bits_hidden[:, None]
        if bit_probabilities is None:
            bit_probabilities = torch.ones(bit_indices.shape, device=bit_indices.device)
        probabilities = bit_probabilities[..., None].to(self.bit_probability.weight.dtype)
        tokens = self.bit_embedding(bit_indices.clamp_min(0)) + self.bit_probability(probabilities)
        return tokens, off

    def analog_tokens(
        self,
        rows: int,
        analog_vectors: torch.Tensor | None = None,
        analog_similarities: torch.Tensor | None = None,
        analog_masses: torch.Tensor | None = None,
        analog_mass_deltas: torch.Tensor | None = None,
        analog_present: torch.Tensor | None = None,
        analog_hidden: torch.Tensor | None = None,
        analog_heavy_atoms: torch.Tensor | None = None,
        analog_hydrogens: torch.Tensor | None = None,
        analog_sources: torch.Tensor | None = None,
        target_heavy_atoms: torch.Tensor | None = None,
        target_hydrogens: torch.Tensor | None = None,
        cortex_steps: int | None = None,
        cortex_exit_threshold: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Analog-RAG tokens `(rows, total_tokens, size)` and padding mask `(rows, total_tokens)`."""
        cfg = self.config.analog_stream
        if cfg is None:
            raise ValueError("this decoder has no analog_stream")
        device = self.no_spectrum.device
        total_tokens = cfg.total_tokens
        if (
            analog_vectors is None
            or analog_similarities is None
            or analog_masses is None
            or analog_mass_deltas is None
            or analog_present is None
        ):
            tokens = torch.zeros((rows, total_tokens, self.config.size), device=device, dtype=self.no_spectrum.dtype)
            off = torch.ones((rows, total_tokens), dtype=torch.bool, device=device)
            return tokens, off
        if analog_vectors.shape != (rows, total_tokens, cfg.feature_dim):
            raise ValueError(
                f"expected analog_vectors shape {(rows, total_tokens, cfg.feature_dim)}, "
                f"got {tuple(analog_vectors.shape)}"
            )
        with torch.autocast(device.type, enabled=False):
            mass_features = self.fourier(analog_masses)
            if cfg.formula_deltas:
                if (
                    analog_heavy_atoms is None
                    or analog_hydrogens is None
                    or target_heavy_atoms is None
                    or target_hydrogens is None
                ):
                    raise ValueError("analog_stream with formula_deltas requires analog and target formula counts")
                delta_features = _formula_delta_features(
                    analog_heavy_atoms, analog_hydrogens, target_heavy_atoms, target_hydrogens
                )
            else:
                delta_features = torch.cat(
                    [self.fourier(analog_mass_deltas), torch.asinh(analog_mass_deltas.float() / 20.0)[..., None]],
                    dim=-1,
                )
        dtype = self.analog_mass.weight.dtype
        if cfg.catalog_top_k > 0:
            within_rank = torch.cat(
                [torch.arange(cfg.top_k, device=device), torch.arange(cfg.catalog_top_k, device=device)]
            )[None]
            src_ids = (
                analog_sources.long()
                if analog_sources is not None
                else torch.cat(
                    [
                        torch.zeros(cfg.top_k, dtype=torch.long, device=device),
                        torch.ones(cfg.catalog_top_k, dtype=torch.long, device=device),
                    ]
                )[None].expand(rows, -1)
            )
            source_bias = self.analog_source(src_ids)
        else:
            within_rank = torch.arange(total_tokens, device=device)[None]
            source_bias = 0
        combined = (
            self.analog_mass(mass_features.to(dtype))
            + self.analog_delta(delta_features.to(dtype))
            + self.analog_similarity(analog_similarities[..., None].to(dtype))
            + self.analog_rank(within_rank)
            + source_bias
        )
        offset = 0
        if self.analog_morgan is not None:
            morgan = analog_vectors[..., : cfg.fingerprint_bits].to(dtype)
            combined = combined + self.analog_morgan(morgan)
            offset = cfg.fingerprint_bits
        if self.analog_graph is not None:
            graph = analog_vectors[..., offset : offset + cfg.graph_dim].to(dtype)
            combined = combined + self.analog_graph(graph)
        tokens = self.analog_mlp(combined)
        off = ~analog_present.bool()
        if analog_hidden is not None:
            off = off | analog_hidden[:, None]
        return tokens.masked_fill(off[..., None], 0.0), off

    def _stream_places(
        self, bit_indices: torch.Tensor | None, bit_probabilities: torch.Tensor | None, rows: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Stream G as the memory holds it. A stream read apart always fills its `tokens` places, empty ones padding
        (no stream given: every place empty); otherwise the stream is as given."""
        stream = self.config.bit_stream
        if stream is None or not stream.apart:
            return bit_indices, bit_probabilities
        device = self.no_spectrum.device
        if bit_indices is None:
            return torch.full((rows, stream.tokens), -1, dtype=torch.long, device=device), None
        missing = stream.tokens - bit_indices.shape[1]
        if missing > 0:
            bit_indices = functional.pad(bit_indices, (0, missing), value=-1)
            if bit_probabilities is not None:
                bit_probabilities = functional.pad(bit_probabilities, (0, missing), value=0.0)
        return bit_indices, bit_probabilities

    def bypass_cross_attention(self) -> list[str]:
        bypassed = []
        for name, parameter in self.named_parameters():
            in_block = name.startswith("decoder.") and (".multihead_attn." in name or ".norm2." in name)
            if in_block or name.startswith(("no_spectrum", "memory_norm")):
                parameter.requires_grad_(False)
                bypassed.append(name)
        self.zero_cross_attention_output()
        return bypassed

    def cross_attention_gates(self) -> list[float]:
        """Each writer layer's cross-attention gate, first layer first; empty without gates."""
        return [
            float(layer.multihead_attn.gate)
            for layer in self.decoder.layers
            if isinstance(layer.multihead_attn, GatedMultiheadAttention)
        ]

    def zero_cross_attention_output(self) -> None:
        """Set each cross-attention block's output projection to zero, weights and bias: the block adds nothing until         it learns to."""
        with torch.no_grad():
            for layer in self.decoder.layers:
                layer.multihead_attn.out_proj.weight.zero_()
                layer.multihead_attn.out_proj.bias.zero_()

    def stream_summary(self, memory: torch.Tensor, memory_padding: torch.Tensor) -> torch.Tensor:
        """What the start token gains (`stream_start_token`): the layer at zero of the mean of the conditioning
        streams' tokens that are not padding, the memory's last places as `read` lays them (one row of `memory` a
        reading). A memory without them (`prior_memory`'s one token) or with every stream hidden gains nothing."""
        places = sum(stream.tokens for stream in self.config.streams)
        tail = 0 if self.config.analog_stream is None else self.config.analog_stream.total_tokens
        if self.config.cortex is not None and self.config.cortex.coda_mode == "append":
            tail += self.config.cortex.workspace_tokens
        if memory.shape[1] < 1 + places + tail:
            return memory.new_zeros((memory.shape[0], memory.shape[2]))
        start = memory.shape[1] - tail - places
        end = memory.shape[1] - tail
        shown = (~memory_padding[:, start:end]).to(memory.dtype)[..., None]
        mean = (memory[:, start:end] * shown).sum(dim=1) / shown.sum(dim=1).clamp_min(1)
        return self.start_summary(mean.to(self.start_summary.weight.dtype))

    def fingerprint_scores(self, memory: torch.Tensor) -> torch.Tensor:
        if self.fingerprint_head is None:
            raise ValueError("this decoder has no fingerprint head")
        return self.fingerprint_head(memory[:, 0])

    def prior_memory(
        self,
        count: int,
        bit_indices: torch.Tensor | None = None,
        bit_probabilities: torch.Tensor | None = None,
        bits_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The memory of `count` structures written from their formula alone, without the layers over the peaks: the         one learned token (normalised when the memory is)."""
        memory = self.no_spectrum[None, None, :].expand(count, 1, -1)
        padding = torch.zeros((count, 1), dtype=torch.bool, device=memory.device)
        bit_indices, bit_probabilities = self._stream_places(bit_indices, bit_probabilities, count)
        if bit_indices is not None:
            tokens, off = self.bit_tokens(bit_indices, bit_probabilities, bits_hidden)
            memory = torch.cat([memory.to(tokens.dtype), tokens], dim=1)
            padding = torch.cat([padding, off], dim=1)
        if self.memory_norm is not None:
            memory = self.memory_norm(memory)
        return memory, padding

    def budgets(self, inputs: torch.Tensor, heavy_atoms: torch.Tensor, hydrogens: torch.Tensor) -> torch.Tensor:
        """What each step sees of the formula: the heavy atoms not yet written after its input token, by element, and
        the formula's hydrogens.

        Example: ethanol, `heavy_atoms` 2 carbons and 1 oxygen. After the start nothing is written: 2 and 1 are left.
        After the first `C`: 1 and 1. After `CC`: 0 and 1.
        """
        elements = self.element_of_token[inputs]
        written = torch.zeros(*inputs.shape, heavy_atoms.shape[1], device=inputs.device)
        written.scatter_(2, elements.clamp_min(0)[..., None], (elements >= 0).float()[..., None])
        remaining = heavy_atoms[:, None, :].float() - written.cumsum(dim=1)
        formula_hydrogens = hydrogens[:, None, None].float().expand(-1, inputs.shape[1], 1)
        return torch.cat([remaining / HEAVY_ATOM_SCALE, formula_hydrogens / HYDROGEN_SCALE], dim=-1)

    def write(
        self,
        inputs: torch.Tensor,
        heavy_atoms: torch.Tensor,
        hydrogens: torch.Tensor,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        memory_states: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """The scores of every next token after each token of `inputs` (one row a structure, starting with the start
        token, padded with `PADDING_TOKEN`), each row attending to its row of `memory`.

        `memory_states` (`cross_attention_states` of this `memory`): each layer's cross-attention keys and values of
        the memory, made before. The layers then read them in place of projecting the memory again, and every other
        operation is the one `nn.TransformerDecoder` runs, so the scores are the same bit for bit."""
        length = inputs.shape[1]
        positions = torch.arange(length, device=inputs.device)
        steps = (
            self.token(inputs)
            + self.position(positions)[None]
            + self.budget(self.budgets(inputs, heavy_atoms, hydrogens))
        )
        if self.start_summary is not None:
            summary = self.stream_summary(memory, memory_padding).to(steps.dtype)
            steps = torch.cat([steps[:, :1] + summary[:, None, :], steps[:, 1:]], dim=1)
        later = torch.triu(torch.ones(length, length, dtype=torch.bool, device=inputs.device), diagonal=1)
        if memory_states is None:
            steps = self.decoder(
                steps,
                memory,
                tgt_mask=later,
                tgt_key_padding_mask=inputs == PADDING_TOKEN,
                memory_key_padding_mask=memory_padding,
                tgt_is_causal=True,
            )
        else:
            steps = self._decoded_from_states(steps, later, inputs == PADDING_TOKEN, memory_padding, memory_states)
        return self.out(self.norm(steps))

    def cross_attention_states(self, memory: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        """Each writer layer's cross-attention keys and values of `memory` (rows, places, size), made by the
        operations `nn.MultiheadAttention` runs on it inside the layer (`multi_head_attention_forward` and its packed
        in-projection), so that `write(..., memory_states=)` reads the same numbers. None when a layer is not a plain
        norm-first one with `nn.MultiheadAttention` as its cross-attention (gated, a stream read apart, added keys):
        `write` then projects the memory as before."""
        states = []
        for layer in self.decoder.layers:
            attention = layer.multihead_attn
            plain = (
                type(layer) is nn.TransformerDecoderLayer
                and layer.norm_first
                and type(attention) is nn.MultiheadAttention
                and attention.batch_first
                and attention._qkv_same_embed_dim
                and attention.in_proj_bias is not None
                and attention.bias_k is None
                and not attention.add_zero_attn
            )
            if not plain:
                return None
            states.append(_memory_keys_and_values(attention, memory))
        return states

    def _decoded_from_states(
        self,
        steps: torch.Tensor,
        later: torch.Tensor,
        padding: torch.Tensor,
        memory_padding: torch.Tensor,
        memory_states: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """`nn.TransformerDecoder`'s pass over norm-first layers (its `forward` and each layer's), with each layer's
        cross-attention reading its keys and values from `memory_states`. `later` is the causal mask, which the
        decoder itself would find causal (`_detect_is_causal_mask`), so the hint is given as it would give it."""
        for layer, (keys, values) in zip(self.decoder.layers, memory_states, strict=True):
            steps = steps + layer._sa_block(layer.norm1(steps), later, padding, True)
            attended = _cross_attention_from_states(
                layer.multihead_attn, layer.norm2(steps), keys, values, memory_padding
            )
            steps = steps + layer.dropout2(attended)
            steps = steps + layer._ff_block(layer.norm3(steps))
        if self.decoder.norm is not None:
            steps = self.decoder.norm(steps)
        return steps

    def log_probabilities(
        self,
        sequences: torch.Tensor,
        heavy_atoms: torch.Tensor,
        hydrogens: torch.Tensor,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
    ) -> torch.Tensor:
        """The log-probability of writing each row of `sequences` (the start, a structure's tokens, the end, then
        padding) given its row of `memory`: the sum over its tokens."""
        inputs, targets = sequences[:, :-1], sequences[:, 1:]
        scores = self.write(inputs, heavy_atoms, hydrogens, memory, memory_padding)
        of_targets = scores.float().log_softmax(dim=-1).gather(2, targets[..., None])[..., 0]
        return (of_targets * (targets != PADDING_TOKEN)).sum(dim=1)

    def start_writing(
        self, heavy_atoms: torch.Tensor, hydrogens: torch.Tensor, memory: torch.Tensor, memory_padding: torch.Tensor
    ) -> WritingState:
        """The state before the first token of a beam search for one formula (`heavy_atoms` (1, budget elements),
        `hydrogens` (1,)) read beside each row of `memory` (one row a spectrum): one beam, nothing fed yet, and each
        layer's cross-attention keys and values of the memory, made once. Raises ValueError for a layer the cached
        step can't follow."""
        self._check_steppable()
        cross_keys, cross_values = [], []
        for layer in self.decoder.layers:
            attention = layer.multihead_attn
            if isinstance(attention, StreamApartAttention):
                # The places before the stream for the trained attention, the stream's for its own (a pair each).
                places = attention.stream_places
                before = _memory_states(attention, memory[:, :-places])
                stream = _memory_states(attention.stream_attention, memory[:, -places:])
                cross_keys.append((before[0], stream[0]))
                cross_values.append((before[1], stream[1]))
                continue
            keys, values = _memory_states(attention, memory)
            cross_keys.append(keys)
            cross_values.append(values)
        return WritingState(
            [None] * len(self.decoder.layers),
            [None] * len(self.decoder.layers),
            cross_keys,
            cross_values,
            ~memory_padding[:, None, None, :],
            heavy_atoms.float(),
            hydrogens.float(),
            0,
            None if self.start_summary is None else self.stream_summary(memory, memory_padding),
        )

    def write_step(self, tokens: torch.Tensor, state: WritingState) -> tuple[torch.Tensor, WritingState]:
        """The scores of every next token after each beam's `tokens` (one a beam of `state`), beside each spectrum:
        (beams, spectra, vocabulary), the same as `write` over each beam's whole prefix gives at its last place; and
        the state with the token fed. Raises ValueError in training, where dropout would make the two differ."""
        if self.training:
            raise ValueError("the cached step is for writing: put the network in eval mode")
        beams, spectra = tokens.shape[0], state.spectrum_count
        elements = self.element_of_token[tokens]
        written = torch.zeros_like(state.remaining.expand(beams, -1))
        written.scatter_(1, elements.clamp_min(0)[:, None], (elements >= 0).float()[:, None])
        remaining = state.remaining.expand(beams, -1) - written
        budget = torch.cat(
            [remaining / HEAVY_ATOM_SCALE, state.hydrogens[:, None].expand(beams, 1) / HYDROGEN_SCALE], dim=-1
        )
        position = torch.as_tensor(state.length, device=tokens.device)
        step = self.token(tokens) + self.position(position)[None] + self.budget(budget)
        x = step[:, None, :].expand(beams, spectra, -1)
        if state.length == 0 and state.start is not None:
            x = x + state.start[None, :, :].to(x.dtype)
        self_keys, self_values = [], []
        for index, layer in enumerate(self.decoder.layers):
            attended, keys, values = _self_attention_step(
                layer.self_attn, layer.norm1(x), state.self_keys[index], state.self_values[index]
            )
            self_keys.append(keys)
            self_values.append(values)
            x = x + attended
            x = x + _cross_attention_step(
                layer.multihead_attn,
                layer.norm2(x),
                state.cross_keys[index],
                state.cross_values[index],
                state.memory_open,
            )
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm3(x))))
        if self.decoder.norm is not None:
            x = self.decoder.norm(x)
        following = WritingState(
            self_keys,
            self_values,
            state.cross_keys,
            state.cross_values,
            state.memory_open,
            remaining,
            state.hydrogens,
            state.length + 1,
            state.start,
        )
        return self.out(self.norm(x)), following

    def _check_steppable(self) -> None:
        """Raise ValueError when a writer layer is one the cached step doesn't follow: only `norm_first` layers, with
        `nn.MultiheadAttention` or `QueryKeyNormAttention` as self-attention and `nn.MultiheadAttention` (gated or
        not) as cross-attention, without added keys or values."""
        for number, layer in enumerate(self.decoder.layers):
            if not isinstance(layer, nn.TransformerDecoderLayer) or not layer.norm_first:
                raise ValueError(f"writer layer {number}: the cached step follows norm-first decoder layers only")
            attentions = [layer.multihead_attn]
            if isinstance(layer.multihead_attn, StreamApartAttention):
                attentions.append(layer.multihead_attn.stream_attention)
            if not isinstance(layer.self_attn, QueryKeyNormAttention):
                attentions.append(layer.self_attn)
            for attention in attentions:
                plain = (
                    isinstance(attention, nn.MultiheadAttention)
                    and attention._qkv_same_embed_dim
                    and attention.in_proj_bias is not None
                    and attention.bias_k is None
                    and not attention.add_zero_attn
                )
                if not plain:
                    raise ValueError(
                        f"writer layer {number}: the cached step can't follow its attention "
                        f"{type(attention).__name__}; write with the whole prefix (no state cache)"
                    )


class BeamMemory:

    # Counts of the beam whose rows and keys are kept: the beam's counts repeat about 0.65 of the steps with one, 0.68
    # with two and 0.72 with any number (r4-50, six formulas of two far molecules). Each kept count holds its rows and
    # every layer's keys and values: about 140 MB at 40 partial structures over 3 spectra of 129 places in bfloat16.
    KEPT_COUNTS = 2

    def __init__(self, network: StructureDecoderNetwork, memory: torch.Tensor, memory_padding: torch.Tensor):
        self.network = network
        self.memory = memory
        self.memory_padding = memory_padding
        # Count -> (memory rows, their padding, the layers' keys and values), the latest used last.
        self._by_count: dict[int, tuple[torch.Tensor, torch.Tensor, list | None]] = {}

    def rows(self, count: int) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        """The memory's rows for `count` partial structures, their padding and the layers' keys and values of them
        (None for a network whose layers can't read them, `cross_attention_states`). Call it where the step runs
        (its autocast), as `write` would project the memory there."""
        if count in self._by_count:
            self._by_count[count] = self._by_count.pop(count)
        else:
            memory_rows = self.memory.repeat(count, 1, 1)
            self._by_count[count] = (
                memory_rows,
                self.memory_padding.repeat(count, 1),
                self.network.cross_attention_states(memory_rows),
            )
            while len(self._by_count) > self.KEPT_COUNTS:
                del self._by_count[next(iter(self._by_count))]
        return self._by_count[count]


def _memory_keys_and_values(
    attention: nn.MultiheadAttention, memory: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """An attention's keys and values of `memory` (rows, places, size) as `multi_head_attention_forward` makes and
    shapes them for `scaled_dot_product_attention` (rows x heads, places, head size; a transposed view): the batch-first
    transpose of `nn.MultiheadAttention.forward`, the packed in-projection of a key that is its value
    (`_in_projection_packed`), then the per-head views. The same operations on the same tensor, so the same numbers."""
    key = memory.transpose(1, 0)
    size = attention.embed_dim
    _, weights = attention.in_proj_weight.split([size, size * 2])
    _, biases = attention.in_proj_bias.split([size, size * 2])
    projected = functional.linear(key, weights, biases)
    projected = projected.unflatten(-1, (2, size)).unsqueeze(0).transpose(0, -2).squeeze(-2).contiguous()
    keys, values = projected[0], projected[1]
    rows, heads = memory.shape[0], attention.num_heads
    head_size = size // heads
    keys = keys.view(keys.shape[0], rows * heads, head_size).transpose(0, 1)
    values = values.view(values.shape[0], rows * heads, head_size).transpose(0, 1)
    return keys, values


def _cross_attention_from_states(
    attention: nn.MultiheadAttention,
    x: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    memory_padding: torch.Tensor,
) -> torch.Tensor:
    """`nn.MultiheadAttention.forward(x, memory, memory, key_padding_mask=memory_padding, need_weights=False)` on its
    path for a batch-first cross-attention, with the memory's keys and values given (`static_k`, `static_v` of
    `multi_head_attention_forward`). The memory's place is held by `x`'s first token, whose projection is made and
    left unread: tiny, and the query's projection is made as before."""
    padding = functional._canonical_mask(
        mask=memory_padding,
        mask_name="key_padding_mask",
        other_type=None,
        other_name="attn_mask",
        target_type=x.dtype,
    )
    query = x.transpose(1, 0)
    unread = query[:1]
    attended, _ = functional.multi_head_attention_forward(
        query,
        unread,
        unread,
        attention.embed_dim,
        attention.num_heads,
        attention.in_proj_weight,
        attention.in_proj_bias,
        attention.bias_k,
        attention.bias_v,
        attention.add_zero_attn,
        attention.dropout,
        attention.out_proj.weight,
        attention.out_proj.bias,
        training=attention.training,
        key_padding_mask=padding,
        need_weights=False,
        attn_mask=None,
        static_k=keys,
        static_v=values,
        average_attn_weights=True,
        is_causal=False,
    )
    return attended.transpose(1, 0)


def _heads(projected: torch.Tensor, heads: int) -> torch.Tensor:
    """(..., places, size) as (..., places, heads, head size)."""
    return projected.unflatten(-1, (heads, projected.shape[-1] // heads))


def _self_attention_step(
    attention: nn.Module, x: torch.Tensor, cached_keys: torch.Tensor | None, cached_values: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One new token's self-attention over the tokens before it and itself. `x` (beams, spectra, size) is the new
    token's normalised state; the cached keys and values are (beams, spectra, heads, tokens, head size). Returns the
    attention's output and the keys and values with the new token's."""
    beams, spectra, size = x.shape
    if isinstance(attention, QueryKeyNormAttention):
        projected = attention.in_proj(x).view(beams, spectra, 3, attention.heads, attention.head_size)
        queries, keys, values = projected[:, :, 0], projected[:, :, 1], projected[:, :, 2]
        queries = attention.query_norm(queries).to(values.dtype)
        keys = attention.key_norm(keys).to(values.dtype)
    else:
        queries, keys, values = (
            _heads(part, attention.num_heads)
            for part in functional.linear(x, attention.in_proj_weight, attention.in_proj_bias).chunk(3, dim=-1)
        )
    # (beams, spectra, heads, 1, head size)
    queries, keys, values = queries[..., None, :], keys[..., None, :], values[..., None, :]
    if cached_keys is not None:
        keys = torch.cat([cached_keys, keys], dim=3)
        values = torch.cat([cached_values, values], dim=3)
    attended = functional.scaled_dot_product_attention(queries.flatten(0, 1), keys.flatten(0, 1), values.flatten(0, 1))
    return attention.out_proj(attended.reshape(beams, spectra, size)), keys, values


def _memory_states(attention: nn.MultiheadAttention, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """An attention's keys and values of `memory` (spectra, places, size), as (spectra, heads, places, head size)."""
    size = attention.embed_dim
    weights, biases = attention.in_proj_weight, attention.in_proj_bias
    keys, values = (
        _heads(
            functional.linear(memory, weights[start : start + size], biases[start : start + size]), attention.num_heads
        )
        for start in (size, 2 * size)
    )
    return keys.transpose(1, 2), values.transpose(1, 2)


def _cross_attention_step(
    attention: nn.MultiheadAttention,
    x: torch.Tensor,
    keys: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    values: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    memory_open: torch.Tensor,
) -> torch.Tensor:
    """The new tokens' attention over their spectrum's memory. `x` is (beams, spectra, size); `keys` and `values`
    (spectra, heads, places, head size) are made once by `start_writing`. Every beam's query of one spectrum is read
    against that spectrum's memory alone, without copying the memory for each beam. A stream read apart
    (`StreamApartAttention`) has a pair of each, before the stream and the stream's."""
    if isinstance(attention, StreamApartAttention):
        places = attention.stream_places
        before = _plain_cross_attention_step(attention, x, keys[0], values[0], memory_open[..., :-places])
        stream_open = memory_open[..., -places:]
        closed = ~stream_open.any(dim=-1)  # (spectra, 1, 1)
        safe = stream_open.clone()
        safe[..., 0] |= closed
        stream = _plain_cross_attention_step(attention.stream_attention, x, keys[1], values[1], safe)
        return before + stream * (~closed).reshape(1, -1, 1).to(stream.dtype)
    return _plain_cross_attention_step(attention, x, keys, values, memory_open)


def _plain_cross_attention_step(
    attention: nn.MultiheadAttention,
    x: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    memory_open: torch.Tensor,
) -> torch.Tensor:
    """`_cross_attention_step` of one attention over its keys and values."""
    beams, spectra, size = x.shape
    queries = functional.linear(x, attention.in_proj_weight[:size], attention.in_proj_bias[:size])
    # (spectra, heads, beams, head size)
    queries = _heads(queries, attention.num_heads).permute(1, 2, 0, 3)
    attended = functional.scaled_dot_product_attention(queries, keys, values, attn_mask=memory_open)
    attended = attention.out_proj(attended.permute(2, 0, 1, 3).reshape(beams, spectra, size))
    if isinstance(attention, GatedMultiheadAttention):
        attended = attended * attention.gate.to(attended.dtype)
    return attended
