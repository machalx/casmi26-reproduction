
import torch
from pydantic import ConfigDict
from torch import nn
from torch.nn import functional

from src.chem.formula import VALENCE_LESS_TWO
from src.chem.formula_features import CLASSED_ELEMENTS, COUNT_CLASSES, COUNT_SCALE, FORMULA_FEATURES, RINGS_SCALE
from src.common.datamodels import FrozenModel
from src.fingerprint.datamodels import FingerprintNetworkConfig
from src.spectra.acquisition import ENERGY_FEATURES, INSTRUMENT_KINDS
from src.spectra.bag_of_peaks import BagOfPeaksNetwork


class PeakNameTensors(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    named: torch.Tensor
    parts: torch.Tensor
    ions: torch.Tensor


def formula_feature_tensor(counts: torch.Tensor) -> torch.Tensor:
    """`src.chem.formula_features` on tensors: the formula features of formula vectors (..., 12), as float32."""
    counts = counts.float()
    twice_rings = 2.0 + counts @ torch.as_tensor(VALENCE_LESS_TWO, dtype=torch.float32, device=counts.device)
    classes = counts[..., list(CLASSED_ELEMENTS)].round().clamp(0, COUNT_CLASSES - 1).long()
    one_hot = functional.one_hot(classes, COUNT_CLASSES).float().flatten(start_dim=-2)
    return torch.cat([counts / COUNT_SCALE, (twice_rings / 2.0 / RINGS_SCALE)[..., None], one_hot], dim=-1)


class FingerprintHeads:

    def forward(self, *inputs, **named_inputs) -> torch.Tensor:
        """One row of bit logits for each spectrum."""
        return self.output(self.hidden_vector(*inputs, **named_inputs))

    def logits_and_separation(self, *inputs, **named_inputs) -> tuple[torch.Tensor, torch.Tensor]:
        """From one pass, one row of bit logits and one row of separation logits for each spectrum."""
        _, bits_logits, separation = self.hidden_bits_and_separation(*inputs, **named_inputs)
        return bits_logits, separation

    def hidden_bits_and_separation(self, *inputs, **named_inputs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """From one pass, each spectrum's shared hidden vector `h`, bit logits, and separation logits."""
        if not self.config.separation_head:
            raise ValueError("a network without the separation head gives no separation logits")
        hidden = self.hidden_vector(*inputs, **named_inputs)
        return hidden, self.output(hidden), self.separation_output(hidden)

    def _add_separation_head(self) -> None:
        """The separation head, made last of all, so that a network without it is built, seed for seed, as before."""
        if self.config.separation_head:
            self.separation_output = nn.Linear(self.config.hidden_size, self.config.fingerprint_size)


class FormulaInput:

    def _add_formula_layers(self, zero_start: bool = False) -> None:
        """The formula's two layers and the "no formula" vector. `zero_start`: the second layer and the vector start
        at zero, so that the formula adds nothing until training moves them (the peak transformer's, which starts from
        a network without them); the weights are drawn first all the same."""
        hidden_size = self.config.hidden_size
        self.formula_layers = nn.Sequential(
            nn.Linear(FORMULA_FEATURES, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.no_formula_vector = nn.Parameter(torch.randn(hidden_size) * 0.02)
        if zero_start:
            with torch.no_grad():
                self.formula_layers[2].weight.zero_()
                self.formula_layers[2].bias.zero_()
                self.no_formula_vector.zero_()

    def _formula_term(
        self, count: int, formulas: torch.Tensor | None, formula_shown: torch.Tensor | None
    ) -> torch.Tensor | None:
        """What the formula adds to each of `count` spectra's input: the two layers' vector of its formula where it is
        shown, the "no formula" vector where it is not; None for a network without a formula input."""
        if not self.config.formula_input:
            return None
        hidden = self.no_formula_vector.expand(count, -1)
        if formulas is None:
            return hidden
        given = self.formula_layers(formulas.to(self.no_formula_vector.dtype))
        if formula_shown is None:
            return given
        return torch.where(formula_shown[:, None], given, hidden)


class FingerprintNetwork(FingerprintHeads, FormulaInput, BagOfPeaksNetwork):
    """Logits of a fingerprint's bits from a spectrum's peaks, precursor and adduct, and its formula when the network
    reads one."""

    # No part starts at zero: every weight but the separation head's is in the saved weights a training starts from.
    zero_started_parts: tuple[str, ...] = ()

    def __init__(self, config: FingerprintNetworkConfig):
        super().__init__(config)
        self.output = nn.Linear(config.hidden_size, config.fingerprint_size)

        if config.formula_input:
            self._add_formula_layers()
        if config.peak_names:
            self.unnamed_vector = nn.Parameter(torch.randn(config.hidden_size) * 0.02)

        if config.collision_energy:
            self.energy_layer = nn.Linear(ENERGY_FEATURES, config.hidden_size)
        self._add_separation_head()

    def hidden_vector(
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
        """One hidden vector for each spectrum (the inputs of `BagOfPeaksNetwork.read`), which the heads read."""
        added = self._formula_term(len(mzs), formulas, formula_shown)
        if added is not None and self.config.peak_names and formulas is not None and peak_names is not None:
            added = added + self._names_term(intensities, peak_names, formula_shown)
        energy = self._energy_term(conditions)
        if energy is not None:
            added = energy if added is None else added + energy
        return self.read(mzs, intensities, precursor_mzs, adduct_codes, added)

    def _energy_term(self, conditions: torch.Tensor | None) -> torch.Tensor | None:
        """What the collision energy adds to each spectrum's input: the linear layer of the energy part of its
        condition features; None for a network without the collision energy."""
        if not self.config.collision_energy:
            return None
        if conditions is None:
            raise ValueError("a network that reads the collision energy is given each spectrum's condition features")
        energy = conditions[:, len(INSTRUMENT_KINDS) :].to(self.energy_layer.weight.dtype)
        return self.energy_layer(energy)

    def _names_term(
        self, intensities: torch.Tensor, peak_names: PeakNameTensors, formula_shown: torch.Tensor | None = None
    ) -> torch.Tensor:
        """What the names add to each spectrum's input: over its named peaks, the intensity times the two layers'
        vectors of the part and of the loss; over its unnamed peaks, the intensity times the "unnamed" vector. The
        second layer is linear, so it is applied once to the intensity-weighted sum of the first layer's outputs."""
        first, second = self.formula_layers[0], self.formula_layers[2]
        weights = intensities.to(self.unnamed_vector.dtype)
        if formula_shown is not None:
            weights = weights * formula_shown[:, None]
        named = peak_names.named & (weights > 0)
        named_weights = weights * named
        parts = peak_names.parts.float()
        losses = peak_names.ions.float()[:, None, :] - parts
        summed = torch.zeros(len(weights), first.out_features, dtype=weights.dtype, device=weights.device)
        for counts in (parts, losses):
            hidden = functional.relu(first(formula_feature_tensor(counts)))
            summed = summed + torch.einsum("sp,sph->sh", named_weights, hidden)
        unnamed_weight = (weights * ~named).sum(dim=1, keepdim=True)
        return (
            second(summed)
            - second.bias * (1.0 - 2.0 * named_weights.sum(dim=1, keepdim=True))
            + unnamed_weight * self.unnamed_vector
        )
