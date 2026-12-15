
import torch
from torch import nn

from src.fingerprint.datamodels import FingerprintNetworkConfig
from src.fingerprint.network import FingerprintHeads, FormulaInput, PeakNameTensors
from src.spectra.acquisition import ENERGY_FEATURES, INSTRUMENT_KINDS
from src.spectra.peak_transformer import PeakTransformerNetwork

# The synthetic marker's weight (section 8).
SYNTHETIC_VECTOR = "synthetic_vector"
# The parts that start at zero, so that a network adding them to saved weights reads at step 0 as the saved one: the
# ones, beside the separation head, `initial_weights` may lack (the first part of a weight's name).
ZERO_STARTED_PARTS = (SYNTHETIC_VECTOR, "formula_layers", "no_formula_vector")


class PeakTransformerFingerprintNetwork(FingerprintHeads, FormulaInput, PeakTransformerNetwork):
    """Logits of a fingerprint's bits from a spectrum's peaks read by the peak transformer, its precursor and adduct,
    and its collision energy and its formula when the network reads them."""

    zero_started_parts = ZERO_STARTED_PARTS

    def __init__(self, config: FingerprintNetworkConfig):
        if config.peak_transformer is None:
            raise ValueError("a peak transformer network is built from a config that gives its shape")
        super().__init__(config, config.peak_transformer)
        self.output = nn.Linear(config.hidden_size, config.fingerprint_size)
        if config.collision_energy:
            self.energy_layer = nn.Linear(ENERGY_FEATURES, config.hidden_size)
        self._add_separation_head()
        # Zero at the start: a network that starts from another's weights reads a synthetic spectrum as that one does.
        if config.synthetic_marker:
            self.synthetic_vector = nn.Parameter(torch.zeros(config.hidden_size))
        # Made last of all, so that a network without it is built, seed for seed, as before; zero at the start.
        if config.formula_input:
            self._add_formula_layers(zero_start=True)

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
        synthetic: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One hidden vector for each spectrum, which the heads read; called as `FingerprintNetwork` is."""
        added = self._formula_term(len(mzs), formulas, formula_shown)
        if self.config.collision_energy:
            if conditions is None:
                raise ValueError(
                    "a network that reads the collision energy is given each spectrum's condition features"
                )
            energy = self.energy_layer(conditions[:, len(INSTRUMENT_KINDS) :].to(self.energy_layer.weight.dtype))
            added = energy if added is None else added + energy
        if synthetic is not None:
            if not self.config.synthetic_marker:
                if bool(synthetic.any()):
                    raise ValueError("a network without the synthetic marker reads no spectrum marked synthetic")
            else:
                marked = synthetic.to(self.synthetic_vector.dtype)[:, None] * self.synthetic_vector
                added = marked if added is None else added + marked
        return self.read(mzs, intensities, precursor_mzs, adduct_codes, added)
