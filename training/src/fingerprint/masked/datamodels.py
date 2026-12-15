from pydantic import model_validator

from src.common.datamodels import FrozenModel
from src.fingerprint.datamodels import FingerprintNetworkConfig, FingerprintTrainingConfig, SpectrumReader


class MaskedFingerprintConfig(FrozenModel):

    network: FingerprintNetworkConfig
    reader_layers: int = 2
    reader_heads: int = 6
    reader_dropout: float = 0.1

    @model_validator(mode="after")
    def _one_change_from_the_peak_transformer(self) -> "MaskedFingerprintConfig":
        if self.network.reader != SpectrumReader.PEAK_TRANSFORMER:
            raise ValueError("the bit reader attends to the peak transformer's vectors: its network reads with one")
        if self.network.separation_head:
            raise ValueError("the masked network is built without the separation head (spec 0058: one change)")
        if self.network.formula_input:
            raise ValueError("the masked network is built without the formula input (spec 0058: one change)")
        return self

    @property
    def reader_width(self) -> int:
        """The bit reader's width: the peak transformer's, whose vectors it attends to."""
        return self.network.peak_transformer.width


class MaskedTrainingConfig(FrozenModel):

    training: FingerprintTrainingConfig
    # The share of a step's examples that are structures without a spectrum (the structure database's), which read a
    # learned token in the peaks' place.
    structure_only_share: float = 0.3
    # The share of the examples with a spectrum that are shown no bit: `pt-fp`'s own task kept alive. Every other
    # example draws its share of shown bits uniformly in [0, 1), and each of its set bits is shown with that chance.
    plain_share: float = 0.25
    # At most this many bits are shown (the bit reader's tokens); a structure with more set bits than this, drawn to
    # show more, shows the first this many of its draw and the rest count as hidden.
    max_shown: int = 128


class MaskedMeasurement(FrozenModel):
    """The masked network on the tuning structures after some training steps."""

    step: int
    # The loss over the hidden bits since the last measurement: the examples with a spectrum, and the structures
    # without one.
    training_loss: float
    training_loss_structure_only: float | None = None
    # No bit shown: the loss over every bit, and the mean Tanimoto of the probabilities to the true bits over the tuning
    # spectra (`FingerprintTrainer`'s measures; the weights kept are chosen by the Tanimoto).
    tuning_loss: float
    tuning_tanimoto: float
    # Half of each tuning structure's set bits shown (`fixed_halves`, the first half): the loss over the bits not
    # shown, read with the spectrum and with the no-spectrum token. Their difference is what the peaks add.
    tuning_half_loss: float
    tuning_half_loss_without_spectrum: float
