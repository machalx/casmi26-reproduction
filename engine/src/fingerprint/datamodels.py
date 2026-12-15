from enum import StrEnum

import numpy as np
from pydantic import ConfigDict, model_validator

from src.chem.adduct import TEST_ADDUCTS
from src.common.datamodels import FrozenModel
from src.spectra.datamodels import BagOfPeaksConfig, PeakTransformerConfig, SpectrumPreprocessingConfig


class SpectrumReader(StrEnum):


    BAG_OF_PEAKS = "bag-of-peaks"
    # DreaMS's embedding (`src.spectra.dreams_network`); frozen in `dreams-probe`.
    DREAMS = "dreams"
    # The peak transformer from scratch (`src.spectra.peak_transformer`), arm `pt-fp`.
    PEAK_TRANSFORMER = "peak-transformer"


class FingerprintNetworkConfig(BagOfPeaksConfig):

    # The fingerprint predicted: Morgan, as `StructureFingerprinter`.
    fingerprint_radius: int = 2
    fingerprint_size: int = 4096

    # turned by two layers into a vector added to the spectrum's input; a learned vector stands for a formula not

    formula_input: bool = False

    # ion lost), through the formula's two layers, weighted by the peak's intensity; an unnamed peak adds a learned
    # vector. Needs `formula_input`.
    peak_names: bool = False

    # features (`src.spectra.acquisition`: eV present, mean, lowest, highest, stepped; NCE present, mean; unknown),
    # through one linear layer added to the spectrum's input, as the joint encoder's reader adds its conditions. The

    collision_energy: bool = False

    # transformer (arm `pt-fp`) reads it with `peak_transformer`'s shape and the same head, and with `formula_input`
    # (arm `pt-fp-formula`) the formula as the bag of peaks does, its second layer started at zero; no peak names.
    # DreaMS's embedding has a config of its own (`EmbeddingFingerprintConfig`).
    reader: SpectrumReader = SpectrumReader.BAG_OF_PEAKS
    peak_transformer: PeakTransformerConfig | None = None

    # separation logit a bit, taught only to put the true structure above its isomers. A candidate's separation score
    # is the sum of these logits over its set bits. Off: the network without it, parameter for parameter.
    separation_head: bool = False

    # spectrum (one the fragment generator made for a structure) and to no measured one, so that the network can keep
    # the two kinds apart. The peak transformer only. Off: the network without it, parameter for parameter.
    synthetic_marker: bool = False

    @model_validator(mode="after")
    def _names_need_the_formula(self) -> "FingerprintNetworkConfig":
        if self.peak_names and not self.formula_input:
            raise ValueError("a network that names its peaks reads the formula they are named under: formula_input")
        return self

    @model_validator(mode="after")
    def _the_reader_is_built_here(self) -> "FingerprintNetworkConfig":
        if self.reader == SpectrumReader.DREAMS:
            raise ValueError("DreaMS's embedding is read by a head of its own: EmbeddingFingerprintConfig")
        if (self.reader == SpectrumReader.PEAK_TRANSFORMER) != (self.peak_transformer is not None):
            raise ValueError("the peak transformer's shape is given exactly when it is the reader")
        if self.reader == SpectrumReader.PEAK_TRANSFORMER and self.peak_names:
            raise ValueError("the peak transformer reads the formula but names no peak (spec 0057, section 2)")
        if self.synthetic_marker and self.reader != SpectrumReader.PEAK_TRANSFORMER:
            raise ValueError("the synthetic marker is built on the peak transformer (spec 0058, section 8)")
        return self


class EmbeddingFingerprintConfig(FrozenModel):

    # The converted DreaMS model whose embedding is read (`DreamsWeightsRepository`).
    reader: str = "dreams-embedding"
    embedding_size: int = 1024
    # How a spectrum is cleaned before its tokens are made, and the adducts read, in the order of the adduct vectors.
    preprocessing: SpectrumPreprocessingConfig = SpectrumPreprocessingConfig()
    adducts: tuple[str, ...] = tuple(TEST_ADDUCTS)
    hidden_size: int = 1024
    hidden_layers: int = 2
    dropout: float = 0.2
    fingerprint_radius: int = 2
    fingerprint_size: int = 4096
    # The energy part of the condition features (as `FingerprintNetworkConfig.collision_energy`).
    collision_energy: bool = True


class FingerprintTrainingConfig(FrozenModel):

    # Training steps, each on `batch_size` structures drawn evenly, one of each structure's spectra drawn evenly.
    steps: int = 20_000
    batch_size: int = 1024
    learning_rate: float = 1e-3
    # The share of steps over which the learning rate rises from 0 before it falls.
    warmup_share: float = 0.05
    weight_decay: float = 0.0
    # The chance that a peak is left out of a spectrum in a training step, so the network can't lean on any one peak.
    peak_dropout: float = 0.0
    # The share of the structures set aside, never trained on, to tell when to stop and to compare networks.
    tuning_share: float = 0.02
    # Steps between two measurements on the tuning structures.
    evaluate_every: int = 1_000
    # The seed of the network's weights and of the draws of its steps.
    seed: int = 0

    # drawn by share 0.02 and seed 0, so a seed twin sets aside the very structures every reading is made on.
    tuning_seed: int = 0

    # weights read a spectrum without one. Read only by a network with `formula_input`.
    formula_hidden_share: float = 0.1

    # this many training structures of its formula with another connectivity key, drawn each step, beside the step's
    # other true structures; the separation loss is added to the bits' loss at this weight.
    separation_rivals: int = 8
    separation_weight: float = 1.0

    # structure's near isomers in the near table `near_isomer_table` (`fingerprint near-isomers`); a structure with
    # fewer than two keeps the draw of before. 0: the draw of `pt-fp-sep`.
    near_rivals: int = 0
    near_isomer_table: str | None = None


    leave_out_tuning_tautomers: bool = False

    # drawn log-uniformly between 1 / (1 + height_jitter) and 1 + height_jitter, before the square root. 0: none.
    height_jitter: float = 0.0

    # rest the step's weights, kept beside the network and saved as a second one. None: none.
    ema_decay: float | None = None

    # generated spectrum and its bits) drawn from the table `synthetic_pairs` (`fingerprint synthetic-pairs`); the
    # rest are drawn as before. 0: none.
    synthetic_share: float = 0.0
    synthetic_pairs: str | None = None

    # true bits and f the share of the rows of its formula that have each bit, from the formula bit shares
    # `formula_bit_shares` (`fingerprint formula-bit-shares`); the weights of a step are normalised to a mean of 1
    # (`src.fingerprint.telling_weights`). 0: the plain loss.
    telling_weight: float = 0.0
    formula_bit_shares: str | None = None

    @model_validator(mode="after")
    def _telling_bits_are_weighted_by_a_table(self) -> "FingerprintTrainingConfig":
        if self.telling_weight < 0 or (self.telling_weight > 0) != (self.formula_bit_shares is not None):
            raise ValueError("a positive telling weight is drawn from formula bit shares, named, and only then")
        return self

    @model_validator(mode="after")
    def _near_rivals_are_some_of_the_rivals(self) -> "FingerprintTrainingConfig":
        if self.near_rivals and (self.near_isomer_table is None or self.near_rivals > self.separation_rivals):
            raise ValueError("near rivals are some of the separation rivals, drawn from a near table")
        if not 0.0 <= self.synthetic_share < 1.0 or (self.synthetic_share > 0) != (self.synthetic_pairs is not None):
            raise ValueError("a share of synthetic pairs, under 1, is drawn from a table of them, named")
        if self.ema_decay is not None and not 0.0 < self.ema_decay < 1.0:
            raise ValueError("the running mean's decay is between 0 and 1")
        return self


class StructureIdentities(FrozenModel):

    formulas: tuple[str | None, ...]
    connectivity_keys: tuple[str | None, ...]


class InitialWeights(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    weights_hash: str | None
    state: dict


class FingerprintSimilarity(StrEnum):

    # The Tanimoto similarity with probabilities for bits: sum(p·f) / (sum(p) + sum(f) - sum(p·f)).
    TANIMOTO = "tanimoto"
    # The cosine of the two vectors.
    COSINE = "cosine"


class TrainingMeasurement(FrozenModel):
    """The network on the tuning structures after some training steps."""

    step: int
    training_loss: float
    # None with nothing set aside (a network trained on everything): not measured. A record written before

    tuning_loss: float | None = None
    # The mean Tanimoto similarity of the predicted probabilities to the true bits, over the tuning spectra; for a
    # network with a formula input, with the true formula given (the weights kept are chosen by it). None when not
    # measured.
    tuning_tanimoto: float | None = None

    tuning_tanimoto_without_formula: float | None = None

    # training steps since the last measurement. On the tuning spectra whose structure has a same-formula training
    # rival (`tuning_rival_spectra` of them): the rival rate by the separation score (the share of those rivals the
    # true structure scores above, a tie a half, averaged over the spectra), the same by the bits head's Tanimoto, and
    # the share of the spectra whose true structure scores above every one of its rivals by the separation score.
    training_separation_loss: float | None = None
    tuning_rival_rate: float | None = None
    tuning_rival_rate_bits: float | None = None
    tuning_rival_first: float | None = None
    tuning_rival_spectra: int | None = None

    # the synthetic examples' over the same steps. None for one without.
    training_synthetic_loss: float | None = None


class TrainingPeakNames(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    rows: np.ndarray
    named: np.ndarray
    parts: np.ndarray
    ions: np.ndarray
