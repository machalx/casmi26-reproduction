import numpy as np
from pydantic import ConfigDict

from src.common.datamodels import FrozenModel
from src.spectra.datamodels import BagOfPeaksConfig


class SpectrumEncoderConfig(BagOfPeaksConfig):

    embedding_size: int = 256
    # The fingerprint whose Tanimoto similarity the encoder was trained to predict: Morgan, as `StructureFingerprinter`.
    fingerprint_radius: int = 2
    fingerprint_size: int = 2048


class EncoderTrainingConfig(FrozenModel):

    steps: int = 20_000
    # Spectra a step, an even number: half are drawn, and each brings a partner.
    batch_size: int = 1024
    learning_rate: float = 1e-3
    # The share of steps over which the learning rate rises from 0 before it falls.
    warmup_share: float = 0.05
    weight_decay: float = 0.0
    # The chance that a drawn spectrum's partner is a spectrum of the same structure; otherwise it is a spectrum of
    # one of the structure's `neighbours` most similar training structures.
    same_structure_share: float = 0.3
    neighbours: int = 16
    # Pairs are weighted so that each of this many equal ranges of the Tanimoto similarity weighs the same in the loss.
    similarity_ranges: int = 10
    # The weight of the ranking loss beside the squared error (0: none), and its temperature: the smaller, the more
    # only the most similar spectra of the batch count.
    ranking_weight: float = 0.0
    ranking_temperature: float = 0.05
    # The chance that a peak is left out of a spectrum in a training step.
    peak_dropout: float = 0.0
    # The share of the structures set aside, never trained on, to tell when to stop and to compare encoders.
    tuning_share: float = 0.02
    # Steps between two measurements on the tuning structures.
    evaluate_every: int = 1_000
    seed: int = 0


class EncoderMeasurement(FrozenModel):
    """The encoder on the tuning structures after some training steps."""

    step: int
    training_loss: float
    # The same loss over pairs of tuning spectra.
    tuning_loss: float
    # For a tuning spectrum, the mean Tanimoto similarity of its structure to the structures of the ten training
    # spectra nearest to it by embedding; averaged over the tuning spectra measured. What analog search needs.
    tuning_analog_similarity: float


class EmbeddingSpectrumIndexConfig(FrozenModel):

    # Whether a query meets only library spectra of its own adduct, as in the binned index, or every library spectrum:
    # the encoder reads the adduct, so it can place two adducts of one structure side by side.
    same_adduct: bool = False


class LibraryEmbeddings(FrozenModel):
    """Every library spectrum an encoder could read, as vectors of length 1: row i is the spectrum at file position
    `rows[i]`, of adduct `adducts[i]`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    rows: np.ndarray
    adducts: np.ndarray
    embeddings: np.ndarray


class KeptSpectrumPass(FrozenModel):

    name: str
    # The SHA-256 of the weights of the model that made the pass, as its description names it.
    weights_sha256: str
    library: LibraryEmbeddings
