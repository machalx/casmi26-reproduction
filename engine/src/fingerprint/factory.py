
from src.fingerprint.datamodels import FingerprintNetworkConfig, SpectrumReader
from src.fingerprint.network import FingerprintNetwork
from src.fingerprint.peak_transformer_network import PeakTransformerFingerprintNetwork

# Either network: both are called with the same inputs and give one row of logits a spectrum.
AnyFingerprintNetwork = FingerprintNetwork | PeakTransformerFingerprintNetwork


def fingerprint_network(config: FingerprintNetworkConfig) -> AnyFingerprintNetwork:
    """A new network of `config`'s reader, its weights drawn from torch's current seed."""
    if config.reader == SpectrumReader.PEAK_TRANSFORMER:
        return PeakTransformerFingerprintNetwork(config)
    return FingerprintNetwork(config)
