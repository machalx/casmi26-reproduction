
from collections.abc import Sequence

import numpy as np
import torch

from src.fingerprint.base import BaseMeasurementReader
from src.fingerprint.network import FingerprintNetwork
from src.spectra.datamodels import Spectrum
from src.spectra.peak_arrays import spectrum_peak_arrays


def mean_slot_probabilities(
    network: FingerprintNetwork,
    mzs: torch.Tensor,
    intensities: torch.Tensor,
    precursor_mzs: torch.Tensor,
    adduct_codes: torch.Tensor,
    present: torch.Tensor,
) -> torch.Tensor:
    """Each measurement's mean bit probabilities over its present slots (`BaseMeasurementReader.read_slots`), in
    float32 with no gradient, `network` in evaluation mode."""
    measurements, slots, peaks = mzs.shape
    bits = network.config.fingerprint_size
    flat = present.reshape(-1)
    probabilities = torch.zeros((measurements * slots, bits), dtype=torch.float32, device=mzs.device)
    if bool(flat.any()):
        with torch.no_grad(), torch.autocast(mzs.device.type, enabled=False):
            logits = network(
                mzs.reshape(-1, peaks)[flat].float(),
                intensities.reshape(-1, peaks)[flat].float(),
                precursor_mzs.reshape(-1)[flat].float(),
                adduct_codes.reshape(-1)[flat].long(),
            )
            probabilities[flat] = torch.sigmoid(logits.float())
    counts = present.sum(dim=1).clamp_min(1).to(torch.float32)
    return probabilities.view(measurements, slots, bits).sum(dim=1) / counts[:, None]


class FingerprintMeasurementReader(BaseMeasurementReader):

    def __init__(self, network: FingerprintNetwork, device: torch.device):
        self.network = network.to(device).eval()
        self.device = device
        self.fingerprint_radius = network.config.fingerprint_radius
        self.fingerprint_size = network.config.fingerprint_size

    def read(self, spectra: Sequence[Spectrum]) -> np.ndarray:
        if not spectra:
            return np.zeros(self.fingerprint_size, dtype=np.float32)
        arrays = spectrum_peak_arrays(spectra, self.network.config)
        tensors = [
            torch.as_tensor(array, device=self.device)[None]
            for array in (arrays.mzs, arrays.intensities, arrays.precursor_mzs, arrays.adduct_codes)
        ]
        present = torch.ones((1, len(spectra)), dtype=torch.bool, device=self.device)
        return self.read_slots(*tensors, present)[0].cpu().numpy()

    def read_slots(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        present: torch.Tensor,
    ) -> torch.Tensor:
        self.network.eval()
        return mean_slot_probabilities(self.network, mzs, intensities, precursor_mzs, adduct_codes, present)
