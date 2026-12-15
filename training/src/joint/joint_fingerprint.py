
from collections.abc import Sequence

import numpy as np
import torch

from src.chem.adduct import adduct_named
from src.fingerprint.base import BaseFingerprintPredictor
from src.joint.frozen_features import adduct_groups
from src.joint.network import GroupTensors, JointEncoderNetwork, SpectraTensors
from src.spectra.datamodels import Spectrum
from src.spectra.peak_arrays import spectrum_peak_arrays


class JointFingerprintPredictor(BaseFingerprintPredictor):
    """Predicts each spectrum's fingerprint bits with the joint encoder's fingerprint head, a group at a time."""

    fingerprint_radius = 2

    def __init__(self, network: JointEncoderNetwork, device: torch.device, group_size: int = 4):
        self.network = network.to(device).eval()
        self.device = device
        self.group_size = group_size
        self.fingerprint_size = network.config.heads.fingerprint_size

    def predict(self, spectra: Sequence[Spectrum], formula: np.ndarray | None = None) -> np.ndarray:
        """One row for each of `spectra` (cleaned, of adducts the reader knows): its group's bit probabilities. The head
        reads no formula: `formula` changes nothing."""
        found = np.zeros((len(spectra), self.fingerprint_size), dtype=np.float32)
        if not spectra:
            return found
        arrays = spectrum_peak_arrays(spectra, self.network.config.towers)
        group_spectra, group_offsets, _ = adduct_groups(
            np.zeros(len(spectra), dtype=np.int64), arrays.adduct_codes, self.group_size
        )
        width = int(np.diff(group_offsets).max())
        slots = np.full((len(group_offsets) - 1, width), -1, dtype=np.int64)
        for group in range(len(group_offsets) - 1):
            own = group_spectra[group_offsets[group] : group_offsets[group + 1]]
            slots[group, : len(own)] = own
        firsts = group_spectra[group_offsets[:-1]]
        masses = np.array(
            [adduct_named(spectra[first].adduct).neutral_mass(float(spectra[first].precursor_mz)) for first in firsts]
        )

        def on(array, dtype):
            return torch.as_tensor(np.asarray(array), dtype=dtype, device=self.device)

        with torch.no_grad():
            reading = self.network.read(
                SpectraTensors(
                    mzs=on(arrays.mzs, torch.float32),
                    intensities=on(arrays.intensities, torch.float32),
                    precursor_mzs=on(arrays.precursor_mzs, torch.float32),
                    adduct_codes=on(arrays.adduct_codes, torch.long),
                    conditions=on(arrays.conditions, torch.float32),
                ),
                GroupTensors(
                    slots=on(slots, torch.long),
                    adducts=on(arrays.adduct_codes[firsts], torch.long),
                    neutral_masses=on(masses, torch.float32),
                    generated=torch.zeros(len(slots), dtype=torch.bool, device=self.device),
                ),
            )
            probabilities = torch.sigmoid(reading.bit_logits).cpu().numpy()
        for group in range(len(group_offsets) - 1):
            found[group_spectra[group_offsets[group] : group_offsets[group + 1]]] = probabilities[group]
        return found
