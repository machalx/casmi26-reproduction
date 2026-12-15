from collections.abc import Sequence

import numpy as np
import torch

from src.chem.fingerprint import StructureFingerprinter
from src.spectra.datamodels import Spectrum
from src.spectra.peak_arrays import spectrum_peak_arrays
from src.towers.base import BaseStructureScorer
from src.towers.network import TwoTowerNetwork


class TwoTowerScorer(BaseStructureScorer):

    def __init__(self, structure_fingerprinter: StructureFingerprinter, network: TwoTowerNetwork, device: torch.device):
        """`structure_fingerprinter` makes the fingerprints the structure tower reads. Several towers of one
        fingerprint share one, so that a structure's fingerprint is computed once whatever their number."""
        shape = (network.config.fingerprint_radius, network.config.fingerprint_size)
        if (structure_fingerprinter.radius, structure_fingerprinter.size) != shape:
            raise ValueError(
                f"the towers read a fingerprint of radius {shape[0]} and {shape[1]} bits, not of radius "
                f"{structure_fingerprinter.radius} and {structure_fingerprinter.size} bits"
            )
        self.structure_fingerprinter = structure_fingerprinter
        self.network = network.to(device).eval()
        self.device = device

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        if not spectra or not structures:
            return np.zeros(len(structures))
        arrays = spectrum_peak_arrays(spectra, self.network.config)
        with torch.no_grad():
            spectrum_embeddings = self.network.embed_spectra(
                torch.as_tensor(arrays.mzs, device=self.device),
                torch.as_tensor(arrays.intensities, device=self.device),
                torch.as_tensor(arrays.precursor_mzs, device=self.device),
                torch.as_tensor(arrays.adduct_codes, device=self.device),
                torch.as_tensor(arrays.conditions, device=self.device),
            )
            bits = torch.as_tensor(self.structure_fingerprinter.set_bits(structures), device=self.device).long()
            structure_embeddings = self.network.embed_structures(bits)
            return (structure_embeddings @ spectrum_embeddings.T).mean(dim=1).double().cpu().numpy()
