from collections.abc import Sequence

import numpy as np
import torch

from src.chem.formula import FORMULA_ELEMENTS
from src.chem.formula_features import formula_features
from src.chem.fragment_formula import FragmentExplainer
from src.chem.peak_parts import PeakPartNamer
from src.fingerprint.base import BaseFingerprintPredictor
from src.fingerprint.factory import AnyFingerprintNetwork
from src.fingerprint.network import PeakNameTensors
from src.spectra.datamodels import PeakArrays, Spectrum
from src.spectra.peak_arrays import spectrum_peak_arrays


class NetworkFingerprintPredictor(BaseFingerprintPredictor):

    def __init__(
        self, network: AnyFingerprintNetwork, device: torch.device, peak_part_namer: PeakPartNamer | None = None
    ):
        self.network = network.to(device).eval()
        self.device = device
        self.fingerprint_radius = network.config.fingerprint_radius
        self.fingerprint_size = network.config.fingerprint_size
        self.reads_formula = network.config.formula_input
        if network.config.peak_names and peak_part_namer is None:
            peak_part_namer = PeakPartNamer(FragmentExplainer())
        self.peak_part_namer = peak_part_namer

    @property
    def has_separation_head(self) -> bool:
        return self.network.config.separation_head

    def predict(self, spectra: Sequence[Spectrum], formula: np.ndarray | None = None) -> np.ndarray:
        if not spectra:
            return np.zeros((0, self.fingerprint_size))
        with torch.no_grad():
            logits = self.network(*self._inputs(spectra, formula))
        return torch.sigmoid(logits).double().cpu().numpy()

    def separation_logits(self, spectra: Sequence[Spectrum], formula: np.ndarray | None = None) -> np.ndarray:
        if not spectra:
            return np.zeros(self.fingerprint_size)
        with torch.no_grad():
            _, separation = self.network.logits_and_separation(*self._inputs(spectra, formula))
        return separation.double().mean(dim=0).cpu().numpy()

    def bits_and_separation_logits(
        self, spectra: Sequence[Spectrum], formula: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-spectrum `(bits_logits, separation_logits)` arrays of shape `(len(spectra), fingerprint_size)`."""
        if not spectra:
            zeros = np.zeros((0, self.fingerprint_size), dtype=np.float64)
            return zeros, zeros.copy()
        with torch.no_grad():
            bits_logits, separation = self.network.logits_and_separation(*self._inputs(spectra, formula))
        return bits_logits.double().cpu().numpy(), separation.double().cpu().numpy()

    def hidden_bits_and_separation(
        self, spectra: Sequence[Spectrum], formula: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-spectrum `(hidden, bit_probabilities, separation_logits)` from one forward pass."""
        hidden_size = int(self.network.config.hidden_size)
        if not spectra:
            return (
                np.zeros((0, hidden_size), dtype=np.float64),
                np.zeros((0, self.fingerprint_size), dtype=np.float64),
                np.zeros((0, self.fingerprint_size), dtype=np.float64),
            )
        with torch.no_grad():
            hidden, bits_logits, separation = self.network.hidden_bits_and_separation(*self._inputs(spectra, formula))
            bit_probs = torch.sigmoid(bits_logits)
        return (
            hidden.double().cpu().numpy(),
            bit_probs.double().cpu().numpy(),
            separation.double().cpu().numpy(),
        )

    def _inputs(self, spectra: Sequence[Spectrum], formula: np.ndarray | None) -> tuple:
        """The network's inputs for `spectra`, read under `formula` by a network with a formula input."""
        config = self.network.config
        arrays = spectrum_peak_arrays(spectra, config)
        formulas, peak_names = None, None
        if formula is not None and config.formula_input:
            features = formula_features(np.asarray(formula)[None, :])
            formulas = torch.as_tensor(np.repeat(features, len(arrays.mzs), axis=0), device=self.device)
            if config.peak_names:
                peak_names = self._peak_names(arrays, np.asarray(formula))
        return (
            torch.as_tensor(arrays.mzs, device=self.device),
            torch.as_tensor(arrays.intensities, device=self.device),
            torch.as_tensor(arrays.precursor_mzs, device=self.device),
            torch.as_tensor(arrays.adduct_codes, device=self.device),
            formulas,
            None,
            peak_names,
            torch.as_tensor(arrays.conditions, device=self.device) if config.collision_energy else None,
        )

    def _peak_names(self, arrays: PeakArrays, formula: np.ndarray) -> PeakNameTensors:
        spectra, peaks = arrays.mzs.shape
        named = np.zeros((spectra, peaks), dtype=bool)
        parts = np.zeros((spectra, peaks, len(FORMULA_ELEMENTS)), dtype=np.int64)
        ions = np.zeros((spectra, len(FORMULA_ELEMENTS)), dtype=np.int64)
        for row in range(spectra):
            adduct = self.network.config.adducts[int(arrays.adduct_codes[row])]
            named[row], parts[row], ion = self.peak_part_namer.spectrum_parts(arrays.mzs[row], formula, adduct)
            if ion is not None:
                ions[row] = ion
        return PeakNameTensors(
            named=torch.as_tensor(named, device=self.device),
            parts=torch.as_tensor(parts, device=self.device),
            ions=torch.as_tensor(ions, device=self.device),
        )


class EnsembleFingerprintPredictor(BaseFingerprintPredictor):
    """Uniform ensemble of compatible `NetworkFingerprintPredictor` members."""

    def __init__(self, members: Sequence[NetworkFingerprintPredictor]):
        if not members:
            raise ValueError("an ensemble fingerprint predictor needs at least one member")
        primary = members[0]
        primary_adducts = frozenset(primary.network.config.adducts)
        for member in members[1:]:
            if (member.fingerprint_radius, member.fingerprint_size) != (
                primary.fingerprint_radius,
                primary.fingerprint_size,
            ):
                raise ValueError("ensemble fingerprint predictors must share fingerprint radius and size")
            if frozenset(member.network.config.adducts) != primary_adducts:
                raise ValueError("ensemble fingerprint predictors must share the same adduct set")
        self.members = tuple(members)
        self.primary = primary
        self.network = primary.network
        self.device = primary.device
        self.fingerprint_radius = primary.fingerprint_radius
        self.fingerprint_size = primary.fingerprint_size
        self.reads_formula = any(member.reads_formula for member in self.members)

    @property
    def has_separation_head(self) -> bool:
        return all(member.has_separation_head for member in self.members)

    def predict(self, spectra: Sequence[Spectrum], formula: np.ndarray | None = None) -> np.ndarray:
        if not spectra:
            return np.zeros((0, self.fingerprint_size))
        return np.mean([member.predict(spectra, formula) for member in self.members], axis=0)

    def separation_logits(self, spectra: Sequence[Spectrum], formula: np.ndarray | None = None) -> np.ndarray:
        if not spectra:
            return np.zeros(self.fingerprint_size)
        return np.mean([member.separation_logits(spectra, formula) for member in self.members], axis=0)

    def bits_and_separation_logits(
        self, spectra: Sequence[Spectrum], formula: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        if not spectra:
            zeros = np.zeros((0, self.fingerprint_size), dtype=np.float64)
            return zeros, zeros.copy()
        pairs = [member.bits_and_separation_logits(spectra, formula) for member in self.members]
        return np.mean([pair[0] for pair in pairs], axis=0), np.mean([pair[1] for pair in pairs], axis=0)

    def hidden_bits_and_separation(
        self, spectra: Sequence[Spectrum], formula: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single-member dense capture `(hidden, bit_probabilities, separation_logits)`.

        Multi-member ensembles rotate hidden coordinates across members, so hidden capture requires a single member.
        """
        if len(self.members) != 1:
            raise ValueError("dense hidden capture is undefined for multi-member fingerprint ensembles")
        return self.members[0].hidden_bits_and_separation(spectra, formula)
