
from collections.abc import Sequence

import numpy as np

from src.chem.adduct import UnknownAdductError, adduct_named
from src.spectra.datamodels import Molecule


class PrecursorNoiser:
    """Draws each mode's error from its residuals, in the order molecules are asked for, from `seed`: times `scale`,
    and for a share `tail_share` of the molecules times `tail_width` instead."""

    def __init__(
        self,
        positive_residuals_ppm: Sequence[float],
        negative_residuals_ppm: Sequence[float],
        seed: int,
        scale: float = 1.0,
        tail_share: float = 0.0,
        tail_width: float = 1.0,
        decimals: int | None = None,
    ):
        self.residuals = {True: np.asarray(positive_residuals_ppm), False: np.asarray(negative_residuals_ppm)}
        self.random = np.random.default_rng(seed)
        self.scale = scale
        self.tail_share = tail_share
        self.tail_width = tail_width
        self.decimals = decimals

    def noised(self, molecule: Molecule, true_mass: float) -> Molecule:
        errors = {mode: float(self.random.choice(values)) for mode, values in sorted(self.residuals.items())}
        # The tail's draw only when there is a tail: the first noiser's draws stay as they were.
        width = self.tail_width if self.tail_share > 0 and self.random.random() < self.tail_share else self.scale
        errors = {mode: error * width for mode, error in errors.items()}
        spectra = []
        for spectrum in molecule.spectra:
            try:
                adduct = adduct_named(spectrum.adduct)
            except UnknownAdductError:
                spectra.append(spectrum)
                continue
            mass = true_mass * (1 + errors[adduct.charge > 0] * 1e-6)
            precursor = adduct.precursor_mz(mass)
            if self.decimals is not None:
                precursor = round(precursor, self.decimals)
            spectra.append(spectrum.model_copy(update={"precursor_mz": precursor}))
        return molecule.model_copy(update={"spectra": tuple(spectra)})
