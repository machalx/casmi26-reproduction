
from collections.abc import Sequence

import numpy as np

from src.candidates.datamodels import (
    MassEvidence,
    MassUncertaintyConfig,
    MoleculeMass,
    PrecursorOffsetConfig,
    PrecursorOffsets,
)

# A normal spread from a median absolute deviation.
ROBUST_SPREAD = 1.4826


def mode_masses(evidence: MassEvidence) -> tuple[float | None, float | None, int, int]:
    """The median neutral mass of the molecule's positive spectra and of its negative ones (None for a mode without
    any), and how many spectra each has. A spectrum's mode is its adduct's charge."""
    pairs = list(zip(evidence.neutral_masses, evidence.adducts, strict=True))
    positive = [mass for mass, adduct in pairs if adduct.charge > 0]
    negative = [mass for mass, adduct in pairs if adduct.charge < 0]
    return (
        float(np.median(positive)) if positive else None,
        float(np.median(negative)) if negative else None,
        len(positive),
        len(negative),
    )


class PrecursorOffsetEstimator:
    """Reads a run's offsets from its molecules measured in both modes (`PrecursorOffsetConfig`)."""

    def __init__(self, config: PrecursorOffsetConfig):
        self.config = config

    def offsets(self, evidences: Sequence[MassEvidence]) -> PrecursorOffsets:
        differences = []
        for evidence in evidences:
            positive, negative, _, _ = mode_masses(evidence)
            if positive is not None and negative is not None:
                differences.append((positive - negative) / negative * 1e6)
        if not differences:
            return PrecursorOffsets()
        difference = float(np.median(differences))
        if len(differences) < self.config.minimum_pairs:
            return PrecursorOffsets(pairs=len(differences), difference_ppm=difference)
        organizer = self.config.organizer_positive_ppm - self.config.organizer_negative_ppm
        share = float(np.clip(difference / organizer, 0.0, 1.0)) if organizer > 0 else 0.0
        return PrecursorOffsets(
            positive_ppm=share * self.config.organizer_positive_ppm,
            negative_ppm=share * self.config.organizer_negative_ppm,
            pairs=len(differences),
            difference_ppm=difference,
            share=share,
            difference_spread_ppm=ROBUST_SPREAD * float(np.median(np.abs(np.asarray(differences) - difference))),
        )


def molecule_mass(
    evidence: MassEvidence, offsets: PrecursorOffsets, uncertainty: MassUncertaintyConfig
) -> MoleculeMass | None:
    """The molecule's mass: each mode's median corrected by its offset, the two averaged; None without a spectrum of
    a known adduct."""
    positive, negative, positive_spectra, negative_spectra = mode_masses(evidence)
    corrected, variances = [], []
    if positive is not None:
        corrected.append(positive * (1 - offsets.positive_ppm * 1e-6))
        variances.append(uncertainty.positive_ppm**2)
    if negative is not None:
        corrected.append(negative * (1 - offsets.negative_ppm * 1e-6))
        variances.append(uncertainty.negative_ppm**2)
    if not corrected:
        return None
    return MoleculeMass(
        neutral_mass=float(np.mean(corrected)),
        uncertainty_ppm=float(np.sqrt(np.sum(variances)) / len(variances)),
        positive_spectra=positive_spectra,
        negative_spectra=negative_spectra,
        mode_gap_ppm=abs(corrected[0] - corrected[1]) / corrected[1] * 1e6 if len(corrected) == 2 else None,
        run_spread_ppm=offsets.difference_spread_ppm,
    )
