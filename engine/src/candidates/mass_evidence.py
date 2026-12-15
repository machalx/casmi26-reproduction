import numpy as np

from src.candidates.datamodels import MassEvidence
from src.chem.adduct import UnknownAdductError, adduct_named, mass_error_ppm
from src.spectra.datamodels import Molecule


def mass_evidence(molecule: Molecule) -> MassEvidence:
    """The neutral mass each of `molecule`'s spectra implies, leaving out (and counting) spectra of unknown adducts.
    The spectra are kept as given, as the measured ones too.

    Example: an `[M+H]+` spectrum at m/z 303.0499 and an `[M-H]-` one at m/z 301.0354 both imply 302.0427 Da.
    """
    spectra, adducts, neutral_masses = [], [], []
    for spectrum in molecule.spectra:
        try:
            adduct = adduct_named(spectrum.adduct)
        except UnknownAdductError:
            continue
        spectra.append(spectrum)
        adducts.append(adduct)
        neutral_masses.append(adduct.neutral_mass(spectrum.precursor_mz))
    return MassEvidence(
        molecule_id=molecule.molecule_id,
        spectra=tuple(spectra),
        adducts=tuple(adducts),
        neutral_masses=tuple(neutral_masses),
        skipped_spectra=len(molecule.spectra) - len(spectra),
        measured_spectra=tuple(spectra),
    )


def fractional_precursor_readings(evidence: MassEvidence) -> MassEvidence:
    """Select fractional precursor readings for the core mass checks, with all-reading fallback."""
    selected = [i for i, spectrum in enumerate(evidence.spectra) if not float(spectrum.precursor_mz).is_integer()]
    if not selected or len(selected) == len(evidence.spectra):
        return evidence
    return evidence.model_copy(
        update={
            "spectra": tuple(evidence.spectra[i] for i in selected),
            "adducts": tuple(evidence.adducts[i] for i in selected),
            "neutral_masses": tuple(evidence.neutral_masses[i] for i in selected),
            "measured_spectra": tuple(evidence.measured_spectra[i] for i in selected)
            if evidence.measured_spectra
            else (),
        }
    )


def mass_errors_ppm_of_many(evidence: MassEvidence, structure_masses: np.ndarray) -> np.ndarray:
    """Each spectrum's precursor error, in ppm, against each of `structure_masses` (rule H2): one row a spectrum, one
    column a structure; `mass_errors_ppm` for many structures at once. No rows without spectra.

    Example: one `[M+H]+` spectrum at m/z 303.0505 against 302.042653 Da gives [[+1.9]]."""
    masses = np.asarray(structure_masses, dtype=np.float64)
    if not evidence.spectra:
        return np.zeros((0, len(masses)))
    return np.stack(
        [
            mass_error_ppm(spectrum.precursor_mz, adduct.precursor_mz(masses))
            for spectrum, adduct in zip(evidence.spectra, evidence.adducts, strict=True)
        ]
    )


def mass_errors_ppm(evidence: MassEvidence, structure_mass: float) -> np.ndarray:
    """Each spectrum's precursor error, in ppm, against the m/z a structure of `structure_mass` Da would have with that
    spectrum's adduct (rule H2).

    Example: a spectrum of `[M+H]+` at m/z 303.0505 against quercetin (302.042653 Da, m/z 303.049929): +1.9 ppm.
    """
    return np.array(
        [
            mass_error_ppm(spectrum.precursor_mz, adduct.precursor_mz(structure_mass))
            for spectrum, adduct in zip(evidence.spectra, evidence.adducts, strict=True)
        ]
    )
