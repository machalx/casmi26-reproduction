
import numpy as np

from src.candidates.datamodels import MassEvidence
from src.candidates.mass_evidence import mass_errors_ppm
from src.candidates.structure_index import StructureIndex


def mass_matched_positions(
    structure_index: StructureIndex, evidence: MassEvidence, search_tolerance_ppm: float, mass_tolerance_ppm: float
) -> list[tuple[int, float]]:
    """The index positions of the structures that match the molecule's mass, each with its signed median precursor
    error in ppm.

    Two steps: structures within `search_tolerance_ppm` of the median neutral mass are checked, and one stays when
    the median over the molecule's spectra of its absolute precursor error is at most `mass_tolerance_ppm`.
    """
    if not evidence.spectra:
        return []
    matched = []
    for position in structure_index.within(evidence.neutral_mass, search_tolerance_ppm):
        errors = mass_errors_ppm(evidence, structure_index.masses[position])
        if np.median(np.abs(errors)) <= mass_tolerance_ppm:
            matched.append((int(position), float(np.median(errors))))
    return matched
