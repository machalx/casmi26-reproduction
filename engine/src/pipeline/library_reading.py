"""Steps every retrieval pipeline starts with: the molecules' mass evidence, and the reference spectra it needs."""

import logging
from collections import defaultdict
from collections.abc import Sequence

import pandas as pd

from src.candidates.datamodels import MassEvidence
from src.candidates.energy_library_rerank import EnergyReferenceLibrary
from src.candidates.mass_evidence import mass_evidence
from src.candidates.reference_readings import ReferenceTagger
from src.candidates.spectral_library import SpectralLibrary
from src.candidates.structure_index import StructureIndex
from src.spectra.datamodels import Molecule, Spectrum
from src.spectra.peak_cleaning import PeakCleaner
from src.spectra.preprocessing import SpectrumPreprocessor
from src.spectra.repository.competition_data_repository import SMILES, SOURCE, STRUCTURE_KEY, CompetitionDataRepository

logger = logging.getLogger(__name__)


def prepared_evidences(
    molecules: Sequence[Molecule], spectrum_preprocessor: SpectrumPreprocessor, mass_tolerance_ppm: float
) -> tuple[list[MassEvidence], int, int]:
    evidences = []
    for molecule in molecules:
        evidence = mass_evidence(molecule)
        preprocessed = tuple(spectrum_preprocessor.preprocess(spectrum) for spectrum in evidence.spectra)
        evidences.append(evidence.model_copy(update={"spectra": preprocessed}))
    skipped_spectra = sum(evidence.skipped_spectra for evidence in evidences)
    if skipped_spectra:
        logger.warning("Left out %d spectra of adducts outside the test adducts", skipped_spectra)
    inconsistent = [evidence.molecule_id for evidence in evidences if evidence.mass_spread_ppm > mass_tolerance_ppm]
    if inconsistent:
        logger.warning(
            "Rule H8: %d molecules have a spectrum over %.0f ppm from their median neutral mass, the first %s",
            len(inconsistent),
            mass_tolerance_ppm,
            inconsistent[0],
        )
    return evidences, skipped_spectra, len(inconsistent)


def read_spectral_library(
    competition_data_repository: CompetitionDataRepository,
    spectrum_preprocessor: SpectrumPreprocessor,
    evidences: Sequence[MassEvidence],
    structure_index: StructureIndex,
    library_structures: pd.DataFrame,
    search_tolerance_ppm: float,
    peak_cleaner: PeakCleaner | None = None,
    measured_references: dict[str, Spectrum] | None = None,
    energy_by_query: dict[str, EnergyReferenceLibrary] | None = None,
) -> SpectralLibrary:
    needed_keys = set()
    energy_windows: dict[str, list[EnergyReferenceLibrary]] = defaultdict(list)
    for evidence in evidences:
        if not evidence.spectra:
            continue
        keys = set(structure_index.keys[structure_index.within(evidence.neutral_mass, search_tolerance_ppm)])
        needed_keys.update(keys)
        if energy_by_query and evidence.molecule_id in energy_by_query:
            # One part can contain several mass windows. Keep this molecule's raw references independent of its peers.
            for key in keys:
                energy_windows[key].append(energy_by_query[evidence.molecule_id])
    needed = library_structures[STRUCTURE_KEY].isin(needed_keys).to_numpy()
    rows = library_structures.index.to_numpy()[needed]
    structure_keys = library_structures[STRUCTURE_KEY].to_numpy()[needed]
    sources = library_structures[SOURCE].to_numpy()[needed] if SOURCE in library_structures else [""] * len(rows)
    logger.info("Reading %d reference spectra of %d candidate structures", len(rows), len(needed_keys))

    spectral_library = SpectralLibrary()
    reference_tagger = ReferenceTagger()
    smiles = library_structures[SMILES].to_numpy()[needed] if energy_windows else None
    for i, (structure_key, source, spectrum) in enumerate(
        zip(structure_keys, sources, competition_data_repository.read_training_spectra(rows), strict=True)
    ):
        source = source if isinstance(source, str) else ""
        for energy_library in energy_windows.get(structure_key, ()):
            energy_library.add(smiles[i], source, spectrum)
        if measured_references is not None:
            measured_references[spectrum.spectrum_id] = spectrum
        reference = spectrum_preprocessor.preprocess(spectrum)
        spectral_library.add(
            str(structure_key),
            reference if peak_cleaner is None else peak_cleaner.clean(reference),
            reference_tagger.tag(source, spectrum),
        )
    return spectral_library
