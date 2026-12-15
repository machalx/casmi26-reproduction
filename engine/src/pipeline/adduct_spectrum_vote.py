"""One fixed-budget postprocessing vote on a molecule's complete B list and original physical scan conditions."""

import logging
from collections.abc import Sequence
from hashlib import file_digest
from pathlib import Path

import numpy as np

from src.chem.adduct import STANDARD_IONS, TEST_ADDUCTS
from src.chem.adduct_notation import canonical_adduct
from src.pipeline.datamodels import AdductSpectrumVoteBlock
from src.spectra.adduct_vote import cosine, fixed_orders, root_spectrum
from src.spectra.datamodels import AcquisitionConditions, Molecule, Spectrum
from src.spectra.preprocessing import SpectrumPreprocessor

logger = logging.getLogger(__name__)


def scalar_ev(condition: AcquisitionConditions) -> float | None:
    energies = condition.collision_energies_ev
    if len(energies) != 1 or (condition.collision_energy_unit_text or "").strip().lower() != "ev":
        return None
    ev = energies[0]
    return ev if np.isfinite(ev) and ev >= 0 else None


class AdductSpectrumVote:
    def __init__(self, predict, *, uses_energy):
        self.predict = predict
        self.uses_energy = uses_energy

    @classmethod
    def load(cls, data_dir: Path, config: AdductSpectrumVoteBlock):
        path = data_dir / config.relative_path
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != config.sha256:
                raise ValueError(f"{path}: adduct spectrum checkpoint SHA-256 differs")
            stream.seek(0)
            if config.recipe == "loss":
                from src.forward.adduct_motif_spectrum import AdductMotifSpectrum

                model = AdductMotifSpectrum.load(stream)
                return cls(lambda smi, ion, ev: model.predict(smi, ion, "loss"), uses_energy=False)
            from src.forward.adduct_conditioned_model import AdductConditionedSpectrum

            model = AdductConditionedSpectrum.load(stream)
            if model.arm != config.recipe:
                raise ValueError(f"{path}: expected recipe {config.recipe}, got {model.arm}")
            return cls(model.predict, uses_energy=config.recipe != "nonlinear")

    def rank(self, ranking: list[str], scans: Sequence[Spectrum], *, molecule_id: str | None = None) -> list[str]:
        """Inputs are preprocessed once by B (unit root amplitudes); candidate predictions give linear intensities."""
        if len(ranking) < 2:
            return ranking
        conditions = [canonical_adduct(scan.adduct) for scan in scans]
        if STANDARD_IONS.intersection(conditions):
            return ranking
        views = []
        for ion, scan in zip(conditions, scans, strict=True):
            if ion is None:
                continue
            # The study evaluator consumes linear spectra. Squaring restores that representation exactly as in its
            # kept-pool exporter. The view then removes the precursor region and renormalizes the surviving peaks.
            measured = root_spectrum(scan.mzs, np.square(scan.intensities), precursor=scan.precursor_mz)
            if measured is not None:
                energy = scalar_ev(scan.acquisition) if self.uses_energy else None
                views.append((ion, energy, measured))
        if not views:
            return ranking
        scores = []
        for smi in ranking:
            packets = {}
            matches = []
            for ion, energy, observed in views:
                condition = (ion, energy)
                if condition not in packets:
                    mzs, power = self.predict(smi, ion, energy)
                    packets[condition] = root_spectrum(mzs, power)
                predicted = packets[condition]
                if predicted is not None:
                    matches.append(cosine(observed, predicted))
            scores.append(np.mean(matches) if matches else np.nan)
        _, order = fixed_orders(np.asarray(scores))
        ranked = [ranking[i] for i in order]
        if molecule_id is not None:
            logger.info(
                "Adduct spectrum vote on %s: %d scans, %d candidates, %d moved, leader_changed=%s",
                molecule_id,
                len(views),
                len(ranked),
                sum(a != b for a, b in zip(ranked, ranking, strict=True)),
                ranked[0] != ranking[0],
            )
        return ranked


def additional_adduct_views(
    molecules: Sequence[Molecule], preprocessor: SpectrumPreprocessor
) -> dict[str, list[Spectrum]]:
    """B's mass rules skip noncanonical spellings. Retain recognized aliases solely for the final vote."""
    views = {}
    for molecule in molecules:
        aliases = [
            preprocessor.preprocess(scan)
            for scan in molecule.spectra
            if scan.adduct not in TEST_ADDUCTS and canonical_adduct(scan.adduct) is not None
        ]
        if aliases:
            views[molecule.molecule_id] = aliases
    return views
