
from collections.abc import Mapping, Sequence

import numpy as np
import torch

from src.common.run_timer import NO_TIMER, RunTimer
from src.forward.base import BaseSpectrumPredictor
from src.forward.condition_grid import ConditionGrid
from src.forward.datamodels import GENERATOR_ADDUCTS, SpectrumCondition
from src.spectra.datamodels import Spectrum
from src.spectra.peak_arrays import spectrum_peak_arrays
from src.spectra.preprocessing import SpectrumPreprocessor
from src.towers.base import BaseStructureScorer
from src.towers.network import TwoTowerNetwork

# Spectra a batch through the spectrum tower.
TOWER_BATCH = 4_096


def grid_conditions(grid: ConditionGrid) -> dict[str, list[SpectrumCondition]]:
    """For each adduct the fragment generator makes, the grid's conditions of it: what a structure's spectra are
    generated under. Example: the grid `test-v1` gives each of `[M+H]+` and `[M-H]-` its four energy settings."""
    return {
        adduct: [condition for condition in grid.conditions if condition.adduct == adduct]
        for adduct in GENERATOR_ADDUCTS
    }


class GeneratedTowerScorer(BaseStructureScorer):
    """Scores a structure by the spectrum tower's cosine between its generated spectra and the measured ones. A
    structure the predictor makes no spectrum for, and every structure of a molecule with no spectrum of the
    predictor's adducts, scores NaN."""

    def __init__(
        self,
        spectrum_predictor: BaseSpectrumPredictor,
        preprocessor: SpectrumPreprocessor,
        network: TwoTowerNetwork,
        conditions: Mapping[str, Sequence[SpectrumCondition]],
        device: torch.device,
        run_timer: RunTimer = NO_TIMER,
    ):
        """`conditions`: for each adduct the predictor generates, the settings a structure's spectra are generated
        under (the grid's of the adduct, `grid_conditions`). `run_timer` is told two parts of its caller's stage:
        `:records` (the generated spectra: the records read, and made where none is kept) and `:tower` (the spectrum
        tower's reading, both sides)."""
        self.spectrum_predictor = spectrum_predictor
        self.preprocessor = preprocessor
        self.network = network.to(device).eval()
        self.conditions = {adduct: tuple(settings) for adduct, settings in conditions.items() if settings}
        self.device = device
        self.run_timer = run_timer

    def chosen_spectra(self, spectra: Sequence[Spectrum]) -> list[Spectrum]:
        """The spectra of the adduct the predictor generates of which there are the most (the first such adduct of
        `conditions` on a tie); none when no spectrum is of one."""
        counts = {adduct: sum(spectrum.adduct == adduct for spectrum in spectra) for adduct in self.conditions}
        if not counts or max(counts.values()) == 0:
            return []
        adduct = max(counts, key=lambda name: counts[name])
        return [spectrum for spectrum in spectra if spectrum.adduct == adduct]

    def vectors(self, spectra: Sequence[Spectrum]) -> np.ndarray:
        """The spectrum tower's unit vector of each spectrum (already cleaned), in float64."""
        with self.run_timer.stage(":tower"):
            return self._vectors(spectra)

    def _vectors(self, spectra: Sequence[Spectrum]) -> np.ndarray:
        found = []
        for start in range(0, len(spectra), TOWER_BATCH):
            arrays = spectrum_peak_arrays(spectra[start : start + TOWER_BATCH], self.network.config)
            with torch.no_grad():
                found.append(
                    self.network.embed_spectra(
                        torch.as_tensor(arrays.mzs, device=self.device),
                        torch.as_tensor(arrays.intensities, device=self.device),
                        torch.as_tensor(arrays.precursor_mzs, device=self.device),
                        torch.as_tensor(arrays.adduct_codes, device=self.device),
                        torch.as_tensor(arrays.conditions, device=self.device),
                    )
                    .double()
                    .cpu()
                    .numpy()
                )
        return np.concatenate(found) if found else np.zeros((0, self.network.config.embedding_size))

    def generated_vectors(self, structures: Sequence[str], adduct: str, precursor_mz: float) -> np.ndarray:
        """Each structure's unit mean vector of its generated spectra of `adduct` at `precursor_mz`; a row of NaN
        for a structure with none."""
        with self.run_timer.stage(":records"):
            rows = self.spectrum_predictor.generated(structures, self.conditions[adduct])
        spectra: list[Spectrum] = []
        owners: list[int] = []
        for position, row in enumerate(rows):
            for setting, generated in enumerate(row):
                if generated is None or not len(generated.mzs):
                    continue
                cleaned = self.preprocessor.preprocess(
                    Spectrum(
                        spectrum_id=f"generated_{position}_{setting}",
                        adduct=adduct,
                        precursor_mz=precursor_mz,
                        mzs=generated.mzs,
                        intensities=generated.shares,
                    )
                )
                if len(cleaned.mzs):
                    spectra.append(cleaned)
                    owners.append(position)
        found = np.full((len(structures), self.network.config.embedding_size), np.nan)
        if not spectra:
            return found
        vectors = self.vectors(spectra)
        owner_array = np.asarray(owners)
        sums = np.zeros((len(structures), vectors.shape[1]))
        np.add.at(sums, owner_array, vectors)
        made = np.bincount(owner_array, minlength=len(structures)) > 0
        norms = np.linalg.norm(sums[made], axis=1, keepdims=True)
        found[made] = sums[made] / np.maximum(norms, 1e-12)
        return found

    def generated_side(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray | None:
        """The structures' generated vectors under the molecule's chosen adduct and precursor m/z (`spectra`, one
        molecule's); None when no spectrum is of an adduct the predictor generates."""
        chosen = self.chosen_spectra(spectra)
        if not chosen:
            return None
        return self.generated_vectors(structures, chosen[0].adduct, float(chosen[0].precursor_mz))

    def measured_side(self, spectra: Sequence[Spectrum]) -> np.ndarray | None:
        """The mean of the chosen spectra's unit vectors (the cosine with it is the mean cosine); None without one."""
        chosen = self.chosen_spectra(spectra)
        return self.vectors(chosen).mean(axis=0) if chosen else None

    @staticmethod
    def cosines(generated: np.ndarray | None, measured: np.ndarray | None, count: int) -> np.ndarray:
        """Each structure's score from its generated vector and the measured side; NaN where either is missing."""
        if generated is None or measured is None:
            return np.full(count, np.nan)
        return np.where(np.isnan(generated).any(axis=1), np.nan, np.nan_to_num(generated) @ measured)

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        if not structures:
            return np.zeros(0)
        return self.cosines(self.generated_side(spectra, structures), self.measured_side(spectra), len(structures))
