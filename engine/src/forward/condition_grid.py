
from collections.abc import Sequence

import numpy as np

from src.chem.structure_fragments import CHARGE_CARRIER
from src.common.datamodels import FrozenModel
from src.forward.datamodels import SpectrumCondition
from src.spectra.acquisition import condition_features
from src.spectra.datamodels import AcquisitionConditions


class ConditionGrid(FrozenModel):
    """A named grid: its instrument, its adducts and its energy settings (each a tuple of energies in eV; several are
    a stepped setting, which must come last)."""

    name: str
    instrument: str
    adducts: tuple[str, ...]
    settings: tuple[tuple[float, ...], ...]

    @property
    def conditions(self) -> list[SpectrumCondition]:
        """The grid's conditions in order: the adduct first, then the energy setting."""
        return [
            SpectrumCondition(
                adduct=adduct,
                acquisition=AcquisitionConditions(
                    collision_energies_ev=energies, collision_energy_unit_text="eV", instrument_text=self.instrument
                ),
            )
            for adduct in self.adducts
            for energies in self.settings
        ]

    @property
    def single_settings(self) -> list[int]:
        return [place for place, energies in enumerate(self.settings) if len(energies) == 1]

    @property
    def stepped_setting(self) -> int:
        return next(place for place, energies in enumerate(self.settings) if len(energies) > 1)

    def place(self, condition: SpectrumCondition) -> tuple[int, int] | None:
        """The grid's adduct and energy setting a measured spectrum under `condition` is compared with; None for an
        adduct outside the grid (the spectrum gives no vote). One energy in eV reads the nearest single setting, a
        tie to the lower; several energies, another unit or none read the stepped setting."""
        if condition.adduct not in self.adducts:
            return None
        acquisition = condition.acquisition
        unit = (acquisition.collision_energy_unit_text or "").strip().lower()
        values = {
            round(float(value), 6)
            for value in acquisition.collision_energies_ev
            if value is not None and np.isfinite(value) and value >= 0
        }
        setting = self.stepped_setting
        if unit == "ev" and len(values) == 1:
            energy = values.pop()
            setting = min(self.single_settings, key=lambda place: (abs(self.settings[place][0] - energy), place))
        return self.adducts.index(condition.adduct), setting

    def column(self, adduct: int, setting: int) -> int:
        """The place of a condition among `conditions`."""
        return adduct * len(self.settings) + setting


GRIDS = {
    "test-v1": ConditionGrid(
        name="test-v1",
        instrument="timsTOF",
        adducts=("[M+H]+", "[M-H]-"),
        settings=((20.0,), (40.0,), (60.0,), (20.0, 40.0, 60.0)),
    ),
    "test-all-adducts-v1": ConditionGrid(
        name="test-all-adducts-v1",
        instrument="timsTOF",
        adducts=tuple(CHARGE_CARRIER),
        settings=((20.0,), (40.0,), (60.0,), (20.0, 40.0, 60.0)),
    ),
    "test-nondirect-v1": ConditionGrid(
        name="test-nondirect-v1",
        instrument="timsTOF",
        adducts=tuple(adduct for adduct in CHARGE_CARRIER if adduct not in ("[M+H]+", "[M-H]-")),
        settings=((20.0,), (40.0,), (60.0,), (20.0, 40.0, 60.0)),
    ),
}


def condition_row(network_adducts: Sequence[str], condition: SpectrumCondition) -> np.ndarray:
    """The generator's input for `condition`: the adduct as a one-hot over `network_adducts`, then the condition
    features."""
    row = np.zeros(len(network_adducts), dtype=np.float32)
    row[list(network_adducts).index(condition.adduct)] = 1.0
    acquisition = condition.acquisition
    features = condition_features(
        acquisition.collision_energies_ev, acquisition.collision_energy_unit_text, acquisition.instrument_text
    )
    return np.concatenate([row, features])
