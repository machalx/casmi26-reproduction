
import numpy as np
import pandas as pd

from src.forward.datamodels import GENERATOR_ADDUCTS
from src.forward.repository.isomer_table_repository import IsomerTableRepository
from src.forward.training_examples import WRONG_KINDS, TrainingSpectra, WrongStructures
from src.spectra.acquisition import condition_matrix
from src.spectra.datamodels import BagOfPeaksConfig
from src.spectra.peak_arrays import training_peak_arrays
from src.spectra.repository.competition_data_repository import (
    COLLISION_ENERGIES,
    ENERGY_UNIT,
    INSTRUMENT,
    SMILES,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)

# A spectrum whose peaks are mostly whole numbers was written at unit resolution.
WHOLE_NUMBER_SHARE = 0.5


def training_spectra(
    repository: CompetitionDataRepository,
    rows: np.ndarray,
    tuning: set[str],
    validation: set[str],
    max_spectra: int | None = None,
    adducts: tuple[str, ...] = GENERATOR_ADDUCTS,
) -> tuple[TrainingSpectra, list[str]]:
    """The generator's training spectra from the file's `rows` (P2's library of its adducts without the tuning
    structures), checked against the `tuning` and `validation` keys, and lines that report what was left out.
    `adducts` are the ones read of `rows`: the generator's two, or others for an arm that trains on them."""
    training = repository.read_training_structures()
    if max_spectra is not None and len(rows) > max_spectra:
        rows = np.sort(np.random.default_rng(0).choice(rows, size=max_spectra, replace=False))
    arrays = training_peak_arrays(
        repository.iter_training_peak_batches(),
        BagOfPeaksConfig(adducts=adducts),
        rows,
    )
    present = arrays.intensities > 0
    whole = (np.abs(arrays.mzs - np.round(arrays.mzs)) < 1e-6) & present
    whole_share = whole.sum(axis=1) / np.maximum(present.sum(axis=1), 1)
    exact = (whole_share <= WHOLE_NUMBER_SHARE) & present.any(axis=1)
    keys = training[STRUCTURE_KEY].to_numpy()[arrays.rows]
    shown = set(keys[exact])
    if shown & tuning or shown & validation:
        raise ValueError("a tuning or validation structure is among the generator's training structures")
    acquisition = repository.read_training_acquisition([COLLISION_ENERGIES, ENERGY_UNIT, INSTRUMENT])
    kept_rows = arrays.rows[exact]
    conditions = condition_matrix(
        acquisition[COLLISION_ENERGIES].to_numpy()[kept_rows],
        acquisition[ENERGY_UNIT].to_numpy()[kept_rows],
        acquisition[INSTRUMENT].to_numpy()[kept_rows],
    )
    structure_keys, codes = np.unique(keys[exact], return_inverse=True)
    smiles_by_key = training.drop_duplicates(STRUCTURE_KEY).set_index(STRUCTURE_KEY)[SMILES]
    adduct_names = np.array(adducts, dtype=object)[arrays.adduct_codes[exact]]
    spectra = TrainingSpectra(
        rows=kept_rows,
        mzs=arrays.mzs[exact],
        intensities=arrays.intensities[exact],
        precursor_mzs=arrays.precursor_mzs[exact],
        adducts=adduct_names,
        conditions=conditions,
        structure_codes=codes,
        structure_smiles=smiles_by_key.loc[structure_keys].to_numpy(),
        structure_keys=structure_keys,
    )
    report = [
        f"{len(arrays.rows)} spectra of {', '.join(adducts)} in P2's library without the {len(tuning)} "
        f"tuning structures; {int((~exact).sum())} with whole-number peaks or none left out; {len(kept_rows)} "
        f"spectra of {len(structure_keys)} structures kept"
        + ("; no tuning or validation structure among them" if tuning or validation else "")
    ]
    return spectra, report


def kept_training_spectra(spectra: TrainingSpectra, kept: np.ndarray) -> TrainingSpectra:
    """The spectra of `spectra` where the mask `kept` holds; the structures keep their positions, so a structure may be
    left without a spectrum (`forward train --leave-out-off-precursor`, review B9)."""
    return spectra.model_copy(
        update={
            "rows": spectra.rows[kept],
            "mzs": spectra.mzs[kept],
            "intensities": spectra.intensities[kept],
            "precursor_mzs": spectra.precursor_mzs[kept],
            "adducts": spectra.adducts[kept],
            "conditions": spectra.conditions[kept],
            "structure_codes": spectra.structure_codes[kept],
        }
    )


def joined_training_spectra(
    first: TrainingSpectra, second: TrainingSpectra, second_offset: int, left_out_keys: set[str]
) -> TrainingSpectra:
    kept = ~np.isin(second.structure_keys[second.structure_codes].astype(str), sorted(left_out_keys))
    keys = np.concatenate(
        [first.structure_keys[first.structure_codes], second.structure_keys[second.structure_codes][kept]]
    )
    smiles = np.concatenate(
        [first.structure_smiles[first.structure_codes], second.structure_smiles[second.structure_codes][kept]]
    )
    structure_keys, first_position, codes = np.unique(keys, return_index=True, return_inverse=True)
    return TrainingSpectra(
        rows=np.concatenate([first.rows, second.rows[kept] + second_offset]),
        mzs=np.concatenate([first.mzs, second.mzs[kept]]),
        intensities=np.concatenate([first.intensities, second.intensities[kept]]),
        precursor_mzs=np.concatenate([first.precursor_mzs, second.precursor_mzs[kept]]),
        adducts=np.concatenate([first.adducts, second.adducts[kept]]),
        conditions=np.concatenate([first.conditions, second.conditions[kept]]),
        structure_codes=codes,
        structure_smiles=smiles[first_position],
        structure_keys=structure_keys,
    )


def wrong_structure_table(data_dir, name: str, spectra: TrainingSpectra) -> WrongStructures:
    """The isomer table `name`, as each training structure's wrong structures by kind (its position in
    `spectra.structure_keys`)."""
    table = IsomerTableRepository(data_dir).load(name)
    position = pd.Series(np.arange(len(spectra.structure_keys)), index=spectra.structure_keys.astype(str))
    codes = table["true_key"].astype(str).map(position)
    kinds = table["kind"].astype(str).map({kind: code for code, kind in enumerate(WRONG_KINDS)})
    kept = codes.notna() & kinds.notna()
    return WrongStructures.from_rows(
        codes[kept].to_numpy(dtype=np.int64),
        kinds[kept].to_numpy(dtype=np.int64),
        table["smiles"][kept].astype(str).to_list(),
        len(spectra.structure_keys),
    )
