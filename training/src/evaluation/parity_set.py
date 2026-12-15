
import logging
import random
import resource
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict

from src.candidates.structure_table import EXACT_MASS
from src.chem.adduct import TEST_ADDUCTS
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.mass import exact_mass
from src.common.datamodels import FrozenModel
from src.evaluation.public_references import (
    ACCESSION,
    HELD_OUT_AS,
    INSTRUMENT_KIND,
    LIBRARY,
    readable_spectrum_mask,
)
from src.evaluation.validation_split import structures_keyed_as
from src.spectra.repository.competition_data_repository import (
    ADDUCT,
    COLLISION_ENERGIES,
    ENERGY_UNIT,
    INSTRUMENT,
    INTENSITIES,
    MOLECULE_ID,
    MZS,
    PRECURSOR_MZ,
    SMILES,
    SPECTRUM_ID,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)

# The test file's columns, in its order (the visible `test.parquet`).
TEST_COLUMNS = [
    MOLECULE_ID,
    SPECTRUM_ID,
    MZS,
    INTENSITIES,
    "base_peak_intensity",
    ADDUCT,
    "ionization_mode",
    INSTRUMENT,
    PRECURSOR_MZ,
    "collision_energy_orig",
    COLLISION_ENERGIES,
    ENERGY_UNIT,
]
CONNECTIVITY_KEY = "connectivity_key"
# A spectrum's row in the built file it was read from (`eligible_reference_rows`).
REFERENCE_ROW = "reference_row"
SUBLIBRARY = "sublibrary"
# The instrument a library's kind is written as, in the training file's own words.
INSTRUMENT_NAMES = {"timsTOF": "timsTOF", "Orbitrap": "Orbitrap", "QTOF": "qTof", "ion trap": "Ion Trap"}
# The energy units the training file writes; a built file's "missing" is its "unknown".
ENERGY_UNITS = {"eV", "NCE", "V"}
# A peak is part of a spectrum's identity from this share of its base peak (`spectrum_signature`).
SIGNATURE_MIN_INTENSITY = 0.01
# A copy of a competition spectrum is looked for among the training spectra this near a parity precursor, in Da.
COPY_PRECURSOR_WINDOW = 0.01
logger = logging.getLogger(__name__)
_READ_COLUMNS = [
    STRUCTURE_KEY,
    SMILES,
    ADDUCT,
    PRECURSOR_MZ,
    MZS,
    INTENSITIES,
    INSTRUMENT,
    INSTRUMENT_KIND,
    COLLISION_ENERGIES,
    ENERGY_UNIT,
    LIBRARY,
    HELD_OUT_AS,
    EXACT_MASS,
    ACCESSION,
]


class LibraryDraw(FrozenModel):
    """How many molecules one public library gives. `name` is a library of `PUBLIC_REFERENCE_FILES`; `molecules`
    None takes every eligible structure; `fills_to_total` takes as many as bring the set to the config's
    `total_molecules`, counting the draws before it; `per_sublibrary` caps the structures of one of its libraries
    (GNPS's `gnps:GNPS-ALKYLAMINES-LIBRARY`); structures with a spectrum of a `preferred_adducts` adduct are drawn
    first."""

    name: str
    molecules: int | None = None
    fills_to_total: bool = False
    per_sublibrary: int | None = None
    preferred_adducts: tuple[str, ...] = ()


# Enveda-180's release is the organizer's own instrument; it fills the set to its total, after the smaller libraries.
DEFAULT_DRAWS = (
    LibraryDraw(name="msnlib"),
    LibraryDraw(name="gnps", molecules=120, per_sublibrary=20),
    LibraryDraw(name="mona"),
    LibraryDraw(name="enveda-zenodo", fills_to_total=True, preferred_adducts=("[M+H]+", "[M-H]-")),
)


class ParitySetConfig(FrozenModel):
    seed: int = 20261126
    draws: tuple[LibraryDraw, ...] = DEFAULT_DRAWS
    total_molecules: int = 300
    max_precursor_error_ppm: float = 10.0
    # The visible test's molecules have one to nine spectra.
    max_spectra_per_molecule: int = 9
    tautomer_tolerance_ppm: float = 1.0
    molecule_prefix: str = "open_"


class ParitySet(BaseModel):
    """The molecules in the test file's columns (`spectra`), their true structures (`truth`: molecule id, SMILES,
    connectivity key, library, sublibrary, spectra) and the counts of the build."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    spectra: pd.DataFrame
    truth: pd.DataFrame
    counts: dict


class ParitySetBuilder:

    def __init__(
        self,
        competition_data_repository: CompetitionDataRepository,
        connectivity_keyer: ConnectivityKeyer,
        config: ParitySetConfig,
    ):
        self.competition_data_repository = competition_data_repository
        self.connectivity_keyer = connectivity_keyer
        self.config = config

    def build(self, reference_files: Mapping[str, Path]) -> ParitySet:
        """The parity set drawn from `reference_files` (library name to built file), every draw's library named.
        Raises ValueError when a written spectrum is a copy of a competition spectrum."""
        counts: dict = {"libraries": {}}
        training = self._training_structures()
        logger.info("%d training structures read (peak %.1f GB)", len(training), _peak_gb())
        eligible = {
            draw.name: self._eligible_rows(
                reference_files[draw.name], training, counts["libraries"].setdefault(draw.name, {})
            )
            for draw in self.config.draws
        }
        del training  # the copy check reads the training file itself
        copied = self._copied_structures(eligible, counts)
        claimed: set[str] = set()
        drawn = []
        for number, draw in enumerate(self.config.draws):
            rows = eligible[draw.name]
            rows = rows[~rows[CONNECTIVITY_KEY].isin(copied | claimed)]
            counts["libraries"][draw.name]["eligible structures"] = int(rows[CONNECTIVITY_KEY].nunique())
            wanted = max(0, self.config.total_molecules - len(claimed)) if draw.fills_to_total else draw.molecules
            chosen = self._draw(rows, draw, wanted, random.Random(self.config.seed + number))
            claimed.update(chosen)
            counts["libraries"][draw.name]["drawn"] = len(chosen)
            logger.info("%s: %s (peak %.1f GB)", draw.name, counts["libraries"][draw.name], _peak_gb())
            drawn.append(rows[rows[CONNECTIVITY_KEY].isin(chosen)].assign(draw_library=draw.name))
        rows = pd.concat(drawn, ignore_index=True)
        spectra, truth = self._molecules(rows)
        copies = sum(where is not None for where in competition_copies(spectra, self.competition_data_repository))
        if copies:
            raise ValueError(f"{copies} parity spectra are copies of the competition's spectra; nothing is written")
        counts.update(
            molecules=len(truth),
            spectra=len(spectra),
            molecules_by_library=_counted(truth["library"]),
            spectra_by_adduct=_counted(spectra[ADDUCT]),
            molecules_with_both_modes=int(
                spectra.groupby(MOLECULE_ID)["ionization_mode"].nunique().ge(2).sum() if len(spectra) else 0
            ),
            spectra_per_molecule=_counted(spectra.groupby(MOLECULE_ID).size()),
            competition_copies=copies,
        )
        return ParitySet(spectra=spectra, truth=truth, counts=counts)

    def _training_structures(self) -> pd.DataFrame:
        return training_structure_masses(self.competition_data_repository)

    def _eligible_rows(self, path: Path, training: pd.DataFrame, counts: dict) -> pd.DataFrame:
        return eligible_reference_rows(
            path,
            training,
            self.connectivity_keyer,
            self.config.max_precursor_error_ppm,
            self.config.tautomer_tolerance_ppm,
            counts,
        )

    def _copied_structures(self, eligible: Mapping[str, pd.DataFrame], counts: dict) -> set[str]:
        return copied_structure_keys(eligible, self.competition_data_repository, counts)

    def _draw(self, rows: pd.DataFrame, draw: LibraryDraw, wanted: int | None, generator: random.Random) -> list[str]:
        """The connectivity keys drawn from one library's eligible `rows`: `wanted` of them, or all when None."""
        structures = sorted(rows[CONNECTIVITY_KEY].unique())
        sublibrary = rows.sort_values([CONNECTIVITY_KEY, LIBRARY]).drop_duplicates(CONNECTIVITY_KEY)
        sublibrary_of = dict(zip(sublibrary[CONNECTIVITY_KEY], sublibrary[LIBRARY], strict=True))
        preferred_keys = set(rows.loc[rows[ADDUCT].isin(draw.preferred_adducts), CONNECTIVITY_KEY])
        preferred = [key for key in structures if key in preferred_keys]
        others = [key for key in structures if key not in preferred_keys]
        generator.shuffle(preferred)
        generator.shuffle(others)
        wanted = len(structures) if wanted is None else wanted
        chosen: list[str] = []
        per_sublibrary: Counter[str] = Counter()
        for key in preferred + others:
            if len(chosen) == wanted:
                break
            if draw.per_sublibrary is not None and per_sublibrary[sublibrary_of[key]] >= draw.per_sublibrary:
                continue
            chosen.append(key)
            per_sublibrary[sublibrary_of[key]] += 1
        return chosen

    def _molecules(self, rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The drawn structures as molecules: ids in a seeded order, at most `max_spectra_per_molecule` spectra
        each (the draw's preferred adducts first), in the test file's columns; and their truth."""
        keys = sorted(rows[CONNECTIVITY_KEY].unique())
        random.Random(self.config.seed).shuffle(keys)
        width = max(4, len(str(len(keys))))
        molecule_of = {key: f"{self.config.molecule_prefix}{number:0{width}d}" for number, key in enumerate(keys, 1)}
        preferred = {draw.name: set(draw.preferred_adducts) for draw in self.config.draws}
        rows = rows.assign(
            **{
                MOLECULE_ID: rows[CONNECTIVITY_KEY].map(molecule_of),
                "_preferred": [
                    adduct not in preferred[library]
                    for adduct, library in zip(rows[ADDUCT], rows["draw_library"], strict=True)
                ],
            }
        )
        rows = rows.sort_values([MOLECULE_ID, "_preferred", ADDUCT, PRECURSOR_MZ, ACCESSION], kind="stable")
        rows = rows.groupby(MOLECULE_ID, sort=False).head(self.config.max_spectra_per_molecule).reset_index(drop=True)
        rows[SPECTRUM_ID] = rows[MOLECULE_ID] + "_s" + (rows.groupby(MOLECULE_ID).cumcount() + 1).astype(str)
        spectra = pd.DataFrame(
            {
                MOLECULE_ID: rows[MOLECULE_ID],
                SPECTRUM_ID: rows[SPECTRUM_ID],
                MZS: [np.asarray(values, dtype=np.float64) for values in rows[MZS]],
                INTENSITIES: [np.asarray(values, dtype=np.float64) for values in rows[INTENSITIES]],
                "base_peak_intensity": np.full(len(rows), np.nan),
                ADDUCT: rows[ADDUCT],
                "ionization_mode": [
                    "positive" if TEST_ADDUCTS[adduct].charge > 0 else "negative" for adduct in rows[ADDUCT]
                ],
                INSTRUMENT: [
                    INSTRUMENT_NAMES.get(kind, raw)
                    for kind, raw in zip(rows[INSTRUMENT_KIND], rows[INSTRUMENT], strict=True)
                ],
                PRECURSOR_MZ: rows[PRECURSOR_MZ].astype(float),
                "collision_energy_orig": [
                    energy_text(energies, TEST_ADDUCTS[adduct].charge)
                    for energies, adduct in zip(rows[COLLISION_ENERGIES], rows[ADDUCT], strict=True)
                ],
                COLLISION_ENERGIES: [
                    [float(value) for value in energies] if energies is not None and len(energies) else None
                    for energies in rows[COLLISION_ENERGIES]
                ],
                ENERGY_UNIT: [unit if unit in ENERGY_UNITS else "unknown" for unit in rows[ENERGY_UNIT]],
            }
        )[TEST_COLUMNS]
        first = rows.drop_duplicates(MOLECULE_ID)
        truth = pd.DataFrame(
            {
                MOLECULE_ID: first[MOLECULE_ID],
                "smiles": first[SMILES],
                CONNECTIVITY_KEY: first[CONNECTIVITY_KEY],
                "library": first["draw_library"],
                SUBLIBRARY: first[LIBRARY],
                "spectra": first[MOLECULE_ID].map(rows.groupby(MOLECULE_ID).size()),
            }
        ).sort_values(MOLECULE_ID, kind="stable")
        return spectra.reset_index(drop=True), truth.reset_index(drop=True)


# The eligibility of a public library's spectrum for a molecule the training file lacks, shared by the parity set and



def training_structure_masses(competition_data_repository: CompetitionDataRepository) -> pd.DataFrame:
    """The training file's distinct structures (key, SMILES) with their exact masses (NaN where RDKit reads no
    structure), for the tautomer check of `eligible_reference_rows`."""
    structures = competition_data_repository.read_training_structures()[[STRUCTURE_KEY, SMILES]]
    structures = structures.drop_duplicates(STRUCTURE_KEY).reset_index(drop=True)
    structures[EXACT_MASS] = [exact_mass(smiles) for smiles in structures[SMILES]]
    return structures


def eligible_reference_rows(
    path: Path,
    training: pd.DataFrame,
    connectivity_keyer: ConnectivityKeyer,
    max_precursor_error_ppm: float,
    tautomer_tolerance_ppm: float,
    counts: dict,
) -> pd.DataFrame:
    rows = pq.read_table(path, columns=_READ_COLUMNS).to_pandas()
    rows[REFERENCE_ROW] = np.arange(len(rows), dtype=np.int64)
    counts["spectra"] = len(rows)
    keep = (
        readable_spectrum_mask(path)
        & rows[HELD_OUT_AS].isna().to_numpy()
        & rows[ADDUCT].isin(list(TEST_ADDUCTS)).to_numpy()
    )
    counts["left out: unreadable or held out"] = int((~keep).sum())
    rows = rows[keep]
    theoretical = np.array(
        [TEST_ADDUCTS[adduct].precursor_mz(mass) for adduct, mass in zip(rows[ADDUCT], rows[EXACT_MASS], strict=True)]
    )
    error_ppm = np.abs(rows[PRECURSOR_MZ].to_numpy() - theoretical) / theoretical * 1e6
    precise = error_ppm <= max_precursor_error_ppm
    counts["left out: precursor error"] = int((~precise).sum())
    rows = rows[precise]
    in_training = rows[STRUCTURE_KEY].isin(set(training[STRUCTURE_KEY])).to_numpy()
    counts["left out: training structure"] = int(in_training.sum())
    rows = rows[~in_training].reset_index(drop=True)
    rows[CONNECTIVITY_KEY] = [connectivity_keyer.key(smiles) for smiles in rows[SMILES]]
    rows = rows.dropna(subset=[CONNECTIVITY_KEY])
    structures = rows.drop_duplicates(CONNECTIVITY_KEY)
    tautomer_keys = structures_keyed_as(
        connectivity_keyer,
        training.dropna(subset=[EXACT_MASS]),
        set(structures[CONNECTIVITY_KEY]),
        structures[EXACT_MASS].tolist(),
        tautomer_tolerance_ppm,
    )
    training_tautomers = {
        connectivity_keyer.key(smiles) for smiles in training.loc[training[STRUCTURE_KEY].isin(tautomer_keys), SMILES]
    }
    tautomer = rows[CONNECTIVITY_KEY].isin(training_tautomers).to_numpy()
    counts["left out: tautomer of a training structure"] = int(tautomer.sum())
    rows = rows[~tautomer].reset_index(drop=True)
    counts["eligible structures"] = int(rows[CONNECTIVITY_KEY].nunique())
    return rows


def copied_structure_keys(
    eligible: Mapping[str, pd.DataFrame], competition_data_repository: CompetitionDataRepository, counts: dict
) -> set[str]:
    """The connectivity keys of the eligible structures (`eligible`, library name to its `eligible_reference_rows`)
    with a spectrum that copies a competition spectrum (`competition_copies`); `counts["libraries"]` gains each
    library's count of their spectra, and `counts["copy examples"]` a few (the structure, and where its copy is)."""
    rows = pd.concat(eligible.values(), keys=list(eligible), names=["library_name", None]).reset_index(level=0)
    rows = rows.reset_index(drop=True)
    copies = competition_copies(rows, competition_data_repository)
    copy = np.array([where is not None for where in copies], dtype=bool)
    copied = set(rows.loc[copy, CONNECTIVITY_KEY])
    for name in eligible:
        in_library = (rows["library_name"] == name).to_numpy()
        counts["libraries"][name]["left out: copies a competition spectrum"] = int(
            rows.loc[in_library, CONNECTIVITY_KEY].isin(copied).sum()
        )
    counts["copy examples"] = [
        {
            "library": rows["library_name"].iloc[position],
            "smiles": rows[SMILES].iloc[position],
            "copy of": copies[position],
        }
        for position in np.flatnonzero(copy)[:10]
    ]
    logger.info("%d eligible structures have a spectrum that copies a competition spectrum", len(copied))
    return copied


def energy_text(energies: Iterable[float] | None, charge: int) -> str | None:
    """A spectrum's energies as the test file writes them: "20,40,60" in positive mode, "-60" in negative; None when
    none is given."""
    if energies is None or len(energies) == 0:
        return None
    sign = "-" if charge < 0 else ""
    return ",".join(f"{sign}{float(value):g}" for value in energies)


def spectrum_signature(adduct: str, mzs: np.ndarray, intensities: np.ndarray) -> tuple:
    """A spectrum's identity across files: its adduct and the m/z, to 0.01 Da, of every peak of at least
    `SIGNATURE_MIN_INTENSITY` of its base peak. The same measurement copied into two files has one signature."""
    mzs, intensities = np.asarray(mzs, dtype=np.float64), np.asarray(intensities, dtype=np.float64)
    if not len(intensities) or intensities.max() <= 0:
        return (adduct,)
    strong = intensities >= SIGNATURE_MIN_INTENSITY * intensities.max()
    return (adduct, *np.round(np.sort(mzs[strong]), 2).tolist())


def competition_copies(
    spectra: pd.DataFrame, competition_data_repository: CompetitionDataRepository
) -> list[str | None]:
    """For each of `spectra` (the test file's columns), where the competition's files hold a copy of it ("test
    <spectrum id>", "train <row>"), or None. A copy has the same `spectrum_signature` and a precursor within
    `COPY_PRECURSOR_WINDOW` Da: it is the same measurement of the same ion, whatever structure it is labelled with.
    Of the training file only the spectra of one of their adducts near one of their precursors are read."""
    if not len(spectra):
        return []
    signatures = [
        spectrum_signature(adduct, mzs, intensities)
        for adduct, mzs, intensities in zip(spectra[ADDUCT], spectra[MZS], spectra[INTENSITIES], strict=True)
    ]
    precursors = spectra[PRECURSOR_MZ].to_numpy(dtype=np.float64)
    wanted = set(signatures)
    found: dict[tuple, list[tuple[float, str]]] = defaultdict(list)
    for molecule in competition_data_repository.read_test_molecules():
        for spectrum in molecule.spectra:
            signature = spectrum_signature(spectrum.adduct, spectrum.mzs, spectrum.intensities)
            if signature in wanted:
                found[signature].append((spectrum.precursor_mz, f"test {spectrum.spectrum_id}"))
    ordered = np.sort(precursors)
    training_precursors = competition_data_repository.read_training_precursors()
    positions = np.searchsorted(ordered, training_precursors)
    distance = np.minimum(
        np.abs(ordered[np.clip(positions, 0, len(ordered) - 1)] - training_precursors),
        np.abs(ordered[np.clip(positions - 1, 0, len(ordered) - 1)] - training_precursors),
    )
    near = distance <= COPY_PRECURSOR_WINDOW
    near &= np.isin(competition_data_repository.read_training_adducts(), sorted(set(spectra[ADDUCT])))
    rows = np.flatnonzero(near)
    logger.info("comparing %d spectra with %d training spectra near their precursors", len(spectra), len(rows))
    for batch in competition_data_repository.iter_training_spectra_by_row_group(rows):
        offsets = np.concatenate([[0], np.cumsum(batch.peak_counts)])
        for row, adduct in enumerate(batch.adducts):
            span = slice(offsets[row], offsets[row + 1])
            signature = spectrum_signature(adduct, batch.mzs[span], batch.intensities[span])
            if signature in wanted:
                found[signature].append((float(batch.precursor_mzs[row]), f"train {rows[batch.first_row + row]}"))
    return [
        next(
            (where for other, where in found.get(signature, []) if abs(other - precursor) <= COPY_PRECURSOR_WINDOW),
            None,
        )
        for signature, precursor in zip(signatures, precursors, strict=True)
    ]


def _peak_gb() -> float:
    """This process's peak resident memory so far, in GB (Linux reports kilobytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def _counted(values: Iterable) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))
