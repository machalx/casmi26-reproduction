
import json
import logging
import random
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.candidates.datamodels import World
from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.candidates.structure_database import combined_structures
from src.candidates.structure_table import EXACT_MASS
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.mass import exact_mass
from src.common.datamodels import FrozenModel
from src.evaluation.parity_set import (
    CONNECTIVITY_KEY,
    REFERENCE_ROW,
    copied_structure_keys,
    eligible_reference_rows,
    training_structure_masses,
)
from src.evaluation.public_references import ACCESSION, PUBLIC_REFERENCE_FILES
from src.evaluation.repository.kept_pool_repository import KeptPools
from src.evaluation.run_trace import DATABASE_SOURCE, PUBCHEM_SOURCE, SourceState
from src.evaluation.validation_split import NoveltyProtocol, ValidationSplit, structures_keyed_as
from src.spectra.repository.competition_data_repository import (
    ADDUCT,
    SMILES,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)

ORGANIZER_NEW_SPLIT = "o-new"
ORGANIZER_NEW_HELD_SPLIT = "o-new-held"
ORGANIZER_NEW_FIT_SPLIT = "o-new-fit"
ORGANIZER_NEW_SPLITS = (ORGANIZER_NEW_SPLIT, ORGANIZER_NEW_HELD_SPLIT, ORGANIZER_NEW_FIT_SPLIT)
# The public library the cell's spectra come from, by its name in `PUBLIC_REFERENCE_FILES`.
ORGANIZER_NEW_LIBRARY = "enveda-zenodo"
ORGANIZER_NEW_FILE = PUBLIC_REFERENCE_FILES[ORGANIZER_NEW_LIBRARY]
HELD_PART, FIT_PART = "held", "fit"
PART_OF_SPLIT = {ORGANIZER_NEW_HELD_SPLIT: HELD_PART, ORGANIZER_NEW_FIT_SPLIT: FIT_PART}
# The stored list's columns (`OrganizerNewCellRepository`).
MOLECULE_ID, PART, SPECTRA, SPECTRUM_ROWS, ACCESSIONS, ADDUCTS = (
    "molecule_id",
    "part",
    "spectra",
    "spectrum_rows",
    "accessions",
    "adducts",
)
# The true structure's SMILES, as the reference file writes it.
TRUE_SMILES = "smiles"
MOLECULE_COLUMNS = [
    MOLECULE_ID,
    CONNECTIVITY_KEY,
    STRUCTURE_KEY,
    TRUE_SMILES,
    SPECTRA,
    PART,
    SPECTRUM_ROWS,
    ACCESSIONS,
    ADDUCTS,
]
DESCRIPTIONS = {
    ORGANIZER_NEW_SPLIT: "the organizer's spectra of structures the training file lacks, read as on Kaggle",
    ORGANIZER_NEW_HELD_SPLIT: "o-new's part held out of every fit, the parity set's organizer molecules among them",
    ORGANIZER_NEW_FIT_SPLIT: "o-new's part a selector or a ranker may be fitted on",
}
logger = logging.getLogger(__name__)


def is_organizer_new_split(name: str) -> bool:
    """Whether the split `name` is the cell `o-new` or one of its parts (`o-new-held`, `o-new-fit`)."""
    return name in ORGANIZER_NEW_SPLITS


class OrganizerNewConfig(FrozenModel):
    seed: int = 20261126
    held_molecules: int = 600
    molecule_prefix: str = "onew_"
    max_precursor_error_ppm: float = 10.0
    tautomer_tolerance_ppm: float = 1.0


class OrganizerNewCell(BaseModel):
    """The cell's molecules (`MOLECULE_COLUMNS`, one row a molecule in id order; `spectrum_rows` are rows of the
    reference file, `accessions` their accessions in the same order) and the counts of the build."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    molecules: pd.DataFrame
    counts: dict


class OrganizerNewCellBuilder:
    """Builds the cell's molecules and its two parts from the built reference file of the Zenodo release."""

    def __init__(
        self,
        competition_data_repository: CompetitionDataRepository,
        connectivity_keyer: ConnectivityKeyer,
        config: OrganizerNewConfig,
    ):
        self.competition_data_repository = competition_data_repository
        self.connectivity_keyer = connectivity_keyer
        self.config = config

    def build(self, reference_file: Path, named_held: Collection[str]) -> OrganizerNewCell:
        """The cell drawn from `reference_file`, with every connectivity key of `named_held` (the parity set's
        organizer molecules) in its held part. Raises ValueError when a named key is not a molecule of the cell, or
        when they are more than the held part holds."""
        counts: dict = {"libraries": {ORGANIZER_NEW_LIBRARY: {}}}
        training = training_structure_masses(self.competition_data_repository)
        rows = eligible_reference_rows(
            reference_file,
            training,
            self.connectivity_keyer,
            self.config.max_precursor_error_ppm,
            self.config.tautomer_tolerance_ppm,
            counts["libraries"][ORGANIZER_NEW_LIBRARY],
        )
        del training  # the copy check reads the training file itself
        copied = copied_structure_keys({ORGANIZER_NEW_LIBRARY: rows}, self.competition_data_repository, counts)
        rows = rows[~rows[CONNECTIVITY_KEY].isin(copied)]
        molecules = self.molecules(rows, named_held)
        counts.update(
            molecules=len(molecules),
            spectra=int(molecules[SPECTRA].sum()),
            parts={part: int((molecules[PART] == part).sum()) for part in (HELD_PART, FIT_PART)},
            named_held=len(set(named_held)),
            spectra_by_adduct=_counted(adduct for adducts in molecules[ADDUCTS] for adduct in adducts),
            spectra_per_molecule=_counted(molecules[SPECTRA]),
        )
        logger.info("o-new: %d molecules, %d spectra", counts["molecules"], counts["spectra"])
        return OrganizerNewCell(molecules=molecules, counts=counts)

    def molecules(self, rows: pd.DataFrame, named_held: Collection[str]) -> pd.DataFrame:
        """One molecule a connectivity key of the eligible `rows`, ids in the keys' order, each in its part: the
        named keys and a seeded draw of the others make the held part."""
        keys = sorted(rows[CONNECTIVITY_KEY].unique())
        named = set(named_held)
        missing = sorted(named - set(keys))
        if missing:
            raise ValueError(
                f"{len(missing)} named molecules are not in the cell (first {missing[0]}): the parity set's rules and "
                "the cell's differ"
            )
        if len(named) > self.config.held_molecules:
            raise ValueError(f"{len(named)} named molecules do not fit a held part of {self.config.held_molecules}")
        others = [key for key in keys if key not in named]
        drawn = random.Random(self.config.seed).sample(
            others, min(len(others), self.config.held_molecules - len(named))
        )
        held = named | set(drawn)
        width = max(4, len(str(len(keys))))
        ordered = rows.sort_values([CONNECTIVITY_KEY, REFERENCE_ROW], kind="stable")
        molecules = []
        for number, (key, spectra) in enumerate(ordered.groupby(CONNECTIVITY_KEY, sort=True), start=1):
            first = spectra.iloc[0]
            molecules.append(
                {
                    MOLECULE_ID: f"{self.config.molecule_prefix}{number:0{width}d}",
                    CONNECTIVITY_KEY: key,
                    STRUCTURE_KEY: str(first[STRUCTURE_KEY]),
                    TRUE_SMILES: str(first[SMILES]),
                    SPECTRA: len(spectra),
                    PART: HELD_PART if key in held else FIT_PART,
                    SPECTRUM_ROWS: [int(row) for row in spectra[REFERENCE_ROW]],
                    ACCESSIONS: [str(accession) for accession in spectra[ACCESSION]],
                    ADDUCTS: [str(adduct) for adduct in spectra[ADDUCT]],
                }
            )
        return pd.DataFrame(molecules, columns=MOLECULE_COLUMNS)


class OrganizerNewSplitter:
    """Builds the splits of the cell from its stored molecules: what a run reads around them is what a run on Kaggle
    reads, the training file's whole library and the structure database as it is."""

    def __init__(self, connectivity_keyer: ConnectivityKeyer):
        self.connectivity_keyer = connectivity_keyer

    def split(
        self,
        molecules: pd.DataFrame,
        names: Sequence[str],
        training_structures: pd.DataFrame,
        structure_table: pd.DataFrame,
        external_structures: pd.DataFrame | None,
        reference_accessions: np.ndarray,
        description: str = "",
    ) -> list[ValidationSplit]:
        """The splits `names` (of `ORGANIZER_NEW_SPLITS`)."""
        unknown = [name for name in names if not is_organizer_new_split(name)]
        if unknown:
            raise ValueError(f"unknown split {unknown[0]!r}: use {', '.join(ORGANIZER_NEW_SPLITS)}")
        self._check_accessions(molecules, reference_accessions)
        in_training = sorted(set(molecules[STRUCTURE_KEY]) & set(structure_table[STRUCTURE_KEY]))
        if in_training:
            raise ValueError(f"{len(in_training)} true structures of o-new are training structures ({in_training[0]})")
        first_query_row = len(training_structures)
        library_rows = np.sort(training_structures.index.to_numpy())
        candidate_database = combined_structures(structure_table, external_structures)
        splits = []
        for name in names:
            part = PART_OF_SPLIT.get(name)
            chosen = molecules if part is None else molecules[molecules[PART] == part]
            molecule_ids = chosen[MOLECULE_ID].tolist()
            splits.append(
                ValidationSplit(
                    # No reference spectrum of its own, the structure where it really is: P2's rules for references.
                    protocol=NoveltyProtocol.P2,
                    name=name,
                    description=f"{name}, {DESCRIPTIONS[name]} ({len(molecule_ids)} molecules, "
                    f"{int(chosen[SPECTRA].sum())} spectra{description})",
                    molecule_rows={
                        molecule_id: tuple(first_query_row + int(row) for row in rows)
                        for molecule_id, rows in zip(molecule_ids, chosen[SPECTRUM_ROWS], strict=True)
                    },
                    solution=dict(zip(molecule_ids, chosen[TRUE_SMILES], strict=True)),
                    true_structure_keys=dict(zip(molecule_ids, chosen[STRUCTURE_KEY], strict=True)),
                    library_rows=library_rows,
                    candidate_database=candidate_database,
                    pubchem_holds_solutions=True,
                    query_file=str(ORGANIZER_NEW_FILE),
                )
            )
        return splits

    @staticmethod
    def _check_accessions(molecules: pd.DataFrame, reference_accessions: np.ndarray) -> None:
        rows = np.array([row for rows in molecules[SPECTRUM_ROWS] for row in rows], dtype=np.int64)
        stored = [accession for accessions in molecules[ACCESSIONS] for accession in accessions]
        if len(rows) and rows.max() >= len(reference_accessions):
            raise ValueError(
                f"o-new reads row {rows.max()} of the reference file, which has {len(reference_accessions)}: the file "
                "changed after the cell was built"
            )
        moved = [row for row, accession in zip(rows, stored, strict=True) if reference_accessions[row] != accession]
        if moved:
            raise ValueError(
                f"{len(moved)} of o-new's spectra are no longer at their rows of the reference file (first row "
                f"{moved[0]}): the file changed after the cell was built; build the cell again in a new folder"
            )


def with_query_rows(
    split: ValidationSplit, first_query_row: int, run_first_row: int, kept: np.ndarray
) -> ValidationSplit:
    """`split`, its spectra numbered as a run's rows. Its `molecule_rows` are `first_query_row` plus a row of its
    query file; the run reads the rows `kept` of that file (sorted), the first as its row `run_first_row`.

    Example: a training file of 100 rows, a query spectrum at row 7 of the reference file (stored as 107), and a run
    with 50 public reference spectra that reads rows 3 and 7 of the file: the spectrum is the run's row 151."""
    positions = {
        molecule_id: np.asarray(rows, dtype=np.int64) - first_query_row
        for molecule_id, rows in split.molecule_rows.items()
    }
    found = {molecule_id: np.searchsorted(kept, rows) for molecule_id, rows in positions.items()}
    for molecule_id, places in found.items():
        if (places >= len(kept)).any() or (kept[np.minimum(places, len(kept) - 1)] != positions[molecule_id]).any():
            raise ValueError(f"the run does not read every query spectrum of {molecule_id}")
    return split.model_copy(
        update={
            "molecule_rows": {
                molecule_id: tuple(int(run_first_row + place) for place in places)
                for molecule_id, places in found.items()
            }
        }
    )


# PubChem's window around a true structure's mass, in ppm, in which the audit looks for it (the run's PubChem group
# reads a window of the precursor's tolerance; a structure's own mass sits at its centre).
PUBCHEM_WINDOW_PPM = 1.0


def molecule_worlds(
    molecules: pd.DataFrame,
    database_structure_keys: Collection[str],
    pubchem_structure_repository: PubchemStructureRepository | None,
) -> dict[str, World]:
    """Each molecule's world, by where its true structure really is: `database` when the structure database (the
    training structures and the external ones a run reads) holds its structure key, else `pubchem` when PubChem's
    table holds it within `PUBCHEM_WINDOW_PPM` of its mass, else `nowhere`. Found by the data's structure key
    (`inchikey14`), as a traced run's sources are. None of the cell's molecules is in the world `references`: the
    library holds no spectrum of them."""
    database = set(database_structure_keys)
    worlds = {}
    for molecule_id, key, smiles in zip(
        molecules[MOLECULE_ID], molecules[STRUCTURE_KEY], molecules[TRUE_SMILES], strict=True
    ):
        if key in database:
            worlds[molecule_id] = World.DATABASE
            continue
        mass = exact_mass(smiles)
        held = False
        if pubchem_structure_repository is not None and mass is not None:
            margin = mass * PUBCHEM_WINDOW_PPM * 1e-6
            window = pubchem_structure_repository.structures_between(mass - margin, mass + margin)
            held = key in set(window[STRUCTURE_KEY])
        worlds[molecule_id] = World.PUBCHEM if held else World.NOWHERE
    return worlds


def training_tautomers(
    connectivity_keyer: ConnectivityKeyer, molecules: pd.DataFrame, structure_table: pd.DataFrame
) -> list[str]:
    """The molecules whose connectivity key a training structure shares (a tautomer in the training file): the
    cell's rules leave every such structure out, so a molecule named here is a broken rule."""
    masses = [exact_mass(smiles) for smiles in molecules[TRUE_SMILES]]
    shared = structures_keyed_as(
        connectivity_keyer,
        structure_table.dropna(subset=[EXACT_MASS]),
        set(molecules[CONNECTIVITY_KEY]),
        [mass for mass in masses if mass is not None],
    )
    keys = {
        connectivity_keyer.key(smiles)
        for smiles in structure_table.loc[structure_table[STRUCTURE_KEY].isin(shared), SMILES]
    }
    return sorted(molecules.loc[molecules[CONNECTIVITY_KEY].isin(keys), MOLECULE_ID])


def world_counts(molecules: pd.DataFrame, worlds: Mapping[str, World]) -> dict[str, dict[str, int]]:
    """For the cell and each part: its molecules, its spectra, and its molecules in each world."""
    counts = {}
    for name in ORGANIZER_NEW_SPLITS:
        part = PART_OF_SPLIT.get(name)
        chosen = molecules if part is None else molecules[molecules[PART] == part]
        in_world = [worlds[molecule_id] for molecule_id in chosen[MOLECULE_ID]]
        counts[name] = {
            "molecules": len(chosen),
            "spectra": int(chosen[SPECTRA].sum()),
            **{world.value: in_world.count(world) for world in (World.DATABASE, World.PUBCHEM, World.NOWHERE)},
        }
    return counts


def worlds_from_sources(sources: Iterable[Mapping]) -> dict[str, World]:
    holds: dict[str, set[str]] = {}
    for row in sources:
        molecule = holds.setdefault(row["molecule_id"], set())
        if row["state"] == SourceState.HOLDS.value:
            molecule.add(row["source"])
    return {
        molecule_id: World.DATABASE
        if DATABASE_SOURCE in held
        else World.PUBCHEM
        if PUBCHEM_SOURCE in held
        else World.NOWHERE
        for molecule_id, held in holds.items()
    }


def world_parts(kept: KeptPools, worlds: Mapping[str, World], part_of: Mapping[str, str]) -> list[KeptPools]:
    if not is_organizer_new_split(kept.split):
        raise ValueError(f"{kept.split} is not a split of the cell o-new")
    missing = [m.molecule_id for m in kept.molecules if m.molecule_id not in worlds or m.molecule_id not in part_of]
    if missing:
        raise ValueError(f"{len(missing)} molecules of {kept.split} have no world or part (first {missing[0]})")
    wanted = PART_OF_SPLIT.get(kept.split)
    parts = []
    for part_split, part in PART_OF_SPLIT.items():
        if wanted is not None and part != wanted:
            continue
        for world in (World.DATABASE, World.PUBCHEM, World.NOWHERE):
            molecules = tuple(
                molecule
                for molecule in kept.molecules
                if part_of[molecule.molecule_id] == part and worlds[molecule.molecule_id] == world
            )
            if molecules:
                parts.append(kept.model_copy(update={"split": f"{part_split}.{world.value}", "molecules": molecules}))
    return parts


# Networks whose record was written before a training recorded its supplements (review fix B6), with the public
# libraries they were trained with, as their jobs' commands state (`data/jobs/pt-fp-pub.job.json`, `--supplement
# enveda-zenodo,msnlib,gnps,mona`; `pt-fp-sep-pub` started from it with the same four).
UNRECORDED_SUPPLEMENTS = {
    "pt-fp-pub": ("enveda-zenodo", "gnps", "mona", "msnlib"),
    "pt-fp-sep-pub": ("enveda-zenodo", "gnps", "mona", "msnlib"),
}
# The keys of a network's record that name the network it started from: what that one saw, this one saw.
LINEAGE_KEYS = ("initialized_from", "fine_tuned_from")
SUPPLEMENTS_KEY = "supplements"
MODEL_RECORD = "model.json"


def named_networks(profile_settings: Mapping) -> set[str]:
    """Every network a profile's settings name: each value of a key `network`, `ensemble`, or of a key ending so
    (`networks`, `nondirect_ensemble`, etc.), in any block, the public arm's stages among them."""
    found: set[str] = set()

    def walk(value) -> None:
        if isinstance(value, Mapping):
            for key, inner in value.items():
                if isinstance(key, str) and (
                    key.rstrip("s").endswith("network") or key.rstrip("s").endswith("ensemble")
                ):
                    found.update(_names(inner))
                walk(inner)
        elif isinstance(value, list | tuple):
            for inner in value:
                walk(inner)

    walk(profile_settings)
    return found


def networks_trained_with(model_directories: Iterable[Path], names: Iterable[str], supplement: str) -> list[str]:
    """Of the networks `names`, those trained with the public library `supplement` (`--supplement`), or started
    from one that was. A network is looked up in each of `model_directories` (`data/models/towers`, ...), its record
    (`model.json`) read for a `supplements` entry anywhere in it (the training's, `trained_from`'s, the reader's),
    and the networks it started from (`initialized_from`, `fine_tuned_from`) read the same way; a record written
    before supplements were recorded is read from `UNRECORDED_SUPPLEMENTS`."""
    directories = list(model_directories)
    return sorted(name for name in set(names) if _saw(directories, name, supplement, set()))


def _saw(directories: Sequence[Path], name: str, supplement: str, seen: set[str]) -> bool:
    if name in seen:
        return False
    seen.add(name)
    if supplement in UNRECORDED_SUPPLEMENTS.get(name, ()):
        return True
    for directory in directories:
        record = directory / name / MODEL_RECORD
        if not record.is_file():
            continue
        description = json.loads(record.read_text(encoding="utf-8"))
        if supplement in _recorded_supplements(description):
            return True
        if any(_saw(directories, parent, supplement, seen) for parent in _parents(description)):
            return True
    return False


def _recorded_supplements(value) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, inner in value.items():
            if key == SUPPLEMENTS_KEY:
                found.update(_names(inner))
            found |= _recorded_supplements(inner)
    elif isinstance(value, list):
        for inner in value:
            found |= _recorded_supplements(inner)
    return found


def _parents(description: Mapping) -> list[str]:
    parents = []
    for key in LINEAGE_KEYS:
        parent = description.get(key)
        if isinstance(parent, Mapping) and isinstance(parent.get("name"), str):
            parents.append(parent["name"])
        elif isinstance(parent, str):
            parents.append(parent)
    return parents


def _names(value) -> list[str]:
    """The names a record's value holds: a name, a list of them, `(alias, name)` pairs, or a mapping's keys."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [key for key in value if isinstance(key, str)]
    if isinstance(value, list | tuple):
        found: list[str] = []
        for inner in value:
            if isinstance(inner, str):
                found.append(inner)
            elif isinstance(inner, list | tuple) and len(inner) == 2 and all(isinstance(part, str) for part in inner):
                found.append(inner[1])
        return found
    return []


def _counted(values: Iterable) -> dict[str, int]:
    counted: dict[str, int] = {}
    for value in values:
        counted[str(value)] = counted.get(str(value), 0) + 1
    return dict(sorted(counted.items()))
