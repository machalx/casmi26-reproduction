
from collections.abc import Collection

import numpy as np
import pandas as pd

from src.candidates.structure_table import EXACT_MASS
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.mass import exact_mass
from src.common.datamodels import FrozenModel
from src.decoder.datamodels import FormulaHypothesis
from src.decoder.diagnosis import ORGANIZER_KIND, PUBLIC_KIND
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE, ORGANIZER_SOURCES
from src.spectra.repository.competition_data_repository import SMILES, SOURCE, STRUCTURE_KEY

# The organizer's sources: its instrument, the test's.
ORGANIZER = frozenset({*ORGANIZER_SOURCES, DEFAULT_HELD_OUT_SOURCE})
# Rivals are the database's structures within this of the true structure's mass, of its formula.
RIVAL_TOLERANCE_PPM = 1.0


def spectrum_kind(source: str) -> str:
    """`organizer` for the organizer's instrument, `public` for a public library."""
    return ORGANIZER_KIND if source in ORGANIZER else PUBLIC_KIND


def reading_rows(
    training_structures: pd.DataFrame,
    adducts: np.ndarray,
    library_rows: np.ndarray,
    tuning_keys: Collection[str],
    network_adducts: Collection[str],
    per_source: int = 12,
    seed: int = 0,
) -> np.ndarray:
    """The rows of the readings: each tuning structure's spectra in `library_rows` of a network adduct, at most
    `per_source` of each source, drawn at random (structures and sources in sorted order, so the draw repeats)."""
    keys = training_structures[STRUCTURE_KEY].to_numpy()
    in_library = np.zeros(len(training_structures), dtype=bool)
    in_library[np.asarray(library_rows)] = True
    wanted = np.flatnonzero(in_library & np.isin(adducts, list(network_adducts)) & np.isin(keys, list(tuning_keys)))
    table = pd.DataFrame({"row": wanted, "key": keys[wanted], "source": training_structures[SOURCE].to_numpy()[wanted]})
    generator = np.random.default_rng(seed)
    chosen = []
    for _, group in table.groupby(["key", "source"], sort=True):
        rows = group["row"].to_numpy()
        if len(rows) > per_source:
            rows = np.sort(generator.choice(rows, size=per_source, replace=False))
        chosen.extend(rows.tolist())
    return np.array(sorted(chosen), dtype=np.int64)


class IsomerQuestion(FrozenModel):
    """One tuning structure, one adduct group of its spectra, and rivals of its formula."""

    key: str
    smiles: str
    kind: str
    # The training rows of its adduct group: one source, one adduct.
    rows: tuple[int, ...]
    rivals: tuple[str, ...]


def isomer_questions(
    connectivity_keyer: ConnectivityKeyer,
    training_structures: pd.DataFrame,
    adducts: np.ndarray,
    library_rows: np.ndarray,
    tuning_keys: Collection[str],
    candidate_database: pd.DataFrame,
    network_adducts: Collection[str],
    per_kind: int = 250,
    rivals: int = 31,
    seed: int = 0,
) -> list[IsomerQuestion]:
    """`per_kind` tuning structures of each kind, drawn once, each with the adduct group it has the most spectra of
    (of its organizer source when it has one, otherwise of a public source drawn at random) and up to `rivals`
    structures of `candidate_database` (key, SMILES, exact mass) of its formula, neither it nor a tautomer of it.
    A structure without a rival is not a question."""
    generator = np.random.default_rng(seed)
    keys = training_structures[STRUCTURE_KEY].to_numpy()
    sources = training_structures[SOURCE].to_numpy()
    rows = np.asarray(library_rows)
    rows = rows[np.isin(adducts[rows], list(network_adducts)) & np.isin(keys[rows], list(tuning_keys))]
    table = pd.DataFrame({"row": rows, "key": keys[rows], "source": sources[rows], "adduct": adducts[rows]})
    smiles_of = dict(zip(training_structures[STRUCTURE_KEY], training_structures[SMILES].astype(str), strict=False))

    groups: dict[str, list[tuple[str, np.ndarray]]] = {ORGANIZER_KIND: [], PUBLIC_KIND: []}
    for key, of_key in table.groupby("key", sort=True):
        key_sources = sorted(of_key["source"].unique())
        organizer = [source for source in key_sources if source in ORGANIZER]
        source = organizer[0] if organizer else str(generator.choice(key_sources))
        of_source = of_key[of_key["source"] == source]
        adduct = of_source["adduct"].value_counts().sort_index().idxmax()
        groups[spectrum_kind(source)].append((str(key), of_source.loc[of_source["adduct"] == adduct, "row"].to_numpy()))

    masses = candidate_database[EXACT_MASS].to_numpy()
    order = np.argsort(masses, kind="stable")
    sorted_masses = masses[order]
    database_smiles = candidate_database[SMILES].astype(str).to_numpy()
    database_keys = candidate_database[STRUCTURE_KEY].astype(str).to_numpy()
    questions = []
    for kind in (ORGANIZER_KIND, PUBLIC_KIND):
        candidates = groups[kind]
        drawn = generator.permutation(len(candidates))
        for position in drawn:
            if sum(question.kind == kind for question in questions) >= per_kind:
                break
            key, group_rows = candidates[position]
            smiles = smiles_of[key]
            rival_smiles = _rivals(
                connectivity_keyer, key, smiles, order, sorted_masses, database_keys, database_smiles
            )
            if not rival_smiles:
                continue
            if len(rival_smiles) > rivals:
                rival_smiles = [rival_smiles[n] for n in sorted(generator.choice(len(rival_smiles), rivals, False))]
            questions.append(
                IsomerQuestion(
                    key=key,
                    smiles=smiles,
                    kind=kind,
                    rows=tuple(int(row) for row in np.sort(group_rows)),
                    rivals=tuple(rival_smiles),
                )
            )
    return questions


def _rivals(
    connectivity_keyer: ConnectivityKeyer,
    key: str,
    smiles: str,
    order: np.ndarray,
    sorted_masses: np.ndarray,
    database_keys: np.ndarray,
    database_smiles: np.ndarray,
) -> list[str]:
    """The database's structures of `smiles`' formula, without it or a tautomer of it, in the database's order."""
    formula = FormulaHypothesis.of_structure(smiles)
    mass = exact_mass(smiles)
    if formula is None or mass is None:
        return []
    margin = mass * RIVAL_TOLERANCE_PPM * 1e-6
    first, last = np.searchsorted(sorted_masses, [mass - margin, mass + margin])
    own = connectivity_keyer.key(smiles)
    found = []
    for position in np.sort(order[first:last]):
        if database_keys[position] == key or FormulaHypothesis.of_structure(database_smiles[position]) != formula:
            continue
        if own is not None and connectivity_keyer.key(database_smiles[position]) == own:
            continue
        found.append(str(database_smiles[position]))
    return found
