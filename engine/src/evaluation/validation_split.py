
import re
from collections.abc import Collection, Sequence
from enum import StrEnum

import numpy as np
import pandas as pd
from pydantic import ConfigDict

from src.candidates.structure_database import combined_structures
from src.candidates.structure_table import EXACT_MASS
from src.chem.connectivity_key import ConnectivityKeyer, heavy_atom_signature
from src.chem.mass import exact_mass
from src.common.datamodels import FrozenModel
from src.spectra.repository.competition_data_repository import SMILES, SOURCE, STRUCTURE_KEY

DEFAULT_HELD_OUT_SOURCE = "enveda-np-examples"

ORACLE_POOL_SPLIT = "p2-oracle"

TYPICAL_COVERAGE_SPLIT = "p1-typical"
# P3's library and candidates, with the true structures left in PubChem: class 2 structures that only PubChem holds,

PUBCHEM_ONLY_SPLIT = "p2-pubchem"
# Sources that are the organizer's own measurements, not public reference spectra: a class 1 structure is one with
# public spectra, so they don't count towards how many reference spectra a typical structure has.
ORGANIZER_SOURCES = ("enveda-180",)
REFERENCE_SPECTRA_SPLIT = re.compile(r"p1-(\d+)-refs?")


class NoveltyProtocol(StrEnum):

    P1 = "p1"
    P2 = "p2"
    P3 = "p3"


PROTOCOL_DESCRIPTIONS = {
    NoveltyProtocol.P1: "class 1: the structure has spectra in other sources",
    NoveltyProtocol.P2: "class 2: the structure is a candidate, without spectra",
    NoveltyProtocol.P3: "class 3: the structure is neither a candidate nor in the library",
}


class ValidationSplit(FrozenModel):
    """Validation molecules with their true structures, and what a method may use around them."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    protocol: NoveltyProtocol

    name: str
    description: str
    # The training rows (file positions) of each validation molecule's spectra, by molecule id.
    molecule_rows: dict[str, tuple[int, ...]]
    # Each validation molecule's true structure: its SMILES and the data's `inchikey14`.
    solution: dict[str, str]
    true_structure_keys: dict[str, str]
    # The spectral library: the training rows a method may compare against, in file order.
    library_rows: np.ndarray
    # The candidate database: the structures a method may propose (a `structure_table`, with where each comes from).
    candidate_database: pd.DataFrame

    # no database is not in PubChem either, so a method that reads PubChem must leave them out.
    pubchem_holds_solutions: bool = True

    # every one was a mirror copy of a query spectrum). They stay in the split and are reported apart.
    without_references: tuple[str, ...] = ()
    # The data-relative file that holds the molecules' spectra when the training file does not (the cell `o-new`,

    # numbers them as its run's rows. None for every split of the training file's own spectra.
    query_file: str | None = None


class NoveltySplitter:
    """Builds the validation splits of the dev metric from one held-out source."""

    def __init__(
        self,
        connectivity_keyer: ConnectivityKeyer,
        held_out_source: str = DEFAULT_HELD_OUT_SOURCE,
        twin_tolerance_ppm: float = 1.0,
    ):
        self.connectivity_keyer = connectivity_keyer
        self.held_out_source = held_out_source
        # Tautomer twins share a formula, so only structures this close in mass are keyed.
        self.twin_tolerance_ppm = twin_tolerance_ppm

    def split(
        self,
        training_structures: pd.DataFrame,
        structure_table: pd.DataFrame,
        protocols: Sequence[NoveltyProtocol] = tuple(NoveltyProtocol),
        external_structures: pd.DataFrame | None = None,
    ) -> dict[NoveltyProtocol, ValidationSplit]:
        """One split per protocol."""
        held_out = (training_structures[SOURCE] == self.held_out_source).to_numpy()
        if not held_out.any():
            raise ValueError(f"no training spectrum comes from {self.held_out_source!r}")
        held_out_structures = training_structures[held_out]

        molecule_rows, solution, true_structure_keys = {}, {}, {}
        # Opaque ids, so nothing downstream can read the answer from an id; sorted keys keep them stable across runs.
        groups = sorted(held_out_structures.groupby(STRUCTURE_KEY).groups.items())
        for number, (structure_key, rows) in enumerate(groups):
            molecule_id = f"val_{number:04d}"
            molecule_rows[molecule_id] = tuple(int(row) for row in rows)
            solution[molecule_id] = str(held_out_structures.loc[rows[0], SMILES])
            true_structure_keys[molecule_id] = str(structure_key)

        true_keys = set(true_structure_keys.values())
        true_connectivity_keys = {self.connectivity_keyer.key(smiles) for smiles in solution.values()} - {None}
        true_masses = [mass for mass in (exact_mass(smiles) for smiles in solution.values()) if mass is not None]
        target_signatures = signatures_for_smiles(solution.values())
        validation_keys = true_keys | structures_keyed_as(
            self.connectivity_keyer,
            structure_table,
            true_connectivity_keys,
            true_masses,
            self.twin_tolerance_ppm,
            target_signatures=target_signatures,
        )
        is_validation_spectrum = training_structures[STRUCTURE_KEY].isin(validation_keys).to_numpy()
        is_validation_structure = structure_table[STRUCTURE_KEY].isin(validation_keys).to_numpy()
        rows = training_structures.index.to_numpy()
        external_without_validation = None
        if external_structures is not None and NoveltyProtocol.P3 in protocols:
            external_validation_keys = validation_keys | structures_keyed_as(
                self.connectivity_keyer,
                external_structures,
                true_connectivity_keys,
                true_masses,
                self.twin_tolerance_ppm,
                target_signatures=target_signatures,
            )
            external_without_validation = external_structures[
                ~external_structures[STRUCTURE_KEY].isin(external_validation_keys)
            ]

        splits = {}
        for protocol in protocols:
            library_rows = rows[~held_out] if protocol == NoveltyProtocol.P1 else rows[~is_validation_spectrum]
            training_candidates = (
                structure_table if protocol == NoveltyProtocol.P1 else structure_table[~is_validation_structure]
            )
            external_candidates = external_without_validation if protocol == NoveltyProtocol.P3 else external_structures
            candidate_database = combined_structures(training_candidates, external_candidates)
            splits[protocol] = ValidationSplit(
                protocol=protocol,
                name=protocol.value,
                description=f"{protocol.value.upper()}, {PROTOCOL_DESCRIPTIONS[protocol]} "
                f"({self.held_out_source} held out)",
                molecule_rows=molecule_rows,
                solution=solution,
                true_structure_keys=true_structure_keys,
                library_rows=library_rows,
                candidate_database=candidate_database,
                pubchem_holds_solutions=protocol != NoveltyProtocol.P3,
            )
        return splits


MassSortedStructures = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def mass_sorted_structures(structures: pd.DataFrame) -> MassSortedStructures:
    """Pre-sort `structures` by exact mass once for repeated `structures_keyed_as` window lookups."""
    table_masses = structures[EXACT_MASS].to_numpy()
    order = np.argsort(table_masses, kind="stable")
    return (
        order,
        table_masses[order],
        structures[STRUCTURE_KEY].to_numpy(),
        structures[SMILES].to_numpy(),
    )


def signatures_for_smiles(
    smiles_list: Collection[str] | Sequence[str],
) -> frozenset[tuple[tuple[int, int], ...]] | None:
    """Heavy-atom compositions of `smiles_list`, or None if empty or any SMILES cannot be parsed."""
    sigs: list[tuple[tuple[int, int], ...]] = []
    for smi in smiles_list:
        sig = heavy_atom_signature(smi)
        if sig is None:
            return None
        sigs.append(sig)
    return frozenset(sigs) if sigs else None


def structures_keyed_as(
    connectivity_keyer: ConnectivityKeyer,
    structures: pd.DataFrame,
    connectivity_keys: set[str],
    masses: Sequence[float],
    tolerance_ppm: float = 1.0,
    *,
    sorted_index: MassSortedStructures | None = None,
    target_signatures: Collection[tuple[tuple[int, int], ...]] | None = None,
) -> set[str]:
    """The `inchikey14` of every structure of `structures` whose connectivity key is one of `connectivity_keys`:
    held-out structures and their tautomer twins (15 twins among the training structures of `enveda-np-examples`).
    `masses` are the held-out structures' exact masses: tautomers share a formula, so only the structures within
    `tolerance_ppm` of one are keyed."""
    if not connectivity_keys or not masses:
        return set()
    order, sorted_masses, keys, smiles = (
        sorted_index if sorted_index is not None else mass_sorted_structures(structures)
    )
    allowed_sigs = frozenset(target_signatures) if target_signatures else None

    found: set[str] = set()
    for mass in masses:
        margin = mass * tolerance_ppm * 1e-6
        first, last = np.searchsorted(sorted_masses, [mass - margin, mass + margin])
        for position in order[first:last]:
            if keys[position] in found:
                continue
            smi = smiles[position]
            if allowed_sigs is not None:
                sig = heavy_atom_signature(smi)
                if sig is None or sig not in allowed_sigs:
                    continue
            if connectivity_keyer.key(smi) in connectivity_keys:
                found.add(str(keys[position]))
    return found


def oracle_pool_split(library_case: ValidationSplit, without_spectra: ValidationSplit) -> ValidationSplit:
    return without_spectra.model_copy(
        update={
            "name": ORACLE_POOL_SPLIT,
            "description": f"{ORACLE_POOL_SPLIT}, the oracle pool: P2's library, and the true structure in every pool",
            "candidate_database": library_case.candidate_database,
        }
    )


def with_reference_spectra(
    library_case: ValidationSplit, training_structures: pd.DataFrame, kept: int, seed: int = 0
) -> ValidationSplit:
    library = training_structures.loc[library_case.library_rows]
    is_true = library[STRUCTURE_KEY].isin(set(library_case.true_structure_keys.values())).to_numpy()
    other_rows = library.index.to_numpy()[~is_true]
    generator = np.random.default_rng(seed)
    sampled = [
        generator.choice(rows.to_numpy(), size=min(kept, len(rows)), replace=False)
        for rows in library[is_true].groupby(STRUCTURE_KEY).groups.values()
    ]
    name = f"p1-{kept}-ref" if kept == 1 else f"p1-{kept}-refs"
    return library_case.model_copy(
        update={
            "name": name,
            "description": f"{name}: P1 with {kept} reference spectra for each validation structure",
            "library_rows": np.sort(np.concatenate([other_rows, *sampled])),
        }
    )


def with_typical_reference_coverage(
    library_case: ValidationSplit,
    training_structures: pd.DataFrame,
    organizer_sources: Sequence[str] = ORGANIZER_SOURCES,
    seed: int = 0,
) -> ValidationSplit:
    library = training_structures.loc[library_case.library_rows]
    true_keys = set(library_case.true_structure_keys.values())
    is_true = library[STRUCTURE_KEY].isin(true_keys).to_numpy()
    is_public = ~library[SOURCE].isin(list(organizer_sources)).to_numpy()
    public_counts = library[is_public & ~is_true].groupby(STRUCTURE_KEY).size().to_numpy()
    if len(public_counts) == 0:
        raise ValueError("no structure with public library spectra to draw a number of reference spectra from")
    other_rows = library.index.to_numpy()[~is_true]
    generator = np.random.default_rng(seed)
    sampled = []
    for rows in library[is_true].groupby(STRUCTURE_KEY).groups.values():
        kept = min(int(generator.choice(public_counts)), len(rows))
        sampled.append(generator.choice(rows.to_numpy(), size=kept, replace=False))
    return library_case.model_copy(
        update={
            "name": TYPICAL_COVERAGE_SPLIT,
            "description": f"{TYPICAL_COVERAGE_SPLIT}: P1 with as many reference spectra for each validation "
            "structure as a randomly drawn public structure has",
            "library_rows": np.sort(np.concatenate([other_rows, *sampled])),
        }
    )


def named_splits(
    names: Sequence[str], splits: dict[NoveltyProtocol, ValidationSplit], training_structures: pd.DataFrame
) -> list[ValidationSplit]:
    """The splits called `names`, built from the three protocols' `splits`: `p1`, `p2`, `p3`, `p1-typical`,
    `p2-oracle`, and `p1-3-refs` for any number. Raises ValueError for another name."""
    named = []
    for name in names:
        reference_spectra = REFERENCE_SPECTRA_SPLIT.fullmatch(name)
        if name in {protocol.value for protocol in NoveltyProtocol}:
            named.append(splits[NoveltyProtocol(name)])
        elif name == TYPICAL_COVERAGE_SPLIT:
            named.append(with_typical_reference_coverage(splits[NoveltyProtocol.P1], training_structures))
        elif name == ORACLE_POOL_SPLIT:
            named.append(oracle_pool_split(splits[NoveltyProtocol.P1], splits[NoveltyProtocol.P2]))
        elif name == PUBCHEM_ONLY_SPLIT:
            named.append(
                splits[NoveltyProtocol.P3].model_copy(
                    update={
                        "name": PUBCHEM_ONLY_SPLIT,
                        "description": f"{PUBCHEM_ONLY_SPLIT}: P3's library and candidates, with the true structure "
                        "left in PubChem (a class 2 structure that only PubChem holds)",
                        "pubchem_holds_solutions": True,
                    }
                )
            )
        elif reference_spectra:
            kept = int(reference_spectra.group(1))
            named.append(with_reference_spectra(splits[NoveltyProtocol.P1], training_structures, kept))
        else:
            raise ValueError(
                f"unknown split {name!r}: use p1, p2, p3, {TYPICAL_COVERAGE_SPLIT}, {ORACLE_POOL_SPLIT}, "
                f"{PUBCHEM_ONLY_SPLIT} or p1-<N>-refs"
            )
    return named
