
from collections.abc import Collection, Mapping, Sequence

import numpy as np
import pandas as pd

from src.candidates.structure_database import IN_EXTERNAL
from src.candidates.structure_table import EXACT_MASS
from src.chem.adduct import TEST_ADDUCTS
from src.chem.connectivity_key import ConnectivityKeyer, heavy_atom_signature
from src.chem.fingerprint import StructureFingerprinter
from src.evaluation.datamodels import TuningExamConfig
from src.evaluation.mirror_copies import MirrorCopyFinder
from src.evaluation.validation_split import (
    ORGANIZER_SOURCES,
    MassSortedStructures,
    NoveltyProtocol,
    ValidationSplit,
    mass_sorted_structures,
    signatures_for_smiles,
    structures_keyed_as,
)
from src.spectra.repository.competition_data_repository import SMILES, SOURCE, STRUCTURE_KEY
from src.spectra.tuning_split import tuning_structures

CLASS_1_SPLIT = "t1"

# length seeds the exam's draws.
CLASS_1_OWN_SPLIT = "t1-own"
CLASS_2_PUBLIC_SPLIT = "t2-public"
CLASS_2_TIMSTOF_SPLIT = "t2-timstof"
CLASS_3_PUBLIC_SPLIT = "t3-public"
CLASS_3_TIMSTOF_SPLIT = "t3-timstof"
TUNING_SPLITS = (
    CLASS_1_SPLIT,
    CLASS_2_PUBLIC_SPLIT,
    CLASS_2_TIMSTOF_SPLIT,
    CLASS_3_PUBLIC_SPLIT,
    CLASS_3_TIMSTOF_SPLIT,
)
# A class 3 split holds the molecules of its class 2 counterpart.
SAME_MOLECULES_AS = {CLASS_3_PUBLIC_SPLIT: CLASS_2_PUBLIC_SPLIT, CLASS_3_TIMSTOF_SPLIT: CLASS_2_TIMSTOF_SPLIT}

# molecules; only what PubChem is taken to hold differs. They are not among `TUNING_SPLITS`: the exam's draws are
# seeded by that tuple's length and order, and must not move.
PUBCHEM_ONLY_PUBLIC_SPLIT = "t2-public-pubchem"
PUBCHEM_ONLY_TIMSTOF_SPLIT = "t2-timstof-pubchem"

CLASS_2_COCONUT_SPLIT = "t2-coconut"
FAR_CLASS_3_SPLIT = "t3-far"
FAR_PUBCHEM_ONLY_SPLIT = "t2-far-pubchem"
# A split built as another, with one change: what PubChem holds, or (`t1-own`) the library's mirror copies.
BUILT_AS = {
    CLASS_1_OWN_SPLIT: CLASS_1_SPLIT,
    PUBCHEM_ONLY_PUBLIC_SPLIT: CLASS_3_PUBLIC_SPLIT,
    PUBCHEM_ONLY_TIMSTOF_SPLIT: CLASS_3_TIMSTOF_SPLIT,
    FAR_PUBCHEM_ONLY_SPLIT: FAR_CLASS_3_SPLIT,
}
# The splits whose true structures are taken out of the candidates.
IN_NO_DATABASE = (CLASS_3_PUBLIC_SPLIT, CLASS_3_TIMSTOF_SPLIT, FAR_CLASS_3_SPLIT)

# the PubChem world (the structure out of the library and of the candidate database, left in PubChem), so that a
# selector is fitted to other molecules than the cells it is read on. Every public one, and 1,000 of the organizer's.
SELECTOR_PUBLIC_SPLIT = "s-public"
SELECTOR_TIMSTOF_SPLIT = "s-timstof"
SELECTOR_SPLITS = (SELECTOR_PUBLIC_SPLIT, SELECTOR_TIMSTOF_SPLIT)
# How many molecules a selector split draws; None: all.
SELECTOR_SPLIT_MOLECULES = {SELECTOR_PUBLIC_SPLIT: None, SELECTOR_TIMSTOF_SPLIT: 1000}
# The cells a selector split leaves out, drawn as the test-like runs draw them (the exam's default size).
SELECTOR_CELLS = (CLASS_1_SPLIT, CLASS_2_COCONUT_SPLIT, FAR_CLASS_3_SPLIT)
EXAM_SPLITS = (*TUNING_SPLITS, *BUILT_AS, CLASS_2_COCONUT_SPLIT, FAR_CLASS_3_SPLIT, *SELECTOR_SPLITS)
# The seed of a split's draw of molecules, by whose molecules it holds. The first three are the exam's and must
# not move.
MOLECULE_DRAW = {
    CLASS_1_SPLIT: 0,
    CLASS_2_PUBLIC_SPLIT: 1,
    CLASS_2_TIMSTOF_SPLIT: 2,
    CLASS_2_COCONUT_SPLIT: 5,
    FAR_CLASS_3_SPLIT: 6,
    SELECTOR_TIMSTOF_SPLIT: 7,
}
# How many structures are compared with the library at a time when the far ones are found.
FAR_CHUNK = 64
# The exam mark: class 1 a third, and each of the four class 2 and class 3 splits a sixth, so that the public
# structures and the organizer's weigh alike.
EXAM_MARK_WEIGHTS = {
    CLASS_1_SPLIT: 1 / 3,
    CLASS_2_PUBLIC_SPLIT: 1 / 6,
    CLASS_3_PUBLIC_SPLIT: 1 / 6,
    CLASS_2_TIMSTOF_SPLIT: 1 / 6,
    CLASS_3_TIMSTOF_SPLIT: 1 / 6,
}


def exam_mark(scores: Mapping[str, float]) -> float | None:
    """The exam mark of a run's MRR@25 by split; None when a split of the five is missing.

    Example: `t1` 0.8335, `t2-public` 0.6110, `t3-public` 0.1952, `t2-timstof` 0.8079, `t3-timstof` 0.2762 give
    0.8335 / 3 + (0.6110 + 0.1952 + 0.8079 + 0.2762) / 6 = 0.5929 (profile `a-written`, run `X-D9`).
    """
    if any(split not in scores for split in EXAM_MARK_WEIGHTS):
        return None
    return sum(weight * scores[split] for split, weight in EXAM_MARK_WEIGHTS.items())




# split; the last is what is left.
TEST_LIKE_SPLIT = "test-like"
TEST_MAKE_UP = {
    # S20, the training structures in mass-error order: 0.092 on Kaggle, 0.467 on `t1`.
    CLASS_1_SPLIT: 0.20,
    # S19, the structure database's candidates in mass-error order: 0.100 on Kaggle, of which class 1 gives
    # 0.20 x 0.2925; 0.2473 on `t2-coconut` (run `TL-MASS-DB`).
    CLASS_2_COCONUT_SPLIT: 0.17,
    # S5, PubChem's candidates alone in profile B's order: 0.018 on Kaggle, of which the two cells above give 0.003
    # (a PubChem twin of a database structure); 0.2355 on `t2-far-pubchem` (the kept pools of run `TL-S9`, PubChem's
    # candidates alone).
    FAR_PUBCHEM_ONLY_SPLIT: 0.07,
    FAR_CLASS_3_SPLIT: 0.56,
}


def score_like_the_test(scores: Mapping[str, float]) -> float | None:
    """The test-like score of a run's MRR@25 by split; None when one of its four splits is missing.

    Example: `t1` 0.8633, `t2-coconut` 0.5358, `t2-far-pubchem` 0.1043 and `t3-far` 0.0305 give
    0.20 x 0.8633 + 0.17 x 0.5358 + 0.07 x 0.1043 + 0.56 x 0.0305 = 0.288 (S9's profile, run `TL-S9`; 0.294 on
    Kaggle).
    """
    if any(split not in scores for split in TEST_MAKE_UP):
        return None
    return sum(weight * scores[split] for split, weight in TEST_MAKE_UP.items())


DESCRIPTIONS = {
    CLASS_1_SPLIT: "like class 1: a tuning structure's spectra of one source, its other sources' in the library",
    CLASS_1_OWN_SPLIT: "like class 1: t1 without the mirror copies of each molecule's own query spectra",
    CLASS_2_PUBLIC_SPLIT: "like class 2: a tuning structure of the public sources, a candidate without spectra",
    CLASS_2_TIMSTOF_SPLIT: "like class 2: a tuning structure the organizer measured, a candidate without spectra",
    CLASS_3_PUBLIC_SPLIT: "like class 3: a tuning structure of the public sources, in no database",
    CLASS_3_TIMSTOF_SPLIT: "like class 3: a tuning structure the organizer measured, in no database",
    PUBCHEM_ONLY_PUBLIC_SPLIT: "like class 2 only PubChem holds: t3-public with the true structure left in PubChem",
    PUBCHEM_ONLY_TIMSTOF_SPLIT: "like class 2 only PubChem holds: t3-timstof with the true structure left in PubChem",
    CLASS_2_COCONUT_SPLIT: "like the test's class 2: a tuning structure of the public sources that COCONUT holds too",
    FAR_CLASS_3_SPLIT: "like the test's class 3: a tuning structure unlike every other of the library, in no database",
    FAR_PUBCHEM_ONLY_SPLIT: "like a structure only PubChem holds: t3-far with the true structure left in PubChem",
    SELECTOR_PUBLIC_SPLIT: "selector pools: a public tuning structure on no cell, left in PubChem alone",
    SELECTOR_TIMSTOF_SPLIT: "selector pools: a structure the organizer measured, on no cell, left in PubChem alone",
}


class TuningExamSplitter:
    """Builds the tuning exam's splits from P2's split: the library and the candidates without the validation
    structures, which is what the networks trained on."""

    def __init__(
        self,
        connectivity_keyer: ConnectivityKeyer,
        config: TuningExamConfig,
        network_adducts: Collection[str] = tuple(TEST_ADDUCTS),
        organizer_sources: Sequence[str] = ORGANIZER_SOURCES,
        twin_tolerance_ppm: float = 1.0,
        structure_fingerprinter: StructureFingerprinter | None = None,
        mirror_copy_finder: MirrorCopyFinder | None = None,
    ):
        self.connectivity_keyer = connectivity_keyer
        # Finds the far structures; only `t3-far` and `t2-far-pubchem` need one.
        self.structure_fingerprinter = structure_fingerprinter
        # Finds the mirror copies of a molecule's query spectra; only `t1-own` needs one.
        self.mirror_copy_finder = mirror_copy_finder
        self.config = config
        # The adducts the networks read: the tuning structures were drawn among the structures with such a spectrum.
        self.network_adducts = network_adducts
        self.organizer_sources = organizer_sources
        self.twin_tolerance_ppm = twin_tolerance_ppm

    def tuning_structure_keys(
        self, training_structures: pd.DataFrame, adducts: np.ndarray, library_rows: np.ndarray
    ) -> np.ndarray:
        """The `inchikey14` of the tuning structures, as the networks' trainers drew them: among the structures with
        a spectrum of a network adduct at `library_rows`, by the same share and seed."""
        rows = np.sort(np.asarray(library_rows))
        rows = rows[np.isin(adducts[rows], list(self.network_adducts))]
        keys, codes = np.unique(training_structures[STRUCTURE_KEY].to_numpy()[rows], return_inverse=True)
        return keys[tuning_structures(codes, self.config.tuning_share, self.config.tuning_seed)]

    def split(
        self,
        training_structures: pd.DataFrame,
        adducts: np.ndarray,
        structure_table: pd.DataFrame,
        without_validation: ValidationSplit,
        names: Sequence[str] = TUNING_SPLITS,
    ) -> list[ValidationSplit]:
        """The splits called `names`. `training_structures` is the repository's one row per training spectrum,
        `adducts` each row's adduct, `structure_table` the training structures with their masses, and
        `without_validation` P2's split. Raises ValueError for an unknown name or a split without molecules."""
        unknown = [name for name in names if name not in EXAM_SPLITS]
        if unknown:
            raise ValueError(f"unknown tuning split {unknown[0]!r}: use {', '.join(EXAM_SPLITS)}")
        library_rows = np.sort(np.asarray(without_validation.library_rows))
        self._without_validation = without_validation
        self._training_keys = training_structures[STRUCTURE_KEY].to_numpy()
        library = training_structures.loc[library_rows]
        tuning_keys = self.tuning_structure_keys(training_structures, adducts, library_rows)
        is_tuning = library[STRUCTURE_KEY].isin(set(tuning_keys)).to_numpy()
        tuning = library[is_tuning]
        # A molecule's spectra are of the adducts the networks read: the test has no other.
        readable = np.isin(adducts[tuning.index.to_numpy()], list(self.network_adducts))
        # The draws of the sources and spectra don't depend on which splits are asked for.
        generator = np.random.default_rng([self.config.seed, len(TUNING_SPLITS)])

        # Each tuning structure's molecule: its spectra of one source. The organizer's source when it has one (the
        # test's instrument), otherwise one of its sources drawn at random.
        query_source, query_rows, source_counts = {}, {}, {}
        for key, group in tuning[readable].groupby(STRUCTURE_KEY, sort=True):
            sources = sorted(group[SOURCE].unique())
            organizer = [source for source in sources if source in self.organizer_sources]
            source = organizer[0] if organizer else str(generator.choice(sources))
            rows = group.index.to_numpy()[(group[SOURCE] == source).to_numpy()]
            if len(rows) > self.config.max_spectra:
                rows = np.sort(generator.choice(rows, size=self.config.max_spectra, replace=False))
            query_source[key], query_rows[key] = source, rows
        for key, group in tuning.groupby(STRUCTURE_KEY, sort=True):
            source_counts[key] = group[SOURCE].nunique()

        public = [key for key in query_rows if query_source[key] not in self.organizer_sources]
        by_split = {
            CLASS_1_SPLIT: [key for key in query_rows if source_counts[key] >= 2],
            CLASS_2_PUBLIC_SPLIT: public,
            CLASS_2_TIMSTOF_SPLIT: [key for key in query_rows if query_source[key] in self.organizer_sources],
        }
        splits = []
        sorted_structure_table = mass_sorted_structures(structure_table)
        sorted_candidate_db = mass_sorted_structures(without_validation.candidate_database)
        if any(name in SELECTOR_SPLITS for name in names):
            organizer = by_split[CLASS_2_TIMSTOF_SPLIT]
            off_cells = self._off_cells(
                public + organizer,
                by_split,
                public,
                library,
                structure_table,
                query_rows,
                sorted_structure_table=sorted_structure_table,
            )
            by_split[SELECTOR_PUBLIC_SPLIT] = [key for key in public if key in off_cells]
            by_split[SELECTOR_TIMSTOF_SPLIT] = [key for key in organizer if key in off_cells]
        for name in names:
            built_as = BUILT_AS.get(name, name)
            molecules_of = SAME_MOLECULES_AS.get(built_as, built_as)
            if molecules_of == CLASS_2_COCONUT_SPLIT and molecules_of not in by_split:
                by_split[molecules_of] = self._held_by_the_external_database(public, without_validation)
            if molecules_of == FAR_CLASS_3_SPLIT and molecules_of not in by_split:
                by_split[molecules_of] = self.far_structure_keys(public, library)
            keys = by_split[molecules_of]
            if not keys:
                raise ValueError(f"no tuning structure for the split {name!r}")
            cap = SELECTOR_SPLIT_MOLECULES.get(name, self.config.molecules)
            if name in SELECTOR_SPLITS:
                if cap is not None and len(keys) > cap:
                    drawn = np.random.default_rng([self.config.seed, MOLECULE_DRAW[name]])
                    keys = sorted(drawn.choice(keys, size=cap, replace=False).tolist())
            elif len(keys) > self.config.molecules:
                drawn = np.random.default_rng([self.config.seed, MOLECULE_DRAW[molecules_of]])
                keys = sorted(drawn.choice(keys, size=self.config.molecules, replace=False).tolist())
            split = self._split(
                built_as,
                keys,
                query_source,
                query_rows,
                library,
                structure_table,
                without_validation,
                sorted_structure_table=sorted_structure_table,
                sorted_candidate_db=sorted_candidate_db,
            )
            if name == CLASS_1_OWN_SPLIT:
                split = self._without_mirror_copies(
                    split, structure_table, sorted_structure_table=sorted_structure_table
                )
            elif name != built_as:
                split = split.model_copy(
                    update={
                        "name": name,
                        "description": f"{name}, {DESCRIPTIONS[name]} ({len(keys)} tuning structures)",
                        "pubchem_holds_solutions": True,
                    }
                )
            splits.append(split)
        return splits

    def far_structure_keys(self, keys: Sequence[str], library: pd.DataFrame) -> list[str]:
        if self.structure_fingerprinter is None:
            raise ValueError("the far splits need a structure fingerprinter")
        structures = library.drop_duplicates(STRUCTURE_KEY)
        library_smiles = structures[SMILES].astype(str).tolist()
        position = {key: number for number, key in enumerate(structures[STRUCTURE_KEY])}
        fp_tool = self.structure_fingerprinter
        far: list[str] = []
        if (
            isinstance(fp_tool, StructureFingerprinter)
            and type(fp_tool).similarities is StructureFingerprinter.similarities
        ):
            from rdkit import DataStructs

            reference_fps = [fp_tool.fingerprint(smiles) for smiles in library_smiles]
            readable = [pos for pos, fp in enumerate(reference_fps) if fp is not None]
            readable_fps = [reference_fps[pos] for pos in readable]
            readable_slot = {pos: slot for slot, pos in enumerate(readable)}
            for key in keys:
                own_pos = position[key]
                q_fp = reference_fps[own_pos]
                if q_fp is not None and readable_fps:
                    sims = DataStructs.BulkTanimotoSimilarity(q_fp, readable_fps)
                    slot = readable_slot.get(own_pos)
                    if slot is not None:
                        sims[slot] = 0.0
                    largest = max(sims)
                else:
                    largest = 0.0
                if largest < self.config.far_similarity:
                    far.append(key)
            return far
        for start in range(0, len(keys), FAR_CHUNK):
            chunk = list(keys[start : start + FAR_CHUNK])
            own = [position[key] for key in chunk]
            similarities = fp_tool.similarities([library_smiles[number] for number in own], library_smiles)
            similarities[np.arange(len(chunk)), own] = 0.0
            largest = similarities.max(axis=1)
            far.extend(
                key for key, similarity in zip(chunk, largest, strict=True) if similarity < self.config.far_similarity
            )
        return far

    def _off_cells(
        self,
        keys: Sequence[str],
        by_split: dict[str, list[str]],
        public: Sequence[str],
        library: pd.DataFrame,
        structure_table: pd.DataFrame,
        query_rows: dict[str, np.ndarray],
        *,
        sorted_structure_table: MassSortedStructures | None = None,
    ) -> set[str]:
        cells: set[str] = set()
        cell_size = TuningExamConfig().molecules
        for cell in SELECTOR_CELLS:
            if cell == CLASS_2_COCONUT_SPLIT:
                if cell not in by_split:
                    by_split[cell] = self._held_by_the_external_database(public, self._without_validation)
                cell_keys = by_split[cell]
            elif cell == FAR_CLASS_3_SPLIT:
                if cell not in by_split:
                    by_split[cell] = self.far_structure_keys(public, library)
                cell_keys = by_split[cell]
            else:
                cell_keys = by_split[cell]
            if len(cell_keys) > cell_size:
                drawn = np.random.default_rng([self.config.seed, MOLECULE_DRAW[cell]])
                cell_keys = sorted(drawn.choice(cell_keys, size=cell_size, replace=False).tolist())
            cells |= set(cell_keys)
        smiles_of = {key: str(library.loc[query_rows[key][0], SMILES]) for key in keys if key in query_rows}
        cell_connectivity = {self.connectivity_keyer.key(smiles_of[key]) for key in cells if key in smiles_of} - {None}
        mass_of = dict(zip(structure_table[STRUCTURE_KEY], structure_table[EXACT_MASS], strict=True))
        sorted_table = (
            sorted_structure_table if sorted_structure_table is not None else mass_sorted_structures(structure_table)
        )
        kept = set()
        for key in keys:
            if key in cells or key not in smiles_of:
                continue
            smi = smiles_of[key]
            connectivity_key = self.connectivity_keyer.key(smi)
            if connectivity_key is None or connectivity_key in cell_connectivity:
                continue
            mass = float(mass_of[key])
            sig = heavy_atom_signature(smi)
            twins = structures_keyed_as(
                self.connectivity_keyer,
                structure_table,
                {connectivity_key},
                [mass],
                self.twin_tolerance_ppm,
                sorted_index=sorted_table,
                target_signatures=({sig} if sig is not None else None),
            )
            if twins - {key}:
                continue
            kept.add(key)
        return kept

    def _without_mirror_copies(
        self,
        class_1: ValidationSplit,
        structure_table: pd.DataFrame,
        *,
        sorted_structure_table: MassSortedStructures | None = None,
    ) -> ValidationSplit:
        """`t1-own` from `t1`: for each molecule, the library spectra of its structure and of its tautomer twins that
        are a mirror copy of one of its query spectra leave (the twins too: the scorer compares by connectivity key).
        A copy is always a spectrum of the molecule's own structure, so leaving it out of the one library takes from
        any other molecule only an analog, as `t1` does with the molecule's own source. A molecule left with no
        reference spectrum stays, and is named in `without_references`."""
        if self.mirror_copy_finder is None:
            raise ValueError(f"the split {CLASS_1_OWN_SPLIT!r} needs a mirror copy finder")
        library_rows = np.asarray(class_1.library_rows)
        library_keys = self._training_keys[library_rows]
        mass_of = dict(zip(structure_table[STRUCTURE_KEY], structure_table[EXACT_MASS], strict=True))
        sorted_table = (
            sorted_structure_table if sorted_structure_table is not None else mass_sorted_structures(structure_table)
        )
        reference_rows = {}
        for molecule_id, key in class_1.true_structure_keys.items():
            family = {key}
            sol_smi = class_1.solution[molecule_id]
            connectivity_key = self.connectivity_keyer.key(sol_smi)
            if connectivity_key is not None and key in mass_of:
                sig = heavy_atom_signature(sol_smi)
                family |= structures_keyed_as(
                    self.connectivity_keyer,
                    structure_table,
                    {connectivity_key},
                    [float(mass_of[key])],
                    self.twin_tolerance_ppm,
                    sorted_index=sorted_table,
                    target_signatures=({sig} if sig is not None else None),
                )
            reference_rows[molecule_id] = library_rows[np.isin(library_keys, list(family))].tolist()
        copies = self.mirror_copy_finder.mirror_copies(class_1.molecule_rows, reference_rows)
        leaving = set().union(*copies.values()) if copies else set()
        without_references = tuple(
            molecule_id
            for molecule_id, rows in reference_rows.items()
            if rows and len(copies.get(molecule_id, ())) == len(rows)
        )
        description = DESCRIPTIONS[CLASS_1_OWN_SPLIT]
        return class_1.model_copy(
            update={
                "name": CLASS_1_OWN_SPLIT,
                "description": f"{CLASS_1_OWN_SPLIT}, {description} ({len(class_1.solution)} tuning structures; "
                f"{len(leaving)} mirror copies left out, of {sum(bool(rows) for rows in copies.values())} molecules; "
                f"{len(without_references)} left with no reference spectrum)",
                "library_rows": library_rows[~np.isin(library_rows, sorted(leaving))],
                "without_references": without_references,
            }
        )

    @staticmethod
    def _held_by_the_external_database(keys: Sequence[str], without_validation: ValidationSplit) -> list[str]:
        """Of `keys`, the structures the external database holds too; none when the run has no external database."""
        database = without_validation.candidate_database
        if IN_EXTERNAL not in database.columns:
            return []
        held = set(database.loc[database[IN_EXTERNAL].to_numpy(dtype=bool), STRUCTURE_KEY])
        return [key for key in keys if key in held]

    def _split(
        self,
        name: str,
        keys: Sequence[str],
        query_source: dict[str, str],
        query_rows: dict[str, np.ndarray],
        library: pd.DataFrame,
        structure_table: pd.DataFrame,
        without_validation: ValidationSplit,
        *,
        sorted_structure_table: MassSortedStructures | None = None,
        sorted_candidate_db: MassSortedStructures | None = None,
    ) -> ValidationSplit:
        molecule_rows, solution, true_structure_keys = {}, {}, {}
        for number, key in enumerate(keys):
            # Opaque ids, so nothing downstream can read the answer from an id.
            molecule_id = f"tun_{number:04d}"
            molecule_rows[molecule_id] = tuple(int(row) for row in query_rows[key])
            solution[molecule_id] = str(library.loc[query_rows[key][0], SMILES])
            true_structure_keys[molecule_id] = str(key)

        library_keys = library[STRUCTURE_KEY].to_numpy()
        if name == CLASS_1_SPLIT:
            # Every spectrum of the molecule's structure from the molecule's own source leaves: a second spectrum of
            # the same measurement series would be found at once. Its other sources' spectra stay.
            sources = library[SOURCE].to_numpy()
            source_of = pd.Series(library_keys).map({key: query_source[key] for key in keys}).to_numpy()
            leaves = sources == source_of
            protocol = NoveltyProtocol.P1
        else:
            # Every spectrum of the molecule's structure leaves, and of its tautomer twins: the scorer compares by
            # connectivity key, so a twin with spectra would make the molecule class 1.
            connectivity_keys = {self.connectivity_keyer.key(smiles) for smiles in solution.values()} - {None}
            mass_of = dict(zip(structure_table[STRUCTURE_KEY], structure_table[EXACT_MASS], strict=True))
            masses = [float(mass_of[key]) for key in keys]
            target_sigs = signatures_for_smiles(solution.values())
            twins = structures_keyed_as(
                self.connectivity_keyer,
                structure_table,
                connectivity_keys,
                masses,
                self.twin_tolerance_ppm,
                sorted_index=sorted_structure_table,
                target_signatures=target_sigs,
            )
            leaves = np.isin(library_keys, list(set(keys) | twins))
            protocol = NoveltyProtocol.P2
        candidate_database = without_validation.candidate_database
        if name in IN_NO_DATABASE or name in SELECTOR_SPLITS:
            # The structures leave the candidates too, with their twins in the whole database, external ones included.
            database_twins = structures_keyed_as(
                self.connectivity_keyer,
                candidate_database,
                connectivity_keys,
                masses,
                self.twin_tolerance_ppm,
                sorted_index=sorted_candidate_db,
                target_signatures=target_sigs,
            )
            in_no_database = candidate_database[STRUCTURE_KEY].isin(set(keys) | twins | database_twins).to_numpy()
            candidate_database = candidate_database[~in_no_database]
            protocol = NoveltyProtocol.P3
        return ValidationSplit(
            protocol=protocol,
            name=name,
            description=f"{name}, {DESCRIPTIONS[name]} ({len(keys)} tuning structures)",
            molecule_rows=molecule_rows,
            solution=solution,
            true_structure_keys=true_structure_keys,
            library_rows=library.index.to_numpy()[~leaves],
            candidate_database=candidate_database,
            pubchem_holds_solutions=name not in IN_NO_DATABASE,
        )
