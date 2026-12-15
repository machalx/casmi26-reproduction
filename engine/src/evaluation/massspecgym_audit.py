
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository, pubchem_members
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_table import EXACT_MASS, structure_table
from src.chem.adduct import TEST_ADDUCTS
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.mass import exact_mass
from src.common.content_hash import file_sha256
from src.evaluation.added_catalog import held_out_keys, held_out_structures
from src.evaluation.datamodels import TuningExamConfig
from src.evaluation.tuning_exam import FAR_CLASS_3_SPLIT, TuningExamSplitter
from src.evaluation.validation_split import (
    DEFAULT_HELD_OUT_SOURCE,
    NoveltyProtocol,
    NoveltySplitter,
    structures_keyed_as,
)
from src.spectra.repository.competition_data_repository import (
    ADDUCT,
    INSTRUMENT,
    INTENSITIES,
    MZS,
    PRECURSOR_MZ,
    SMILES,
    SOURCE,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)
from src.spectra.repository.massspecgym_repository import (
    DEPOSITED_ENERGY,
    FOLD,
    FOLDS,
    MASSSPECGYM_REVISION,
    MASSSPECGYM_SHA256,
    MASSSPECGYM_URL,
    MassSpecGymRepository,
)
from src.spectra.same_measurement import SameMeasurementRule, peak_agreement

AUDIT_VERSION = 1
ROWS_FILE = "massspecgym_rows.parquet"
# The cosines at which the count of copies is also reported, to show how much the rule's threshold decides.
SENSITIVITY_COSINES = (0.9, 0.95, 0.99, 0.999)
TRAINING_ROW = "training_row"
TRAINING_SOURCE = "training_source"
BEST_COSINE = "best_cosine"
COPY_COSINE = "copy_cosine"


def _compare_group(job: tuple[list, list, SameMeasurementRule]) -> list[tuple[int, int, float, float, str]]:
    """For each MassSpecGym spectrum of one structure and adduct: the training row it agrees with best, that best
    cosine, the best cosine among the training spectra the rule's precursor and peak checks admit (NaN when none),
    and the best row's source."""
    queries, references, rule = job
    results = []
    for row, mzs, intensities, precursor in queries:
        best_row, best_cosine, copy_cosine, best_source = -1, -1.0, np.nan, ""
        for reference_row, reference_mzs, reference_intensities, reference_precursor, source in references:
            cosine, found = peak_agreement(mzs, intensities, reference_mzs, reference_intensities, rule.peak_tolerance)
            if cosine > best_cosine:
                best_row, best_cosine, best_source = reference_row, cosine, source
            if found == 1.0 and abs(reference_precursor - precursor) <= rule.precursor_tolerance:
                copy_cosine = cosine if np.isnan(copy_cosine) else max(copy_cosine, cosine)
        results.append((row, best_row, best_cosine, copy_cosine, best_source))
    return results


def training_matches(
    massspecgym: pd.DataFrame, train_path: Path, rule: SameMeasurementRule, workers: int = 1
) -> pd.DataFrame:
    """For each MassSpecGym spectrum (a row of `MassSpecGymRepository.read`), its best training spectrum of the same
    deposited structure key and adduct: `training_row` (-1 when the training file has none), `best_cosine`,
    `copy_cosine` (see `_compare_group`) and `training_source`. Indexed like `massspecgym`."""
    queries: dict[tuple[str, str], list] = defaultdict(list)
    for row, key, adduct, mzs, intensities, precursor in zip(
        range(len(massspecgym)),
        massspecgym[STRUCTURE_KEY],
        massspecgym[ADDUCT],
        massspecgym[MZS],
        massspecgym[INTENSITIES],
        massspecgym[PRECURSOR_MZ],
        strict=True,
    ):
        queries[(key, adduct)].append((row, mzs, intensities, precursor))
    references: dict[tuple[str, str], list] = defaultdict(list)
    parquet = pq.ParquetFile(train_path)
    first_row = 0
    columns = [STRUCTURE_KEY, ADDUCT, PRECURSOR_MZ, MZS, INTENSITIES, SOURCE]
    for group in range(parquet.num_row_groups):
        table = parquet.read_row_group(group, columns=columns).to_pydict()
        for offset, (key, adduct, precursor, mzs, intensities, source) in enumerate(
            zip(*(table[column] for column in columns), strict=True)
        ):
            if (key, adduct) in queries and mzs:
                references[(key, adduct)].append(
                    (first_row + offset, np.asarray(mzs), np.asarray(intensities), precursor, source)
                )
        first_row += len(table[STRUCTURE_KEY])
    jobs = [(queries[pair], group, rule) for pair, group in references.items()]
    if workers > 1:
        with Pool(workers) as pool:
            parts = pool.map(_compare_group, jobs, chunksize=16)
    else:
        parts = [_compare_group(job) for job in jobs]
    matches = pd.DataFrame(
        {
            TRAINING_ROW: np.full(len(massspecgym), -1, dtype=np.int64),
            BEST_COSINE: np.full(len(massspecgym), np.nan),
            COPY_COSINE: np.full(len(massspecgym), np.nan),
            TRAINING_SOURCE: pd.Series([None] * len(massspecgym), dtype=object),
        },
        index=massspecgym.index,
    )
    found = [result for part in parts for result in part]
    if found:
        rows, best_rows, best_cosines, copy_cosines, sources = zip(*found, strict=True)
        positions = np.asarray(rows)
        matches.iloc[positions, 0] = best_rows
        matches.iloc[positions, 1] = best_cosines
        matches.iloc[positions, 2] = copy_cosines
        matches.iloc[positions, 3] = sources
    return matches


def is_copy(matches: pd.DataFrame, minimum_cosine: float) -> np.ndarray:
    """Whether each MassSpecGym spectrum is the same measurement as a training spectrum, at `minimum_cosine`."""
    return (matches[COPY_COSINE].fillna(-1.0) >= minimum_cosine).to_numpy()


def fold_census(massspecgym: pd.DataFrame, connectivity_keys: Mapping[str, str | None]) -> dict:
    """Spectra, structures, adducts, instruments, collision energies and ion modes, for each fold and for all.
    `connectivity_keys` maps a SMILES to its scorer key."""
    census = {}
    for fold in (*FOLDS, "all"):
        part = massspecgym if fold == "all" else massspecgym[massspecgym[FOLD] == fold]
        energies = part[DEPOSITED_ENERGY]
        charges = [TEST_ADDUCTS[adduct].charge if adduct in TEST_ADDUCTS else 0 for adduct in part[ADDUCT]]
        modes = ["positive" if charge > 0 else "negative" if charge < 0 else "unknown" for charge in charges]
        census[fold] = {
            "spectra": len(part),
            "deposited_keys": int(part[STRUCTURE_KEY].nunique()),
            "connectivity_keys": len({connectivity_keys.get(smiles) for smiles in part[SMILES]} - {None}),
            "adducts": _counts(part[ADDUCT]),
            "instruments": _counts(part[INSTRUMENT].fillna("missing")),
            "ion_modes": _counts(modes),
            "collision_energy": {
                "with_value": int(energies.notna().sum()),
                "missing": int(energies.isna().sum()),
                "distinct_values": int(energies.nunique()),
                "median": float(energies.median()) if energies.notna().any() else None,
                "most_common": {f"{value:g}": int(count) for value, count in energies.value_counts().head(5).items()},
            },
        }
    return census


def _counts(values: Iterable) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def overlap(
    massspecgym: pd.DataFrame,
    matches: pd.DataFrame,
    rule: SameMeasurementRule,
    training_keys: set[str],
    training_pairs: set[tuple[str, str]],
    twin_keys: set[str],
) -> dict:
    """MassSpecGym against the training file, for each fold and for all: structures in both, spectra that are the
    same measurement as a training spectrum, new spectra of known structures, and structures new to the file.
    `training_pairs` are the file's (key, adduct) pairs; `twin_keys` are MassSpecGym keys absent from the file whose
    connectivity key a training structure has (a tautomer or a stereo-free twin)."""
    copies = is_copy(matches, rule.minimum_cosine)
    known = massspecgym[STRUCTURE_KEY].isin(training_keys | twin_keys).to_numpy()
    by_deposited = massspecgym[STRUCTURE_KEY].isin(training_keys).to_numpy()
    pairs = np.array(
        [pair in training_pairs for pair in zip(massspecgym[STRUCTURE_KEY], massspecgym[ADDUCT], strict=True)],
        dtype=bool,
    )
    result = {}
    for fold in (*FOLDS, "all"):
        chosen = np.ones(len(massspecgym), dtype=bool) if fold == "all" else (massspecgym[FOLD] == fold).to_numpy()
        keys = massspecgym[STRUCTURE_KEY].to_numpy()
        known_spectra = chosen & known
        result[fold] = {
            "spectra": int(chosen.sum()),
            "structures_in_training_file": len(set(keys[chosen & by_deposited])),
            "structures_twin_of_a_training_structure": len(set(keys[chosen & ~by_deposited & known])),
            "structures_new_to_training_file": len(set(keys[chosen & ~known])),
            "spectra_of_known_structures": int(known_spectra.sum()),
            "spectra_same_measurement_as_training": int((known_spectra & copies).sum()),
            "new_spectra_of_known_structures": int((known_spectra & ~copies).sum()),
            "new_spectra_of_known_structures_new_adduct": int((known_spectra & ~copies & ~pairs).sum()),
            "spectra_of_new_structures": int((chosen & ~known).sum()),
        }
        result[fold]["share_new_spectra_of_known_structures"] = round(
            result[fold]["new_spectra_of_known_structures"] / max(1, result[fold]["spectra_of_known_structures"]), 4
        )
    known_all = known & ~copies
    result["sensitivity"] = {
        f"{cosine:g}": {
            "spectra_same_measurement_as_training": int((known & is_copy(matches, cosine)).sum()),
            "new_spectra_of_known_structures": int((known & ~is_copy(matches, cosine)).sum()),
        }
        for cosine in SENSITIVITY_COSINES
    }
    result["sensitivity"]["any_peaks_cosine_0.9"] = {
        "new_spectra_of_known_structures": int((known & ~(matches[BEST_COSINE].fillna(-1.0) >= 0.9).to_numpy()).sum())
    }
    sources = matches.loc[known & copies, TRAINING_SOURCE]
    result["copies_by_training_source"] = _counts(sources)
    result["new_spectra_by_instrument"] = _counts(massspecgym.loc[known_all, INSTRUMENT].fillna("missing"))
    return result


def keys_with_a_twin(
    connectivity_keyer: ConnectivityKeyer, structures: pd.DataFrame, reference_table: pd.DataFrame
) -> set[str]:
    """The keys of `structures` (key, SMILES, exact mass) whose connectivity key a structure of `reference_table`
    has under another deposited key: a tautomer, or the same connectivity deposited with another stereo layer."""
    twins = set()
    for key, smiles, mass in zip(structures[STRUCTURE_KEY], structures[SMILES], structures[EXACT_MASS], strict=True):
        connectivity_key = connectivity_keyer.key(smiles)
        if connectivity_key and structures_keyed_as(connectivity_keyer, reference_table, {connectivity_key}, [mass]):
            twins.add(str(key))
    return twins


def held_out_overlap(massspecgym: pd.DataFrame, copies: np.ndarray, keys_by_reason: Mapping[str, set[str]]) -> dict:
    """For each reason a structure is held out (validation, tuning): MassSpecGym's structures that are such a
    structure or its tautomer, their spectra, and how many of those are new (not the same measurement as a training
    spectrum), by fold."""
    result = {}
    for reason, keys in keys_by_reason.items():
        held = massspecgym[STRUCTURE_KEY].isin(keys).to_numpy()
        result[reason] = {
            "structures": int(massspecgym.loc[held, STRUCTURE_KEY].nunique()),
            "spectra": int(held.sum()),
            "new_spectra": int((held & ~copies).sum()),
            "structures_with_a_new_spectrum": int(massspecgym.loc[held & ~copies, STRUCTURE_KEY].nunique()),
            "spectra_by_fold": _counts(massspecgym.loc[held, FOLD]),
        }
    return result


def far_structures_gaining_a_neighbour(
    structure_fingerprinter: StructureFingerprinter,
    far_smiles: Mapping[str, str],
    added_smiles: Mapping[str, str],
    threshold: float,
) -> dict:
    if not far_smiles or not added_smiles:
        return {"far_structures": len(far_smiles), "added_structures": len(added_smiles), "gaining": 0}
    similarities = structure_fingerprinter.similarities(list(far_smiles.values()), list(added_smiles.values()))
    largest = similarities.max(axis=1)
    return {
        "far_structures": len(far_smiles),
        "added_structures": len(added_smiles),
        "gaining": int((largest >= threshold).sum()),
        "largest_similarity_median": round(float(np.median(largest)), 4),
    }


_PROCESS_KEYER: ConnectivityKeyer | None = None


def _connectivity_key(smiles: str) -> str | None:
    global _PROCESS_KEYER
    if _PROCESS_KEYER is None:
        _PROCESS_KEYER = ConnectivityKeyer(cache_size=0)
    return _PROCESS_KEYER.key(smiles)


def connectivity_keys(smiles: Iterable[str], workers: int = 1) -> dict[str, str | None]:
    """The scorer key of each distinct SMILES, computed on `workers` processes."""
    distinct = sorted(set(smiles))
    if workers > 1:
        with Pool(workers) as pool:
            keys = pool.map(_connectivity_key, distinct, chunksize=64)
    else:
        keyer = ConnectivityKeyer(cache_size=0)
        keys = [keyer.key(one) for one in distinct]
    return dict(zip(distinct, keys, strict=True))


def massspecgym_report(
    massspecgym: pd.DataFrame,
    matches: pd.DataFrame,
    keys_of_smiles: Mapping[str, str | None],
    training_structures: pd.DataFrame,
    training_adducts: np.ndarray,
    training_table: pd.DataFrame,
    connectivity_keyer: ConnectivityKeyer,
    structure_fingerprinter: StructureFingerprinter,
    core_keys: set[str],
    pubchem_path: Path | None,
    held_out: Mapping[str, pd.DataFrame],
    library_keys: set[str],
    far_smiles: Mapping[str, str],
    rule: SameMeasurementRule,
    far_similarity: float,
) -> tuple[dict, pd.DataFrame]:
    """The audit's counts, and one row per MassSpecGym spectrum with what the audit decided about it. `held_out`
    names the held-out structures by reason (key and SMILES), `library_keys` the structures with a spectrum in P2's
    library, `far_smiles` the far tuning structures, `core_keys` the structure database's keys and `pubchem_keys`
    `pubchem_path` PubChem's table (None: not read)."""
    training_keys = set(training_structures[STRUCTURE_KEY])
    training_pairs = set(zip(training_structures[STRUCTURE_KEY], training_adducts, strict=True))
    msg_table = massspecgym.drop_duplicates(STRUCTURE_KEY)[[STRUCTURE_KEY, SMILES]].reset_index(drop=True)
    msg_table[EXACT_MASS] = [exact_mass(smiles) or np.nan for smiles in msg_table[SMILES]]
    msg_table = msg_table.dropna(subset=[EXACT_MASS])
    absent = msg_table[~msg_table[STRUCTURE_KEY].isin(training_keys)]
    twins = keys_with_a_twin(connectivity_keyer, absent, training_table)
    new_structures = absent[~absent[STRUCTURE_KEY].isin(twins)]
    copies = is_copy(matches, rule.minimum_cosine)
    held_keys = {
        reason: held_out_keys(connectivity_keyer, msg_table, structures) for reason, structures in held_out.items()
    }
    new_keys = set(new_structures[STRUCTURE_KEY])
    in_core = new_keys & core_keys
    pubchem_keys = pubchem_members(pubchem_path, new_keys) if pubchem_path is not None else None
    report = {
        "audit_version": AUDIT_VERSION,
        "rule": rule.model_dump(),
        "census": fold_census(massspecgym, keys_of_smiles),
        "overlap": overlap(massspecgym, matches, rule, training_keys, training_pairs, twins),
        "new_structures": {
            "total": len(new_keys),
            "in_structure_database": len(in_core),
            "in_pubchem": len(new_keys & pubchem_keys) if pubchem_keys is not None else None,
            "in_neither": len(new_keys - in_core - pubchem_keys) if pubchem_keys is not None else None,
            "validation_or_tuning": len(new_keys & set().union(*held_keys.values())),
        },
        "held_out": held_out_overlap(massspecgym, copies, held_keys),
    }
    excluded = set().union(*held_keys.values()) | library_keys
    added = msg_table[~msg_table[STRUCTURE_KEY].isin(excluded)]
    report["far_tuning_structures"] = far_structures_gaining_a_neighbour(
        structure_fingerprinter, far_smiles, dict(zip(added[STRUCTURE_KEY], added[SMILES], strict=True)), far_similarity
    )
    held_reason = pd.Series(None, index=massspecgym.index, dtype=object)
    for reason, keys in held_keys.items():
        held_reason[massspecgym[STRUCTURE_KEY].isin(keys).to_numpy() & held_reason.isna().to_numpy()] = reason
    rows = pd.DataFrame(
        {
            "identifier": massspecgym["identifier"].to_numpy(),
            STRUCTURE_KEY: massspecgym[STRUCTURE_KEY].to_numpy(),
            "connectivity_key": [keys_of_smiles.get(smiles) for smiles in massspecgym[SMILES]],
            "known_structure": massspecgym[STRUCTURE_KEY].isin(training_keys | twins).to_numpy(),
            "same_measurement": copies,
            TRAINING_ROW: matches[TRAINING_ROW].to_numpy(),
            BEST_COSINE: matches[BEST_COSINE].to_numpy(),
            COPY_COSINE: matches[COPY_COSINE].to_numpy(),
            TRAINING_SOURCE: matches[TRAINING_SOURCE].to_numpy(),
            "held_out_as": held_reason.to_numpy(),
        }
    )
    return report, rows


def audited_massspecgym(
    massspecgym_repository: MassSpecGymRepository,
    competition: CompetitionDataRepository,
    structure_database: StructureDatabaseRepository,
    pubchem: PubchemStructureRepository | None,
    connectivity_keyer: ConnectivityKeyer,
    structure_fingerprinter: StructureFingerprinter,
    rule: SameMeasurementRule,
    workers: int = 1,
    source: str = DEFAULT_HELD_OUT_SOURCE,
    exam: TuningExamConfig | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Read every input, check MassSpecGym's file is the pinned one, and audit it (`massspecgym_report`). The held-out
    structures are P2's validation structures of `source` and the tuning exam's; the far ones are `t3-far`'s."""
    exam = exam or TuningExamConfig()
    massspecgym_sha256 = file_sha256(massspecgym_repository.path)
    if massspecgym_sha256 != MASSSPECGYM_SHA256:
        raise ValueError(f"{massspecgym_repository.path} is not the pinned MassSpecGym file ({MASSSPECGYM_URL})")
    massspecgym = massspecgym_repository.read()
    training_structures = competition.read_training_structures()
    adducts = competition.read_training_adducts()
    training_table = structure_table(training_structures)
    external = structure_database.load() if structure_database.exists() else None
    keys_of_smiles = connectivity_keys(massspecgym[SMILES], workers)
    matches = training_matches(massspecgym, competition.train_path, rule, workers)
    without_validation = NoveltySplitter(connectivity_keyer, source).split(
        training_structures, training_table, [NoveltyProtocol.P2], external
    )[NoveltyProtocol.P2]
    splitter = TuningExamSplitter(connectivity_keyer, exam, structure_fingerprinter=structure_fingerprinter)
    tuning_keys = splitter.tuning_structure_keys(training_structures, adducts, without_validation.library_rows)
    held_out = held_out_structures(without_validation, training_table, set(tuning_keys))
    (far_split,) = splitter.split(training_structures, adducts, training_table, without_validation, [FAR_CLASS_3_SPLIT])
    far_smiles = {key: far_split.solution[molecule] for molecule, key in far_split.true_structure_keys.items()}
    library_keys = set(training_structures[STRUCTURE_KEY].iloc[without_validation.library_rows])
    report, rows = massspecgym_report(
        massspecgym,
        matches,
        keys_of_smiles,
        training_structures,
        adducts,
        training_table,
        connectivity_keyer,
        structure_fingerprinter,
        set(external[STRUCTURE_KEY]) if external is not None else set(),
        pubchem.path if pubchem is not None and pubchem.exists() else None,
        held_out,
        library_keys,
        far_smiles,
        rule,
        exam.far_similarity,
    )
    inputs = {
        "training_sha256": file_sha256(competition.train_path),
        "structure_table_sha256": structure_database.content_hash(),
        "massspecgym_sha256": massspecgym_sha256,
        "massspecgym_revision": MASSSPECGYM_REVISION,
        "held_out_source": source,
        "tuning_structures": len(tuning_keys),
        "validation_structures": len(held_out["validation"]),
    }
    return {**report, **inputs, "inputs": inputs}, rows


def save_rows(rows: pd.DataFrame, path: Path, inputs: Mapping) -> None:
    """Write the audit's row table with the inputs it was computed from in its metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(rows, preserve_index=False)
    metadata = {
        b"audit_version": str(AUDIT_VERSION).encode(),
        b"training_sha256": str(inputs["training_sha256"]).encode(),
        b"massspecgym_sha256": str(inputs["massspecgym_sha256"]).encode(),
    }
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="zstd")
