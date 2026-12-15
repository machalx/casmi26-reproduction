"""Memory-lean, columnar loading, scoring, and ranking for `selector validate` and `selector validate-batch`."""

import math
import multiprocessing
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.candidates.datamodels import (
    FittedSelector,
    PoolGroupName,
    SelectorForm,
    TowersTerm,
    World,
    WorldPrior,
)
from src.candidates.documented_structures import DocumentationReader, DocumentedStructures
from src.candidates.peak_reader import PeakReaderNetwork, reader_scores
from src.candidates.pool_selector import SelectorOrderer, selector_units, world_shift
from src.candidates.round_trip_place_scorer import ROUND_TRIP_PLACE_SCALE
from src.candidates.selector_features import (
    ANALOG_TERM,
    DECODER_TERM,
    DOCUMENTATION_TERM,
    EXTRA_TERM_FIELDS,
    FRAGMENTS_TERM,
    INDEXED_TERM_FIELDS,
    KINDS,
    LOG_PROBABILITY_SCORES,
    OUTSIDE_SOURCE_GROUPS,
    POOL_FEATURE_NAMES,
    POOL_SCORES,
    PRODUCT_TERM_FIELDS,
    STANDING_ROW_TERMS,
    TOWERS_TERM,
    ConstantTerms,
    TermsOrder,
    extra_term_columns,
    paid_penalties,
    reciprocal_ranks_in,
    standardized_terms,
    standing_row_columns,
)
from src.candidates.selector_fit import LabelledPool
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.formula import smiles_formula
from src.evaluation.pool_funnel import MASKED_GROUPS, absent_connectivity_keys
from src.evaluation.repository.kept_pool_repository import (
    GROUP_SEPARATOR,
    MANIFEST_FILE,
    MOLECULES_FILE,
    POOL_FILE,
    KeptPoolRepository,
)
from src.evaluation.repository.run_trace_repository import RunTraceRepository
from src.evaluation.selector_analog_term import AnalogTerm
from src.evaluation.selector_documentation import true_structures_undocumented
from src.evaluation.selector_reading import (
    RememberingKeyer,
    SelectorPool,
    read_world,
)
from src.evaluation.submission import TOP_K

# Compact uint8 encoding of `World` for vectorized candidate_world / world_shift lookups.
_WORLD_LIST: tuple[World, ...] = (World.REFERENCES, World.DATABASE, World.PUBCHEM, World.NOWHERE)
_WORLD_TO_ID: dict[World, int] = {w: i for i, w in enumerate(_WORLD_LIST)}
_KIND_OF_WORLD_ID = np.array(
    [
        KINDS.index(World.DATABASE),  # REFERENCES -> database
        KINDS.index(World.DATABASE),  # DATABASE -> database
        KINDS.index(World.PUBCHEM),  # PUBCHEM -> pubchem
        KINDS.index(World.NOWHERE),  # NOWHERE -> nowhere
    ],
    dtype=np.int64,
)
_GROUP_VALUES: dict[str, PoolGroupName] = {g.value: g for g in PoolGroupName}


class CompactReadMolecule:
    """Lightweight `__slots__` replacement for `ReadMolecule` (no Pydantic `PooledCandidate` objects)."""

    __slots__ = (
        "absent",
        "dropped",
        "fold_name",
        "guard_leads",
        "label",
        "library_score",
        "masked_mask",
        "mass_error_ppm",
        "molecule_id",
        "padding_smiles",
        "padding_structure_keys",
        "padding_submitted_mask",
        "parent_scores",
        "pool_size",
        "run_id",
        "smiles",
        "split",
        "stored_reciprocal_rank",
        "structure_keys",
        "submitted_mask",
        "truth",
        "twin_mask",
        "world",
        "world_ids",
    )

    def __init__(
        self,
        *,
        split: str,
        run_id: str,
        world: World,
        molecule_id: str,
        fold_name: str,
        label: int,
        stored_reciprocal_rank: float | None,
        pool_size: int,
        truth: frozenset[str],
        twin_mask: np.ndarray,
        world_ids: np.ndarray,
        guard_leads: np.ndarray,
        dropped: np.ndarray | None = None,
        masked_mask: np.ndarray | None = None,
        absent: frozenset[str] = frozenset(),
        submitted_mask: np.ndarray | None = None,
        smiles: tuple[str, ...] = (),
        structure_keys: tuple[str, ...] = (),
        mass_error_ppm: np.ndarray | None = None,
        library_score: np.ndarray | None = None,
        padding_structure_keys: tuple[str, ...] = (),
        padding_smiles: tuple[str, ...] = (),
        padding_submitted_mask: np.ndarray | None = None,
        parent_scores: np.ndarray | None = None,
    ):
        self.split = split
        self.run_id = run_id
        self.world = world
        self.molecule_id = molecule_id
        self.fold_name = fold_name
        self.label = label
        self.stored_reciprocal_rank = stored_reciprocal_rank
        self.pool_size = pool_size
        self.truth = truth
        self.twin_mask = twin_mask
        self.world_ids = world_ids
        self.guard_leads = guard_leads
        self.dropped = dropped
        self.masked_mask = masked_mask
        self.absent = absent
        self.submitted_mask = submitted_mask
        self.smiles = smiles
        self.structure_keys = structure_keys
        self.mass_error_ppm = mass_error_ppm
        self.library_score = library_score
        self.padding_structure_keys = padding_structure_keys
        self.padding_smiles = padding_smiles
        self.padding_submitted_mask = padding_submitted_mask
        self.parent_scores = parent_scores


def _parse_groups_cached(text: str | None, cache: dict[str, frozenset[PoolGroupName]]) -> frozenset[PoolGroupName]:
    key = text or ""
    found = cache.get(key)
    if found is None:
        found = frozenset(_GROUP_VALUES[name] for name in key.split(GROUP_SEPARATOR) if name)
        cache[key] = found
    return found


def _float_col(table: pa.Table, name: str, n: int) -> np.ndarray:
    """Extract a nullable float64 Arrow column into a float64 numpy array with NaN for nulls."""
    idx = table.schema.get_field_index(name)
    if idx < 0:
        return np.full(n, np.nan, dtype=np.float64)
    return table.column(idx).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)


def _decoder_shares_numpy(
    decoder_score: np.ndarray,
    decoder_formula_score: np.ndarray,
    group_sets: Sequence[frozenset[PoolGroupName]],
    formula_share: float,
    temperature: float,
    groups_apart: tuple[PoolGroupName, ...],
) -> np.ndarray:
    """Bit-exact numpy equivalent of `DecoderShareOrderer.shares`."""
    n = len(decoder_score)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    formula_vals = np.where(np.isfinite(decoder_formula_score), decoder_formula_score, 0.0)
    values = np.where(np.isfinite(decoder_score), decoder_score - formula_share * formula_vals, np.nan)
    n_apart = len(groups_apart)
    if n_apart == 0:
        softmax_of = np.zeros(n, dtype=np.int64)
    else:
        softmax_of = np.full(n, n_apart, dtype=np.int64)
        for i, gs in enumerate(group_sets):
            if gs:
                for place, grp in enumerate(groups_apart):
                    if grp in gs:
                        softmax_of[i] = place
                        break
    shares = np.zeros(n, dtype=np.float64)
    for softmax in range(n_apart + 1):
        members = softmax_of == softmax
        if not members.any():
            continue
        sub = values[members]
        unanswered = ~np.isfinite(sub)
        if unanswered.all():
            continue
        filled = np.where(unanswered, sub[~unanswered].min() - temperature, sub)
        w = np.exp((filled - filled.max()) / temperature)
        total = float(w.sum())
        if total > 0.0:
            shares[members] = w / total
    return shares


def _fragment_scores_numpy(
    fragment_explanation: np.ndarray,
    group_sets: Sequence[frozenset[PoolGroupName]],
    groups: frozenset[PoolGroupName],
    term: str,
    temperature: float,
) -> np.ndarray:
    """Bit-exact numpy equivalent of `FragmentShareOrderer.scores` with weight=1.0."""
    n = len(fragment_explanation)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    finite = ~np.isnan(fragment_explanation)
    if groups:
        in_grp = np.array([bool(gs & groups) for gs in group_sets], dtype=bool)
        judged = finite & in_grp
    else:
        judged = finite
    if not judged.any():
        return out
    explained = fragment_explanation[judged]
    if term == "plain":
        out[judged] = explained
    else:
        shares = np.exp((explained - explained.max()) / temperature)
        shares /= shares.sum()
        out[judged] = shares
    return out


def _pool_features_numpy(
    world_ids: np.ndarray,
    group_sets: Sequence[frozenset[PoolGroupName]],
    tower: np.ndarray,
    analog: np.ndarray,
    decoder: np.ndarray,
    formula: np.ndarray,
    match: np.ndarray,
) -> np.ndarray:
    """Bit-exact numpy equivalent of `pool_features` (`pool-v1`)."""
    count = len(world_ids)
    if count == 0:
        return np.zeros((0, len(POOL_FEATURE_NAMES)), dtype=np.float64)
    kinds_arr = _KIND_OF_WORLD_ID[world_ids]
    is_pubchem = kinds_arr == KINDS.index(World.PUBCHEM)
    is_nowhere = kinds_arr == KINDS.index(World.NOWHERE)
    is_db = kinds_arr == KINDS.index(World.DATABASE)
    columns: list[np.ndarray] = [
        is_pubchem.astype(np.float64),
        is_nowhere.astype(np.float64),
        np.array([PoolGroupName.EDITS in g for g in group_sets], dtype=np.float64),
        np.array([PoolGroupName.WRITTEN in g for g in group_sets], dtype=np.float64),
        np.array([PoolGroupName.EDITS in g and PoolGroupName.PUBCHEM in g for g in group_sets], dtype=np.float64),
        np.array([len(g) >= 2 for g in group_sets], dtype=np.float64),
    ]
    raw_map = {
        "tower": tower,
        "analog": analog,
        "decoder": decoder,
        "formula": formula,
        "lift": decoder - formula,
        "match": match,
    }
    kinds = (is_db, is_pubchem, is_nowhere)
    for score in POOL_SCORES:
        raw = raw_map[score]
        missing = np.isnan(raw)
        fill = (float(np.nanmin(raw)) - 1.0) if score in LOG_PROBABILITY_SCORES and not missing.all() else 0.0
        values = np.where(missing, fill, raw)
        spread = float(values.std())
        spread = spread if spread > 1e-9 else 1.0
        within_kind = np.zeros(count, dtype=np.float64)
        for members in kinds:
            if members.any():
                within_kind[members] = reciprocal_ranks_in(values[members])
        columns += [
            values,
            missing.astype(np.float64),
            (values - values.mean()) / spread,
            reciprocal_ranks_in(values),
            within_kind,
        ]
    return np.column_stack(columns)


def _needed_pool_columns(
    form: SelectorForm,
    terms_order: TermsOrder,
    towers_term: TowersTerm,
    places_term: TowersTerm | None,
    analog_term: AnalogTerm,
    existing_columns: set[str],
) -> list[str]:
    """Minimal subset of `kept_pool.parquet` columns needed for a split."""
    cols = ["molecule_id", "in_pool", "structure_key", "smiles", "mass_error_ppm", "groups", "library_score"]
    cols.append("analog_score")
    if form == SelectorForm.LINEAR or terms_order.reads_towers or places_term is not None:
        cols.append("tower_score")
    if form == SelectorForm.LINEAR or terms_order.decoder_share is not None:
        cols.extend(["decoder_score", "decoder_formula_score"])
    if form == SelectorForm.LINEAR or terms_order.fragment_share is not None:
        cols.append("fragment_explanation")
    if towers_term == TowersTerm.ROUND_TRIP and places_term == TowersTerm.TOWERS:
        cols.append("round_trip_score")
    if analog_term == AnalogTerm.READER:
        cols.append("reader_analog_score")
    for term in terms_order.extra_terms:
        for col in extra_term_columns(term):
            cols.append(col)
    seen: list[str] = []
    for c in cols:
        if c in existing_columns and c not in seen:
            seen.append(c)
    return seen


def split_structure_keys(kept_repo: KeptPoolRepository, names: Sequence[tuple[str, str]]) -> set[str]:
    """All distinct `structure_key` values across the named `(run_id, split)` kept pools, read column-only."""
    keys: set[str] = set()
    for run_id, split in names:
        path = kept_repo.split_dir(run_id, split) / POOL_FILE
        table = pq.read_table(path, columns=["in_pool", "structure_key"])
        in_pool = table.column("in_pool").to_numpy(zero_copy_only=False).astype(bool, copy=False)
        skeys = table.column("structure_key").to_pylist()
        keys.update(skeys[i] for i in np.flatnonzero(in_pool))
    return keys


def _compute_formula_keys_from_arrays(
    mol_ids: list[str],
    true_smiles_list: list[str],
    pool_smiles_by_mol: dict[str, list[str]],
    padding_smiles_by_mol: dict[str, list[str]],
) -> dict[str, dict[str, str | None]]:
    """Fallback true-formula connectivity keys computation when `RunTraceRepository` lacks a cache."""
    keyer = ConnectivityKeyer(cache_size=None)
    result: dict[str, dict[str, str | None]] = {}
    for mid, t_smiles in zip(mol_ids, true_smiles_list, strict=True):
        formula = smiles_formula(t_smiles)
        keys: dict[str, str | None] = {t_smiles: keyer.key(t_smiles)}
        for s in dict.fromkeys((*pool_smiles_by_mol.get(mid, ()), *padding_smiles_by_mol.get(mid, ()))):
            if s not in keys and formula is not None and smiles_formula(s) == formula:
                keys[s] = keyer.key(s)
        result[mid] = keys
    return result


class LoadedSplit:
    """Compact molecules, selector pools, and extra-term missing counts for one loaded split."""

    __slots__ = (
        "analog_missing",
        "analog_total",
        "extra_missing",
        "extra_total",
        "molecules",
        "pools",
        "pubchem_holds_solutions",
        "towers_missing",
        "towers_total",
        "world",
    )

    def __init__(
        self,
        molecules: list[CompactReadMolecule],
        pools: list[SelectorPool],
        world: World,
        pubchem_holds_solutions: bool,
        extra_missing: dict[str, int],
        extra_total: dict[str, int],
        towers_missing: int = 0,
        towers_total: int = 0,
        analog_missing: int = 0,
        analog_total: int = 0,
    ):
        self.molecules = molecules
        self.pools = pools
        self.world = world
        self.pubchem_holds_solutions = pubchem_holds_solutions
        self.extra_missing = extra_missing
        self.extra_total = extra_total
        self.towers_missing = towers_missing
        self.towers_total = towers_total
        self.analog_missing = analog_missing
        self.analog_total = analog_total


def load_compact_split(
    kept_repo: KeptPoolRepository,
    trace_repo: RunTraceRepository,
    run_id: str,
    split: str,
    *,
    form: SelectorForm,
    terms_order: TermsOrder,
    parent_terms_order: TermsOrder | None,
    guard_confidence: float | None,
    feature_set: str | None,
    towers_term: TowersTerm,
    places_term: TowersTerm | None,
    analog_term: AnalogTerm,
    submitted_groups: Sequence[PoolGroupName] | None,
    documented_structures: DocumentedStructures | None = None,
    keep_ranking_data: bool = True,
    load_tokens: bool = True,
    keep_unlabellable_tokens: bool = True,
    string_cache: dict[str, str] | None = None,
    strip_written: bool = False,
) -> LoadedSplit:
    """Load one kept split directly from Parquet columns into `CompactReadMolecule` + `SelectorPool`.

    Never instantiates `PooledCandidate`, `Candidate`, `Spectrum`, or `LandedSpectrum` Pydantic models.
    When `keep_ranking_data=False` (for `--pools` splits that are only fitted to), drops all ranking strings,
    padding, and parent scores, and (when `keep_unlabellable_tokens=False`) skips peak tokens for molecules that
    cannot enter `labelled_pools`.
    """
    folder = kept_repo.split_dir(run_id, split)
    if not (folder / MANIFEST_FILE).exists():
        raise FileNotFoundError(f"no kept parquet folder for {run_id}/{split} at {folder}")
    manifest = kept_repo._checked_manifest(folder, (MOLECULES_FILE, POOL_FILE))
    pubchem_holds_solutions = bool(manifest["pubchem_holds_solutions"])
    world = read_world(split)

    mol_table = pq.read_table(
        folder / MOLECULES_FILE,
        columns=["molecule_id", "true_smiles", "true_structure_key", "reciprocal_rank"],
    )
    mol_ids: list[str] = mol_table.column("molecule_id").to_pylist()
    true_smiles_list: list[str] = mol_table.column("true_smiles").to_pylist()
    true_skeys_list: list[str] = mol_table.column("true_structure_key").to_pylist()
    stored_rrs: list[float | None] = mol_table.column("reciprocal_rank").to_pylist()
    del mol_table

    pool_file = folder / POOL_FILE
    parquet_cols = set(pq.read_schema(pool_file).names)
    read_cols = _needed_pool_columns(form, terms_order, towers_term, places_term, analog_term, parquet_cols)
    pool_table = pq.read_table(pool_file, columns=read_cols)
    n_rows = pool_table.num_rows

    in_pool = pool_table.column("in_pool").to_numpy(zero_copy_only=False).astype(bool, copy=False)
    row_mids = pool_table.column("molecule_id").to_pylist()
    raw_skeys = pool_table.column("structure_key").to_pylist()
    raw_smiles = pool_table.column("smiles").to_pylist()
    raw_groups = pool_table.column("groups").to_pylist()

    # Intern SMILES and structure keys so multi-world splits share one string object per unique structure.
    intern = sys.intern if string_cache is None else (lambda s: string_cache.setdefault(s, s))
    groups_cache: dict[str, frozenset[PoolGroupName]] = {}

    # Partition row indices per molecule into in-pool rows and padding rows (preserving exact parquet row order).
    pure_written = frozenset({PoolGroupName.WRITTEN})
    pool_rows_by_mol: dict[str, list[int]] = {}
    pad_rows_by_mol: dict[str, list[int]] = {}
    orig_in_pool_count: dict[str, int] = {}
    kept_local_pos_by_mol: dict[str, list[int]] = {}
    unstripped_pool_smiles_by_mol: dict[str, list[str]] = {}
    for r_idx in range(n_rows):
        mid = row_mids[r_idx]
        if in_pool[r_idx]:
            if strip_written:
                pos = orig_in_pool_count.get(mid, 0)
                orig_in_pool_count[mid] = pos + 1
                unstripped_pool_smiles_by_mol.setdefault(mid, []).append(raw_smiles[r_idx])
                if _parse_groups_cached(raw_groups[r_idx], groups_cache) == pure_written:
                    continue
                kept_local_pos_by_mol.setdefault(mid, []).append(pos)
            pool_rows_by_mol.setdefault(mid, []).append(r_idx)
        elif keep_ranking_data:
            pad_rows_by_mol.setdefault(mid, []).append(r_idx)

    # Load or compute true-formula connectivity keys.
    keys = trace_repo.load_connectivity_keys(run_id, split)
    if keys is None or set(keys) != set(mol_ids):
        source_pool_smiles = (
            unstripped_pool_smiles_by_mol
            if strip_written
            else {mid: [raw_smiles[r] for r in idxs] for mid, idxs in pool_rows_by_mol.items()}
        )
        pad_smiles_by_mol = {mid: [raw_smiles[r] for r in idxs] for mid, idxs in pad_rows_by_mol.items()}
        if not keep_ranking_data:

            for r_idx in range(n_rows):
                if not in_pool[r_idx]:
                    pad_smiles_by_mol.setdefault(row_mids[r_idx], []).append(raw_smiles[r_idx])
        keys = _compute_formula_keys_from_arrays(mol_ids, true_smiles_list, source_pool_smiles, pad_smiles_by_mol)
        trace_repo.save_connectivity_keys(run_id, split, keys)
    del unstripped_pool_smiles_by_mol

    true_keys = [keys[mid].get(t_smiles) for mid, t_smiles in zip(mol_ids, true_smiles_list, strict=True)]
    absent = absent_connectivity_keys(true_keys, pubchem_holds_solutions)

    # Extract numeric columns as flat numpy arrays once.
    mass_error_col = _float_col(pool_table, "mass_error_ppm", n_rows)
    lib_col = _float_col(pool_table, "library_score", n_rows)
    analog_col = _float_col(pool_table, "analog_score", n_rows)
    tower_col = _float_col(pool_table, "tower_score", n_rows)
    decoder_col = _float_col(pool_table, "decoder_score", n_rows)
    dec_formula_col = _float_col(pool_table, "decoder_formula_score", n_rows)
    frag_col = _float_col(pool_table, "fragment_explanation", n_rows)

    # Optional columns for towers_term / analog_term overrides and extra terms.
    replace_towers_rt = towers_term == TowersTerm.ROUND_TRIP and places_term == TowersTerm.TOWERS
    rt_col = (
        _float_col(pool_table, "round_trip_score", n_rows)
        if (replace_towers_rt or "round_trip_score" in read_cols)
        else None
    )
    reader_analog_col = (
        _float_col(pool_table, "reader_analog_score", n_rows) if analog_term == AnalogTerm.READER else None
    )

    # Extra term columns (other than documentation and standing-row).
    extra_scalar_cols: dict[str, np.ndarray] = {}
    extra_tuple_cols: dict[str, list | None] = {}
    for term in terms_order.extra_terms:
        if term in STANDING_ROW_TERMS or term == DOCUMENTATION_TERM:
            continue
        if term in INDEXED_TERM_FIELDS:
            field, _ = INDEXED_TERM_FIELDS[term]
            if field not in extra_tuple_cols:
                idx = pool_table.schema.get_field_index(field)
                extra_tuple_cols[field] = pool_table.column(idx).to_pylist() if idx >= 0 else None
        elif term in PRODUCT_TERM_FIELDS:
            for field in PRODUCT_TERM_FIELDS[term]:
                if field not in extra_scalar_cols:
                    extra_scalar_cols[field] = _float_col(pool_table, field, n_rows)
        else:
            field = EXTRA_TERM_FIELDS[term]
            if field not in extra_scalar_cols:
                extra_scalar_cols[field] = _float_col(pool_table, field, n_rows)

    # Build documentation reader for this split if DOCUMENTATION_TERM is active.
    doc_reader: DocumentationReader | None = None
    if documented_structures is not None and DOCUMENTATION_TERM in terms_order.extra_terms:
        if true_structures_undocumented(world, pubchem_holds_solutions):
            undoc_keys = {sk for sk in true_skeys_list if sk}
            for mid, t_key in zip(mol_ids, true_keys, strict=True):
                if t_key is not None:
                    mol_keys = keys[mid]
                    truth_smiles = {s for s, k in mol_keys.items() if k == t_key}
                    for r_idx in pool_rows_by_mol.get(mid, ()):
                        if raw_smiles[r_idx] in truth_smiles:
                            undoc_keys.add(raw_skeys[r_idx])
            doc_reader = DocumentationReader(documented_structures, frozenset(undoc_keys))
        else:
            doc_reader = DocumentationReader(documented_structures, frozenset())

    del pool_table  # Free Arrow table buffers early!

    # Precompute group configs for ConstantTerms and parent_orderer.
    penalized = terms_order.penalized_groups
    unpenalized_groups = frozenset(g.name for g in terms_order.pool_groups if not g.penalty)
    dec_cfg = terms_order.decoder_share
    dec_apart = tuple(g.name for g in terms_order.pool_groups if g.judged_apart)
    frag_cfg = terms_order.fragment_share
    frag_groups = frozenset(frag_cfg.groups) if frag_cfg is not None else frozenset()
    standing_computed = tuple(t for t in terms_order.extra_terms if t in STANDING_ROW_TERMS)
    has_standing = bool(standing_computed)
    submitted_set = frozenset(submitted_groups) if submitted_groups is not None else None
    database_group = frozenset({PoolGroupName.DATABASE})

    parent_penalties = (
        np.array([g.penalty for g in parent_terms_order.pool_groups if g.penalty], dtype=np.float64)
        if parent_terms_order is not None
        else np.zeros(0, dtype=np.float64)
    )
    parent_penalized = parent_terms_order.penalized_groups if parent_terms_order is not None else ()
    parent_unpenalized = (
        frozenset(g.name for g in parent_terms_order.pool_groups if not g.penalty)
        if parent_terms_order is not None
        else frozenset()
    )

    extra_missing: dict[str, int] = {t: 0 for t in terms_order.extra_terms if t not in STANDING_ROW_TERMS}
    extra_total: dict[str, int] = {t: 0 for t in terms_order.extra_terms if t not in STANDING_ROW_TERMS}
    towers_missing = towers_total = 0
    analog_missing = analog_total = 0

    molecules: list[CompactReadMolecule] = []
    pools: list[SelectorPool] = []
    token_counts: dict[str, int] = {}

    for mid, t_skey, s_rr, t_key in zip(mol_ids, true_skeys_list, stored_rrs, true_keys, strict=True):
        p_rows = pool_rows_by_mol.get(mid, [])
        n = len(p_rows)
        mol_keys = keys[mid]
        truth = frozenset(s for s, k in mol_keys.items() if k == t_key) if t_key else frozenset()
        idx_arr = np.asarray(p_rows, dtype=np.int64)

        m_smiles = tuple(intern(raw_smiles[r]) for r in p_rows)
        m_skeys = tuple(intern(raw_skeys[r]) for r in p_rows)
        m_groups = [_parse_groups_cached(raw_groups[r], groups_cache) for r in p_rows]
        m_lib = lib_col[idx_arr] if n else np.zeros(0, dtype=np.float64)
        m_lib_zero = np.where(np.isnan(m_lib), 0.0, m_lib)
        m_guard = (m_lib_zero >= guard_confidence) if guard_confidence is not None else np.zeros(n, dtype=bool)

        # Masked and dropped copies (class 3 splits).
        if absent and n:
            m_masked = np.array([bool(gs & MASKED_GROUPS) for gs in m_groups], dtype=bool)
            m_dropped = np.array(
                [bool(m_masked[j] and (m_smiles[j] in truth or m_skeys[j] in absent)) for j in range(n)],
                dtype=bool,
            )
        else:
            m_masked = np.zeros(n, dtype=bool)
            m_dropped = np.zeros(n, dtype=bool)

        # Label: first alive candidate in `truth`.
        label = -1
        for j in range(n):
            if m_smiles[j] in truth and not (absent and m_masked[j] and t_key in absent):
                label = j
                break

        # Twin mask: other rows in `truth` besides `label` (left out during fitting by default).
        if label >= 0 and n:
            twin_mask = np.array([j != label and m_smiles[j] in truth for j in range(n)], dtype=bool)
        else:
            twin_mask = np.zeros(n, dtype=bool)

        # Compact candidate_world encoding.
        world_ids = np.empty(n, dtype=np.uint8)
        for j in range(n):
            gs = m_groups[j]
            if gs & OUTSIDE_SOURCE_GROUPS:
                world_ids[j] = _WORLD_TO_ID[World.PUBCHEM]
            elif gs:
                world_ids[j] = _WORLD_TO_ID[World.NOWHERE]
            elif not math.isnan(m_lib[j]):
                world_ids[j] = _WORLD_TO_ID[World.REFERENCES]
            else:
                world_ids[j] = _WORLD_TO_ID[World.DATABASE]

        # Extract numeric arrays for this molecule.
        m_analog_orig = analog_col[idx_arr] if n else np.zeros(0, dtype=np.float64)
        m_tower_orig = tower_col[idx_arr] if n else np.zeros(0, dtype=np.float64)
        m_decoder = decoder_col[idx_arr] if n else np.zeros(0, dtype=np.float64)
        m_dec_formula = dec_formula_col[idx_arr] if n else np.zeros(0, dtype=np.float64)
        m_frag = frag_col[idx_arr] if n else np.zeros(0, dtype=np.float64)

        dec_shares = (
            _decoder_shares_numpy(
                m_decoder, m_dec_formula, m_groups, dec_cfg.formula_share, dec_cfg.temperature, dec_apart
            )
            if dec_cfg is not None
            else None
        )
        frag_scores = (
            _fragment_scores_numpy(m_frag, m_groups, frag_groups, frag_cfg.term, frag_cfg.temperature)
            if frag_cfg is not None
            else None
        )

        # Parent orderer scores (BEFORE towers_term / analog_term replacement!).
        parent_scores: np.ndarray | None = None
        if keep_ranking_data and parent_terms_order is not None:
            p_analog = np.where(np.isnan(m_analog_orig), 0.0, m_analog_orig)
            if parent_terms_order.reads_towers:
                p_tower = np.where(np.isnan(m_tower_orig), 0.0, m_tower_orig)
                p_base = p_analog + parent_terms_order.tower_weight * p_tower
            else:
                p_base = p_analog.copy()
            p_lead = m_lib_zero >= parent_terms_order.library_confidence
            if p_lead.any():
                p_base = np.where(p_lead, SelectorOrderer.LEAD + m_lib_zero, p_base)
            if len(parent_penalized):
                p_gmat = np.array([[g in gs for g in parent_penalized] for gs in m_groups], dtype=bool).reshape(
                    n, len(parent_penalized)
                )
                p_unp = np.array([bool(gs & parent_unpenalized) for gs in m_groups], dtype=bool)
                p_base = p_base - paid_penalties(p_gmat, p_unp, parent_penalties)
            if parent_terms_order.decoder_share is not None and dec_shares is not None:
                p_base = p_base + parent_terms_order.decoder_share.weight * dec_shares
            if parent_terms_order.fragment_share is not None and frag_scores is not None:
                p_base = p_base + parent_terms_order.fragment_share.weight * frag_scores
            parent_scores = p_base

        # Apply towers_term / analog_term overrides for selector features.
        if replace_towers_rt:
            m_rt = rt_col[idx_arr] if n else np.zeros(0, dtype=np.float64)
            finite_rt = np.isfinite(m_rt)
            towers_total += n
            towers_missing += int((~finite_rt).sum())
            m_tower = np.where(finite_rt, m_rt * ROUND_TRIP_PLACE_SCALE, np.nan)
        else:
            m_tower = m_tower_orig

        if analog_term == AnalogTerm.READER:
            m_analog = reader_analog_col[idx_arr] if n else np.zeros(0, dtype=np.float64)
            analog_total += n
            analog_missing += int(np.isnan(m_analog).sum())
        else:
            m_analog = m_analog_orig

        # Build SelectorPool features.
        rows_unled = np.flatnonzero(~m_guard)
        is_labellable = label >= 0 and len(rows_unled) >= 2 and not m_guard[label]

        # Count extra-term missing values (even for unlabellable molecules so echo matches exactly!).
        extra_arrays: list[np.ndarray] = []
        if form in (SelectorForm.CONSTANTS, SelectorForm.NETWORK):
            judges: dict[str, np.ndarray] = {ANALOG_TERM: np.where(np.isnan(m_analog), 0.0, m_analog)}
            if terms_order.reads_towers:
                judges[TOWERS_TERM] = np.where(np.isnan(m_tower), 0.0, m_tower)
            if dec_shares is not None:
                judges[DECODER_TERM] = dec_shares
            if frag_scores is not None:
                judges[FRAGMENTS_TERM] = frag_scores
            standing_cols: dict[str, np.ndarray] = {}
            if has_standing:
                kinds = _KIND_OF_WORLD_ID[world_ids]
                present = ~m_dropped if (absent and m_dropped.any()) else None
                standing_cols = standing_row_columns(judges, kinds, standing_computed, None, present)
            for term in terms_order.extra_terms:
                if term in standing_cols:
                    extra_arrays.append(standing_cols[term])
                elif term == DOCUMENTATION_TERM:
                    if doc_reader is not None:
                        vals = [doc_reader.documentation_of(sk) for sk in m_skeys]
                    else:
                        doc_arr = extra_scalar_cols.get("documentation")
                        vals = [
                            None if math.isnan(v) else float(v)
                            for v in (doc_arr[idx_arr] if doc_arr is not None and n else ())
                        ]
                    extra_total[term] += n
                    extra_missing[term] += sum(v is None for v in vals)
                    extra_arrays.append(np.array([v or 0.0 for v in vals], dtype=np.float64))
                elif term in INDEXED_TERM_FIELDS:
                    field, place = INDEXED_TERM_FIELDS[term]
                    col_list = extra_tuple_cols[field]
                    vals_f = np.zeros(n, dtype=np.float64)
                    miss = 0
                    if col_list is None:
                        miss = n
                    else:
                        for j, r in enumerate(p_rows):
                            tup = col_list[r]
                            if tup is None or place >= len(tup):
                                miss += 1
                            else:
                                vals_f[j] = float(tup[place])
                    extra_total[term] += n
                    extra_missing[term] += miss
                    extra_arrays.append(vals_f)
                elif term in PRODUCT_TERM_FIELDS:
                    f1, f2 = PRODUCT_TERM_FIELDS[term]
                    a1 = extra_scalar_cols[f1][idx_arr] if n else np.zeros(0, dtype=np.float64)
                    a2 = extra_scalar_cols[f2][idx_arr] if n else np.zeros(0, dtype=np.float64)
                    miss_mask = np.isnan(a1) | np.isnan(a2)
                    extra_total[term] += n
                    extra_missing[term] += int(miss_mask.sum())
                    extra_arrays.append(np.where(miss_mask, 0.0, a1 * a2))
                else:
                    field = EXTRA_TERM_FIELDS[term]
                    arr = extra_scalar_cols[field][idx_arr] if n else np.zeros(0, dtype=np.float64)
                    miss_mask = np.isnan(arr)
                    extra_total[term] += n
                    extra_missing[term] += int(miss_mask.sum())
                    extra_arrays.append(np.where(miss_mask, 0.0, arr))

            if keep_ranking_data or keep_unlabellable_tokens or is_labellable:
                term_cols = [*judges.values(), *extra_arrays]
                terms_mat = np.column_stack(term_cols) if n else np.zeros((0, len(term_cols)), dtype=np.float64)
                g_mat = np.array([[g in gs for g in penalized] for gs in m_groups], dtype=bool).reshape(
                    n, len(penalized)
                )
                unp_arr = np.array([bool(gs & unpenalized_groups) for gs in m_groups], dtype=bool)
                ct = ConstantTerms(terms=terms_mat, groups=g_mat, unpenalized=unp_arr)
                read_ct = standardized_terms(ct, feature_set, terms_order) if feature_set else ct
                hand_scores = ct.scores(terms_order.hand_set) if form == SelectorForm.NETWORK else None
                pools.append(
                    SelectorPool(
                        features=read_ct.terms,
                        groups=g_mat,
                        unpenalized=unp_arr,
                        rows=rows_unled,
                        peak_tokens=None,
                        hand_scores=hand_scores,
                    )
                )
                if load_tokens and form == SelectorForm.NETWORK:
                    token_counts[mid] = orig_in_pool_count.get(mid, n) if strip_written else n
            else:
                pools.append(
                    SelectorPool(
                        features=np.zeros((0, 0), dtype=np.float64),
                        groups=np.zeros((0, 0), dtype=bool),
                        unpenalized=np.zeros(0, dtype=bool),
                        rows=np.zeros(0, dtype=np.int64),
                        peak_tokens=None,
                        hand_scores=None,
                    )
                )
        else:
            if keep_ranking_data or keep_unlabellable_tokens or is_labellable:
                pf = _pool_features_numpy(world_ids, m_groups, m_tower, m_analog, m_decoder, m_dec_formula, m_frag)
            else:
                pf = np.zeros((0, len(POOL_FEATURE_NAMES)), dtype=np.float64)
            pools.append(
                SelectorPool(
                    features=pf,
                    groups=np.zeros((len(pf), 0), dtype=bool),
                    unpenalized=np.zeros(len(pf), dtype=bool),
                    rows=rows_unled if len(pf) else np.zeros(0, dtype=np.int64),
                )
            )

        # Ranking metadata (only retained for read molecules).
        if keep_ranking_data:
            sub_mask = (
                np.array([bool((gs or database_group) & submitted_set) for gs in m_groups], dtype=bool)
                if submitted_set is not None
                else None
            )
            pad_rows = pad_rows_by_mol.get(mid, [])
            pad_skeys = tuple(intern(raw_skeys[r]) for r in pad_rows)
            pad_smiles = tuple(intern(raw_smiles[r]) for r in pad_rows)
            pad_sub_mask = (
                np.full(len(pad_rows), PoolGroupName.DATABASE in submitted_set, dtype=bool)
                if submitted_set is not None
                else None
            )
            m_mass = mass_error_col[idx_arr].copy() if n else np.zeros(0, dtype=np.float64)
            molecules.append(
                CompactReadMolecule(
                    split=split,
                    run_id=run_id,
                    world=world,
                    molecule_id=mid,
                    fold_name=t_key or t_skey or mid,
                    label=label,
                    stored_reciprocal_rank=s_rr,
                    pool_size=n,
                    truth=truth,
                    twin_mask=twin_mask,
                    world_ids=world_ids,
                    guard_leads=m_guard,
                    dropped=m_dropped,
                    masked_mask=m_masked,
                    absent=absent,
                    submitted_mask=sub_mask,
                    smiles=m_smiles,
                    structure_keys=m_skeys,
                    mass_error_ppm=m_mass,
                    library_score=m_lib.copy() if n else np.zeros(0, dtype=np.float64),
                    padding_structure_keys=pad_skeys,
                    padding_smiles=pad_smiles,
                    padding_submitted_mask=pad_sub_mask,
                    parent_scores=parent_scores,
                )
            )
        else:
            molecules.append(
                CompactReadMolecule(
                    split=split,
                    run_id=run_id,
                    world=world,
                    molecule_id=mid,
                    fold_name=t_key or t_skey or mid,
                    label=label,
                    stored_reciprocal_rank=s_rr,
                    pool_size=n,
                    truth=truth,
                    twin_mask=twin_mask,
                    world_ids=world_ids,
                    guard_leads=m_guard,
                )
            )

    # Load CompactPeakTokens directly from `kept_landed.parquet` in one fast pass (if NETWORK).
    if load_tokens and form == SelectorForm.NETWORK and token_counts:
        compact_tokens = kept_repo.load_compact_peak_tokens(run_id, split, token_counts)
        for m_idx, mol in enumerate(molecules):
            tok = compact_tokens.get(mol.molecule_id)
            if tok is not None:
                if strip_written:
                    orig_n = orig_in_pool_count.get(mol.molecule_id, 0)
                    k_pos = kept_local_pos_by_mol.get(mol.molecule_id, [])
                    if len(k_pos) != orig_n:
                        tok = tok.rows(np.asarray(k_pos, dtype=np.int64))
                pools[m_idx] = pools[m_idx].model_copy(update={"peak_tokens": tok})

    return LoadedSplit(
        molecules=molecules,
        pools=pools,
        world=world,
        pubchem_holds_solutions=pubchem_holds_solutions,
        extra_missing=extra_missing,
        extra_total=extra_total,
        towers_missing=towers_missing,
        towers_total=towers_total,
        analog_missing=analog_missing,
        analog_total=analog_total,
    )


def compact_labelled_pools(
    molecules: Sequence[CompactReadMolecule],
    pools: Sequence[SelectorPool],
    weights: np.ndarray,
    positions: Sequence[int],
    rng: np.random.Generator | None = None,
    columns: np.ndarray | None = None,
    true_twins_as_wrong: bool = False,
) -> list[LabelledPool]:
    """Bit-exact equivalent of `selector_reading.labelled_pools` over `CompactReadMolecule`."""
    labelled: list[LabelledPool] = []
    for position in positions:
        molecule, pool = molecules[position], pools[position]
        rows = pool.rows
        if not true_twins_as_wrong and molecule.label >= 0 and len(rows):
            twins = molecule.twin_mask[rows]
            if twins.any():
                rows = rows[~twins]
        if molecule.label < 0 or len(rows) < 2 or molecule.label not in set(rows.tolist()):
            continue
        label = int(np.flatnonzero(rows == molecule.label)[0]) if rng is None else int(rng.integers(len(rows)))
        features = pool.features[rows]
        labelled.append(
            LabelledPool(
                features=features if columns is None else features[:, columns],
                groups=pool.groups[rows],
                unpenalized=pool.unpenalized[rows],
                label=label,
                weight=float(weights[position]),
                molecule_world=molecule.world,
                true_world=_WORLD_LIST[int(molecule.world_ids[rows[label]])],
                peak_tokens=pool.peak_tokens.rows(rows) if pool.peak_tokens is not None else None,
                network_inputs=pool.network_inputs.rows(rows) if pool.network_inputs is not None else None,
                hand_scores=pool.hand_scores[rows] if pool.hand_scores is not None else None,
            )
        )
    return labelled


def score_compact_pool(
    molecule: CompactReadMolecule,
    pool: SelectorPool,
    fitted: FittedSelector,
    terms_order: TermsOrder,
    moved_prior: WorldPrior | None,
    network: PeakReaderNetwork | None = None,
) -> np.ndarray:
    """Bit-exact `SelectorOrderer.scores` using precomputed `SelectorPool` arrays (zero `constant_terms` recompute)."""
    n = molecule.pool_size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if fitted.form == SelectorForm.LINEAR:
        w = np.asarray(fitted.weights, dtype=np.float64)
        means = np.asarray(fitted.means, dtype=np.float64)
        scales = np.asarray(fitted.scales, dtype=np.float64)
        scores = ((pool.features - means) / scales) @ w
    else:
        units_map = selector_units(fitted)
        units = np.array([units_map[name] for name in terms_order.feature_names], dtype=np.float64)
        width = pool.features.shape[1]
        scores = pool.features @ units[:width] - paid_penalties(pool.groups, pool.unpenalized, units[width:])
        if fitted.form == SelectorForm.NETWORK and pool.peak_tokens is not None:
            net = network if network is not None else PeakReaderNetwork.of(fitted.reader_weights)
            scores = scores + reader_scores(net, pool.peak_tokens) / fitted.scale

    if moved_prior is not None:
        shift_map = world_shift(fitted, moved_prior)
        shift_arr = np.array([shift_map[w] for w in _WORLD_LIST], dtype=np.float64)
        scores = scores + shift_arr[molecule.world_ids]

    if fitted.guard_confidence is not None:
        lib = molecule.library_score
        lib_zero = np.where(np.isnan(lib), 0.0, lib)
        leads = lib_zero >= fitted.guard_confidence
        if leads.any():
            scores = np.where(leads, SelectorOrderer.LEAD + lib_zero, scores)
    return scores


def rank_compact_molecule(
    molecule: CompactReadMolecule,
    scores: np.ndarray,
    keyer: RememberingKeyer,
) -> int | None:
    """Bit-exact equivalent of `PoolFunnel.true_rank(molecule, orderer.ordered(pool), ...)` on `CompactReadMolecule`."""
    if not molecule.truth:
        return None
    n = molecule.pool_size
    # Exact tie-breaking of `ScoreOrderer.ordered`: (-score, abs(mass_error_ppm), smiles).
    mass = molecule.mass_error_ppm
    smiles = molecule.smiles
    skeys = molecule.structure_keys
    order = sorted(range(n), key=lambda j: (-float(scores[j]), abs(float(mass[j])), smiles[j]))

    sub = molecule.submitted_mask
    absent = molecule.absent
    masked = molecule.masked_mask
    truth = molecule.truth
    key_fn = keyer.key

    seen_keys: set[str] = set()
    seen_structures: set[str] = set()
    ranked_count = 0

    for j in order:
        if sub is not None and not sub[j]:
            continue
        smi = smiles[j]
        if absent and masked[j] and key_fn(smi) in absent:
            continue
        if ranked_count < TOP_K:
            k = key_fn(smi)
            if k is None or k in seen_keys:
                continue
            seen_keys.add(k)
        elif skeys[j] in seen_structures:
            continue
        seen_structures.add(skeys[j])
        ranked_count += 1
        if smi in truth:
            return ranked_count

    # Padding candidates follow the ordered pool.
    pad_smiles = molecule.padding_smiles
    pad_skeys = molecule.padding_structure_keys
    pad_sub = molecule.padding_submitted_mask
    for j in range(len(pad_smiles)):
        if pad_sub is not None and not pad_sub[j]:
            continue
        smi = pad_smiles[j]
        if ranked_count < TOP_K:
            k = key_fn(smi)
            if k is None or k in seen_keys:
                continue
            seen_keys.add(k)
        elif pad_skeys[j] in seen_structures:
            continue
        seen_structures.add(pad_skeys[j])
        ranked_count += 1
        if smi in truth:
            return ranked_count

    return None


def _key_smiles_chunk(smiles: Sequence[str]) -> list[str | None]:
    keyer = ConnectivityKeyer(cache_size=0)
    return [keyer.key(text) for text in smiles]


def rank_compact_molecules(
    molecules: Sequence[CompactReadMolecule],
    scores_list: Sequence[np.ndarray],
    keyer: RememberingKeyer,
    workers: int = 0,
) -> list[int | None]:
    """Rank every molecule in `molecules`, batch-keying any uncached top candidates across `workers` first."""
    if workers > 0:
        known = keyer.known
        missing_set: dict[str, None] = {}
        # Pre-collect uncached SMILES likely to be inspected for top-25 deduplication (top 40 by score + padding).
        for mol, sc in zip(molecules, scores_list, strict=True):
            if not mol.truth:
                continue
            n = mol.pool_size
            if n:
                k_top = min(n, TOP_K + 15)
                top_idx = np.argpartition(-sc, k_top - 1)[:k_top] if n > k_top else range(n)
                smiles = mol.smiles
                for j in top_idx:
                    smi = smiles[int(j)]
                    if smi not in known:
                        missing_set[smi] = None
            for smi in mol.padding_smiles[:TOP_K]:
                if smi not in known:
                    missing_set[smi] = None
        if len(missing_set) >= 250:
            missing = list(missing_set)
            chunk_size = max(64, (len(missing) + workers * 4 - 1) // (workers * 4))
            chunks = [missing[s : s + chunk_size] for s in range(0, len(missing), chunk_size)]
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                for chunk, found_keys in zip(chunks, pool.map(_key_smiles_chunk, chunks), strict=True):
                    found = dict(zip(chunk, found_keys, strict=True))
                    keyer.known.update(found)
                    keyer.new.update(found)
    return [rank_compact_molecule(mol, sc, keyer) for mol, sc in zip(molecules, scores_list, strict=True)]


def compact_score_columns(
    molecules: Sequence[CompactReadMolecule],
    scores_list: Sequence[np.ndarray],
    guard_confidence: float | None,
    scales: Sequence[float],
    folds: Sequence[int],
    ranks: Sequence[int | None],
) -> dict[str, Any]:
    """Build columnar PyArrow-ready arrays matching `selector_score_rows` / `SCORE_COLUMNS` bit-for-bit."""
    total = sum(m.pool_size for m in molecules)
    run_id_col: list[str] = []
    split_col: list[str] = []
    world_col: list[str] = []
    mid_col: list[str] = []
    skey_col: list[str] = []
    smiles_col: list[str] = []

    place_arr = np.empty(total, dtype=np.int64)
    score_arr = np.empty(total, dtype=np.float64)
    guard_arr = np.empty(total, dtype=bool)
    lib_arr = np.empty(total, dtype=np.float64)
    true_arr = np.empty(total, dtype=bool)
    dropped_arr = np.empty(total, dtype=bool)
    scale_arr = np.empty(total, dtype=np.float64)
    fold_arr = np.empty(total, dtype=np.int64)
    rank_arr = np.empty(total, dtype=np.int64)

    offset = 0
    for mol, sc, scale, fold, rank in zip(molecules, scores_list, scales, folds, ranks, strict=True):
        n = mol.pool_size
        if n == 0:
            continue
        end = offset + n
        run_id_col.extend([mol.run_id] * n)
        split_col.extend([mol.split] * n)
        world_col.extend([mol.world.value] * n)
        mid_col.extend([mol.molecule_id] * n)
        skey_col.extend(mol.structure_keys)
        smiles_col.extend(mol.smiles)

        place_arr[offset:end] = np.arange(n, dtype=np.int64)
        score_arr[offset:end] = sc
        lib = mol.library_score
        lib_arr[offset:end] = lib
        if guard_confidence is None:
            guard_arr[offset:end] = False
        else:
            guard_arr[offset:end] = np.where(np.isnan(lib), 0.0, lib) >= guard_confidence
        dropped = mol.dropped
        dropped_arr[offset:end] = dropped
        true_arr[offset:end] = [bool(smi in mol.truth and not dropped[j]) for j, smi in enumerate(mol.smiles)]
        scale_arr[offset:end] = float(scale)
        fold_arr[offset:end] = int(fold)
        rank_arr[offset:end] = -1 if rank is None else int(rank)
        offset = end

    return {
        "run_id": run_id_col,
        "split": split_col,
        "world": world_col,
        "molecule_id": mid_col,
        "place": place_arr,
        "structure_key": skey_col,
        "smiles": smiles_col,
        "score": score_arr,
        "guard_led": guard_arr,
        "library_score": pa.array(lib_arr, type=pa.float64(), mask=np.isnan(lib_arr)),
        "is_true": true_arr,
        "dropped": dropped_arr,
        "scale": scale_arr,
        "fold": fold_arr,
        "rank": rank_arr,
    }
