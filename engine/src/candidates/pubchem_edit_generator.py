
import logging
from collections import Counter, OrderedDict
from collections.abc import Collection, Sequence
from time import perf_counter
from typing import NamedTuple

import numpy as np
import pandas as pd
from pydantic import Field

from src.candidates.base import BaseCandidateGenerator, BaseCandidateGeneratorFactory
from src.candidates.datamodels import (
    Candidate,
    MassEvidence,
    PoolContext,
    PooledCandidate,
    PoolGroupName,
    ProductOrder,
    PubchemEditGeneratorConfig,
    WindowOrder,
)
from src.candidates.fragment_explanation import FragmentExplanationScorer
from src.candidates.mass_evidence import mass_errors_ppm
from src.candidates.regioisomers import (
    DEFAULT_TOP_K,
    RegioisomerAugmentation,
    RegioisomerConfig,
    ScoredRegioisomer,
    _is_immovable_seat,
    _is_seat_protected,
    insert_guarded_regioisomers,
    score_regioisomers_rank,
)
from src.candidates.repository.pubchem_structure_repository import TABLE_ROW, PubchemStructureRepository
from src.candidates.round_trip_window_scorer import RoundTripWindowScorer
from src.candidates.stage_recorder import NULL_GROUP_RECORDER, SEED_WATCH, GroupStageRecorder
from src.candidates.structure_index import StructureIndex
from src.candidates.structure_table import EXACT_MASS
from src.chem.connectivity_key import CONNECTIVITY_KEY_LENGTH, ConnectivityKeyer
from src.chem.formula import FormulaEnumerator, formula_masses
from src.chem.mass import exact_mass
from src.chem.structure_edit import StructureEdit, StructureEditor, without_stereochemistry
from src.common.datamodels import FrozenModel
from src.common.run_timer import NO_TIMER, RunTimer
from src.decoder.base import BaseStructureJudge
from src.fingerprint.repository.derivative_bits_repository import DerivativeBitsRepository
from src.forward.forward_scorer import ForwardMatchScorer
from src.round_trip_encoder.fragment_leg import stored_one_bond_fragments
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY
from src.towers.base import BaseStructureScorer

logger = logging.getLogger(__name__)

# Mass changes are compared at this many decimals: the two methyl moves share +14.0157.
CHANGE_DECIMALS = 4
# A scorer reads this many structures at a time: a window may hold 50,000.
SCORED_AT_ONCE = 8192

# formula is matched by mass within this.
FORMULA_MATCH_DA = 5e-5
# Default number of `pubchem-r2-4096` shards kept in LRU cache (holds all 3 edit windows without thrashing).
DEFAULT_BITS_CACHED_PARTS = 4


class PubchemEditAugmenterConfig(FrozenModel):

    generator: PubchemEditGeneratorConfig = PubchemEditGeneratorConfig(
        window_order=WindowOrder.ROUND_TRIP,
        formula_window_ppm=5.0,
        structures_per_window=3000,
        parents_per_window=30,
        product_order=ProductOrder.READER,
        products=50,
        flat_parents=True,
        stored_bits=None,
    )
    # Seat-pinning / multi-judge guard config. None reuses `profile.regioisomers` if set, else `RegioisomerConfig.v2()`.
    guard: RegioisomerConfig | None = None
    # O(1) computational tail cap: skip queries above this neutral mass (Da) before any window/RDKit work.
    max_neutral_mass: float | None = Field(default=650.0, gt=0.0)
    # Skip parents exceeding this heavy-atom count during batch editing (matches `RegioisomerConfig.max_heavy_atoms`).
    max_heavy_atoms: int | None = Field(default=45, ge=1)
    # Maximum RDKit reaction products enumerated per (parent, edit) pair.
    max_products_per_parent: int = Field(default=60, ge=1, le=200)
    # Hard upper bound on unique raw product SMILES passed to `precut_scorer`.
    max_total_products: int | None = Field(default=1000, ge=1)
    # Two-stage RTE precut: rank raw products by cosine first, then cut `one_bond_fragments` only on top `k`.
    cosine_precut_k: int | None = Field(default=150, ge=1)


class PubchemEditWindow(NamedTuple):
    """One mass window: the change its moves make, and the moves. A parent weighs the molecule's mass less it."""

    mass_change: float
    edits: tuple[StructureEdit, ...]


def pubchem_edit_windows(edits: Sequence[StructureEdit], moves: Sequence[str]) -> tuple[PubchemEditWindow, ...]:
    """The windows of `moves`, one a mass change, in the order of `edits`."""
    names = {edit.name for edit in edits}
    unknown = [move for move in moves if move not in names]
    if unknown:
        raise ValueError(f"no structure edit {', '.join(unknown)}")
    by_change: dict[float, list[StructureEdit]] = {}
    for edit in edits:
        if edit.name in set(moves):
            by_change.setdefault(round(edit.mass_change, CHANGE_DECIMALS), []).append(edit)
    return tuple(PubchemEditWindow(change, tuple(window_edits)) for change, window_edits in by_change.items())


def window_structures(
    pubchem_structure_repository: PubchemStructureRepository,
    mass: float,
    mass_change: float,
    tolerance_ppm: float,
    absent_structure_keys: Collection[str],
    *,
    with_rows: bool = False,
) -> pd.DataFrame:
    """PubChem's structures within `tolerance_ppm` of `mass - mass_change`, each key once, the absent ones left out:
    a class 3 split's true structures are never a parent."""
    centre = mass - mass_change
    margin = centre * tolerance_ppm * 1e-6
    if with_rows:
        found = pubchem_structure_repository.structures_between(centre - margin, centre + margin, with_rows=True)
    else:
        found = pubchem_structure_repository.structures_between(centre - margin, centre + margin)
    if absent_structure_keys:
        found = found[~found[STRUCTURE_KEY].isin(set(absent_structure_keys))]
    return found.drop_duplicates(STRUCTURE_KEY).reset_index(drop=True)


class StoredBitsReader:
    """Reads stored Morgan on-bits by PubChem table row (`pubchem-r2-4096`), keeping a bounded LRU shard cache."""

    def __init__(
        self,
        repository: DerivativeBitsRepository,
        name: str,
        *,
        max_cached_parts: int = DEFAULT_BITS_CACHED_PARTS,
    ):
        self.repository = repository
        self.name = name
        self._manifest = repository.manifest(name)
        self._parts = self._manifest["parts"]
        self._firsts = np.array([part["first_row"] for part in self._parts], dtype=np.int64)
        self._ends = np.array([part["first_row"] + part["rows"] for part in self._parts], dtype=np.int64)
        self._max_cached_parts = max(1, int(max_cached_parts))
        self._cached_parts: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()
        self._joined = repository.has_joined(name)

    def on_bits(self, rows: np.ndarray) -> list[np.ndarray | None]:
        """On-bit index array per row (None for unreadable or negative row)."""
        wanted = np.asarray(rows, dtype=np.int64)
        out: list[np.ndarray | None] = [None] * len(wanted)
        if not len(wanted):
            return out
        valid_mask = wanted >= 0
        if not valid_mask.any():
            return out
        if self._joined:
            valid_idx = np.flatnonzero(valid_mask)
            starts, bits = self.repository.rows(self.name, wanted[valid_idx])
            for pos, idx in enumerate(valid_idx.tolist()):
                s, e = int(starts[pos]), int(starts[pos + 1])
                out[idx] = bits[s:e].copy()
            return out

        valid_idx = np.flatnonzero(valid_mask)
        valid_rows = wanted[valid_idx]
        places = np.searchsorted(self._firsts, valid_rows, side="right") - 1
        in_range = (places >= 0) & (valid_rows < self._ends[np.clip(places, 0, max(len(self._ends) - 1, 0))])
        if not in_range.all():
            bad = int(valid_rows[np.flatnonzero(~in_range)[0]])
            raise ValueError(f"stored bits {self.name!r} hold no row {bad}")
        for place in np.unique(places):
            part = self._parts[int(place)]
            number = int(part["number"])
            arrays = self._load_part(number)
            counts, offsets, bits = arrays["counts"], arrays["offsets"], arrays["bits"]
            local_sel = np.flatnonzero(places == place)
            locals_ = valid_rows[local_sel] - int(part["first_row"])
            for sel_pos, loc in zip(local_sel.tolist(), locals_.tolist(), strict=True):
                if int(counts[loc]) < 0:
                    continue
                out[int(valid_idx[sel_pos])] = bits[int(offsets[loc]) : int(offsets[loc + 1])].copy()
        return out

    def _load_part(self, number: int) -> dict[str, np.ndarray]:
        cached = self._cached_parts.get(number)
        if cached is not None:
            self._cached_parts.move_to_end(number)
            return cached
        loaded = self.repository.load_part(self.name, number)
        self._cached_parts[number] = loaded
        self._cached_parts.move_to_end(number)
        while len(self._cached_parts) > self._max_cached_parts:
            self._cached_parts.popitem(last=False)
        return loaded


class ParentFormulaCut:

    def __init__(self, formula_enumerator: FormulaEnumerator, window_ppm: float, match_da: float = FORMULA_MATCH_DA):
        self.formula_enumerator = formula_enumerator
        self.window_ppm = window_ppm
        self.match_da = match_da

    def formula_masses(self, evidence: MassEvidence) -> np.ndarray:
        """The masses of the molecule's formulas, sorted."""
        vectors = self.formula_enumerator.formulas_within(evidence.neutral_mass, self.window_ppm)
        return np.sort(formula_masses(vectors)) if len(vectors) else np.zeros(0)

    def kept(self, molecule_formula_masses: np.ndarray, mass_change: float, parent_masses: np.ndarray) -> np.ndarray:
        """Which of `parent_masses` are a molecule's formula less `mass_change`."""
        parent_masses = np.asarray(parent_masses, dtype=np.float64)
        if not len(molecule_formula_masses):
            return np.zeros(len(parent_masses), dtype=bool)
        product_masses = parent_masses + mass_change
        place = np.clip(np.searchsorted(molecule_formula_masses, product_masses), 1, len(molecule_formula_masses) - 1)
        if len(molecule_formula_masses) == 1:
            return np.abs(product_masses - molecule_formula_masses[0]) <= self.match_da
        nearest = np.minimum(
            np.abs(product_masses - molecule_formula_masses[place - 1]),
            np.abs(product_masses - molecule_formula_masses[place]),
        )
        return nearest <= self.match_da


def chunked_scores(scorer: BaseStructureScorer, evidence: MassEvidence, structures: Sequence[str]) -> np.ndarray:
    """`scorer`'s score of each of `structures`, `SCORED_AT_ONCE` at a time; NaN where it reads none."""
    if not len(structures):
        return np.zeros(0)
    return np.concatenate(
        [
            np.asarray(scorer.scores(evidence.spectra, list(structures[start : start + SCORED_AT_ONCE])), dtype=float)
            for start in range(0, len(structures), SCORED_AT_ONCE)
        ]
    )


def nearest_first(structures: pd.DataFrame, centre: float) -> np.ndarray:
    """The places of a window's `structures`, the nearest to `centre` in mass first, a tie by key: the same every run.

    Example: masses 286.0480, 286.0476 and 286.0490 around 286.0477 give the second, the first, the third."""
    deviations = np.abs(structures[EXACT_MASS].to_numpy(dtype=np.float64) - centre)
    return np.lexsort((structures[STRUCTURE_KEY].to_numpy().astype(str), deviations))


def best_first(scores: np.ndarray) -> np.ndarray:
    """The places of `scores`, the highest first, a NaN last, ties in their given order."""
    return np.argsort(-np.nan_to_num(np.asarray(scores, dtype=float), nan=-np.inf), kind="stable")


def summed_rank_order(first_scores: np.ndarray, second_scores: np.ndarray) -> np.ndarray:
    """The places ordered by their rank under `first_scores` plus their rank under `second_scores`, the smaller sum
    first, a tie to the better rank under the first.

    Example: ranks (0, 1, 2) and (2, 0, 1) sum to (2, 1, 3): the second, the first, the third."""
    first_rank = np.empty(len(first_scores), dtype=np.int64)
    first_rank[best_first(first_scores)] = np.arange(len(first_scores))
    second_rank = np.empty(len(second_scores), dtype=np.int64)
    second_rank[best_first(second_scores)] = np.arange(len(second_scores))
    return np.lexsort((first_rank, first_rank + second_rank))


class PubchemEditCandidateGenerator(BaseCandidateGenerator):

    def __init__(
        self,
        pubchem_structure_repository: PubchemStructureRepository,
        structure_editor: StructureEditor,
        window_scorer: BaseStructureScorer | RoundTripWindowScorer,
        structure_scorer: BaseStructureScorer,
        structure_index: StructureIndex,
        config: PubchemEditGeneratorConfig,
        absent_structure_keys: Collection[str] = (),
        parent_formula_cut: ParentFormulaCut | None = None,
        stage_recorder: GroupStageRecorder = NULL_GROUP_RECORDER,
        run_timer: RunTimer = NO_TIMER,
        stored_bits_reader: StoredBitsReader | None = None,
        skip_rescorer: bool = False,
    ):
        """`window_scorer` orders a window (fingerprint Tanimoto, separation, or `RoundTripWindowScorer` for
        `WindowOrder.ROUND_TRIP`); `structure_scorer` (the towers or RTE) gives every product its score.
        `absent_structure_keys`: structures the run treats as absent from PubChem (a class 3 split's true structures),
        never a parent. `parent_formula_cut`: given when `config.formula_window_ppm` is set."""
        if (config.formula_window_ppm is None) != (parent_formula_cut is None):
            raise ValueError("the formula cut and config.formula_window_ppm go together")
        self.pubchem_structure_repository = pubchem_structure_repository
        self.structure_editor = structure_editor
        self.window_scorer = window_scorer
        self.structure_scorer = structure_scorer
        self.structure_index = structure_index
        self.config = config
        self.absent_structure_keys = frozenset(absent_structure_keys)
        self.parent_formula_cut = parent_formula_cut
        self.stage_recorder = stage_recorder
        # Told the seconds of `pubchem-edits/windows`, `pubchem-edits/products` and `pubchem-edits/proposed`.
        self.run_timer = run_timer
        self.stored_bits_reader = stored_bits_reader
        self.skip_rescorer = skip_rescorer
        self.windows = pubchem_edit_windows(structure_editor.edits, config.moves)
        # What the run did, summed over its molecules: read by `log_summary`.
        self.counts: Counter[str] = Counter()
        self.seconds: Counter[str] = Counter()

    def generate(self, evidence: MassEvidence) -> list[Candidate]:
        """The products for the molecule of `evidence`, best first. Whatever fails for one molecule (a window read,
        RDKit, a scorer) leaves it without these products, logged with its id and counted; the run goes on."""
        if not evidence.spectra:
            return []
        try:
            return self._generated(evidence)
        except Exception:
            self.counts["failed molecules"] += 1
            logger.exception(
                "PubChem's parents by window failed on molecule %s: it gets no such products", evidence.molecule_id
            )
            return []

    def _generated(self, evidence: MassEvidence) -> list[Candidate]:
        started = perf_counter()
        with self.run_timer.stage("pubchem-edits/windows"):
            parents = self.parents(evidence)
        self.seconds["windows"] += perf_counter() - started
        started = perf_counter()
        with self.run_timer.stage("pubchem-edits/products"):
            products = self.products(evidence, parents)
        self.seconds["editing"] += perf_counter() - started
        started = perf_counter()
        with self.run_timer.stage("pubchem-edits/proposed"):
            candidates = self.ordered_products(evidence, products)
        self.seconds["ordering products"] += perf_counter() - started
        kept = candidates[: self.config.products] if self.config.products is not None else candidates
        self.counts.update(
            {
                "molecules": 1,
                "parents edited": len(parents),
                "products made": len(candidates),
                "products kept": len(kept),
            }
        )
        return kept

    def _score_window(self, evidence: MassEvidence, structures: pd.DataFrame) -> np.ndarray:
        """Score one mass window; uses stored `pubchem-b1` fragments and optional `pubchem-r2-4096` bits under
        `WindowOrder.ROUND_TRIP` to avoid per-SMILES RDKit overhead across thousands of PubChem parents."""
        smiles = structures[SMILES].tolist()
        if not smiles:
            return np.zeros(0, dtype=np.float64)
        if self.config.window_order == WindowOrder.ROUND_TRIP and isinstance(self.window_scorer, RoundTripWindowScorer):
            rows = structures[TABLE_ROW].to_numpy(dtype=np.int64) if TABLE_ROW in structures else None
            if (
                rows is not None
                and self.stored_bits_reader is not None
                and self.window_scorer.reads_rows
                and EXACT_MASS in structures
            ):
                masses = structures[EXACT_MASS].to_numpy(dtype=np.float64)
                chunks: list[np.ndarray] = []
                repo = self.window_scorer.derivative_fragments_repository
                frag_name = self.window_scorer.fragments_name
                for start in range(0, len(smiles), SCORED_AT_ONCE):
                    end = start + SCORED_AT_ONCE
                    c_smiles = smiles[start:end]
                    c_rows = rows[start:end]
                    c_masses = masses[start:end]
                    on_bits = self.stored_bits_reader.on_bits(c_rows)
                    if hasattr(repo, "row_masses"):
                        raw_masses = repo.row_masses(frag_name, c_rows)
                    else:
                        raw_masses = [entry[0] for entry in repo.rows(frag_name, c_rows)]
                    fragment_sets = [
                        stored_one_bond_fragments(smi, fm, mass=float(m))
                        for smi, fm, m in zip(c_smiles, raw_masses, c_masses, strict=True)
                    ]
                    chunks.append(
                        np.asarray(
                            self.window_scorer.score_with_inputs(
                                evidence.spectra,
                                c_smiles,
                                fragment_sets,
                                precomputed_on_bits=on_bits,
                            ),
                            dtype=np.float64,
                        )
                    )
                first_scores = np.concatenate(chunks)
                if (
                    not self.skip_rescorer
                    and self.window_scorer.rescorer is not None
                    and not np.isnan(first_scores).all()
                ):
                    return self.window_scorer.rescored(evidence.spectra, smiles, first_scores)
                return first_scores
            if rows is not None:
                if self.skip_rescorer and self.window_scorer.rescorer is not None:
                    chunks = []
                    for start in range(0, len(smiles), SCORED_AT_ONCE):
                        c_smiles = smiles[start : start + SCORED_AT_ONCE]
                        c_rows = rows[start : start + SCORED_AT_ONCE]
                        on_bits, formulas = self.window_scorer._fused_bits_and_formulas(evidence.spectra, c_smiles)
                        fsets = (
                            self.window_scorer.fragment_sets(c_smiles, c_rows, formulas=formulas)
                            if self.window_scorer.reads_rows
                            else None
                        )
                        chunks.append(
                            np.asarray(
                                self.window_scorer.score_with_inputs(
                                    evidence.spectra,
                                    c_smiles,
                                    fsets,
                                    formulas,
                                    precomputed_on_bits=on_bits,
                                ),
                                dtype=np.float64,
                            )
                        )
                    return np.concatenate(chunks)
                return np.concatenate(
                    [
                        np.asarray(
                            self.window_scorer.scores(
                                evidence.spectra,
                                smiles[start : start + SCORED_AT_ONCE],
                                rows=rows[start : start + SCORED_AT_ONCE],
                            ),
                            dtype=np.float64,
                        )
                        for start in range(0, len(smiles), SCORED_AT_ONCE)
                    ]
                )
        return chunked_scores(self.window_scorer, evidence, smiles)

    def _select_window_parents(self, evidence: MassEvidence) -> list[tuple[str, str, float | None, PubchemEditWindow]]:
        """Select each window's top `parents_per_window` structures with their stored exact mass."""
        mass = evidence.neutral_mass
        formula_masses_of = (
            self.parent_formula_cut.formula_masses(evidence) if self.parent_formula_cut is not None else None
        )
        need_rows = self.config.window_order == WindowOrder.ROUND_TRIP
        selected: list[tuple[str, str, float | None, PubchemEditWindow]] = []
        recorded_keys: list[str] = []
        recorded_scores: list[float] = []
        for window in self.windows:
            structures = window_structures(
                self.pubchem_structure_repository,
                mass,
                window.mass_change,
                self.config.tolerance_ppm,
                self.absent_structure_keys,
                with_rows=need_rows,
            )
            self.counts["window structures"] += len(structures)
            if formula_masses_of is not None and len(structures):
                kept = self.parent_formula_cut.kept(formula_masses_of, window.mass_change, structures[EXACT_MASS])
                structures = structures[kept].reset_index(drop=True)
            cap = self.config.structures_per_window
            if cap is not None and len(structures) > cap:
                structures = structures.iloc[nearest_first(structures, mass - window.mass_change)[:cap]]
                structures = structures.reset_index(drop=True)
                self.counts["windows capped"] += 1
            self.counts["structures read"] += len(structures)
            if not len(structures):
                continue
            scores = self._score_window(evidence, structures)
            if np.isnan(scores).all():
                self.counts["windows the reader could not read"] += 1
                continue
            first = best_first(scores)[: self.config.parents_per_window]
            keys = structures[STRUCTURE_KEY].to_numpy()
            smiles = structures[SMILES].to_numpy()
            masses = structures[EXACT_MASS].to_numpy(dtype=np.float64) if EXACT_MASS in structures else None
            for place in first:
                recorded_keys.append(str(keys[place]))
                recorded_scores.append(float(scores[place]))
                pmass = float(masses[place]) if masses is not None and np.isfinite(masses[place]) else None
                selected.append((str(keys[place]), str(smiles[place]), pmass, window))
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id, "parents", recorded_keys, recorded_scores, watch=SEED_WATCH
            )
        return selected

    def parents(self, evidence: MassEvidence) -> list[tuple[str, str, StructureEdit]]:
        """The parents to edit, as (key, SMILES, edit) for each of their window's moves: each window's first
        `parents_per_window` by the window scorer, the windows in their order."""
        return [
            (key, smiles, edit)
            for key, smiles, _, window in self._select_window_parents(evidence)
            for edit in window.edits
        ]

    def known_database_keys(self, evidence: MassEvidence) -> set[str]:
        """Database structure keys within `search_tolerance_ppm` of `evidence.neutral_mass`."""
        return set(
            self.structure_index.keys[
                self.structure_index.within(evidence.neutral_mass, self.config.search_tolerance_ppm)
            ]
        )

    def augment_products(
        self,
        evidence: MassEvidence,
        *,
        max_heavy_atoms: int | None = None,
        max_total_products: int | None = None,
    ) -> list[tuple[str, float]]:
        """Fast raw product enumeration for `PubchemEditAugmenter`: filters parents by exact mass conservation before
        RDKit reactions, avoids per-product `MolToInchiKey` / `exact_mass` re-parsing, and deduplicates by canonical
        SMILES (leaving tautomer `ConnectivityKeyer` + database key exclusion for the post-precut top-K shortlist)."""
        started_win = perf_counter()
        with self.run_timer.stage("pubchem-edits/windows"):
            selected = self._select_window_parents(evidence)
        self.seconds["windows"] += perf_counter() - started_win

        started_edit = perf_counter()
        out: list[tuple[str, float]] = []
        seen_smiles: set[str] = set()
        parents_edited = 0
        with self.run_timer.stage("pubchem-edits/products"):
            for _, smiles, parent_mass, window in selected:
                parent_err: float | None = None
                if parent_mass is not None:
                    err = float(np.median(mass_errors_ppm(evidence, parent_mass + window.mass_change)))
                    if abs(err) > self.config.mass_tolerance_ppm:
                        continue
                    parent_err = err
                parents_edited += len(window.edits)
                for product_smiles, _ in self.structure_editor.product_smiles_for_edits(
                    smiles,
                    window.edits,
                    flat=self.config.flat_parents,
                    max_heavy_atoms=max_heavy_atoms,
                ):
                    if product_smiles in seen_smiles:
                        continue
                    err_val = parent_err
                    if err_val is None:
                        pmass = exact_mass(product_smiles)
                        if pmass is None:
                            continue
                        err_val = float(np.median(mass_errors_ppm(evidence, pmass)))
                        if abs(err_val) > self.config.mass_tolerance_ppm:
                            continue
                    seen_smiles.add(product_smiles)
                    out.append((product_smiles, err_val))
                    if max_total_products is not None and len(out) >= max_total_products:
                        break
                if max_total_products is not None and len(out) >= max_total_products:
                    break
        self.seconds["editing"] += perf_counter() - started_edit
        self.counts.update(
            {
                "molecules": 1,
                "parents edited": parents_edited,
                "products made": len(out),
            }
        )
        return out

    def products(self, evidence: MassEvidence, parents: Sequence[tuple[str, str, StructureEdit]]) -> dict[str, str]:
        """Each distinct product of `parents` under their moves, by key, that is not a database structure of the
        molecule's mass (the other generators propose those): the first parent's SMILES of it."""
        known = set(
            self.structure_index.keys[
                self.structure_index.within(evidence.neutral_mass, self.config.search_tolerance_ppm)
            ]
        )
        products: dict[str, str] = {}
        flat: dict[str, str] = {}
        for _, smiles, edit in parents:
            if self.config.flat_parents:
                smiles = flat.setdefault(smiles, without_stereochemistry(smiles))
            for key, product in self.structure_editor.products(smiles, edit).items():
                if key not in known and key not in products:
                    products[key] = product
        if self.stage_recorder.recording:
            self.stage_recorder.record(evidence.molecule_id, "products", list(products))
        return products

    def ordered_products(self, evidence: MassEvidence, products: dict[str, str]) -> list[Candidate]:
        """The products of the molecule's mass as candidates with their towers' score, in `config.product_order`."""
        matched = []
        for key, smiles in products.items():
            product_mass = exact_mass(smiles)
            if product_mass is None:
                continue
            error = float(np.median(mass_errors_ppm(evidence, product_mass)))
            if abs(error) <= self.config.mass_tolerance_ppm:
                matched.append((key, smiles, error))
        if not matched:
            return []
        structures = [smiles for _, smiles, _ in matched]
        tower_scores = chunked_scores(self.structure_scorer, evidence, structures)
        if self.config.product_order == ProductOrder.TOWERS:
            order = np.lexsort(
                (
                    structures,
                    [abs(error) for _, _, error in matched],
                    -np.nan_to_num(tower_scores, nan=-np.inf),
                )
            )
        else:
            reader_scores = chunked_scores(self.window_scorer, evidence, structures)
            order = (
                best_first(reader_scores)
                if self.config.product_order == ProductOrder.READER
                else summed_rank_order(tower_scores, reader_scores)
            )
        return [
            Candidate(
                structure_key=matched[place][0],
                smiles=matched[place][1],
                score=0.0 if np.isnan(tower_scores[place]) else float(tower_scores[place]),
                mass_error_ppm=matched[place][2],
            )
            for place in order
        ]

    def log_summary(self) -> None:
        molecules = self.counts["molecules"]
        if molecules:
            logger.info(
                "PubChem's parents by window over %d molecules, a molecule on average: %.0f window structures, %.0f "
                "read after the formula cut, %.0f parents edited (a parent a move), %.0f products made, %.0f kept; "
                "seconds a molecule: %s",
                molecules,
                *(
                    self.counts[name] / molecules
                    for name in (
                        "window structures",
                        "structures read",
                        "parents edited",
                        "products made",
                        "products kept",
                    )
                ),
                ", ".join(f"{name} {seconds / molecules:.2f}" for name, seconds in self.seconds.items()) or "none",
            )
        if self.counts["failed molecules"] or self.counts["windows the reader could not read"]:
            logger.warning(
                "PubChem's parents by window: %d molecules failed and got no products; %d windows had no reading "
                "(no spectrum of the reader's adducts)",
                self.counts["failed molecules"],
                self.counts["windows the reader could not read"],
            )
        if self.counts["windows capped"]:
            logger.info(
                "PubChem's parents by window: %d windows cut to their %s structures nearest in mass",
                self.counts["windows capped"],
                self.config.structures_per_window,
            )


class PubchemEditGeneratorFactory(BaseCandidateGeneratorFactory):
    """Makes the group `pubchem-edits`'s generator for each run: the same table, editor and scorers over the run's
    structure database and its absent structures."""

    def __init__(
        self,
        pubchem_structure_repository: PubchemStructureRepository,
        structure_editor: StructureEditor,
        window_scorer: BaseStructureScorer | RoundTripWindowScorer,
        structure_scorer: BaseStructureScorer,
        config: PubchemEditGeneratorConfig,
        parent_formula_cut: ParentFormulaCut | None = None,
        run_timer: RunTimer = NO_TIMER,
        stored_bits_reader: StoredBitsReader | None = None,
        skip_rescorer: bool = False,
    ):
        if window_scorer is None or structure_scorer is None:
            raise ValueError("PubChem's parents by window need a window reader and the towers")
        if (config.formula_window_ppm is None) != (parent_formula_cut is None):
            raise ValueError("the formula cut and config.formula_window_ppm go together")
        self.pubchem_structure_repository = pubchem_structure_repository
        self.structure_editor = structure_editor
        self.window_scorer = window_scorer
        self.structure_scorer = structure_scorer
        self.config = config
        self.parent_formula_cut = parent_formula_cut
        self.run_timer = run_timer
        self.stored_bits_reader = stored_bits_reader
        self.skip_rescorer = skip_rescorer

    def generator(self, context: PoolContext) -> PubchemEditCandidateGenerator:
        absent_keys = context.absent_structures.structure_keys | context.absent_structures.connectivity_keys
        return PubchemEditCandidateGenerator(
            self.pubchem_structure_repository,
            self.structure_editor,
            self.window_scorer,
            self.structure_scorer,
            context.structure_index,
            self.config,
            absent_keys,
            self.parent_formula_cut,
            context.stage_recorder,
            self.run_timer,
            self.stored_bits_reader,
            skip_rescorer=self.skip_rescorer,
        )


class PubchemEditAugmenter:
    """Guarded post-finalist 3-window (`+CH2/-CH2/-O`) PubChem-edit augmenter with RTE top-50 pre-cut,
    FG + decoder judging, library-confidence skip (`max_library >= 0.75`), and True Seat-Pinning."""

    def __init__(
        self,
        generator: PubchemEditCandidateGenerator,
        precut_scorer: BaseStructureScorer,
        connectivity_keyer: ConnectivityKeyer,
        guard_config: RegioisomerConfig | None = None,
        *,
        forward_scorer: ForwardMatchScorer | FragmentExplanationScorer | None = None,
        decoder_judge: BaseStructureJudge | None = None,
        run_timer: RunTimer = NO_TIMER,
        max_neutral_mass: float | None = None,
        max_heavy_atoms: int | None = None,
        max_total_products: int | None = None,
        cosine_precut_k: int | None = None,
    ):
        if isinstance(precut_scorer, RoundTripWindowScorer):
            raise TypeError(
                "PubchemEditAugmenter precut_scorer must be scaled (e.g. RoundTripPlaceScorer), "
                "not raw RoundTripWindowScorer"
            )
        self.generator = generator
        self.precut_scorer = precut_scorer
        self.connectivity_keyer = connectivity_keyer
        self.guard_config = guard_config or RegioisomerConfig()
        self.forward_scorer = forward_scorer
        self.decoder_judge = decoder_judge
        self.run_timer = run_timer
        self.max_neutral_mass = max_neutral_mass
        self.max_heavy_atoms = max_heavy_atoms
        self.max_total_products = max_total_products
        self.cosine_precut_k = cosine_precut_k
        self.counts: Counter[str] = Counter()
        self.seconds: Counter[str] = Counter()

    def augment(
        self,
        evidence: MassEvidence,
        finalists: Sequence[PooledCandidate],
        *,
        existing_keys: Collection[str] = (),
        top_k: int = DEFAULT_TOP_K,
        allow_undocumented_catalog_consensus: bool = False,
    ) -> RegioisomerAugmentation:
        """Augment ``finalists`` with guarded 3-window PubChem 1-edit products, never displacing pinned seats."""
        base_ranking = [candidate.smiles for candidate in finalists[:top_k]]
        if not evidence.spectra or not finalists:
            self.counts["skipped empty"] += 1
            return RegioisomerAugmentation(triggered=False, skip_reason="empty", ranking=base_ranking)

        if self.max_neutral_mass is not None and evidence.neutral_mass > self.max_neutral_mass:
            self.counts["skipped mass-limit"] += 1
            return RegioisomerAugmentation(triggered=False, skip_reason="mass-limit", ranking=base_ranking)

        max_library = max((c.library_score for c in finalists[:top_k] if c.library_score is not None), default=0.0)
        if max_library >= self.guard_config.library_skip_threshold:
            self.counts["skipped library"] += 1
            return RegioisomerAugmentation(triggered=False, skip_reason="library-confidence", ranking=base_ranking)

        unpin_undoc = bool(
            self.guard_config.allow_undocumented_catalog_consensus or allow_undocumented_catalog_consensus
        )
        if len(finalists) >= top_k and all(
            _is_immovable_seat(candidate, self.guard_config)
            if unpin_undoc
            else _is_seat_protected(seat, candidate, self.guard_config)
            for seat, candidate in enumerate(finalists[:top_k])
        ):
            self.counts["skipped all-pinned"] += 1
            return RegioisomerAugmentation(triggered=False, skip_reason="all-pinned", ranking=base_ranking)

        try:
            return self._augment_triggered(
                evidence,
                finalists[:top_k],
                existing_keys=existing_keys,
                top_k=top_k,
                allow_undocumented_catalog_consensus=unpin_undoc,
            )
        except Exception:
            self.counts["failed molecules"] += 1
            logger.exception(
                "PubchemEditAugmenter failed on molecule %s: keeping original ranking", evidence.molecule_id
            )
            return RegioisomerAugmentation(triggered=True, skip_reason="error", ranking=base_ranking)

    def _enumerate_raw_candidates(
        self, evidence: MassEvidence, excluded: set[str]
    ) -> tuple[list[tuple[str | None, str, float]], set[str]]:
        """Enumerate candidate `(optional_skey, smiles, mass_error_ppm)` without calling `ConnectivityKeyer.key()`."""
        if hasattr(self.generator, "augment_products") and hasattr(self.generator, "known_database_keys"):
            raw_pairs = self.generator.augment_products(
                evidence,
                max_heavy_atoms=self.max_heavy_atoms,
                max_total_products=self.max_total_products,
            )
            known_db = self.generator.known_database_keys(evidence)
            return [(None, smi, err) for smi, err in raw_pairs], known_db
        parents = self.generator.parents(evidence)
        raw_products = self.generator.products(evidence, parents)
        items: list[tuple[str | None, str, float]] = []
        for skey, smiles in raw_products.items():
            if skey in excluded or skey[:CONNECTIVITY_KEY_LENGTH] in excluded:
                continue
            pmass = exact_mass(smiles)
            if pmass is None:
                continue
            err = float(np.median(mass_errors_ppm(evidence, pmass)))
            if abs(err) > self.generator.config.mass_tolerance_ppm:
                continue
            items.append((skey, smiles, err))
            if self.max_total_products is not None and len(items) >= self.max_total_products:
                break
        return items, set()

    def _augment_triggered(
        self,
        evidence: MassEvidence,
        finalists: Sequence[PooledCandidate],
        *,
        existing_keys: Collection[str],
        top_k: int,
        allow_undocumented_catalog_consensus: bool = False,
    ) -> RegioisomerAugmentation:
        base_ranking = [candidate.smiles for candidate in finalists]
        self.counts["triggered"] += 1
        cfg = self.guard_config

        excluded = set(existing_keys)
        for candidate in finalists:
            excluded.add(candidate.structure_key)
            excluded.add(candidate.structure_key[:CONNECTIVITY_KEY_LENGTH])
            ck = self.connectivity_keyer.key(candidate.smiles)
            if ck:
                excluded.add(ck)

        t0 = perf_counter()
        with self.run_timer.stage("pubchem-edits-aug/generate"):
            raw_items, known_db = self._enumerate_raw_candidates(evidence, excluded)
        self.seconds["generate"] += perf_counter() - t0

        self.counts["enumerated"] += len(raw_items)
        if not raw_items:
            return RegioisomerAugmentation(triggered=True, skip_reason="no-products", ranking=base_ranking)

        # Reference seat: first unpinned seat (or seat 0 when pool < top_k) so delta_fg/delta_rte/delta_decoder
        # measure competitiveness against the highest seat the product can actually compete for.
        unpinned_indices = [
            idx
            for idx, cand in enumerate(finalists)
            if not (
                _is_immovable_seat(cand, cfg)
                if allow_undocumented_catalog_consensus
                else _is_seat_protected(idx, cand, cfg)
            )
        ]
        ref_idx = unpinned_indices[0] if unpinned_indices else 0
        hydrate_indices = sorted(set(unpinned_indices) | {ref_idx})

        t1 = perf_counter()
        with self.run_timer.stage("pubchem-edits-aug/precut"):
            # Optional fast cosine-only pre-filter before running per-SMILES `one_bond_fragments` on all raw products.
            if (
                self.cosine_precut_k is not None
                and len(raw_items) > self.cosine_precut_k
                and hasattr(self.precut_scorer, "cosine_scores")
            ):
                cos = self.precut_scorer.cosine_scores(evidence.spectra, [smi for _, smi, _ in raw_items])
                if cos is not None and len(cos) == len(raw_items) and not np.isnan(cos).all():
                    top_cos = np.argsort(-np.nan_to_num(cos, nan=-np.inf), kind="stable")[: self.cosine_precut_k]
                    raw_items = [raw_items[int(i)] for i in top_cos.tolist()]

            # Selective finalist hydration: skip finalists already carrying an active-scorer `tower_score`.
            rte_fin_indices = [
                idx for idx in hydrate_indices if cfg.precut_network is not None or finalists[idx].tower_score is None
            ]
            prod_smiles = [smi for _, smi, _ in raw_items]
            to_score = prod_smiles + [finalists[idx].smiles for idx in rte_fin_indices]
            rte_all = chunked_scores(self.precut_scorer, evidence, to_score)
        self.seconds["precut"] += perf_counter() - t1

        prod_rte = rte_all[: len(raw_items)]
        fin_rte: dict[int, float] = {}
        for off, idx in enumerate(rte_fin_indices):
            fin_rte[idx] = float(rte_all[len(raw_items) + off])
        for idx in hydrate_indices:
            if idx not in fin_rte and finalists[idx].tower_score is not None:
                fin_rte[idx] = float(finalists[idx].tower_score)
        ref_rte = fin_rte[ref_idx]

        # Defer tautomer `ConnectivityKeyer.key()` & DB/existing-key filtering until AFTER RTE ranking so only
        # ~`precut_top_k` candidates pay RDKit `TautomerEnumerator` cost instead of all `300-1500+` raw products.
        order = np.argsort(-np.nan_to_num(prod_rte, nan=-np.inf), kind="stable")
        precut: list[tuple[tuple[str, str, str, float], float]] = []
        seen_cks: set[str] = set()
        for pos in order.tolist():
            score_val = float(prod_rte[pos])
            if not np.isfinite(score_val):
                continue
            skey_opt, smi, err = raw_items[pos]
            ck = self.connectivity_keyer.key(smi)
            if not ck or ck in seen_cks or ck in excluded or ck in known_db:
                continue
            skey = skey_opt or ck
            if skey in excluded or skey[:CONNECTIVITY_KEY_LENGTH] in excluded or skey in known_db:
                continue
            seen_cks.add(ck)
            precut.append(((skey, ck, smi, err), score_val))
            if len(precut) >= cfg.precut_top_k:
                break

        self.counts["precut"] += len(precut)
        if not precut:
            return RegioisomerAugmentation(
                triggered=True, skip_reason="no-precut", enumerated_count=len(raw_items), ranking=base_ranking
            )

        precut_smiles = [entry[2] for entry, _ in precut]
        precut_rte_arr = np.array([score for _, score in precut], dtype=np.float64)

        fg_arr: np.ndarray | None = None
        fin_fg: dict[int, float] = {}
        if self.forward_scorer is not None:
            fg_fin_indices = [
                idx
                for idx in hydrate_indices
                if cfg.forward_network is not None or finalists[idx].fragment_explanation is None
            ]
            t2 = perf_counter()
            with self.run_timer.stage("pubchem-edits-aug/forward"):
                fg_inputs = precut_smiles + [finalists[idx].smiles for idx in fg_fin_indices]
                fg_raw = self.forward_scorer.explained(evidence.spectra, fg_inputs)
            self.seconds["forward"] += perf_counter() - t2
            if fg_raw is not None:
                fg_all = np.asarray(fg_raw, dtype=np.float64)
                fg_arr = fg_all[: len(precut_smiles)]
                for off, idx in enumerate(fg_fin_indices):
                    val = float(fg_all[len(precut_smiles) + off])
                    if np.isfinite(val):
                        fin_fg[idx] = val
        ref_fg = fin_fg.get(ref_idx, finalists[ref_idx].fragment_explanation)

        dec_arr: np.ndarray | None = None
        dec_f_arr: np.ndarray | None = None
        fin_dec: dict[int, float] = {}
        if self.decoder_judge is not None and cfg.score_decoder:
            prelim_scores = score_regioisomers_rank(precut_rte_arr, fg_arr, None)
            dec_indices = np.argsort(-prelim_scores, kind="stable")[: cfg.decoder_top_k].tolist()
            dec_fin_indices = [
                idx
                for idx in hydrate_indices
                if cfg.decoder_network is not None or finalists[idx].decoder_score is None
            ]
            t3 = perf_counter()
            with self.run_timer.stage("pubchem-edits-aug/decoder"):
                dec_inputs = [precut_smiles[i] for i in dec_indices] + [
                    finalists[idx].smiles for idx in dec_fin_indices
                ]
                lp = self.decoder_judge.log_probabilities(evidence.spectra, dec_inputs)
            self.seconds["decoder"] += perf_counter() - t3
            dec_all = np.asarray([np.nan if v is None else float(v) for v in lp.given_spectra], dtype=np.float64)
            dec_f_all = np.asarray([np.nan if v is None else float(v) for v in lp.given_formula], dtype=np.float64)
            dec_arr = np.full(len(precut_smiles), np.nan, dtype=np.float64)
            dec_f_arr = np.full(len(precut_smiles), np.nan, dtype=np.float64)
            for out_pos, cand_idx in enumerate(dec_indices):
                dec_arr[cand_idx] = dec_all[out_pos]
                dec_f_arr[cand_idx] = dec_f_all[out_pos]
            for off, idx in enumerate(dec_fin_indices):
                val = float(dec_all[len(dec_indices) + off])
                if np.isfinite(val):
                    fin_dec[idx] = val
        ref_dec = fin_dec.get(ref_idx, finalists[ref_idx].decoder_score)

        rank_scores = score_regioisomers_rank(precut_rte_arr, fg_arr, dec_arr)
        scored: list[ScoredRegioisomer] = []
        mass_errs: list[float] = []
        ref_cand = finalists[ref_idx]
        for idx, ((skey, ck, smi, err), rte_val) in enumerate(precut):
            d_rte = rte_val - ref_rte
            fg_val = float(fg_arr[idx]) if (fg_arr is not None and np.isfinite(fg_arr[idx])) else None
            d_fg = (fg_val - ref_fg) if (fg_val is not None and ref_fg is not None) else None
            dec_val = float(dec_arr[idx]) if (dec_arr is not None and np.isfinite(dec_arr[idx])) else None
            dec_f_val = float(dec_f_arr[idx]) if (dec_f_arr is not None and np.isfinite(dec_f_arr[idx])) else None
            d_dec = (dec_val - ref_dec) if (dec_val is not None and ref_dec is not None) else None

            fg_ok = (d_fg >= cfg.min_delta_fg) if d_fg is not None else True
            rte_ok = d_rte >= cfg.min_delta_rte
            if cfg.min_delta_decoder is not None and dec_arr is not None:
                dec_ok = d_dec is not None and d_dec >= cfg.min_delta_decoder
            else:
                dec_ok = True
            scored.append(
                ScoredRegioisomer(
                    structure_key=skey,
                    connectivity_key=ck,
                    smiles=smi,
                    shift_name="pubchem_edit",
                    parent_index=ref_idx,
                    parent_key=ref_cand.structure_key,
                    parent_smiles=ref_cand.smiles,
                    rte_score=rte_val,
                    parent_rte_score=ref_rte,
                    delta_rte=d_rte,
                    fg_score=fg_val,
                    parent_fg_score=ref_fg,
                    delta_fg=d_fg,
                    decoder_score=dec_val,
                    decoder_formula_score=dec_f_val,
                    parent_decoder_score=ref_dec,
                    delta_decoder=d_dec,
                    rank_score=float(rank_scores[idx]),
                    qualified=bool(fg_ok and rte_ok and dec_ok),
                )
            )
            mass_errs.append(err)

        sort_order = sorted(range(len(scored)), key=lambda i: (-scored[i].rank_score, scored[i].structure_key))
        scored = [scored[i] for i in sort_order]
        mass_errs = [mass_errs[i] for i in sort_order]
        qualified_count = sum(item.qualified for item in scored)
        self.counts["qualified"] += qualified_count

        hydrated_finalists = list(finalists)
        for idx in hydrate_indices:
            updates: dict[str, float] = {"tower_score": fin_rte[idx]}
            if idx in fin_fg:
                updates["fragment_explanation"] = fin_fg[idx]
            if idx in fin_dec:
                updates["decoder_score"] = fin_dec[idx]
            hydrated_finalists[idx] = hydrated_finalists[idx].model_copy(update=updates)

        new_ranking, inserted = insert_guarded_regioisomers(
            hydrated_finalists,
            scored,
            cfg,
            mass_errors=mass_errs,
            top_k=top_k,
            group=PoolGroupName.PUBCHEM_EDITS,
        )
        self.counts["inserted"] += len(inserted)
        return RegioisomerAugmentation(
            triggered=True,
            enumerated_count=len(raw_items),
            precut_count=len(precut),
            qualified_count=qualified_count,
            inserted_count=len(inserted),
            ranking=new_ranking,
            inserted=inserted,
            scored=scored,
        )

    def log_summary(self) -> None:
        triggered = self.counts["triggered"]
        skips = ", ".join(
            f"{name.removeprefix('skipped ')} {self.counts[name]}"
            for name in ("skipped empty", "skipped mass-limit", "skipped library", "skipped all-pinned")
            if self.counts[name]
        )
        if triggered:
            stage_s = ", ".join(f"{name} {sec / triggered:.2f}s" for name, sec in self.seconds.items()) or "none"
            logger.info(
                "PubchemEditAugmenter: %d triggered (%s); per triggered mol: %.1f raw, %.1f precut, %.2f qualified, "
                "%.2f inserted; seconds: %s",
                triggered,
                skips or "no skips",
                self.counts["enumerated"] / triggered,
                self.counts["precut"] / triggered,
                self.counts["qualified"] / triggered,
                self.counts["inserted"] / triggered,
                stage_s,
            )
        elif skips:
            logger.info("PubchemEditAugmenter: 0 triggered (%s)", skips)
        if self.counts["failed molecules"]:
            logger.warning("PubchemEditAugmenter: %d molecules failed", self.counts["failed molecules"])
        self.generator.log_summary()


class PubchemEditAugmenterFactory:
    """Binds a per-run `PoolContext` (`structure_index`, `absent_structures`, `stage_recorder`) to a fresh
    `PubchemEditAugmenter` so Class-3 held-out structures never leak as PubChem parents across splits."""

    def __init__(
        self,
        generator_factory: PubchemEditGeneratorFactory,
        precut_scorer: BaseStructureScorer,
        connectivity_keyer: ConnectivityKeyer,
        guard_config: RegioisomerConfig,
        *,
        forward_scorer: ForwardMatchScorer | FragmentExplanationScorer | None = None,
        decoder_judge: BaseStructureJudge | None = None,
        run_timer: RunTimer = NO_TIMER,
        max_neutral_mass: float | None = None,
        max_heavy_atoms: int | None = None,
        max_total_products: int | None = None,
        cosine_precut_k: int | None = None,
    ):
        if isinstance(precut_scorer, RoundTripWindowScorer):
            raise TypeError(
                "PubchemEditAugmenterFactory precut_scorer must be scaled (e.g. RoundTripPlaceScorer), "
                "not raw RoundTripWindowScorer"
            )
        self.generator_factory = generator_factory
        self.precut_scorer = precut_scorer
        self.connectivity_keyer = connectivity_keyer
        self.guard_config = guard_config
        self.forward_scorer = forward_scorer
        self.decoder_judge = decoder_judge
        self.run_timer = run_timer
        self.max_neutral_mass = max_neutral_mass
        self.max_heavy_atoms = max_heavy_atoms
        self.max_total_products = max_total_products
        self.cosine_precut_k = cosine_precut_k

    def augmenter(self, context: PoolContext) -> PubchemEditAugmenter:
        return PubchemEditAugmenter(
            self.generator_factory.generator(context),
            self.precut_scorer,
            self.connectivity_keyer,
            self.guard_config,
            forward_scorer=self.forward_scorer,
            decoder_judge=self.decoder_judge,
            run_timer=self.run_timer,
            max_neutral_mass=self.max_neutral_mass,
            max_heavy_atoms=self.max_heavy_atoms,
            max_total_products=self.max_total_products,
            cosine_precut_k=self.cosine_precut_k,
        )
