
import logging
from collections import Counter
from collections.abc import Collection, Sequence
from time import perf_counter
from typing import NamedTuple

import lightgbm
import numpy as np

from src.candidates.analog_generator import AnalogCandidateGenerator
from src.candidates.base import BaseCandidateGenerator, BaseCandidateGeneratorFactory
from src.candidates.datamodels import Candidate, EditGeneratorConfig, MassEvidence, PoolContext
from src.candidates.edit_parent_ranker import (
    EDIT_NAME_TO_ID,
    BaseEditParentRanker,
    CompositeEditParentRanker,
    RichEditParentFeatureExtractor,
    _z_gap_lrank,
    filter_applicable_parents,
)
from src.candidates.listwise_bagging import query_offsets, subsample_query_groups
from src.candidates.mass_evidence import mass_errors_ppm
from src.candidates.record_chooser import ChooserMatches, RecordMatchChooser, chosen_order, combined_scores
from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.candidates.round_trip_place_scorer import RoundTripPlaceScorer
from src.candidates.round_trip_window_scorer import RoundTripWindowScorer
from src.candidates.stage_recorder import NULL_GROUP_RECORDER, SEED_WATCH, GroupStageRecorder
from src.candidates.structure_index import StructureIndex
from src.candidates.structure_table import EXACT_MASS
from src.chem.mass import exact_mass
from src.chem.structure_edit import StructureEdit, StructureEditor, without_stereochemistry
from src.common.run_timer import NO_TIMER, RunTimer
from src.joint.fingerprint_scorer import FingerprintSeparationScorer
from src.round_trip_encoder.scorer import RoundTripScorer
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY
from src.towers.base import BaseStructureScorer

logger = logging.getLogger(__name__)

DATABASE, PUBCHEM = "database", "pubchem"
# The structure scorer reads this many structures at a time: PubChem gives a molecule some 22,000 parents.
SCORED_AT_ONCE = 8192
EDIT_PARENT_FEATURES: tuple[str, ...] = (
    "rte_own",
    "rte_own_z",
    "rte_own_gap",
    "rte_virtual_product",
    "rte_vp_z",
    "rte_vp_gap",
    "rte_vp_minus_own",
    "fg_shifted_match",
    "fg_shifted_z",
    "edit_id",
    "edit_mass_change",
    "abs_edit_mass_change",
    "mass_error_ppm",
    "source_is_pubchem",
    "top_analog_shifted_mass_ppm",
)


def _z_and_gap(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Within-molecule z-score and gap to the best finite score; NaN where missing."""
    arr = np.asarray(values, dtype=np.float64)
    z = np.full(len(arr), np.nan, dtype=np.float64)
    gap = np.full(len(arr), np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    if not valid.any():
        return z, gap
    best = float(arr[valid].max())
    spread = max(float(arr[valid].std()), 1e-9)
    z[valid] = (arr[valid] - float(arr[valid].mean())) / spread
    gap[valid] = best - arr[valid]
    return z, gap


def edit_parent_feature_matrix(
    evidence: MassEvidence,
    parents: Sequence["EditParent"],
    rte_own: np.ndarray | None,
    rte_virtual_product: np.ndarray | None = None,
    fg_shifted_match: np.ndarray | None = None,
    top_analog_masses: Sequence[float] | None = None,
) -> np.ndarray:
    """Build the `EDIT_PARENT_FEATURES` matrix `(len(parents), 15)` for opt-in edit-parent ranking."""
    count = len(parents)
    matrix = np.full((count, len(EDIT_PARENT_FEATURES)), np.nan, dtype=np.float64)
    if not count:
        return matrix
    col = {name: i for i, name in enumerate(EDIT_PARENT_FEATURES)}
    own = np.full(count, np.nan, dtype=np.float64) if rte_own is None else np.asarray(rte_own, dtype=np.float64)
    vp = (
        np.full(count, np.nan, dtype=np.float64)
        if rte_virtual_product is None
        else np.asarray(rte_virtual_product, dtype=np.float64)
    )
    fg = (
        np.full(count, np.nan, dtype=np.float64)
        if fg_shifted_match is None
        else np.asarray(fg_shifted_match, dtype=np.float64)
    )
    own_z, own_gap = _z_and_gap(own)
    vp_z, vp_gap = _z_and_gap(vp)
    fg_z, _ = _z_and_gap(fg)

    matrix[:, col["rte_own"]] = own
    matrix[:, col["rte_own_z"]] = own_z
    matrix[:, col["rte_own_gap"]] = own_gap
    matrix[:, col["rte_virtual_product"]] = vp
    matrix[:, col["rte_vp_z"]] = vp_z
    matrix[:, col["rte_vp_gap"]] = vp_gap
    both = np.isfinite(own) & np.isfinite(vp)
    matrix[both, col["rte_vp_minus_own"]] = vp[both] - own[both]
    matrix[:, col["fg_shifted_match"]] = fg
    matrix[:, col["fg_shifted_z"]] = fg_z

    neutral_mass = evidence.neutral_mass
    analog_arr = (
        np.asarray(top_analog_masses, dtype=np.float64)
        if top_analog_masses is not None and len(top_analog_masses)
        else None
    )
    for row, parent in enumerate(parents):
        change = float(parent.edit.mass_change)
        matrix[row, col["edit_id"]] = float(EDIT_NAME_TO_ID.get(parent.edit.name, -1))
        matrix[row, col["edit_mass_change"]] = change
        matrix[row, col["abs_edit_mass_change"]] = abs(change)
        matrix[row, col["source_is_pubchem"]] = 1.0 if parent.source == PUBCHEM else 0.0
        target_mass = neutral_mass - change
        if parent.exact_mass is not None and target_mass > 0.0:
            matrix[row, col["mass_error_ppm"]] = abs(float(parent.exact_mass) - target_mass) / target_mass * 1e6
        if analog_arr is not None and parent.exact_mass is not None and parent.exact_mass > 0.0:
            matrix[row, col["top_analog_shifted_mass_ppm"]] = float(
                np.min(np.abs(analog_arr - float(parent.exact_mass))) / float(parent.exact_mass) * 1e6
            )
    return matrix


class BlendEditParentRanker(BaseEditParentRanker):
    """Zero-artifact z-score blend of `rte_own`, `rte_virtual_product`, and optional `fg_shifted_match`."""

    def __init__(self, own_weight: float = 0.5, vp_weight: float = 0.5, fg_weight: float = 0.0):
        self.own_weight = float(own_weight)
        self.vp_weight = float(vp_weight)
        self.fg_weight = float(fg_weight)
        self._col = {name: i for i, name in enumerate(EDIT_PARENT_FEATURES)}

    def scores(self, features: np.ndarray) -> np.ndarray:
        if not len(features):
            return np.zeros(0, dtype=np.float64)
        total = np.zeros(len(features), dtype=np.float64)
        weight_sum = np.zeros(len(features), dtype=np.float64)
        for name, weight in (
            ("rte_own_z", self.own_weight),
            ("rte_vp_z", self.vp_weight),
            ("fg_shifted_z", self.fg_weight),
        ):
            if weight == 0.0:
                continue
            vals = features[:, self._col[name]]
            finite = np.isfinite(vals)
            total[finite] += weight * vals[finite]
            weight_sum[finite] += abs(weight)
        out = np.full(len(features), -np.inf, dtype=np.float64)
        has_any = weight_sum > 0.0
        out[has_any] = total[has_any] / weight_sum[has_any]
        return out


class LightGBMEditParentRanker(BaseEditParentRanker):

    def __init__(
        self,
        model_texts: Sequence[str],
        features: Sequence[str] = EDIT_PARENT_FEATURES,
        threads: int = 1,
    ):
        if not model_texts:
            raise ValueError("LightGBMEditParentRanker requires at least one model_text")
        unknown = [name for name in features if name not in EDIT_PARENT_FEATURES]
        if unknown:
            raise ValueError(f"Unknown edit-parent features: {unknown}")
        self.boosters = tuple(lightgbm.Booster(model_str=text) for text in model_texts)
        self.features = tuple(features)
        self.columns = [EDIT_PARENT_FEATURES.index(name) for name in features]
        self.threads = threads

    def scores(self, features: np.ndarray) -> np.ndarray:
        if not len(features):
            return np.zeros(0, dtype=np.float64)
        selected = features[:, self.columns]
        if len(self.boosters) == 1:
            return np.asarray(self.boosters[0].predict(selected, num_threads=self.threads), dtype=np.float64)
        return np.mean(
            [np.asarray(b.predict(selected, num_threads=self.threads), dtype=np.float64) for b in self.boosters],
            axis=0,
        )


def fit_edit_parent_ranker(
    features: np.ndarray,
    labels: np.ndarray,
    group_sizes: np.ndarray,
    *,
    feature_names: Sequence[str] = EDIT_PARENT_FEATURES,
    rounds: int = 80,
    num_leaves: int = 15,
    min_data_in_leaf: int = 30,
    lambda_l2: float = 5.0,
    learning_rate: float = 0.05,
    bag: int = 5,
    threads: int = 2,
) -> LightGBMEditParentRanker:
    """Fit a bagged `listwise-softmax` LightGBM edit-parent chooser with ghost-row filtering and query bagging."""
    sizes = np.asarray(group_sizes, dtype=np.int64)
    y = np.asarray(labels, dtype=np.float64)
    x = np.asarray(features, dtype=np.float64)
    starts = np.cumsum(np.concatenate(([0], sizes[:-1]))) if len(sizes) else np.empty(0, dtype=np.int64)
    has_pos = np.add.reduceat(y, starts) > 0.0 if len(sizes) else np.zeros(0, dtype=bool)
    keep_mask = np.repeat(has_pos, sizes) if len(sizes) else np.zeros(0, dtype=bool)
    x_active, y_active = x[keep_mask], y[keep_mask]
    active_sizes = sizes[has_pos]

    def _make_fobj(member_sizes: np.ndarray, member_starts: np.ndarray):
        def fobj(preds: np.ndarray, dataset: lightgbm.Dataset) -> tuple[np.ndarray, np.ndarray]:
            lbl = dataset.get_label()
            y_sums = np.add.reduceat(lbl, member_starts)
            row_max = np.repeat(np.maximum.reduceat(preds, member_starts), member_sizes)
            exp_v = np.exp(preds - row_max)
            probs = exp_v / np.repeat(np.add.reduceat(exp_v, member_starts), member_sizes)
            y_norm = lbl / np.repeat(np.where(y_sums > 0.0, y_sums, 1.0), member_sizes)
            return probs - y_norm, np.maximum(probs * (1.0 - probs), 1e-6)

        return fobj

    model_texts: list[str] = []
    for member in range(bag):
        seed = 101 + member
        q_idx, r_idx = subsample_query_groups(active_sizes, fraction=0.8, seed=seed + 31)
        member_sizes = active_sizes[q_idx]
        member_starts = query_offsets(member_sizes)
        ds = lightgbm.Dataset(x_active[r_idx], y_active[r_idx], free_raw_data=False)
        ds.set_group(member_sizes)
        params = {
            "objective": _make_fobj(member_sizes, member_starts),
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "min_data_in_leaf": min_data_in_leaf,
            "lambda_l2": lambda_l2,
            "feature_fraction": 0.8,
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "seed": seed,
            "feature_fraction_seed": seed + 17,
            "bagging_seed": seed + 31,
            "num_threads": threads,
            "force_col_wise": True,
            "deterministic": True,
            "verbosity": -1,
        }
        booster = lightgbm.train(params, ds, num_boost_round=rounds)
        model_texts.append(booster.model_to_string())
    return LightGBMEditParentRanker(model_texts, features=feature_names, threads=1)


class EditParent(NamedTuple):
    """A structure to edit under one edit, where it was found ("database" or "pubchem") and its exact mass as the
    source gives it."""

    edit: StructureEdit
    structure_key: str
    smiles: str
    source: str
    exact_mass: float | None = None


class EditCandidateGenerator(BaseCandidateGenerator):
    """Proposes one-edit products of known structures, the one the structure scorer rates highest first."""

    def __init__(
        self,
        pubchem_structure_repository: PubchemStructureRepository | None,
        structure_editor: StructureEditor,
        structure_scorer: BaseStructureScorer,
        structure_index: StructureIndex,
        config: EditGeneratorConfig,
        absent_structure_keys: Collection[str] = (),
        stage_recorder: GroupStageRecorder = NULL_GROUP_RECORDER,
        record_chooser: RecordMatchChooser | None = None,
        run_timer: RunTimer = NO_TIMER,
        product_scorer: BaseStructureScorer | None = None,
        virtual_product_scorer: RoundTripPlaceScorer | None = None,
        parent_ranker: BaseEditParentRanker | None = None,
        separation_scorer: FingerprintSeparationScorer | None = None,
        analog_generator: AnalogCandidateGenerator | None = None,
    ):
        """`pubchem_structure_repository` is read for parents when `config.pubchem_parent_tolerance_ppm` is set."""
        if config.pubchem_parent_tolerance_ppm is not None and pubchem_structure_repository is None:
            raise ValueError("parents from PubChem need PubChem's structures")
        if config.parent_chooser is not None and record_chooser is None:
            raise ValueError("the parent chooser needs a record chooser to read the parents' records")
        self.pubchem_structure_repository = pubchem_structure_repository
        self.structure_editor = structure_editor
        self.structure_scorer = structure_scorer
        self.product_scorer = product_scorer or structure_scorer
        # When set, the parents are chosen by the round-trip encoder reading each as its product under its move (spec
        # 0075, the form "virtual product"), not by `structure_scorer` reading each as itself.
        self.virtual_product_scorer = virtual_product_scorer
        self.parent_ranker = parent_ranker
        self.separation_scorer = separation_scorer
        self.analog_generator = analog_generator
        self._rich_extractor: RichEditParentFeatureExtractor | None = None
        if isinstance(parent_ranker, CompositeEditParentRanker):
            rte_window_scorer = self._resolve_rte_window_scorer()
            rte_scorer = (
                rte_window_scorer.round_trip_scorer if rte_window_scorer is not None else self._resolve_rte_scorer()
            )
            if rte_scorer is None:
                raise ValueError(
                    "CompositeEditParentRanker requires a RoundTripScorer or RoundTripPlaceScorer on the edit generator"
                )
            self._rich_extractor = RichEditParentFeatureExtractor(
                rte_scorer,
                rte_window_scorer=rte_window_scorer,
                separation_scorer=separation_scorer
                if isinstance(separation_scorer, FingerprintSeparationScorer)
                else None,
                analog_generator=analog_generator,
                transitions=parent_ranker.transitions,
                adapter=parent_ranker.adapter,
            )
        self.structure_index = structure_index
        self.config = config
        self.absent_structure_keys = frozenset(absent_structure_keys)

        self.stage_recorder = stage_recorder
        self.record_chooser = record_chooser

        self.run_timer = run_timer
        # What the run did, summed over its molecules: read by `log_summary`.
        self.counts: Counter[str] = Counter()
        self.seconds: Counter[str] = Counter()

    def _resolve_rte_window_scorer(self) -> RoundTripWindowScorer | None:
        for candidate in (self.virtual_product_scorer, self.structure_scorer, self.product_scorer):
            if isinstance(candidate, RoundTripPlaceScorer):
                return candidate.round_trip_window_scorer
        return None

    def _resolve_rte_scorer(self) -> RoundTripScorer | None:
        for candidate in (self.virtual_product_scorer, self.structure_scorer, self.product_scorer):
            if isinstance(candidate, RoundTripPlaceScorer):
                return candidate.round_trip_window_scorer.round_trip_scorer
            if isinstance(candidate, RoundTripScorer):
                return candidate
        return None

    def generate(self, evidence: MassEvidence) -> list[Candidate]:
        """The products for the molecule of `evidence`, best first. Whatever fails for one molecule (a window read,
        RDKit, the scorer) leaves it without edit products, logged and counted, and never stops the run: the molecule
        is still ranked from the pool's other candidates."""
        if not evidence.spectra:
            return []
        try:
            return self._generated(evidence)
        except Exception:
            self.counts["failed molecules"] += 1
            logger.exception("The edit generator failed on molecule %s: it gets no edit products", evidence.molecule_id)
            return []

    def _generated(self, evidence: MassEvidence) -> list[Candidate]:
        with self.run_timer.stage("edits/parents"):
            parents = self.parents(evidence)
            if self.config.product_precut_parents is not None or self.config.productive_parents:
                ordered_parents, ordered_scores, query_sep_logits = self._ordered_parents(evidence, parents)
            else:
                ordered_parents = self.best_parents(evidence, parents)
                ordered_scores = np.zeros(len(ordered_parents), dtype=np.float64)
                query_sep_logits = None
        if self.config.product_precut_parents is not None:
            parents_edited, total_made, kept = self._seat_protected_products(
                evidence, ordered_parents, ordered_scores, query_sep_logits
            )
        elif self.config.productive_parents:
            started = perf_counter()
            with self.run_timer.stage("edits/products"):
                products, parents_edited = self._productive_products(evidence, ordered_parents)
            self.seconds["editing"] += perf_counter() - started
            started = perf_counter()
            with self.run_timer.stage("edits/proposed"):
                candidates = self.scored_products(evidence, products)
            self.seconds["scoring products"] += perf_counter() - started
            total_made = len(candidates)
            kept = candidates[: self.config.products]
        else:
            parents_edited = len(ordered_parents)
            started = perf_counter()
            with self.run_timer.stage("edits/products"):
                products = self.products(evidence, ordered_parents)
            self.seconds["editing"] += perf_counter() - started
            started = perf_counter()
            with self.run_timer.stage("edits/proposed"):
                candidates = self.scored_products(evidence, products)
            self.seconds["scoring products"] += perf_counter() - started
            total_made = len(candidates)
            kept = candidates[: self.config.products]
        counts = {
            "molecules": 1,
            "database parents": sum(parent.source == DATABASE for parent in parents),
            "pubchem parents": sum(parent.source == PUBCHEM for parent in parents),
            "parents edited": parents_edited,
            "products made": total_made,
            "products kept": len(kept),
        }
        self.counts.update(counts)
        logger.debug(
            "Edits of molecule %s: %d parents from the database, %d from PubChem, %d edited, %d products made, %d kept",
            evidence.molecule_id,
            counts["database parents"],
            counts["pubchem parents"],
            counts["parents edited"],
            counts["products made"],
            counts["products kept"],
        )
        return kept

    def parents(self, evidence: MassEvidence) -> list[EditParent]:
        """Every parent of the molecule of `evidence`: for each edit, the database's structures within
        `mass_tolerance_ppm` of the molecule's mass less the edit's mass change, then PubChem's within
        `pubchem_parent_tolerance_ppm` of it that the database doesn't give under that edit. A structure is one parent
        an edit, whichever source holds it."""
        mass = evidence.neutral_mass
        index = self.structure_index
        parents = [
            EditParent(edit, index.keys[position], index.smiles[position], DATABASE, float(index.masses[position]))
            for edit in self.structure_editor.edits
            for position in self.structure_index.within(mass - edit.mass_change, self.config.mass_tolerance_ppm)
        ]
        tolerance, pubchem = self.config.pubchem_parent_tolerance_ppm, self.pubchem_structure_repository
        if tolerance is None or pubchem is None:
            return parents
        started = perf_counter()
        held = {(parent.edit.name, parent.structure_key) for parent in parents}
        # Edits of the same mass change share one window: "saturate a double bond" and "reduce a carbonyl" both add H2.
        by_change: dict[float, list[StructureEdit]] = {}
        for edit in self.structure_editor.edits:
            by_change.setdefault(round(edit.mass_change, 6), []).append(edit)
        # Each PubChem parent with how far, in ppm, its mass is from its edit's shifted mass: the cut reads it.
        found: list[tuple[float, EditParent]] = []
        for edits in by_change.values():
            centre = mass - edits[0].mass_change
            margin = centre * tolerance * 1e-6
            window = pubchem.structures_between(centre - margin, centre + margin)
            deviations = np.abs(window[EXACT_MASS].to_numpy() - centre) / centre * 1e6
            for key, smiles, deviation, parent_mass in zip(
                window[STRUCTURE_KEY], window[SMILES], deviations, window[EXACT_MASS], strict=True
            ):
                if key in self.absent_structure_keys:
                    continue
                for edit in edits:
                    if (edit.name, key) not in held:
                        found.append((float(deviation), EditParent(edit, key, smiles, PUBCHEM, float(parent_mass))))
        cap = self.config.pubchem_parents_read
        if cap is not None and len(found) > cap:
            # The same parents every run: the nearest to their shifted mass, then by key and edit; kept in the order
            # they were read.
            edit_order = {edit.name: place for place, edit in enumerate(self.structure_editor.edits)}
            nearest = sorted(
                range(len(found)),
                key=lambda place: (
                    found[place][0],
                    found[place][1].structure_key,
                    edit_order[found[place][1].edit.name],
                ),
            )[:cap]
            self.counts["capped molecules"] += 1
            logger.info(
                "Molecule %s: %d parents from PubChem, the %d nearest to their shifted mass kept",
                evidence.molecule_id,
                len(found),
                cap,
            )
            found = [found[place] for place in sorted(nearest)]
        parents.extend(parent for _, parent in found)
        self.seconds["reading PubChem"] += perf_counter() - started
        return parents

    def best_parents(self, evidence: MassEvidence, parents: Sequence[EditParent]) -> list[EditParent]:
        """All of `parents`, the one the structure scorer rates highest against the molecule's spectra first, cut to         `config.parents`."""
        ordered, _, _ = self._ordered_parents(evidence, parents)
        return ordered[: self.config.parents]

    def _ordered_parents(
        self, evidence: MassEvidence, parents: Sequence[EditParent]
    ) -> tuple[list[EditParent], np.ndarray, np.ndarray | None]:
        """Return `(ordered_parents, ordered_scores, optional_query_sep_logits)` across all candidate parents."""
        if not parents:
            return [], np.zeros(0, dtype=np.float64), None
        active_parents: Sequence[EditParent] = parents
        site_counts: np.ndarray | None = None
        if self.config.filter_applicable or self._rich_extractor is not None:
            active_parents, site_counts = filter_applicable_parents(parents, self.structure_editor)
            if not active_parents:
                return [], np.zeros(0, dtype=np.float64), None
        if self._rich_extractor is not None:
            return self._ranked_parents_rich(evidence, active_parents, site_counts)
        if self.parent_ranker is not None:
            ordered, ordered_scores = self._ranked_parents(evidence, active_parents)
            return ordered, ordered_scores, None
        started = perf_counter()
        scores = self.parent_scores(evidence, active_parents)
        self.seconds["scoring parents"] += perf_counter() - started
        parent_order = np.argsort(-scores, kind="stable")
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id,
                "parents",
                [str(active_parents[index].structure_key) for index in parent_order],
                scores[parent_order].tolist(),
                watch=SEED_WATCH,
            )
        if self.config.parent_chooser is not None:
            parent_order = self.chosen_parent_order(evidence, active_parents, scores, parent_order)
        return [active_parents[index] for index in parent_order], scores[parent_order], None

    def chosen_parent_order(
        self, evidence: MassEvidence, parents: Sequence[EditParent], scores: np.ndarray, parent_order: np.ndarray
    ) -> np.ndarray:
        """`parent_order` (the towers') with its first `recorded` ordered by the towers' score plus the weight times
        each parent's shifted match, the rest after them. Whatever fails leaves the towers' order, logged and
        counted: the molecule still gets its products."""
        chooser = self.config.parent_chooser
        started = perf_counter()
        try:
            chooser_matches = self.parent_matches(evidence, [parents[index] for index in parent_order])
        except Exception:
            self.counts["chooser failures"] += 1
            logger.exception(
                "The parent chooser failed on molecule %s: its parents are the towers' alone", evidence.molecule_id
            )
            return parent_order
        finally:
            self.seconds["choosing parents"] += perf_counter() - started
        if chooser_matches is None:
            self.counts["molecules the chooser could not read"] += 1
            return parent_order
        self.counts["parents recorded"] += chooser_matches.recorded
        self.counts["parent records made"] += chooser_matches.made
        considered = min(len(parent_order), chooser.recorded)
        if chooser_matches.recorded < considered:
            self.counts["molecules with records cut"] += 1
            logger.info(
                "Molecule %s: the parent chooser read %d of the towers' first %d parents (at most %d records made)",
                evidence.molecule_id,
                chooser_matches.recorded,
                considered,
                chooser.made_at_most,
            )
        ordered_scores = scores[parent_order]
        order = chosen_order(ordered_scores, chooser_matches, chooser.weight)
        chosen = parent_order[order]
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id,
                "parents-chosen",
                [str(parents[index].structure_key) for index in chosen[:considered]],
                combined_scores(ordered_scores, chooser_matches, chooser.weight)[order][:considered].tolist(),
                watch=SEED_WATCH,
            )
        return chosen

    def parent_matches(self, evidence: MassEvidence, ordered_parents: Sequence[EditParent]) -> ChooserMatches | None:
        """The shifted match (the plain one without `shifted`) of the first `recorded` of `ordered_parents` that the
        bound on records made allows; None when no spectrum of the molecule can vote. A parent's shift is its
        edit's mass change: a fragment holding the edited group weighs that much more in the product."""
        chooser = self.config.parent_chooser
        first = ordered_parents[: chooser.recorded]
        known = all(parent.exact_mass is not None for parent in first)
        return self.record_chooser.matches(
            evidence.spectra,
            [parent.smiles for parent in first],
            np.array([parent.edit.mass_change for parent in first]) if chooser.shifted else None,
            chooser.made_at_most,
            [parent.structure_key for parent in first] if known else None,
            [parent.exact_mass for parent in first] if known else None,
        )

    def _own_scores(self, evidence: MassEvidence, parents: Sequence[EditParent]) -> np.ndarray:
        """Each parent scored as itself by `structure_scorer`, deduplicated by SMILES."""
        distinct = list(dict.fromkeys(parent.smiles for parent in parents))
        scores = np.concatenate(
            [
                self.structure_scorer.scores(evidence.spectra, distinct[start : start + SCORED_AT_ONCE])
                for start in range(0, len(distinct), SCORED_AT_ONCE)
            ]
        )
        by_smiles = dict(zip(distinct, scores, strict=True))
        return np.array([by_smiles[parent.smiles] for parent in parents], dtype=np.float64)

    def _virtual_product_scores(self, evidence: MassEvidence, parents: Sequence[EditParent]) -> np.ndarray:
        assert self.virtual_product_scorer is not None
        return np.concatenate(
            [
                self.virtual_product_scorer.virtual_product_scores(
                    evidence.spectra,
                    [(parent.smiles, parent.edit) for parent in parents[start : start + SCORED_AT_ONCE]],
                )
                for start in range(0, len(parents), SCORED_AT_ONCE)
            ]
        )

    def _ranked_parents(
        self, evidence: MassEvidence, parents: Sequence[EditParent]
    ) -> tuple[list[EditParent], np.ndarray]:
        assert self.parent_ranker is not None
        started = perf_counter()
        own_scores = self._own_scores(evidence, parents)
        vp_scores = self._virtual_product_scores(evidence, parents) if self.virtual_product_scorer is not None else None
        self.seconds["scoring parents"] += perf_counter() - started
        fg_shifted: np.ndarray | None = None
        if self.config.parent_chooser is not None and self.record_chooser is not None:
            pre_scores = vp_scores if vp_scores is not None else own_scores
            pre_order = np.argsort(-np.nan_to_num(pre_scores, nan=-np.inf), kind="stable")
            chooser_started = perf_counter()
            try:
                matches = self.parent_matches(evidence, [parents[i] for i in pre_order])
            except Exception:
                self.counts["chooser failures"] += 1
                matches = None
            finally:
                self.seconds["choosing parents"] += perf_counter() - chooser_started
            if matches is not None and matches.recorded:
                fg_shifted = np.full(len(parents), np.nan, dtype=np.float64)
                fg_shifted[pre_order[: matches.recorded]] = matches.matches
                self.counts["parents recorded"] += matches.recorded
                self.counts["parent records made"] += matches.made
        features = edit_parent_feature_matrix(evidence, parents, own_scores, vp_scores, fg_shifted)
        ranked_scores = self.parent_ranker.scores(features)
        parent_order = np.argsort(-np.nan_to_num(ranked_scores, nan=-np.inf), kind="stable")
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id,
                "parents",
                [str(parents[index].structure_key) for index in parent_order],
                ranked_scores[parent_order].tolist(),
                watch=SEED_WATCH,
            )
        return [parents[index] for index in parent_order], ranked_scores[parent_order]

    def _ranked_parents_rich(
        self,
        evidence: MassEvidence,
        parents: Sequence[EditParent],
        site_counts: np.ndarray | None,
    ) -> tuple[list[EditParent], np.ndarray, np.ndarray | None]:
        assert self._rich_extractor is not None and self.parent_ranker is not None
        started = perf_counter()
        extracted = self._rich_extractor.extract(evidence, parents, site_counts=site_counts)
        ranked_scores = self.parent_ranker.scores(extracted.matrix)
        self.seconds["scoring parents"] += perf_counter() - started
        parent_order = np.argsort(-np.nan_to_num(ranked_scores, nan=-np.inf), kind="stable")
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id,
                "parents",
                [str(parents[index].structure_key) for index in parent_order],
                ranked_scores[parent_order].tolist(),
                watch=SEED_WATCH,
            )
        return [parents[index] for index in parent_order], ranked_scores[parent_order], extracted.query_sep_logits

    def _productive_products(
        self, evidence: MassEvidence, ordered_parents: Sequence[EditParent]
    ) -> tuple[dict[str, str], int]:
        """Iterate `ordered_parents` until `config.parents` parents have each produced >= 1 novel mass-matched
        product, skipping unproductive parents whose products are already in the DB or fail mass tolerance."""
        mass = evidence.neutral_mass
        known = set(self.structure_index.keys[self.structure_index.within(mass, self.config.search_tolerance_ppm)])
        products: dict[str, str] = {}
        places: dict[str, int] = {}
        productive = 0
        edited_count = 0
        for place, parent in enumerate(ordered_parents):
            if productive >= self.config.parents:
                break
            edited_count += 1
            edited = without_stereochemistry(parent.smiles) if self.config.flat_parents else parent.smiles
            added_this = 0
            for key, smiles in self.structure_editor.products(edited, parent.edit).items():
                if key in known or key in products:
                    continue
                product_mass = exact_mass(smiles)
                if product_mass is None:
                    continue
                errors = mass_errors_ppm(evidence, product_mass)
                if np.median(np.abs(errors)) <= self.config.mass_tolerance_ppm:
                    products[key] = smiles
                    places[key] = place
                    added_this += 1
            if added_this > 0:
                productive += 1
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id, "products", list(products), [-places[key] for key in products]
            )
        return products, edited_count

    def _seat_protected_products(
        self,
        evidence: MassEvidence,
        ordered_parents: Sequence[EditParent],
        ordered_scores: np.ndarray,
        query_sep_logits: np.ndarray | None,
    ) -> tuple[int, int, list[Candidate]]:
        assert self.config.product_precut_parents is not None
        precut = min(len(ordered_parents), self.config.product_precut_parents)
        protected = self.config.protected_parents if self.config.protected_parents is not None else self.config.parents
        mass = evidence.neutral_mass
        known = set(self.structure_index.keys[self.structure_index.within(mass, self.config.search_tolerance_ppm)])

        started = perf_counter()
        # key -> (smiles, first_parent_rank, best_parent_score, median_mass_error_ppm)
        records: dict[str, tuple[str, int, float, float]] = {}
        with self.run_timer.stage("edits/products"):
            for rank in range(precut):
                parent = ordered_parents[rank]
                p_score = float(ordered_scores[rank]) if rank < len(ordered_scores) else 0.0
                edited = without_stereochemistry(parent.smiles) if self.config.flat_parents else parent.smiles
                for key, smiles in self.structure_editor.products(edited, parent.edit).items():
                    if key in known:
                        continue
                    if key in records:
                        old = records[key]
                        if p_score > old[2]:
                            records[key] = (old[0], old[1], p_score, old[3])
                        continue
                    product_mass = exact_mass(smiles)
                    if product_mass is None:
                        continue
                    errors = mass_errors_ppm(evidence, product_mass)
                    if np.median(np.abs(errors)) <= self.config.mass_tolerance_ppm:
                        records[key] = (smiles, rank, p_score, float(np.median(errors)))
            if self.stage_recorder.recording:
                self.stage_recorder.record(
                    evidence.molecule_id, "products", list(records), [-records[k][1] for k in records]
                )
        self.seconds["editing"] += perf_counter() - started
        if not records:
            return precut, 0, []

        keys_all = list(records)
        smis_all = [records[k][0] for k in keys_all]
        prank_all = np.array([records[k][1] for k in keys_all], dtype=np.int32)
        pscore_all = np.array([records[k][2] for k in keys_all], dtype=np.float64)
        merr_all = [records[k][3] for k in keys_all]

        started = perf_counter()
        with self.run_timer.stage("edits/proposed"):
            prod_scores = np.asarray(self.product_scorer.scores(evidence.spectra, smis_all), dtype=np.float64)
            z_prod, _, _ = _z_gap_lrank(prod_scores)
            z_prod = np.nan_to_num(z_prod, nan=-10.0)
            sep_vec = query_sep_logits
            if sep_vec is None and isinstance(self.separation_scorer, FingerprintSeparationScorer):
                sep_vec = self.separation_scorer.logits(evidence.spectra)
            if (
                sep_vec is not None
                and np.isfinite(sep_vec).all()
                and isinstance(self.separation_scorer, FingerprintSeparationScorer)
            ):
                sep_p = self.separation_scorer.structure_fingerprinter.bits(smis_all).astype(np.float64) @ sep_vec
                z_sep, _, _ = _z_gap_lrank(sep_p)
                z_sep = np.nan_to_num(z_sep, nan=-10.0)
                prod_exact = 0.5 * z_prod + 0.5 * z_sep
            else:
                prod_exact = z_prod
            z_par, _, _ = _z_gap_lrank(pscore_all)
            z_par = np.nan_to_num(z_par, nan=-10.0)
            prod_hybrid = 0.55 * prod_exact + 0.45 * z_par

            is_prot = prank_all < protected
            prot_idx = np.flatnonzero(is_prot)
            rest_idx = np.flatnonzero(~is_prot)
            cap = self.config.products
            if cap is None:
                chosen = np.arange(len(keys_all), dtype=np.int64)
            elif len(prot_idx) >= cap:
                chosen = prot_idx[np.argsort(-prod_hybrid[prot_idx], kind="stable")[:cap]]
            else:
                rem = cap - len(prot_idx)
                extra = (
                    rest_idx[np.argsort(-prod_hybrid[rest_idx], kind="stable")[:rem]]
                    if len(rest_idx)
                    else np.empty(0, dtype=np.int64)
                )
                chosen = np.concatenate([prot_idx, extra])

            candidates = [
                Candidate(
                    structure_key=keys_all[int(i)],
                    smiles=smis_all[int(i)],
                    score=float(prod_scores[int(i)]),
                    mass_error_ppm=merr_all[int(i)],
                )
                for i in chosen
            ]
            candidates.sort(key=lambda candidate: (-candidate.score, abs(candidate.mass_error_ppm), candidate.smiles))
        self.seconds["scoring products"] += perf_counter() - started
        return precut, len(keys_all), candidates

    def parent_scores(self, evidence: MassEvidence, parents: Sequence[EditParent]) -> np.ndarray:
        """The structure scorer's score of each of `parents`: each distinct structure is scored once. With the virtual
        product scorer, each parent under its edit is read as its product (one structure, two edits: two scores)."""
        if self.virtual_product_scorer is not None:
            return self._virtual_product_scores(evidence, parents)
        return self._own_scores(evidence, parents)

    def products(self, evidence: MassEvidence, parents: Sequence[EditParent]) -> dict[str, str]:
        """Each distinct product of `parents` under their edits, by key, that is not a database structure of the
        molecule's mass: the other generators propose those. With `config.flat_parents` each parent is edited
        without its stereochemistry."""
        mass = evidence.neutral_mass
        known = set(self.structure_index.keys[self.structure_index.within(mass, self.config.search_tolerance_ppm)])
        products: dict[str, str] = {}

        places: dict[str, int] = {}
        for place, parent in enumerate(parents):
            edited = without_stereochemistry(parent.smiles) if self.config.flat_parents else parent.smiles
            for key, smiles in self.structure_editor.products(edited, parent.edit).items():
                if key not in known and key not in products:
                    products[key] = smiles
                    places[key] = place
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id, "products", list(products), [-places[key] for key in products]
            )
        return products

    def scored_products(self, evidence: MassEvidence, products: dict[str, str]) -> list[Candidate]:
        """The products whose mass matches the molecule's, as candidates scored by the structure scorer, the best
        first."""
        matched = []
        for key, smiles in products.items():
            product_mass = exact_mass(smiles)
            if product_mass is None:
                continue
            errors = mass_errors_ppm(evidence, product_mass)
            if np.median(np.abs(errors)) <= self.config.mass_tolerance_ppm:
                matched.append((key, smiles, float(np.median(errors))))
        if not matched:
            return []
        scores = self.product_scorer.scores(evidence.spectra, [smiles for _, smiles, _ in matched])
        candidates = [
            Candidate(structure_key=key, smiles=smiles, score=float(score), mass_error_ppm=mass_error)
            for (key, smiles, mass_error), score in zip(matched, scores, strict=True)
        ]
        candidates.sort(key=lambda candidate: (-candidate.score, abs(candidate.mass_error_ppm), candidate.smiles))
        return candidates

    def log_summary(self) -> None:
        molecules = self.counts["molecules"]
        if molecules:
            logger.info(
                "The edit generator over %d molecules, a molecule on average: %.0f parents from the database, %.0f "
                "from PubChem, %.0f edited, %.0f products made, %.0f kept; seconds a molecule: %s",
                molecules,
                *(
                    self.counts[name] / molecules
                    for name in (
                        "database parents",
                        "pubchem parents",
                        "parents edited",
                        "products made",
                        "products kept",
                    )
                ),
                ", ".join(f"{name} {seconds / molecules:.2f}" for name, seconds in self.seconds.items()) or "none",
            )
        if self.config.parent_chooser is not None and molecules:
            logger.info(
                "The parent chooser over %d molecules, a molecule on average: %.0f parents read by their records, "
                "%.0f records made now; %d molecules with the records cut by the bound, %d it could not read (no "
                "spectrum votes), %d failures (their parents the towers' alone)",
                molecules,
                self.counts["parents recorded"] / molecules,
                self.counts["parent records made"] / molecules,
                self.counts["molecules with records cut"],
                self.counts["molecules the chooser could not read"],
                self.counts["chooser failures"],
            )
        if self.counts["capped molecules"] or self.counts["failed molecules"]:
            logger.warning(
                "The edit generator: %d molecules had their PubChem parents cut to %s; %d failed and got no edit "
                "products",
                self.counts["capped molecules"],
                self.config.pubchem_parents_read,
                self.counts["failed molecules"],
            )


class EditGeneratorFactory(BaseCandidateGeneratorFactory):

    def __init__(
        self,
        pubchem_structure_repository: PubchemStructureRepository | None,
        structure_editor: StructureEditor,
        structure_scorer: BaseStructureScorer,
        config: EditGeneratorConfig,
        record_chooser: RecordMatchChooser | None = None,
        run_timer: RunTimer = NO_TIMER,
        product_scorer: BaseStructureScorer | None = None,
        virtual_product_scorer: RoundTripPlaceScorer | None = None,
        parent_ranker: BaseEditParentRanker | None = None,
        separation_scorer: FingerprintSeparationScorer | None = None,
    ):
        if structure_scorer is None:
            raise ValueError("the edit generator needs a structure scorer to choose the parents and score the products")
        if config.pubchem_parent_tolerance_ppm is not None and pubchem_structure_repository is None:
            raise ValueError("parents from PubChem need PubChem's structures")
        if config.parent_chooser is not None and record_chooser is None:
            raise ValueError("the parent chooser needs a record chooser to read the parents' records")
        self.pubchem_structure_repository = pubchem_structure_repository
        self.structure_editor = structure_editor
        self.structure_scorer = structure_scorer
        self.config = config
        self.record_chooser = record_chooser
        self.run_timer = run_timer
        self.product_scorer = product_scorer
        self.virtual_product_scorer = virtual_product_scorer
        self.parent_ranker = parent_ranker
        self.separation_scorer = separation_scorer

    def generator(self, context: PoolContext) -> EditCandidateGenerator:
        return EditCandidateGenerator(
            self.pubchem_structure_repository,
            self.structure_editor,
            self.structure_scorer,
            context.structure_index,
            self.config,
            context.absent_structures.structure_keys,
            context.stage_recorder,
            self.record_chooser,
            self.run_timer,
            self.product_scorer,
            self.virtual_product_scorer,
            self.parent_ranker,
            self.separation_scorer,
            context.analog_generator,
        )
