
import logging
from collections import Counter
from collections.abc import Collection, Sequence
from time import perf_counter

import numpy as np
import pandas as pd

from src.candidates.base import BaseCandidateGenerator, BaseCandidateGeneratorFactory
from src.candidates.datamodels import Candidate, MassEvidence, PoolContext, PubchemGeneratorConfig, WindowFit
from src.candidates.documented_structures import DocumentedStructures
from src.candidates.pubchem_admission import PubchemWindowAdmission
from src.candidates.pubchem_ion_vector import PubchemIonCorrection, PubchemIonWindow
from src.candidates.record_chooser import (
    RecordMatchChooser,
    chosen_order,
    combined_scores,
    precut_pubchem_indices,
)
from src.candidates.repository.pubchem_structure_repository import TABLE_ROW, PubchemStructureRepository
from src.candidates.round_trip_place_scorer import ROUND_TRIP_PLACE_SCALE, RoundTripPlaceScorer
from src.candidates.round_trip_window_scorer import RoundTripWindowScorer
from src.candidates.stage_recorder import (
    CHOOSER_LIST,
    DOCUMENTATION_LIST,
    DOCUMENTATION_ORDER,
    NULL_GROUP_RECORDER,
    ROUND_TRIP_LIST,
    ROUND_TRIP_ORDER,
    SEPARATION_LIST,
    SEPARATION_ORDER,
    GroupStageRecorder,
)
from src.candidates.structure_index import StructureIndex
from src.candidates.structure_table import EXACT_MASS
from src.chem.adduct import mass_error_ppm
from src.common.content_hash import content_fingerprint
from src.common.run_timer import NO_TIMER, RunTimer
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY
from src.towers.base import BaseStructureScorer

logger = logging.getLogger(__name__)


class PubchemCandidateGenerator(BaseCandidateGenerator):
    """Proposes PubChem's structures that match the molecule's mass, the one the structure scorer rates highest
    first."""

    def __init__(
        self,
        pubchem_structure_repository: PubchemStructureRepository,
        structure_scorer: BaseStructureScorer,
        structure_index: StructureIndex,
        config: PubchemGeneratorConfig,
        absent_structure_keys: Collection[str] = (),
        documented_structure_keys: Collection[str] = (),
        stage_recorder: GroupStageRecorder = NULL_GROUP_RECORDER,
        record_chooser: RecordMatchChooser | None = None,
        run_timer: RunTimer = NO_TIMER,
        separation_scorer: BaseStructureScorer | None = None,
        documented_structures: DocumentedStructures | None = None,
        window_fit: bool = False,
        round_trip_scorer: RoundTripWindowScorer | None = None,
        term_scorer: BaseStructureScorer | None = None,
        admission: PubchemWindowAdmission | None = None,
    ):
        """`structure_index` is the structure database: a structure it holds is its candidate, not PubChem's."""
        refuse_lists_without_inputs(
            config, record_chooser, separation_scorer, documented_structures, window_fit, round_trip_scorer
        )
        self.term_scorer = term_scorer
        self.admission = admission
        self.separation_scorer = separation_scorer
        self.round_trip_scorer = round_trip_scorer
        self.documented_structures = documented_structures
        self.pubchem_structure_repository = pubchem_structure_repository
        self.structure_scorer = structure_scorer
        self.structure_index = structure_index
        self.config = config
        self.absent_structure_keys = frozenset(absent_structure_keys)
        self.documented_structure_keys = frozenset(documented_structure_keys)
        self.window_fit = window_fit

        self.stage_recorder = stage_recorder
        self.record_chooser = record_chooser

        self.run_timer = run_timer
        # What the chooser did, summed over the run's molecules: read by `log_summary`.
        self.counts: Counter[str] = Counter()
        self.seconds: Counter[str] = Counter()
        # Most recent molecule's matched PubChem window lookup for O(1) `beam ∩ PubChem` rescue (reset per query).
        self.last_window_by_key: dict[str, tuple[str, float, int | None]] = {}
        self._last_window_fit: tuple[float | None, float | None] = (None, None)

    def generate(self, evidence: MassEvidence) -> list[Candidate]:
        return self.generate_with_ion_window(evidence)[0]

    def generate_with_ion_window(
        self, evidence: MassEvidence, correction: PubchemIonCorrection | None = None
    ) -> tuple[list[Candidate], PubchemIonWindow | None]:
        """Run the original chooser and, on the enabled route, carry its same-window donor scores to admission."""
        self.last_window_by_key = {}
        self._last_window_fit = (None, None)
        ion_window = None
        if not evidence.spectra:
            return [], None
        with self.run_timer.stage("pubchem/window"):
            structures, keys, errors, matched = self._window(evidence)
        if not len(matched):
            if self.stage_recorder.recording:
                self.stage_recorder.record(evidence.molecule_id, "selected", [], [], [])
            return [], None
        window_rows = structures[TABLE_ROW].to_numpy()[matched] if TABLE_ROW in structures else None
        smiles = structures[SMILES].to_numpy()[matched].tolist()
        matched_keys = keys[matched]
        median_errors = np.median(errors[:, matched], axis=0)
        window_by_key: dict[str, tuple[str, float, int | None]] = {}
        for idx in range(len(matched)):
            k_str = str(matched_keys[idx])
            if k_str not in window_by_key:
                row_id = int(window_rows[idx]) if window_rows is not None else None
                window_by_key[k_str] = (smiles[idx], float(median_errors[idx]), row_id)
        self.last_window_by_key = window_by_key
        with self.run_timer.stage("pubchem/selected"):
            if self.config.round_trip_only:
                best, order, whole = self._rank_round_trip(evidence, keys[matched], smiles, window_rows)
                if self.admission is not None:
                    with self.run_timer.stage(":admission"):
                        primary = best if getattr(self.round_trip_scorer, "rich_admission", None) is not None else order
                        best = self.admission.select(evidence, primary, order, smiles, keys[matched], window_rows)
                scores = np.asarray(whole * ROUND_TRIP_PLACE_SCALE, dtype=np.float64)
            else:
                if correction is not None and correction.applies(evidence):
                    if not isinstance(self.structure_scorer, RoundTripPlaceScorer):
                        raise ValueError("PubChem ion correction requires B's native whole-window scorer")
                    native = self.structure_scorer.round_trip_window_scorer
                    whole, graphs = native.whole_and_graph_vectors(evidence.spectra, smiles, window_rows)
                    scores = np.nan_to_num(whole, nan=0.0) * ROUND_TRIP_PLACE_SCALE
                    ion_window = PubchemIonWindow(
                        keys[matched],
                        smiles,
                        correction.scores(native.round_trip_scorer, evidence, graphs),
                        scores,
                        np.median(errors[:, matched], axis=0),
                    )
                else:
                    scores = place_scores(self.structure_scorer, evidence, smiles, window_rows)
                order = np.argsort(-scores, kind="stable")
                best = order[: self.config.proposed]
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id,
                "selected",
                [str(keys[matched[place]]) for place in order],
                scores[order].tolist(),
                [smiles[place] for place in order],
            )
        if self.admission is not None and self.stage_recorder.recording:
            self._record_list(evidence.molecule_id, "admission", best, scores, keys[matched], smiles)
        if self.config.chooser is not None:
            with self.run_timer.stage("pubchem/chosen"):
                best = self.chosen(
                    evidence,
                    best,
                    scores,
                    [smiles[place] for place in best],
                    keys[matched[best]],
                    structures[EXACT_MASS].to_numpy()[matched[best]],
                )
        # The separation score of every matched structure, once, when the window's fit reads it; the lists reuse it.
        separation_scores = None
        if self.window_fit:
            with self.run_timer.stage("pubchem/window-fit"):
                separation_scores = self.window_separation_scores(evidence, smiles)
        if self.config.has_lists and not self.config.round_trip_only:
            with self.run_timer.stage("pubchem/lists"):
                best = self.with_lists(evidence, best, keys[matched], smiles, separation_scores, window_rows)
        fit_mean, fit_spread = self._window_fit(separation_scores, keys[matched])
        self._last_window_fit = (fit_mean, fit_spread)
        if self.term_scorer is not None and len(best):

            with self.run_timer.stage("pubchem/term"):
                kept = list(best)
                term = place_scores(
                    self.term_scorer,
                    evidence,
                    [smiles[place] for place in kept],
                    window_rows[kept] if window_rows is not None else None,
                )
            scores = scores.astype(np.float64, copy=True)
            scores[kept] = term
        rank_admissions = (
            self.config.round_trip_only
            and getattr(self.round_trip_scorer, "rich_admission", None) is not None
            and getattr(self.config, "admission", None) != "rte200-image200-source100"
        )
        pool = [
            Candidate(
                structure_key=str(keys[matched[place]]),
                smiles=smiles[place],
                score=float(scores[place]),
                mass_error_ppm=float(np.median(errors[:, matched[place]])),
                window_fit_mean=fit_mean,
                window_fit_spread=fit_spread,
                pubchem_admission_rank=seat if rank_admissions else None,
            )
            for seat, place in enumerate(best, 1)
        ]
        pool.sort(key=lambda candidate: (-candidate.score, abs(candidate.mass_error_ppm), candidate.smiles))
        return pool, ion_window

    def score_rescued_keys(
        self,
        evidence: MassEvidence,
        rescued_keys: Sequence[str],
        *,
        existing_keys: Collection[str] = (),
    ) -> list[Candidate]:
        """Score exact beam-PubChem catalog keys from the current query's cached mass window (`< 5 ms`).

        Strictly admits ONLY keys present in `self.last_window_by_key` (never invents non-PubChem structures).
        """
        if not rescued_keys or not self.last_window_by_key or not evidence.spectra:
            return []
        existing = set(existing_keys)
        items: list[tuple[str, str, float, int | None]] = []
        seen: set[str] = set()
        for key in rescued_keys:
            if key in existing or key in seen:
                continue
            entry = self.last_window_by_key.get(key)
            if entry is None:
                continue
            seen.add(key)
            items.append((key, entry[0], entry[1], entry[2]))
        if not items:
            return []
        scorer = self.term_scorer if self.term_scorer is not None else self.structure_scorer
        smiles_list = [item[1] for item in items]
        rows_arr = (
            np.asarray([item[3] for item in items], dtype=np.int64)
            if all(item[3] is not None for item in items)
            else None
        )
        scores = place_scores(scorer, evidence, smiles_list, rows_arr)
        fit_mean, fit_spread = self._last_window_fit
        return [
            Candidate(
                structure_key=key,
                smiles=smi,
                score=float(sc),
                mass_error_ppm=err,
                window_fit_mean=fit_mean,
                window_fit_spread=fit_spread,
            )
            for (key, smi, err, _), sc in zip(items, scores, strict=True)
        ]

    def _window(self, evidence: MassEvidence) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        """PubChem's structures within the search tolerance of the molecule's mass, their keys, each spectrum's
        precursor error against each, and the places of the matched ones: within the mass tolerance and not the
        database's, an absent structure or a documented group's."""
        mass = evidence.neutral_mass
        margin = mass * self.config.search_tolerance_ppm * 1e-6
        if self._reads_rows:
            # Each structure's row in the table: the round-trip list reads its stored fragments by it.
            structures = self.pubchem_structure_repository.structures_between(
                mass - margin, mass + margin, with_rows=True
            )
        else:
            structures = self.pubchem_structure_repository.structures_between(mass - margin, mass + margin)
        known = set(self.structure_index.keys[self.structure_index.within(mass, self.config.search_tolerance_ppm)])
        keys = structures[STRUCTURE_KEY].to_numpy()
        if self.stage_recorder.recording:
            self.stage_recorder.record(evidence.molecule_id, "window", keys.tolist())
        errors = self._mass_errors(evidence, structures[EXACT_MASS].to_numpy())
        matched = np.flatnonzero(
            (np.median(np.abs(errors), axis=0) <= self.config.mass_tolerance_ppm)
            & np.array(
                [
                    key not in known
                    and key not in self.absent_structure_keys
                    and key not in self.documented_structure_keys
                    for key in keys
                ],
                dtype=bool,
            )
        )
        return structures, keys, errors, matched

    @property
    def _reads_rows(self) -> bool:
        listed = (
            bool(self.config.round_trip_first)
            and self.round_trip_scorer is not None
            and (self.round_trip_scorer.reads_rows)
        )
        placed = any(
            isinstance(scorer, RoundTripPlaceScorer) and scorer.reads_rows
            for scorer in (self.structure_scorer, self.term_scorer)
        )
        return listed or placed or self.config.admission == "rte200-image200-source100"

    def matched_window(self, evidence: MassEvidence) -> tuple[np.ndarray, list[str]]:
        """The matched window's structure keys and SMILES, in PubChem's order: what the towers score and what the
        lists of section 17 are drawn from. `first-stage lists` compares the lists on it without the towers."""
        structures, keys, _, matched = self._window(evidence)
        return keys[matched], structures[SMILES].to_numpy()[matched].tolist()

    def chosen(
        self,
        evidence: MassEvidence,
        best: np.ndarray,
        scores: np.ndarray,
        best_smiles: list[str],
        best_keys: np.ndarray,
        best_masses: np.ndarray,
    ) -> np.ndarray:
        """Of `best` (the towers' first `proposed`, places among the matched structures), the `pooled` best by the
        chooser (with optional cheap `RTE + pt-fp-sep-all` Stage-1 pre-cut `precut_limit` before 2-FG synthetic record
        generation, and optional doc-protected quota union `chooser_doc_quota`), the rest dropped. Whatever fails keeps
        the towers' first `pooled`, logged and counted: the molecule still gets PubChem's candidates."""
        chooser = self.config.chooser
        started = perf_counter()
        self.counts["molecules"] += 1

        work_best = best
        work_smiles = best_smiles
        work_keys = best_keys
        work_masses = best_masses
        precomputed_fp_sep: np.ndarray | None = None

        if self.config.precut_limit is not None and len(best) > self.config.precut_limit:
            sep_scorer = (
                self.separation_scorer
                if self.separation_scorer is not None
                else getattr(self.record_chooser, "separation_scorer", None)
            )
            fp_sep_prop: np.ndarray | None = None
            if sep_scorer is not None:
                try:
                    fp_sep_prop = np.concatenate(
                        [
                            np.asarray(sep_scorer.scores(evidence.spectra, best_smiles[start:end]), dtype=np.float64)
                            for start, end in chunks(len(best_smiles), SEPARATION_CHUNK)
                        ]
                        or [np.zeros(0, dtype=np.float64)]
                    )
                except Exception:
                    self.counts["precut separation failures"] += 1
                    logger.exception(
                        "PubChem precut separation scorer failed on molecule %s: falling back to RTE precut",
                        evidence.molecule_id,
                    )
                    fp_sep_prop = None
            sel = precut_pubchem_indices(
                scores[best],
                fp_sep_prop,
                self.config.precut_limit,
                sep_weight=0.35 if self.config.precut_sep_weight is None else self.config.precut_sep_weight,
                rte_floor=self.config.precut_rte_floor or 0,
                sep_floor=self.config.precut_sep_floor or 0,
                keys=best_keys,
            )
            work_best = best[sel]
            work_smiles = [best_smiles[int(i)] for i in sel]
            work_keys = best_keys[sel]
            work_masses = best_masses[sel]
            if fp_sep_prop is not None:
                precomputed_fp_sep = fp_sep_prop[sel]
            self.counts["precut molecules"] += 1
            self.counts["precut structures"] += len(work_best)

        try:
            if precomputed_fp_sep is not None:
                chooser_matches = self.record_chooser.matches(
                    evidence.spectra,
                    work_smiles,
                    None,
                    chooser.made_at_most,
                    list(work_keys),
                    list(work_masses),
                    precomputed_fp_separation=precomputed_fp_sep,
                )
            else:
                chooser_matches = self.record_chooser.matches(
                    evidence.spectra, work_smiles, None, chooser.made_at_most, list(work_keys), list(work_masses)
                )
        except Exception:
            self.counts["chooser failures"] += 1
            logger.exception(
                "PubChem's chooser failed on molecule %s: the towers' first are kept", evidence.molecule_id
            )
            return work_best[: self.config.pooled]
        finally:
            self.seconds["choosing"] += perf_counter() - started
        if chooser_matches is None:
            self.counts["molecules the chooser could not read"] += 1
            return work_best[: self.config.pooled]
        self.counts["structures recorded"] += chooser_matches.recorded
        self.counts["records made"] += chooser_matches.made
        if chooser_matches.recorded < len(work_best):
            self.counts["molecules with records cut"] += 1
            logger.info(
                "Molecule %s: PubChem's chooser read %d of the towers' first %d (at most %d records made)",
                evidence.molecule_id,
                chooser_matches.recorded,
                len(work_best),
                chooser.made_at_most,
            )
        ordered_scores = scores[work_best]
        if self.config.chooser_doc_quota is not None:
            order = chosen_order(
                ordered_scores,
                chooser_matches,
                chooser.weight,
                pooled=self.config.pooled,
                doc_quota=self.config.chooser_doc_quota,
                keys=work_keys,
            )
        else:
            order = chosen_order(ordered_scores, chooser_matches, chooser.weight)
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id,
                "chosen",
                [str(work_keys[place]) for place in order],
                combined_scores(ordered_scores, chooser_matches, chooser.weight)[order].tolist(),
                [work_smiles[place] for place in order],
            )
        return work_best[order[: self.config.pooled]]

    def _window_fit(
        self, separation_scores: np.ndarray | None, window_keys: np.ndarray
    ) -> tuple[float | None, float | None]:
        """The window's fit of the molecule (`window_fit`), counted; (None, None) without the setting, and for a
        molecule whose window the separation score could not read."""
        if separation_scores is None:
            return None, None
        fit = window_fit(separation_scores, window_keys)
        if fit is None:
            self.counts["molecules without the window's fit"] += 1
            return None, None
        self.counts["molecules with the window's fit"] += 1
        self.counts["structures of the window's fit"] += fit.structures
        return fit.mean, fit.spread

    def with_lists(
        self,
        evidence: MassEvidence,
        chooser_list: np.ndarray,
        window_keys: np.ndarray,
        window_smiles: list[str],
        separation_scores: np.ndarray | None = None,
        window_rows: np.ndarray | None = None,
    ) -> np.ndarray:
        molecule_id = evidence.molecule_id
        recording = self.stage_recorder.recording
        self.counts["molecules with lists"] += 1
        places = [int(place) for place in chooser_list]
        if recording:
            self.stage_recorder.record(molecule_id, CHOOSER_LIST, [str(window_keys[place]) for place in places])
        in_group = {str(window_keys[place]) for place in places}
        for name, listed in (
            (SEPARATION_LIST, self._separation_list(evidence, window_keys, window_smiles, separation_scores)),
            (DOCUMENTATION_LIST, self._documentation_list(evidence, window_keys, window_smiles)),
            (ROUND_TRIP_LIST, self._round_trip_list(evidence, window_keys, window_smiles, window_rows)),
        ):
            if listed is None:
                continue
            new = [place for place in listed if str(window_keys[place]) not in in_group]
            in_group.update(str(window_keys[place]) for place in new)
            places += new
            self.counts[f"{name} structures"] += len(listed)
            self.counts[f"{name} structures new to the group"] += len(new)
        self.counts["structures in the groups"] += len(places)
        return np.array(places, dtype=np.int64)

    def window_separation_scores(self, evidence: MassEvidence, window_smiles: list[str]) -> np.ndarray:
        """The separation score of each matched structure; NaN for all on a molecule the score fails on (logged and
        counted: a run never stops on one molecule)."""
        try:
            # A chunk at a time: the scorer makes a dense matrix of the structures' bits, 32 KB a structure as floats,
            # and a window can hold 50,000 structures.
            return np.concatenate(
                [
                    np.asarray(self.separation_scorer.scores(evidence.spectra, window_smiles[start:end]), np.float64)
                    for start, end in chunks(len(window_smiles), SEPARATION_CHUNK)
                ]
                or [np.zeros(0)]
            )
        except Exception:
            self.counts["molecules the separation score failed on"] += 1
            logger.exception(
                "The separation score failed on molecule %s: PubChem's group has no separation list and no window fit",
                evidence.molecule_id,
            )
            return np.full(len(window_smiles), np.nan)

    def _separation_list(
        self,
        evidence: MassEvidence,
        window_keys: np.ndarray,
        window_smiles: list[str],
        separation_scores: np.ndarray | None = None,
    ) -> list[int] | None:
        """The first `separation_first` distinct structures of the matched window by the separation score, best
        first; None without the setting. Empty for a molecule with no spectrum the network reads or one the score
        fails on (counted). `separation_scores`: the window's, when computed already."""
        if not self.config.separation_first:
            return None
        scores = (
            separation_scores
            if separation_scores is not None
            else self.window_separation_scores(evidence, window_smiles)
        )
        if np.isnan(scores).all():
            self.counts["molecules without a separation list"] += 1
            ordered: list[int] = []
        else:
            ordered = np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable").tolist()
        listed = first_distinct(ordered, window_keys, self.config.separation_first)
        if self.stage_recorder.recording:
            self._record_list(evidence.molecule_id, SEPARATION_ORDER, ordered, scores, window_keys, window_smiles)
            self._record_list(evidence.molecule_id, SEPARATION_LIST, listed, scores, window_keys, window_smiles)
        return listed

    def _documentation_list(
        self, evidence: MassEvidence, window_keys: np.ndarray, window_smiles: list[str]
    ) -> list[int] | None:
        """The `documented_first` most documented distinct structures of the matched window, ties by structure key;
        None without the setting. A structure the table lacks is on no such list."""
        if not self.config.documented_first:
            return None
        documentation = np.array(
            [self.documented_structures.documentation_of(str(key)) for key in window_keys], dtype=np.float64
        )
        documented = np.flatnonzero(~np.isnan(documentation))
        ordered = sorted(documented.tolist(), key=lambda place: (-documentation[place], str(window_keys[place])))
        listed = first_distinct(ordered, window_keys, self.config.documented_first)
        if not ordered:
            self.counts["molecules without a documented structure"] += 1
        if self.stage_recorder.recording:
            self._record_list(
                evidence.molecule_id, DOCUMENTATION_ORDER, ordered, documentation, window_keys, window_smiles
            )
            self._record_list(
                evidence.molecule_id, DOCUMENTATION_LIST, listed, documentation, window_keys, window_smiles
            )
        return listed

    def _round_trip_list(
        self,
        evidence: MassEvidence,
        window_keys: np.ndarray,
        window_smiles: list[str],
        window_rows: np.ndarray | None,
    ) -> list[int] | None:
        """The first `round_trip_first` distinct structures of the matched window by the round-trip encoder's whole
        score, best first; None without the setting. Empty for a molecule with no spectrum of the encoder's adducts or
        one the score fails on (logged and counted: a run never stops on one molecule)."""
        if not self.config.round_trip_first:
            return None
        listed, _, _ = self._rank_round_trip(evidence, window_keys, window_smiles, window_rows)
        return listed

    def _rank_round_trip(
        self,
        evidence: MassEvidence,
        window_keys: np.ndarray,
        window_smiles: list[str],
        window_rows: np.ndarray | None,
    ) -> tuple[list[int], list[int], np.ndarray]:
        """Keep the original whole scores so a standalone list does not run the encoder twice."""
        started = perf_counter()
        rich_admissions = None
        rich = getattr(self.round_trip_scorer, "rich_admission", None)
        try:
            with self.run_timer.stage(":round-trip"):
                if rich is not None:
                    scores, rich_admissions = self.round_trip_scorer.scores_and_rich_admissions(
                        evidence, window_smiles, window_keys, window_rows, self.config.round_trip_first
                    )
                else:
                    scores = self.round_trip_scorer.scores(evidence.spectra, window_smiles, window_rows)
        except Exception:
            if rich is not None:
                raise
            self.counts["molecules the round-trip score failed on"] += 1
            logger.exception(
                "The round-trip score failed on molecule %s: PubChem's group has no round-trip list",
                evidence.molecule_id,
            )
            scores = np.full(len(window_smiles), np.nan)
        finally:
            self.seconds["round-trip"] += perf_counter() - started
        if np.isnan(scores).all():
            self.counts["molecules without a round-trip list"] += 1
            ordered: list[int] = []
        else:
            ordered = np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable").tolist()
        if self.config.round_trip_only:
            ordered = [index for index in ordered if np.isfinite(scores[index])]
        native = first_distinct(ordered, window_keys, self.config.round_trip_first)
        listed = native if rich_admissions is None else rich_admissions
        if rich is not None:
            native_keys = window_keys[native].tolist()
            listed_keys = window_keys[listed].tolist()
            logger.info(
                "B bRTE admission %s route=%s finite=%d seats=%d new=%d native=%s admitted=%s",
                evidence.molecule_id,
                "corrected" if rich_admissions is not None else "native",
                len(ordered),
                len(listed_keys),
                len(set(listed_keys) - set(native_keys)),
                content_fingerprint(native_keys),
                content_fingerprint(listed_keys),
            )
        if self.stage_recorder.recording:
            self._record_list(evidence.molecule_id, ROUND_TRIP_ORDER, ordered, scores, window_keys, window_smiles)
            self._record_list(evidence.molecule_id, ROUND_TRIP_LIST, listed, scores, window_keys, window_smiles)
        return listed, ordered, scores

    def _record_list(
        self,
        molecule_id: str,
        stage: str,
        places: list[int],
        scores: np.ndarray,
        window_keys: np.ndarray,
        window_smiles: list[str],
    ) -> None:
        self.stage_recorder.record(
            molecule_id,
            stage,
            [str(window_keys[place]) for place in places],
            np.nan_to_num(scores[places], nan=0.0).tolist() if places else [],
            [window_smiles[place] for place in places],
        )

    def log_summary(self) -> None:
        if self.window_fit:
            fitted = self.counts["molecules with the window's fit"]
            logger.info(
                "PubChem's window fit over %d molecules: %.0f structures of the matched window a molecule on average; "
                "%d molecules without it (no structure the separation score reads)",
                fitted,
                self.counts["structures of the window's fit"] / max(fitted, 1),
                self.counts["molecules without the window's fit"],
            )
        lists = self.counts["molecules with lists"]
        if lists:
            logger.info(
                "PubChem's group from three lists over %d molecules, a molecule on average: %.0f structures; the "
                "separation list %.0f (%.0f new to the group), the documentation list %.0f (%.0f new); %d molecules "
                "without a separation list (%d the score failed on), %d without a documented structure",
                lists,
                self.counts["structures in the groups"] / lists,
                self.counts[f"{SEPARATION_LIST} structures"] / lists,
                self.counts[f"{SEPARATION_LIST} structures new to the group"] / lists,
                self.counts[f"{DOCUMENTATION_LIST} structures"] / lists,
                self.counts[f"{DOCUMENTATION_LIST} structures new to the group"] / lists,
                self.counts["molecules without a separation list"],
                self.counts["molecules the separation score failed on"],
                self.counts["molecules without a documented structure"],
            )
        if self.config.round_trip_first and lists:
            logger.info(
                "PubChem's round-trip list over %d molecules, a molecule on average: %.0f structures (%.0f new to the "
                "group), %.2f s; %d molecules without it (%d the score failed on)",
                lists,
                self.counts[f"{ROUND_TRIP_LIST} structures"] / lists,
                self.counts[f"{ROUND_TRIP_LIST} structures new to the group"] / lists,
                self.seconds["round-trip"] / lists,
                self.counts["molecules without a round-trip list"],
                self.counts["molecules the round-trip score failed on"],
            )
            self.round_trip_scorer.log_summary()
        molecules = self.counts["molecules"]
        if self.config.chooser is None or not molecules:
            return
        logger.info(
            "PubChem's chooser over %d molecules, a molecule on average: %.0f structures read by their records, %.0f "
            "records made now, %.2f s; %d molecules with the records cut by the bound, %d it could not read (no "
            "spectrum votes), %d failures (the towers' first kept)",
            molecules,
            self.counts["structures recorded"] / molecules,
            self.counts["records made"] / molecules,
            self.seconds["choosing"] / molecules,
            self.counts["molecules with records cut"],
            self.counts["molecules the chooser could not read"],
            self.counts["chooser failures"],
        )

    @staticmethod
    def _mass_errors(evidence: MassEvidence, structure_masses: np.ndarray) -> np.ndarray:
        """Each spectrum's precursor error, in ppm, against each structure mass (rule H2): one row a spectrum, one
        column a structure. `mass_errors_ppm` for many structures at once."""
        return np.stack(
            [
                mass_error_ppm(spectrum.precursor_mz, adduct.precursor_mz(structure_masses))
                for spectrum, adduct in zip(evidence.spectra, evidence.adducts, strict=True)
            ]
        )



SEPARATION_CHUNK = 4_096


def window_fit(scores: np.ndarray, keys: np.ndarray) -> WindowFit | None:
    """The mean and the population spread of `scores` over the window's structures: each structure key once, by its
    first row (PubChem's table can hold one key in two rows), and only where the score is finite. None when no score
    is.

    Example: the scores 10, 30, 50 and NaN on the keys A, B, B and C give the mean 20 and the spread 10, over A and
    B."""
    first_rows = ~pd.Series([str(key) for key in keys], dtype=object).duplicated().to_numpy()
    values = np.asarray(scores, dtype=np.float64)[first_rows]
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return WindowFit(mean=float(values.mean()), spread=float(values.std()), structures=len(values))


def chunks(count: int, size: int) -> list[tuple[int, int]]:
    """The (start, end) of each run of at most `size` of `count` places.

    Example: 5 by 2 gives (0, 2), (2, 4), (4, 5)."""
    return [(start, min(start + size, count)) for start in range(0, count, size)]


def first_distinct(ordered: list[int], keys: np.ndarray, count: int) -> list[int]:
    """The first `count` places of `ordered` whose structure keys (`keys[place]`) are distinct: a key's later places
    are skipped, as the window counted once a structure.

    Example: places [4, 0, 2] with keys A, A, B and a count of 2 give [4, 2]."""
    seen: set[str] = set()
    listed = []
    for place in ordered:
        key = str(keys[place])
        if key in seen:
            continue
        seen.add(key)
        listed.append(place)
        if len(listed) == count:
            break
    return listed


class PubchemGeneratorFactory(BaseCandidateGeneratorFactory):

    def __init__(
        self,
        pubchem_structure_repository: PubchemStructureRepository,
        structure_scorer: BaseStructureScorer,
        config: PubchemGeneratorConfig,
        record_chooser: RecordMatchChooser | None = None,
        run_timer: RunTimer = NO_TIMER,
        separation_scorer: BaseStructureScorer | None = None,
        documented_structures: DocumentedStructures | None = None,
        window_fit: bool = False,
        round_trip_scorer: RoundTripWindowScorer | None = None,
        term_scorer: BaseStructureScorer | None = None,
        admission: PubchemWindowAdmission | None = None,
    ):
        if structure_scorer is None:
            raise ValueError("the PubChem generator needs a structure scorer to choose among PubChem's structures")
        refuse_lists_without_inputs(
            config, record_chooser, separation_scorer, documented_structures, window_fit, round_trip_scorer
        )
        self.pubchem_structure_repository = pubchem_structure_repository
        self.structure_scorer = structure_scorer
        self.config = config
        self.record_chooser = record_chooser
        self.run_timer = run_timer
        self.separation_scorer = separation_scorer
        self.documented_structures = documented_structures
        self.window_fit = window_fit
        self.round_trip_scorer = round_trip_scorer
        self.term_scorer = term_scorer
        self.admission = admission

    def generator(self, context: PoolContext) -> PubchemCandidateGenerator:
        return PubchemCandidateGenerator(
            self.pubchem_structure_repository,
            self.structure_scorer,
            context.structure_index,
            self.config,
            context.absent_structures.structure_keys,
            context.documented_structure_keys,
            context.stage_recorder,
            self.record_chooser,
            self.run_timer,
            self.separation_scorer,
            self.documented_structures,
            self.window_fit,
            self.round_trip_scorer,
            self.term_scorer,
            self.admission,
        )


def place_scores(
    structure_scorer: BaseStructureScorer, evidence: MassEvidence, smiles: list[str], rows: np.ndarray | None
) -> np.ndarray:
    if isinstance(structure_scorer, RoundTripPlaceScorer) and structure_scorer.reads_rows:
        return np.asarray(structure_scorer.scores(evidence.spectra, smiles, rows), dtype=np.float64)
    return np.asarray(structure_scorer.scores(evidence.spectra, smiles), dtype=np.float64)


def refuse_lists_without_inputs(
    config: PubchemGeneratorConfig,
    record_chooser: RecordMatchChooser | None,
    separation_scorer: BaseStructureScorer | None,
    documented_structures: DocumentedStructures | None,
    window_fit: bool = False,
    round_trip_scorer: RoundTripWindowScorer | None = None,
) -> None:
    """Raises ValueError for a setting of `config` (or the window's fit) whose input is missing, naming the profile's
    block that gives it."""
    if window_fit and separation_scorer is None:
        raise ValueError(
            "PubChem's window fit reads the separation score: the profile needs the block fingerprint_separation"
        )
    if config.chooser is not None and record_chooser is None:
        raise ValueError("PubChem's chooser needs a record chooser to read the structures' records")
    if config.chooser_doc_quota is not None and (
        record_chooser is None or record_chooser.gbdt_chooser is None or not record_chooser.gbdt_chooser.has_docfree
    ):
        raise ValueError(
            "PubChem's chooser_doc_quota requires a GbdtPubchemChooser carrying a dedicated true doc-free booster twin"
        )
    if config.separation_first and separation_scorer is None:
        raise ValueError(
            "PubChem's separation_first reads the separation score: the profile needs the block fingerprint_separation"
        )
    if config.documented_first and documented_structures is None:
        raise ValueError(
            "PubChem's documented_first reads a table of documented structures: the profile names none "
            "(pubchem.documentation_table)"
        )
    if config.round_trip_first and round_trip_scorer is None:
        raise ValueError(
            "PubChem's round_trip_first reads the round-trip encoder: the profile needs the block round_trip"
        )
