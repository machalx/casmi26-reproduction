
import logging
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from time import perf_counter
from typing import NamedTuple

import numpy as np
from rdkit import Chem, rdBase

from src.candidates.base import (
    BaseCandidateGenerator,
    BaseCandidateGeneratorFactory,
    BaseFormulaSelector,
    BaseFormulaSelectorFactory,
)
from src.candidates.datamodels import Candidate, MassEvidence, PoolContext, WrittenGeneratorConfig
from src.candidates.dual_arm_fusion import BeamEntry, compute_unfiltered_beam_stats, split_writer_member_beams
from src.candidates.mass_evidence import mass_errors_ppm
from src.candidates.record_chooser import RecordMatchChooser, chosen_order, combined_scores
from src.candidates.stage_recorder import (
    FORMULA_WATCH,
    NULL_GROUP_RECORDER,
    WRITER_LIST_PREFIX,
    GroupStageRecorder,
)
from src.candidates.structure_index import StructureIndex
from src.candidates.written_keep import (
    calibrated_written,
    combined_keep_order,
    encoder_kept_order,
    fingerprint_order,
    formula_beam_widths,
    keeper_terms,
    kept_order,
    merged_written,
    structure_terms,
    written_formulas,
)
from src.chem.mass import exact_mass
from src.chem.structure_edit import INCHIKEY_BLOCK
from src.common.run_timer import NO_TIMER, RunTimer
from src.decoder.base import BaseStructureWriter
from src.decoder.datamodels import CatalogAnalogOverride, FormulaHypothesis, WrittenStructure
from src.decoder.ensemble import EnsembleStructureWriter, EnsembleWrittenStructure, member_written
from src.spectra.datamodels import Spectrum
from src.towers.base import BaseStructureScorer

logger = logging.getLogger(__name__)
DIRECT_ADDUCTS = frozenset(("[M+H]+", "[M-H]-"))


class WrittenBeamHit(NamedTuple):
    """Pre-exclusion writer provenance for one distinct structure key in the finished beam."""

    rank: int
    keep_score: float
    member_share: float
    seq_score: float = math.nan
    seq_rank: int | None = None
    zipf_weight: float | None = None
    in_wr1: bool | None = None
    in_fp4: bool | None = None


class WrittenBeamHits(NamedTuple):
    """Lookup of every structure key written in a molecule's finished beam (before DB exclusion and `kept` cut)."""

    by_structure_key: dict[str, WrittenBeamHit]
    smiles_by_structure_key: dict[str, str]
    member_names: tuple[str, ...] = ()
    member_entries: tuple[tuple[BeamEntry, ...], ...] = ()
    unfiltered_entries: tuple[BeamEntry, ...] = ()


class WrittenCandidateList(list[Candidate]):
    """Kept written candidates carrying full pre-exclusion `beam_hits` metadata for `pooled_candidates`.

    Subclasses `list[Candidate]` so equality, iteration, length, and stage recording behave identically to a plain list
    of kept candidates while letting `pooled_candidates` stamp `writer_beam_rank`, `writer_keep_score`, and
    `writer_member_share` onto matching `DATABASE`, `EDITS`, `PUBCHEM`, and `WRITTEN` pool entries with zero changes
    to `candidate.groups` or `RetrievalPipeline`.
    """

    def __init__(
        self,
        candidates: Iterable[Candidate] = (),
        *,
        beam_hits: WrittenBeamHits | None = None,
    ) -> None:
        super().__init__(candidates)
        self.beam_hits: WrittenBeamHits | None = beam_hits


class WrittenCandidateGenerator(BaseCandidateGenerator):
    """Proposes the structures the decoder finds most probable for the molecule's likeliest formulas, the one the
    structure scorer rates highest first."""

    def __init__(
        self,
        structure_writer: BaseStructureWriter,
        formula_selector: BaseFormulaSelector,
        structure_scorer: BaseStructureScorer,
        structure_index: StructureIndex,
        config: WrittenGeneratorConfig,
        stage_recorder: GroupStageRecorder = NULL_GROUP_RECORDER,
        run_timer: RunTimer = NO_TIMER,
        record_chooser: RecordMatchChooser | None = None,
        keeper_scorer: BaseStructureScorer | None = None,
        fingerprint_scorer: Callable[[MassEvidence, Sequence[str]], np.ndarray | None] | None = None,
        combined_signals: Sequence[BaseStructureScorer] = (),
        nondirect_structure_writer: BaseStructureWriter | None = None,
    ):
        """`keeper_scorer`: the round-trip encoder's whole score, read when `config.encoder_keep` is set.
        `combined_signals`: the combined keeper's three scorers beside the keep score (the fragment judge, the
        encoder's cosine, the separation score), read when `config.combined_keep` is set."""
        if config.combined_keep is not None and len(combined_signals) != 3:
            raise ValueError("the combined keeper reads the judge, the encoder's cosine and the separation score")
        if config.chooser is not None and record_chooser is None:
            raise ValueError("the written group's chooser needs the records' match (the block chooser_records)")
        if config.encoder_keep is not None and keeper_scorer is None:
            raise ValueError("the written group's keeper needs the round-trip encoder's score")
        if config.fingerprint_keep is not None and fingerprint_scorer is None:
            raise ValueError("the written group's fingerprint keeper needs its spectral residual scorer")
        self.structure_writer = structure_writer
        self.nondirect_structure_writer = nondirect_structure_writer
        self.formula_selector = formula_selector
        self.structure_scorer = structure_scorer
        self.structure_index = structure_index
        self.config = config

        self.stage_recorder = stage_recorder
        # Told the seconds of `written/formulas`, `written/selected`, `written/proposed` and, with a chooser,

        self.run_timer = run_timer
        self.record_chooser = record_chooser
        self.keeper_scorer = keeper_scorer
        self.fingerprint_scorer = fingerprint_scorer
        self.combined_signals = tuple(combined_signals)
        # What the chooser and the keeper did, summed over the run's molecules: read by `log_summary`.
        self.counts: Counter[str] = Counter()
        self.seconds: Counter[str] = Counter()
        # Most recent molecule's pre-exclusion finished-beam hits (reset on every `generate` call).
        self.last_beam_hits: WrittenBeamHits | None = None

    def _active_writer(self, spectra: Sequence[Spectrum]) -> BaseStructureWriter:
        """Select base writer on direct/mixed queries, or `nondirect_structure_writer` on `pure_nondirect` queries."""
        if self.nondirect_structure_writer is None:
            return self.structure_writer
        if any(s.adduct in DIRECT_ADDUCTS for s in spectra):
            return self.structure_writer
        self.counts["nondirect_only_writer_queries"] += 1
        return self.nondirect_structure_writer

    def generate(
        self,
        evidence: MassEvidence,
        *,
        catalog_override: CatalogAnalogOverride | None = None,
    ) -> list[Candidate]:
        self.last_beam_hits = None
        if not evidence.spectra:
            return []
        keep = self.config.formula_keep
        with self.run_timer.stage("written/formulas"):
            if keep is None:
                ranked = [(formula, math.nan) for formula in self.formula_selector.formulas(evidence)]
            else:
                ranked = self.formula_selector.ranked_formulas(evidence)
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id,
                "formulas",
                [hypothesis_formula(hypothesis) for hypothesis, _ in ranked],
                [-float(place) for place in range(len(ranked))],
                watch=FORMULA_WATCH,
            )
        written = written_formulas(ranked, self.config.formulas, keep)
        if not written:
            return []
        hypotheses = [hypothesis for hypothesis, _ in written]
        probabilities = [probability for _, probability in written]
        beam_widths = formula_beam_widths(probabilities, keep)
        with self.run_timer.stage("written/selected"):
            write_kwargs: dict = {}
            if catalog_override is not None:
                write_kwargs["catalog_override"] = catalog_override
            if beam_widths is not None:
                write_kwargs["beam_widths"] = beam_widths
            active_writer = self._active_writer(evidence.spectra)
            written_lists = active_writer.written_for_hypotheses(evidence.spectra, hypotheses, **write_kwargs)
            calibrated = calibrated_written(written_lists, keep)
            best, place_of = merged_written(calibrated, probabilities, keep)
            terms = structure_terms(place_of, probabilities, keep)
            ordered = kept_order(best, terms)
            key_cache = {smiles: structure_key_of(smiles) for smiles in ordered}
            member_names = (
                tuple(active_writer.names)
                if isinstance(active_writer, EnsembleStructureWriter)
                else (type(active_writer).__name__,)
            )
            beam_hits = _build_beam_hits(
                ordered,
                best,
                terms,
                written_lists,
                key_cache,
                len(member_names),
                member_names=member_names,
                hypotheses=hypotheses,
                probabilities=probabilities,
            )
            self.last_beam_hits = beam_hits
        if self.stage_recorder.recording:
            keys = [key_cache[smiles] or "" for smiles in ordered]
            self.stage_recorder.record(
                evidence.molecule_id,
                "selected",
                keys,
                [best[smiles] + terms.get(smiles, 0.0) for smiles in ordered],
                ordered,
            )
            if isinstance(active_writer, EnsembleStructureWriter):
                self._record_members(evidence.molecule_id, written_lists, probabilities, active_writer=active_writer)
        keep_by = self.config.encoder_keep
        if keep_by is not None:
            with self.run_timer.stage("written/encoder-kept"):
                ordered = self._encoder_kept(evidence, ordered, keeper_terms(best, place_of, probabilities, keep_by))
        if self.config.fingerprint_keep is not None:
            with self.run_timer.stage("written/fingerprint-kept"):
                ordered = self._fingerprint_kept(evidence, ordered, best, terms)
        if self.config.combined_keep is not None:
            with self.run_timer.stage("written/combined-kept"):
                return WrittenCandidateList(
                    self._combined_kept(evidence, ordered, best, terms, structure_keys=key_cache),
                    beam_hits=beam_hits,
                )
        if self.config.chooser is not None:
            with self.run_timer.stage("written/chosen"):
                chosen = self._chosen(evidence, ordered, structure_keys=key_cache)
            if chosen is not None:
                return WrittenCandidateList(chosen, beam_hits=beam_hits)
        with self.run_timer.stage("written/proposed"):
            return WrittenCandidateList(
                self._proposed(evidence, ordered, structure_keys=key_cache), beam_hits=beam_hits
            )

    def _record_members(
        self,
        molecule_id: str,
        written_lists: Sequence[Sequence[WrittenStructure]],
        probabilities: Sequence[float],
        *,
        active_writer: EnsembleStructureWriter | None = None,
    ) -> None:
        """Each writer of the ensemble's own list, what it alone would have selected (its structures at its own
        log-probability plus the keep rule's term), as the list stage `writer-list:RELEASE`: the trace's record of
        which writers wrote each structure the group kept."""
        writer = self.structure_writer if active_writer is None else active_writer
        for member, name in enumerate(writer.names):
            best, place_of = merged_written(
                member_written(written_lists, member), probabilities, self.config.formula_keep
            )
            terms = structure_terms(place_of, probabilities, self.config.formula_keep)
            ordered = kept_order(best, terms)
            self.stage_recorder.record(
                molecule_id,
                f"{WRITER_LIST_PREFIX}{name}",
                [structure_key_of(smiles) or "" for smiles in ordered],
                [best[smiles] + terms.get(smiles, 0.0) for smiles in ordered],
                ordered,
            )

    def _fingerprint_kept(
        self, evidence: MassEvidence, ordered: list[str], best: Mapping[str, float], terms: Mapping[str, float]
    ) -> list[str]:
        # Match the recorder's candidate universe: the best spelling of each deposited connectivity.
        first = {}
        for smiles in ordered:
            key = structure_key_of(smiles)
            if key:
                first.setdefault(key, smiles)
        structures = list(first.values())
        if len(structures) < 2:
            return ordered
        scores = self.fingerprint_scorer(evidence, structures)
        if scores is None:
            return ordered
        writer = np.array([best[smiles] + terms.get(smiles, 0.0) for smiles in structures])
        return [structures[i] for i in fingerprint_order(writer, scores)]

    def _encoder_kept(self, evidence: MassEvidence, ordered: list[str], terms: dict[str, float]) -> list[str]:
        """The finished structures (`ordered`, the writer's keep order) ordered again by the keeper: the round-trip
        encoder's whole score plus each one's `terms` (`keeper_terms`). A molecule the encoder cannot read keeps
        `ordered`."""
        if not ordered:
            return ordered
        started = perf_counter()
        scores = np.asarray(self.keeper_scorer.scores(evidence.spectra, ordered), dtype=np.float64)
        scored = dict(zip(ordered, scores.tolist(), strict=True))
        kept = encoder_kept_order(ordered, scored, terms)
        self.counts["molecules kept by the encoder"] += 1
        self.counts["structures scored by the encoder"] += len(ordered)
        if not np.isfinite(scores).any():
            self.counts["molecules the encoder could not read"] += 1
        self.seconds["keeping"] += perf_counter() - started
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id,
                "encoder-kept",
                [structure_key_of(smiles) or "" for smiles in kept],
                [scored[smiles] + terms.get(smiles, 0.0) for smiles in kept],
                kept,
            )
        return kept

    def _combined_kept(
        self,
        evidence: MassEvidence,
        ordered: list[str],
        best: Mapping[str, float],
        terms: Mapping[str, float],
        *,
        structure_keys: Mapping[str, str | None] | None = None,
    ) -> list[Candidate]:
        """The structures of `ordered` (the keep order) the filter lets through, ordered by the combined keeper (the
        keep score, `best` plus `terms`, and the three scorers' within-molecule z-scores), the first `kept` scored by
        the towers."""
        matched = self._matched(
            evidence,
            ordered,
            limit=self.config.combined_keep_shortlist,
            structure_keys=structure_keys,
        )
        if not matched:
            return []
        smiles = [structure for _, structure, _, _ in matched]
        signals = [np.array([best[structure] + terms.get(structure, 0.0) for structure in smiles])]
        signals += [
            np.asarray(scorer.scores(evidence.spectra, smiles), dtype=np.float64) for scorer in self.combined_signals
        ]
        order = combined_keep_order(signals)
        self.counts["molecules kept by the combined keeper"] += 1
        self.counts["structures scored by the combined keeper"] += len(smiles)
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id,
                "combined-kept",
                [matched[place][0] for place in order],
                [-float(place) for place in range(len(order))],
                [smiles[place] for place in order],
            )
        kept = order[: self.config.kept].tolist()
        scores = self.structure_scorer.scores(evidence.spectra, [smiles[place] for place in kept])
        return _candidates([matched[place] for place in kept], scores)

    def _proposed(
        self,
        evidence: MassEvidence,
        ordered: list[str],
        *,
        structure_keys: Mapping[str, str | None] | None = None,
    ) -> list[Candidate]:
        """Score the writer's accepted structures, preserving its order through the admission cut."""
        limit = self.config.kept
        considered = ordered if self.config.filter_before_limit else ordered[:limit]
        matched = self._matched(evidence, considered, limit, structure_keys=structure_keys)
        if not matched:
            return []
        scores = self.structure_scorer.scores(evidence.spectra, [smiles for _, smiles, _, _ in matched])
        return _candidates(matched, scores)

    def _matched(
        self,
        evidence: MassEvidence,
        written: list[str],
        limit: int | None = None,
        *,
        structure_keys: Mapping[str, str | None] | None = None,
    ) -> list[tuple[str, str, float, float]]:
        """Of `written`, in its order, the structures that are no database structure and fit the mass: each one's
        key, SMILES, median mass error and exact mass."""
        return novel_matches(
            evidence,
            written,
            self.structure_index,
            self.config.search_tolerance_ppm,
            self.config.mass_tolerance_ppm,
            limit=limit,
            structure_keys=structure_keys,
        )

    def _chosen(
        self,
        evidence: MassEvidence,
        ordered: list[str],
        *,
        structure_keys: Mapping[str, str | None] | None = None,
    ) -> list[Candidate] | None:
        """The group's `kept` among the decoder's first `recorded_at_most` finished structures (`ordered`, the most
        probable first), chosen by the towers' score plus the weight times each one's match. None when the records
        can't read the molecule or fail: the caller then keeps the decoder's own `kept`."""
        chooser = self.config.chooser
        started = perf_counter()
        self.counts["molecules"] += 1
        if len(ordered) > chooser.recorded_at_most:
            self.counts["molecules with the finished cut"] += 1
        matched = self._matched(evidence, ordered[: chooser.recorded_at_most], structure_keys=structure_keys)
        if not matched:
            self.seconds["choosing"] += perf_counter() - started
            return []
        smiles = [structure for _, structure, _, _ in matched]
        scores = np.asarray(self.structure_scorer.scores(evidence.spectra, smiles), dtype=np.float64)
        try:
            chooser_matches = self.record_chooser.matches(
                evidence.spectra,
                smiles,
                None,
                chooser.made_at_most,
                [key for key, _, _, _ in matched],
                [mass for _, _, _, mass in matched],
            )
        except Exception:
            self.counts["chooser failures"] += 1
            logger.exception(
                "The written group's chooser failed on molecule %s: the decoder's own first are kept",
                evidence.molecule_id,
            )
            return None
        finally:
            self.seconds["choosing"] += perf_counter() - started
        if chooser_matches is None:
            self.counts["molecules the chooser could not read"] += 1
            return None
        self.counts["structures recorded"] += chooser_matches.recorded
        self.counts["records made"] += chooser_matches.made
        if chooser_matches.recorded < len(matched):
            self.counts["molecules with records cut"] += 1
        order = chosen_order(scores, chooser_matches, chooser.weight)
        if self.stage_recorder.recording:
            self.stage_recorder.record(
                evidence.molecule_id,
                "chosen",
                [matched[place][0] for place in order],
                combined_scores(scores, chooser_matches, chooser.weight)[order].tolist(),
                [smiles[place] for place in order],
            )
        kept = order[: self.config.kept]
        return _candidates([matched[place] for place in kept], scores[kept])

    def log_summary(self) -> None:
        self.formula_selector.log_summary()
        kept_molecules = self.counts["molecules kept by the encoder"]
        if self.config.encoder_keep is not None and kept_molecules:
            logger.info(
                "The written group's keeper %s over %d molecules, a molecule on average: %.0f finished structures "
                "scored, %.3f s; %d molecules it could not read (the writer's order kept)",
                self.config.encoder_keep.network,
                kept_molecules,
                self.counts["structures scored by the encoder"] / kept_molecules,
                self.seconds["keeping"] / kept_molecules,
                self.counts["molecules the encoder could not read"],
            )
        combined = self.counts["molecules kept by the combined keeper"]
        if self.config.combined_keep is not None and combined:
            logger.info(
                "The written group's combined keeper over %d molecules: %.0f filtered structures a molecule scored",
                combined,
                self.counts["structures scored by the combined keeper"] / combined,
            )
        molecules = self.counts["molecules"]
        if self.config.chooser is None or not molecules:
            return
        logger.info(
            "The written group's chooser over %d molecules, a molecule on average: %.0f structures read by their "
            "records, %.0f records made now, %.2f s; %d molecules with the finished structures cut at %d, %d with the "
            "records cut by the bound, %d it could not read (no spectrum votes), %d failures (the decoder's first "
            "kept)",
            molecules,
            self.counts["structures recorded"] / molecules,
            self.counts["records made"] / molecules,
            self.seconds["choosing"] / molecules,
            self.counts["molecules with the finished cut"],
            self.config.chooser.recorded_at_most,
            self.counts["molecules with records cut"],
            self.counts["molecules the chooser could not read"],
            self.counts["chooser failures"],
        )


def _build_beam_hits(
    ordered: Sequence[str],
    best: Mapping[str, float],
    terms: Mapping[str, float],
    written_lists: Sequence[Sequence[WrittenStructure]],
    structure_keys: Mapping[str, str | None],
    member_count: int,
    *,
    member_names: tuple[str, ...] = (),
    hypotheses: Sequence[FormulaHypothesis] = (),
    probabilities: Sequence[float] = (),
) -> WrittenBeamHits:
    """Capture pre-exclusion 1-based distinct-key rank, keep score, ensemble member share, and per-member
    `BeamEntry` sequences across all formulas before `novel_matches` exclusion."""
    members_by_key: dict[str, set[int]] = {}
    member_raw: list[list[tuple[str, str, str | None, float | None, float]]] = [[] for _ in range(max(member_count, 1))]
    formula_labels = [hypothesis_formula(h) for h in hypotheses]

    for f_idx, structures in enumerate(written_lists):
        f_label = formula_labels[f_idx] if f_idx < len(formula_labels) else None
        f_prob = (
            float(probabilities[f_idx]) if f_idx < len(probabilities) and math.isfinite(probabilities[f_idx]) else None
        )
        for structure in structures:
            key = structure_keys.get(structure.smiles)
            if key is None:
                continue
            if member_count > 1 and isinstance(structure, EnsembleWrittenStructure):
                present = members_by_key.setdefault(key, set())
                for member, score in enumerate(structure.members):
                    if score is not None:
                        present.add(member)
                        member_raw[member].append((key, structure.smiles, f_label, f_prob, float(score)))
            else:
                member_raw[0].append((key, structure.smiles, f_label, f_prob, float(structure.log_probability)))

    member_entries_list: list[tuple[BeamEntry, ...]] = []
    for raw_rows in member_raw:
        raw_rows.sort(key=lambda item: (-item[4], item[0]))
        seen_member_keys: set[str] = set()
        entries: list[BeamEntry] = []
        m_rank = 0
        for key, smi, f_label, f_prob, log_p in raw_rows:
            if key in seen_member_keys:
                continue
            seen_member_keys.add(key)
            m_rank += 1
            entries.append(
                BeamEntry(
                    key=key,
                    smiles=smi,
                    rank=m_rank,
                    formula=f_label,
                    formula_prob=f_prob,
                    log_probability=log_p,
                )
            )
        member_entries_list.append(tuple(entries))

    member_entries_tuple = tuple(member_entries_list)

    # Pure sequence-only order from `best[smiles]` alone (strictly excludes `terms[smiles]` mass-error log P(formula)).
    seq_score_by_key: dict[str, float] = {}
    seq_rank_by_key: dict[str, int] = {}
    for smiles in sorted(best, key=lambda item: (-best[item], item)):
        key = structure_keys.get(smiles)
        if key is None or key in seq_rank_by_key:
            continue
        seq_rank_by_key[key] = len(seq_rank_by_key) + 1
        seq_score_by_key[key] = float(best[smiles])

    by_key: dict[str, WrittenBeamHit] = {}
    smiles_by_key: dict[str, str] = {}
    unfiltered_entries: list[BeamEntry] = []
    rank = 0
    for smiles in ordered:
        key = structure_keys.get(smiles)
        if key is None or key in smiles_by_key:
            continue
        rank += 1
        keep_score = float(best[smiles] + terms.get(smiles, 0.0))
        smiles_by_key[key] = smiles
        unfiltered_entries.append(BeamEntry(key=key, smiles=smiles, rank=rank, log_probability=keep_score))

    wr1_beam, fp4_beam = split_writer_member_beams(member_names, member_entries_tuple, unfiltered_entries)
    beam_stats = compute_unfiltered_beam_stats(wr1_beam, fp4_beam)

    for entry in unfiltered_entries:
        key = entry.key
        share = (
            beam_stats.member_share.get(key)
            if beam_stats.member_share
            else (len(members_by_key[key]) / member_count if member_count > 1 and key in members_by_key else 1.0)
        )
        if share is None or share <= 0.0:
            share = len(members_by_key[key]) / member_count if member_count > 1 and key in members_by_key else 1.0
        zw = beam_stats.zipf_weights.get(key, 0.0) if beam_stats.zipf_weights else None
        in_wr1 = (key in beam_stats.wr1_keys) if beam_stats.unfiltered_keys else None
        in_fp4 = (key in beam_stats.fp4_keys) if beam_stats.unfiltered_keys else None
        by_key[key] = WrittenBeamHit(
            rank=entry.rank if entry.rank is not None else 1,
            keep_score=float(entry.log_probability) if entry.log_probability is not None else math.nan,
            member_share=float(share),
            seq_score=seq_score_by_key.get(key, float(best.get(entry.smiles, math.nan))),
            seq_rank=seq_rank_by_key.get(key),
            zipf_weight=float(zw) if zw is not None else None,
            in_wr1=in_wr1,
            in_fp4=in_fp4,
        )
    return WrittenBeamHits(
        by_structure_key=by_key,
        smiles_by_structure_key=smiles_by_key,
        member_names=member_names,
        member_entries=member_entries_tuple,
        unfiltered_entries=tuple(unfiltered_entries),
    )


def novel_matches(
    evidence: MassEvidence,
    written: Sequence[str],
    structure_index: StructureIndex,
    search_tolerance_ppm: float,
    mass_tolerance_ppm: float,
    *,
    limit: int | None = None,
    structure_keys: Mapping[str, str | None] | None = None,
) -> list[tuple[str, str, float, float]]:
    """The written group's filter: of `written`, in its order, the structures that are no structure of the database
    within `search_tolerance_ppm` of the molecule's mass and whose mass fits it (the median error at most
    `mass_tolerance_ppm`), one a structure key (its first spelling): each one's key, SMILES, median mass error and
    exact mass. `decoder reach` reads the same filter, so a reach after it is the group's rule."""
    # A written structure that is a database structure is that structure, not a new one.
    known = set(structure_index.keys[structure_index.within(evidence.neutral_mass, search_tolerance_ppm)])
    matched: list[tuple[str, str, float, float]] = []
    for smiles in written:
        key = (
            structure_keys[smiles]
            if structure_keys is not None and smiles in structure_keys
            else structure_key_of(smiles)
        )
        mass = exact_mass(smiles)
        if key is None or key in known or mass is None:
            continue
        known.add(key)
        errors = mass_errors_ppm(evidence, mass)
        if np.median(np.abs(errors)) <= mass_tolerance_ppm:
            matched.append((key, smiles, float(np.median(errors)), mass))
            if len(matched) == limit:
                break
    return matched


def _candidates(matched: list[tuple[str, str, float, float]], scores: np.ndarray) -> list[Candidate]:
    """The matched structures as candidates with the towers' scores, the best first."""
    candidates = [
        Candidate(structure_key=key, smiles=smiles, score=float(score), mass_error_ppm=mass_error)
        for (key, smiles, mass_error, _), score in zip(matched, scores, strict=True)
    ]
    candidates.sort(key=lambda candidate: (-candidate.score, abs(candidate.mass_error_ppm), candidate.smiles))
    return candidates


def hypothesis_formula(hypothesis: FormulaHypothesis) -> str:
    """A formula hypothesis written as `smiles_formula` writes a structure's, in Hill order: `C15H10O7`; a charge
    as RDKit writes it (`C4H12N+`)."""
    counts = {**hypothesis.element_counts, "H": hypothesis.hydrogens}
    order = (
        ["C", "H", *sorted(symbol for symbol in counts if symbol not in ("C", "H"))]
        if "C" in counts
        else sorted(counts)
    )
    text = "".join(f"{symbol}{counts[symbol] if counts[symbol] != 1 else ''}" for symbol in order if counts.get(symbol))
    if hypothesis.charge:
        sign = "+" if hypothesis.charge > 0 else "-"
        text += sign if abs(hypothesis.charge) == 1 else f"{sign}{abs(hypothesis.charge)}"
    return text


def structure_key_of(smiles: str) -> str | None:
    """The first block of the structure's InChIKey, as the structure database keys its structures; None when RDKit
    can't read it."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
        return Chem.MolToInchiKey(molecule)[:INCHIKEY_BLOCK] if molecule is not None else None


class WrittenGeneratorFactory(BaseCandidateGeneratorFactory):

    def __init__(
        self,
        structure_writer: BaseStructureWriter,
        formula_selector_factory: BaseFormulaSelectorFactory,
        structure_scorer: BaseStructureScorer,
        config: WrittenGeneratorConfig,
        run_timer: RunTimer = NO_TIMER,
        record_chooser: RecordMatchChooser | None = None,
        keeper_scorer: BaseStructureScorer | None = None,
        fingerprint_scorer: Callable[[MassEvidence, Sequence[str]], np.ndarray | None] | None = None,
        combined_signals: Sequence[BaseStructureScorer] = (),
        nondirect_structure_writer: BaseStructureWriter | None = None,
    ):
        if structure_scorer is None:
            raise ValueError(
                "the written generator needs a structure scorer to choose the formulas and score the structures"
            )
        self.structure_writer = structure_writer
        self.nondirect_structure_writer = nondirect_structure_writer
        self.formula_selector_factory = formula_selector_factory
        self.structure_scorer = structure_scorer
        self.config = config
        self.run_timer = run_timer
        self.record_chooser = record_chooser
        self.keeper_scorer = keeper_scorer
        self.fingerprint_scorer = fingerprint_scorer
        self.combined_signals = tuple(combined_signals)

    def generator(self, context: PoolContext) -> WrittenCandidateGenerator:
        return WrittenCandidateGenerator(
            self.structure_writer,
            self.formula_selector_factory.selector(context),
            self.structure_scorer,
            context.structure_index,
            self.config,
            context.stage_recorder,
            self.run_timer,
            self.record_chooser,
            self.keeper_scorer,
            self.fingerprint_scorer,
            self.combined_signals,
            nondirect_structure_writer=self.nondirect_structure_writer,
        )
