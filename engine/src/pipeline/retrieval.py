
import logging
import math
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple, TypedDict

import numpy as np
import pandas as pd
from pydantic import Field

from src.candidates.analog_generator import AnalogCandidateGenerator, PredictedAnalogIndex
from src.candidates.analog_max_evidence import AnalogMaxConfig, AnalogMaxEvidence, natural_product_rows
from src.candidates.astra import apply_astra
from src.candidates.astra_final import needs_judges
from src.candidates.astra_final import rerank as rerank_late
from src.candidates.astra_vote import eligible as vote_eligible
from src.candidates.astra_vote import restore_selector_positions
from src.candidates.base import BaseCandidateGenerator, BasePoolOrderer, BasePoolScorer
from src.candidates.candidate_rule_set import CandidateRuleSet
from src.candidates.candidate_union import (
    absence_masking,
    channel_prior_candidates,
    documented_candidates,
    fingerprint_separation_candidates,
    fragment_explained_candidates,
    fragment_explained_with_evidence,
    generated_tower_candidates,
    judged_candidates,
    likeness_candidates,
    pooled_candidates,
    submitted_candidates,
    window_fit_carrier,
    with_window_fit,
    writer_beam_candidates,
)
from src.candidates.catalog_fingerprint_search import CatalogFingerprintSearch, CatalogProposal
from src.candidates.catalog_fingerprints import catalog_fingerprints
from src.candidates.catalog_pool import CatalogPool
from src.candidates.channel_prior import ChannelPriorReader
from src.candidates.cross_arm_d_ranker import CrossArmDRanker, CrossArmDRankerSpec, _peak_metrics_vs_base
from src.candidates.datamodels import (
    AbsentStructures,
    AnalogGeneratorConfig,
    Candidate,
    FingerprintGeneratorConfig,
    MassEvidence,
    PoolContext,
    PooledCandidate,
    PoolGroupName,
    PrecursorOffsetConfig,
    PrecursorOffsets,
    SpectralLibraryGeneratorConfig,
    StageContext,
    StructureScoreGeneratorConfig,
)
from src.candidates.documented_structures import DocumentationReader, DocumentedStructures
from src.candidates.dual_arm_fusion import (
    ArmCandidate,
    CandidateSpectralScores,
    CbwSeed,
    DualArmStageAConfig,
    StageADualArmFuser,
    StageAQuerySignals,
    StrictOrthogonalFalsificationGate,
    UnfilteredBeamStats,
    beam_order,
    beam_pubchem_rescue,
    compute_pc_rte_fg_tan,
    compute_unfiltered_beam_stats,
    is_cbw_echo_knockoff,
    max_cbw_tanimoto,
    non_destructive_cluster_defer,
    rank_arm_d_candidates,
    split_writer_member_beams,
)
from src.candidates.energy_library_rerank import EnergyLibraryRerankStage, EnergyReferenceLibrary, queries_to_map
from src.candidates.fingerprint_generator import FingerprintCandidateGenerator
from src.candidates.fragment_explanation import FragmentExplanationScorer
from src.candidates.mass_evidence import fractional_precursor_readings, mass_errors_ppm
from src.candidates.natural_likeness import NaturalLikeness
from src.candidates.neon_fusion import restore_neon_selector_positions
from src.candidates.option_z_repair import (
    DEFAULT_WRITER_RELOCATIONS_CAP,
    DEFAULT_WRITER_RELOCATIONS_MAX_LIB,
    OptionZPostBeamRepairer,
    Stage2BaseScores,
    generate_writer_relocation_candidates,
)
from src.candidates.pool_columns import PoolFacts
from src.candidates.pool_group import PoolGroup
from src.candidates.precursor_offset import PrecursorOffsetEstimator
from src.candidates.pubchem_edit_generator import PubchemEditAugmenter, PubchemEditAugmenterFactory
from src.candidates.pubchem_generator import PubchemCandidateGenerator
from src.candidates.pubchem_ion_vector import PubchemIonCorrection
from src.candidates.ranked_lists import our_arm
from src.candidates.ranking_regime import ORDER_AS_IT_IS, RankingRegime
from src.candidates.regioisomers import (
    RegioisomerCandidateGenerator,
    ScoredRegioisomer,
    apply_two_pass_seat_pinning,
    pooled_from_scored_regioisomer,
)
from src.candidates.round_trip_place_scorer import ROUND_TRIP_PLACE_SCALE, RoundTripPlaceScorer
from src.candidates.score_orderers import MassIndependentOrderer
from src.candidates.selector_rank_correction import WIDE_COMPOSITE_SETS, WIDE_V6_SETS
from src.candidates.selector_rank_correction_stage import (
    SelectorRankCorrectionStage,
    extract_judge_multi_scan_inputs,
)
from src.candidates.spectral_library import SpectralLibrary
from src.candidates.spectral_library_generator import SpectralLibraryCandidateGenerator
from src.candidates.stage_recorder import BaseStageRecorder, GroupStageRecorder, NullStageRecorder
from src.candidates.structure_index import StructureIndex
from src.candidates.structure_score_generator import StructureScoreCandidateGenerator
from src.candidates.structure_table import EXACT_MASS
from src.candidates.table_ranker import TableRanker, TableRankerFill, table_ranker_fill
from src.candidates.wide_v4_features import peak_evidence_prec_excl_net
from src.candidates.wide_v6_arbitrator import (
    ArmDScorer,
    DualArmArbitratorConfig,
    WideV6ArbitratorResult,
    WideV6DInputs,
    build_beam_provenance,
    run_r_cross_only_on_arm_d,
)
from src.candidates.written_generator import WrittenBeamHits, WrittenCandidateGenerator, structure_key_of
from src.chem.connectivity_key import ConnectivityKeyer, heavy_atom_signature
from src.chem.fingerprint import StructureFingerprinter
from src.chem.mass import exact_mass
from src.common.datamodels import FrozenModel
from src.common.run_timer import NO_TIMER, RunTimer
from src.decoder.base import BaseStructureJudge
from src.decoder.datamodels import CatalogAnalogOverride
from src.encoder.datamodels import EmbeddingSpectrumIndexConfig
from src.evaluation.submission import TOP_K, distinct_ranking, recall_probe_ranking
from src.fingerprint.base import BaseFingerprintPredictor
from src.fingerprint.predictor import NetworkFingerprintPredictor
from src.forward.datamodels import LandedSpectrum, MatchConfig, PeakEvidence
from src.forward.ensemble_predictor import MeanSpectrumPredictor, ensemble_explained_by_peak
from src.forward.forward_scorer import ForwardMatchScorer
from src.forward.landed_spectra import assemble_landed_rows, landed_spectra
from src.fusion.rank_fusion import RankFusion, RankFusionSettings
from src.pipeline.adduct_spectrum_vote import AdductSpectrumVote, additional_adduct_views
from src.pipeline.b_provenance import BRankListener, BRankProvenance, b_rank_provenance
from src.pipeline.base import BasePipeline
from src.pipeline.catalog_analog_bridge import CatalogAnalogBridge, writer_analog_stream_config
from src.pipeline.datamodels import CatalogFingerprintBlock, PipelineResult, SubmittedProbe
from src.pipeline.library_reading import prepared_evidences, read_spectral_library
from src.pipeline.spectral_order import SpectralOrder
from src.spectra.base import BaseSpectrumIndex, BaseSpectrumSimilarity
from src.spectra.datamodels import (
    BinnedSpectrumIndexConfig,
    HitSimilarity,
    Molecule,
    PeakCleaningConfig,
    Spectrum,
    SpectrumPreprocessingConfig,
)
from src.spectra.peak_cleaning import PeakCleaner
from src.spectra.preprocessing import SpectrumPreprocessor
from src.spectra.repository.competition_data_repository import SMILES, SOURCE, STRUCTURE_KEY, CompetitionDataRepository
from src.spectra.rescored_spectrum_index import RescoredSpectrumIndex
from src.towers.base import BaseStructureScorer

logger = logging.getLogger(__name__)

DATABASE_GROUP = PoolGroupName.DATABASE.value
PADDING_GROUP = "padding"
ArmRankingListener = Callable[[str, list[str], Mapping[str, list[str]]], None]
# Fraction of the hard wall-clock budget at which emergency Arm-D/writer skipping starts (`6.5h / 7.8h`).
DEFAULT_WALL_EMERGENCY_RATIO = 6.5 / 7.8


class _ForwardPeakCache(NamedTuple):
    """Per-query forward peak evidence and per-member scores from `pool/fragment-judge` (GC'd after the query)."""

    evidence: PeakEvidence
    scores: np.ndarray
    member_scores: tuple[np.ndarray | None, ...] | None
    smiles_index: dict[str, int]
    scorer_id: int
    spectra: tuple[Spectrum, ...]


class _DualArmPacket(NamedTuple):
    """Per-query pre-exclusion beam provenance and catalog window keys for opt-in Stage-A Dual-Arm fusion."""

    beam_hits: WrittenBeamHits | None
    cbw_override: CatalogAnalogOverride | None
    db_window_structure_keys: frozenset[str]
    pc_window_structure_keys: frozenset[str]
    written_mass_tolerance_ppm: float


def _candidate_rte_score(candidate: PooledCandidate) -> float:
    """Cosine-scaled RTE score for a pooled candidate (`tower_score` on `RoundTripPlaceScorer` profiles)."""
    if candidate.tower_score is not None and math.isfinite(candidate.tower_score):
        return float(candidate.tower_score)
    if candidate.round_trip_score is not None and math.isfinite(candidate.round_trip_score):
        return float(candidate.round_trip_score) * ROUND_TRIP_PLACE_SCALE
    return math.nan


def _candidate_dec_net(candidate: PooledCandidate) -> float:
    """Net structure-judge log-probability (`given_spectra - given_formula`), or `math.nan` if unavailable."""
    if (
        candidate.decoder_score is not None
        and candidate.decoder_formula_score is not None
        and math.isfinite(candidate.decoder_score)
        and math.isfinite(candidate.decoder_formula_score)
    ):
        return float(candidate.decoder_score - candidate.decoder_formula_score)
    return math.nan


def _candidate_source_tag(candidate: PooledCandidate) -> str:
    if not candidate.groups:
        return "database"
    if PoolGroupName.PUBCHEM in candidate.groups:
        return "pubchem"
    if PoolGroupName.EDITS in candidate.groups:
        return "edits"
    if PoolGroupName.REGIOISOMERS in candidate.groups:
        return "regioisomers"
    if PoolGroupName.PUBCHEM_EDITS in candidate.groups:
        return "pubchem_edits"
    return sorted(g.value for g in candidate.groups)[0]


class _DualArmOutcome(NamedTuple):
    """Output of `_apply_dual_arm_stage_a`, carrying Arm-D rows, stats, and incremental landed shares."""

    ranking: list[str]
    arm_d_pooled: list[PooledCandidate]
    beam_stats: UnfilteredBeamStats | None
    n_raw_beam: int = 0
    pc_rte_fg_tan: float | None = None
    d_landed_smiles: tuple[str, ...] = ()
    d_landed_rows: tuple[LandedSpectrum, ...] = ()


def _pad_pool_evidence(evidence: PeakEvidence, judged: Sequence[int], count: int) -> PeakEvidence:
    if len(judged) == count:
        return evidence
    landed = []
    for spectrum_landed in evidence.landed:
        full = np.zeros((count, spectrum_landed.shape[1]))
        full[list(judged)] = spectrum_landed
        landed.append(full)
    generated = np.zeros(count, dtype=bool)
    generated[list(judged)] = evidence.generated
    return evidence.model_copy(update={"landed": tuple(landed), "generated": generated})


class RetrievalConfig(FrozenModel):
    fractional_core_precursors: bool = False
    preprocessing: SpectrumPreprocessingConfig = SpectrumPreprocessingConfig()
    library: SpectralLibraryGeneratorConfig = SpectralLibraryGeneratorConfig()
    analog: AnalogGeneratorConfig = AnalogGeneratorConfig()
    analog_max: AnalogMaxConfig | None = None
    fingerprint: FingerprintGeneratorConfig = FingerprintGeneratorConfig()
    structure_score: StructureScoreGeneratorConfig = StructureScoreGeneratorConfig()
    index: BinnedSpectrumIndexConfig = BinnedSpectrumIndexConfig()

    embedding_index: EmbeddingSpectrumIndexConfig = EmbeddingSpectrumIndexConfig()
    # The largest m/z difference of two peaks the greedy cosine pairs, in Da.
    cosine_tolerance: float = 0.01

    # none. Read by the builder, which makes the pipeline's peak cleaner of it.
    comparison: PeakCleaningConfig | None = None

    # are the group `database`.
    submitted_groups: tuple[PoolGroupName, ...] | None = None

    # None is the order as it is.
    submitted_probe: SubmittedProbe | None = None
    # Opt-in spec-0074 fragment-peak weighting in live `ReferenceReader` (`LibraryBlock`/`ReferenceEvidenceBlock`).
    reference_peak_weight_readings: bool = False


class RetrievalPipeline(BasePipeline):
    """Ranks molecules among a structure database's structures, by their own spectra and by their analogs'."""

    def __init__(
        self,
        competition_data_repository: CompetitionDataRepository,
        spectrum_preprocessor: SpectrumPreprocessor,
        spectrum_similarity: BaseSpectrumSimilarity,
        spectrum_indexes: Sequence[BaseSpectrumIndex],
        structure_fingerprinter: StructureFingerprinter,
        connectivity_keyer: ConnectivityKeyer,
        candidate_rule_set: CandidateRuleSet,
        pool_orderer: BasePoolOrderer,
        config: RetrievalConfig,
        fingerprint_predictor: BaseFingerprintPredictor | None = None,
        structure_scorer: BaseStructureScorer | None = None,
        structure_judge: BaseStructureJudge | None = None,
        pool_groups: Sequence[PoolGroup] = (),
        peak_cleaner: PeakCleaner | None = None,
        *,
        catalog_config: CatalogFingerprintBlock | None = None,
        catalog_predictor: NetworkFingerprintPredictor | None = None,
        documented_structures: DocumentedStructures | None = None,
        natural_likeness: NaturalLikeness | None = None,
        fragment_scorer: FragmentExplanationScorer | ForwardMatchScorer | None = None,
        fragment_groups: Collection[PoolGroupName] = (),
        group_limit_orderer: BasePoolOrderer | None = None,
        pool_scorer: BasePoolScorer | None = None,
        generated_tower_scorer: BaseStructureScorer | None = None,
        fingerprint_separation_scorer: BaseStructureScorer | None = None,
        table_ranker: TableRanker | None = None,
        ranking_regime: RankingRegime = ORDER_AS_IT_IS,
        spectral_order: SpectralOrder | None = None,
        adduct_spectrum_vote: AdductSpectrumVote | None = None,
        run_timer: RunTimer = NO_TIMER,
        channel_prior_reader: ChannelPriorReader | None = None,
        shared_pubchem_regime: RankingRegime | None = None,
        final_rank_fusion: RankFusionSettings | None = None,
        pubchem_ion_vector: PubchemIonCorrection | None = None,
        regioisomer_generator: RegioisomerCandidateGenerator | None = None,
        pubchem_edit_augmenter: PubchemEditAugmenter | PubchemEditAugmenterFactory | None = None,
        two_pass_shortlist: bool = False,
        catalog_analog_bridge: CatalogAnalogBridge | None = None,
        dual_arm_stage_a: DualArmStageAConfig | None = None,
        dual_arm_arbitrator: DualArmArbitratorConfig | None = None,
        rtr_d2z_scorer: BaseStructureScorer | None = None,
        arm_d_scorer: ArmDScorer | None = None,
        extra_arbitrator_judges: Mapping[str, BaseStructureJudge] | None = None,
    ):
        self.competition_data_repository = competition_data_repository
        self.spectrum_preprocessor = spectrum_preprocessor
        self.spectrum_similarity = spectrum_similarity
        # One, or several whose similarities the analog generator blends (`config.analog.index_weights`).
        self.spectrum_indexes = spectrum_indexes
        self.structure_fingerprinter = structure_fingerprinter
        self.connectivity_keyer = connectivity_keyer
        self.candidate_rule_set = candidate_rule_set
        self.pool_orderer = pool_orderer

        # profile with a pool selector builds its parent's pools. The pool orderer when not given.
        self.group_limit_orderer = group_limit_orderer if group_limit_orderer is not None else pool_orderer
        # With it, the fragment judge's pass keeps each judged candidate's landed shares and the scorer's number

        self.pool_scorer = pool_scorer
        self.config = config
        self.fingerprint_predictor = fingerprint_predictor
        self.structure_scorer = structure_scorer
        self.structure_judge = structure_judge
        self.pool_groups = tuple(pool_groups)
        self.peak_cleaner = peak_cleaner
        self.catalog_config = catalog_config
        self.catalog_predictor = catalog_predictor

        self.documented_structures = documented_structures

        self.natural_likeness = natural_likeness
        # With it, the candidates of `fragment_groups` (every candidate when empty) get a fragment judge's answer

        self.fragment_scorer = fragment_scorer
        self.fragment_groups = frozenset(fragment_groups)
        # What the fragment judge could not judge in a run: molecules with no spectrum it supports (they keep the
        # pool's order), and candidates it scored 0 (RDKit can't read them, or over 96 heavy atoms, or nothing lands).
        self.fragment_silent: Counter[str] = Counter()
        # With it, every candidate of a pool gets `generated_tower_score` after the judges and before the order (spec
        # 0053, "Two untrained columns"); what it could not score in a run is counted.
        self.generated_tower_scorer = generated_tower_scorer
        self.generated_tower_silent: Counter[str] = Counter()
        # With it, every candidate of a pool gets `fingerprint_separation_score` after the judges and before the order

        self.fingerprint_separation_scorer = fingerprint_separation_scorer
        self.fingerprint_separation_silent: Counter[str] = Counter()

        # section 5): the ranker reads them in forms relative to the pool. What it could not score is counted.
        self.table_ranker = table_ranker
        self.table_ranker_silent: Counter[str] = Counter()

        # the arm fuser and the final stages. Its stages read each candidate's documentation off the pool.
        self.spectral_order = spectral_order
        self.pubchem_ion_vector = pubchem_ion_vector
        self.adduct_spectrum_vote = adduct_spectrum_vote
        self.ranking_regime = ranking_regime
        self.shared_pubchem_regime = shared_pubchem_regime
        fusion = final_rank_fusion or RankFusionSettings()
        self.rank_fusion = (
            RankFusion(connectivity_keyer, k=fusion.k, a_weight=fusion.a_weight)
            if shared_pubchem_regime is not None
            else None
        )

        self.run_timer = run_timer

        # order and merge read: a profile with the block `lists.channel_prior`.
        self.channel_prior_reader = channel_prior_reader

        self.regioisomer_generator = regioisomer_generator

        self.pubchem_edit_augmenter = pubchem_edit_augmenter
        self.two_pass_shortlist = bool(two_pass_shortlist)

        self.catalog_analog_bridge = catalog_analog_bridge

        self.dual_arm_stage_a = dual_arm_stage_a
        self.dual_arm_arbitrator = dual_arm_arbitrator
        self.rtr_d2z_scorer = rtr_d2z_scorer
        self.arm_d_scorer = arm_d_scorer
        self.extra_arbitrator_judges: dict[str, BaseStructureJudge] = dict(extra_arbitrator_judges or {})
        self._r_cross_only_repairer: OptionZPostBeamRepairer | None = None
        self.dual_arm_counts: Counter[str] = Counter()

    def run(
        self,
        molecules: Sequence[Molecule],
        training_structures: pd.DataFrame,
        library_rows: np.ndarray,
        candidate_database: pd.DataFrame,
        absent_from_pubchem: AbsentStructures | None = None,
        *,
        predicted_analogs: PredictedAnalogIndex | None = None,
        catalog_cache: Path | None = None,
        catalog_workers: int = 1,
        catalog_targets: Mapping[str, str] | None = None,
        catalog_random_seed: int | None = None,
        mass_independent_queries: Collection[str] = (),
        stage_recorder: BaseStageRecorder | None = None,
        scored_beside: Mapping[str, str] | None = None,
        ranking_listener: Callable[[str, list[str]], None] | None = None,
        arm_ranking_listener: ArmRankingListener | None = None,
        b_provenance_listener: BRankListener | None = None,
        precursor_offsets: PrecursorOffsets | None = None,
        rank_molecules: frozenset[str] | None = None,
        max_wall_seconds: float | None = None,
        wall_started: float | None = None,
        keep_pools: bool = True,
        _wall_clock: Callable[[], float] = time.monotonic,
    ) -> PipelineResult:
        effective_wall_started = (
            wall_started if wall_started is not None else (_wall_clock() if max_wall_seconds is not None else None)
        )
        absent_from_pubchem = absent_from_pubchem or AbsentStructures()
        stage_recorder = stage_recorder or NullStageRecorder()
        query_evidence, skipped_spectra, inconsistent_mass_molecules = prepared_evidences(
            molecules, self.spectrum_preprocessor, self.config.library.mass_tolerance_ppm
        )
        structure_index, core_mass_readings, generators = self._run_start(
            query_evidence,
            training_structures,
            library_rows,
            candidate_database,
            absent_from_pubchem,
            predicted_analogs,
            stage_recorder,
            precursor_offsets,
        )
        catalog_routes = self._prepare_catalog(
            structure_index,
            generators.analog,
            absent_from_pubchem,
            catalog_cache,
            catalog_workers,
            catalog_random_seed,
            query_evidence,
        )
        if rank_molecules is not None:
            available = {evidence.molecule_id for evidence in query_evidence}
            if not rank_molecules or not rank_molecules <= available:
                raise ValueError("the ranking cohort must be a nonempty subset of the full batch")
            positions = [i for i, evidence in enumerate(query_evidence) if evidence.molecule_id in rank_molecules]
            query_evidence = [query_evidence[i] for i in positions]
            core_mass_readings = [core_mass_readings[i] for i in positions]
        wall_kwargs: dict[str, Any] = {}
        if max_wall_seconds is not None:
            wall_kwargs["max_wall_seconds"] = max_wall_seconds
            wall_kwargs["wall_started"] = effective_wall_started
            wall_kwargs["wall_clock"] = _wall_clock
        if not keep_pools:
            wall_kwargs["keep_pools"] = False
        primary, control, core_rejections = self._rank_queries(
            generators,
            catalog_routes,
            query_evidence,
            core_mass_readings,
            absent_from_pubchem.connectivity_keys,
            catalog_targets or {},
            mass_independent_queries,
            stage_recorder,
            scored_beside or {},
            ranking_listener,
            arm_ranking_listener,
            b_provenance_listener,
            extra_adduct_views=additional_adduct_views(molecules, self.spectrum_preprocessor)
            if self.adduct_spectrum_vote
            else None,
            **wall_kwargs,
        )

        summary = _RunSummary(
            skipped_spectra=skipped_spectra,
            inconsistent_mass_molecules=inconsistent_mass_molecules,
            database_structures=len(structure_index),
            database_structure_keys=frozenset(structure_index.keys),
            library_spectra=generators.library.spectral_library.spectrum_count,
            catalog_fingerprint_manifest=catalog_routes.manifest,
        )
        control_result = control.pipeline_result(summary, core_rejections) if control is not None else None
        return primary.pipeline_result(summary, core_rejections, catalog_control=control_result)

    def judging(
        self,
        molecules: Sequence[Molecule],
        training_structures: pd.DataFrame,
        library_rows: np.ndarray,
        candidate_database: pd.DataFrame,
    ) -> "PoolJudging":
        query_evidence, _, _ = prepared_evidences(
            molecules, self.spectrum_preprocessor, self.config.library.mass_tolerance_ppm
        )
        _, _, generators = self._run_start(
            query_evidence,
            training_structures,
            library_rows,
            candidate_database,
            AbsentStructures(),
            None,
            NullStageRecorder(),
            None,
        )
        return PoolJudging(self, generators, query_evidence)

    def _run_start(
        self,
        query_evidence: Sequence[MassEvidence],
        training_structures: pd.DataFrame,
        library_rows: np.ndarray,
        candidate_database: pd.DataFrame,
        absent_from_pubchem: AbsentStructures,
        predicted_analogs: PredictedAnalogIndex | None,
        stage_recorder: BaseStageRecorder,
        precursor_offsets: PrecursorOffsets | None,
    ) -> "tuple[StructureIndex, Sequence[MassEvidence], _CandidateGenerators]":
        """The structure index of `candidate_database`, the mass readings of the core generators and the generators,
        as a run starts: what `run` and `judging` share."""
        with self.run_timer.stage("setup/candidate-database"):
            structure_index = StructureIndex(
                candidate_database[STRUCTURE_KEY].tolist(),
                candidate_database[SMILES].tolist(),
                candidate_database[EXACT_MASS].to_numpy(),
            )
        # Only the core generators use fractional readings. The hard rules and catalog use the original evidence.
        core_mass_readings = (
            [fractional_precursor_readings(evidence) for evidence in query_evidence]
            if self.config.fractional_core_precursors
            else query_evidence
        )
        if precursor_offsets is None:
            precursor_offsets = PrecursorOffsetEstimator(PrecursorOffsetConfig()).offsets(query_evidence)
        logger.info("Precursor offsets of the run: %s", precursor_offsets)
        energy_by_query = {}
        if any(isinstance(stage, EnergyLibraryRerankStage) for stage in self.ranking_regime.final_stages):
            energy_by_query = {
                evidence.molecule_id: EnergyReferenceLibrary(self.connectivity_keyer)
                for evidence in query_evidence
                if queries_to_map(evidence.measured_spectra)
            }
        generators = self._prepare_generators(
            structure_index,
            training_structures,
            library_rows,
            core_mass_readings,
            absent_from_pubchem,
            predicted_analogs,
            stage_recorder,
            precursor_offsets,
            energy_by_query,
        )
        return structure_index, core_mass_readings, generators

    def _prepare_generators(
        self,
        structure_index: StructureIndex,
        training_structures: pd.DataFrame,
        library_rows: np.ndarray,
        mass_readings: Sequence[MassEvidence],
        absent_from_pubchem: AbsentStructures,
        predicted_analogs: PredictedAnalogIndex | None,
        stage_recorder: BaseStageRecorder,
        precursor_offsets: PrecursorOffsets,
        energy_by_query: dict[str, EnergyReferenceLibrary],
    ) -> "_CandidateGenerators":
        v4_stages = [
            stage for stage in self.ranking_regime.final_stages if getattr(stage, "needs_reference_reader", False)
        ]
        measured_references: dict[str, Spectrum] | None = {} if v4_stages else None
        with self.run_timer.stage("setup/references"):
            spectral_library = read_spectral_library(
                self.competition_data_repository,
                self.spectrum_preprocessor,
                mass_readings,
                structure_index,
                training_structures.loc[library_rows],
                self.config.library.search_tolerance_ppm,
                self.peak_cleaner,
                measured_references=measured_references,
                energy_by_query=energy_by_query,
            )
        for stage in v4_stages:
            stage.bind_spectral_library(
                spectral_library,
                measured_references or {},
                self.config.cosine_tolerance,
                self.peak_cleaner,
                peak_weight_readings=self.config.reference_peak_weight_readings,
            )
        with self.run_timer.stage("setup/generators"):
            return self._generators(
                spectral_library,
                structure_index,
                training_structures,
                library_rows,
                absent_from_pubchem,
                predicted_analogs,
                stage_recorder,
                energy_by_query,
                precursor_offsets,
            )

    def _generators(
        self,
        spectral_library: SpectralLibrary,
        structure_index: StructureIndex,
        training_structures: pd.DataFrame,
        library_rows: np.ndarray,
        absent_from_pubchem: AbsentStructures,
        predicted_analogs: PredictedAnalogIndex | None,
        stage_recorder: BaseStageRecorder,
        energy_by_query: dict[str, EnergyReferenceLibrary],
        precursor_offsets: PrecursorOffsets | None = None,
    ) -> "_CandidateGenerators":
        library_generator = SpectralLibraryCandidateGenerator(
            spectral_library, structure_index, self.spectrum_similarity, self.config.library, self.peak_cleaner
        )
        library_structures = training_structures.drop_duplicates(STRUCTURE_KEY)
        library_keys = training_structures[STRUCTURE_KEY].to_numpy()
        library_smiles = dict(zip(library_structures[STRUCTURE_KEY], library_structures[SMILES], strict=True))
        indexes = [spectrum_index.restricted_to(library_rows) for spectrum_index in self.spectrum_indexes]
        analog_struct_stages = [
            stage for stage in self.ranking_regime.final_stages if getattr(stage, "needs_analog_generator", False)
        ]
        analog_max = None
        max_config = self.config.analog_max
        if max_config is not None:
            # With public references, this is each actual spectrum's ingest source in the combined row space.
            natural = (
                natural_product_rows(
                    training_structures[SOURCE].to_numpy(dtype=object, na_value=""), max_config.natural_product_sources
                )
                if SOURCE in training_structures
                else np.zeros(len(training_structures), dtype=bool)
            )
            analog_max = AnalogMaxEvidence(
                indexes[0], self.structure_fingerprinter, library_keys, library_smiles, natural, max_config
            )
        elif (
            analog_struct_stages
            and len(indexes) == 1
            and isinstance(indexes[0], RescoredSpectrumIndex)
            and indexes[0].config.similarity == HitSimilarity.MODIFIED_COSINE
        ):
            # Opt-in `wide-v4.5`: populate cached `MoleculeAnalogs` from the same modified-cosine search with
            # zero NP rows and zero full-pool `analog_max` overhead (`self.config.analog_max` remains `None`).
            default_max = AnalogMaxConfig()
            if max(default_max.hits, self.config.analog.hits) <= indexes[0].config.searched:
                analog_max = AnalogMaxEvidence(
                    indexes[0],
                    self.structure_fingerprinter,
                    library_keys,
                    library_smiles,
                    np.zeros(len(training_structures), dtype=bool),
                    default_max,
                )
        analog_generator = AnalogCandidateGenerator(
            indexes,
            structure_index,
            self.structure_fingerprinter,
            library_keys,
            library_smiles,
            self.config.analog,
            predicted_analogs,
            analog_max,
        )
        for stage in analog_struct_stages:
            stage.bind_analog_generator(analog_generator)

        fingerprint_generator = (
            FingerprintCandidateGenerator(
                self.fingerprint_predictor,
                structure_index,
                StructureFingerprinter(
                    self.fingerprint_predictor.fingerprint_radius, self.fingerprint_predictor.fingerprint_size
                ),
                self.config.fingerprint,
            )
            if self.fingerprint_predictor
            else None
        )

        structure_score_generator = (
            StructureScoreCandidateGenerator(self.structure_scorer, structure_index, self.config.structure_score)
            if self.structure_scorer
            else None
        )

        documented = self.documented_structures
        # PubChem's group leaves the documented structures to the documented group, when there is one: with the
        # documentation in rank form alone they stay PubChem's.
        documented_group = any(group.name == PoolGroupName.DOCUMENTED for group in self.pool_groups)
        pool_context = PoolContext(
            structure_index=structure_index,
            absent_structures=absent_from_pubchem,
            documented_structure_keys=documented.structure_keys if documented and documented_group else frozenset(),
            precursor_offsets=precursor_offsets or PrecursorOffsets(),
            analog_generator=analog_generator,
        )
        group_generators = tuple(
            (
                pool_group.name,
                pool_group.candidate_generator_factory.generator(
                    pool_context.model_copy(
                        update={"stage_recorder": GroupStageRecorder(stage_recorder, pool_group.name.value)}
                    )
                ),
            )
            for pool_group in self.pool_groups
        )
        pe_aug_instance = (
            self.pubchem_edit_augmenter.augmenter(
                pool_context.model_copy(
                    update={"stage_recorder": GroupStageRecorder(stage_recorder, PoolGroupName.PUBCHEM_EDITS.value)}
                )
            )
            if isinstance(self.pubchem_edit_augmenter, PubchemEditAugmenterFactory)
            else self.pubchem_edit_augmenter
        )
        return _CandidateGenerators(
            energy_by_query=energy_by_query,
            library=library_generator,
            analog=analog_generator,
            fingerprint=fingerprint_generator,
            towers=structure_score_generator,
            groups=group_generators,
            deferring_groups=frozenset(group.name for group in self.pool_groups if group.config.defers_to_earlier),
            # A structure the run treats as in no database has no record either.
            documentation_reader=DocumentationReader(documented, absent_from_pubchem.structure_keys)
            if documented
            else None,
            channel_prior_reader=self.channel_prior_reader.in_run(absent_from_pubchem.structure_keys)
            if self.channel_prior_reader is not None
            else None,
            excluded_structure_keys=frozenset(absent_from_pubchem.structure_keys),
            excluded_connectivity_keys=frozenset(absent_from_pubchem.connectivity_keys),
            pubchem_edit_augmenter=pe_aug_instance,
        )

    def _prepare_catalog(
        self,
        structure_index: StructureIndex,
        analog_generator: AnalogCandidateGenerator,
        absent_from_pubchem: AbsentStructures,
        catalog_cache: Path | None,
        catalog_workers: int,
        catalog_random_seed: int | None,
        query_evidence: Sequence[MassEvidence],
    ) -> "_CatalogRoutes":
        config = self.catalog_config
        if config is None:
            return _CatalogRoutes()

        predictor = self.catalog_predictor
        if predictor is None:
            raise ValueError("catalog fingerprint retrieval requires a fingerprint predictor")
        structure_scorer = self.structure_scorer
        if structure_scorer is None:
            raise ValueError("catalog fingerprint retrieval requires a tower scorer")
        if (config.radius, config.size) != (predictor.fingerprint_radius, predictor.fingerprint_size):
            raise ValueError("catalog fingerprints must use the predictor's radius and bit count")
        if catalog_random_seed is not None and (config.random_seed is not None or config.weight):
            raise ValueError("paired random control requires unweighted fingerprint proposals")

        # An idle fallback skips the catalog, unless a cache is given: then it is checked even when no molecule
        # needs it, so a Kaggle notebook's run on the visible test proves the attached cache before the hidden one.
        if (
            config.whole_precursors_only
            and catalog_random_seed is None
            and catalog_cache is None
            and not any(q.has_only_whole_precursors for q in query_evidence)
        ):
            return _CatalogRoutes()

        catalog = catalog_fingerprints(
            structure_index, absent_from_pubchem, config.radius, config.size, catalog_cache, catalog_workers
        )
        logger.info(
            "Searching %d catalog rows across %d scorer identities by fingerprint on %s",
            catalog.manifest["eligible_rows"],
            catalog.manifest["eligible_scorer_keys"],
            predictor.device,
        )
        search = CatalogFingerprintSearch(structure_index, catalog, predictor, config.proposed)
        catalog_pool = CatalogPool(
            search,
            self.connectivity_keyer,
            self.candidate_rule_set,
            analog_generator,
            structure_scorer,
            config.random_seed,
        )
        random_control_pool = (
            CatalogPool(
                search,
                self.connectivity_keyer,
                self.candidate_rule_set,
                analog_generator,
                structure_scorer,
                catalog_random_seed,
            )
            if catalog_random_seed is not None
            else None
        )
        return _CatalogRoutes(primary=catalog_pool, control=random_control_pool, manifest=catalog.manifest)

    def _rank_queries(
        self,
        generators: "_CandidateGenerators",
        catalog_routes: "_CatalogRoutes",
        query_evidence: Sequence[MassEvidence],
        core_mass_readings: Sequence[MassEvidence],
        absent_connectivity_keys: frozenset[str],
        catalog_targets: Mapping[str, str],
        mass_independent_queries: Collection[str],
        stage_recorder: BaseStageRecorder,
        scored_beside: Mapping[str, str],
        ranking_listener: Callable[[str, list[str]], None] | None = None,
        arm_ranking_listener: ArmRankingListener | None = None,
        b_provenance_listener: BRankListener | None = None,
        *,
        extra_adduct_views: dict[str, list[Spectrum]] | None = None,
        max_wall_seconds: float | None = None,
        wall_started: float | None = None,
        wall_clock: Callable[[], float] = time.monotonic,
        keep_pools: bool = True,
    ) -> "tuple[_QueryResults, _QueryResults | None, Counter[str]]":
        primary = _QueryResults()
        control = None
        routes = [(primary, catalog_routes.primary)]
        if catalog_routes.control is not None:
            control = _QueryResults()
            routes.append((control, catalog_routes.control))
        primary_catalog = catalog_routes.primary
        catalog_evidence = query_evidence
        if self.catalog_config and self.catalog_config.whole_precursors_only:
            catalog_evidence = [query for query in query_evidence if query.has_only_whole_precursors]
        catalog_query_ids = {query.molecule_id for query in catalog_evidence} if primary_catalog else set()
        catalog_matches = primary_catalog.search.top(catalog_evidence, catalog_targets) if primary_catalog else None
        mass_independent_orderer = MassIndependentOrderer(self.pool_orderer)
        mass_independent_limits = MassIndependentOrderer(self.group_limit_orderer)
        core_rejections: Counter[str] = Counter(dict.fromkeys(self.candidate_rule_set.rule_names, 0))
        self.fragment_silent = Counter()
        self.generated_tower_silent = Counter()
        self.fingerprint_separation_silent = Counter()
        self.table_ranker_silent = Counter()
        self.dual_arm_counts = Counter()
        self.ranking_regime.start_run()
        if self.shared_pubchem_regime is not None:
            self.shared_pubchem_regime.start_run()
        effective_wall_started = wall_started if wall_started is not None else wall_clock()
        wall_emergency_seconds = (
            max_wall_seconds * DEFAULT_WALL_EMERGENCY_RATIO if max_wall_seconds is not None else None
        )
        wall_degraded_logged = False
        wall_cutoff_logged = False
        for molecule_number, (evidence, mass_readings) in enumerate(
            zip(query_evidence, core_mass_readings, strict=True), start=1
        ):
            with self.run_timer.molecule(evidence.molecule_id):
                elapsed = wall_clock() - effective_wall_started
                degrade_arm_d = wall_emergency_seconds is not None and elapsed >= wall_emergency_seconds
                hard_cutoff = max_wall_seconds is not None and elapsed >= max_wall_seconds
                if degrade_arm_d and not wall_degraded_logged:
                    logger.warning(
                        "Wall-clock emergency threshold reached (%.1fs / %.1fs); degrading to pure fast Arm R",
                        elapsed,
                        max_wall_seconds or 0.0,
                    )
                    wall_degraded_logged = True
                if hard_cutoff and not wall_cutoff_logged:
                    logger.warning(
                        "Wall-clock hard limit reached (%.1fs >= %.1fs); skipping slow expansion passes",
                        elapsed,
                        max_wall_seconds or 0.0,
                    )
                    wall_cutoff_logged = True
                mass_independent = evidence.molecule_id in mass_independent_queries
                orderer = mass_independent_orderer if mass_independent else self.pool_orderer
                limit_orderer = mass_independent_limits if mass_independent else self.group_limit_orderer
                scored_pool, padding, rejected, peak_evidence, forward_cache, dual_arm_packet = self._score_query(
                    generators,
                    limit_orderer,
                    evidence,
                    mass_readings,
                    stage_recorder,
                    skip_written=degrade_arm_d or hard_cutoff,
                )
                pass1_landed_smiles = [candidate.smiles for candidate in scored_pool]
                if stage_recorder.recording and peak_evidence is not None:

                    primary.landed[evidence.molecule_id] = landed_spectra(evidence.molecule_id, peak_evidence)
                core_rejections.update(rejected)
                if evidence.molecule_id in scored_beside:
                    with self.run_timer.stage("trace/scored-beside"):
                        answer = self._scored_answer(generators, evidence, scored_beside[evidence.molecule_id])
                    if answer is not None:

                        # candidate of the molecule would.
                        carrier = window_fit_carrier(scored_pool)
                        primary.scored_beside[evidence.molecule_id] = (
                            answer if carrier is None else with_window_fit(answer, carrier)
                        )

                # The random control uses the fingerprint proposals to match the number of additions.
                use_catalog = evidence.molecule_id in catalog_query_ids
                proposals, answer_rank = (
                    next(catalog_matches) if use_catalog and catalog_matches is not None else ([], None)
                )
                aliases = extra_adduct_views.get(evidence.molecule_id, ()) if extra_adduct_views else ()
                # Wall-clock degradation is decided strictly at the molecule boundary before `_score_query` runs
                # expensive writer beam generation; a molecule that already generated Arm D always finishes
                # arbitration + Astra + Vote rather than degrading mid-query.
                for results, catalog_pool in routes:
                    self._record_query(
                        results,
                        orderer,
                        generators.analog,
                        evidence,
                        scored_pool,
                        padding,
                        absent_connectivity_keys,
                        catalog_pool=catalog_pool if use_catalog else None,
                        proposals=proposals,
                        answer_rank=answer_rank,
                        energy_references=generators.energy_by_query.get(evidence.molecule_id),
                        mass_independent=mass_independent,
                        arm_ranking_listener=arm_ranking_listener,
                        b_provenance_listener=b_provenance_listener if results is primary else None,
                        extra_adduct_scans=aliases,
                        forward_cache=forward_cache,
                        pubchem_edit_augmenter=generators.pubchem_edit_augmenter,
                        dual_arm_packet=dual_arm_packet,
                        trace_recording=stage_recorder.recording and results is primary,
                        pass1_landed_smiles=pass1_landed_smiles,
                        wall_clock=wall_clock,
                        skip_slow_passes=hard_cutoff,
                        skip_arm_d=degrade_arm_d or hard_cutoff,
                        keep_pools=keep_pools or (stage_recorder.recording and results is primary),
                    )
                if ranking_listener is not None and evidence.molecule_id in primary.rankings:
                    ranking_listener(evidence.molecule_id, primary.rankings[evidence.molecule_id])
            if molecule_number % 100 == 0:
                logger.info("Ranked %d of %d molecules", molecule_number, len(query_evidence))
        for _, group_generator in generators.groups:
            group_generator.log_summary()
        if isinstance(self.structure_scorer, RoundTripPlaceScorer):

            self.structure_scorer.log_summary()
        self.ranking_regime.log_summary()
        if self.shared_pubchem_regime is not None:
            self.shared_pubchem_regime.log_summary()
        if self.regioisomer_generator is not None:
            self.regioisomer_generator.log_summary()
        if generators.pubchem_edit_augmenter is not None:
            generators.pubchem_edit_augmenter.log_summary()
        if self.fragment_scorer is not None:
            logger.info(
                "The fragment judge: %d of %d molecules without a spectrum it supports kept the pool's order; "
                "%d of %d judged candidates scored 0",
                self.fragment_silent["molecules"],
                len(query_evidence),
                self.fragment_silent["zero candidates"],
                self.fragment_silent["candidates"],
            )
        if self.pool_scorer is not None:
            logger.info(
                "The pool selector's reader: %d of %d molecules had no landed shares and were ordered by form C alone",
                self.fragment_silent["molecules unread"],
                len(query_evidence),
            )
        if self.table_ranker is not None:
            logger.info(
                "The table ranker: %d of %d molecules failed, %d had no table candidates and %d no value it reads: "
                "those molecules used the fallback order",
                self.table_ranker_silent["failed molecules"],
                len(query_evidence),
                self.table_ranker_silent[f"molecules with {TableRankerFill.NO_TABLE_CANDIDATES.value}"],
                self.table_ranker_silent[f"molecules with {TableRankerFill.NOTHING_TO_READ.value}"],
            )
        if self.generated_tower_scorer is not None:
            logger.info(
                "The generated tower: %d of %d molecules failed and %d had no value for any candidate; %d of %d "
                "candidates without a value",
                self.generated_tower_silent["failed molecules"],
                len(query_evidence),
                self.generated_tower_silent["molecules without a value"],
                self.generated_tower_silent["candidates without a value"],
                self.generated_tower_silent["candidates"],
            )
        if self.fingerprint_separation_scorer is not None:
            logger.info(
                "The separation score: %d of %d molecules failed and %d had no spectrum the network reads; %d of %d "
                "candidates without a value",
                self.fingerprint_separation_silent["failed molecules"],
                len(query_evidence),
                self.fingerprint_separation_silent["molecules without a value"],
                self.fingerprint_separation_silent["candidates without a value"],
                self.fingerprint_separation_silent["candidates"],
            )
        if self.dual_arm_stage_a is not None or getattr(self, "dual_arm_arbitrator", None) is not None:
            mode_label = (
                "Arbitrator (wide-v6)" if getattr(self, "dual_arm_arbitrator", None) is not None else "Stage-A shield"
            )
            logger.info(
                "Dual-Arm %s (%d molecules): Tier 0=%d, Tier 1=%d, Tier 2=%d "
                "(falsification passed=%d, CBW echo blocked=%d); beam-PubChem rescue=%d cands across %d mols; "
                "R_cross_only cands=%d; Arm-D seats Top-5=%d, Top-25=%d",
                mode_label,
                len(query_evidence),
                self.dual_arm_counts["tier_0"],
                self.dual_arm_counts["tier_1"],
                self.dual_arm_counts["tier_2"],
                self.dual_arm_counts["falsification_passed"],
                self.dual_arm_counts["cbw_echo_blocked"],
                self.dual_arm_counts["pubchem_rescued_candidates"],
                self.dual_arm_counts["pubchem_rescued_molecules"],
                self.dual_arm_counts["r_cross_only_candidates"],
                self.dual_arm_counts["arm_d_seats_top5"],
                self.dual_arm_counts["arm_d_seats_top25"],
            )
            astra_batch = getattr(self.dual_arm_arbitrator, "astra_batch", None)
            if getattr(self.dual_arm_arbitrator, "late_retrieval_judges", False):
                logger.info(
                    "S118 eligible=%d, late changes=%d, writer relocations=%d",
                    self.dual_arm_counts["late_eligible"],
                    self.dual_arm_counts["late_changed"],
                    self.dual_arm_counts["writer_relocation_candidates"],
                )
            if astra_batch in (4, 5, 6):
                logger.info(
                    "%s eligible=%d, promoted=%d, retrieval cache misses=%d",
                    "Astra S116 (Neon-V2)"
                    if astra_batch == 6
                    else ("Astra E (Neon)" if astra_batch == 5 else "Astra D"),
                    self.dual_arm_counts["vote_eligible"],
                    self.dual_arm_counts["vote_promoted"],
                    self.dual_arm_counts["vote_cache_miss"],
                )
        return primary, control, core_rejections

    def _needs_forward_peak_cache(self) -> bool:
        if not isinstance(self.fragment_scorer, ForwardMatchScorer):
            return False
        regimes = (getattr(self, "ranking_regime", None), getattr(self, "shared_pubchem_regime", None))
        return any(
            isinstance(stage, SelectorRankCorrectionStage) and stage.evidence_set in WIDE_COMPOSITE_SETS
            for regime in regimes
            if regime is not None
            for stage in getattr(regime, "stages", ())
        )

    def _fragment_judge_pool(
        self,
        scored_pool: list[PooledCandidate],
        spectra: Sequence[Spectrum],
        stage_recorder: BaseStageRecorder,
    ) -> tuple[list[PooledCandidate], PeakEvidence | None, _ForwardPeakCache | None]:
        """Run `pool/fragment-judge` once and, when a `wide-v4` stage is active, retain per-query `PeakEvidence`
        and per-member scores so downstream shortlist scoring (Pass-1, Pass-2, `D50`/`D100`) needs zero extra
        2-FG/3-FG forward passes."""
        assert self.fragment_scorer is not None
        if not self._needs_forward_peak_cache():
            scored, whole = fragment_explained_with_evidence(
                scored_pool,
                spectra,
                self.fragment_scorer,
                self.fragment_groups,
                self.pool_scorer,
                keep_evidence=stage_recorder.recording,
                run_timer=self.run_timer,
            )
            return scored, whole, None

        wanted = frozenset(self.fragment_groups)
        judged = [position for position, candidate in enumerate(scored_pool) if not wanted or candidate.groups & wanted]
        if not judged:
            return list(scored_pool), None, None

        smiles = [scored_pool[position].smiles for position in judged]
        predictor = getattr(self.fragment_scorer, "predictor", None)
        cfg = getattr(self.fragment_scorer, "config", None) or MatchConfig()
        member_scores: tuple[np.ndarray | None, ...] | None = None
        if isinstance(predictor, MeanSpectrumPredictor) and len(predictor.members) >= 2:
            ens_res = ensemble_explained_by_peak(predictor, cfg, spectra, smiles)
            explained, judged_evidence, member_scores = ens_res.scores, ens_res.evidence, ens_res.member_scores
        else:
            explained, judged_evidence = self.fragment_scorer.explained_by_peak(spectra, smiles)
        if explained is None:
            return list(scored_pool), None, None

        selector_scores = None
        if judged_evidence is not None and self.pool_scorer is not None:
            with self.run_timer.stage(":reader"):
                judged_cands = [scored_pool[position] for position in judged]
                selector_scores = self.pool_scorer.scores(judged_cands, judged_evidence)

        answers = dict(zip(judged, explained.tolist(), strict=True))
        scores = dict(zip(judged, selector_scores, strict=True)) if selector_scores is not None else {}
        scored = [
            candidate.model_copy(
                update={"fragment_explanation": answers[position]}
                | ({"selector_score": scores[position]} if position in scores else {})
            )
            if position in answers
            else candidate
            for position, candidate in enumerate(scored_pool)
        ]
        whole = (
            _pad_pool_evidence(judged_evidence, judged, len(scored_pool))
            if (stage_recorder.recording and judged_evidence is not None)
            else None
        )
        forward_cache = None
        if judged_evidence is not None:
            smiles_index: dict[str, int] = {}
            for idx, smi in enumerate(smiles):
                smiles_index.setdefault(smi, idx)
            forward_cache = _ForwardPeakCache(
                evidence=judged_evidence,
                scores=explained,
                member_scores=member_scores,
                smiles_index=smiles_index,
                scorer_id=id(self.fragment_scorer),
                spectra=tuple(spectra),
            )
        return scored, whole, forward_cache

    def _score_query(
        self,
        generators: "_CandidateGenerators",
        group_limit_orderer: BasePoolOrderer,
        evidence: MassEvidence,
        mass_readings: MassEvidence,
        stage_recorder: BaseStageRecorder,
        *,
        skip_written: bool = False,
    ) -> tuple[
        list[PooledCandidate],
        list[Candidate],
        Counter[str],
        PeakEvidence | None,
        _ForwardPeakCache | None,
        _DualArmPacket | None,
    ]:
        timer = self.run_timer
        pubchem_pull = None
        if self.shared_pubchem_regime is not None:
            # Pull once before either arm's ranking work. An empty pull is still a completed lookup.
            with timer.stage("shared/pubchem-pull"):
                pubchem_pull = dict(generators.groups)[PoolGroupName.PUBCHEM].generate(evidence)
        with timer.stage("database/library"):
            library_candidates = generators.library.generate(evidence, mass_readings=mass_readings)
        with timer.stage("database/analogs"):
            analog_candidates = generators.analog.generate(evidence, mass_readings=mass_readings)
        fingerprint_candidates, tower_candidates = (), ()
        if generators.fingerprint:
            with timer.stage("database/fingerprint"):
                fingerprint_candidates = generators.fingerprint.generate(evidence, mass_readings=mass_readings)
        if generators.towers:
            with timer.stage("database/towers"):
                tower_candidates = generators.towers.generate(evidence, mass_readings=mass_readings)
        # Each group's generator times its own stages (`pubchem/chosen`, `written/selected`, ...).
        group_candidates = {}
        ion_window = None
        dual_arm_cfg = getattr(self, "dual_arm_arbitrator", None) or getattr(self, "dual_arm_stage_a", None)
        cbw_override: CatalogAnalogOverride | None = None
        written_beam_hits: WrittenBeamHits | None = None
        pubchem_gen: PubchemCandidateGenerator | None = None
        written_mass_tol = float(self.config.library.mass_tolerance_ppm)
        ordered_groups = (
            sorted(generators.groups, key=lambda pair: 1 if pair[0] == PoolGroupName.WRITTEN else 0)
            if (self.catalog_analog_bridge is not None or dual_arm_cfg is not None)
            else generators.groups
        )
        for name, generator in ordered_groups:
            if skip_written and name == PoolGroupName.WRITTEN:
                group_candidates[name] = []
                continue
            if name == PoolGroupName.PUBCHEM and isinstance(generator, PubchemCandidateGenerator):
                pubchem_gen = generator
            if name == PoolGroupName.PUBCHEM and pubchem_pull is not None:
                group_candidates[name] = pubchem_pull
            elif name == PoolGroupName.PUBCHEM and self.pubchem_ion_vector is not None:
                if not isinstance(generator, PubchemCandidateGenerator):
                    raise ValueError("The ion-vector profile requires the PubChem window generator")
                group_candidates[name], ion_window = generator.generate_with_ion_window(
                    evidence, self.pubchem_ion_vector
                )
            elif (
                name == PoolGroupName.WRITTEN
                and self.catalog_analog_bridge is not None
                and isinstance(generator, WrittenCandidateGenerator)
                and (analog_cfg := writer_analog_stream_config(generator.structure_writer)) is not None
            ):
                with timer.stage("written/catalog-bridge"):
                    db_cands = tower_candidates if tower_candidates else library_candidates
                    pub_cands = group_candidates.get(PoolGroupName.PUBCHEM, ())
                    edit_cands = group_candidates.get(PoolGroupName.EDITS, ())
                    # `absent_from_pubchem` masks external DB/PubChem libraries (`MASKED_GROUPS`), whereas `EDITS`
                    # synthesizes products at runtime from already-masked parents; keep `exclude_from_edits=False`
                    # so local Class-3 validation matches Kaggle serving parity while still closing PubChem tautomer
                    # leaks via `excluded_connectivity_keys`.
                    catalog_override = self.catalog_analog_bridge.build_override(
                        evidence,
                        database_candidates=db_cands,
                        pubchem_candidates=pub_cands,
                        edits_candidates=edit_cands,
                        analog_config=analog_cfg,
                        fragment_scorer=self.fragment_scorer,
                        excluded_structure_keys=generators.excluded_structure_keys,
                        excluded_connectivity_keys=generators.excluded_connectivity_keys,
                        exclude_from_edits=False,
                    )
                    cbw_override = catalog_override
                group_candidates[name] = generator.generate(evidence, catalog_override=catalog_override)
            else:
                group_candidates[name] = generator.generate(evidence)
            if dual_arm_cfg is not None and name == PoolGroupName.WRITTEN:
                written_beam_hits = getattr(group_candidates[name], "beam_hits", None) or getattr(
                    generator, "last_beam_hits", None
                )
                gen_cfg = getattr(generator, "config", None)
                if gen_cfg is not None and hasattr(gen_cfg, "mass_tolerance_ppm"):
                    written_mass_tol = float(gen_cfg.mass_tolerance_ppm)

        dual_arm_packet: _DualArmPacket | None = None
        arm_r_group_candidates = group_candidates
        if dual_arm_cfg is not None:
            db_idx = generators.library.structure_index
            db_win = db_idx.within(mass_readings.neutral_mass, self.config.library.search_tolerance_ppm)
            db_window_skeys = frozenset(str(k) for k in db_idx.keys[db_win])
            pc_window_skeys = (
                frozenset(pubchem_gen.last_window_by_key)
                if pubchem_gen is not None and pubchem_gen.last_window_by_key
                else frozenset()
            )
            # Clean Dual-Arm Isolation: hold WRITTEN strictly out of Arm R (`PoolSelector` / `wide-v5` / Pass-2).
            arm_r_group_candidates = {k: v for k, v in group_candidates.items() if k != PoolGroupName.WRITTEN}
            dual_arm_packet = _DualArmPacket(
                beam_hits=written_beam_hits,
                cbw_override=cbw_override,
                db_window_structure_keys=db_window_skeys,
                pc_window_structure_keys=pc_window_skeys,
                written_mass_tolerance_ppm=written_mass_tol,
            )

        if stage_recorder.recording:
            self._report_proposed(
                stage_recorder,
                generators,
                evidence,
                mass_readings,
                [*library_candidates, *analog_candidates, *fingerprint_candidates, *tower_candidates],
                group_candidates,
            )

        pool = pooled_candidates(
            library_candidates,
            analog_candidates,
            fingerprint_candidates,
            tower_candidates,
            arm_r_group_candidates,
            generators.deferring_groups,
        )
        if written_beam_hits is not None:
            pool = writer_beam_candidates(pool, written_beam_hits, self.connectivity_keyer)
        pool_with_analogs = self._candidate_evidence(pool, generators, evidence)
        if stage_recorder.recording:
            self._report_considered(stage_recorder, evidence.molecule_id, pool_with_analogs, group_limit_orderer)
        with timer.stage("pool/limits-and-rules"):
            limited_pool = self._apply_group_limits(pool_with_analogs, group_limit_orderer)
            rescued_skeys: frozenset[str] = frozenset()
            if (
                dual_arm_cfg is not None
                and dual_arm_cfg.enable_beam_pubchem_rescue
                and written_beam_hits is not None
                and pubchem_gen is not None
                and pubchem_gen.last_window_by_key
            ):
                with timer.stage("dual-arm/beam-pubchem-rescue"):
                    rescued_pooled = self._admit_rescued_pubchem_candidates(
                        evidence=evidence,
                        generators=generators,
                        pubchem_gen=pubchem_gen,
                        written_beam_hits=written_beam_hits,
                        limited_pool=limited_pool,
                    )
                    if rescued_pooled:
                        limited_pool = [*limited_pool, *rescued_pooled]
                        rescued_skeys = frozenset(cand.structure_key for cand in rescued_pooled)
            admitted_pool, rejected = self.candidate_rule_set.kept(limited_pool, evidence)
        if ion_window is not None:
            with timer.stage("pubchem/ion-vector-exchange"):
                retained, incoming = ion_window.exchange(
                    admitted_pool, evidence, self.candidate_rule_set, self.connectivity_keyer
                )
                if incoming:
                    incoming_pool = self._candidate_evidence(incoming, generators, evidence)
                    if written_beam_hits is not None:
                        incoming_pool = writer_beam_candidates(
                            incoming_pool, written_beam_hits, self.connectivity_keyer
                        )
                    admitted_pool = [*retained, *incoming_pool]
                logger.info("PubChem ion-vector exchange %s: %d new identities", evidence.molecule_id, len(incoming))
        if rescued_skeys:
            kept_rescued = sum(1 for cand in admitted_pool if cand.structure_key in rescued_skeys)
            if kept_rescued > 0:
                self.dual_arm_counts["pubchem_rescued_molecules"] += 1
                self.dual_arm_counts["pubchem_rescued_candidates"] += kept_rescued
        if stage_recorder.recording:
            self._report_members(stage_recorder, evidence.molecule_id, "kept", limited_pool)
            self._report_members(stage_recorder, evidence.molecule_id, "pool", admitted_pool)
        if self.config.analog_max is not None:
            with timer.stage("pool/analog-max"):
                admitted_pool = self._with_analog_max(admitted_pool, generators.analog, evidence)
        with timer.stage("pool/judge"):
            scored_pool = self._judged(evidence, admitted_pool)
        peak_evidence = None
        forward_cache = None
        if self.fragment_scorer is not None:
            # After the groups are cut to size: only the candidates that stay are fragmented.
            with timer.stage("pool/fragment-judge"):
                scored_pool, peak_evidence, forward_cache = self._fragment_judge_pool(
                    scored_pool, evidence.spectra, stage_recorder
                )
            answers = [c.fragment_explanation for c in scored_pool if c.fragment_explanation is not None]
            self.fragment_silent["molecules"] += int(bool(scored_pool) and not answers)
            if self.pool_scorer is not None:
                # Such a molecule is ordered by form C's numbers alone.
                self.fragment_silent["molecules unread"] += int(
                    bool(scored_pool) and all(c.selector_score is None for c in scored_pool)
                )
            self.fragment_silent["candidates"] += len(answers)
            self.fragment_silent["zero candidates"] += sum(answer == 0.0 for answer in answers)
        if self.generated_tower_scorer is not None:
            with timer.stage("pool/generated-tower"):
                scored_pool = self._with_generated_tower(evidence, scored_pool)
            without = sum(candidate.generated_tower_score is None for candidate in scored_pool)
            self.generated_tower_silent["candidates"] += len(scored_pool)
            self.generated_tower_silent["candidates without a value"] += without
            self.generated_tower_silent["molecules without a value"] += int(
                bool(scored_pool) and without == len(scored_pool)
            )
        if self.fingerprint_separation_scorer is not None:
            with timer.stage("pool/fingerprint-separation"):
                scored_pool = self._with_fingerprint_separation(evidence, scored_pool)
            without = sum(candidate.fingerprint_separation_score is None for candidate in scored_pool)
            self.fingerprint_separation_silent["candidates"] += len(scored_pool)
            self.fingerprint_separation_silent["candidates without a value"] += without
            self.fingerprint_separation_silent["molecules without a value"] += int(
                bool(scored_pool) and without == len(scored_pool)
            )
        if self.table_ranker is not None and self.shared_pubchem_regime is None:
            with timer.stage("pool/table-ranker"):
                scored_pool = self._with_table_ranker(evidence, scored_pool)

        padding_candidates = [candidate for candidate in library_candidates if not candidate.in_pool]
        with timer.stage("pool/limits-and-rules"):
            padding, rejected_padding = self.candidate_rule_set.kept(padding_candidates, evidence)
        rejected.update(rejected_padding)
        if stage_recorder.recording:
            stage_recorder.record(
                evidence.molecule_id, PADDING_GROUP, "proposed", [candidate.structure_key for candidate in padding]
            )
        return (
            scored_pool,
            padding,
            rejected,
            peak_evidence if stage_recorder.recording else None,
            forward_cache,
            dual_arm_packet,
        )

    def _report_proposed(
        self,
        stage_recorder: BaseStageRecorder,
        generators: "_CandidateGenerators",
        evidence: MassEvidence,
        mass_readings: MassEvidence,
        database_candidates: Sequence[Candidate],
        group_candidates: Mapping[PoolGroupName, Sequence[Candidate]],
    ) -> None:
        molecule_id = evidence.molecule_id
        index = generators.library.structure_index
        window = index.within(mass_readings.neutral_mass, self.config.library.search_tolerance_ppm)
        stage_recorder.record(molecule_id, DATABASE_GROUP, "window", [str(key) for key in index.keys[window]])
        proposed = dict.fromkeys(candidate.structure_key for candidate in database_candidates if candidate.in_pool)
        stage_recorder.record(molecule_id, DATABASE_GROUP, "proposed", list(proposed))
        for name, candidates in group_candidates.items():
            stage_recorder.record(
                molecule_id,
                name.value,
                "proposed",
                [candidate.structure_key for candidate in candidates],
                [candidate.score for candidate in candidates],
                [candidate.smiles for candidate in candidates],
            )

    def _report_considered(
        self,
        stage_recorder: BaseStageRecorder,
        molecule_id: str,
        pool: Sequence[PooledCandidate],
        orderer: BasePoolOrderer,
    ) -> None:
        """Each group with a limit: its candidates in the pool's order, before the limit cuts."""
        for pool_group in self.pool_groups:
            if pool_group.config.kept is None:
                continue
            members = orderer.ordered([candidate for candidate in pool if pool_group.name in candidate.groups])
            stage_recorder.record(
                molecule_id,
                pool_group.name.value,
                "considered",
                [candidate.structure_key for candidate in members],
                [candidate.score for candidate in members],
                [candidate.smiles for candidate in members],
            )

    def _report_members(
        self, stage_recorder: BaseStageRecorder, molecule_id: str, stage: str, pool: Sequence[PooledCandidate]
    ) -> None:
        """The candidates of the database and of each group in `pool`."""
        stage_recorder.record(
            molecule_id, DATABASE_GROUP, stage, [candidate.structure_key for candidate in pool if not candidate.groups]
        )
        for pool_group in self.pool_groups:
            stage_recorder.record(
                molecule_id,
                pool_group.name.value,
                stage,
                [candidate.structure_key for candidate in pool if pool_group.name in candidate.groups],
            )

    def _scored_answer(
        self, generators: "_CandidateGenerators", evidence: MassEvidence, smiles: str
    ) -> PooledCandidate | None:
        return self._scored_answers(generators, evidence, [smiles])[0]

    def _scored_answers(
        self, generators: "_CandidateGenerators", evidence: MassEvidence, smiles: Sequence[str]
    ) -> list[PooledCandidate | None]:
        readable = []
        for place, one in enumerate(smiles):
            structure_key, mass = structure_key_of(one), exact_mass(one)
            if structure_key is not None and mass is not None:
                readable.append((place, one, structure_key, mass))
        if not evidence.spectra or not readable:
            return [None] * len(smiles)
        texts = [one for _, one, _, _ in readable]
        analog_scores = generators.analog.evidence_for(evidence, texts)
        tower_scores = (
            self.structure_scorer.scores(evidence.spectra, texts) if self.structure_scorer is not None else None
        )
        likeness = self.natural_likeness.of(texts) if self.natural_likeness is not None else None
        answers = [
            PooledCandidate(
                structure_key=structure_key,
                smiles=one,
                mass_error_ppm=float(np.median(mass_errors_ppm(evidence, mass))),
                library_score=generators.library.library_score(evidence, structure_key),
                analog_score=float(analog_scores[index]) or None,
                tower_score=float(tower_scores[index]) if tower_scores is not None else None,
                documentation=generators.documentation_reader.documentation_of(structure_key)
                if generators.documentation_reader is not None
                else None,
                natural_likeness=float(likeness[index]) if likeness is not None else None,
            )
            for index, (_, one, structure_key, mass) in enumerate(readable)
        ]
        if generators.channel_prior_reader is not None:
            priors = generators.channel_prior_reader.priors(evidence, [answer.structure_key for answer in answers])
            answers = [
                answer.model_copy(update={"channel_prior": prior})
                for answer, prior in zip(answers, priors, strict=True)
            ]
        answers = self._with_analog_max(answers, generators.analog, evidence)
        answers = self._judged(evidence, answers)
        if self.fragment_scorer is not None:
            answers = fragment_explained_candidates(
                answers, evidence.spectra, self.fragment_scorer, (), self.pool_scorer
            )
        if self.generated_tower_scorer is not None:
            answers = self._with_generated_tower(evidence, answers)
        if self.fingerprint_separation_scorer is not None:
            answers = self._with_fingerprint_separation(evidence, answers)
        found: list[PooledCandidate | None] = [None] * len(smiles)
        for (place, _, _, _), answer in zip(readable, answers, strict=True):
            found[place] = answer
        return found

    def _hydrate_generated_candidates(
        self,
        evidence: MassEvidence,
        candidates: Sequence[PooledCandidate],
        analog_generator: AnalogCandidateGenerator | None,
    ) -> list[PooledCandidate]:
        """Hydrate `analog_score`, `fingerprint_separation_score` (`pt-fp-sep`), and `round_trip_score` on newly
        generated regioisomer / PubChem-edit candidates so Pass-2 ranker trees do not route them into missing-value
        branches while keeping their `groups` (`REGIOISOMERS` / `PUBCHEM_EDITS`) strictly intact."""
        if not candidates:
            return []
        hydrated = [
            cand.model_copy(update={"round_trip_score": cand.tower_score})
            if (cand.round_trip_score is None and cand.tower_score is not None)
            else cand
            for cand in candidates
        ]
        smiles = [cand.smiles for cand in hydrated]
        if analog_generator is not None:
            analog_scores = analog_generator.evidence_for(evidence, smiles)
            hydrated = [
                cand.model_copy(update={"analog_score": float(score) or None})
                for cand, score in zip(hydrated, analog_scores, strict=True)
            ]
            if (
                hasattr(self, "_with_analog_max")
                and getattr(self, "config", None) is not None
                and getattr(self.config, "analog_max", None) is not None
            ):
                hydrated = self._with_analog_max(hydrated, analog_generator, evidence)
        if getattr(self, "fingerprint_separation_scorer", None) is not None:
            hydrated = self._with_fingerprint_separation(evidence, hydrated)
        pool_scorer = getattr(self, "pool_scorer", None)
        fragment_scorer = getattr(self, "fragment_scorer", None)
        if pool_scorer is not None and fragment_scorer is not None:
            needs_pr = [cand for cand in hydrated if cand.selector_score is None]
            if needs_pr:
                scored_pr = fragment_explained_candidates(needs_pr, evidence.spectra, fragment_scorer, (), pool_scorer)
                pr_by_smiles = {
                    cand.smiles: cand.selector_score for cand in scored_pr if cand.selector_score is not None
                }
                if pr_by_smiles:
                    hydrated = [
                        cand.model_copy(update={"selector_score": pr_by_smiles[cand.smiles]})
                        if cand.selector_score is None and cand.smiles in pr_by_smiles
                        else cand
                        for cand in hydrated
                    ]
        return hydrated

    def _record_query(
        self,
        results: "_QueryResults",
        orderer: BasePoolOrderer,
        analog_generator: AnalogCandidateGenerator,
        evidence: MassEvidence,
        scored_pool: list[PooledCandidate],
        padding: list[Candidate],
        absent_connectivity_keys: frozenset[str],
        *,
        catalog_pool: CatalogPool | None,
        proposals: list[CatalogProposal],
        answer_rank: int | None,
        energy_references: EnergyReferenceLibrary | None = None,
        mass_independent: bool = False,
        arm_ranking_listener: ArmRankingListener | None = None,
        b_provenance_listener: BRankListener | None = None,
        extra_adduct_scans: Sequence[Spectrum] = (),
        forward_cache: _ForwardPeakCache | None = None,
        pubchem_edit_augmenter: PubchemEditAugmenter | None = None,
        dual_arm_packet: _DualArmPacket | None = None,
        trace_recording: bool = False,
        pass1_landed_smiles: Sequence[str] = (),
        wall_deadline: float | None = None,
        wall_emergency_deadline: float | None = None,
        wall_clock: Callable[[], float] = time.monotonic,
        skip_slow_passes: bool = False,
        skip_arm_d: bool = False,
        keep_pools: bool = True,
    ) -> None:
        molecule_id = evidence.molecule_id
        if catalog_pool is not None:
            merged = catalog_pool.merge(evidence, scored_pool, padding, proposals)
            results.catalog_proposals.extend(merged.proposals)
            results.catalog_diagnostics.append(
                {
                    "molecule_id": molecule_id,
                    "answer_full_fingerprint_rank": answer_rank,
                    "fingerprint_proposals": len(proposals),
                    "new_fingerprint_candidates": merged.additions,
                    "new_candidates": merged.additions,
                    "promoted_padding": merged.promoted,
                }
            )
            results.catalog_rejections.update(merged.rejected)

            # Judge only catalog additions, including candidates promoted from padding.
            previously_judged = len(scored_pool)
            scored_pool, padding = merged.pool, merged.padding
            if len(scored_pool) > previously_judged:
                catalog_additions = self._with_analog_max(scored_pool[previously_judged:], analog_generator, evidence)
                scored_pool = scored_pool[:previously_judged] + self._judged(evidence, catalog_additions)

        shared_pool = scored_pool
        s0_logits = None
        if self.spectral_order is not None and self.spectral_order.calibration.pool_fraction:
            with self.run_timer.stage("pool/s0-separation"):
                scored_pool, s0_logits = self.spectral_order.adjust_pool(evidence, scored_pool)
        masked = absence_masking(scored_pool, absent_connectivity_keys, self.connectivity_keyer)
        cache_fields = (
            {
                "forward_peak_evidence": forward_cache.evidence,
                "forward_peak_scores": forward_cache.scores,
                "forward_member_scores": forward_cache.member_scores,
                "forward_smiles_index": forward_cache.smiles_index,
                "forward_scorer_id": forward_cache.scorer_id,
                "forward_spectra": forward_cache.spectra,
            }
            if forward_cache is not None
            else {}
        )
        with self.run_timer.stage("pool/order"):
            context = StageContext(
                energy_references=energy_references,
                evidence=evidence,
                pool=tuple(scored_pool),
                masked=masked,
                submitted_groups=self.config.submitted_groups,
                mass_independent=mass_independent,
                **cache_fields,
            )
            selector_ordered = list(orderer.ordered(scored_pool))
            ours = our_arm(selector_ordered, scored_pool)
            # The public arm, the arm fuser and the final stages; our arm's order when a list or a fuser raises.
            staged = self.ranking_regime.ranked(ours, evidence, scored_pool, context)
            # The padding is never part of the regime: it follows whatever order it made.
            ordered = [*(ranked.candidate for ranked in staged.in_order), *padding]
            submitted = submitted_candidates(ordered, scored_pool, self.config.submitted_groups)
        with self.run_timer.stage("pool/ranking"):
            probe = self.config.submitted_probe
            ranking = distinct_ranking(
                (candidate.smiles for candidate in submitted if not masked(candidate)),
                self.connectivity_keyer,
                top_k=probe.depth if probe else TOP_K,
            )
            if probe:
                ranking = recall_probe_ranking(ranking, molecule_id, probe.filler, probe.first, probe.shown, probe.seed)
        regioisomer_generator = getattr(self, "regioisomer_generator", None)
        active_pe_aug = (
            pubchem_edit_augmenter
            if pubchem_edit_augmenter is not None
            else getattr(self, "pubchem_edit_augmenter", None)
        )
        if isinstance(active_pe_aug, PubchemEditAugmenterFactory):
            active_pe_aug = None
        use_two_pass = bool(getattr(self, "two_pass_shortlist", False))
        wall_expired = skip_slow_passes or (wall_deadline is not None and wall_clock() >= wall_deadline)
        run_regio = (
            not wall_expired
            and regioisomer_generator is not None
            and probe is None
            and (not self.config.submitted_groups or PoolGroupName.REGIOISOMERS in self.config.submitted_groups)
        )
        run_pe = (
            not wall_expired
            and active_pe_aug is not None
            and probe is None
            and (not self.config.submitted_groups or PoolGroupName.PUBCHEM_EDITS in self.config.submitted_groups)
        )
        if run_regio or run_pe:
            pool_expanded = False
            by_smiles = {candidate.smiles: candidate for candidate in scored_pool}
            finalists = [by_smiles[smiles] for smiles in ranking if smiles in by_smiles]
            padding_tail = [smiles for smiles in ranking if smiles not in by_smiles]
            if finalists:
                existing_keys = {
                    key
                    for candidate in scored_pool
                    if not masked(candidate)
                    for key in (candidate.structure_key, candidate.structure_key[:14])
                }
                if use_two_pass:
                    dual_arm_cfg = getattr(self, "dual_arm_stage_a", None)
                    unpin_undoc = bool(dual_arm_cfg is not None and dual_arm_cfg.unpin_undocumented_catalog_consensus)
                    unpin_kw: dict[str, bool] = {"allow_undocumented_catalog_consensus": True} if unpin_undoc else {}
                    generated: list[PooledCandidate] = []
                    seen_gen_keys: set[str] = set()
                    seen_gen_smiles: set[str] = set()
                    scored_by_smiles: dict[str, ScoredRegioisomer] = {}
                    if run_regio:
                        with self.run_timer.stage("pool/regioisomers"):
                            regio = regioisomer_generator.augment(
                                evidence,
                                finalists,
                                existing_keys=existing_keys,
                                top_k=TOP_K,
                                **unpin_kw,
                            )
                        for cand in regio.inserted:
                            if cand.structure_key not in seen_gen_keys and cand.smiles not in seen_gen_smiles:
                                generated.append(cand)
                                seen_gen_keys.add(cand.structure_key)
                                seen_gen_smiles.add(cand.smiles)
                        for item in regio.scored:
                            scored_by_smiles.setdefault(item.smiles, item)
                            if (
                                item.qualified
                                and item.structure_key not in seen_gen_keys
                                and item.smiles not in seen_gen_smiles
                            ):
                                pmass = exact_mass(item.smiles)
                                merr = float(np.median(mass_errors_ppm(evidence, pmass))) if pmass is not None else 0.0
                                generated.append(
                                    pooled_from_scored_regioisomer(
                                        item, group=PoolGroupName.REGIOISOMERS, mass_error_ppm=merr
                                    )
                                )
                                seen_gen_keys.add(item.structure_key)
                                seen_gen_smiles.add(item.smiles)
                    if run_pe:
                        pe_existing = set(existing_keys)
                        for cand in generated:
                            pe_existing.add(cand.structure_key)
                            pe_existing.add(cand.structure_key[:14])
                        with self.run_timer.stage("pool/pubchem-edits-aug"):
                            pe_aug = active_pe_aug.augment(
                                evidence,
                                finalists,
                                existing_keys=pe_existing,
                                top_k=TOP_K,
                                **unpin_kw,
                            )
                        for cand in pe_aug.inserted:
                            if cand.structure_key not in seen_gen_keys and cand.smiles not in seen_gen_smiles:
                                generated.append(cand)
                                seen_gen_keys.add(cand.structure_key)
                                seen_gen_smiles.add(cand.smiles)
                        for item in pe_aug.scored:
                            scored_by_smiles.setdefault(item.smiles, item)
                            if (
                                item.qualified
                                and item.structure_key not in seen_gen_keys
                                and item.smiles not in seen_gen_smiles
                            ):
                                pmass = exact_mass(item.smiles)
                                merr = float(np.median(mass_errors_ppm(evidence, pmass))) if pmass is not None else 0.0
                                generated.append(
                                    pooled_from_scored_regioisomer(
                                        item, group=PoolGroupName.PUBCHEM_EDITS, mass_error_ppm=merr
                                    )
                                )
                                seen_gen_keys.add(item.structure_key)
                                seen_gen_smiles.add(item.smiles)
                    if generated:
                        if dual_arm_packet is not None and dual_arm_packet.beam_hits is not None:
                            generated = writer_beam_candidates(
                                generated, dual_arm_packet.beam_hits, self.connectivity_keyer
                            )
                        with self.run_timer.stage("pool/two-pass-rerank"):
                            hydrated_gen = self._hydrate_generated_candidates(evidence, generated, analog_generator)
                            pass2_pool = [*scored_pool, *hydrated_gen]
                            pass2_masked = absence_masking(
                                pass2_pool, absent_connectivity_keys, self.connectivity_keyer
                            )
                            pass2_context = StageContext(
                                energy_references=energy_references,
                                evidence=evidence,
                                pool=tuple(pass2_pool),
                                masked=pass2_masked,
                                submitted_groups=self.config.submitted_groups,
                                mass_independent=mass_independent,
                                **cache_fields,
                            )
                            ours2 = our_arm(orderer.ordered(pass2_pool), pass2_pool)
                            v6_stage = RetrievalPipeline._wide_v6_stage(self)
                            pass1_v6_cache = (
                                (
                                    v6_stage.last_gate_weight,
                                    v6_stage.last_arm_r_molecule_id,
                                    dict(v6_stage.last_arm_r_scores),
                                    dict(v6_stage.last_vote_signals),
                                    dict(v6_stage.last_neon_r_signals),
                                    v6_stage.last_arm_r_g_v5,
                                    v6_stage.last_arm_r_max_lib,
                                )
                                if v6_stage is not None
                                else None
                            )
                            staged2 = self.ranking_regime.ranked(ours2, evidence, pass2_pool, pass2_context)
                            pass2_ranked_smiles = [
                                ranked.candidate.smiles
                                for ranked in staged2.in_order
                                if not pass2_masked(ranked.candidate)
                            ]
                            gen_by_smiles = {cand.smiles: cand for cand in hydrated_gen}
                            if run_regio and run_pe:
                                rc, pc = regioisomer_generator.config, active_pe_aug.guard_config
                                pin_cfg = rc.model_copy(
                                    update={
                                        "protected_top_k": max(rc.protected_top_k, pc.protected_top_k),
                                        "protected_catalog_top_k": max(
                                            rc.protected_catalog_top_k, pc.protected_catalog_top_k
                                        ),
                                        "protect_documented_catalog": (
                                            rc.protect_documented_catalog or pc.protect_documented_catalog
                                        ),
                                        "seat_library_protect_threshold": min(
                                            rc.seat_library_protect_threshold, pc.seat_library_protect_threshold
                                        ),
                                        "allow_generated_top_k_consensus": (
                                            rc.allow_generated_top_k_consensus and pc.allow_generated_top_k_consensus
                                        ),
                                        "allow_undocumented_catalog_consensus": (
                                            True
                                            if (
                                                rc.allow_undocumented_catalog_consensus
                                                or pc.allow_undocumented_catalog_consensus
                                            )
                                            else rc.allow_undocumented_catalog_consensus
                                        ),
                                    }
                                )
                            elif run_regio:
                                pin_cfg = regioisomer_generator.config
                            else:
                                pin_cfg = active_pe_aug.guard_config
                            if unpin_undoc:
                                pin_cfg = pin_cfg.model_copy(update={"allow_undocumented_catalog_consensus": True})
                            pass2_ranking, surviving_gen = apply_two_pass_seat_pinning(
                                finalists,
                                pass2_ranked_smiles,
                                gen_by_smiles,
                                scored_by_smiles,
                                pin_cfg,
                                self.connectivity_keyer,
                                top_k=TOP_K,
                                pool_by_smiles=by_smiles,
                            )
                        if padding_tail:
                            seen_cks = {ck for s in pass2_ranking if (ck := self.connectivity_keyer.key(s))}
                            preserved_padding = [
                                s for s in padding_tail if (ck := self.connectivity_keyer.key(s)) and ck not in seen_cks
                            ]
                            ranking = [*pass2_ranking, *preserved_padding][:TOP_K]
                        else:
                            ranking = pass2_ranking
                        if surviving_gen:
                            scored_pool = [*scored_pool, *surviving_gen]
                            pool_expanded = True
                        elif v6_stage is not None and pass1_v6_cache is not None:
                            # Pass 2 admitted no generated candidates: restore the clean Pass-1 wide-v6 cache so
                            # rejected generated ghosts cannot evict Pass-1 scores or force a redundant 3rd GPU pass.
                            (
                                v6_stage.last_gate_weight,
                                v6_stage.last_arm_r_molecule_id,
                                v6_stage.last_arm_r_scores,
                                v6_stage.last_vote_signals,
                                v6_stage.last_neon_r_signals,
                                v6_stage.last_arm_r_g_v5,
                                v6_stage.last_arm_r_max_lib,
                            ) = pass1_v6_cache
                else:
                    cur_ranking = [cand.smiles for cand in finalists]
                    cur_finalists = list(finalists)
                    cur_by_smiles = dict(by_smiles)
                    cur_existing = set(existing_keys)
                    if run_regio:
                        with self.run_timer.stage("pool/regioisomers"):
                            regio = regioisomer_generator.augment(
                                evidence,
                                cur_finalists,
                                existing_keys=cur_existing,
                                top_k=TOP_K,
                            )
                        cur_ranking = list(regio.ranking)
                        if regio.inserted:
                            inserted_regio = (
                                writer_beam_candidates(
                                    regio.inserted, dual_arm_packet.beam_hits, self.connectivity_keyer
                                )
                                if dual_arm_packet is not None and dual_arm_packet.beam_hits is not None
                                else list(regio.inserted)
                            )
                            scored_pool = [*scored_pool, *inserted_regio]
                            pool_expanded = True
                            for cand in inserted_regio:
                                cur_by_smiles[cand.smiles] = cand
                                cur_existing.add(cand.structure_key)
                                cur_existing.add(cand.structure_key[:14])
                        cur_finalists = [cur_by_smiles[s] for s in cur_ranking if s in cur_by_smiles]
                    if run_pe and cur_finalists:
                        with self.run_timer.stage("pool/pubchem-edits-aug"):
                            pe_aug = active_pe_aug.augment(
                                evidence,
                                cur_finalists,
                                existing_keys=cur_existing,
                                top_k=TOP_K,
                            )
                        cur_ranking = list(pe_aug.ranking)
                        if pe_aug.inserted:
                            inserted_pe = (
                                writer_beam_candidates(
                                    pe_aug.inserted, dual_arm_packet.beam_hits, self.connectivity_keyer
                                )
                                if dual_arm_packet is not None and dual_arm_packet.beam_hits is not None
                                else list(pe_aug.inserted)
                            )
                            scored_pool = [*scored_pool, *inserted_pe]
                            pool_expanded = True
                    if padding_tail:
                        seen_cks = {ck for s in cur_ranking if (ck := self.connectivity_keyer.key(s))}
                        preserved_padding = [
                            s for s in padding_tail if (ck := self.connectivity_keyer.key(s)) and ck not in seen_cks
                        ]
                        ranking = [*cur_ranking, *preserved_padding][:TOP_K]
                    else:
                        ranking = cur_ranking
            if pool_expanded:
                masked = absence_masking(scored_pool, absent_connectivity_keys, self.connectivity_keyer)
                context = StageContext(
                    energy_references=energy_references,
                    evidence=evidence,
                    pool=tuple(scored_pool),
                    masked=masked,
                    submitted_groups=self.config.submitted_groups,
                    mass_independent=mass_independent,
                    **cache_fields,
                )
                selector_ordered = list(orderer.ordered(scored_pool))
        dual_arm_arb_cfg = getattr(self, "dual_arm_arbitrator", None)
        dual_arm_cfg = getattr(self, "dual_arm_stage_a", None)
        d_landed_smiles: tuple[str, ...] = ()
        d_landed_rows: tuple[LandedSpectrum, ...] = ()
        wall_expired_d = (
            skip_arm_d
            or skip_slow_passes
            or (wall_deadline is not None and wall_clock() >= wall_deadline)
            or (wall_emergency_deadline is not None and wall_clock() >= wall_emergency_deadline)
        )
        if (
            not wall_expired_d
            and (dual_arm_arb_cfg is not None or dual_arm_cfg is not None)
            and dual_arm_packet is not None
            and probe is None
            and (not self.config.submitted_groups or PoolGroupName.WRITTEN in self.config.submitted_groups)
        ):
            if dual_arm_arb_cfg is not None:
                with self.run_timer.stage("pool/dual-arm-arbitrator"):
                    da_out = self._apply_dual_arm_arbitrator(
                        evidence=evidence,
                        arm_r_ranking=ranking,
                        arm_r_ordered=ordered,
                        arm_r_selector_ordered=selector_ordered,
                        scored_pool=scored_pool,
                        masked=masked,
                        context=context,
                        dual_arm_packet=dual_arm_packet,
                        config=dual_arm_arb_cfg,
                        analog_generator=analog_generator,
                        trace_all_arm_d=trace_recording,
                        capture_d_landed=trace_recording,
                    )
            else:
                assert dual_arm_cfg is not None
                with self.run_timer.stage("pool/dual-arm-stage-a"):
                    da_out = self._apply_dual_arm_stage_a(
                        evidence=evidence,
                        arm_r_ranking=ranking,
                        arm_r_ordered=ordered,
                        scored_pool=scored_pool,
                        masked=masked,
                        dual_arm_packet=dual_arm_packet,
                        config=dual_arm_cfg,
                        analog_generator=analog_generator,
                        trace_all_arm_d=trace_recording,
                        capture_d_landed=trace_recording,
                    )
            ranking = da_out.ranking
            beam_stats = da_out.beam_stats
            d_landed_smiles = da_out.d_landed_smiles
            d_landed_rows = da_out.d_landed_rows
            if beam_stats is not None:
                context = context.model_copy(update={"unfiltered_beam_stats": beam_stats})
                q_meta = {
                    "rho_novel_cat": float(beam_stats.rho_novel_cat),
                    "n_raw_beam": int(da_out.n_raw_beam),
                    "top1_in_cat": bool(beam_stats.top1_in_cat),
                    "pc_rte_fg_tan": da_out.pc_rte_fg_tan,
                }
                scored_pool = [cand.model_copy(update=q_meta) for cand in scored_pool]
                arm_d_rows = [cand.model_copy(update=q_meta) for cand in da_out.arm_d_pooled]
            else:
                arm_d_rows = da_out.arm_d_pooled
            if arm_d_rows:
                scored_pool = [*scored_pool, *arm_d_rows]
        if trace_recording and isinstance(self.fragment_scorer, ForwardMatchScorer):
            pass1_rows = results.landed.get(molecule_id, ())
            covered = set(pass1_landed_smiles) if pass1_rows else set()
            if d_landed_rows:
                covered.update(d_landed_smiles)
            extra_smiles = list(
                dict.fromkeys(
                    cand.smiles
                    for cand in scored_pool
                    if cand.smiles not in covered
                    and (not self.fragment_groups or bool(cand.groups & set(self.fragment_groups)))
                )
            )
            if not (
                pass1_rows and not d_landed_rows and not extra_smiles and len(scored_pool) == len(pass1_landed_smiles)
            ):
                extra_rows: list[LandedSpectrum] = []
                if extra_smiles and (pass1_rows or d_landed_rows):
                    _, extra_ev = self.fragment_scorer.explained_by_peak(evidence.spectra, extra_smiles)
                    if extra_ev is not None:
                        extra_rows = landed_spectra(molecule_id, extra_ev)
                assembled = assemble_landed_rows(
                    [cand.smiles for cand in scored_pool],
                    [
                        (pass1_landed_smiles, pass1_rows),
                        (d_landed_smiles, d_landed_rows),
                        (extra_smiles, extra_rows),
                    ],
                )
                if assembled:
                    results.landed[molecule_id] = assembled
        if self.spectral_order is not None:
            with self.run_timer.stage("pool/spectral-order"):
                ranking = self.spectral_order.rank(ranking, evidence, scored_pool, s0_logits)
        if keep_pools:
            results.scored_pools[molecule_id] = scored_pool
            results.padding[molecule_id] = padding
            results.pools[molecule_id] = _whole_pool(ordered, scored_pool, padding)
        if self.rank_fusion is not None:
            # Checkpoint B's own seats before starting the other arm.
            if b_provenance_listener is not None:
                b_provenance_listener(
                    self._b_rank_provenance(ranking, submitted, scored_pool, context, absent_connectivity_keys)
                )
            results.arm_rankings.setdefault("B", {})[molecule_id] = ranking
            if arm_ranking_listener is not None:
                arm_ranking_listener(molecule_id, ranking, {"B": ranking})
            with self.run_timer.stage("shared/arm-a"):
                arm_a = self._rank_shared_pubchem_arm(evidence, shared_pool, padding, context)
            a_rankings = results.arm_rankings.setdefault("A", {})
            if arm_a:
                a_rankings[molecule_id] = arm_a
            with self.run_timer.stage("shared/fuse"):
                fused = self.rank_fusion.fuse(arm_a, ranking)
            if arm_a and arm_ranking_listener is not None:
                arm_ranking_listener(molecule_id, fused, {"A": arm_a, "B": ranking})
            ranking = fused
        if self.adduct_spectrum_vote is not None:
            with self.run_timer.stage("pool/adduct-spectrum-vote"):
                ranking = self.adduct_spectrum_vote.rank(
                    ranking, (*evidence.spectra, *extra_adduct_scans), molecule_id=molecule_id
                )
        if self.rank_fusion is None and b_provenance_listener is not None:
            b_provenance_listener(
                self._b_rank_provenance(ranking, submitted, scored_pool, context, absent_connectivity_keys)
            )
        results.rankings[molecule_id] = ranking

    def _admit_rescued_pubchem_candidates(
        self,
        *,
        evidence: MassEvidence,
        generators: "_CandidateGenerators",
        pubchem_gen: PubchemCandidateGenerator,
        written_beam_hits: WrittenBeamHits,
        limited_pool: Sequence[PooledCandidate],
    ) -> list[PooledCandidate]:
        """Rescue exact `beam ∩ PubChem` catalog keys AFTER group cuts so `kept=250` never evicts them."""
        raw_rescued = beam_pubchem_rescue(
            [entry.key for entry in written_beam_hits.unfiltered_entries],
            pubchem_gen.last_window_by_key,
        )
        if not raw_rescued:
            return []
        existing_skeys = {cand.structure_key for cand in limited_pool}
        safe_rescued: list[str] = []
        for rkey in raw_rescued:
            if rkey in existing_skeys or rkey in generators.excluded_structure_keys:
                continue
            entry = pubchem_gen.last_window_by_key.get(rkey)
            if entry is None:
                continue
            if generators.excluded_connectivity_keys:
                ck = self.connectivity_keyer.key(entry[0])
                if ck is not None and ck in generators.excluded_connectivity_keys:
                    continue
            safe_rescued.append(rkey)
        if not safe_rescued:
            return []
        rescued_cands = pubchem_gen.score_rescued_keys(evidence, safe_rescued, existing_keys=existing_skeys)
        if not rescued_cands:
            return []
        rescued_pooled = pooled_candidates(
            (),
            (),
            (),
            (),
            {PoolGroupName.PUBCHEM: rescued_cands},
            generators.deferring_groups,
        )
        rescued_pooled = writer_beam_candidates(rescued_pooled, written_beam_hits, self.connectivity_keyer)
        return self._candidate_evidence(rescued_pooled, generators, evidence)

    def _b_rank_provenance(
        self,
        ranking: Sequence[str],
        submitted: Sequence[Candidate],
        scored_pool: Sequence[PooledCandidate],
        context: StageContext,
        absent_connectivity_keys: frozenset[str],
    ) -> BRankProvenance:
        """Compute `b_rank_provenance` after refreshing `submitted` / `context.pool` for Pass-2 & Arm-D additions."""
        if len(scored_pool) == len(context.pool):
            return b_rank_provenance(ranking, submitted, context, self.connectivity_keyer)
        appended = scored_pool[len(context.pool) :]
        extra_candidates = [
            Candidate(
                structure_key=cand.structure_key,
                smiles=cand.smiles,
                score=cand.tower_score if cand.tower_score is not None else 0.0,
                mass_error_ppm=cand.mass_error_ppm,
                in_pool=True,
            )
            for cand in appended
        ]
        extra_submitted = submitted_candidates(extra_candidates, scored_pool, self.config.submitted_groups)
        prov_context = context.model_copy(
            update={
                "pool": tuple(scored_pool),
                "masked": absence_masking(scored_pool, absent_connectivity_keys, self.connectivity_keyer),
            }
        )
        return b_rank_provenance(ranking, [*submitted, *extra_submitted], prov_context, self.connectivity_keyer)

    def _wide_v5_gate_weight(self) -> float:
        """Read the active `wide-v5` `SelectorRankCorrectionStage.last_gate_weight` (pure Arm R, zero writer inputs)."""
        seen: set[int] = set()
        for attr in ("final_stages", "stages"):
            for stage in getattr(self.ranking_regime, attr, ()):
                if id(stage) in seen:
                    continue
                seen.add(id(stage))
                if isinstance(stage, SelectorRankCorrectionStage):
                    gw = getattr(stage, "last_gate_weight", None)
                    if gw is not None and math.isfinite(gw):
                        return float(gw)
        return 0.0

    def _wide_v6_stage(self) -> SelectorRankCorrectionStage | None:
        """Return the active `wide-v6` `SelectorRankCorrectionStage`, if any."""
        seen: set[int] = set()
        for attr in ("final_stages", "stages"):
            for stage in getattr(self.ranking_regime, attr, ()):
                if id(stage) in seen:
                    continue
                seen.add(id(stage))
                if isinstance(stage, SelectorRankCorrectionStage) and (
                    stage.evidence_set in WIDE_V6_SETS or stage.wide_v6_runtime is not None
                ):
                    return stage
        return None

    def _get_r_cross_only_repairer(
        self,
        cfg: Any,
        cross_ranker_spec: CrossArmDRankerSpec | None = None,
    ) -> OptionZPostBeamRepairer | None:
        if (
            not isinstance(self.fragment_scorer, ForwardMatchScorer)
            or self.structure_scorer is None
            or self.structure_judge is None
        ):
            return None
        key = (
            id(self.fragment_scorer),
            id(self.structure_scorer),
            id(self.structure_judge),
            id(self.fingerprint_separation_scorer),
            cfg,
            cross_ranker_spec,
        )
        if getattr(self, "_r_cross_only_repairer_key", None) != key or self._r_cross_only_repairer is None:
            fg_cfg = getattr(self.fragment_scorer, "config", None) or MatchConfig(
                nondirect_condition_weight=0.0, peak_weight_cap=None
            )
            cross_ranker = CrossArmDRanker(cross_ranker_spec) if cross_ranker_spec is not None else None
            self._r_cross_only_repairer = OptionZPostBeamRepairer(
                rte_scorer=self.structure_scorer,
                fg_predictor=self.fragment_scorer,
                ws_judge=self.structure_judge,
                fp_sep_scorer=self.fingerprint_separation_scorer,
                fg_config=fg_cfg,
                config=cfg,
                keyer=self.connectivity_keyer,
                fingerprinter=self.structure_fingerprinter,
                cross_ranker=cross_ranker,
            )
            self._r_cross_only_repairer_key = key
        return self._r_cross_only_repairer

    def _assemble_arm_r_top(
        self,
        *,
        arm_r_ranking: Sequence[str],
        arm_r_ordered: Sequence[Candidate],
        pool_by_smiles: Mapping[str, PooledCandidate],
        masked: Callable[[Candidate | PooledCandidate], bool],
        scored_pool: Sequence[PooledCandidate],
        cap: int,
    ) -> tuple[
        list[PooledCandidate],
        list[str],
        list[ArmCandidate],
        set[str],
        set[str],
        dict[str, PooledCandidate],
        float,
    ]:
        arm_r_pooled: list[PooledCandidate] = []
        arm_r_ckeys: list[str] = []
        arm_r_ranked: list[ArmCandidate] = []
        seen_r_ckeys: set[str] = set()
        arm_r_skeys: set[str] = set()
        arm_r_by_ckey: dict[str, PooledCandidate] = {}

        def _append_arm_r(pooled: PooledCandidate) -> None:
            if pooled.groups == frozenset({PoolGroupName.WRITTEN}):
                return
            ckey = self.connectivity_keyer.key(pooled.smiles) or pooled.structure_key
            if not ckey or ckey in seen_r_ckeys:
                return
            seen_r_ckeys.add(ckey)
            arm_r_skeys.add(pooled.structure_key)
            arm_r_by_ckey[ckey] = pooled
            arm_r_pooled.append(pooled)
            arm_r_ckeys.append(ckey)
            dec_net = _candidate_dec_net(pooled)
            arm_r_ranked.append(
                ArmCandidate(
                    key=ckey,
                    smiles=pooled.smiles,
                    arm="R",
                    score=float(cap - len(arm_r_ranked)),
                    fg2=float(pooled.fragment_explanation) if pooled.fragment_explanation is not None else math.nan,
                    rte=_candidate_rte_score(pooled),
                    dec_net=dec_net,
                    fp4_score=dec_net if math.isfinite(dec_net) else None,
                    library_score=float(pooled.library_score) if pooled.library_score is not None else math.nan,
                    source=_candidate_source_tag(pooled),
                )
            )

        for smi in arm_r_ranking:
            if len(arm_r_pooled) >= cap:
                break
            pooled = pool_by_smiles.get(smi)
            if pooled is not None and not masked(pooled):
                _append_arm_r(pooled)
        for cand in arm_r_ordered:
            if len(arm_r_pooled) >= cap:
                break
            pooled = pool_by_smiles.get(cand.smiles)
            if pooled is not None and not masked(pooled):
                _append_arm_r(pooled)

        max_lib = max(
            (
                float(c.library_score)
                for c in scored_pool
                if not masked(c) and c.library_score is not None and math.isfinite(c.library_score)
            ),
            default=0.0,
        )
        return arm_r_pooled, arm_r_ckeys, arm_r_ranked, seen_r_ckeys, arm_r_skeys, arm_r_by_ckey, max_lib

    def _select_initial_arm_d(
        self,
        *,
        evidence: MassEvidence,
        scored_pool: Sequence[PooledCandidate],
        masked: Callable[[Candidate | PooledCandidate], bool],
        dual_arm_packet: _DualArmPacket,
        seen_r_ckeys: set[str],
        arm_r_skeys: set[str],
        defer_threshold: float,
        defer_max_per_cluster: int,
        max_candidates: int,
    ) -> tuple[
        list[Any],
        list[Any],
        Any,
        set[str],
        list[PooledCandidate],
        dict[str, tuple[str, str]],
    ]:
        beam_hits = dual_arm_packet.beam_hits
        assert beam_hits is not None
        wr1_beam, fp4_beam = split_writer_member_beams(
            beam_hits.member_names, beam_hits.member_entries, beam_hits.unfiltered_entries
        )
        db_win = dual_arm_packet.db_window_structure_keys
        pc_win = dual_arm_packet.pc_window_structure_keys
        pre_stats = compute_unfiltered_beam_stats(
            wr1_beam,
            fp4_beam,
            database_window_keys=db_win,
            pubchem_window_keys=pc_win,
        )

        # Exclude ALL visible (unmasked) Arm-R connectivity keys across the full scored_pool (not only Top-K),
        # using heavy-atom signature pre-filtering so twins outside Arm-R shortlist never duplicate into Arm D.
        beam_sigs = {
            sig
            for entry in beam_hits.unfiltered_entries
            if entry.smiles and (sig := heavy_atom_signature(entry.smiles)) is not None
        }
        full_arm_r_ckeys: set[str] = set(seen_r_ckeys)
        if beam_sigs:
            for cand in scored_pool:
                if cand.structure_key in arm_r_skeys or masked(cand):
                    continue
                sig = heavy_atom_signature(cand.smiles)
                if sig is not None and sig in beam_sigs:
                    ckey = self.connectivity_keyer.key(cand.smiles) or cand.structure_key
                    if ckey:
                        full_arm_r_ckeys.add(ckey)

        cat_skeys = db_win | pc_win | arm_r_skeys
        zipf_sorted_entries = sorted(
            beam_hits.unfiltered_entries,
            key=lambda e: (-pre_stats.zipf_weights.get(e.key, 0.0), e.rank if e.rank is not None else 10**9, e.key),
        )
        raw_novel_pooled: list[PooledCandidate] = []
        raw_novel_meta: dict[str, tuple[str, str]] = {}
        seen_d_ckeys: set[str] = set()
        for entry in zipf_sorted_entries:
            if not entry.key or not entry.smiles or entry.key in cat_skeys:
                continue
            mass = exact_mass(entry.smiles)
            if mass is None:
                continue
            errors = mass_errors_ppm(evidence, mass)
            if float(np.median(np.abs(errors))) > dual_arm_packet.written_mass_tolerance_ppm:
                continue
            ckey = self.connectivity_keyer.key(entry.smiles) or entry.key
            if not ckey or ckey in full_arm_r_ckeys or ckey in seen_d_ckeys:
                continue
            seen_d_ckeys.add(ckey)
            raw_novel_meta[entry.smiles] = (ckey, entry.key)
            raw_novel_pooled.append(
                PooledCandidate(
                    structure_key=entry.key,
                    smiles=entry.smiles,
                    mass_error_ppm=float(np.median(errors)),
                    groups=frozenset({PoolGroupName.WRITTEN}),
                )
            )

        admitted_d, _ = self.candidate_rule_set.kept(raw_novel_pooled, evidence)
        if len(admitted_d) > 1:
            admitted_d = non_destructive_cluster_defer(
                admitted_d,
                threshold=defer_threshold,
                max_per_cluster=defer_max_per_cluster,
                limit=max_candidates,
            )
        selected_d = admitted_d[:max_candidates]
        return wr1_beam, fp4_beam, pre_stats, full_arm_r_ckeys, selected_d, raw_novel_meta

    def _score_arm_d_auditors(
        self,
        *,
        evidence: MassEvidence,
        selected_d: Sequence[PooledCandidate],
        seed_smiles: Sequence[str],
        pool_by_smiles: Mapping[str, PooledCandidate],
        beam_hits: WrittenBeamHits,
        analog_generator: AnalogCandidateGenerator | None,
        capture_d_landed: bool,
        collect_multi_scan: bool,
    ) -> dict[str, Any]:
        d_smiles = [c.smiles for c in selected_d]
        n_d = len(selected_d)
        rte_vals = [math.nan] * n_d
        if n_d and self.structure_scorer is not None:
            raw_rte = np.asarray(self.structure_scorer.scores(evidence.spectra, d_smiles), dtype=np.float64)
            rte_vals = [float(v) if math.isfinite(v) else math.nan for v in raw_rte.tolist()]

        fg2_vals = [math.nan] * n_d
        fg_pred_prec = np.full(n_d, np.nan, dtype=np.float64)
        fg_excl_net = np.full(n_d, np.nan, dtype=np.float64)
        d_landed_rows: tuple[LandedSpectrum, ...] = ()
        d_ens_res = None
        if n_d and self.fragment_scorer is not None:
            if (capture_d_landed or collect_multi_scan) and isinstance(self.fragment_scorer, ForwardMatchScorer):
                if (
                    collect_multi_scan
                    and isinstance(self.fragment_scorer.predictor, MeanSpectrumPredictor)
                    and self.fragment_scorer.fallback_predictor is None
                ):
                    d_ens_res = ensemble_explained_by_peak(
                        self.fragment_scorer.predictor, self.fragment_scorer.config, evidence.spectra, d_smiles
                    )
                    raw_fg, d_evidence = d_ens_res.scores, d_ens_res.evidence
                else:
                    raw_fg, d_evidence = self.fragment_scorer.explained_by_peak(evidence.spectra, d_smiles)
                if capture_d_landed and d_evidence is not None:
                    d_landed_rows = tuple(landed_spectra(evidence.molecule_id, d_evidence))
                if collect_multi_scan and raw_fg is not None and d_evidence is not None:
                    fg_pred_prec, fg_excl_net = peak_evidence_prec_excl_net(
                        np.asarray(raw_fg, dtype=np.float64), d_evidence
                    )
            else:
                raw_fg = self.fragment_scorer.explained(evidence.spectra, d_smiles)
            if raw_fg is not None:
                fg2_vals = [float(v) if math.isfinite(v) else math.nan for v in np.asarray(raw_fg, dtype=np.float64)]

        analog_vals: list[float | None] = [None] * n_d
        if n_d and analog_generator is not None:
            raw_analog = analog_generator.evidence_for(evidence, d_smiles)
            analog_vals = [float(val) or None for val in raw_analog]

        scored_d_pooled = [
            cand.model_copy(
                update={
                    "analog_score": analog_vals[i],
                    "tower_score": rte_vals[i] if math.isfinite(rte_vals[i]) else None,
                    "fragment_explanation": fg2_vals[i] if math.isfinite(fg2_vals[i]) else None,
                }
            )
            for i, cand in enumerate(selected_d)
        ]
        if scored_d_pooled and self.fingerprint_separation_scorer is not None:
            scored_d_pooled = self._with_fingerprint_separation(evidence, scored_d_pooled)
        if scored_d_pooled:
            scored_d_pooled = writer_beam_candidates(scored_d_pooled, beam_hits, self.connectivity_keyer)

        seed_fp4_by_smiles: dict[str, float] = {}
        unjudged_seeds: list[str] = []
        for s_smi in seed_smiles:
            existing = pool_by_smiles.get(s_smi)
            if existing is not None:
                existing_net = _candidate_dec_net(existing)
                if math.isfinite(existing_net):
                    seed_fp4_by_smiles[s_smi] = existing_net
                    continue
            if s_smi not in unjudged_seeds:
                unjudged_seeds.append(s_smi)

        d_dec_net = [math.nan] * n_d
        d_given_spec: list[float | None] = [None] * n_d
        d_given_form: list[float | None] = [None] * n_d
        judge_spec_scores: np.ndarray | None = None
        judge_formula_scores: np.ndarray | None = None
        judge_n_tokens: np.ndarray | None = None
        judge_batch = [*d_smiles, *unjudged_seeds]
        if judge_batch and self.structure_judge is not None:
            if collect_multi_scan and hasattr(self.structure_judge, "spectrum_log_probabilities"):
                sp_all, gf_all, nt_all = extract_judge_multi_scan_inputs(
                    self.structure_judge, evidence.spectra, judge_batch
                )
                if sp_all is not None and gf_all is not None:
                    for i in range(n_d):
                        col = sp_all[:, i]
                        fin = col[np.isfinite(col)]
                        gs = float(fin.mean()) if len(fin) else None
                        gf = float(gf_all[i]) if math.isfinite(float(gf_all[i])) else None
                        d_given_spec[i] = gs
                        d_given_form[i] = gf
                        if gs is not None and gf is not None:
                            d_dec_net[i] = float(gs - gf)
                    for offset, s_smi in enumerate(unjudged_seeds):
                        idx = n_d + offset
                        col = sp_all[:, idx]
                        fin = col[np.isfinite(col)]
                        gs = float(fin.mean()) if len(fin) else None
                        gf = float(gf_all[idx]) if math.isfinite(float(gf_all[idx])) else None
                        if gs is not None and gf is not None:
                            seed_fp4_by_smiles[s_smi] = float(gs - gf)
                    judge_spec_scores = sp_all[:, :n_d]
                    judge_formula_scores = gf_all[:n_d]
                    if nt_all is not None:
                        judge_n_tokens = nt_all[:n_d]
                else:
                    lp = self.structure_judge.log_probabilities(evidence.spectra, judge_batch)
                    for i in range(n_d):
                        gs = lp.given_spectra[i]
                        gf = lp.given_formula[i]
                        d_given_spec[i] = gs
                        d_given_form[i] = gf
                        if gs is not None and gf is not None and math.isfinite(gs) and math.isfinite(gf):
                            d_dec_net[i] = float(gs - gf)
                    for offset, s_smi in enumerate(unjudged_seeds):
                        idx = n_d + offset
                        gs = lp.given_spectra[idx]
                        gf = lp.given_formula[idx]
                        if gs is not None and gf is not None and math.isfinite(gs) and math.isfinite(gf):
                            seed_fp4_by_smiles[s_smi] = float(gs - gf)
            else:
                lp = self.structure_judge.log_probabilities(evidence.spectra, judge_batch)
                for i in range(n_d):
                    gs = lp.given_spectra[i]
                    gf = lp.given_formula[i]
                    d_given_spec[i] = gs
                    d_given_form[i] = gf
                    if gs is not None and gf is not None and math.isfinite(gs) and math.isfinite(gf):
                        d_dec_net[i] = float(gs - gf)
                for offset, s_smi in enumerate(unjudged_seeds):
                    idx = n_d + offset
                    gs = lp.given_spectra[idx]
                    gf = lp.given_formula[idx]
                    if gs is not None and gf is not None and math.isfinite(gs) and math.isfinite(gf):
                        seed_fp4_by_smiles[s_smi] = float(gs - gf)

        scored_d_pooled = [
            cand.model_copy(
                update={
                    "decoder_score": d_given_spec[i],
                    "decoder_formula_score": d_given_form[i],
                }
            )
            for i, cand in enumerate(scored_d_pooled)
        ]
        return {
            "d_smiles": d_smiles,
            "scored_d_pooled": scored_d_pooled,
            "seed_fp4_by_smiles": seed_fp4_by_smiles,
            "rte_vals": rte_vals,
            "fg2_vals": fg2_vals,
            "fg_pred_prec": fg_pred_prec,
            "fg_excl_net": fg_excl_net,
            "d_dec_net": d_dec_net,
            "d_given_spec": d_given_spec,
            "d_given_form": d_given_form,
            "judge_spec_scores": judge_spec_scores,
            "judge_formula_scores": judge_formula_scores,
            "judge_n_tokens": judge_n_tokens,
            "d_landed_rows": d_landed_rows,
            "d_ens_res": d_ens_res,
        }

    def _build_cbw_and_corroboration_builder(
        self,
        *,
        scored_pool: Sequence[PooledCandidate],
        masked: Callable[[Candidate | PooledCandidate], bool],
        dual_arm_packet: _DualArmPacket,
        wr1_beam: Sequence[Any],
        fp4_beam: Sequence[Any],
        arm_r_by_ckey: Mapping[str, PooledCandidate],
        arm_d_pooled: Sequence[PooledCandidate],
        raw_novel_meta: Mapping[str, tuple[str, str]],
        seed_smiles: Sequence[str],
        seed_fp4_by_smiles: Mapping[str, float],
    ) -> tuple[list[CbwSeed], Callable[[CandidateSpectralScores | None], UnfilteredBeamStats]]:
        beam_hits = dual_arm_packet.beam_hits
        assert beam_hits is not None
        db_win = dual_arm_packet.db_window_structure_keys
        pc_win = dual_arm_packet.pc_window_structure_keys

        candidate_scores: dict[str, CandidateSpectralScores] = {}
        for c in scored_pool:
            if masked(c):
                continue
            candidate_scores[c.structure_key] = CandidateSpectralScores(
                fg2=float(c.fragment_explanation) if c.fragment_explanation is not None else math.nan,
                rte=_candidate_rte_score(c),
                dec_net=_candidate_dec_net(c),
            )
        extra_db_skeys: set[str] = set()
        extra_pc_skeys: set[str] = set()
        arm_r_sigs = {sig for cand in arm_r_by_ckey.values() if (sig := heavy_atom_signature(cand.smiles)) is not None}
        if arm_r_by_ckey:
            for entry in beam_hits.unfiltered_entries:
                if entry.key in candidate_scores or not entry.smiles:
                    continue
                if len(arm_r_sigs) == len(arm_r_by_ckey):
                    esig = heavy_atom_signature(entry.smiles)
                    if esig is None or esig not in arm_r_sigs:
                        continue
                ckey = self.connectivity_keyer.key(entry.smiles)
                if ckey is not None and ckey in arm_r_by_ckey:
                    matched_r = arm_r_by_ckey[ckey]
                    candidate_scores[entry.key] = CandidateSpectralScores(
                        fg2=float(matched_r.fragment_explanation)
                        if matched_r.fragment_explanation is not None
                        else math.nan,
                        rte=_candidate_rte_score(matched_r),
                        dec_net=_candidate_dec_net(matched_r),
                    )
                    if not matched_r.groups:
                        extra_db_skeys.add(entry.key)
                    elif PoolGroupName.PUBCHEM in matched_r.groups:
                        extra_pc_skeys.add(entry.key)

        for cand in arm_d_pooled:
            meta = raw_novel_meta.get(cand.smiles)
            skey = meta[1] if meta is not None else cand.structure_key
            candidate_scores.setdefault(
                skey,
                CandidateSpectralScores(
                    fg2=float(cand.fragment_explanation) if cand.fragment_explanation is not None else math.nan,
                    rte=_candidate_rte_score(cand),
                    dec_net=_candidate_dec_net(cand),
                ),
            )

        db_keys = db_win | extra_db_skeys
        pc_keys = pc_win | extra_pc_skeys

        def _build_beam_stats(d_star_scores: CandidateSpectralScores | None) -> UnfilteredBeamStats:
            return compute_unfiltered_beam_stats(
                wr1_beam,
                fp4_beam,
                database_window_keys=db_keys,
                pubchem_window_keys=pc_keys,
                candidate_scores=candidate_scores,
                d_star_scores=d_star_scores,
            )

        cbw_seeds: list[CbwSeed] = []
        for s_smi in seed_smiles:
            s_fp4 = seed_fp4_by_smiles.get(s_smi, math.nan)
            if math.isfinite(s_fp4):
                s_ckey = self.connectivity_keyer.key(s_smi) or structure_key_of(s_smi) or s_smi
                cbw_seeds.append(CbwSeed(key=s_ckey, smiles=s_smi, fp4_score=s_fp4))

        return cbw_seeds, _build_beam_stats

    def _finalize_dual_arm_outcome(
        self,
        *,
        tier: int,
        verdict: Any,
        arm_d_in_top5: int,
        arm_d_in_top25: int,
        final_ranking: list[str],
        padding_tail: Sequence[str],
        arm_d_pooled_by_smiles: Mapping[str, PooledCandidate],
        arm_d_order_smiles: Sequence[str],
        beam_stats: UnfilteredBeamStats,
        n_raw_beam: int,
        pc_tan: float,
        d_landed_smiles: Sequence[str],
        d_landed_rows: tuple[LandedSpectrum, ...],
        trace_all_arm_d: bool,
    ) -> _DualArmOutcome:
        self.dual_arm_counts[f"tier_{tier}"] += 1
        self.dual_arm_counts["falsification_passed"] += int(verdict.passed)
        self.dual_arm_counts["cbw_echo_blocked"] += int(verdict.is_cbw_echo)
        self.dual_arm_counts["arm_d_seats_top5"] += arm_d_in_top5
        self.dual_arm_counts["arm_d_seats_top25"] += arm_d_in_top25

        if len(final_ranking) < TOP_K and padding_tail:
            seen_final_cks = {ck for s in final_ranking if (ck := self.connectivity_keyer.key(s))}
            for pad_smi in padding_tail:
                if len(final_ranking) >= TOP_K:
                    break
                pad_ck = self.connectivity_keyer.key(pad_smi)
                if pad_ck and pad_ck not in seen_final_cks:
                    seen_final_cks.add(pad_ck)
                    final_ranking.append(pad_smi)
        persisted_arm_d = (
            [arm_d_pooled_by_smiles[smi] for smi in arm_d_order_smiles if smi in arm_d_pooled_by_smiles]
            if trace_all_arm_d
            else [arm_d_pooled_by_smiles[smi] for smi in final_ranking if smi in arm_d_pooled_by_smiles]
        )
        return _DualArmOutcome(
            ranking=final_ranking,
            arm_d_pooled=persisted_arm_d,
            beam_stats=beam_stats,
            n_raw_beam=n_raw_beam,
            pc_rte_fg_tan=float(pc_tan) if math.isfinite(pc_tan) else None,
            d_landed_smiles=tuple(d_landed_smiles),
            d_landed_rows=d_landed_rows,
        )

    def _apply_dual_arm_stage_a(
        self,
        *,
        evidence: MassEvidence,
        arm_r_ranking: list[str],
        arm_r_ordered: Sequence[Candidate],
        arm_r_selector_ordered: Sequence[Candidate | PooledCandidate] = (),
        scored_pool: Sequence[PooledCandidate],
        masked: Callable[[Candidate | PooledCandidate], bool],
        dual_arm_packet: _DualArmPacket,
        config: DualArmStageAConfig,
        analog_generator: AnalogCandidateGenerator | None = None,
        trace_all_arm_d: bool = False,
        capture_d_landed: bool = False,
    ) -> _DualArmOutcome:
        """Fuse pure Arm R (Top-50 catalog/edit) with scored novel Arm D (Top-30 written) under the 3-Tier Shield."""
        beam_hits = dual_arm_packet.beam_hits
        if not evidence.spectra or beam_hits is None or not beam_hits.unfiltered_entries:
            return _DualArmOutcome(ranking=arm_r_ranking, arm_d_pooled=[], beam_stats=None)

        pool_by_smiles = {cand.smiles: cand for cand in scored_pool}
        padding_tail = [smi for smi in arm_r_ranking if smi not in pool_by_smiles]

        _, _, arm_r_ranked, seen_r_ckeys, arm_r_skeys, arm_r_by_ckey, max_lib = self._assemble_arm_r_top(
            arm_r_ranking=arm_r_ranking,
            arm_r_ordered=arm_r_ordered,
            pool_by_smiles=pool_by_smiles,
            masked=masked,
            scored_pool=scored_pool,
            cap=50,
        )
        g_v5 = self._wide_v5_gate_weight()

        wr1_beam, fp4_beam, pre_stats, _, selected_d, raw_novel_meta = self._select_initial_arm_d(
            evidence=evidence,
            scored_pool=scored_pool,
            masked=masked,
            dual_arm_packet=dual_arm_packet,
            seen_r_ckeys=seen_r_ckeys,
            arm_r_skeys=arm_r_skeys,
            defer_threshold=config.defer_threshold,
            defer_max_per_cluster=config.defer_max_per_cluster,
            max_candidates=config.arm_d_max_candidates,
        )
        seed_smiles = list(dual_arm_packet.cbw_override.smiles) if dual_arm_packet.cbw_override is not None else []
        aud_res = self._score_arm_d_auditors(
            evidence=evidence,
            selected_d=selected_d,
            seed_smiles=seed_smiles,
            pool_by_smiles=pool_by_smiles,
            beam_hits=beam_hits,
            analog_generator=analog_generator,
            capture_d_landed=capture_d_landed,
            collect_multi_scan=False,
        )
        scored_d_pooled: list[PooledCandidate] = aud_res["scored_d_pooled"]
        seed_fp4_by_smiles: dict[str, float] = aud_res["seed_fp4_by_smiles"]
        rte_vals: list[float] = aud_res["rte_vals"]
        fg2_vals: list[float] = aud_res["fg2_vals"]
        d_dec_net: list[float] = aud_res["d_dec_net"]

        arm_d_raw: list[ArmCandidate] = []
        for i, cand in enumerate(scored_d_pooled):
            ckey, skey = raw_novel_meta[cand.smiles]
            dec_net = d_dec_net[i]
            arm_d_raw.append(
                ArmCandidate(
                    key=ckey,
                    smiles=cand.smiles,
                    arm="D",
                    score=float(pre_stats.zipf_weights.get(skey, 0.0)),
                    fg2=fg2_vals[i],
                    rte=rte_vals[i],
                    dec_net=dec_net,
                    fp4_score=dec_net if math.isfinite(dec_net) else None,
                    in_wr1=skey in pre_stats.wr1_keys,
                    in_fp4=skey in pre_stats.fp4_keys,
                    member_share=float(pre_stats.member_share.get(skey, 0.0)),
                    zipf_weight=float(pre_stats.zipf_weights.get(skey, 0.0)),
                    source="written",
                )
            )
        arm_d_by_ckey = {item.key: item for item in arm_d_raw}
        arm_d_ranked = rank_arm_d_candidates(
            arm_d_raw,
            exclude_keys=seen_r_ckeys,
            top_n=config.arm_d_max_candidates,
            defer_threshold=config.defer_threshold,
            defer_max_per_cluster=config.defer_max_per_cluster,
        )
        d_star = arm_d_ranked[0] if arm_d_ranked else None

        cbw_seeds, build_beam_stats = self._build_cbw_and_corroboration_builder(
            scored_pool=scored_pool,
            masked=masked,
            dual_arm_packet=dual_arm_packet,
            wr1_beam=wr1_beam,
            fp4_beam=fp4_beam,
            arm_r_by_ckey=arm_r_by_ckey,
            arm_d_pooled=scored_d_pooled,
            raw_novel_meta=raw_novel_meta,
            seed_smiles=seed_smiles,
            seed_fp4_by_smiles=seed_fp4_by_smiles,
        )
        d_star_scores = (
            CandidateSpectralScores(fg2=d_star.fg2, rte=d_star.rte, dec_net=d_star.dec_net)
            if d_star is not None
            else None
        )
        beam_stats = build_beam_stats(d_star_scores)

        gate = StrictOrthogonalFalsificationGate.from_config(config)
        arm_d_rank_by_smiles = {item.smiles: idx + 1 for idx, item in enumerate(arm_d_ranked)}
        stamped_arm_d: list[PooledCandidate] = []
        for cand in scored_d_pooled:
            ckey, skey = raw_novel_meta[cand.smiles]
            item = arm_d_by_ckey[ckey]
            stamped_arm_d.append(
                cand.model_copy(
                    update={
                        "writer_zipf_weight": float(pre_stats.zipf_weights.get(skey, 0.0)),
                        "in_wr1": bool(item.in_wr1),
                        "in_fp4": bool(item.in_fp4),
                        "arm_d_rank": arm_d_rank_by_smiles.get(cand.smiles),
                        "cbw_max_tan": max_cbw_tanimoto(cand.smiles, cbw_seeds),
                        "is_cbw_echo": is_cbw_echo_knockoff(item, cbw_seeds, tanimoto_threshold=gate.cbw_echo_tanimoto),
                    }
                )
            )
        arm_d_pooled_by_smiles = {cand.smiles: cand for cand in stamped_arm_d}

        verdict = gate.evaluate_falsification(d_star, arm_r_ranked, max_lib, cbw_seeds=cbw_seeds)
        pc_tan = compute_pc_rte_fg_tan(arm_r_ranked)
        query_signals = StageAQuerySignals(
            g_v5=g_v5,
            max_lib=max_lib,
            rho_novel_cat=beam_stats.rho_novel_cat,
            top1_in_cat=beam_stats.top1_in_cat,
            pc_rte_fg_tan=pc_tan,
            falsification_verdict=verdict,
        )
        fuser = StageADualArmFuser.from_config(config)
        fused = fuser.fuse(arm_r_ranked, arm_d_ranked, query_signals)

        return self._finalize_dual_arm_outcome(
            tier=fused.tier,
            verdict=verdict,
            arm_d_in_top5=fused.arm_d_in_top5,
            arm_d_in_top25=fused.arm_d_in_top25,
            final_ranking=fused.smiles_ranking,
            padding_tail=padding_tail,
            arm_d_pooled_by_smiles=arm_d_pooled_by_smiles,
            arm_d_order_smiles=[item.smiles for item in arm_d_ranked],
            beam_stats=beam_stats,
            n_raw_beam=len(beam_hits.unfiltered_entries),
            pc_tan=pc_tan,
            d_landed_smiles=aud_res["d_smiles"],
            d_landed_rows=aud_res["d_landed_rows"],
            trace_all_arm_d=trace_all_arm_d,
        )

    def _score_extra_arbitrator_judges(
        self,
        spectra: Sequence[Spectrum],
        arb_res: WideV6ArbitratorResult,
    ) -> dict[str, dict[str, tuple[float, float]]]:
        """Score all unique shortlisted Arm-R + Arm-D union candidates with each configured extra echo-free judge,
        returning `alias -> {smiles: (dec_spectra, dec_net)}` matching `DecoderStructureJudge` / `astra_judge_heads`."""
        shortlist_smiles = list(
            dict.fromkeys([c.smiles for c in arb_res.union.arm_r] + [c.smiles for c in arb_res.union.arm_d])
        )
        out: dict[str, dict[str, tuple[float, float]]] = {}
        if not shortlist_smiles or not spectra:
            return {alias: {} for alias in self.extra_arbitrator_judges}
        for alias, judge in self.extra_arbitrator_judges.items():
            with self.run_timer.stage(f"dual-arm/extra-judge/{alias}"):
                lp = judge.log_probabilities(spectra, shortlist_smiles)
            scores: dict[str, tuple[float, float]] = {}
            for smi, sp, gf in zip(shortlist_smiles, lp.given_spectra, lp.given_formula, strict=True):
                if sp is not None and gf is not None and math.isfinite(sp) and math.isfinite(gf):
                    scores[smi] = (float(sp), float(sp - gf))
            out[alias] = scores
        return out

    def _apply_dual_arm_arbitrator(
        self,
        *,
        evidence: MassEvidence,
        arm_r_ranking: list[str],
        arm_r_ordered: Sequence[Candidate],
        arm_r_selector_ordered: Sequence[Candidate | PooledCandidate] = (),
        scored_pool: Sequence[PooledCandidate],
        masked: Callable[[Candidate | PooledCandidate], bool],
        context: StageContext,
        dual_arm_packet: _DualArmPacket,
        config: DualArmArbitratorConfig,
        analog_generator: AnalogCandidateGenerator | None = None,
        trace_all_arm_d: bool = False,
        capture_d_landed: bool = False,
    ) -> _DualArmOutcome:
        """Fuse pure Arm R (`Top-40`) with `R_cross_only` Arm D (`Top-30`) via calibrated `wide-v6` Arbitrator."""
        beam_hits = dual_arm_packet.beam_hits
        stage = self._wide_v6_stage()
        if (
            stage is None
            or stage.wide_v6_runtime is None
            or not evidence.spectra
            or beam_hits is None
            or not beam_hits.unfiltered_entries
        ):
            return _DualArmOutcome(ranking=arm_r_ranking, arm_d_pooled=[], beam_stats=None)

        runtime = stage.wide_v6_runtime
        pool_by_smiles = {cand.smiles: cand for cand in scored_pool}
        padding_tail = [smi for smi in arm_r_ranking if smi not in pool_by_smiles]

        arm_r_pooled, arm_r_ckeys, arm_r_ranked, seen_r_ckeys, arm_r_skeys, arm_r_by_ckey, max_lib = (
            self._assemble_arm_r_top(
                arm_r_ranking=arm_r_ranking,
                arm_r_ordered=arm_r_ordered,
                pool_by_smiles=pool_by_smiles,
                masked=masked,
                scored_pool=scored_pool,
                cap=config.arm_r_cap,
            )
        )

        # Build clean current-pass `PoolSelector_R` order (uncapped for `selector_smiles` and vote
        # `restore_selector_positions`; capped to `arm_r_cap` below when constructing crossover `pool15`).
        ckey_by_smiles: dict[str, str] = {cand.smiles: ck for cand, ck in zip(arm_r_pooled, arm_r_ckeys, strict=True)}
        clean_selector_ordered: list[PooledCandidate] = []
        if arm_r_selector_ordered:
            seen_sel_r_cks: set[str] = set()
            for sel_cand in arm_r_selector_ordered:
                pooled_c = pool_by_smiles.get(sel_cand.smiles)
                if pooled_c is None or masked(pooled_c) or pooled_c.groups == frozenset({PoolGroupName.WRITTEN}):
                    continue
                ck = ckey_by_smiles.get(pooled_c.smiles) or self.connectivity_keyer.key(pooled_c.smiles)
                if not ck:
                    ck = pooled_c.structure_key
                if ck in seen_sel_r_cks:
                    continue
                seen_sel_r_cks.add(ck)
                clean_selector_ordered.append(pooled_c)

        # Reuse precomputed Arm-R scores from `SelectorRankCorrectionStage` (`PoolSelector_R`-order parity),
        # rescoring only if missing or if rejected Pass-2 generated candidates polluted the cached shortlist.
        ordered_r: list[PooledCandidate]
        s_c1_arr: np.ndarray
        s_r_arr: np.ndarray
        g_v5: float
        cache_hit = (
            stage.last_arm_r_molecule_id == evidence.molecule_id
            and all(
                (ck, cand.smiles) in stage.last_arm_r_scores for cand, ck in zip(arm_r_pooled, arm_r_ckeys, strict=True)
            )
            and all(smi in pool_by_smiles for _, smi in stage.last_arm_r_scores)
        )
        vote_signals = {}
        neon_r_signals = {}
        if cache_hit and arm_r_pooled:
            if config.astra_batch == 4:
                vote_signals = stage.last_vote_signals
            elif config.astra_batch in (5, 6):
                neon_r_signals = stage.last_neon_r_signals
            ordered_r = arm_r_pooled
            pairs = [
                stage.last_arm_r_scores[(ck, cand.smiles)] for cand, ck in zip(ordered_r, arm_r_ckeys, strict=True)
            ]
            s_c1_arr = np.asarray([p[0] for p in pairs], dtype=np.float64)
            s_r_arr = np.asarray([p[1] for p in pairs], dtype=np.float64)
            g_v5 = float(stage.last_arm_r_g_v5)
        elif arm_r_pooled:
            v5_inputs = stage.wide_v5_inputs(arm_r_pooled, context)
            scored_r = runtime.score_arm_r(arm_r_pooled, v5_inputs, connectivity_key_of=ckey_by_smiles)
            # Preserve Pass-2 seat-pinning order (`arm_r_pooled`) rather than re-sorting edits above pinned seats.
            score_by_pair = {
                (ckey_by_smiles.get(cand.smiles) or cand.structure_key, cand.smiles): (float(sc1), float(sr))
                for cand, sc1, sr in zip(
                    scored_r["clean_r"], scored_r["s_c1_clean"], scored_r["s_r_clean"], strict=True
                )
            }
            kept_r = [
                (cand, score_by_pair[(ck, cand.smiles)])
                for cand, ck in zip(arm_r_pooled, arm_r_ckeys, strict=True)
                if (ck, cand.smiles) in score_by_pair
            ]
            ordered_r = [cand for cand, _ in kept_r]
            s_c1_arr = np.asarray([pair[0] for _, pair in kept_r], dtype=np.float64)
            s_r_arr = np.asarray([pair[1] for _, pair in kept_r], dtype=np.float64)
            g_v5 = float(scored_r["g_v5"])
            if config.astra_batch == 4:
                # Recover exact uncapped `PoolSelector_R` positions regardless of `enable_r_cross_only`.
                vote_signals = restore_selector_positions(scored_r["vote_signals"], clean_selector_ordered)
            elif config.astra_batch in (5, 6):
                neon_r_signals = restore_neon_selector_positions(scored_r["neon_r_signals"], clean_selector_ordered)
        else:
            ordered_r = []
            s_c1_arr = np.empty(0, dtype=np.float64)
            s_r_arr = np.empty(0, dtype=np.float64)
            g_v5 = 0.0

        wr1_beam, fp4_beam, pre_stats, full_arm_r_ckeys, selected_d, raw_novel_meta = self._select_initial_arm_d(
            evidence=evidence,
            scored_pool=scored_pool,
            masked=masked,
            dual_arm_packet=dual_arm_packet,
            seen_r_ckeys=seen_r_ckeys,
            arm_r_skeys=arm_r_skeys,
            defer_threshold=config.defer_threshold,
            defer_max_per_cluster=config.defer_max_per_cluster,
            max_candidates=config.arm_d_cap,
        )
        seed_smiles = list(dual_arm_packet.cbw_override.smiles) if dual_arm_packet.cbw_override is not None else []
        aud_res = self._score_arm_d_auditors(
            evidence=evidence,
            selected_d=selected_d,
            seed_smiles=seed_smiles,
            pool_by_smiles=pool_by_smiles,
            beam_hits=beam_hits,
            analog_generator=analog_generator,
            capture_d_landed=capture_d_landed,
            collect_multi_scan=True,
        )
        scored_d_pooled: list[PooledCandidate] = aud_res["scored_d_pooled"]
        seed_fp4_by_smiles: dict[str, float] = aud_res["seed_fp4_by_smiles"]
        d_landed_smiles: list[str] = list(aud_res["d_smiles"])
        d_landed_rows: tuple[LandedSpectrum, ...] = aud_res["d_landed_rows"]

        for cand, ck in ((cand, raw_novel_meta[cand.smiles][0]) for cand in scored_d_pooled):
            ckey_by_smiles[cand.smiles] = ck

        n_base = len(scored_d_pooled)
        base_is_crossover = [False] * n_base
        base_pure_untouched = np.full(n_base, np.nan, dtype=np.float64)
        base_fg_pred_prec = np.asarray(aud_res["fg_pred_prec"], dtype=np.float64)
        base_fg_excl_net = np.asarray(aud_res["fg_excl_net"], dtype=np.float64)
        judge_spec_scores: np.ndarray | None = aud_res["judge_spec_scores"]
        judge_formula_scores: np.ndarray | None = aud_res["judge_formula_scores"]
        judge_n_tokens: np.ndarray | None = aud_res["judge_n_tokens"]

        merged_d: list[PooledCandidate] = list(scored_d_pooled)
        is_crossover_flags: list[bool] = list(base_is_crossover)
        pure_untouched_arr: np.ndarray = base_pure_untouched
        cross_s2_arr: np.ndarray | None = None
        cross_frag_bal_arr: np.ndarray | None = None
        pool15_smiles_for_d: tuple[str, ...] = tuple(c.smiles for c in clean_selector_ordered[:15])
        fg_pred_prec_arr: np.ndarray = base_fg_pred_prec
        fg_excl_net_arr: np.ndarray = base_fg_excl_net
        member_scores = {}
        fg_idf_cosine_arr: np.ndarray | None = None
        fg_min_scan_arr: np.ndarray | None = None
        if config.astra_batch in (5, 6) and n_base > 0 and aud_res["d_ens_res"] is not None:
            if config.align_writer_signals:
                members = aud_res["d_ens_res"].member_scores
                if len(members) >= 2 and members[0] is not None and members[1] is not None:
                    member_scores = {
                        c.smiles: (float(a), float(b))
                        for c, a, b in zip(scored_d_pooled, members[0], members[1], strict=True)
                    }
            pk_base = _peak_metrics_vs_base(
                aud_res["d_ens_res"].evidence,
                np.asarray(aud_res["fg2_vals"], dtype=np.float64),
                np.ones(n_base, dtype=bool),
            )
            fg_idf_cosine_arr = pk_base["fg_idf_cosine"]
            fg_min_scan_arr = pk_base["fg_min_scan"]

        # Optional Phase-3 R_cross_only (beam10 x pool15 crossover) + opt-in non-library pure-writer

        reloc_max_lib_gate = (
            DEFAULT_WRITER_RELOCATIONS_MAX_LIB
            if config.writer_relocations_max_lib is None
            else float(config.writer_relocations_max_lib)
        )
        want_writer_relocs = config.writer_relocations_top_k is not None and max_lib < reloc_max_lib_gate
        repair_cfg = (
            config.r_cross_only_config
            if config.enable_r_cross_only
            else config.r_cross_only_config.model_copy(update={"enable_crossover": False})
        )
        repairer = (
            self._get_r_cross_only_repairer(repair_cfg, runtime.spec.cross_ranker)
            if (config.enable_r_cross_only or want_writer_relocs)
            else None
        )
        if (config.enable_r_cross_only or want_writer_relocs) and scored_d_pooled and repairer is not None:
            precomputed_base: dict[str, Stage2BaseScores] = {}
            for i, cand in enumerate(scored_d_pooled):
                fg_v = aud_res["fg2_vals"][i]
                prec_v = (
                    float(base_fg_pred_prec[i])
                    if i < len(base_fg_pred_prec) and math.isfinite(base_fg_pred_prec[i])
                    else None
                )
                excl_v = (
                    float(base_fg_excl_net[i])
                    if i < len(base_fg_excl_net) and math.isfinite(base_fg_excl_net[i])
                    else None
                )
                rte_v = aud_res["rte_vals"][i]
                precomputed_base[cand.smiles] = Stage2BaseScores(
                    fg_score=float(fg_v) if math.isfinite(fg_v) else None,
                    fg_pred_prec=prec_v,
                    fg_excl_net=excl_v,
                    dec_spectra=aud_res["d_given_spec"][i],
                    dec_formula=aud_res["d_given_form"][i],
                    rte_score=float(rte_v) if math.isfinite(rte_v) else None,
                    fp_sep_score=cand.fingerprint_separation_score,
                )

            # The third writer joins FP4 only on non-direct queries. Its rank-one
            # entry should not follow the entire FP4 beam in formula provenance.
            paired_fp4 = (
                sorted(fp4_beam, key=beam_order)
                if config.align_writer_signals and len(beam_hits.member_entries) > 2
                else fp4_beam
            )
            beam_prov = build_beam_provenance(
                wr1_beam,
                paired_fp4,
                pre_stats,
                beam_hits.unfiltered_entries,
                base_arm_d_ordered=scored_d_pooled,
                connectivity_key_of=lambda entry: ckey_by_smiles.get(entry.smiles)
                or self.connectivity_keyer.key(entry.smiles)
                or getattr(entry, "key", None)
                or getattr(entry, "structure_key", ""),
            )
            # Match training (`step3:512`): `pool15` follows pre-correction `PoolSelector_R` order when available.
            arm_r_pool_for_cross = (
                clean_selector_ordered[: config.arm_r_cap] if clean_selector_ordered else arm_r_pooled
            )

            # Filter Stage-1 crossovers & writer relocations by mass tol & rules BEFORE Stage-2 audit (`step3` parity).
            cross_mass_errors: dict[str, float] = {}

            def _filter_mass_and_rules_items(items: Sequence[Any], *, unwrap_candidate: bool) -> list[Any]:
                mass_checked: list[tuple[Any, PooledCandidate]] = []
                for item in items:
                    cand_obj = item.candidate if unwrap_candidate else item
                    smi = cand_obj.smiles
                    pmass = exact_mass(smi)
                    if pmass is None:
                        continue
                    errs = mass_errors_ppm(evidence, pmass)
                    med_err = float(np.median(errs))
                    if float(np.median(np.abs(errs))) > dual_arm_packet.written_mass_tolerance_ppm:
                        continue
                    cross_mass_errors[smi] = med_err
                    mass_checked.append(
                        (
                            item,
                            PooledCandidate(
                                structure_key=cand_obj.connectivity_key,
                                smiles=smi,
                                mass_error_ppm=med_err,
                                groups=frozenset({PoolGroupName.WRITTEN}),
                            ),
                        )
                    )
                if not mass_checked:
                    return []
                admitted_items, _ = self.candidate_rule_set.kept([pc for _, pc in mass_checked], evidence)
                admitted_smiles = {pc.smiles for pc in admitted_items}
                return [item for item, pc in mass_checked if pc.smiles in admitted_smiles]

            def _filter_cross_stage1(stage1_cands: Sequence[Any]) -> list[Any]:
                return _filter_mass_and_rules_items(stage1_cands, unwrap_candidate=True)

            writer_reloc_provider = None
            if want_writer_relocs and config.writer_relocations_top_k is not None:
                reloc_top_k = int(config.writer_relocations_top_k)
                reloc_cap = (
                    DEFAULT_WRITER_RELOCATIONS_CAP
                    if config.writer_relocations_cap is None
                    else int(config.writer_relocations_cap)
                )
                writer_member_keys = pre_stats.wr1_keys | pre_stats.fp4_keys
                zipf_entries = sorted(
                    beam_hits.unfiltered_entries,
                    key=lambda e: (
                        -pre_stats.zipf_weights.get(e.key, 0.0),
                        e.rank if e.rank is not None else 10**9,
                        e.key,
                    ),
                )
                seed_beam_smiles = [
                    entry.smiles
                    for entry in zipf_entries
                    if entry.smiles and (not writer_member_keys or entry.key in writer_member_keys)
                ]
                if not seed_beam_smiles:
                    seed_beam_smiles = [c.smiles for c in scored_d_pooled]

                def _writer_reloc_provider(cross_excluded: Collection[str]) -> list[Any]:
                    return generate_writer_relocation_candidates(
                        evidence.spectra,
                        seed_beam_smiles,
                        top_k=reloc_top_k,
                        cap=reloc_cap,
                        max_lib=max_lib,
                        max_lib_threshold=reloc_max_lib_gate,
                        exclude_keys=cross_excluded,
                        rte_scorer=repairer.rte_scorer,
                        fp_sep_scorer=repairer.fp_sep_scorer,
                        fp_weight=repair_cfg.stage1_fp_weight,
                        keyer=self.connectivity_keyer,
                        mass_and_rules_filter=lambda cands: _filter_mass_and_rules_items(cands, unwrap_candidate=False),
                    )

                writer_reloc_provider = _writer_reloc_provider

            pre_ens = (aud_res["d_smiles"], aud_res["d_ens_res"]) if aud_res["d_ens_res"] is not None else None
            cross_res = run_r_cross_only_on_arm_d(
                evidence.spectra,
                scored_d_pooled,
                arm_r_pool_for_cross,
                repairer,
                connectivity_key_of=lambda c: ckey_by_smiles.get(c.smiles)
                or self.connectivity_keyer.key(c.smiles)
                or c.structure_key,
                exclude_keys=full_arm_r_ckeys,
                config=repair_cfg,
                precomputed_base_by_smiles=precomputed_base,
                precomputed_base_ens=pre_ens,
                beam_provenance=beam_prov,
                stage1_candidate_filter=_filter_cross_stage1,
                extra_stage1_provider=writer_reloc_provider,
            )

            # Hydrate surviving crossover candidates (`mass_error_ppm`, `analog_score`) preserving Stage-2 z-norm slate.
            raw_merged = list(cross_res.merged_candidates)
            raw_is_cross = list(cross_res.is_crossover)
            raw_untouched = np.asarray(cross_res.stage2_pure_untouched, dtype=np.float64)
            raw_cross_s2 = np.asarray(cross_res.stage2_score, dtype=np.float64)
            raw_prec = np.asarray(cross_res.stage2_fg_pred_prec, dtype=np.float64)
            raw_excl = np.asarray(cross_res.stage2_fg_excl_net, dtype=np.float64)

            cross_indices = [i for i, flag in enumerate(raw_is_cross) if flag]
            kept_cross_cands: list[PooledCandidate] = []
            if cross_indices:
                cross_with_mass = [
                    raw_merged[idx].model_copy(
                        update={"mass_error_ppm": cross_mass_errors.get(raw_merged[idx].smiles, 0.0)}
                    )
                    for idx in cross_indices
                ]
                if analog_generator is not None:
                    an_vals = analog_generator.evidence_for(evidence, [c.smiles for c in cross_with_mass])
                    cross_with_mass = [
                        c.model_copy(update={"analog_score": float(val) or None})
                        for c, val in zip(cross_with_mass, an_vals, strict=True)
                    ]
                for c in cross_with_mass:
                    ck = self.connectivity_keyer.key(c.smiles) or c.structure_key
                    ckey_by_smiles[c.smiles] = ck
                    kept_cross_cands.append(c)

            n_reloc_kept = sum(1 for aud in cross_res.repair_result.audited if aud.source == "attachment_relocation")
            self.dual_arm_counts["r_cross_only_candidates"] += max(0, len(kept_cross_cands) - n_reloc_kept)
            self.dual_arm_counts["writer_relocation_candidates"] += n_reloc_kept

            base_indices = [i for i, flag in enumerate(raw_is_cross) if not flag]
            merged_d = [raw_merged[i] for i in base_indices] + kept_cross_cands
            is_crossover_flags = list(raw_is_cross)
            pure_untouched_arr = raw_untouched
            if len(raw_cross_s2) == len(raw_merged):
                cross_s2_arr = raw_cross_s2
            if len(cross_res.cross_frag_balance) == len(raw_merged):
                cross_frag_bal_arr = np.asarray(cross_res.cross_frag_balance, dtype=np.float64)
            pool15_smiles_for_d = cross_res.pool15
            fg_pred_prec_arr = raw_prec
            fg_excl_net_arr = raw_excl
            if config.align_writer_signals and len(cross_res.stage2_fg_members) == len(raw_merged):
                for cand, values in zip(raw_merged, cross_res.stage2_fg_members, strict=True):
                    if all(map(math.isfinite, values)):
                        member_scores[cand.smiles] = values
            if len(cross_res.stage2_fg_idf_cosine) == len(raw_merged):
                fg_idf_cosine_arr = np.asarray(cross_res.stage2_fg_idf_cosine, dtype=np.float64)
            if len(cross_res.stage2_fg_min_scan) == len(raw_merged):
                fg_min_scan_arr = np.asarray(cross_res.stage2_fg_min_scan, dtype=np.float64)

            # Gather multi-scan ws-fp4 inputs and optional landed rows for surviving crossover candidates.
            if kept_cross_cands:
                cross_smiles = [c.smiles for c in kept_cross_cands]
                if (
                    self.structure_judge is not None
                    and judge_spec_scores is not None
                    and judge_formula_scores is not None
                ):
                    cached_per_scan = cross_res.repair_result.judge_per_scan
                    n_scans = len(evidence.spectra)
                    can_reuse_cross_judge = (
                        repairer.ws_judge is self.structure_judge
                        and bool(cached_per_scan)
                        and all(
                            smi in cached_per_scan and len(cached_per_scan[smi][0]) == n_scans for smi in cross_smiles
                        )
                    )
                    if can_reuse_cross_judge:
                        c_sp = np.column_stack(
                            [np.asarray(cached_per_scan[smi][0], dtype=np.float64) for smi in cross_smiles]
                        )
                        c_gf = np.asarray([cached_per_scan[smi][1] for smi in cross_smiles], dtype=np.float64)
                        c_nt = (
                            np.asarray(
                                [
                                    float(len(seq[0]))
                                    if (seq := self.structure_judge._sequence(smi)) is not None
                                    else np.nan
                                    for smi in cross_smiles
                                ],
                                dtype=np.float64,
                            )
                            if hasattr(self.structure_judge, "_sequence")
                            else None
                        )
                    else:
                        c_sp, c_gf, c_nt = extract_judge_multi_scan_inputs(
                            self.structure_judge, evidence.spectra, cross_smiles
                        )
                    if c_sp is not None and c_gf is not None:
                        judge_spec_scores = np.hstack([judge_spec_scores, c_sp])
                        judge_formula_scores = np.concatenate([judge_formula_scores, c_gf])
                        if judge_n_tokens is not None and c_nt is not None:
                            judge_n_tokens = np.concatenate([judge_n_tokens, c_nt])
                    else:
                        judge_spec_scores = None
                        judge_formula_scores = None
                        judge_n_tokens = None
                if capture_d_landed and isinstance(self.fragment_scorer, ForwardMatchScorer):
                    _, c_ev = self.fragment_scorer.explained_by_peak(evidence.spectra, cross_smiles)
                    if c_ev is not None:
                        d_landed_smiles.extend(cross_smiles)
                        d_landed_rows = (*d_landed_rows, *landed_spectra(evidence.molecule_id, c_ev))

        # Score `rtr-d2z` on all merged Arm-D candidates when configured.
        rtr_d2z_arr: np.ndarray | None = None
        if merged_d and self.rtr_d2z_scorer is not None and evidence.spectra:
            rtr_d2z_arr = np.asarray(
                self.rtr_d2z_scorer.scores(evidence.spectra, [c.smiles for c in merged_d]), dtype=np.float64
            )

        # Build CBW seeds & corroborate pre-exclusion beam stats; stamp beam provenance + CBW echo flag on merged Arm D.
        cbw_seeds, build_beam_stats = self._build_cbw_and_corroboration_builder(
            scored_pool=scored_pool,
            masked=masked,
            dual_arm_packet=dual_arm_packet,
            wr1_beam=wr1_beam,
            fp4_beam=fp4_beam,
            arm_r_by_ckey=arm_r_by_ckey,
            arm_d_pooled=merged_d,
            raw_novel_meta=raw_novel_meta,
            seed_smiles=seed_smiles,
            seed_fp4_by_smiles=seed_fp4_by_smiles,
        )
        pc_tan = compute_pc_rte_fg_tan(arm_r_ranked)

        stamped_merged_d: list[PooledCandidate] = []
        for cand in merged_d:
            meta = raw_novel_meta.get(cand.smiles)
            ckey = meta[0] if meta is not None else (ckey_by_smiles.get(cand.smiles) or cand.structure_key)
            skey = meta[1] if meta is not None else cand.structure_key
            dec_net = _candidate_dec_net(cand)
            in_wr1 = skey in pre_stats.wr1_keys
            in_fp4 = skey in pre_stats.fp4_keys
            ac = ArmCandidate(
                key=ckey,
                smiles=cand.smiles,
                arm="D",
                dec_net=dec_net,
                fp4_score=dec_net if math.isfinite(dec_net) else None,
                in_wr1=in_wr1,
                in_fp4=in_fp4,
            )
            stamped_merged_d.append(
                cand.model_copy(
                    update={
                        "writer_zipf_weight": float(pre_stats.zipf_weights.get(skey, 0.0)) if meta is not None else 0.0,
                        "in_wr1": bool(in_wr1),
                        "in_fp4": bool(in_fp4),
                        "cbw_max_tan": max_cbw_tanimoto(cand.smiles, cbw_seeds),
                        "is_cbw_echo": is_cbw_echo_knockoff(ac, cbw_seeds, tanimoto_threshold=config.cbw_echo_tanimoto),
                    }
                )
            )

        aligned_fg = (
            np.asarray([member_scores.get(c.smiles, (math.nan, math.nan)) for c in stamped_merged_d])
            if member_scores and stamped_merged_d
            else None
        )
        v6_d_inputs = WideV6DInputs(
            spectra=evidence.spectra,
            fg_np=aligned_fg[:, 0] if aligned_fg is not None else None,
            fg_gen=aligned_fg[:, 1] if aligned_fg is not None else None,
            fg_pred_prec=fg_pred_prec_arr if len(stamped_merged_d) else None,
            fg_excl_net=fg_excl_net_arr if len(stamped_merged_d) else None,
            fg_idf_cosine=(
                fg_idf_cosine_arr
                if (fg_idf_cosine_arr is not None and len(fg_idf_cosine_arr) == len(stamped_merged_d))
                else None
            ),
            fg_min_scan=(
                fg_min_scan_arr
                if (fg_min_scan_arr is not None and len(fg_min_scan_arr) == len(stamped_merged_d))
                else None
            ),
            rtr_d2z_score=rtr_d2z_arr,
            judge_spec_scores=judge_spec_scores,
            judge_formula_scores=judge_formula_scores,
            judge_n_tokens=judge_n_tokens,
            is_crossover=is_crossover_flags if len(stamped_merged_d) else None,
            stage2_pure_untouched=pure_untouched_arr if len(stamped_merged_d) else None,
            stage2_cross_score=cross_s2_arr if (cross_s2_arr is not None and len(stamped_merged_d)) else None,
            cross_frag_balance=(
                cross_frag_bal_arr if (cross_frag_bal_arr is not None and len(stamped_merged_d)) else None
            ),
            pool15_smiles=pool15_smiles_for_d,
            cbw_seeds=cbw_seeds,
        )

        captured_beam_stats: list[UnfilteredBeamStats] = []

        def _beam_stats_hook(d_star_scores: CandidateSpectralScores | None) -> UnfilteredBeamStats:
            bs = build_beam_stats(d_star_scores)
            captured_beam_stats.append(bs)
            return bs

        arb_res = runtime.arbitrate_from_scored_arm_r(
            ordered_r,
            s_c1_arr,
            s_r_arr,
            g_v5=g_v5,
            max_lib=max_lib,
            arm_d_candidates=stamped_merged_d,
            v6_d_inputs=v6_d_inputs,
            beam_stats_fn=_beam_stats_hook,
            n_raw_beam=len(beam_hits.unfiltered_entries),
            pc_rte_fg_tan=pc_tan,
            cbw_seeds=cbw_seeds,
            connectivity_key_of=ckey_by_smiles,
            protected_catalog_top_k=config.protected_catalog_top_k,
            top_k=config.top_k,
            arm_d_scorer=self.arm_d_scorer,
        )
        if config.astra_batch is not None:
            # Always derive `selector_smiles` from clean current-pass `PoolSelector_R` order when available
            # (never blanking it on a Pass-2 cache miss or leaking rejected Pass-2 generated ghosts).
            if clean_selector_ordered:
                selector_smiles = [cand.smiles for cand in clean_selector_ordered]
            elif cache_hit:
                selector_smiles = [smi for _, smi in stage.last_arm_r_scores if smi in pool_by_smiles]
            else:
                selector_smiles = []
            if config.astra_batch in (5, 6):
                if runtime.neon_fusion is None:
                    raise ValueError(
                        f"Astra / Neon batch {config.astra_batch} requires neon_fusion in the serving correction"
                    )
                self.dual_arm_counts["vote_cache_miss"] += int(not cache_hit)
                self.dual_arm_counts["vote_eligible"] += int(
                    bool(neon_r_signals) and bool(arb_res.union.arm_r) and bool(arb_res.union.arm_d)
                )
                extra_judge_scores: dict[str, dict[str, tuple[float, float]]] | None = None
                if config.late_retrieval_judges and set(self.extra_arbitrator_judges) != {"disc", "rtr10"}:
                    raise ValueError("S118 late judge assets missing")
                if (
                    not config.late_retrieval_judges
                    and self.extra_arbitrator_judges
                    and (config.astra_batch == 6 or config.extra_judge_networks is not None)
                ):
                    extra_judge_scores = self._score_extra_arbitrator_judges(evidence.spectra, arb_res)
                before_keys = arb_res.ranked_keys
                apply_kwargs: dict[str, Any] = {
                    "selector_smiles": selector_smiles,
                    "arm_d_signals": runtime.last_neon_d_signals,
                }
                if config.stable_reserve:
                    apply_kwargs["stable_reserve"] = True
                if extra_judge_scores is not None:
                    apply_kwargs["extra_judge_scores"] = extra_judge_scores
                if runtime.neon_fusion.spec.uses_adduct_flag:
                    apply_kwargs["has_mh"] = any(spec.adduct == "[M+H]+" for spec in evidence.spectra)
                fused = runtime.neon_fusion.apply(
                    arb_res,
                    neon_r_signals,
                    **apply_kwargs,
                )
                if config.late_retrieval_judges and needs_judges(fused, neon_r_signals):
                    self.dual_arm_counts["late_eligible"] += 1
                    extra = self._score_extra_arbitrator_judges(evidence.spectra, arb_res)
                    late = rerank_late(
                        fused,
                        neon_r_signals,
                        runtime.last_neon_d_signals,
                        extra,
                        aliases=("disc", "rtr10"),
                        mode="r_nodb",
                    )
                    self.dual_arm_counts["late_changed"] += int(late is not fused)
                    fused = late
                self.dual_arm_counts["vote_promoted"] += int(fused.ranked_keys != before_keys)
                arb_res = fused
            else:
                astra_head_batch = 3 if config.astra_batch == 4 else config.astra_batch
                arb_res = apply_astra(arb_res, selector_smiles, batch=astra_head_batch)
                if config.astra_batch == 4:
                    if runtime.astra_vote is None:
                        raise ValueError("Astra D requires the fitted vote in the serving correction")
                    self.dual_arm_counts["vote_cache_miss"] += int(not cache_hit)
                    self.dual_arm_counts["vote_eligible"] += int(vote_eligible(arb_res, vote_signals))
                    voted = runtime.astra_vote.apply(arb_res, vote_signals)
                    self.dual_arm_counts["vote_promoted"] += int(voted is not arb_res)
                    arb_res = voted
        beam_stats = captured_beam_stats[0] if captured_beam_stats else build_beam_stats(None)

        arm_d_order_smiles = [cand.smiles for cand in arb_res.union.arm_d]
        arm_d_rank_by_smiles = {smi: idx + 1 for idx, smi in enumerate(arm_d_order_smiles)}
        arm_d_pooled_by_smiles = {
            cand.smiles: cand.model_copy(update={"arm_d_rank": arm_d_rank_by_smiles.get(cand.smiles)})
            for cand in stamped_merged_d
        }
        final_ranking = [cand.smiles for cand in arb_res.ranked_candidates]

        return self._finalize_dual_arm_outcome(
            tier=arb_res.tier,
            verdict=arb_res.falsification,
            arm_d_in_top5=arb_res.arm_d_in_top5,
            arm_d_in_top25=arb_res.arm_d_in_top25,
            final_ranking=final_ranking,
            padding_tail=padding_tail,
            arm_d_pooled_by_smiles=arm_d_pooled_by_smiles,
            arm_d_order_smiles=arm_d_order_smiles,
            beam_stats=beam_stats,
            n_raw_beam=len(beam_hits.unfiltered_entries),
            pc_tan=pc_tan,
            d_landed_smiles=d_landed_smiles,
            d_landed_rows=d_landed_rows,
            trace_all_arm_d=trace_all_arm_d,
        )

    def _rank_shared_pubchem_arm(
        self,
        evidence: MassEvidence,
        pool: list[PooledCandidate],
        padding: list[Candidate],
        context: StageContext,
    ) -> list[str] | None:
        try:
            arm_pool = self._with_table_ranker(evidence, pool, raise_on_error=True)
            arm_context = context.model_copy(update={"pool": tuple(arm_pool)})
            arm = self.shared_pubchem_regime.lists_ranked(evidence, arm_pool, arm_context)
            ordered = (*(ranked.candidate for ranked in arm.in_order), *padding)
            return distinct_ranking(
                (candidate.smiles for candidate in ordered if not context.masked(candidate)), self.connectivity_keyer
            )
        except Exception:
            logger.exception("The shared PubChem arm failed on molecule %s; using B", evidence.molecule_id)
            return None

    def _with_table_ranker(
        self, evidence: MassEvidence, pool: list[PooledCandidate], *, raise_on_error: bool = False
    ) -> list[PooledCandidate]:
        if self.table_ranker is None:
            return pool
        try:
            filled, outcome = table_ranker_fill(
                pool, self.table_ranker.for_molecule(PoolFacts.of_spectra(evidence.spectra))
            )
        except Exception:
            self.table_ranker_silent["failed molecules"] += 1
            if raise_on_error:
                raise
            logger.exception(
                "The table ranker failed on molecule %s: its order is left as it was", evidence.molecule_id
            )
            return pool
        if outcome != TableRankerFill.SCORED:
            self.table_ranker_silent[f"molecules with {outcome.value}"] += 1
            logger.info("The table ranker left molecule %s as it was: %s", evidence.molecule_id, outcome.value)
        return filled

    def _with_generated_tower(self, evidence: MassEvidence, pool: list[PooledCandidate]) -> list[PooledCandidate]:
        """`pool` with each candidate's generated tower score; a candidate without one keeps None. A molecule the
        scorer fails on keeps None for all and is counted: a run never stops on one molecule."""
        if self.generated_tower_scorer is None or not pool:
            return pool
        try:
            scores = self.generated_tower_scorer.scores(evidence.spectra, [candidate.smiles for candidate in pool])
        except Exception:
            self.generated_tower_silent["failed molecules"] += 1
            logger.exception(
                "The generated tower failed on molecule %s: its candidates have no value", evidence.molecule_id
            )
            return pool
        return generated_tower_candidates(pool, scores)

    def _with_fingerprint_separation(
        self, evidence: MassEvidence, pool: list[PooledCandidate]
    ) -> list[PooledCandidate]:
        scorer = self.fingerprint_separation_scorer
        if scorer is None or not pool:
            return pool
        spectra = (evidence.measured_spectra or evidence.spectra) if scorer.reads_measured else evidence.spectra
        try:
            scores = scorer.scores(spectra, [candidate.smiles for candidate in pool])
        except Exception:
            self.fingerprint_separation_silent["failed molecules"] += 1
            logger.exception(
                "The separation score failed on molecule %s: its candidates have no value", evidence.molecule_id
            )
            return pool
        return fingerprint_separation_candidates(pool, scores)

    def _judged(self, evidence: MassEvidence, pool: list[PooledCandidate]) -> list[PooledCandidate]:
        if self.structure_judge is None:
            return pool
        return judged_candidates(
            pool, self.structure_judge.log_probabilities(evidence.spectra, [candidate.smiles for candidate in pool])
        )

    def _candidate_evidence(
        self, pool: list[PooledCandidate], generators: "_CandidateGenerators", evidence: MassEvidence
    ) -> list[PooledCandidate]:
        if generators.documentation_reader is not None:
            pool = documented_candidates(pool, generators.documentation_reader)
        if generators.channel_prior_reader is not None:
            with self.run_timer.stage("pubchem/channel-prior"):
                pool = channel_prior_candidates(pool, partial(generators.channel_prior_reader.priors, evidence))
        if self.natural_likeness is not None:
            pool = likeness_candidates(pool, self.natural_likeness)
        with self.run_timer.stage("pool/analog-evidence"):
            return self._with_analog_evidence(pool, generators.analog, evidence)

    @staticmethod
    def _with_analog_evidence(
        pool: list[PooledCandidate], analog_generator: AnalogCandidateGenerator, evidence: MassEvidence
    ) -> list[PooledCandidate]:
        """Score candidates from pool groups. The analog generator already scored the database candidates."""
        group_positions = [position for position, candidate in enumerate(pool) if candidate.groups]
        if not group_positions:
            return pool
        scores = analog_generator.evidence_for(evidence, [pool[position].smiles for position in group_positions])
        for position, score in zip(group_positions, scores, strict=True):
            analog_score = float(score)
            pool[position] = pool[position].model_copy(
                update={"analog_score": analog_score if analog_score != 0 else None}
            )
        return pool

    def _apply_group_limits(self, pool: list[PooledCandidate], orderer: BasePoolOrderer) -> list[PooledCandidate]:
        for pool_group in self.pool_groups:
            pool = pool_group.with_its_best(pool, orderer)
        return pool

    @staticmethod
    def _with_analog_max(
        pool: list[PooledCandidate], analog_generator: AnalogCandidateGenerator, evidence: MassEvidence
    ) -> list[PooledCandidate]:
        if analog_generator.max_evidence is None or not pool:
            return pool
        columns = analog_generator.max_columns(evidence, [candidate.smiles for candidate in pool])
        if columns is None:
            return pool
        return [
            candidate.model_copy(update={field: float(values[position]) for field, values in columns.items()})
            for position, candidate in enumerate(pool)
        ]


def _whole_pool(
    ordered: Sequence[Candidate], scored_pool: Sequence[PooledCandidate], padding: Sequence[Candidate]
) -> list[Candidate]:
    listed = {(candidate.structure_key, candidate.smiles) for candidate in ordered}
    rest = [
        Candidate(
            structure_key=pooled.structure_key,
            smiles=pooled.smiles,
            score=-math.inf,
            mass_error_ppm=pooled.mass_error_ppm,
        )
        for pooled in scored_pool
        if (pooled.structure_key, pooled.smiles) not in listed
    ]
    if not rest:
        return list(ordered)
    ranked = list(ordered[: len(ordered) - len(padding)])
    return [*ranked, *rest, *padding]


class _CandidateGenerators(NamedTuple):
    library: SpectralLibraryCandidateGenerator
    analog: AnalogCandidateGenerator
    fingerprint: FingerprintCandidateGenerator | None
    towers: StructureScoreCandidateGenerator | None
    groups: tuple[tuple[PoolGroupName, BaseCandidateGenerator], ...]
    deferring_groups: frozenset[PoolGroupName]
    energy_by_query: dict[str, EnergyReferenceLibrary]
    documentation_reader: DocumentationReader | None = None
    channel_prior_reader: ChannelPriorReader | None = None
    excluded_structure_keys: frozenset[str] = frozenset()
    excluded_connectivity_keys: frozenset[str] = frozenset()
    pubchem_edit_augmenter: PubchemEditAugmenter | None = None


class _CatalogRoutes(NamedTuple):
    primary: CatalogPool | None = None
    control: CatalogPool | None = None
    manifest: dict[str, str | int] | None = None


class _RunSummary(TypedDict):
    skipped_spectra: int
    inconsistent_mass_molecules: int
    database_structures: int
    database_structure_keys: frozenset[str]
    library_spectra: int
    catalog_fingerprint_manifest: dict[str, str | int] | None


class _QueryResults(FrozenModel):
    """Accumulate rankings and diagnostics for one route as queries are processed."""

    scored_pools: dict[str, list[PooledCandidate]] = Field(default_factory=dict)
    padding: dict[str, list[Candidate]] = Field(default_factory=dict)
    pools: dict[str, list[Candidate]] = Field(default_factory=dict)
    rankings: dict[str, list[str]] = Field(default_factory=dict)
    arm_rankings: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    catalog_proposals: list[dict[str, str | int | float | None]] = Field(default_factory=list)
    catalog_diagnostics: list[dict[str, str | int | None]] = Field(default_factory=list)
    catalog_rejections: Counter[str] = Field(default_factory=Counter)
    scored_beside: dict[str, PooledCandidate] = Field(default_factory=dict)

    landed: dict[str, list[LandedSpectrum]] = Field(default_factory=dict)

    def pipeline_result(
        self,
        summary: _RunSummary,
        core_rejections: Counter[str],
        *,
        catalog_control: PipelineResult | None = None,
    ) -> PipelineResult:
        rejected = core_rejections.copy()
        rejected.update(self.catalog_rejections)
        return PipelineResult(
            scored_pools=self.scored_pools,
            padding=self.padding,
            pools=self.pools,
            rankings=self.rankings,
            arm_rankings=self.arm_rankings,
            rejected_candidates=dict(rejected),
            catalog_proposals=self.catalog_proposals,
            catalog_diagnostics=self.catalog_diagnostics,
            catalog_control=catalog_control,
            scored_beside=self.scored_beside,
            landed=self.landed,
            **summary,
        )


class PoolJudging:

    def __init__(
        self,
        pipeline: RetrievalPipeline,
        generators: _CandidateGenerators,
        query_evidence: Sequence[MassEvidence],
    ):
        self._pipeline = pipeline
        self._generators = generators
        self._evidence = {evidence.molecule_id: evidence for evidence in query_evidence}

    @property
    def molecule_ids(self) -> frozenset[str]:
        return frozenset(self._evidence)

    def facts(self, molecule_id: str) -> PoolFacts:
        """What the pool's statistics read of the molecule's spectra, as `run` gives them to the table ranker."""
        return PoolFacts.of_spectra(self._molecule(molecule_id).spectra)

    def judged(self, molecule_id: str, smiles: Sequence[str]) -> list[PooledCandidate | None]:
        """Each of `smiles` as a candidate of the molecule's pool, in order; None for one that can't be scored."""
        return self._pipeline._scored_answers(self._generators, self._molecule(molecule_id), smiles)

    def _molecule(self, molecule_id: str) -> MassEvidence:
        if molecule_id not in self._evidence:
            raise KeyError(f"no molecule {molecule_id} among the {len(self._evidence)} the judging was prepared for")
        return self._evidence[molecule_id]
