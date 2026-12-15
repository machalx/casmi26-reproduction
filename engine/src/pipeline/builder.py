
import logging
import os
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from src.candidates.analog_max_evidence import AnalogMaxConfig
from src.candidates.base import BaseCandidateGeneratorFactory, BasePoolOrderer, BasePoolRanker, BasePoolScorer
from src.candidates.channel_prior import ChannelPriorReader
from src.candidates.datamodels import (
    EditParentForm,
    FingerprintGeneratorConfig,
    FittedFormulaRanker,
    OrderTerm,
    PlaceScorer,
    PoolGroupName,
    SeparationKind,
    StructureScoreGeneratorConfig,
    TableRankerPlace,
    TowersTerm,
    WindowOrder,
)
from src.candidates.documented_generator import DocumentedGeneratorFactory
from src.candidates.documented_structures import DocumentedStructures
from src.candidates.edit_generator import EditGeneratorFactory
from src.candidates.edit_parent_ranker import EDIT_PARENT_RANKERS_DIRECTORY, CompositeEditParentRanker
from src.candidates.energy_library_rerank import EnergyLibraryRerankStage
from src.candidates.factory import (
    candidate_rule_set,
    formula_selector_factory,
    list_engine,
    list_fuser,
    pool_order_ladder,
    pool_orderer,
    pool_scorer,
    ranking_stage,
    selector_orderer,
)
from src.candidates.fragment_explanation import FragmentExplanationScorer
from src.candidates.natural_likeness import NaturalLikeness, NaturalLikenessScorer
from src.candidates.pool_group import PoolGroup
from src.candidates.pubchem_admission import PubchemWindowAdmission
from src.candidates.pubchem_edit_generator import (
    ParentFormulaCut,
    PubchemEditAugmenterFactory,
    PubchemEditGeneratorFactory,
    StoredBitsReader,
)
from src.candidates.pubchem_generator import PubchemGeneratorFactory
from src.candidates.pubchem_ion_vector import PubchemIonCorrection
from src.candidates.ranking_regime import RankingRegime
from src.candidates.record_chooser import PUBCHEM_CHOOSER_DIRECTORY, GbdtPubchemChooser, RecordMatchChooser
from src.candidates.reference_hit_index import ReferenceHitIndex
from src.candidates.regioisomers import RegioisomerCandidateGenerator
from src.candidates.repository.derivative_fragments_repository import DerivativeFragmentsRepository
from src.candidates.repository.documented_structure_repository import (
    PUBCHEMLITE_TABLE,
    DocumentedStructureRepository,
)
from src.candidates.repository.formula_count_repository import FormulaCountRepository
from src.candidates.repository.formula_ranker_repository import FormulaRankerRepository
from src.candidates.repository.natural_likeness_repository import NaturalLikenessRepository
from src.candidates.repository.pool_ranker_repository import PoolRankerRepository
from src.candidates.repository.pool_selector_repository import PoolSelectorRepository
from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.candidates.repository.selector_rank_correction_repository import SelectorRankCorrectionRepository
from src.candidates.repository.table_ranker_repository import TableRankerRepository
from src.candidates.round_trip_place_scorer import RoundTripPlaceScorer
from src.candidates.round_trip_window_scorer import RoundTripWindowScorer
from src.candidates.selector_features import (
    ANALOG_MAX_TERMS,
    DOCUMENTATION_TERM,
    FINGERPRINT_SEPARATION_TERM,
    GENERATED_TOWER_TERM,
    STANDING_ROW_TERMS,
    TABLE_RANKER_TERM,
    extra_terms,
)
from src.candidates.selector_rank_correction import (
    WIDE_COMPOSITE_SETS,
    WIDE_V3_SETS,
    WIDE_V4_5_SETS,
    WIDE_V4_FAMILY_SETS,
    WIDE_V5_SETS,
    WIDE_V6_SETS,
)
from src.candidates.selector_rank_correction_stage import SelectorRankCorrectionStage
from src.candidates.silent_generator import SilentGeneratorFactory
from src.candidates.table_ranker import TableRanker, TableRankerMainOrderer, TableRankerUnreferencedOrderer
from src.candidates.written_generator import WrittenGeneratorFactory
from src.chem.adduct import TEST_ADDUCTS
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.datamodels import FormulaEnumerationConfig
from src.chem.fingerprint import StructureFingerprinter
from src.chem.formula import FormulaEnumerator
from src.chem.morgan_workers import MorganWorkerPool
from src.chem.structure_edit import StructureEditor
from src.common.run_timer import NO_TIMER, RunTimer
from src.decoder.base import BaseStructureJudge, BaseStructureWriter
from src.decoder.datamodels import AnalogJudgeMode, DecoderPrecision
from src.decoder.ensemble import EnsembleStructureJudge, EnsembleStructureWriter
from src.decoder.judge import DecoderStructureJudge
from src.decoder.repository.analog_bank_repository import AnalogBankRepository
from src.decoder.repository.structure_decoder_repository import StructureDecoderRepository
from src.decoder.writer import DecoderStructureWriter
from src.encoder.datamodels import EmbeddingSpectrumIndexConfig
from src.encoder.embedding_index import build_embedding_spectrum_index
from src.encoder.network_encoder import NetworkSpectrumEncoder
from src.encoder.repository.spectrum_encoder_repository import SpectrumEncoderRepository
from src.evaluation.repository.reference_hit_index_repository import ReferenceHitIndexRepository
from src.fingerprint.base import BaseFingerprintPredictor
from src.fingerprint.factory import AnyFingerprintNetwork
from src.fingerprint.predictor import EnsembleFingerprintPredictor, NetworkFingerprintPredictor
from src.fingerprint.repository.derivative_bits_repository import DerivativeBitsRepository
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.forward.candidate_features import MAX_ATOMS
from src.forward.condition_grid import GRIDS
from src.forward.datamodels import MatchConfig
from src.forward.ensemble_predictor import MeanSpectrumPredictor
from src.forward.forward_scorer import ForwardMatchScorer
from src.forward.predictor import (
    GENERATOR_FEATURES,
    SHARED_FEATURE_CACHE_LIMIT,
    FragmentFeatureCache,
    FragmentGeneratorPredictor,
)
from src.forward.record_maker import FINGERPRINT_BITS, RecordMaker, StructurePreparer
from src.forward.record_predictor import RecordSpectrumPredictor, SyntheticRecordSource
from src.forward.repository.fragment_generator_repository import FragmentGeneratorRepository
from src.forward.repository.synthetic_record_repository import SyntheticRecordRepository
from src.joint.fingerprint_scorer import FingerprintSeparationScorer, FingerprintTanimotoScorer
from src.joint.generated_tower_scorer import GeneratedTowerScorer, grid_conditions
from src.pipeline.adduct_spectrum_vote import AdductSpectrumVote
from src.pipeline.catalog_analog_bridge import CatalogAnalogBridge, graph_encoder_from_fragment_scorer
from src.pipeline.datamodels import PipelineProfile, PublishedFold0FingerprintBlock
from src.pipeline.profile_files import analog_bank_needs_catalog
from src.pipeline.retrieval import RetrievalConfig, RetrievalPipeline
from src.pipeline.shared_pubchem_fingerprint import SharedPubchemFingerprintView
from src.pipeline.spectral_order import SpectralOrder
from src.pipeline.writer_fingerprint import WrittenFingerprintScorer
from src.public_stack.fitted_bit_selection import pack_structures
from src.public_stack.native_fingerprint_bank import NativeFingerprintBank, native_fingerprint_directory
from src.public_stack.native_separation_scorer import NativeSeparationScorer
from src.public_stack.published_fold0 import PublishedFold0, published_fold0_directory
from src.public_stack.rich_round_trip_admission import RichRoundTripAdmission
from src.public_stack.selected_fingerprint import FIRST_BLOCK_BITS, FIRST_BLOCK_RADIUS
from src.public_stack.spectral_residual_model import SpectralResidualModel
from src.round_trip_encoder.peak_reader import RoundTripPeakReader
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.scorer import MeanRoundTripScorer, RoundTripScorer
from src.spectra.base import BaseSpectrumIndex
from src.spectra.binned_spectrum_index import build_binned_spectrum_index
from src.spectra.binning import SpectrumBinner
from src.spectra.datamodels import Spectrum
from src.spectra.factory import hit_similarity
from src.spectra.greedy_cosine import GreedyCosineSimilarity
from src.spectra.hit_similarities import PeakHitSimilarity
from src.spectra.library_peaks import LibraryPeaksCollector
from src.spectra.peak_cleaning import PeakCleaner
from src.spectra.preprocessing import SpectrumPreprocessor
from src.spectra.repository.competition_data_repository import CompetitionDataRepository
from src.spectra.rescored_spectrum_index import RescoredSpectrumIndex
from src.towers.base import BaseStructureScorer
from src.towers.mean_scorer import MeanStructureScorer
from src.towers.network import TwoTowerNetwork
from src.towers.repository.two_tower_repository import TwoTowerRepository
from src.towers.scorer import TwoTowerScorer

logger = logging.getLogger(__name__)


class _CombinedRoundTripScorer(BaseStructureScorer):
    """Adapts `RoundTripWindowScorer.score_with_inputs` as a `BaseStructureScorer` for `combined_keep`:
    preserves the one-bond fragment leg, direct two-path blend, non-direct (`rtr-d2z`) adduct routing,
    and NaN masking for `within_molecule_z`, without invoking PubChem's `RESCORED_GAP` rescorer."""

    def __init__(self, window_scorer: RoundTripWindowScorer):
        self.window_scorer = window_scorer

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        return self.window_scorer.score_with_inputs(spectra, structures)


def retrieval_config(profile: PipelineProfile) -> RetrievalConfig:
    """The pipeline's settings as `profile` gives them. A block that is None leaves its generator's defaults, which
    the pipeline then never reads."""
    return RetrievalConfig(
        preprocessing=profile.spectra.preprocessing,
        fractional_core_precursors=bool(profile.databases.fractional_core_precursors),
        library=profile.library.generator,
        analog=profile.analogs.generator,
        analog_max=profile.analog_max,
        fingerprint=profile.fingerprint.generator if profile.fingerprint else FingerprintGeneratorConfig(),
        structure_score=profile.towers.generator if profile.towers else StructureScoreGeneratorConfig(),
        index=profile.analogs.index,
        embedding_index=profile.analogs.encoder.index if profile.analogs.encoder else EmbeddingSpectrumIndexConfig(),
        cosine_tolerance=profile.spectra.cosine_tolerance,
        comparison=profile.spectra.comparison,
        submitted_groups=profile.submitted_groups,
        submitted_probe=profile.submitted_probe,
        reference_peak_weight_readings=bool(
            profile.library.peak_weight_readings
            or (profile.reference_evidence is not None and profile.reference_evidence.peak_weight_readings)
        ),
    )


# The worker processes that read structures for the choosers' records, at most: a machine's cores, up to this.
RECORD_WORKERS = 8


def record_workers() -> int:
    """The worker processes for records made at run time: the cores this process may use, at most
    `RECORD_WORKERS` (4 on Kaggle's machine)."""
    return min(RECORD_WORKERS, len(os.sched_getaffinity(0)))


class PlaceScorers(NamedTuple):

    database_term: BaseStructureScorer | None
    pubchem_window: BaseStructureScorer | None
    edit_parents: BaseStructureScorer | None
    group_term: BaseStructureScorer | None
    formula_vote: BaseStructureScorer | None


def place_scorers(
    profile: PipelineProfile,
    towers_scorer: BaseStructureScorer | None,
    round_trip_window_scorer: RoundTripWindowScorer | None,
) -> PlaceScorers:
    """Each place's scorer for `profile`: the towers' for a place the block `scorer_places` leaves to them (every
    place without the block), one `RoundTripPlaceScorer` over the round-trip encoder for the places it gives to it.
    Raises ValueError when a place is given to the encoder and no encoder was loaded."""
    given = [place for place in PlaceScorers._fields if profile.place_scorer(place) == PlaceScorer.ROUND_TRIP]
    if given and round_trip_window_scorer is None:
        raise ValueError(f"the places {', '.join(given)} are given to the round-trip encoder, and none was loaded")
    encoder = RoundTripPlaceScorer(round_trip_window_scorer) if given else None
    return PlaceScorers(**{place: encoder if place in given else towers_scorer for place in PlaceScorers._fields})


def refuse_vote_mismatch(fitted: FittedFormulaRanker, profile: PipelineProfile, ranker: str) -> None:
    voted = profile.place_scorer("formula_vote")
    if fitted.vote_scorer != voted:
        raise ValueError(
            f"the formula ranker {ranker} was fitted on rows of the {fitted.vote} vote, and the profile {profile.name} "
            f"votes with the {voted.value} scorer"
        )


def virtual_product_scorer(
    profile: PipelineProfile, edit_parents: BaseStructureScorer | None
) -> RoundTripPlaceScorer | None:
    places = profile.scorer_places
    if places is None or places.edit_parent_form != EditParentForm.VIRTUAL_PRODUCT:
        return None
    if not isinstance(edit_parents, RoundTripPlaceScorer):
        raise ValueError("the form virtual-product reads the round-trip encoder at the place edit_parents")
    return edit_parents


class RetrievalPipelineBuilder:
    """Makes the retrieval pipeline a profile describes: loads the networks it names and wires each block that is
    not None."""

    def __init__(
        self,
        competition_data_repository: CompetitionDataRepository,
        fingerprint_model_repository: FingerprintModelRepository,
        spectrum_encoder_repository: SpectrumEncoderRepository,
        two_tower_repository: TwoTowerRepository,
        structure_decoder_repository: StructureDecoderRepository,
        fragment_generator_repository: FragmentGeneratorRepository,
        synthetic_record_repository: SyntheticRecordRepository,
        pool_ranker_repository: PoolRankerRepository,
        pubchem_structure_repository: PubchemStructureRepository,
        documented_structure_repository: DocumentedStructureRepository,
        natural_likeness_repository: NaturalLikenessRepository,
        connectivity_keyer: ConnectivityKeyer,
        device: torch.device,
        pool_selector_repository: PoolSelectorRepository | None = None,
        formula_count_repository: FormulaCountRepository | None = None,
        table_ranker_repository: TableRankerRepository | None = None,
        formula_ranker_repository: FormulaRankerRepository | None = None,
        morgan_pool: MorganWorkerPool | None = None,
        chooser_workers: int | None = None,
        run_timer: RunTimer = NO_TIMER,
        round_trip_encoder_repository: RoundTripEncoderRepository | None = None,
        derivative_fragments_repository: DerivativeFragmentsRepository | None = None,
        derivative_bits_repository: DerivativeBitsRepository | None = None,
        reference_hit_index_repository: ReferenceHitIndexRepository | None = None,
        tree_fragments: bool = False,
    ):
        self.competition_data_repository = competition_data_repository
        self.fingerprint_model_repository = fingerprint_model_repository
        self.spectrum_encoder_repository = spectrum_encoder_repository
        self.two_tower_repository = two_tower_repository
        self.structure_decoder_repository = structure_decoder_repository
        self.fragment_generator_repository = fragment_generator_repository
        self.synthetic_record_repository = synthetic_record_repository
        self.pool_ranker_repository = pool_ranker_repository
        self.pubchem_structure_repository = pubchem_structure_repository
        self.documented_structure_repository = documented_structure_repository
        self.natural_likeness_repository = natural_likeness_repository
        self.connectivity_keyer = connectivity_keyer
        # Where the networks run.
        self.device = device

        self.pool_selector_repository = pool_selector_repository

        # needs it.
        self.table_ranker_repository = table_ranker_repository

        # its formulas from the mass needs it.
        self.formula_count_repository = formula_count_repository
        self.formula_ranker_repository = formula_ranker_repository
        # The worker processes that compute the Morgan bits of a large batch (a PubChem window) for the towers, the
        # separation score and PubChem's parents by window; None computes them in the calling process.
        self.morgan_pool = morgan_pool
        # The processes that read structures for the choosers' records; None is `record_workers()`.
        self.chooser_workers = chooser_workers

        # section 3); the build itself is timed as `setup/networks` and `setup/index-training`.
        self.run_timer = run_timer

        # (d)'s second reading); a profile with the block `round_trip` needs them.
        self.round_trip_encoder_repository = round_trip_encoder_repository
        self.derivative_fragments_repository = derivative_fragments_repository
        self.derivative_bits_repository = derivative_bits_repository

        # needs it.
        self.reference_hit_index_repository = reference_hit_index_repository
        # The fragment judge's features and the choosers' records cut their fragment sets from one spanning tree
        # (`AppSettings.tree_fragments`): the same scores at a fraction of the CPU. Off by default.
        self.tree_fragments = tree_fragments

    def build(self, profile: PipelineProfile, *, allow_serving_only: bool = False) -> RetrievalPipeline:
        """The pipeline of `profile`, with its spectrum index built over every training spectrum of a test adduct:         about 100 s."""
        if profile.reference_evidence is not None:
            raise ValueError(
                "the block reference_evidence is read by a run from spec 0068's step 4: until then write the column "
                "into kept pools with `reference-evidence column`"
            )
        final_rank_fusion = profile.final_rank_fusion
        shared_fingerprint = profile.shared_pubchem_fingerprint
        arm_profile = None
        if profile.shared_pubchem_arm is not None:
            arm_profile = profile.pubchem_arm_profile()
            profile = profile.shared_parent()
        with self.run_timer.stage("setup/networks"):
            group_limit_orderer = pool_orderer(
                profile.order, pool_ranker=self._pool_ranker(profile), **profile.orderer_settings
            )

            orderer = table_ranker_place(
                profile, final_orderer(profile, self.pool_selector_repository) or group_limit_orderer
            )
            fingerprint_predictor = self._fingerprint_predictor(profile)
            catalog_predictor = fingerprint_predictor
            if profile.catalog_fingerprint is not None and (
                profile.fingerprint is None or profile.catalog_fingerprint.network != profile.fingerprint.network
            ):
                network = self.fingerprint_model_repository.load(
                    profile.catalog_fingerprint.network, self.device, local_scoring=False
                )
                catalog_predictor = NetworkFingerprintPredictor(network, self.device)
            tower_networks, fingerprinters, round_trip_window_scorer, places = self._place_inputs(profile)
            separation_scorer = self._fingerprint_separation_scorer(profile, fingerprinters)
            structure_judge = self._structure_judge(profile)
            documented_structures = self.documented_structures(profile)
            cache_workers = (
                0
                if self.chooser_workers == 0
                else min(2, self.chooser_workers if self.chooser_workers is not None else record_workers())
            )
            shared_feature_cache = FragmentFeatureCache(
                limit=SHARED_FEATURE_CACHE_LIMIT,
                max_bonds=2,
                tree_fragments=self.tree_fragments,
                workers=cache_workers,
            )
            record_chooser = self._record_chooser(
                profile,
                documented_structures=documented_structures,
                separation_scorer=separation_scorer,
                feature_cache=shared_feature_cache,
            )
            judge_records = self._judge_record_source(profile, record_chooser, feature_cache=shared_feature_cache)
            channel_prior_reader = self.channel_prior_reader(profile)
            # Raises FileNotFoundError when the profile has the block `likeness` and it was never fitted.
            natural_likeness = self._natural_likeness(profile)
            # Before the groups: the written group's combined keeper reads the same judge (arm WK).
            fragment_scorer = self._fragment_scorer(profile, judge_records, feature_cache=shared_feature_cache)
            _share_prepared_features(record_chooser, fragment_scorer)
            pool_groups = self._pool_groups(
                profile,
                places,
                documented_structures,
                natural_likeness,
                record_chooser,
                separation_scorer,
                fingerprinters,
                round_trip_window_scorer,
                fragment_scorer,
                feature_cache=shared_feature_cache,
            )
            regioisomer_generator = self._regioisomer_generator(
                profile,
                places,
                fingerprinters,
                fragment_scorer,
                structure_judge,
                feature_cache=shared_feature_cache,
            )
            pubchem_edit_augmenter = self._pubchem_edit_augmenter_factory(
                profile,
                places,
                separation_scorer,
                fingerprinters,
                round_trip_window_scorer,
                fragment_scorer,
                structure_judge,
                feature_cache=shared_feature_cache,
            )
            catalog_analog_bridge = self._catalog_analog_bridge(
                profile,
                fingerprinters,
                round_trip_window_scorer,
                fragment_scorer,
                feature_cache=shared_feature_cache,
            )
            generated_tower_scorer = self._generated_tower_scorer(
                profile, tower_networks, judge_records or (record_chooser.record_source if record_chooser else None)
            )
            pool_scorer = selector_pool_scorer(profile, self.pool_selector_repository)
            table_ranker = self._table_ranker(arm_profile or profile, allow_serving_only=allow_serving_only)
            shared_pubchem_regime = None
            if arm_profile is not None:
                arm_orderer = table_ranker_place(
                    arm_profile, final_orderer(profile, self.pool_selector_repository) or group_limit_orderer
                )
                channel_engine = None
                if shared_fingerprint is not None:
                    view = next(view for view in arm_profile.lists.views if view.name == "channel")
                    data_dir = self.competition_data_repository.data_dir
                    bank = (
                        PublishedFold0.load(published_fold0_directory(data_dir), self.device)
                        if isinstance(shared_fingerprint, PublishedFold0FingerprintBlock)
                        else NativeFingerprintBank.load(
                            data_dir,
                            shared_fingerprint.networks,
                            self.device,
                            views=shared_fingerprint.views,
                            peak_channel=shared_fingerprint.peak_channel,
                        )
                    )
                    channel_engine = SharedPubchemFingerprintView(
                        list_engine(self.connectivity_keyer, arm_orderer, view),
                        bank,
                        fingerprinters.get((FIRST_BLOCK_RADIUS, FIRST_BLOCK_BITS)),
                        self.run_timer,
                    )
                shared_pubchem_regime = ranking_regime(
                    arm_profile, arm_orderer, self.connectivity_keyer, channel_engine=channel_engine
                )
        config = retrieval_config(profile)

        peak_cleaner = PeakCleaner(config.comparison) if config.comparison else None
        with self.run_timer.stage("setup/index-training"):
            spectrum_indexes = self._spectrum_indexes(profile, config, peak_cleaner)
        with self.run_timer.stage("setup/reference-hits"):
            hit_index = reference_hit_index(profile, self.reference_hit_index_repository)
        return RetrievalPipeline(
            self.competition_data_repository,
            SpectrumPreprocessor(config.preprocessing),
            GreedyCosineSimilarity(config.cosine_tolerance),
            spectrum_indexes,
            StructureFingerprinter(),
            self.connectivity_keyer,
            candidate_rule_set(profile.rules.names),
            orderer,
            config,
            fingerprint_predictor,
            places.database_term,
            structure_judge,
            pool_groups,
            peak_cleaner,
            catalog_config=profile.catalog_fingerprint,
            catalog_predictor=catalog_predictor if profile.catalog_fingerprint else None,
            documented_structures=documented_structures,
            natural_likeness=natural_likeness,
            fragment_scorer=fragment_scorer,
            fragment_groups=profile.fragment_judge.share.groups if profile.fragment_judge else (),
            group_limit_orderer=group_limit_orderer,
            pool_scorer=pool_scorer,
            generated_tower_scorer=generated_tower_scorer,
            fingerprint_separation_scorer=separation_scorer,
            table_ranker=table_ranker,
            pubchem_ion_vector=PubchemIonCorrection.load(
                self.competition_data_repository.data_dir,
                profile.pubchem_ion_vector,
                self.round_trip_encoder_repository.weights_path(profile.round_trip.network),
            )
            if profile.pubchem_ion_vector is not None
            else None,
            adduct_spectrum_vote=AdductSpectrumVote.load(
                self.competition_data_repository.data_dir, profile.adduct_spectrum_vote
            )
            if profile.adduct_spectrum_vote
            else None,
            spectral_order=SpectralOrder.load(
                self.competition_data_repository.data_dir,
                profile.spectral_order,
                profile.spectral_source_order,
                profile.natural_fragnet,
            )
            if profile.spectral_order
            else None,
            ranking_regime=ranking_regime(
                profile,
                orderer,
                self.connectivity_keyer,
                hit_index,
                data_dir=self.competition_data_repository.data_dir,
                energy_reader=RoundTripPeakReader(
                    self.competition_data_repository.data_dir, profile.energy_library_rerank, self.device
                )
                if profile.energy_library_rerank
                else None,
                allow_serving_only=allow_serving_only,
                forward_scorer=fragment_scorer,
                forward_member_names=self._fragment_judge_member_names(profile, fragment_scorer),
                rtr_d2z_scorer=(
                    round_trip_window_scorer.nondirect_scorer if round_trip_window_scorer is not None else None
                ),
                base_rte_scorer=(
                    round_trip_window_scorer.round_trip_scorer
                    if round_trip_window_scorer is not None and round_trip_window_scorer.nondirect_scorer is not None
                    else None
                ),
                structure_judge=structure_judge,
            ),
            run_timer=self.run_timer,
            channel_prior_reader=channel_prior_reader,
            shared_pubchem_regime=shared_pubchem_regime,
            final_rank_fusion=final_rank_fusion,
            regioisomer_generator=regioisomer_generator,
            pubchem_edit_augmenter=pubchem_edit_augmenter,
            two_pass_shortlist=bool(profile.two_pass_shortlist),
            catalog_analog_bridge=catalog_analog_bridge,
            dual_arm_stage_a=profile.dual_arm_stage_a,
            dual_arm_arbitrator=profile.dual_arm_arbitrator,
            rtr_d2z_scorer=(
                round_trip_window_scorer.nondirect_scorer if round_trip_window_scorer is not None else None
            ),
            extra_arbitrator_judges=self._extra_arbitrator_judges(profile) or None,
        )

    def _table_ranker(self, profile: PipelineProfile, *, allow_serving_only: bool = False) -> TableRanker | None:
        if profile.table_ranker is None:
            return None
        if self.table_ranker_repository is None:
            raise ValueError(f"the profile names the table ranker {profile.table_ranker.name}, and none is read")
        fitted = self.table_ranker_repository.load(profile.table_ranker.name, allow_serving_only=allow_serving_only)
        # Its column `documentation` was read from one table, or from none: a run must give the same.
        read = (profile.documentation_table or PUBCHEMLITE_TABLE) if profile.reads_documentation else None
        if fitted.documentation_table != read:
            raise ValueError(
                f"the table ranker {profile.table_ranker.name} was fitted with the documentation of "
                f"{fitted.documentation_table or 'no table'}, and a run of the profile reads {read or 'none'}"
            )
        return TableRanker(fitted)

    def fingerprint_separation_scorer(
        self, profile: PipelineProfile
    ) -> FingerprintSeparationScorer | NativeSeparationScorer | None:
        """The profile's separation score alone (the block `fingerprint_separation`), as its pipeline scores with it:
        what `joint separation-parity` compares with a kept column. None without the block."""
        return self._fingerprint_separation_scorer(profile, {})

    def _fingerprint_separation_scorer(
        self, profile: PipelineProfile, fingerprinters: dict[tuple[int, int], StructureFingerprinter]
    ) -> FingerprintSeparationScorer | NativeSeparationScorer | None:
        block = profile.fingerprint_separation
        if block is None:
            return None
        if block.kind == SeparationKind.NATIVE:
            bank = NativeFingerprintBank.load(self.competition_data_repository.data_dir, [block.network], self.device)
            morgan = fingerprinters.get((FIRST_BLOCK_RADIUS, FIRST_BLOCK_BITS))
            return NativeSeparationScorer(bank, packed=partial(pack_structures, morgan=morgan))
        networks = []
        for name in block.member_networks:
            network = self.fingerprint_model_repository.load(name, self.device, local_scoring=False)
            if not network.config.separation_head:
                raise ValueError(
                    f"the block fingerprint_separation names {name}, a fingerprint network without the separation head"
                )
            networks.append(network)
        return fingerprint_separation_scorer(
            networks[0] if len(networks) == 1 else networks,
            self.device,
            fingerprinters,
            self.morgan_pool,
        )

    def _fragment_scorer(
        self,
        profile: PipelineProfile,
        judge_records: SyntheticRecordSource | None = None,
        *,
        feature_cache: FragmentFeatureCache | None = None,
    ) -> FragmentExplanationScorer | ForwardMatchScorer | None:
        block = profile.fragment_judge
        if block is None:
            return None
        if block.predictor is None:
            return FragmentExplanationScorer(block.explanation)
        if block.grid is None:
            match_config = MatchConfig(
                peak_weight_cap=block.peak_weight_cap,
                nondirect_condition_weight=block.nondirect_condition_weight,
            )

            def _member_predictor(name: str, adducts: tuple[str, ...]) -> FragmentGeneratorPredictor:
                network = self.fragment_generator_repository.load(name, self.device, local_scoring=False)
                member_cache = (
                    feature_cache
                    if feature_cache is not None and network.config.max_bonds == feature_cache.max_bonds
                    else None
                )
                return FragmentGeneratorPredictor(
                    network,
                    match_config,
                    self.device,
                    adducts=adducts,
                    feature_limit=GENERATOR_FEATURES,
                    tree_fragments=self.tree_fragments,
                    feature_cache=member_cache,
                )

            members = [
                _member_predictor(name, self.fragment_generator_repository.supported_adducts(name))
                for name in block.member_networks
            ]
            if block.fallback_member_networks:
                covered = {adduct for member in members for adduct in member.adducts}
                for fb_name in block.fallback_member_networks:
                    fallback_adducts = tuple(
                        adduct
                        for adduct in self.fragment_generator_repository.supported_adducts(fb_name)
                        if adduct not in covered
                    )
                    if fallback_adducts:
                        members.append(_member_predictor(fb_name, fallback_adducts))
            predictor = members[0] if len(members) == 1 else MeanSpectrumPredictor(members)
            return ForwardMatchScorer(predictor, match_config, self.run_timer)
        if judge_records is None:
            raise ValueError("a fragment judge with a grid reads synthetic records, and no record source is given")
        match_config = MatchConfig(
            peak_weight_cap=block.peak_weight_cap,
            nondirect_condition_weight=block.nondirect_condition_weight,
        )
        return ForwardMatchScorer(RecordSpectrumPredictor(judge_records), match_config, self.run_timer)

    def _judge_record_source(
        self,
        profile: PipelineProfile,
        record_chooser: RecordMatchChooser | None = None,
        *,
        feature_cache: FragmentFeatureCache | None = None,
    ) -> SyntheticRecordSource | None:
        block = profile.fragment_judge
        if block is None or block.predictor is None or block.grid is None:
            return None
        shared = profile.chooser_records
        if (
            record_chooser is not None
            and shared is not None
            and (shared.network, shared.ensemble, shared.grid, shared.records)
            == (block.network, block.ensemble, block.grid, block.records)
        ):
            return record_chooser.record_source
        return self._record_source(
            block.network,
            block.grid,
            block.records,
            workers=0,
            extra_network_names=block.member_networks[1:],
            feature_cache=feature_cache,
        )

    def _generated_tower_scorer(
        self,
        profile: PipelineProfile,
        tower_networks: Mapping[str, TwoTowerNetwork],
        record_source: SyntheticRecordSource | None,
    ) -> GeneratedTowerScorer | None:
        if profile.generated_tower is None:
            return None
        if record_source is None:
            raise ValueError("the block generated_tower reads synthetic records, and the pipeline makes none")
        (network,) = tower_networks.values()
        return GeneratedTowerScorer(
            RecordSpectrumPredictor(record_source),
            SpectrumPreprocessor(network.config.preprocessing),
            network,
            grid_conditions(record_source.maker.grid),
            self.device,
            self.run_timer,
        )

    def generated_tower_scorer(self, profile: PipelineProfile) -> GeneratedTowerScorer | None:
        """The profile's generated tower alone, on the record source its pipeline would read (the fragment judge's
        with a grid, else the choosers'): what `joint generated-tower-parity` compares with a kept column."""
        record_chooser = self._record_chooser(profile)
        records = self._judge_record_source(profile, record_chooser)
        if records is None and record_chooser is not None:
            records = record_chooser.record_source
        return self._generated_tower_scorer(profile, self._tower_networks(profile), records)

    def _record_source(
        self,
        network_name: str,
        grid: str,
        records: str | None,
        workers: int,
        extra_network_names: tuple[str, ...] = (),
        with_bits: bool = True,
        feature_cache: FragmentFeatureCache | None = None,
    ) -> SyntheticRecordSource:
        return record_source(
            self.fragment_generator_repository,
            self.synthetic_record_repository,
            network_name,
            grid,
            records,
            self.device,
            workers,
            tree_fragments=self.tree_fragments,
            extra_network_names=extra_network_names,
            with_bits=with_bits,
            feature_cache=feature_cache,
        )

    def _record_chooser(
        self,
        profile: PipelineProfile,
        *,
        documented_structures: DocumentedStructures | None = None,
        separation_scorer: BaseStructureScorer | None = None,
        feature_cache: FragmentFeatureCache | None = None,
    ) -> RecordMatchChooser | None:
        block = profile.chooser_records
        if block is None:
            return None
        workers = self.chooser_workers if self.chooser_workers is not None else record_workers()
        gbdt_chooser: GbdtPubchemChooser | None = None
        if profile.pubchem_chooser_model is not None:
            model_path = (
                self.competition_data_repository.data_dir
                / PUBCHEM_CHOOSER_DIRECTORY
                / f"{profile.pubchem_chooser_model}.json"
            )
            gbdt_chooser = GbdtPubchemChooser.load(model_path)
        return RecordMatchChooser(
            self._record_source(
                block.network,
                block.grid,
                block.records,
                workers,
                extra_network_names=block.member_networks[1:],
                with_bits=False,
                feature_cache=feature_cache,
            ),
            MatchConfig(),
            self.run_timer,
            gbdt_chooser=gbdt_chooser,
            documentation_of=(documented_structures.documentation_of if documented_structures is not None else None),
            separation_scorer=separation_scorer if gbdt_chooser is not None else None,
        )

    def fragment_scorer(self, profile: PipelineProfile) -> FragmentExplanationScorer | ForwardMatchScorer | None:
        return self._fragment_scorer(profile, self._judge_record_source(profile))

    def channel_prior_reader(self, profile: PipelineProfile) -> ChannelPriorReader | None:
        block = profile.lists.channel_prior if profile.lists is not None else None
        if block is None:
            return None
        if self.documented_structure_repository.load_mass_window(block.table, 0.0, 0.0).channel_terms is None:
            raise ValueError(
                f"the table {block.table} has no channel terms: build it with build-pubchem-documented-structures "
                "--synonyms --sid-map --lotus"
            )
        return ChannelPriorReader(
            self.documented_structure_repository,
            block.table,
            block.weights,
            profile.pubchem.generator.search_tolerance_ppm,
        )

    def documented_structures(self, profile: PipelineProfile) -> DocumentedStructures | None:
        """The table of documented structures a run of `profile` reads (`profile.reads_documentation`: the block
        `documented`, the block `documentation_rerank` or `pubchem_leader_gate`, or a selector that learned the
        documentation term), which
        gives each pool candidate its documentation; None for a profile that reads none. Raises FileNotFoundError
        when the table was never built."""
        if not profile.reads_documentation:
            return None
        return self.documented_structure_repository.load(profile.documentation_table)

    def _natural_likeness(self, profile: PipelineProfile) -> NaturalLikeness | None:
        if profile.likeness is None:
            return None
        weights, bias, radius = self.natural_likeness_repository.load()
        return NaturalLikeness(StructureFingerprinter(radius, len(weights)), weights, bias)

    def _pool_ranker(self, profile: PipelineProfile) -> BasePoolRanker | None:
        return self.pool_ranker_repository.load(profile.ranker) if profile.ranker else None

    def _fingerprint_predictor(self, profile: PipelineProfile) -> BaseFingerprintPredictor | None:
        if profile.fingerprint is None:
            return None
        network = self.fingerprint_model_repository.load(profile.fingerprint.network, self.device, local_scoring=False)
        return NetworkFingerprintPredictor(network, self.device)

    def structure_scorer(self, profile: PipelineProfile) -> BaseStructureScorer | None:
        if profile.place_scorer("formula_vote") == PlaceScorer.ROUND_TRIP:
            window_scorer = self._round_trip_window_scorer(profile, {})
            return None if window_scorer is None else RoundTripPlaceScorer(window_scorer)
        return self._structure_scorer(profile)

    def _structure_scorer(self, profile: PipelineProfile) -> BaseStructureScorer | None:
        """One towers' scorer, the mean of several towers' scorers, or None without towers."""
        if profile.towers is None:
            return None
        return tower_scorer(self.two_tower_repository, profile.towers.networks, self.device)

    def _tower_networks(self, profile: PipelineProfile) -> dict[str, TwoTowerNetwork]:
        """The towers the profile names, by name, on the builder's device; none without towers."""
        if profile.towers is None:
            return {}
        return {name: self.two_tower_repository.load(name, self.device) for name in profile.towers.networks}

    def _place_inputs(
        self, profile: PipelineProfile
    ) -> tuple[
        dict[str, TwoTowerNetwork],
        dict[tuple[int, int], StructureFingerprinter],
        RoundTripWindowScorer | None,
        PlaceScorers,
    ]:
        """The networks and shared Morgan bits used by the profile's scorer places."""
        tower_networks = self._tower_networks(profile)
        fingerprinters: dict[tuple[int, int], StructureFingerprinter] = {}
        towers_scorer = (
            networks_scorer(tower_networks, self.device, fingerprinters, self.morgan_pool) if tower_networks else None
        )
        round_trip = self._round_trip_window_scorer(profile, fingerprinters)
        return tower_networks, fingerprinters, round_trip, place_scorers(profile, towers_scorer, round_trip)

    def build_pubchem_pull(self, profile: PipelineProfile) -> PubchemGeneratorFactory:
        """Load a profile's PubChem generator without building the library index or the other candidate groups."""
        if profile.pubchem is None:
            raise ValueError("a PubChem pull needs the profile's pubchem block")
        _, fingerprinters, round_trip, places = self._place_inputs(profile)
        config = profile.pubchem.generator
        return self._pubchem_generator_factory(
            profile,
            places,
            self.documented_structures(profile) if config.documented_first else None,
            self._natural_likeness(profile) if profile.likeness and profile.likeness.chooses_pubchem else None,
            self._record_chooser(profile) if config.chooser is not None else None,
            self._fingerprint_separation_scorer(profile, fingerprinters)
            if config.separation_first or profile.keeps_window_fit
            else None,
            round_trip,
        )

    def _structure_judge(self, profile: PipelineProfile) -> BaseStructureJudge | None:
        """The decoder judge of the block `judge`: one release's, or the mean of its ensemble's
        (`src.decoder.ensemble`), each member built from its release as one judge is."""
        if profile.judge is None:
            return None
        judges = [self._release_judge(profile, name) for name in profile.judge.networks]
        return judges[0] if len(judges) == 1 else EnsembleStructureJudge(judges)

    def _release_judge(self, profile: PipelineProfile, name: str) -> BaseStructureJudge:
        """The decoder `name` as a judge, as the profile's precision and analog mode ask."""
        analog_mode = _analog_judge_mode(profile)
        return DecoderStructureJudge(
            self.structure_decoder_repository.load(
                name,
                self.device,
                load_analog_retriever=analog_mode != AnalogJudgeMode.OFF,
                include_analog_smiles=False,
                include_analog_catalog=True,
            ),
            self.device,
            _decoder_precision(profile),
            analog_mode=analog_mode,
            connectivity_keyer=getattr(self, "connectivity_keyer", None),
        )

    def _extra_arbitrator_judges(self, profile: PipelineProfile) -> dict[str, BaseStructureJudge]:
        """Extra echo-free decoder judges (`DualArmArbitratorConfig.extra_judge_networks`) in `AUTO_FP16`."""
        cfg = profile.dual_arm_arbitrator
        if cfg is None or not cfg.extra_judge_networks:
            return {}
        precision = profile.decoder_precision or DecoderPrecision.AUTO_FP16
        judges: dict[str, BaseStructureJudge] = {}
        for alias, name in cfg.extra_judge_networks:
            network = self.structure_decoder_repository.load(
                name,
                self.device,
                load_analog_retriever=False,
                include_analog_smiles=False,
                include_analog_catalog=False,
            )
            judges[alias] = DecoderStructureJudge(
                network,
                self.device,
                precision,
                analog_mode=AnalogJudgeMode.OFF,
                connectivity_keyer=getattr(self, "connectivity_keyer", None),
            )
        return judges

    def _regioisomer_generator(
        self,
        profile: PipelineProfile,
        places: PlaceScorers,
        fingerprinters: dict[tuple[int, int], StructureFingerprinter],
        fragment_scorer: FragmentExplanationScorer | ForwardMatchScorer | None,
        structure_judge: BaseStructureJudge | None,
        *,
        feature_cache: FragmentFeatureCache | None = None,
    ) -> RegioisomerCandidateGenerator | None:
        """Build the guarded 0-Da regioisomer generator, reusing active profile scorers unless overridden."""
        config = profile.regioisomers
        if config is None:
            return None
        if config.precut_network is not None:
            if self.round_trip_encoder_repository is None:
                raise ValueError(
                    "regioisomers.precut_network reads a round-trip encoder: the builder was given no repository"
                )
            network = self.round_trip_encoder_repository.load(config.precut_network, self.device, local_scoring=False)
            shape = (network.config.reader.fingerprint_radius, network.config.fingerprint_size)
            fingerprinters.setdefault(shape, StructureFingerprinter(*shape, morgan_pool=self.morgan_pool))
            precut_scorer: BaseStructureScorer | None = RoundTripPlaceScorer(
                RoundTripWindowScorer(None, RoundTripScorer(fingerprinters[shape], network, self.device))
            )
        else:
            precut_scorer = places.group_term or places.database_term
        if precut_scorer is None:
            raise ValueError("regioisomers requires a structure/round-trip precut scorer")

        if config.forward_network is not None:
            fg_net = self.fragment_generator_repository.load(config.forward_network, self.device, local_scoring=False)
            fg_cache = (
                feature_cache
                if feature_cache is not None and fg_net.config.max_bonds == feature_cache.max_bonds
                else None
            )
            fg_pred = FragmentGeneratorPredictor(
                fg_net,
                MatchConfig(),
                self.device,
                adducts=self.fragment_generator_repository.supported_adducts(config.forward_network),
                feature_limit=GENERATOR_FEATURES,
                tree_fragments=self.tree_fragments,
                feature_cache=fg_cache,
            )
            forward_scorer: FragmentExplanationScorer | ForwardMatchScorer | None = ForwardMatchScorer(
                fg_pred, MatchConfig(), self.run_timer
            )
        else:
            forward_scorer = fragment_scorer

        if config.score_decoder and config.decoder_network is not None:
            decoder_judge: BaseStructureJudge | None = self._release_judge(profile, config.decoder_network)
        else:
            decoder_judge = structure_judge if config.score_decoder else None

        return RegioisomerCandidateGenerator(
            precut_scorer,
            self.connectivity_keyer,
            config,
            forward_scorer=forward_scorer,
            decoder_judge=decoder_judge,
            run_timer=self.run_timer,
        )

    def _pubchem_edit_augmenter_factory(
        self,
        profile: PipelineProfile,
        places: PlaceScorers,
        separation_scorer: BaseStructureScorer | None,
        fingerprinters: dict[tuple[int, int], StructureFingerprinter],
        round_trip_window_scorer: RoundTripWindowScorer | None,
        fragment_scorer: FragmentExplanationScorer | ForwardMatchScorer | None,
        structure_judge: BaseStructureJudge | None,
        *,
        feature_cache: FragmentFeatureCache | None = None,
    ) -> PubchemEditAugmenterFactory | None:
        aug_cfg = profile.pubchem_edit_augmenter
        if aug_cfg is None:
            return None
        guard_cfg = profile.effective_pubchem_edit_augmenter_guard
        assert guard_cfg is not None

        if guard_cfg.precut_network is not None:
            if self.round_trip_encoder_repository is None:
                raise ValueError(
                    "pubchem_edit_augmenter guard.precut_network reads a round-trip encoder: "
                    "the builder was given no repository"
                )
            network = self.round_trip_encoder_repository.load(
                guard_cfg.precut_network, self.device, local_scoring=False
            )
            shape = (network.config.reader.fingerprint_radius, network.config.fingerprint_size)
            fingerprinters.setdefault(shape, StructureFingerprinter(*shape, morgan_pool=self.morgan_pool))
            precut_scorer: BaseStructureScorer | None = RoundTripPlaceScorer(
                RoundTripWindowScorer(None, RoundTripScorer(fingerprinters[shape], network, self.device))
            )
        else:
            precut_scorer = places.group_term or places.database_term
        if precut_scorer is None:
            raise ValueError("pubchem_edit_augmenter requires a structure/round-trip precut scorer")

        if guard_cfg.forward_network is not None:
            fg_net = self.fragment_generator_repository.load(
                guard_cfg.forward_network, self.device, local_scoring=False
            )
            fg_cache = (
                feature_cache
                if feature_cache is not None and fg_net.config.max_bonds == feature_cache.max_bonds
                else None
            )
            fg_pred = FragmentGeneratorPredictor(
                fg_net,
                MatchConfig(),
                self.device,
                adducts=self.fragment_generator_repository.supported_adducts(guard_cfg.forward_network),
                feature_limit=GENERATOR_FEATURES,
                tree_fragments=self.tree_fragments,
                feature_cache=fg_cache,
            )
            forward_scorer: FragmentExplanationScorer | ForwardMatchScorer | None = ForwardMatchScorer(
                fg_pred, MatchConfig(), self.run_timer
            )
        else:
            forward_scorer = fragment_scorer

        if guard_cfg.score_decoder and guard_cfg.decoder_network is not None:
            decoder_judge: BaseStructureJudge | None = self._release_judge(profile, guard_cfg.decoder_network)
        else:
            decoder_judge = structure_judge if guard_cfg.score_decoder else None

        generator_factory = self._build_pubchem_edit_generator_factory(
            aug_cfg.generator,
            precut_scorer,
            separation_scorer,
            fingerprinters,
            round_trip_window_scorer,
            max_products=aug_cfg.max_products_per_parent,
            skip_rescorer=True,
        )
        return PubchemEditAugmenterFactory(
            generator_factory,
            precut_scorer,
            self.connectivity_keyer,
            guard_cfg,
            forward_scorer=forward_scorer,
            decoder_judge=decoder_judge,
            run_timer=self.run_timer,
            max_neutral_mass=aug_cfg.max_neutral_mass,
            max_heavy_atoms=aug_cfg.max_heavy_atoms,
            max_total_products=aug_cfg.max_total_products,
            cosine_precut_k=aug_cfg.cosine_precut_k,
        )

    def _expected_writer_bank_field(self, profile: PipelineProfile, field: str) -> str | None:
        """Resolve `manifest[field]` from any written decoder's analog bank (if present on disk)."""
        if profile.written is None:
            return None
        banks = AnalogBankRepository(self.competition_data_repository.data_dir)
        found: list[str] = []
        for decoder_name in profile.written.networks:
            if not self.structure_decoder_repository.exists(decoder_name):
                continue
            bank_name = self.structure_decoder_repository.analog_bank(decoder_name)
            if bank_name is None or not banks.exists(bank_name):
                continue
            value = banks.manifest(bank_name).get(field)
            if value and value not in found:
                found.append(value)
        if len(found) > 1:
            raise ValueError(
                f"written decoders reference analog banks with conflicting {field} spaces: {tuple(found)!r}"
            )
        return found[0] if found else None

    def _expected_writer_graph_network(self, profile: PipelineProfile) -> str | None:
        """Resolve `manifest["graph_network"]` from any written decoder's analog bank (if present on disk)."""
        return self._expected_writer_bank_field(profile, "graph_network")

    @staticmethod
    def _fragment_judge_member_names(
        profile: PipelineProfile,
        fragment_scorer: FragmentExplanationScorer | ForwardMatchScorer | None,
    ) -> tuple[str, ...] | None:
        block = profile.fragment_judge
        if block is None or not isinstance(fragment_scorer, ForwardMatchScorer):
            return None
        names = list(block.member_networks)
        fallback_names = list(block.fallback_member_networks)
        predictor = fragment_scorer.predictor
        if (
            fallback_names
            and isinstance(predictor, MeanSpectrumPredictor)
            and len(predictor.members) == len(names) + len(fallback_names)
        ):
            names.extend(fallback_names)
        return tuple(names)

    def _catalog_analog_bridge(
        self,
        profile: PipelineProfile,
        fingerprinters: dict[tuple[int, int], StructureFingerprinter],
        round_trip_window_scorer: RoundTripWindowScorer | None,
        fragment_scorer: FragmentExplanationScorer | ForwardMatchScorer | None,
        *,
        feature_cache: FragmentFeatureCache | None = None,
    ) -> CatalogAnalogBridge | None:
        config = profile.catalog_analog_bridge
        if config is None:
            return None
        rte_scorer = round_trip_window_scorer.round_trip_scorer if round_trip_window_scorer is not None else None
        expected_encoder_network = self._expected_writer_bank_field(profile, "encoder_network")
        if (
            rte_scorer is not None
            and profile.round_trip is not None
            and expected_encoder_network is not None
            and profile.round_trip.network != expected_encoder_network
        ):
            raise ValueError(
                f"round_trip.network={profile.round_trip.network!r} does not match analog bank "
                f"encoder_network={expected_encoder_network!r} for catalog_analog_bridge"
            )
        expected_graph_network = self._expected_writer_graph_network(profile)
        if config.graph_network is not None:
            if expected_graph_network is not None and config.graph_network != expected_graph_network:
                raise ValueError(
                    f"catalog_analog_bridge.graph_network={config.graph_network!r} does not match analog bank "
                    f"graph_network={expected_graph_network!r}"
                )
            graph_encoder = self.fragment_generator_repository.load(
                config.graph_network, self.device, local_scoring=False
            ).graph_encoder
        else:
            graph_encoder = graph_encoder_from_fragment_scorer(
                fragment_scorer,
                member_names=self._fragment_judge_member_names(profile, fragment_scorer),
                expected_network=expected_graph_network,
            )
        shape = (2, 4096)
        fp = fingerprinters.setdefault(shape, StructureFingerprinter(*shape, morgan_pool=self.morgan_pool))
        return CatalogAnalogBridge(
            config,
            self.connectivity_keyer,
            fp,
            rte_scorer=rte_scorer,
            graph_encoder=graph_encoder,
            device=self.device,
            feature_cache=feature_cache,
        )

    def _pool_groups(
        self,
        profile: PipelineProfile,
        places: PlaceScorers,
        documented_structures: DocumentedStructures | None,
        natural_likeness: NaturalLikeness | None = None,
        record_chooser: RecordMatchChooser | None = None,
        separation_scorer: BaseStructureScorer | None = None,
        fingerprinters: dict[tuple[int, int], StructureFingerprinter] | None = None,
        round_trip_window_scorer: RoundTripWindowScorer | None = None,
        fragment_scorer: BaseStructureScorer | None = None,
        *,
        feature_cache: FragmentFeatureCache | None = None,
    ) -> list[PoolGroup]:
        groups = []
        for config in profile.pool_groups:
            if config.name == PoolGroupName.DOCUMENTED:
                factory = DocumentedGeneratorFactory(
                    documented_structures, places.database_term, profile.documented.generator
                )
                groups.append(PoolGroup(factory, config))
            elif config.name == PoolGroupName.PUBCHEM:
                factory = self._pubchem_generator_factory(
                    profile,
                    places,
                    documented_structures,
                    natural_likeness,
                    record_chooser,
                    separation_scorer,
                    round_trip_window_scorer,
                )
                groups.append(PoolGroup(factory, config))
            elif config.name == PoolGroupName.PUBCHEM_EDITS:
                factory = self._pubchem_edit_generator_factory(
                    profile,
                    places.group_term,
                    separation_scorer,
                    {} if fingerprinters is None else fingerprinters,
                    round_trip_window_scorer,
                )
                groups.append(PoolGroup(factory, config))
            elif config.name == PoolGroupName.EDITS:
                factory = self._edit_generator_factory(
                    profile,
                    places.edit_parents,
                    record_chooser,
                    places.group_term,
                    virtual_product_scorer(profile, places.edit_parents),
                    separation_scorer,
                )
                groups.append(PoolGroup(factory, config))
            elif config.name == PoolGroupName.WRITTEN:
                shared = {} if fingerprinters is None else fingerprinters
                factory = self._written_generator_factory(
                    profile,
                    places.group_term,
                    record_chooser,
                    places.formula_vote,
                    shared,
                    self._combined_keeper_scorers(
                        profile,
                        shared,
                        fragment_scorer,
                        separation_scorer,
                        round_trip_window_scorer,
                        feature_cache=feature_cache,
                    ),
                )
                groups.append(PoolGroup(factory, config))
        return groups

    def _edit_generator_factory(
        self,
        profile: PipelineProfile,
        structure_scorer: BaseStructureScorer | None,
        record_chooser: RecordMatchChooser | None = None,
        product_scorer: BaseStructureScorer | None = None,
        virtual_product_parents: RoundTripPlaceScorer | None = None,
        separation_scorer: BaseStructureScorer | None = None,
    ) -> EditGeneratorFactory:
        """`structure_scorer` chooses the parents and `product_scorer` (None: the same) scores the products. Raises
        FileNotFoundError when the edit generator reads parents from PubChem and its table is missing."""
        config = profile.edits.generator
        pubchem = None
        if config.pubchem_parent_tolerance_ppm is not None:
            pubchem = self.pubchem_structure_repository
            if not pubchem.exists():
                raise FileNotFoundError(
                    f"no PubChem structures at {pubchem.path} for the edit generator's parents: "
                    "run build-pubchem-database first"
                )
        parent_ranker: CompositeEditParentRanker | None = None
        if profile.edit_parent_ranker_model is not None:
            model_path = (
                self.competition_data_repository.data_dir
                / EDIT_PARENT_RANKERS_DIRECTORY
                / f"{profile.edit_parent_ranker_model}.json"
            )
            parent_ranker = CompositeEditParentRanker.load(model_path, device=self.device)
        return EditGeneratorFactory(
            pubchem,
            StructureEditor(),
            structure_scorer,
            config,
            record_chooser if config.parent_chooser is not None else None,
            self.run_timer,
            product_scorer,
            virtual_product_parents,
            parent_ranker,
            separation_scorer if isinstance(separation_scorer, FingerprintSeparationScorer) else None,
        )

    def _pubchem_generator_factory(
        self,
        profile: PipelineProfile,
        places: PlaceScorers,
        documented_structures: DocumentedStructures | None,
        natural_likeness: NaturalLikeness | None,
        record_chooser: RecordMatchChooser | None,
        separation_scorer: BaseStructureScorer | None,
        round_trip: RoundTripWindowScorer | None,
    ) -> PubchemGeneratorFactory:
        if not self.pubchem_structure_repository.exists():
            raise FileNotFoundError(
                f"no PubChem structures at {self.pubchem_structure_repository.path}: run build-pubchem-database first"
            )
        config = profile.pubchem.generator
        window_fit = profile.keeps_window_fit
        chooses = profile.likeness is not None and profile.likeness.chooses_pubchem
        window_scorer = NaturalLikenessScorer(natural_likeness) if chooses else places.pubchem_window
        term_scorer = None if chooses or places.group_term is places.pubchem_window else places.group_term
        return PubchemGeneratorFactory(
            self.pubchem_structure_repository,
            window_scorer,
            config,
            record_chooser if config.chooser is not None else None,
            self.run_timer,
            separation_scorer if config.separation_first or window_fit else None,
            documented_structures if config.documented_first else None,
            window_fit,
            round_trip if config.round_trip_first else None,
            term_scorer,
            PubchemWindowAdmission(config.admission, self.competition_data_repository.data_dir, self.connectivity_keyer)
            if config.admission is not None
            else None,
        )

    def _round_trip_window_scorer(
        self, profile: PipelineProfile, fingerprinters: dict[tuple[int, int], StructureFingerprinter]
    ) -> RoundTripWindowScorer | None:
        block = profile.round_trip
        if block is None:
            return None
        if self.round_trip_encoder_repository is None:
            raise ValueError("the block round_trip reads a round-trip encoder: the builder was given no repository")
        network = self.round_trip_encoder_repository.load(block.network, self.device, local_scoring=False)
        shape = (network.config.reader.fingerprint_radius, network.config.fingerprint_size)
        fingerprinters.setdefault(shape, StructureFingerprinter(*shape, morgan_pool=self.morgan_pool))
        if block.fragments is not None:
            fragments = self.derivative_fragments_repository
            if fragments is None:
                raise ValueError("the block round_trip reads stored fragments: the builder was given no repository")
            if fragments.manifest(block.fragments)["rows"] != self.pubchem_structure_repository.structure_count():
                raise ValueError(f"the fragments {block.fragments} do not hold a row for each of PubChem's structures")
        rescorer = None
        if block.rescore_network is not None:
            second = self.round_trip_encoder_repository.load(block.rescore_network, self.device, local_scoring=False)
            second_shape = (second.config.reader.fingerprint_radius, second.config.fingerprint_size)
            fingerprinters.setdefault(second_shape, StructureFingerprinter(*second_shape, morgan_pool=self.morgan_pool))
            rescorer = RoundTripScorer(fingerprinters[second_shape], second, self.device)
        direct_blend_scorer = None
        if block.direct_blend_network is not None:
            blend = self.round_trip_encoder_repository.load(
                block.direct_blend_network, self.device, local_scoring=False
            )
            blend_shape = (blend.config.reader.fingerprint_radius, blend.config.fingerprint_size)
            fingerprinters.setdefault(blend_shape, StructureFingerprinter(*blend_shape, morgan_pool=self.morgan_pool))
            direct_blend_scorer = RoundTripScorer(fingerprinters[blend_shape], blend, self.device)
        nondirect_scorer: RoundTripScorer | MeanRoundTripScorer | None = None
        if block.nondirect_networks:
            nd_scorers = []
            for nd_name in block.nondirect_networks:
                nondirect = self.round_trip_encoder_repository.load(nd_name, self.device, local_scoring=False)
                nondirect_shape = (nondirect.config.reader.fingerprint_radius, nondirect.config.fingerprint_size)
                fingerprinters.setdefault(
                    nondirect_shape, StructureFingerprinter(*nondirect_shape, morgan_pool=self.morgan_pool)
                )
                nd_scorers.append(RoundTripScorer(fingerprinters[nondirect_shape], nondirect, self.device))
            nondirect_scorer = nd_scorers[0] if len(nd_scorers) == 1 else MeanRoundTripScorer(nd_scorers)
        scorer = RoundTripScorer(fingerprinters[shape], network, self.device)
        rich = (
            RichRoundTripAdmission(
                self.competition_data_repository.data_dir,
                block.rich_admission,
                block.network,
                self.round_trip_encoder_repository.weights_path(block.network),
                scorer,
            )
            if block.rich_admission is not None
            else None
        )
        return RoundTripWindowScorer(
            self.derivative_fragments_repository,
            scorer,
            rescorer,
            self.run_timer,
            block.fragments,
            block.rescore_first,
            rich,
            direct_blend_scorer=direct_blend_scorer,
            direct_blend_weight=block.direct_blend_weight,
            nondirect_scorer=nondirect_scorer,
            per_spectrum_routing=bool(block.per_spectrum_routing),
            nondirect_scan_weight=1.0 if block.nondirect_scan_weight is None else block.nondirect_scan_weight,
        )

    def _pubchem_edit_generator_factory(
        self,
        profile: PipelineProfile,
        structure_scorer: BaseStructureScorer | None,
        separation_scorer: BaseStructureScorer | None,
        fingerprinters: dict[tuple[int, int], StructureFingerprinter],
        round_trip_window_scorer: RoundTripWindowScorer | None = None,
    ) -> PubchemEditGeneratorFactory:
        return self._build_pubchem_edit_generator_factory(
            profile.pubchem_edits.generator,
            structure_scorer,
            separation_scorer,
            fingerprinters,
            round_trip_window_scorer,
        )

    def _build_pubchem_edit_generator_factory(
        self,
        config,
        structure_scorer: BaseStructureScorer | None,
        separation_scorer: BaseStructureScorer | None,
        fingerprinters: dict[tuple[int, int], StructureFingerprinter],
        round_trip_window_scorer: RoundTripWindowScorer | None = None,
        *,
        max_products: int = 200,
        skip_rescorer: bool = False,
    ) -> PubchemEditGeneratorFactory:
        if not self.pubchem_structure_repository.exists():
            raise FileNotFoundError(
                f"no PubChem structures at {self.pubchem_structure_repository.path} for PubChem's parents by window: "
                "run build-pubchem-database first"
            )
        stored_bits_reader: StoredBitsReader | None = None
        if config.window_order == WindowOrder.SEPARATION:
            window_scorer = separation_scorer
        elif config.window_order == WindowOrder.ROUND_TRIP:
            window_scorer = round_trip_window_scorer
            if (
                config.stored_bits is not None
                and self.derivative_bits_repository is not None
                and self.derivative_bits_repository.has_manifest(config.stored_bits)
            ):
                stored_bits_reader = StoredBitsReader(self.derivative_bits_repository, config.stored_bits)
        else:
            network = self.fingerprint_model_repository.load(config.network, self.device, local_scoring=False)
            shape = (network.config.fingerprint_radius, network.config.fingerprint_size)
            fingerprinters.setdefault(shape, StructureFingerprinter(*shape, morgan_pool=self.morgan_pool))
            window_scorer = FingerprintTanimotoScorer(
                fingerprinters[shape], NetworkFingerprintPredictor(network, self.device), network.config.adducts
            )
        formula_cut = None
        if config.formula_window_ppm is not None:
            formula_cut = ParentFormulaCut(
                FormulaEnumerator(FormulaEnumerationConfig()),
                config.formula_window_ppm,
            )
        return PubchemEditGeneratorFactory(
            self.pubchem_structure_repository,
            StructureEditor(max_products=max_products),
            window_scorer,
            structure_scorer,
            config,
            formula_cut,
            self.run_timer,
            stored_bits_reader,
            skip_rescorer=skip_rescorer,
        )

    def _written_generator_factory(
        self,
        profile: PipelineProfile,
        structure_scorer: BaseStructureScorer | None,
        record_chooser: RecordMatchChooser | None = None,
        vote_scorer: BaseStructureScorer | None = None,
        fingerprinters: dict[tuple[int, int], StructureFingerprinter] | None = None,
        combined_signals: Sequence[BaseStructureScorer] = (),
    ) -> BaseCandidateGeneratorFactory:
        if profile.written.silent:
            return SilentGeneratorFactory()
        base_names = profile.written.base_networks
        base_writers = [self._release_writer(profile, name) for name in base_names]
        writer_cfg = profile.written.writer
        structure_writer: BaseStructureWriter = (
            base_writers[0]
            if len(base_writers) == 1
            else EnsembleStructureWriter(
                base_writers,
                base_names,
                pooling=writer_cfg.ensemble_pooling,
                temperature=writer_cfg.ensemble_temperature,
                rrf_k=writer_cfg.ensemble_rrf_k,
            )
        )
        nondirect_structure_writer: BaseStructureWriter | None = None
        if profile.written.nondirect_only_network is not None:
            nd_name = profile.written.nondirect_only_network
            nd_writer = self._release_writer(profile, nd_name)
            nondirect_structure_writer = EnsembleStructureWriter(
                [*base_writers, nd_writer],
                (*base_names, nd_name),
                pooling=writer_cfg.ensemble_pooling,
                temperature=writer_cfg.ensemble_temperature,
                rrf_k=writer_cfg.ensemble_rrf_k,
            )
        rules = profile.written.generator.formula_rules
        if rules is not None and rules.pubchem_weight > 0 and not self.pubchem_structure_repository.exists():
            raise FileNotFoundError(
                f"no PubChem structures at {self.pubchem_structure_repository.path} for the formula selector's prior: "
                "run build-pubchem-database first"
            )
        if profile.written.generator.mass_formulas is not None and self.formula_count_repository is None:
            raise ValueError("the written group takes its formulas from the mass and the builder has no formula counts")
        learned = profile.written.generator.learned_formulas
        if learned is not None and self.formula_ranker_repository is not None:
            refuse_vote_mismatch(self.formula_ranker_repository.load(learned.ranker), profile, learned.ranker)
        formula_selectors = formula_selector_factory(
            self.pubchem_structure_repository,
            self.formula_count_repository,
            vote_scorer or structure_scorer,
            candidate_rule_set(profile.rules.names),
            profile.written.generator,
            self.formula_ranker_repository,
        )
        fingerprint_scorer = None
        fingerprint_keep = profile.written.generator.fingerprint_keep
        if fingerprint_keep is not None:
            path = native_fingerprint_directory(self.competition_data_repository.data_dir, fingerprint_keep)
            fingerprint_scorer = WrittenFingerprintScorer(SpectralResidualModel.load(path, self.device))
        return WrittenGeneratorFactory(
            structure_writer,
            formula_selectors,
            structure_scorer,
            profile.written.generator,
            self.run_timer,
            record_chooser if profile.written.generator.chooser is not None else None,
            self._keeper_scorer(profile, {} if fingerprinters is None else fingerprinters),
            fingerprint_scorer,
            combined_signals,
            nondirect_structure_writer=nondirect_structure_writer,
        )

    def combined_keeper_scorers(self, profile: PipelineProfile) -> tuple[BaseStructureScorer, ...]:
        """The written group's combined keeper's three scorers (arm WK), as a run of `profile` builds them: what
        `writer-keeper score` reads. Empty without the keeper."""
        fingerprinters: dict[tuple[int, int], StructureFingerprinter] = {}
        judge = self.fragment_scorer(profile) if profile.fragment_judge is not None else None
        separation = self._fingerprint_separation_scorer(profile, fingerprinters)
        round_trip = self._round_trip_window_scorer(profile, fingerprinters)
        return self._combined_keeper_scorers(profile, fingerprinters, judge, separation, round_trip)

    def _combined_keeper_scorers(
        self,
        profile: PipelineProfile,
        fingerprinters: dict[tuple[int, int], StructureFingerprinter],
        fragment_scorer: BaseStructureScorer | None = None,
        separation_scorer: BaseStructureScorer | None = None,
        round_trip_window_scorer: RoundTripWindowScorer | None = None,
        *,
        feature_cache: FragmentFeatureCache | None = None,
    ) -> tuple[BaseStructureScorer, ...]:
        keep = profile.written.generator.combined_keep if profile.written is not None else None
        if keep is None or profile.written.silent:
            return ()
        judge = fragment_scorer if profile.fragment_judge is not None else None
        if judge is None:
            network = self.fragment_generator_repository.load(keep.judge, self.device, local_scoring=False)
            keep_cache = (
                feature_cache
                if feature_cache is not None and network.config.max_bonds == feature_cache.max_bonds
                else None
            )
            predictor = FragmentGeneratorPredictor(
                network,
                MatchConfig(),
                self.device,
                adducts=self.fragment_generator_repository.supported_adducts(keep.judge),
                feature_limit=GENERATOR_FEATURES,
                tree_fragments=self.tree_fragments,
                feature_cache=keep_cache,
            )
            judge = ForwardMatchScorer(predictor, MatchConfig(), self.run_timer)
        if round_trip_window_scorer is not None:
            encoder_scorer: BaseStructureScorer = _CombinedRoundTripScorer(round_trip_window_scorer)
        else:
            if self.round_trip_encoder_repository is None:
                raise ValueError("the combined keeper reads a round-trip encoder: the builder was given no repository")
            encoder = self.round_trip_encoder_repository.load(keep.encoder, self.device, local_scoring=False)
            shape = (encoder.config.reader.fingerprint_radius, encoder.config.fingerprint_size)
            fingerprinters.setdefault(shape, StructureFingerprinter(*shape, morgan_pool=self.morgan_pool))
            encoder_scorer = RoundTripScorer(fingerprinters[shape], encoder, self.device, with_leg=True)
        separation = separation_scorer if profile.fingerprint_separation is not None else None
        if separation is None:
            network = self.fingerprint_model_repository.load(keep.fingerprint, self.device, local_scoring=False)
            if not network.config.separation_head:
                raise ValueError(f"the combined keeper's {keep.fingerprint} has no separation head")
            separation = fingerprint_separation_scorer(network, self.device, fingerprinters, self.morgan_pool)
        return judge, encoder_scorer, separation

    def _release_writer(self, profile: PipelineProfile, name: str) -> BaseStructureWriter:
        """The decoder `name` as a writer, with its own table of connections and the block's writer settings. Raises
        FileNotFoundError when the table was never built (`decoder connections NAME`)."""
        bank_name = (
            self.structure_decoder_repository.analog_bank(name)
            if self.structure_decoder_repository.exists(name)
            else None
        )
        include_catalog = (
            True
            if bank_name is None
            else analog_bank_needs_catalog(profile, self.structure_decoder_repository, bank_name)
        )
        return DecoderStructureWriter(
            self.structure_decoder_repository.load(
                name,
                self.device,
                include_analog_smiles=False,
                include_analog_catalog=include_catalog,
            ),
            self.structure_decoder_repository.connections(name),
            self.device,
            profile.written.writer,
            _decoder_precision(profile),
            self.run_timer,
            peak_weight_readings=bool(profile.written.generator.peak_weight_readings),
        )

    def _keeper_scorer(
        self, profile: PipelineProfile, fingerprinters: dict[tuple[int, int], StructureFingerprinter]
    ) -> RoundTripScorer | None:
        keeper = profile.written.generator.encoder_keep
        if keeper is None:
            return None
        if self.round_trip_encoder_repository is None:
            raise ValueError(
                "the written group's keeper reads a round-trip encoder: the builder was given no repository"
            )
        network = self.round_trip_encoder_repository.load(keeper.network, self.device, local_scoring=False)
        shape = (network.config.reader.fingerprint_radius, network.config.fingerprint_size)
        fingerprinters.setdefault(shape, StructureFingerprinter(*shape, morgan_pool=self.morgan_pool))
        scorer = RoundTripScorer(fingerprinters[shape], network, self.device)
        if not scorer.has_leg:
            raise ValueError(
                f"the written group's keeper {keeper.network} has no fragment leg: its score is the cosine alone"
            )
        return scorer

    def _spectrum_indexes(
        self, profile: PipelineProfile, config: RetrievalConfig, peak_cleaner: PeakCleaner | None
    ) -> list[BaseSpectrumIndex]:
        encoder = profile.analogs.encoder
        # Loaded before either index is built: a wrong name fails at once.
        encoder_network = self.spectrum_encoder_repository.load(encoder.network, self.device) if encoder else None
        spectrum_indexes: list[BaseSpectrumIndex] = []
        if profile.analogs.searches_the_binned_index:
            logger.info("Building the binned spectrum index over the training spectra")
            spectrum_indexes.append(comparison_index(self.competition_data_repository, profile, config, peak_cleaner))
        if encoder_network is not None:
            logger.info("Embedding the training spectra for the embedding index")
            embedding_index = build_embedding_spectrum_index(
                self.competition_data_repository.iter_training_peak_batches(),
                NetworkSpectrumEncoder(encoder_network, self.device),
                TEST_ADDUCTS,
                self.device,
                config.embedding_index,
            )
            logger.info("The embedding index holds %d spectra", embedding_index.spectrum_count)
            spectrum_indexes.append(embedding_index)
        return spectrum_indexes


def _share_prepared_features(
    record_chooser: RecordMatchChooser | None,
    fragment_scorer: FragmentExplanationScorer | ForwardMatchScorer | None,
) -> None:
    """Reuse `CandidateFeatures` already computed by `RecordMaker`'s `StructurePreparer` (in `pubchem/chosen`) when
    `pool/fragment-judge` runs an ungridded `FragmentGeneratorPredictor` / `MeanSpectrumPredictor` with matching
    `max_bonds` and `max_atoms`. Bounded by the predictor's existing `GENERATOR_FEATURES` LRU cap (zero extra RAM)."""
    if record_chooser is None or not isinstance(fragment_scorer, ForwardMatchScorer):
        return
    predictor = fragment_scorer.predictor
    if isinstance(predictor, FragmentGeneratorPredictor):
        max_bonds = predictor.network.config.max_bonds
        pred_cache = getattr(predictor, "_feature_cache", None)
    elif isinstance(predictor, MeanSpectrumPredictor):
        max_bonds = predictor.members[0].network.config.max_bonds
        pred_cache = getattr(predictor.members[0], "_feature_cache", None)
    else:
        return
    maker = record_chooser.record_source.maker
    if pred_cache is not None and getattr(maker, "feature_cache", None) is pred_cache:
        return
    if maker.preparer.max_bonds == max_bonds and maker.preparer.max_atoms == MAX_ATOMS:
        maker.on_prepared = predictor.remember_prepared


def data_dir_pipeline_builder(
    competition_data_repository: CompetitionDataRepository,
    data_dir: Path,
    connectivity_keyer: ConnectivityKeyer,
    device: torch.device,
    run_timer: RunTimer = NO_TIMER,
    morgan_pool: MorganWorkerPool | None = None,
    tree_fragments: bool = False,
) -> RetrievalPipelineBuilder:
    return RetrievalPipelineBuilder(
        competition_data_repository,
        FingerprintModelRepository(data_dir),
        SpectrumEncoderRepository(data_dir),
        TwoTowerRepository(data_dir),
        StructureDecoderRepository(data_dir),
        FragmentGeneratorRepository(data_dir),
        SyntheticRecordRepository(data_dir),
        PoolRankerRepository(data_dir),
        PubchemStructureRepository(data_dir),
        DocumentedStructureRepository(data_dir),
        NaturalLikenessRepository(data_dir),
        connectivity_keyer,
        device,
        pool_selector_repository=PoolSelectorRepository(data_dir),
        formula_count_repository=FormulaCountRepository(data_dir),
        table_ranker_repository=TableRankerRepository(data_dir),
        formula_ranker_repository=FormulaRankerRepository(data_dir),
        morgan_pool=morgan_pool,
        run_timer=run_timer,
        round_trip_encoder_repository=RoundTripEncoderRepository(data_dir),
        derivative_fragments_repository=DerivativeFragmentsRepository(data_dir),
        derivative_bits_repository=DerivativeBitsRepository(data_dir),
        reference_hit_index_repository=ReferenceHitIndexRepository(data_dir),
        tree_fragments=tree_fragments,
    )


def record_source(
    fragment_generator_repository: FragmentGeneratorRepository,
    synthetic_record_repository: SyntheticRecordRepository,
    network_name: str,
    grid: str,
    records: str | None,
    device: torch.device,
    workers: int,
    local_scoring: bool = False,
    tree_fragments: bool = False,
    extra_network_names: tuple[str, ...] = (),
    with_bits: bool = True,
    feature_cache: FragmentFeatureCache | None = None,
) -> SyntheticRecordSource:
    """A record source of the generator `network_name` (and any `extra_network_names` ensemble members) at the grid
    `grid`: the store `records`'s records, or none, and a maker for the rest on `device`, with `workers` processes
    reading structures. With `local_scoring` a store or a network trained on everything is refused. With
    `tree_fragments` the maker's preparer cuts fragment sets from one spanning tree: the same records. With
    `with_bits=False` skips Morgan fingerprint extraction when records are consumed only at run time."""
    all_names = (network_name, *extra_network_names)
    network = fragment_generator_repository.load(network_name, device, local_scoring=local_scoring)
    extra_networks = tuple(
        fragment_generator_repository.load(name, device, local_scoring=local_scoring) for name in extra_network_names
    )
    member_adducts = tuple(fragment_generator_repository.supported_adducts(name) for name in all_names)
    preparer = StructurePreparer(
        StructureFingerprinter(2, FINGERPRINT_BITS, cache_size=0),
        GRIDS[grid],
        MatchConfig(),
        network.config.max_bonds,
        channel_losses=network.config.channel_losses,
        tree_fragments=tree_fragments,
        with_bits=with_bits,
    )
    store = synthetic_record_repository.store(records, local_scoring=local_scoring) if records else None
    return SyntheticRecordSource(
        store,
        RecordMaker(
            network,
            preparer,
            device,
            workers=workers,
            extra_networks=extra_networks,
            member_adducts=member_adducts,
            feature_cache=feature_cache,
        ),
    )


def tower_scorer(
    two_tower_repository: TwoTowerRepository, networks: tuple[str, ...], device: torch.device
) -> BaseStructureScorer:
    """One towers' scorer, or the mean of several towers' scorers, on `device`."""
    return networks_scorer({name: two_tower_repository.load(name, device) for name in networks}, device)


def networks_scorer(
    networks: Mapping[str, TwoTowerNetwork],
    device: torch.device,
    fingerprinters: dict[tuple[int, int], StructureFingerprinter] | None = None,
    morgan_pool: MorganWorkerPool | None = None,
) -> BaseStructureScorer:
    """One towers' scorer of loaded `networks`, or the mean of several towers' scorers, on `device`. `fingerprinters`:
    the fingerprinters by shape (radius, size) to share with other scorers; a shape not among them is added, with
    `morgan_pool` for its large batches."""
    # Towers of one fingerprint share a fingerprinter: a candidate's fingerprint is then computed once.
    fingerprinters = {} if fingerprinters is None else fingerprinters
    scorers = []
    for network in networks.values():
        shape = (network.config.fingerprint_radius, network.config.fingerprint_size)
        fingerprinters.setdefault(shape, StructureFingerprinter(*shape, morgan_pool=morgan_pool))
        scorers.append(TwoTowerScorer(fingerprinters[shape], network, device))
    return scorers[0] if len(scorers) == 1 else MeanStructureScorer(scorers)


def fingerprint_separation_scorer(
    network: AnyFingerprintNetwork | Sequence[AnyFingerprintNetwork],
    device: torch.device,
    fingerprinters: dict[tuple[int, int], StructureFingerprinter] | None = None,
    morgan_pool: MorganWorkerPool | None = None,
) -> FingerprintSeparationScorer:
    networks = [network] if not isinstance(network, Sequence) else list(network)
    if not networks:
        raise ValueError("fingerprint_separation_scorer requires at least one network")
    primary = networks[0]
    shape = (primary.config.fingerprint_radius, primary.config.fingerprint_size)
    fingerprinters = {} if fingerprinters is None else fingerprinters
    if shape not in fingerprinters:
        fingerprinters[shape] = StructureFingerprinter(*shape, morgan_pool=morgan_pool)
    predictors = [NetworkFingerprintPredictor(member, device) for member in networks]
    predictor: NetworkFingerprintPredictor | EnsembleFingerprintPredictor = (
        predictors[0] if len(predictors) == 1 else EnsembleFingerprintPredictor(predictors)
    )
    return FingerprintSeparationScorer(fingerprinters[shape], predictor, primary.config.adducts)


def comparison_index(
    repository: CompetitionDataRepository,
    profile: PipelineProfile,
    config: RetrievalConfig,
    peak_cleaner: PeakCleaner | None,
    *,
    rows: np.ndarray | None = None,
) -> BaseSpectrumIndex:
    """Build an adduct-specific index with the same binning and optional peak rescoring on either library."""
    batches = (
        repository.iter_training_peak_batches()
        if rows is None
        else repository.iter_selected_training_peak_batches(rows)
    )
    rescoring = profile.analogs.rescoring
    collector = LibraryPeaksCollector(config.preprocessing, TEST_ADDUCTS, peak_cleaner) if rescoring else None

    index = build_binned_spectrum_index(
        batches, SpectrumBinner(config.preprocessing, config.index, peak_cleaner), TEST_ADDUCTS, collector
    )
    logger.info("The binned index of %s holds %d spectra", repository.train_path, index.spectrum_count)
    if rescoring is None or collector is None:
        return index
    logger.info("Rescoring the best %d hits per query by %s", rescoring.searched, rescoring.similarity.value)
    return RescoredSpectrumIndex(
        index,
        PeakHitSimilarity(
            collector.collected(), hit_similarity(rescoring.similarity, config.cosine_tolerance), peak_cleaner
        ),
        rescoring,
    )


def reference_hit_index(
    profile: PipelineProfile, reference_hit_index_repository: ReferenceHitIndexRepository | None
) -> ReferenceHitIndex | None:
    stage = profile.reference_hit_stage
    if stage is None:
        return None
    if reference_hit_index_repository is None:
        raise ValueError(
            f"the profile's stage {stage.kind} reads the references {', '.join(stage.references)}, and no reference "
            "index is read"
        )
    rows, counts = reference_hit_index_repository.rows(stage.references, stage.label_conflicts, stage.leave_out_held)
    for library, counted in counts.items():
        logger.info(
            "The stage %s reads %s: %s", stage.kind, library, ", ".join(f"{name} {n}" for name, n in counted.items())
        )
    comparison = profile.spectra.comparison
    return ReferenceHitIndex(
        rows,
        SpectrumPreprocessor(profile.spectra.preprocessing),
        PeakCleaner(comparison) if comparison else None,
        profile.spectra.cosine_tolerance,
    )


def ranking_regime(
    profile: PipelineProfile,
    our_orderer: BasePoolOrderer,
    connectivity_keyer: ConnectivityKeyer,
    reference_hit_index: ReferenceHitIndex | None = None,
    *,
    data_dir: Path | None = None,
    energy_reader: RoundTripPeakReader | None = None,
    allow_serving_only: bool = False,
    channel_engine: SharedPubchemFingerprintView | None = None,
    forward_scorer=None,
    forward_member_names: Sequence[str] | None = None,
    rtr_d2z_scorer=None,
    base_rte_scorer=None,
    structure_judge=None,
) -> RankingRegime:
    final_stages = [
        ranking_stage(connectivity_keyer, config, reference_hit_index)
        for config in (profile.documentation_rerank, profile.pubchem_leader_gate, *(profile.final_stages or ()))
        if config is not None
    ]
    if profile.energy_library_rerank and energy_reader is None:
        raise ValueError("This profile needs its measured reference library and energy reader for ranking")
    if profile.selector_rank_correction:
        if data_dir is None:
            raise ValueError("The data directory is required to load the fitted selector rank correction")
        fitted = SelectorRankCorrectionRepository(data_dir).load(
            profile.selector_rank_correction, allow_serving_only=allow_serving_only
        )
        kind = profile.fingerprint_separation.kind if profile.fingerprint_separation is not None else None
        if "fingerprint_separation_score" in fitted.evidence and fitted.separation_kind != kind:
            read = _separation_text(fitted.separation_kind)
            raise ValueError(
                f"the rank correction {profile.selector_rank_correction} read {read} in fingerprint_separation_score, "
                f"and the profile's block computes {_separation_text(kind)}"
            )
        downstream = profile.b_downstream
        if downstream is not None and (
            PoolSelectorRepository(data_dir).content_hash(profile.selector.name) != downstream.selector_sha256
            or SelectorRankCorrectionRepository(data_dir).content_hash(profile.selector_rank_correction)
            != downstream.correction_sha256
        ):
            raise ValueError("B downstream calibration was fitted against different selector or correction assets")
        if (
            fitted.evidence_set in (WIDE_V3_SETS | WIDE_V4_FAMILY_SETS | WIDE_V5_SETS)
            and not profile.reads_documentation
        ):
            raise ValueError(
                f"the rank correction {profile.selector_rank_correction} ({fitted.evidence_set}) reads candidate "
                "documentation, so the profile must load a documentation table"
            )
        is_wide_v6 = fitted.evidence_set in WIDE_V6_SETS
        if profile.dual_arm_arbitrator is not None and not is_wide_v6:
            raise ValueError("dual_arm_arbitrator requires a selector_rank_correction with evidence_set='wide-v6'")
        if is_wide_v6 and fitted.wide_v6 is None:
            raise ValueError(
                f"the rank correction {profile.selector_rank_correction} has evidence_set='wide-v6' but no wide_v6 spec"
            )
        if fitted.evidence_set in WIDE_V4_5_SETS or (
            is_wide_v6 and fitted.wide_v6 is not None and fitted.wide_v6.requires_analog_max
        ):
            max_cfg = profile.analog_max or AnalogMaxConfig()
            max_cfg.shared_hit_depth(profile.analogs.rescoring, profile.analogs.generator.hits)
        is_wide_composite = fitted.evidence_set in WIDE_COMPOSITE_SETS
        is_wide_v5 = fitted.evidence_set in WIDE_V5_SETS
        final_stages.append(
            SelectorRankCorrectionStage(
                connectivity_keyer,
                fitted.model(),
                fitted.training_keys,
                fitted.evidence,
                downstream,
                evidence_set=fitted.evidence_set,
                models=fitted.models(),
                shortlist_depth=fitted.shortlist_depth,
                composite_spec=fitted.composite,
                composite_v5_spec=fitted.composite_v5,
                wide_v6_spec=fitted.wide_v6,
                selector_orderer=our_orderer if is_wide_composite else None,
                forward_scorer=forward_scorer if is_wide_composite else None,
                forward_member_names=forward_member_names if is_wide_composite else None,
                rtr_d2z_scorer=rtr_d2z_scorer if is_wide_composite else None,
                base_rte_scorer=base_rte_scorer if is_wide_composite else None,
                structure_judge=structure_judge if (is_wide_v5 or is_wide_v6) else None,
            )
        )
    if profile.energy_library_rerank:
        final_stages.append(EnergyLibraryRerankStage(connectivity_keyer, energy_reader))
    lists = profile.lists
    if lists is None:
        return RankingRegime(final_stages=final_stages)
    arm_fuser = None
    if profile.arm_fuser is not None:
        if profile.arm_fuser.places is None:
            raise ValueError(f"the learned arm fuser {profile.arm_fuser.fuser} is not built yet (spec 0067, step 8)")
        arm_fuser = list_fuser(connectivity_keyer, profile.arm_fuser.places)
    channel_stages = {}
    if lists.channel_merge is not None and lists.channel_stages:
        channel_stages[lists.channel_merge.channel] = [
            ranking_stage(connectivity_keyer, config) for config in lists.channel_stages
        ]
    return RankingRegime(
        [
            channel_engine
            if channel_engine is not None and view.name == channel_engine.name
            else list_engine(connectivity_keyer, our_orderer, view)
            for view in lists.views
        ],
        [
            list_fuser(connectivity_keyer, config)
            for config in (lists.channel_merge, lists.fusion)
            if config is not None
        ],
        [ranking_stage(connectivity_keyer, config) for config in lists.stages],
        arm_fuser,
        final_stages,
        channel_stages,
    )


def final_orderer(
    profile: PipelineProfile, pool_selector_repository: PoolSelectorRepository | None, local_scoring: bool = False
) -> BasePoolOrderer | None:
    if profile.selector is None:
        return None
    if pool_selector_repository is None:
        raise ValueError(f"the profile names the pool selector {profile.selector.name}, and no selector is read")
    # A selector fitted to every pool has seen the molecules a local reading scores (review S5): refused there.
    fitted = pool_selector_repository.load(profile.selector.name, local_scoring=local_scoring)
    if fitted.towers_term != TowersTerm.NONE and fitted.towers_term != profile.towers_term:

        filled = "two scores" if profile.towers_term is None else f"the {profile.towers_term.value} score"
        raise ValueError(
            f"the pool selector {profile.selector.name} learned the term towers as the {fitted.towers_term.value} "
            f"score, and the profile's places put {filled} in tower_score (scorer_places' database_term and "
            "group_term)"
        )
    if profile.selector.documentation_table is not None and DOCUMENTATION_TERM not in extra_terms(fitted.feature_set):
        raise ValueError(
            f"the block selector names the documentation table {profile.selector.documentation_table}, and the pool "
            f"selector {profile.selector.name} learned no documentation term ({fitted.feature_set}): set "
            "selector.documentation_table to None"
        )
    for term in extra_terms(fitted.feature_set):
        if term not in computed_terms(profile):
            remedies = {
                GENERATED_TOWER_TERM: "the profile has no block generated_tower",
                FINGERPRINT_SEPARATION_TERM: "the profile has no block fingerprint_separation, which names the "
                "network with the separation head that computes it",
                DOCUMENTATION_TERM: "the profile reads no table of documented structures: set the block selector's "
                f"documentation_table to {fitted.documentation_table}, the table it was fitted with",
                TABLE_RANKER_TERM: "the profile has no block table_ranker, which names the ranker that computes it",
            }
            remedy = remedies.get(term, "no run computes it: it is a column of kept pools only")
            if term in ANALOG_MAX_TERMS:
                remedy = "the profile has no block analog_max"
            raise ValueError(
                f"the pool selector {profile.selector.name} learned the term {term} ({fitted.feature_set}), and "
                f"{remedy}"
            )
    if FINGERPRINT_SEPARATION_TERM in extra_terms(fitted.feature_set):
        # The term's column holds the block's kind of score; the selector learned one kind's scale.
        kind = profile.fingerprint_separation.kind if profile.fingerprint_separation is not None else None
        if fitted.separation_kind != kind:
            raise ValueError(
                f"the pool selector {profile.selector.name} learned the term {FINGERPRINT_SEPARATION_TERM} on "
                f"{_separation_text(fitted.separation_kind)}, and the profile's block fingerprint_separation computes "
                f"{_separation_text(kind)}"
            )
    if DOCUMENTATION_TERM in extra_terms(fitted.feature_set):
        table = profile.documentation_table or PUBCHEMLITE_TABLE
        if fitted.documentation_table != table:
            raise ValueError(
                f"the pool selector {profile.selector.name} learned the term documentation from the table "
                f"{fitted.documentation_table}, and the profile reads {table}"
            )
    return selector_orderer(fitted, profile.order, profile.selector_orderer_settings, profile.selector.world_prior)


def _separation_text(kind: SeparationKind | None) -> str:
    return "a native release's fit" if kind == SeparationKind.NATIVE else "a pt-fp network's separation score"


def table_ranker_place(profile: PipelineProfile, orderer: BasePoolOrderer) -> BasePoolOrderer:
    if profile.table_ranker is None:
        return orderer
    if profile.table_ranker.place == TableRankerPlace.MAIN:
        return TableRankerMainOrderer(orderer, profile.library.confidence)
    if profile.table_ranker.place == TableRankerPlace.MAIN_UNREFERENCED:
        return TableRankerUnreferencedOrderer(orderer)
    return orderer


def computed_terms(profile: PipelineProfile) -> frozenset[str]:
    terms = set(STANDING_ROW_TERMS)
    if profile.generated_tower is not None:
        terms.add(GENERATED_TOWER_TERM)
    if profile.fingerprint_separation is not None:
        terms.add(FINGERPRINT_SEPARATION_TERM)
    if profile.reads_documentation:
        terms.add(DOCUMENTATION_TERM)
    if profile.table_ranker is not None:
        terms.add(TABLE_RANKER_TERM)
    if profile.analog_max is not None:
        terms.update(ANALOG_MAX_TERMS)
    return frozenset(terms)


def selector_pool_scorer(
    profile: PipelineProfile, pool_selector_repository: PoolSelectorRepository | None
) -> BasePoolScorer | None:
    if profile.selector is None or pool_selector_repository is None:
        return None
    fitted = pool_selector_repository.load(profile.selector.name)
    scorer = pool_scorer(fitted)
    if scorer is not None and (profile.fragment_judge is None or profile.fragment_judge.predictor is None):
        raise ValueError(
            f"the pool selector {profile.selector.name} reads landed shares, and the profile's fragment judge is not "
            "the fragment generator"
        )
    return scorer


def order_ladder(
    profile: PipelineProfile,
    pool_selector_repository: PoolSelectorRepository | None = None,
    local_scoring: bool = False,
) -> list[tuple[OrderTerm, BasePoolOrderer]]:
    ladder = pool_order_ladder(profile.order, **profile.orderer_settings)
    selector = final_orderer(profile, pool_selector_repository, local_scoring)
    if selector is not None:
        ladder = [*ladder, (OrderTerm.SELECTOR, selector)]
    placed = table_ranker_place(profile, ladder[-1][1])
    # The place `main` reads the kept pools' `table_ranker_score`: a ladder of kept pools never loads the ranker.
    return ladder if placed is ladder[-1][1] else [*ladder, (OrderTerm.TABLE_RANKER, placed)]


def _decoder_precision(profile: PipelineProfile) -> DecoderPrecision:
    return profile.decoder_precision or DecoderPrecision.BFLOAT16


def _analog_judge_mode(profile: PipelineProfile) -> AnalogJudgeMode:
    """How an analog-conditioned decoder uses its analog stream when judging."""
    if profile.judge is None or profile.judge.analog_mode is None:
        return AnalogJudgeMode.DEFAULT
    return profile.judge.analog_mode
