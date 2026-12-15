import logging
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from src.candidates.adduct_atoms_rule import AdductAtomsRule
from src.candidates.base import (
    BaseFormulaSelectorFactory,
    BaseListFuser,
    BasePoolOrderer,
    BasePoolRanker,
    BasePoolScorer,
    BaseRankingStage,
)
from src.candidates.candidate_rule_set import CandidateRuleSet
from src.candidates.channel_orderer import ChannelOrderer
from src.candidates.corpus_formula_prior import CorpusFormulaPrior
from src.candidates.datamodels import (
    CHANNEL_PRIOR_WEIGHT,
    LIBRARY_CONFIDENCE,
    CandidateRuleName,
    ChannelOrderConfig,
    DecoderShareConfig,
    DocumentationRerankConfig,
    FillStageConfig,
    FittedFormulaRanker,
    FittedSelector,
    FormulaGroupStageConfig,
    FragmentShareConfig,
    GroupPlaceStageConfig,
    LeaderSecondStageConfig,
    LearnedFormulaConfig,
    ListViewConfig,
    MassErrorTermConfig,
    OrderTerm,
    PoolGroupConfig,
    PoolGroupName,
    PoolOrder,
    PriorColumn,
    PubchemLeaderGateConfig,
    ReciprocalRankConfig,
    ReferenceHitStageConfig,
    SelectorForm,
    SlotMergeConfig,
    TowersTerm,
    ViewOrder,
    WorldPrior,
    WrittenGeneratorConfig,
)
from src.candidates.documentation_rerank_stage import DocumentationRerankStage
from src.candidates.fill_stage import FillStage
from src.candidates.formula_bit_fit_scorer import FormulaBitFitScorer
from src.candidates.formula_features import BIT_FIT_FEATURES, FormulaFeatureMaker
from src.candidates.formula_group_stage import FormulaGroupStage
from src.candidates.formula_spectrum_scorer import FormulaSpectrumScorer
from src.candidates.group_place_stage import GroupPlaceStage
from src.candidates.heteroatom_pattern_counts import HeteroatomPatternCounts
from src.candidates.leader_second_stage import LeaderSecondStage
from src.candidates.learned_formula_selector import LearnedFormulaSelectorFactory
from src.candidates.mass_formula_selector import MassFormulaSelectorFactory
from src.candidates.peak_reader import (
    LANDED_FEATURE_SET,
    NetworkPoolSelector,
    PeakReaderNetwork,
    PeakReaderScorer,
    PeakReaderSelector,
    PeakTokensLike,
    reader_scores,
)
from src.candidates.pool_selector import (
    ConstantsPoolSelector,
    LinearPoolSelector,
    SelectorOrderer,
    StandardizedTermsPoolSelector,
    selector_units,
    world_shift,
)
from src.candidates.pool_view_engine import PoolViewEngine
from src.candidates.pubchem_leader_gate_stage import PubchemLeaderGateStage
from src.candidates.reciprocal_rank_fuser import ReciprocalRankFuser
from src.candidates.reciprocal_rank_orderer import ReciprocalRankOrderer
from src.candidates.reference_hit_index import ReferenceHitIndex
from src.candidates.reference_hit_stage import ReferenceHitStage
from src.candidates.repository.formula_count_repository import FormulaCountRepository
from src.candidates.repository.formula_ranker_repository import FormulaRankerRepository
from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.candidates.rule_formula_selector import RuleFormulaSelectorFactory
from src.candidates.score_orderers import (
    AnalogAndFingerprintOrderer,
    AnalogAndTowersOrderer,
    AnalogScoreOrderer,
    CatalogFingerprintOrderer,
    ConfidentLibraryOrderer,
    DecoderShareOrderer,
    DocumentationOrderer,
    DocumentationScoreOrderer,
    FingerprintScoreOrderer,
    FragmentShareOrderer,
    GroupPenaltyOrderer,
    LargerScoreOrderer,
    LibraryScoreOrderer,
    MassErrorOrderer,
    MassErrorTermOrderer,
    NaturalLikenessOrderer,
    NaturalLikenessScoreOrderer,
    RankerOrderer,
    ScoreOrderer,
    StandardizedSumOrderer,
    TowerScoreOrderer,
)
from src.candidates.selector_features import (
    EXTRA_TERM_SETS,
    STANDARDIZED_FEATURE_SETS,
    STANDARDIZINGS,
    TERMS_FEATURE_SET,
    ConstantTerms,
    TermsOrder,
    extra_terms,
)
from src.candidates.selector_network import (
    NETWORK_FEATURE_SET,
    NetworkInputs,
    PoolSelectorNetwork,
    network_scores,
)
from src.candidates.slot_merge_fuser import SlotMergeFuser
from src.candidates.table_ranker import TableRankerViewOrderer
from src.candidates.tower_formula_selector import TowerFormulaSelectorFactory
from src.candidates.tree_formula_ranker import TreeFormulaRanker
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.formula import FormulaEnumerator
from src.chem.fragment_formula import FragmentExplainer
from src.spectra.element_signs import ElementSignReader
from src.towers.base import BaseStructureScorer

# The library score from which a candidate's own spectra count as a match, for the `library-first` orders.
DEFAULT_LIBRARY_CONFIDENCE = LIBRARY_CONFIDENCE

FINGERPRINT_ORDERS = frozenset(
    {
        PoolOrder.FINGERPRINT,
        PoolOrder.CONFIDENT_LIBRARY_THEN_FINGERPRINT,
        PoolOrder.CONFIDENT_LIBRARY_THEN_BOTH,
        PoolOrder.CONFIDENT_LIBRARY_THEN_STANDARDIZED,
    }
)

logger = logging.getLogger(__name__)




TOWER_ORDERS = frozenset({PoolOrder.TOWERS, PoolOrder.CONFIDENT_LIBRARY_THEN_ANALOG_AND_TOWERS})
DEFAULT_TOWER_WEIGHT = 0.5


def candidate_rule_set(names: Sequence[CandidateRuleName]) -> CandidateRuleSet:
    rules = {CandidateRuleName.ADDUCT_ATOMS: AdductAtomsRule}
    return CandidateRuleSet([rules[name]() for name in names])


def formula_selector_factory(
    pubchem_structure_repository: PubchemStructureRepository,
    formula_count_repository: FormulaCountRepository | None,
    structure_scorer: BaseStructureScorer,
    candidate_rule_set: CandidateRuleSet,
    config: WrittenGeneratorConfig,
    formula_ranker_repository: FormulaRankerRepository | None = None,
) -> BaseFormulaSelectorFactory:
    towers = TowerFormulaSelectorFactory(structure_scorer, candidate_rule_set, config)
    rules = config.formula_rules
    selectors: BaseFormulaSelectorFactory = towers
    if rules is not None:
        selectors = RuleFormulaSelectorFactory(
            towers,
            FormulaSpectrumScorer(FragmentExplainer(), rules.scoring),
            FormulaEnumerator(rules.enumeration),
            ElementSignReader(rules.signs),
            pubchem_structure_repository if rules.pubchem_weight > 0 else None,
            rules,
        )
    learned = config.learned_formulas
    if learned is not None:
        return learned_formula_selector_factory(towers, formula_count_repository, formula_ranker_repository, learned)
    mass = config.mass_formulas
    if mass is None:
        return selectors
    if formula_count_repository is None:
        raise ValueError("the formulas from the mass need the corpus' formula counts, and no repository was given")
    formula_prior = None
    if formula_count_repository.exists(mass.counts):
        formula_prior = formula_count_repository.load(mass.counts)
    else:
        # A run without the file goes on: every molecule keeps the selector's formulas, and the run says so.
        missing = formula_count_repository.path(mass.counts)
        logger.error("no formula counts at %s: every molecule keeps the selector's formulas", missing)
    return MassFormulaSelectorFactory(
        selectors,
        formula_prior,
        FormulaEnumerator(mass.enumeration),
        ElementSignReader(mass.signs),
        mass,
    )


def learned_formula_selector_factory(
    towers: BaseFormulaSelectorFactory,
    formula_count_repository: FormulaCountRepository | None,
    formula_ranker_repository: FormulaRankerRepository | None,
    config: LearnedFormulaConfig,
) -> LearnedFormulaSelectorFactory:
    if formula_count_repository is None or formula_ranker_repository is None:
        raise ValueError("the learned formulas need the formula counts and the formula rankers")
    if not formula_count_repository.exists(config.counts):
        raise FileNotFoundError(f"no formula counts at {formula_count_repository.path(config.counts)}")
    fitted = formula_ranker_repository.load(config.ranker)
    feature_maker, formula_ranker = fitted_formula_ranking(fitted, formula_count_repository.load(config.counts))
    return LearnedFormulaSelectorFactory(towers, feature_maker, formula_ranker, fitted.ranking.uncertainty)


def fitted_formula_ranking(
    fitted: FittedFormulaRanker,
    formula_prior: CorpusFormulaPrior,
    formula_bit_fit_scorer: FormulaBitFitScorer | None = None,
    threads: int = 1,
) -> tuple[FormulaFeatureMaker, TreeFormulaRanker]:
    ranking = fitted.ranking
    reads_bit_fit = any(feature in fitted.features for feature in BIT_FIT_FEATURES)
    if reads_bit_fit and formula_bit_fit_scorer is None:
        raise ValueError(f"the formula ranker reads the bit fit of {ranking.bit_fit}: its scorer was not given")
    patterns = HeteroatomPatternCounts.of_formula_counts(formula_prior.counts) if ranking.known_patterns_only else None
    feature_maker = FormulaFeatureMaker(
        formula_prior,
        FormulaEnumerator(ranking.enumeration),
        ElementSignReader(ranking.signs),
        FormulaSpectrumScorer(FragmentExplainer(), ranking.scoring),
        ranking,
        patterns,
        formula_bit_fit_scorer if reads_bit_fit else None,
    )
    return feature_maker, TreeFormulaRanker.of_fitted(fitted, threads)


def pool_orderer(
    order: PoolOrder,
    library_confidence: float = DEFAULT_LIBRARY_CONFIDENCE,
    pool_ranker: BasePoolRanker | None = None,
    tower_weight: float = DEFAULT_TOWER_WEIGHT,
    decoder_share: DecoderShareConfig | None = None,
    pool_groups: Sequence[PoolGroupConfig] = (),
    catalog_fingerprint_weight: float = 0.0,
    documentation_weight: float = 0.0,
    mass_error_term: MassErrorTermConfig | None = None,
    likeness_weight: float = 0.0,
    likeness_groups: Collection[PoolGroupName] = (),
    fragment_share: FragmentShareConfig | None = None,
) -> BasePoolOrderer:
    return pool_order_ladder(
        order,
        library_confidence,
        pool_ranker,
        tower_weight,
        decoder_share,
        pool_groups,
        catalog_fingerprint_weight,
        documentation_weight,
        mass_error_term,
        likeness_weight,
        likeness_groups,
        fragment_share,
    )[-1][1]


def pool_order_ladder(
    order: PoolOrder,
    library_confidence: float = DEFAULT_LIBRARY_CONFIDENCE,
    pool_ranker: BasePoolRanker | None = None,
    tower_weight: float = DEFAULT_TOWER_WEIGHT,
    decoder_share: DecoderShareConfig | None = None,
    pool_groups: Sequence[PoolGroupConfig] = (),
    catalog_fingerprint_weight: float = 0.0,
    documentation_weight: float = 0.0,
    mass_error_term: MassErrorTermConfig | None = None,
    likeness_weight: float = 0.0,
    likeness_groups: Collection[PoolGroupName] = (),
    fragment_share: FragmentShareConfig | None = None,
) -> list[tuple[OrderTerm, BasePoolOrderer]]:
    orderer = _named_orderer(order, library_confidence, pool_ranker, tower_weight)
    ladder: list[tuple[OrderTerm, BasePoolOrderer]] = []
    if order == PoolOrder.CONFIDENT_LIBRARY_THEN_ANALOG_AND_TOWERS:
        ladder.append((OrderTerm.BASE, ConfidentLibraryOrderer(library_confidence, AnalogScoreOrderer())))
        ladder.append((OrderTerm.TOWERS, orderer))
    else:
        ladder.append((OrderTerm.BASE, orderer))
    penalties = {group.name: group.penalty for group in pool_groups if group.penalty}
    mass_error_term = mass_error_term if mass_error_term is not None and mass_error_term.weight else None
    if (
        not penalties
        and decoder_share is None
        and not catalog_fingerprint_weight
        and not documentation_weight
        and mass_error_term is None
        and not likeness_weight
        and fragment_share is None
    ):
        return ladder
    if not isinstance(orderer, ScoreOrderer):
        raise ValueError(f"the order {order.value} gives no score to take a penalty off or to add a share to")
    if penalties:
        orderer = GroupPenaltyOrderer(orderer, penalties)
        ladder.append((OrderTerm.PENALTIES, orderer))
    if catalog_fingerprint_weight:
        orderer = CatalogFingerprintOrderer(orderer, catalog_fingerprint_weight)
        ladder.append((OrderTerm.CATALOG_FINGERPRINT, orderer))
    if documentation_weight:
        orderer = DocumentationOrderer(orderer, documentation_weight)
        ladder.append((OrderTerm.DOCUMENTATION, orderer))
    if mass_error_term is not None:
        orderer = MassErrorTermOrderer(orderer, mass_error_term)
        ladder.append((OrderTerm.MASS_ERROR, orderer))
    if likeness_weight:
        orderer = NaturalLikenessOrderer(orderer, likeness_weight, likeness_groups)
        ladder.append((OrderTerm.LIKENESS, orderer))
    if decoder_share is not None:
        orderer = DecoderShareOrderer(
            orderer, decoder_share, [group.name for group in pool_groups if group.judged_apart]
        )
        ladder.append((OrderTerm.DECODER, orderer))
    if fragment_share is not None:
        orderer = FragmentShareOrderer(orderer, fragment_share)
        ladder.append((OrderTerm.FRAGMENTS, orderer))
    return ladder


def _named_orderer(
    order: PoolOrder, library_confidence: float, pool_ranker: BasePoolRanker | None, tower_weight: float
) -> BasePoolOrderer:
    if order == PoolOrder.RANKER:
        if pool_ranker is None:
            raise ValueError("the order ranker needs a fitted pool ranker")
        return RankerOrderer(pool_ranker)
    if order == PoolOrder.CONFIDENT_LIBRARY:
        return ConfidentLibraryOrderer(library_confidence, AnalogScoreOrderer())
    if order == PoolOrder.CONFIDENT_LIBRARY_THEN_FINGERPRINT:
        return ConfidentLibraryOrderer(library_confidence, FingerprintScoreOrderer())
    if order == PoolOrder.CONFIDENT_LIBRARY_THEN_BOTH:
        return ConfidentLibraryOrderer(library_confidence, AnalogAndFingerprintOrderer())
    if order == PoolOrder.CONFIDENT_LIBRARY_THEN_STANDARDIZED:
        return ConfidentLibraryOrderer(library_confidence, StandardizedSumOrderer())
    if order == PoolOrder.CONFIDENT_LIBRARY_THEN_ANALOG_AND_TOWERS:
        return ConfidentLibraryOrderer(library_confidence, AnalogAndTowersOrderer(tower_weight))
    orderers = {
        PoolOrder.LIBRARY: LibraryScoreOrderer,
        PoolOrder.ANALOG: AnalogScoreOrderer,
        PoolOrder.LARGER: LargerScoreOrderer,
        PoolOrder.RECIPROCAL_RANK: ReciprocalRankOrderer,
        PoolOrder.MASS_ERROR: MassErrorOrderer,
        PoolOrder.FINGERPRINT: FingerprintScoreOrderer,
        PoolOrder.TOWERS: TowerScoreOrderer,
        PoolOrder.DOCUMENTATION: DocumentationScoreOrderer,
        PoolOrder.NATURAL_LIKENESS: NaturalLikenessScoreOrderer,
    }
    return orderers[order]()


def pool_selector(
    fitted: FittedSelector,
    order: PoolOrder,
    orderer_settings: Mapping[str, Any],
    peak_tokens: PeakTokensLike | None = None,
    network_inputs: NetworkInputs | None = None,
    terms: ConstantTerms | None = None,
) -> BasePoolRanker:
    if fitted.form == SelectorForm.LINEAR:
        return LinearPoolSelector(fitted)
    position = 0 if fitted.form == SelectorForm.CONSTANTS else 1
    wanted = (
        ((TERMS_FEATURE_SET,) if fitted.form == SelectorForm.CONSTANTS else (LANDED_FEATURE_SET, NETWORK_FEATURE_SET))
        + tuple(names[position] for names in STANDARDIZINGS.values())
        + tuple(names[position] for names in EXTRA_TERM_SETS.values())
    )
    if fitted.feature_set not in wanted:
        raise ValueError(
            f"a selector of the form {fitted.form.value} reads {' or '.join(wanted)}, not {fitted.feature_set}"
        )
    terms_order = TermsOrder.of(order, orderer_settings, extra_terms(fitted.feature_set), fitted.towers_term)
    if terms_order.feature_names != fitted.feature_names:
        raise ValueError(
            f"the selector learned {', '.join(fitted.feature_names)} and the profile's order has "
            f"{', '.join(terms_order.feature_names)}"
        )
    if fitted.order_fingerprint is not None and terms_order.fingerprint != fitted.order_fingerprint:

        # the recall probe of `pubchem-edits`): every existing order keeps its fingerprint.
        plain = terms_order.without_plain_unpenalized_groups()
        if plain.fingerprint == fitted.order_fingerprint:
            terms_order = plain
    if fitted.order_fingerprint is not None and terms_order.fingerprint != fitted.order_fingerprint:
        raise ValueError(
            "the profile's order differs from the one the selector was fitted to in more than the learned numbers "
            f"({terms_order.fingerprint} against {fitted.order_fingerprint})"
        )
    units = selector_units(fitted)
    constants: BasePoolRanker
    if (
        fitted.feature_set in STANDARDIZED_FEATURE_SETS
        or terms_order.extra_terms
        or terms_order.towers_term != TowersTerm.TOWERS
    ):

        # from the terms themselves.
        constants = StandardizedTermsPoolSelector(
            terms_order, [units[name] for name in terms_order.feature_names], fitted.feature_set, terms
        )
    else:
        if terms is not None:
            raise ValueError("terms computed elsewhere are read by a selector with an extra term, not by the order")
        orderer = pool_orderer(order, **terms_order.with_numbers(units).orderer_settings())
        if not isinstance(orderer, ScoreOrderer):
            raise ValueError(f"the order {order.value} gives no score")
        constants = ConstantsPoolSelector(orderer)
    if fitted.form == SelectorForm.CONSTANTS:
        return constants
    if fitted.reader_weights is None:
        raise ValueError("a selector of the form network holds its reader's weights")
    if fitted.feature_set == NETWORK_FEATURE_SET and network_inputs is not None:
        values = network_scores(PoolSelectorNetwork.of(fitted.reader_weights), network_inputs)
        return PeakReaderSelector(constants, values, fitted.scale)
    if peak_tokens is None:
        # In a run: the reader's number is each candidate's `selector_score`, made from the judge's pass.
        return NetworkPoolSelector(constants, fitted.scale)
    reader_values = reader_scores(PeakReaderNetwork.of(fitted.reader_weights), peak_tokens)
    return PeakReaderSelector(constants, reader_values, fitted.scale)


def selector_orderer(
    fitted: FittedSelector,
    order: PoolOrder,
    orderer_settings: Mapping[str, Any],
    world_prior: WorldPrior | None = None,
    peak_tokens: PeakTokensLike | None = None,
    network_inputs: NetworkInputs | None = None,
    terms: ConstantTerms | None = None,
) -> SelectorOrderer:
    shift = world_shift(fitted, world_prior) if world_prior is not None else None
    return SelectorOrderer(
        pool_selector(fitted, order, orderer_settings, peak_tokens, network_inputs, terms),
        fitted.guard_confidence,
        shift,
    )


def pool_scorer(fitted: FittedSelector) -> BasePoolScorer | None:
    if fitted.form != SelectorForm.NETWORK:
        return None
    if fitted.feature_set == NETWORK_FEATURE_SET:
        raise ValueError("sel-n1 is read on kept pools only: it has no scorer in a run yet")
    if fitted.reader_weights is None:
        raise ValueError("a selector of the form network holds its reader's weights")
    return PeakReaderScorer(PeakReaderNetwork.of(fitted.reader_weights))


def list_engine(
    connectivity_keyer: ConnectivityKeyer, our_orderer: BasePoolOrderer, config: ListViewConfig
) -> PoolViewEngine:
    if config.order == ViewOrder.OURS:
        return PoolViewEngine(connectivity_keyer, our_orderer, config)
    if config.order == ViewOrder.TABLE_RANKER:

        return PoolViewEngine(connectivity_keyer, TableRankerViewOrderer(), config)
    channel = config.order == ViewOrder.CHANNEL
    channel_order = ChannelOrderConfig(
        groups=config.groups,
        prior=PriorColumn.CHANNEL if channel else PriorColumn.DOCUMENTATION,
        prior_weight=CHANNEL_PRIOR_WEIGHT if config.prior_weight is None else config.prior_weight,
        window=channel,
    )
    return PoolViewEngine(connectivity_keyer, ChannelOrderer(channel_order), config)


def list_fuser(connectivity_keyer: ConnectivityKeyer, config: SlotMergeConfig | ReciprocalRankConfig) -> BaseListFuser:
    if isinstance(config, SlotMergeConfig):
        return SlotMergeFuser(connectivity_keyer, config)
    return ReciprocalRankFuser(connectivity_keyer, config)


def ranking_stage(
    connectivity_keyer: ConnectivityKeyer,
    config: DocumentationRerankConfig
    | PubchemLeaderGateConfig
    | FormulaGroupStageConfig
    | LeaderSecondStageConfig
    | FillStageConfig
    | GroupPlaceStageConfig
    | ReferenceHitStageConfig,
    reference_hit_index: ReferenceHitIndex | None = None,
) -> BaseRankingStage:
    if isinstance(config, ReferenceHitStageConfig):
        if reference_hit_index is None:
            raise ValueError(
                f"the stage {config.kind} reads the references {', '.join(config.references)}, and no index of them "
                "was given"
            )
        return ReferenceHitStage(reference_hit_index, connectivity_keyer, config)
    if isinstance(config, DocumentationRerankConfig):
        return DocumentationRerankStage(connectivity_keyer, config)
    if isinstance(config, FormulaGroupStageConfig):
        return FormulaGroupStage(config)
    if isinstance(config, LeaderSecondStageConfig):
        return LeaderSecondStage(connectivity_keyer, config)
    if isinstance(config, FillStageConfig):
        return FillStage(connectivity_keyer, config)
    if isinstance(config, GroupPlaceStageConfig):
        return GroupPlaceStage(connectivity_keyer, config)
    return PubchemLeaderGateStage(config)
