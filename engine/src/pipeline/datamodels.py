import re
from collections.abc import Sequence
from typing import Annotated, Any, Literal, Self

from pydantic import ConfigDict, Field, field_validator, model_validator

from src.candidates.analog_max_evidence import AnalogMaxConfig
from src.candidates.b_downstream import DownstreamCalibration
from src.candidates.datamodels import (
    DOCUMENTATION_STAGES,
    LIBRARY_CONFIDENCE,
    AnalogGeneratorConfig,
    Candidate,
    CandidateRuleName,
    ChannelPriorConfig,
    DecoderShareConfig,
    DocumentationRerankConfig,
    DocumentedGeneratorConfig,
    EditGeneratorConfig,
    EditParentForm,
    FingerprintGeneratorConfig,
    FormulaGroupStageConfig,
    FragmentExplanationConfig,
    FragmentShareConfig,
    GroupPlaceStageConfig,
    GroupPlaceTest,
    LeaderFit,
    ListViewConfig,
    MassErrorTermConfig,
    PlaceScorer,
    PooledCandidate,
    PoolGroupConfig,
    PoolGroupName,
    PoolOrder,
    PriorColumn,
    PubchemEditGeneratorConfig,
    PubchemGeneratorConfig,
    PubchemLeaderGateConfig,
    PubchemLeaderGateStageConfig,
    ReciprocalRankConfig,
    ReferenceHitStageConfig,
    SeparationKind,
    SlotMergeConfig,
    SpectralLibraryGeneratorConfig,
    StageConfig,
    StructureScoreGeneratorConfig,
    TableRankerPlace,
    TowersTerm,
    ViewOrder,
    WindowOrder,
    WorldPrior,
    WrittenGeneratorConfig,
)
from src.candidates.dual_arm_fusion import DualArmStageAConfig
from src.candidates.factory import DEFAULT_TOWER_WEIGHT, FINGERPRINT_ORDERS, TOWER_ORDERS, pool_orderer
from src.candidates.pubchem_edit_generator import PubchemEditAugmenterConfig
from src.candidates.ranked_lists import OUR_ARM, PUBLIC_ARM
from src.candidates.regioisomers import RegioisomerConfig
from src.candidates.repository.documented_structure_repository import CHANNEL_TABLE, PUBCHEMLITE_TABLE
from src.candidates.repository.public_structure_repository import PUBLIC_STRUCTURE_SOURCES
from src.candidates.wide_v6_arbitrator import DualArmArbitratorConfig
from src.common.content_hash import content_fingerprint
from src.common.datamodels import FrozenModel
from src.decoder.datamodels import AnalogJudgeMode, DecoderPrecision, StructureWriterConfig
from src.encoder.datamodels import EmbeddingSpectrumIndexConfig
from src.evaluation.public_references import PUBLIC_REFERENCE_FILES
from src.evaluation.submission import PROBE_FILLER_SMILES, TOP_K, recall_probe_expected_value
from src.fingerprint.datamodels import FingerprintSimilarity
from src.forward.datamodels import LandedSpectrum
from src.fusion.rank_fusion import RankFusionSettings
from src.pipeline.catalog_analog_bridge import CatalogAnalogBridgeConfig
from src.pipeline.source_order import SourcePolicy
from src.public_stack.natural_fragnet import NaturalFragnetVersion
from src.spectra.datamodels import (
    BinnedSpectrumIndexConfig,
    HitRescoringConfig,
    PeakCleaningConfig,
    SpectrumPreprocessingConfig,
)


COLUMN_BLOCKS = {
    "fragment_explanation": "fragment_judge",
    "fingerprint_separation_score": "fingerprint_separation",
    "tower_score": "towers",
    "table_ranker_score": "table_ranker",
}


class PipelineResult(FrozenModel):
    """What a pipeline made of a set of molecules: each one's pool (padding included) and ranking, with counts for the
    report."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    pools: dict[str, list[Candidate]]
    rankings: dict[str, list[str]]
    # Finished A and B rankings from a shared PubChem run. B has every query the run ranked.
    arm_rankings: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    # Spectra of an adduct outside the test adducts, left out of the mass evidence.
    skipped_spectra: int
    # The candidate database's structures, and the reference spectra read for this run.
    database_structures: int
    library_spectra: int
    # The candidate database's structure keys, to tell whether a true structure was findable at all.
    database_structure_keys: frozenset[str]

    rejected_candidates: dict[str, int]
    # Rule H8: molecules with a spectrum whose neutral mass is further than the mass tolerance from the median.
    inconsistent_mass_molecules: int
    # Each molecule's pool before it was ordered, every generator's score kept, and the padding that follows it:

    scored_pools: dict[str, list[PooledCandidate]] = Field(default_factory=dict)
    padding: dict[str, list[Candidate]] = Field(default_factory=dict)
    catalog_proposals: list[dict] = Field(default_factory=list)
    catalog_diagnostics: list[dict] = Field(default_factory=list)
    catalog_fingerprint_manifest: dict | None = None
    catalog_control: "PipelineResult | None" = None

    # score a candidate of the pool gets. Never in a pool, a padding or a ranking.
    scored_beside: dict[str, PooledCandidate] = Field(default_factory=dict)

    # landed share on their tallest peaks, from the fragment judge's own pass. Empty without a trace.
    landed: dict[str, list[LandedSpectrum]] = Field(default_factory=dict)


class SpectraBlock(FrozenModel):

    preprocessing: SpectrumPreprocessingConfig = SpectrumPreprocessingConfig()
    # The largest m/z difference of two peaks the greedy cosine pairs, in Da.
    cosine_tolerance: float = 0.01
    # Peaks dropped after the preprocessing, only where two spectra are compared: the library score and the binned

    comparison: PeakCleaningConfig | None = None


class DatabasesBlock(FrozenModel):

    # COCONUT's structures, the table `build-structure-database` writes. A run without the table goes on with the
    # training structures alone.
    external: bool = True
    fractional_core_precursors: Literal[True] | None = None


class LibraryBlock(FrozenModel):

    generator: SpectralLibraryGeneratorConfig = SpectralLibraryGeneratorConfig()
    # The library score from which a candidate's own spectra lead, in the `library-first` orders.
    confidence: float = LIBRARY_CONFIDENCE
    # Opt-in spec-0074 fragment-peak weighting across multi-scan query spectra in `ReferenceReader`; None = unweighted.
    peak_weight_readings: bool | None = None


class EncoderBlock(FrozenModel):

    # A network trained by `encoder train`.
    network: str
    index: EmbeddingSpectrumIndexConfig = EmbeddingSpectrumIndexConfig()


class AnalogsBlock(FrozenModel):

    generator: AnalogGeneratorConfig = AnalogGeneratorConfig()
    index: BinnedSpectrumIndexConfig = BinnedSpectrumIndexConfig()
    encoder: EncoderBlock | None = None

    # keeps the binned index's own order, and leaves the settings' fingerprint as it was before the setting existed.
    rescoring: HitRescoringConfig | None = None

    @model_validator(mode="after")
    def _one_weight_an_index(self) -> Self:
        weights = len(self.generator.index_weights)
        if self.encoder is None and weights != 1:
            raise ValueError(f"analog search without an encoder searches one index, and has {weights} index weights")
        if self.encoder is not None and weights not in (1, 2):
            raise ValueError(f"analog search with an encoder searches one or two indexes, and has {weights} weights")
        if self.rescoring is not None and not self.searches_the_binned_index:
            raise ValueError("rescoring scores the binned index's hits again, and analog search doesn't search it")
        return self

    @property
    def searches_the_binned_index(self) -> bool:
        return self.encoder is None or len(self.generator.index_weights) == 2


class FingerprintBlock(FrozenModel):

    # A network trained by `fingerprint train`.
    network: str
    generator: FingerprintGeneratorConfig = FingerprintGeneratorConfig()


class CatalogFingerprintBlock(FrozenModel):
    """Retrieve candidates by fingerprint over the permitted core before applying mass gates."""

    network: str
    radius: int = Field(ge=0)
    size: int = Field(gt=0)
    similarity: FingerprintSimilarity = FingerprintSimilarity.TANIMOTO
    proposed: int = Field(default=100, gt=0)
    penalty: float = Field(default=0.0, ge=0.0)
    weight: float = Field(default=0.0, ge=0.0)
    judged_apart: bool = False
    random_seed: int | None = Field(default=None, ge=0)
    whole_precursors_only: Literal[True] | None = None

    @model_validator(mode="after")
    def _exact_probabilistic_tanimoto(self) -> Self:
        if self.similarity != FingerprintSimilarity.TANIMOTO:
            raise ValueError("catalog fingerprint retrieval uses probabilistic Tanimoto")
        return self


class TowersBlock(FrozenModel):

    # Networks trained by `towers train`. Several: the mean of their scores.
    networks: tuple[str, ...] = Field(min_length=1)
    # In the order `library-first-towers`: the towers' share beside the analog evidence.
    weight: float = DEFAULT_TOWER_WEIGHT
    generator: StructureScoreGeneratorConfig = StructureScoreGeneratorConfig()


class EditsBlock(FrozenModel):

    generator: EditGeneratorConfig = EditGeneratorConfig()
    # Taken off a generated candidate's score: a structure in a database is likelier than one in none.
    penalty: float = Field(default=0.1, ge=0.0)


class PubchemBlock(FrozenModel):

    generator: PubchemGeneratorConfig = PubchemGeneratorConfig()
    # Taken off the score of a candidate only PubChem holds.
    penalty: float = Field(default=0.15, ge=0.0)

    # stored selector names it: `pubchem`, or `pubchemlite` for PubChemLite's. A run then gives every candidate its
    # documentation too, a column no order reads without a block or a selector that does. None: no such list, and no
    # settings' fingerprint of a profile written before the field moves.
    documentation_table: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _table_for_the_list(self) -> Self:
        if self.documentation_table is not None and not self.generator.documented_first:
            raise ValueError("pubchem.documentation_table is read by the generator's documented_first alone")
        return self


class PubchemEditsBlock(FrozenModel):

    generator: PubchemEditGeneratorConfig = PubchemEditGeneratorConfig(network="bins-0.01")
    # Taken off a product's score, as the edit group's: a structure in a database is likelier than one in none.
    penalty: float = Field(default=0.1, ge=0.0)


class LikenessBlock(FrozenModel):

    # Added to the score of a candidate of `groups`: this much of its likeness.
    weight: float = Field(default=0.0, ge=0.0)
    # Whose score the term is added to; empty is every candidate's.
    groups: tuple[PoolGroupName, ...] = (PoolGroupName.PUBCHEM,)
    # PubChem's structures of the mass are chosen by the likeness, not by the towers: the block `pubchem` then needs
    # no towers, and a probe no network.
    chooses_pubchem: bool = False



FRAGMENT_GENERATOR = "fragment-generator"


class FragmentJudgeBlock(FrozenModel):

    explanation: FragmentExplanationConfig = FragmentExplanationConfig()
    share: FragmentShareConfig = FragmentShareConfig()
    # None is the fragment-explanation judge, and leaves the settings' fingerprint as it was before the field existed.
    predictor: Literal["fragment-generator"] | None = None
    # The trained fragment generator (`forward train`), for the predictor `fragment-generator`.
    network: str | None = None

    # generated spectrum at the grid's nearest condition, kept as a synthetic record. None reads the generator at
    # each spectrum's own condition, as before the field existed.
    grid: str | None = None
    # A record store of the network and the grid (`forward synthesize`, named NETWORK__GRID): its records are read,
    # and a structure it lacks gets its record made at run time. None makes every record at run time.
    records: str | None = None

    # `network`, combined by `MeanSpectrumPredictor` / multi-network `RecordMaker` sharing one `prepare()` pass.
    ensemble: tuple[str, ...] | None = None

    fallback_adducts_network: str | None = None

    # `fallback_adducts_network`, averaged by `MeanSpectrumPredictor`; None preserves `S1-S110` fingerprints.
    fallback_adducts_ensemble: tuple[str, ...] | None = None
    # Optional WS1 capped peak-richness scan weighting (`MatchConfig.peak_weight_cap`, e.g. 5) and mixed-adduct
    # non-direct condition scaling (`MatchConfig.nondirect_condition_weight`); None preserves legacy unweighted parity.
    peak_weight_cap: int | None = Field(default=None, ge=1)
    nondirect_condition_weight: float | None = Field(default=None, ge=0.0, le=1.0)

    @property
    def member_networks(self) -> tuple[str, ...]:
        if self.ensemble is not None:
            return self.ensemble
        return (self.network,) if self.network is not None else ()

    @property
    def fallback_member_networks(self) -> tuple[str, ...]:
        if self.fallback_adducts_ensemble is not None:
            return self.fallback_adducts_ensemble
        return (self.fallback_adducts_network,) if self.fallback_adducts_network is not None else ()

    @model_validator(mode="after")
    def _network_with_its_predictor(self) -> Self:
        if (self.predictor == FRAGMENT_GENERATOR) != (self.network is not None):
            raise ValueError("the predictor fragment-generator takes a network, and only it")
        if self.grid is not None and self.network is None:
            raise ValueError("a condition grid is read by the predictor fragment-generator only")
        if self.ensemble is not None:
            if self.predictor != FRAGMENT_GENERATOR or self.network is None:
                raise ValueError("an FG ensemble requires predictor fragment-generator and a primary network")
            if len(self.ensemble) < 2:
                raise ValueError("an FG ensemble requires at least two member networks")
            if self.ensemble[0] != self.network:
                raise ValueError("an FG ensemble's first member must match `network`")
        if self.fallback_adducts_network is not None and self.predictor != FRAGMENT_GENERATOR:
            raise ValueError("fallback_adducts_network requires predictor fragment-generator")
        if self.fallback_adducts_ensemble is not None:
            if self.predictor != FRAGMENT_GENERATOR or self.fallback_adducts_network is None:
                raise ValueError(
                    "fallback_adducts_ensemble requires predictor fragment-generator and fallback_adducts_network"
                )
            if len(self.fallback_adducts_ensemble) < 2:
                raise ValueError("fallback_adducts_ensemble requires at least two member networks")
            if self.fallback_adducts_ensemble[0] != self.fallback_adducts_network:
                raise ValueError("fallback_adducts_ensemble's first member must match `fallback_adducts_network`")
        if (self.peak_weight_cap is not None or self.nondirect_condition_weight is not None) and (
            self.predictor != FRAGMENT_GENERATOR
        ):
            raise ValueError("peak_weight_cap and nondirect_condition_weight require predictor fragment-generator")
        if self.records is not None and (
            self.grid is None or (self.ensemble is None and self.records != f"{self.network}__{self.grid}")
        ):
            raise ValueError("a record store is named NETWORK__GRID after the block's network and grid")
        return self


class ChooserRecordsBlock(FrozenModel):

    # The trained fragment generator (`forward train`) that makes a record the store lacks.
    network: str

    # grid's nearest condition.
    grid: str = "test-v1"
    # A record store of the network and the grid (`forward synthesize`, named NETWORK__GRID). None makes every
    # record at run time.
    records: str | None = None

    ensemble: tuple[str, ...] | None = None

    @property
    def member_networks(self) -> tuple[str, ...]:
        return self.ensemble if self.ensemble is not None else (self.network,)

    @model_validator(mode="after")
    def _store_of_the_network(self) -> Self:
        if self.ensemble is not None:
            if len(self.ensemble) < 2:
                raise ValueError("an FG ensemble requires at least two member networks")
            if self.ensemble[0] != self.network:
                raise ValueError("an FG ensemble's first member must match `network`")
        if self.records is not None and self.ensemble is None and self.records != f"{self.network}__{self.grid}":
            raise ValueError("a record store is named NETWORK__GRID after the block's network and grid")
        return self


class GeneratedTowerBlock(FrozenModel):
    pass


class PublicSourcesBlock(FrozenModel):

    references: tuple[str, ...] = ()
    structure_tables: tuple[str, ...] = ()
    label_conflicts: str | None = None

    @field_validator("label_conflicts")
    @classmethod
    def _table_name(cls, name: str | None) -> str | None:
        if name is not None and not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", name):
            raise ValueError(f"a label conflicts table's name is lower-case letters, digits, '.' and '-': {name!r}")
        return name

    @field_validator("references")
    @classmethod
    def _known_libraries(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        unknown = [name for name in names if name not in PUBLIC_REFERENCE_FILES]
        if unknown:
            raise ValueError(f"unknown library {unknown[0]!r}; known: {', '.join(PUBLIC_REFERENCE_FILES)}")
        return tuple(sorted(set(names)))

    @field_validator("structure_tables")
    @classmethod
    def _known_tables(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        unknown = [name for name in names if name not in PUBLIC_STRUCTURE_SOURCES]
        if unknown:
            raise ValueError(f"unknown structure table {unknown[0]!r}; known: {', '.join(PUBLIC_STRUCTURE_SOURCES)}")
        return tuple(sorted(set(names)))

    @model_validator(mode="after")
    def _names_something(self) -> Self:
        if not self.references and not self.structure_tables:
            raise ValueError("the block public_sources names no library and no table: leave it None")
        if self.label_conflicts is not None and not self.references:
            raise ValueError("label_conflicts screens public libraries' references: the block names none")
        return self


class ReferenceEvidenceBlock(FrozenModel):

    model: str
    # Opt-in spec-0074 fragment-peak weighting across multi-scan query spectra in `ReferenceReader`; None = unweighted.
    peak_weight_readings: bool | None = None


class FingerprintSeparationBlock(FrozenModel):

    # A network with the separation head, trained by `fingerprint train --separation-head` (for Kaggle, with
    # `--everything`); with `kind` native, a native fingerprint release under `models/native_fingerprint/`.
    network: str
    # None: `network` is a `pt-fp` network and the score is its separation head's over Morgan bits. `native`: the
    # score is the native release's fit of the candidate, the number A's PubChem channel fits a row by (its logits
    # summed over the candidate's set bits among the release's 10,226 positions, read from the spectra as measured;

    # carried, and a profile of the other kind is refused.
    kind: SeparationKind | None = None
    # Optional ensemble of `pt-fp` separation networks (`ensemble[0] == network`), averaged uniformly over member
    # logits / probabilities; None keeps the single-network score and omits this field from settings_fingerprint.
    ensemble: tuple[str, ...] | None = None

    @property
    def member_networks(self) -> tuple[str, ...]:
        """All networks loaded for this block: `ensemble` when set, else `(self.network,)`."""
        return self.ensemble if self.ensemble is not None else (self.network,)

    @model_validator(mode="after")
    def _ensemble_is_valid(self) -> Self:
        if self.ensemble is None:
            return self
        if self.kind == SeparationKind.NATIVE:
            raise ValueError("fingerprint_separation.ensemble only supports pt-fp separation networks, not native")
        if len(self.ensemble) < 2:
            raise ValueError("fingerprint_separation.ensemble requires at least two member networks")
        if len(set(self.ensemble)) != len(self.ensemble):
            raise ValueError("fingerprint_separation.ensemble names a network twice")
        if self.ensemble[0] != self.network:
            raise ValueError("fingerprint_separation.ensemble[0] must match fingerprint_separation.network")
        return self


class RoundTripBlock(FrozenModel):

    # A round-trip encoder (`round-trip-encoder train`; for Kaggle, trained on everything).
    network: str
    # PubChem's stored one-bond fragments in the table's row order (`fingerprint derivative-fragments`), which the
    # leg reads by each window structure's row; None cuts them from each SMILES at run time (about 1.2 ms a structure).
    fragments: str | None = "pubchem-b1"

    # orders `network`'s first `rescore_first` structures of the window again, all of them above the rest; their
    # fragments by one and two bonds are cut at run time (`two_bond_structure_fragments`, about 0.45 ms a structure
    # here). None: `network`'s order alone. Example: `network`'s first 1,000 of a window of 6,277, ordered by the
    # two-bond encoder; the list keeps that order's first 200.
    rescore_network: str | None = None
    rescore_first: int | None = Field(default=None, ge=1)
    # An all-data release that interleaves its conditional order with the one-bond window order.
    rich_admission: str | None = None
    # Optional second encoder blended linearly with `network` on molecules that have at least one direct-ion scan
    # (`[M+H]+` or `[M-H]-`), leaving non-direct molecules on `nondirect_network` (or `network` when None)

    direct_blend_network: str | None = None
    direct_blend_weight: float | None = Field(default=None, gt=0.0, le=1.0)
    # Optional encoder used in place of `network` on molecules without any direct-ion scan (`[M+H]+` or `[M-H]-`),

    # `network` and omits this field from the profile settings fingerprint.
    nondirect_network: str | None = None
    # Optional ensemble of non-direct encoders (starting with `nondirect_network` when set); None keeps single-model
    # routing and omits this field from the profile settings fingerprint.
    nondirect_ensemble: tuple[str, ...] | None = None
    # Optional WS1 per-spectrum direct vs non-direct routing (`RoundTripWindowScorer.per_spectrum_routing`) and
    # mixed-molecule non-direct scan weight (`RoundTripWindowScorer.nondirect_scan_weight`); None keeps legacy routing.
    per_spectrum_routing: bool | None = None
    nondirect_scan_weight: float | None = Field(default=None, ge=0.0, le=1.0)

    @property
    def nondirect_networks(self) -> tuple[str, ...]:
        """The non-direct encoders the block loads (empty when unset)."""
        if self.nondirect_ensemble is not None:
            return self.nondirect_ensemble
        return (self.nondirect_network,) if self.nondirect_network is not None else ()

    @property
    def networks(self) -> tuple[str, ...]:
        """The encoders the block loads: `network`, plus optional `direct_blend_network`, non-direct encoders, and
        `rescore_network`."""
        names = [self.network]
        for extra in (self.direct_blend_network, *self.nondirect_networks, self.rescore_network):
            if extra is not None and extra not in names:
                names.append(extra)
        return tuple(names)

    @model_validator(mode="after")
    def _rescoring_named_whole(self) -> "RoundTripBlock":
        if (self.rescore_network is None) != (self.rescore_first is None):
            raise ValueError("the round-trip block's rescore_network and rescore_first are set together or not at all")
        if (self.direct_blend_network is None) != (self.direct_blend_weight is None):
            raise ValueError(
                "the round-trip block's direct_blend_network and direct_blend_weight are set together or not at all"
            )
        if self.nondirect_ensemble is not None:
            if len(self.nondirect_ensemble) < 2:
                raise ValueError("nondirect_ensemble requires at least two member networks")
            if len(set(self.nondirect_ensemble)) != len(self.nondirect_ensemble):
                raise ValueError("nondirect_ensemble names a network twice")
            if self.nondirect_network is not None and self.nondirect_ensemble[0] != self.nondirect_network:
                raise ValueError("nondirect_ensemble[0] must match nondirect_network when both are set")
        if self.rich_admission is not None and self.rescore_network is not None:
            raise ValueError("rich RTE admission uses the original one-bond window without two-bond rescoring")
        if self.rich_admission is not None and (self.direct_blend_network is not None or bool(self.nondirect_networks)):
            raise ValueError("rich RTE admission uses the original single-network window without adduct routing")
        if self.nondirect_scan_weight is not None and not self.per_spectrum_routing:
            raise ValueError("nondirect_scan_weight requires per_spectrum_routing=True")
        if self.rich_admission is not None and (self.per_spectrum_routing or self.nondirect_scan_weight is not None):
            raise ValueError("rich RTE admission uses the original single-network window without per-spectrum routing")
        return self


class ScorerPlacesBlock(FrozenModel):

    # T2: the score every database candidate carries into the order (`StructureScoreCandidateGenerator`), the kept
    # answer's, and the documented group's and the catalog route's candidates'.
    database_term: PlaceScorer = PlaceScorer.TOWERS
    # T1: PubChem's first cut, the matched window's order (`PubchemCandidateGenerator`) and its chooser's.
    pubchem_window: PlaceScorer = PlaceScorer.TOWERS
    # T3: the edit generator's parent choice (`EditCandidateGenerator.best_parents`).
    edit_parents: PlaceScorer = PlaceScorer.TOWERS
    # T4 and T5: the score every edit product, written structure and PubChem candidate (also by its parents by
    # window) carries into the order. PubChem's kept candidates are scored again by it when the first cut's scorer is
    # the other.
    group_term: PlaceScorer = PlaceScorer.TOWERS
    # T6: the formula vote the writer's formula selector and the formula ranker read (`TowerFormulaSelector`).
    formula_vote: PlaceScorer = PlaceScorer.TOWERS
    # How the encoder reads a parent at `edit_parents`.
    edit_parent_form: EditParentForm = EditParentForm.OWN

    @model_validator(mode="after")
    def _parent_form_reads_the_encoder(self) -> Self:
        if self.edit_parent_form == EditParentForm.VIRTUAL_PRODUCT and self.edit_parents != PlaceScorer.ROUND_TRIP:
            raise ValueError("edit_parent_form virtual-product is the round-trip encoder's form: give it edit_parents")
        return self

    @property
    def places(self) -> dict[str, PlaceScorer]:
        """Each place by its field's name, with its scorer."""
        return {
            "database_term": self.database_term,
            "pubchem_window": self.pubchem_window,
            "edit_parents": self.edit_parents,
            "group_term": self.group_term,
            "formula_vote": self.formula_vote,
        }

    def given_to(self, scorer: PlaceScorer) -> tuple[str, ...]:
        """The places `scorer` fills, by name."""
        return tuple(place for place, chosen in self.places.items() if chosen == scorer)


class DocumentedBlock(FrozenModel):

    generator: DocumentedGeneratorConfig = DocumentedGeneratorConfig()
    # Which table of documented structures: None is PubChemLite's annotated structures, with their articles and
    # patents; `pubchem` is the structures PubChem records often, with their substance records and articles. None
    # leaves the settings' fingerprint of a profile written before the second table as it was.
    table: str | None = None
    # Added to every candidate's score: this much of its documentation.
    weight: float = Field(default=0.01, ge=0.0)
    # Taken off the score of a candidate only the table of documented structures holds.
    penalty: float = Field(default=0.0, ge=0.0)


class DocumentationRerankBlock(DocumentationRerankConfig):

    # Which table of documented structures, as `DocumentedBlock.table`: None is PubChemLite's.
    table: str | None = "pubchem"


class PubchemLeaderGateBlock(PubchemLeaderGateConfig):

    # Which table of documented structures, as `DocumentedBlock.table`: None is PubChemLite's.
    table: str | None = "pubchem"


class ChannelPriorBlock(FrozenModel):

    table: str = Field(default=CHANNEL_TABLE, min_length=1)
    weights: ChannelPriorConfig = ChannelPriorConfig()


FingerprintReleaseName = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9.-]*$")]


class SharedPubchemFingerprintBlock(FrozenModel):
    """Project-fit checkpoints for A's PubChem view, with one spectrum view policy for the whole bank."""

    networks: tuple[FingerprintReleaseName, ...] = Field(min_length=1)
    views: Literal["single-and-merged", "single"] = "single-and-merged"
    peak_channel: FingerprintReleaseName | None = None

    @model_validator(mode="after")
    def _unique_networks(self) -> Self:
        if len(set(self.networks)) != len(self.networks):
            raise ValueError("Each A fingerprint release appears in the bank once")
        return self


class PublishedFold0FingerprintBlock(FrozenModel):
    """The single original public fold0 checkpoint and its exact serving layout."""

    release: Literal["published-fold0-82855"]


class ListsBlock(FrozenModel):

    views: tuple[ListViewConfig, ...] = Field(min_length=1)
    channel_merge: SlotMergeConfig | None = None
    fusion: ReciprocalRankConfig | None = None
    stages: tuple[StageConfig, ...] = ()

    channel_prior: ChannelPriorBlock | None = None

    # brief 4: the forward score inside formula groups). None is none, so that a profile before them keeps its
    # fingerprint.
    channel_stages: tuple[StageConfig, ...] | None = None
    # The table of documented structures every candidate's `documentation` is read from, for a view ordered by
    # `fit-prior` in a profile whose other blocks read none (the PE twin). None: the other blocks' table.
    documentation_table: str | None = Field(default=None, min_length=1)

    @field_validator("channel_stages")
    @classmethod
    def _no_stage_as_none(cls, stages: tuple[StageConfig, ...] | None) -> tuple[StageConfig, ...] | None:
        return stages or None

    @model_validator(mode="after")
    def _one_list_left(self) -> Self:
        names = [view.name for view in self.views]
        if len(set(names)) != len(names):
            raise ValueError(f"the lists' views each have a name of their own, and they are {', '.join(names)}")
        left = set(names)
        if self.channel_merge is not None:
            merge = self.channel_merge
            for name in (merge.main, merge.channel):
                if name not in left:
                    raise ValueError(f"the channel's merge reads the list {name}, and no view makes it")
            left -= {merge.channel}
        if self.channel_stages and self.channel_merge is None:
            raise ValueError("the channel's stages apply to the list the channel's merge reads, and there is no merge")
        if self.fusion is not None:
            for name in self.fusion.list_names:
                if name not in left:
                    raise ValueError(f"the fusion reads the list {name}, and no view or merge leaves it")
            left = (left - set(self.fusion.list_names)) | {self.fusion.name}
        if len(left) != 1:
            raise ValueError(
                f"the lists' views, merge and fusion leave {len(left)} lists ({', '.join(sorted(left))}), and the "
                "public arm is one"
            )
        return self


class ArmFuserBlock(FrozenModel):

    form: Literal["places", "learned"]
    places: ReciprocalRankConfig | None = None
    fuser: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _form_with_its_settings(self) -> Self:
        if (self.form == "places") != (self.places is not None):
            raise ValueError("the arm fuser's form places takes the block places, and only it")
        if (self.form == "learned") != (self.fuser is not None):
            raise ValueError("the arm fuser's form learned takes a fitted fuser's name, and only it")
        if self.places is not None and set(self.places.list_names) != {OUR_ARM, PUBLIC_ARM}:
            raise ValueError(
                f"the arm fuser merges the lists {OUR_ARM} and {PUBLIC_ARM}, and its weights name "
                f"{', '.join(self.places.list_names)}"
            )
        return self


class WrittenBlock(FrozenModel):

    # A network trained by `decoder train`, with its table of connections (`decoder connections NAME`).
    network: str
    writer: StructureWriterConfig = StructureWriterConfig()
    generator: WrittenGeneratorConfig = WrittenGeneratorConfig()
    # Taken off a written structure's score: the decoder finds its own structures probable by construction.
    penalty: float = Field(default=0.1, ge=0.0)
    # The decoder's share is handed out among the written structures alone, so they can't take it from a database
    # candidate.
    judged_apart: bool = True
    # A structure the edit generator (or PubChem) also proposed stays that group's, as the emulation measured it:
    # it then shares the decoder's vote with the database's candidates, not with the decoder's own favourites.
    defers_to_earlier: bool = True
    # True: the group is in the profile's order and proposes nothing: the decoder writes no structure (a run on a
    # machine without a GPU, where the writer's beam search does not fit the time). A selector fitted with the group
    # still reads the order; its penalty for the group is never paid. None: the decoder writes, as before, and the
    # setting leaves no trace in a profile's settings fingerprint.
    silent: Literal[True] | None = None
    # More decoders that write beside `network`, each with its own table of connections (decision register,

    # same settings, and a structure's log-probability is the log of the mean of their probabilities, a writer that
    # did not finish it counting 0 (`src.decoder.ensemble`). None: `network` alone, as before, and no trace in a
    # profile's settings fingerprint.
    ensemble: tuple[str, ...] | None = Field(default=None, min_length=1)
    # Optional specialized decoder run ONLY on `pure_nondirect` queries (zero `[M+H]+` / `[M-H]-` scans) alongside
    # `base_networks`. Never called on direct or mixed queries (zero direct dilution and zero direct runtime).
    # None leaves `S1-S115` profile settings fingerprints bit-exact unchanged.
    nondirect_only_network: str | None = None

    @property
    def base_networks(self) -> tuple[str, ...]:
        """The decoders that write on every query: `network`, then `ensemble`."""
        return (self.network, *(self.ensemble or ()))

    @property
    def networks(self) -> tuple[str, ...]:
        """All decoders the block loads: `base_networks`, plus optional `nondirect_only_network`."""
        if self.nondirect_only_network is not None:
            return (*self.base_networks, self.nondirect_only_network)
        return self.base_networks

    @model_validator(mode="after")
    def _distinct_writers(self) -> Self:
        if len(set(self.networks)) != len(self.networks):
            raise ValueError("the written group's ensemble names a decoder twice")
        return self


class JudgeBlock(FrozenModel):

    # A network trained by `decoder train`.
    network: str
    share: DecoderShareConfig = DecoderShareConfig()

    # runs"): a candidate's log-probabilities given the spectra and given the formula alone are each the mean of the
    # decoders' (`src.decoder.ensemble`). None: `network` alone, as before, and no trace in a profile's settings
    # fingerprint.
    ensemble: tuple[str, ...] | None = Field(default=None, min_length=1)
    # How an analog-conditioned decoder uses its analog stream while judging (audit `#876`, Blocker 2): None /
    # `default` leaves the analog stream untouched (zero fingerprint trace on existing profiles); `off` disables
    # analog retrieval completely; `self-mask` masks per-candidate matching analog slots by connectivity key.
    analog_mode: AnalogJudgeMode | None = None

    @field_validator("analog_mode")
    @classmethod
    def _default_analog_mode_as_none(cls, value: AnalogJudgeMode | None) -> AnalogJudgeMode | None:
        return None if value == AnalogJudgeMode.DEFAULT else value

    @property
    def networks(self) -> tuple[str, ...]:
        """The decoders that judge: `network`, then the ensemble's."""
        return (self.network, *(self.ensemble or ()))

    @model_validator(mode="after")
    def _distinct_judges(self) -> Self:
        if len(set(self.networks)) != len(self.networks):
            raise ValueError("the judge's ensemble names a decoder twice")
        return self


class SelectorBlock(FrozenModel):

    # A selector fitted by `selector fit`: `data/models/selector/NAME.json`.
    name: str
    # The world prior the selector is moved to at prediction (section 9); None: as fitted.
    world_prior: WorldPrior | None = None
    # The table of documented structures the selector's documentation term was fitted with (`selector fit
    # --extra-term documentation`, section 5, point 7), as the stored selector names it: `pubchem`, or `pubchemlite`
    # for PubChemLite's. A run then reads the table and gives each candidate its documentation, for the selector
    # alone: no group of documented structures, no hand-set term, no re-rank. None: the selector learned no such
    # term, and no settings' fingerprint of a profile written before the field moves.
    documentation_table: str | None = Field(default=None, min_length=1)
    # PubChem's group limit in the order the selector was fitted to, when this profile's generator pools fewer

    # or above the group's size cuts nothing, so both orders are the same order; the profile refuses a limit under
    # its generator's own size. A standalone RTE transfer can explicitly test a wider pool against the frozen
    # selector. None: the selector was fitted to this profile's own limit.
    fitted_pubchem_kept: int | None = Field(default=None, gt=0)


class TableRankerBlock(FrozenModel):

    # A ranker fitted by `table-ranker fit`: `data/models/table_ranker/NAME/`.
    name: str
    # Where it acts: as a column a selector reads (`column`), or in the final order (`main`, `main-unreferenced`).
    place: TableRankerPlace = TableRankerPlace.COLUMN
    # The table of documented structures its column `documentation` was read from, when no other block of the profile
    # reads one: `pubchem` for the twin of a profile whose selector reads it. None: the profile's own table, or none.
    documentation_table: str | None = Field(default=None, min_length=1)


class RulesBlock(FrozenModel):

    names: tuple[CandidateRuleName, ...] = (CandidateRuleName.ADDUCT_ATOMS,)


class SubmittedProbe(FrozenModel):

    filler: int = Field(default=10, ge=0, le=len(PROBE_FILLER_SMILES))
    first: int = Field(default=0, ge=0)
    shown: int = Field(default=15, ge=1)
    seed: int = 0

    @model_validator(mode="after")
    def _fits_a_ranking(self) -> Self:
        if self.filler + self.shown > TOP_K:
            raise ValueError(
                f"a ranking holds {TOP_K} candidates: {self.filler} fillers and {self.shown} shown are more"
            )
        return self

    @property
    def expected_value(self) -> float:
        """What a true structure among the shown candidates scores on average."""
        return recall_probe_expected_value(self.filler, self.shown)

    @property
    def depth(self) -> int:
        """How many candidates of the order the probe reads: the place after the last one shown."""
        return self.first + self.shown


class AdductSpectrumVoteBlock(FrozenModel):
    """A signed spectrum predictor applied to the finished B list on non-direct ions."""

    release: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    recipe: Literal["loss", "nonlinear", "energy", "isomer"]
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @property
    def relative_path(self) -> str:
        return f"models/adduct_spectrum/{self.release}/model.npz"


class FragmentVoteBlock(FrozenModel):

    networks: tuple[str, ...] = Field(min_length=1, max_length=2)
    judge_weight: float = Field(default=0.25, gt=0)


class PipelineProfile(FrozenModel):

    # A named profile's name is its file's in `src/pipeline/profiles/`. None for one made from command-line options.
    name: str | None = None
    description: str = ""
    spectra: SpectraBlock = SpectraBlock()
    databases: DatabasesBlock = DatabasesBlock()
    library: LibraryBlock = LibraryBlock()
    analogs: AnalogsBlock = AnalogsBlock()

    analog_max: AnalogMaxConfig | None = None
    fingerprint: FingerprintBlock | None = None
    catalog_fingerprint: CatalogFingerprintBlock | None = None
    towers: TowersBlock | None = None
    # Both need the towers, which choose the structures to edit, or among PubChem's, and score what comes of it.
    edits: EditsBlock | None = None
    pubchem: PubchemBlock | None = None

    # order the block fingerprint_separation. None in every profile before it, so no fingerprint moved.
    pubchem_edits: PubchemEditsBlock | None = None

    # profile before it, so no settings fingerprint moves.
    regioisomers: RegioisomerConfig | None = None

    # Pass-1 `pubchem_edits` so `pool_groups` and `PoolSelector` `TermsOrder` stay untouched, and default None keeps
    # every stored S1-S107 settings fingerprint bit-exact.
    pubchem_edit_augmenter: PubchemEditAugmenterConfig | None = None
    # Opt-in GBDT PubChem first-stage chooser model under `models/pubchem_chooser/<name>.json`

    pubchem_chooser_model: str | None = None
    # Opt-in rich multi-signal edit-parent ranker model under `models/edit_parent_ranker/<name>.json`

    edit_parent_ranker_model: str | None = None

    # pubchem_edits) with analog_score & pt-fp-sep hydration -> Pass 2 learned ranker over unpinned seats with strict
    # True Seat-Pinning. Default None preserves every stored S70-S104 fingerprint bit-for-bit.
    two_pass_shortlist: bool | None = None
    # Needs no network: the documented structures of the mass, and each candidate's documentation in the order.
    documented: DocumentedBlock | None = None

    # whose precursors are nearly exact; None reads the mass error as a tie-break only, as every profile before.
    mass_error: MassErrorTermConfig | None = None

    likeness: LikenessBlock | None = None

    fragment_judge: FragmentJudgeBlock | None = None

    chooser_records: ChooserRecordsBlock | None = None
    # Needs the towers too, which choose the formulas to write for and score the structures written.
    written: WrittenBlock | None = None

    # before it, so no settings fingerprint moves.
    catalog_analog_bridge: CatalogAnalogBridgeConfig | None = None

    # from Arm D (novel written Top-30) with O(1) beam∩PubChem hash rescue and a 3-Tier Analytical Shield.
    # Default None leaves every stored S1-S109 settings fingerprint bit-exact.
    dual_arm_stage_a: DualArmStageAConfig | None = None

    # Default None leaves every stored S1-S110 settings fingerprint bit-exact.
    dual_arm_arbitrator: DualArmArbitratorConfig | None = None
    # Optional decoupled group configs and decoder softmax temperature (`tau=4.0`) for `PoolSelector_R`.
    selector_pool_groups: tuple[PoolGroupConfig, ...] | None = None
    selector_decoder_temperature: float | None = Field(default=None, gt=0.0)
    judge: JudgeBlock | None = None

    # fingerprint moved.
    generated_tower: GeneratedTowerBlock | None = None

    # None in every profile before it, so no fingerprint moved.
    fingerprint_separation: FingerprintSeparationBlock | None = None

    # before it, so no fingerprint moved.
    round_trip: RoundTripBlock | None = None

    # moved: every place is the towers'.
    scorer_places: ScorerPlacesBlock | None = None

    # before it, so no fingerprint moved.
    public_sources: PublicSourcesBlock | None = None
    rules: RulesBlock = RulesBlock()
    # How the scores become one ranking. The order `ranker` needs `ranker`: a pool ranker saved by `ranker validate`.
    order: PoolOrder = PoolOrder.CONFIDENT_LIBRARY
    ranker: str | None = None

    # every profile before it, so no fingerprint moved.
    selector: SelectorBlock | None = None

    table_ranker: TableRankerBlock | None = None

    selector_rank_correction: str | None = Field(default=None, min_length=1)
    adduct_spectrum_vote: AdductSpectrumVoteBlock | None = None
    pubchem_ion_vector: Literal["shared", "ion"] | None = None
    b_downstream: DownstreamCalibration | None = None
    glmr_isomer_bundle_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    b_crossover_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    # profile before it, so no fingerprint moved.
    fragment_vote: FragmentVoteBlock | None = None
    # Post-emission s0/fragnet calibration for the B arm.
    spectral_order: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9.-]*$")
    spectral_source_order: SourcePolicy | None = None
    natural_fragnet: NaturalFragnetVersion | None = None
    # Optional energy-mapped library reranking within the final 25 distinct candidates.
    energy_library_rerank: Literal["rte-1b-all-sparse64"] | None = None

    # always; the ranking then keeps the candidates of these groups, the padding counting as the database's.
    # Example: `("written",)` submits the decoder's written structures alone. Kept sorted, so that the settings'
    # fingerprint doesn't depend on the order they were named in.
    submitted_groups: tuple[PoolGroupName, ...] | None = None

    # `submitted_groups`: the ranking is made as always, then cut and drawn as the block says.
    submitted_probe: SubmittedProbe | None = None

    # profile before it, so no fingerprint moved.
    documentation_rerank: DocumentationRerankBlock | None = None

    # in every profile before it, so no fingerprint moved.
    pubchem_leader_gate: PubchemLeaderGateBlock | None = None

    # profile submits unless an arm fuser merges it with our arm. None in every profile before it, so no fingerprint
    # moved.
    lists: ListsBlock | None = None

    arm_fuser: ArmFuserBlock | None = None

    shared_pubchem_arm: ListsBlock | None = None
    # A-only fingerprint bank. Each native release owns its checkpoint, selected positions and fit provenance.
    shared_pubchem_fingerprint: SharedPubchemFingerprintBlock | PublishedFold0FingerprintBlock | None = None
    final_rank_fusion: RankFusionSettings | None = None
    # Stages after the arms, in run order, behind the documentation in rank form and PubChem's leader first (spec
    # 0067, section 4.4). An empty tuple is None, so that one method has one fingerprint.
    final_stages: tuple[StageConfig, ...] | None = None


    decoder_precision: DecoderPrecision | None = None

    # fingerprint moved. A run reads it from step 4 of the spec; until then a pipeline with it is refused.
    reference_evidence: ReferenceEvidenceBlock | None = None

    @field_validator("decoder_precision")
    @classmethod
    def _bfloat16_as_none(cls, precision: DecoderPrecision | None) -> DecoderPrecision | None:
        return None if precision == DecoderPrecision.BFLOAT16 else precision

    @field_validator("final_stages")
    @classmethod
    def _no_stage_as_none(cls, stages: tuple[StageConfig, ...] | None) -> tuple[StageConfig, ...] | None:
        return stages or None

    @field_validator("submitted_groups")
    @classmethod
    def _sorted_once_each(cls, groups: tuple[PoolGroupName, ...] | None) -> tuple[PoolGroupName, ...] | None:
        if groups is None:
            return None
        if not groups:
            raise ValueError("submitted_groups names no group: a ranking would hold nothing")
        return tuple(sorted(set(groups)))

    @model_validator(mode="after")
    def _blocks_fit_together(self) -> Self:
        if self.b_crossover_sha256 is not None and (
            self.shared_pubchem_arm is not None
            or self.lists is not None
            or self.spectral_order is not None
            or self.submitted_probe is not None
            or self.submitted_groups
            or self.selector_rank_correction is None
            or self.round_trip is None
            or self.fragment_judge is None
            or self.fragment_judge.network is None
        ):
            raise ValueError(
                "the generated-seat crossover needs standalone B's final list, native RTE and forward model"
            )
        if self.natural_fragnet and not self.spectral_order:
            raise ValueError("Natural-product fragnet requires a spectral ordering profile")
        if self.spectral_source_order and not self.spectral_order:
            raise ValueError("Spectral source ordering requires a spectral parent")
        if self.analog_max is not None:
            if self.analogs.encoder is not None:
                raise ValueError("analog_max needs one modified-cosine rescored binned index")
            self.analog_max.shared_hit_depth(self.analogs.rescoring, self.analogs.generator.hits)
        likeness_chooses_pubchem = self.likeness is not None and self.likeness.chooses_pubchem
        self._check_scorer_places()
        self._check_combined_keeper()
        # Every place is the encoder's: the blocks that read the towers' places read the encoder there.
        scored = self.towers is not None or self.leaves_no_place_to_towers
        for block in ("edits", "pubchem", "pubchem_edits", "written"):
            if getattr(self, block) is not None and not scored:
                if block == "pubchem" and likeness_chooses_pubchem:
                    continue
                raise ValueError(f"the block {block} needs the block towers, and the profile has none")
        if likeness_chooses_pubchem and self.pubchem is None:
            raise ValueError("the likeness chooses PubChem's structures, and the profile has no block pubchem")
        if self.catalog_fingerprint is not None and not scored:
            raise ValueError("catalog fingerprint proposals need a tower scorer")
        if self.regioisomers is not None and not scored and self.regioisomers.precut_network is None:
            raise ValueError(
                "the block regioisomers needs a structure/round-trip scorer (or regioisomers.precut_network)"
            )
        pe_aug = self.pubchem_edit_augmenter
        if pe_aug is not None:
            if self.pubchem_edits is not None:
                raise ValueError(
                    "pubchem_edit_augmenter cannot be combined with Pass-1 pubchem_edits: choose one PubChem edit stage"
                )
            pe_guard = self.effective_pubchem_edit_augmenter_guard
            assert pe_guard is not None
            if not scored and pe_guard.precut_network is None:
                raise ValueError(
                    "the block pubchem_edit_augmenter needs a structure/round-trip scorer (or guard.precut_network)"
                )
            if pe_aug.generator.window_order == WindowOrder.SEPARATION and self.fingerprint_separation is None:
                raise ValueError(
                    "pubchem_edit_augmenter orders its windows by the separation score, and the profile has no block "
                    "fingerprint_separation"
                )
            if pe_aug.generator.window_order == WindowOrder.ROUND_TRIP and self.round_trip is None:
                raise ValueError(
                    "pubchem_edit_augmenter orders its windows by the round-trip encoder, and the profile has no "
                    "block round_trip"
                )
        if self.two_pass_shortlist and self.regioisomers is None and pe_aug is None:
            raise ValueError("two_pass_shortlist requires the regioisomers block (or pubchem_edit_augmenter)")
        if self.pubchem_chooser_model is not None and (self.pubchem is None or self.pubchem.generator.chooser is None):
            raise ValueError("pubchem_chooser_model requires pubchem.generator.chooser")
        if self.edit_parent_ranker_model is not None and self.edits is None:
            raise ValueError("edit_parent_ranker_model requires the edits block")
        if self.dual_arm_stage_a is not None and (self.written is None or self.written.silent):
            raise ValueError("dual_arm_stage_a requires an active (non-silent) written block")
        if self.dual_arm_stage_a is not None and self.dual_arm_arbitrator is not None:
            raise ValueError("dual_arm_stage_a and dual_arm_arbitrator are mutually exclusive")
        if self.dual_arm_arbitrator is not None:
            if self.written is None or self.written.silent:
                raise ValueError("dual_arm_arbitrator requires an active (non-silent) written block")
            if self.selector_rank_correction is None:
                raise ValueError(
                    "dual_arm_arbitrator requires selector_rank_correction naming the fitted wide-v6 asset"
                )
        if self.catalog_analog_bridge is not None:
            if self.written is None:
                raise ValueError("the block catalog_analog_bridge needs the block written")
            if self.catalog_analog_bridge.mode == "cat_dual_fg" and self.fragment_judge is None:
                raise ValueError("catalog_analog_bridge mode 'cat_dual_fg' needs the block fragment_judge")
            if self.catalog_analog_bridge.sources == ("pubchem",) and self.pubchem is None:
                raise ValueError("catalog_analog_bridge reading only 'pubchem' needs the block pubchem")
            if self.catalog_analog_bridge.sources == ("edits",) and self.edits is None:
                raise ValueError("catalog_analog_bridge reading only 'edits' needs the block edits")
            if (
                set(self.catalog_analog_bridge.sources) == {"pubchem", "edits"}
                and self.pubchem is None
                and self.edits is None
            ):
                raise ValueError(
                    "catalog_analog_bridge reading only 'pubchem' and 'edits' needs at least one of those blocks"
                )
        choosers = [
            self.edits is not None and self.edits.generator.parent_chooser is not None,
            self.pubchem is not None and self.pubchem.generator.chooser is not None,
            self.written is not None and self.written.generator.chooser is not None,
        ]
        if any(choosers) != (self.chooser_records is not None):
            raise ValueError("a first-stage chooser and the block chooser_records go together: one without the other")
        made = {PoolGroupName.DATABASE, *(group.name for group in self.pool_groups)}
        if self.regioisomers is not None:
            made.add(PoolGroupName.REGIOISOMERS)
        if self.pubchem_edit_augmenter is not None:
            made.add(PoolGroupName.PUBCHEM_EDITS)
        for group in self.submitted_groups or ():
            if group not in made:
                raise ValueError(f"submitted_groups names {group.value}, and the profile has no block {group.value}")
        if self.selector_pool_groups is not None:
            for group in self.selector_pool_groups:
                if group.name not in made:
                    raise ValueError(
                        f"selector_pool_groups names {group.name.value}, "
                        f"and the profile has no block {group.name.value}"
                    )
                if self.dual_arm_arbitrator is not None and any(
                    group.name == PoolGroupName.WRITTEN for group in self.selector_pool_groups
                ):
                    raise ValueError(
                        "PoolSelector_R selector_pool_groups cannot include WRITTEN when dual_arm_arbitrator is active"
                    )
        if self.order in TOWER_ORDERS and not scored:
            raise ValueError(f"the order {self.order.value} reads the towers' score, and the profile has no towers")
        if self.order in FINGERPRINT_ORDERS and self.fingerprint is None:
            raise ValueError(
                f"the order {self.order.value} reads the fingerprint score, and the profile has no fingerprint block"
            )
        if self.decoder_precision is not None and self.judge is None and self.written is None:
            raise ValueError("decoder_precision is the structure decoder's, and the profile has no judge nor written")
        if self.order == PoolOrder.NATURAL_LIKENESS and self.likeness is None:
            raise ValueError("the order natural-likeness reads the likeness, and the profile has no block likeness")
        if self.order == PoolOrder.DOCUMENTATION and self.documented is None:
            raise ValueError("the order documentation reads the documentation, and the profile has no block documented")
        if self.pubchem is not None and self.pubchem.generator.separation_first and self.fingerprint_separation is None:
            raise ValueError(
                "PubChem's separation_first reads the separation score, and the profile has no block "
                "fingerprint_separation"
            )
        if self.pubchem_ion_vector is not None and (
            self.pubchem is None
            or self.pubchem.generator.round_trip_only
            or self.pubchem.generator.has_lists
            or self.round_trip is None
            or self.round_trip.network != "rte-1b-all-everything"
            or self.round_trip.rescore_network is not None
            or self.round_trip.direct_blend_network is not None
            or bool(self.round_trip.nondirect_networks)
            or self.round_trip.rich_admission is not None
            or self.shared_pubchem_fingerprint is not None
            or self.keeps_window_fit
            or (self.likeness is not None and self.likeness.chooses_pubchem)
            or any(self.place_scorer(place) != PlaceScorer.ROUND_TRIP for place in ("pubchem_window", "group_term"))
        ):
            raise ValueError("PubChem ion correction requires the standalone native B window and native group scores")
        if self.pubchem is not None and self.pubchem.generator.round_trip_only:
            if self.likeness is not None and self.likeness.chooses_pubchem:
                raise ValueError("the standalone round-trip list cannot use a likeness cut")
            if any(self.place_scorer(place) != PlaceScorer.ROUND_TRIP for place in ("pubchem_window", "group_term")):
                raise ValueError("the standalone encoder list carries the round-trip group score")
        if (
            self.round_trip is not None
            and self.round_trip.rich_admission is not None
            and (self.pubchem is None or not self.pubchem.generator.round_trip_only)
        ):
            raise ValueError("rich RTE admission requires the standalone PubChem RTE list")
        round_trip_list = self.pubchem is not None and bool(self.pubchem.generator.round_trip_first)
        round_trip_places = self.scorer_places is not None and bool(self.scorer_places.given_to(PlaceScorer.ROUND_TRIP))
        round_trip_pe_edits = (
            self.pubchem_edits is not None and self.pubchem_edits.generator.window_order == WindowOrder.ROUND_TRIP
        ) or (
            self.pubchem_edit_augmenter is not None
            and self.pubchem_edit_augmenter.generator.window_order == WindowOrder.ROUND_TRIP
        )
        if self.round_trip is not None and not (round_trip_list or round_trip_places or round_trip_pe_edits):
            raise ValueError(
                "the block round_trip is read by PubChem's round_trip_first or by a place of scorer_places given to "
                "round-trip, and the profile has neither"
            )
        if self.pubchem is not None and self.pubchem.generator.round_trip_first and self.round_trip is None:
            raise ValueError(
                "PubChem's round_trip_first reads the round-trip encoder, and the profile has no block round_trip"
            )
        if self.round_trip is not None and self.round_trip.rescore_network is not None and round_trip_places:
            raise ValueError(
                "the round-trip block's rescore_network orders PubChem's round-trip list again: a place of "
                "scorer_places reads one score a structure, and the rescored window holds two scales"
            )
        if (
            self.pubchem_edits is not None
            and self.pubchem_edits.generator.window_order == WindowOrder.SEPARATION
            and self.fingerprint_separation is None
        ):
            raise ValueError(
                "pubchem_edits orders its windows by the separation score, and the profile has no block "
                "fingerprint_separation"
            )
        if (
            self.pubchem_edits is not None
            and self.pubchem_edits.generator.window_order == WindowOrder.ROUND_TRIP
            and self.round_trip is None
        ):
            raise ValueError(
                "pubchem_edits orders its windows by the round-trip encoder, and the profile has no block round_trip"
            )
        if self.pubchem_leader_gate is not None:
            self._check_pubchem_leader_gate(self.pubchem_leader_gate)
        self._check_native_separation()
        self._check_ranking_regime(made)
        self._check_fitted_pubchem_kept()
        tables = self._documentation_tables()
        if self.pubchem is not None and self.pubchem.generator.documented_first and not tables:
            raise ValueError(
                "PubChem's documented_first reads a table of documented structures, and the profile names none: set "
                "pubchem.documentation_table"
            )
        if len(set(tables.values())) > 1:
            raise ValueError(
                f"the blocks {', '.join(tables)} read one table of documented structures: they name "
                + ", ".join(f"{table} ({block})" for block, table in tables.items())
            )
        if (self.order == PoolOrder.RANKER) != (self.ranker is not None):
            raise ValueError("the order ranker and a ranker's name go together: the profile has one without the other")
        if self.generated_tower is not None:
            if self.towers is None or len(self.towers.networks) != 1:
                raise ValueError(
                    "the block generated_tower reads one spectrum tower: the block towers names one network"
                )
            if self.record_reader is None:
                raise ValueError(
                    "the block generated_tower reads synthetic records: the profile needs chooser_records, or a "
                    "fragment judge that reads records (a grid)"
                )
        if self.selector is not None and self.order == PoolOrder.RANKER:
            raise ValueError("a selector orders in place of the profile's order: it does not go with the order ranker")
        if self.order != PoolOrder.RANKER:
            # Raises for an order that gives no score to take a penalty off or to add the judge's share to.
            pool_orderer(self.order, **self.orderer_settings)
            if self.selector_pool_groups is not None or self.selector_decoder_temperature is not None:
                pool_orderer(self.order, **self.selector_orderer_settings)
        return self

    def _check_combined_keeper(self) -> None:
        """Refuses a written group's combined keeper (arm WK) whose networks differ from the ones the profile's own
        blocks read: the fragment judge's generator, the block `round_trip`'s encoder and the network of
        `fingerprint_separation` (not a native one). A twin and its served profile then swap them together."""
        keep = self.written.generator.combined_keep if self.written is not None else None
        if keep is None:
            return
        judge = self.fragment_judge
        if judge is not None and judge.network != keep.judge:
            raise ValueError(f"the combined keeper's judge {keep.judge} is not the fragment judge's ({judge.network})")
        if self.round_trip is not None and self.round_trip.network != keep.encoder:
            raise ValueError(
                f"the combined keeper's encoder {keep.encoder} is not the block round_trip's "
                f"({self.round_trip.network})"
            )
        separation = self.fingerprint_separation
        if separation is not None and (
            separation.network != keep.fingerprint or separation.kind == SeparationKind.NATIVE
        ):
            raise ValueError(
                f"the combined keeper's fingerprint {keep.fingerprint} is not the separation score's network "
                f"({separation.network})"
            )

    def _check_scorer_places(self) -> None:
        places = self.scorer_places
        if places is None:
            return
        encoder_places = places.given_to(PlaceScorer.ROUND_TRIP)
        if encoder_places and self.round_trip is None:
            raise ValueError(
                f"the places {', '.join(encoder_places)} are given to the round-trip encoder, and the profile has no "
                "block round_trip"
            )
        towers_places = places.given_to(PlaceScorer.TOWERS)
        if towers_places and self.towers is None:
            raise ValueError(
                f"the places {', '.join(towers_places)} are left to the towers, and the profile has no block towers"
            )
        if not towers_places and self.towers is not None and self.generated_tower is None:
            raise ValueError(
                "scorer_places leaves no place to the towers: drop the block towers, so that the run loads none"
            )

    @property
    def leaves_no_place_to_towers(self) -> bool:
        """Whether the block `scorer_places` gives every place to the round-trip encoder."""
        return self.scorer_places is not None and not self.scorer_places.given_to(PlaceScorer.TOWERS)

    def place_scorer(self, place: str) -> PlaceScorer:
        """Which scorer fills `place` (a field of `ScorerPlacesBlock`): the towers' in a profile without the block."""
        return PlaceScorer.TOWERS if self.scorer_places is None else self.scorer_places.places[place]

    @property
    def towers_term(self) -> TowersTerm | None:
        database, group = self.place_scorer("database_term"), self.place_scorer("group_term")
        if database != group:
            return None
        return TowersTerm.ROUND_TRIP if database == PlaceScorer.ROUND_TRIP else TowersTerm.TOWERS

    def _check_pubchem_leader_gate(
        self, gate: PubchemLeaderGateConfig, reader: str = "the block pubchem_leader_gate"
    ) -> None:
        """Refuses a gate whose group or fit the profile does not make."""
        if self.pubchem is None:
            raise ValueError(f"{reader} reads PubChem's group, and the profile has no block pubchem")
        self._check_fit(gate.fit, reader)

    def _check_fit(self, fit: LeaderFit, reader: str) -> None:
        """Refuses a rule that reads a fit no block of the profile gives."""
        fit_blocks = {
            LeaderFit.SEPARATION: "fingerprint_separation",
            LeaderFit.TOWERS: "towers",
            LeaderFit.FRAGMENTS: "fragment_judge",
        }
        if getattr(self, fit_blocks[fit]) is None:
            raise ValueError(f"{reader} reads {fit.value}, and the profile has no block {fit_blocks[fit]}")

    def _check_native_separation(self) -> None:
        if self.fingerprint_separation is None or self.fingerprint_separation.kind != SeparationKind.NATIVE:
            return
        readers = {
            "PubChem's separation_first": self.pubchem is not None and bool(self.pubchem.generator.separation_first),
            "pubchem_edits' window order": self.pubchem_edits is not None
            and self.pubchem_edits.generator.window_order == WindowOrder.SEPARATION,
            "pubchem_edit_augmenter's window order": self.pubchem_edit_augmenter is not None
            and self.pubchem_edit_augmenter.generator.window_order == WindowOrder.SEPARATION,
            "the block lists": self.lists is not None,
            "the PubChem leader gate": self.pubchem_leader_gate is not None,
        }
        named = [name for name, reads in readers.items() if reads]
        if named:
            raise ValueError(
                f"a native separation score is read by the pool's column alone, and {', '.join(named)} would read it"
            )

    def _check_fitted_pubchem_kept(self) -> None:
        """Check reuse of a frozen selector across a PubChem pool change.

        A capped chooser must stay within the fitted limit. The standalone encoder experiment can admit more
        candidates, with the original limit used only to identify the selector's scoring settings.
        """
        fitted = self.selector.fitted_pubchem_kept if self.selector is not None else None
        if fitted is None:
            return
        if self.pubchem is not None and self.pubchem.generator.round_trip_only:
            # This experiment changes candidate membership on purpose. The final selector reads its
            # original scoring recipe; the actual generator and group limit still admit the new depth.
            return
        if self.pubchem is None or self.pubchem.generator.has_lists:
            raise ValueError(
                "fitted_pubchem_kept stands for a PubChem group of the chooser alone, and the profile has none"
            )
        if fitted < self.pubchem.generator.pooled:
            raise ValueError(
                f"the selector's fitted PubChem limit {fitted} would cut the group the generator pools "
                f"({self.pubchem.generator.pooled})"
            )

    def _check_ranking_regime(self, made: set[PoolGroupName]) -> None:
        if self.b_downstream is not None and (self.selector_rank_correction is None or self.lists is not None):
            raise ValueError("B downstream calibration needs the original single-arm selector correction")
        if self.selector_rank_correction and self.selector is None:
            raise ValueError("The rank correction requires a selector")
        if self.arm_fuser is not None and self.lists is None:
            raise ValueError("the arm fuser merges our arm with the public arm, and the profile has no block lists")
        if self.final_rank_fusion is not None and self.shared_pubchem_arm is None:
            raise ValueError("Final rank fusion needs both A and B")
        if self.shared_pubchem_fingerprint is not None and (
            self.shared_pubchem_arm is None
            or not any(
                view.name == "channel" and view.groups == (PoolGroupName.PUBCHEM,) and view.order == ViewOrder.FIT_PRIOR
                for view in self.shared_pubchem_arm.views
            )
        ):
            raise ValueError("The A fingerprint bank needs a shared fit-and-documentation PubChem view")
        if self.shared_pubchem_arm is not None:
            if self.pubchem is None or self.table_ranker is None:
                raise ValueError("the shared PubChem arm needs PubChem's group and the table ranker")
            if self.catalog_fingerprint is not None or self.submitted_probe is not None or self.submitted_groups:
                raise ValueError("the shared PubChem arm ranks the full regular retrieval pool")
            arm = self.pubchem_arm_profile()
            if arm.keeps_window_fit or self.shared_pubchem_arm.channel_prior is not None:
                raise ValueError("the shared PubChem arm reads the kept candidates and their scored columns")
            parent = self.shared_parent()
            if (arm.reads_documentation, arm.documentation_table) != (
                parent.reads_documentation,
                parent.documentation_table,
            ):
                raise ValueError("the shared PubChem arm reads the same documentation table as the parent")
        stages = list(self.final_stages or ())
        if self.lists is not None:
            for view in self.lists.views:
                for group in view.groups:
                    if group not in made:
                        raise ValueError(
                            f"the view {view.name} reads the group {group.value}, and the profile has no block "
                            f"{group.value}"
                        )
                self._check_view_order(view)
            if self.lists.channel_prior is not None and self.pubchem is None:
                raise ValueError("the channel's prior is PubChem's candidates', and the profile has no block pubchem")
            merge = self.lists.channel_merge
            if merge is not None:
                self._check_fit(merge.fit, "the channel's merge")
                self._check_prior(merge.prior, "the channel's merge")
            stages += [*self.lists.stages, *(self.lists.channel_stages or ())]
        views = {view.name for view in self.lists.views} if self.lists is not None else set()
        for stage in stages:
            if stage.kind in DOCUMENTATION_STAGES and not self._documentation_tables():
                raise ValueError(
                    f"the stage {stage.kind} reads the documentation, and the profile reads no table of documented "
                    "structures"
                )
            if isinstance(stage, PubchemLeaderGateStageConfig):
                self._check_pubchem_leader_gate(stage, f"the stage {stage.kind}")
            read = {"leader-second": [getattr(stage, "list", "")], "fill": list(getattr(stage, "lists", ()))}
            for name in read.get(stage.kind, ()):
                if name not in views:
                    raise ValueError(f"the stage {stage.kind} reads the list {name}, and no view makes it")
            reads_column = isinstance(stage, FormulaGroupStageConfig) or (
                isinstance(stage, GroupPlaceStageConfig) and stage.test == GroupPlaceTest.MARGIN
            )
            if reads_column and stage.column in COLUMN_BLOCKS:
                block = COLUMN_BLOCKS[stage.column]
                if getattr(self, block) is None:
                    raise ValueError(
                        f"the stage {stage.kind} reads the column {stage.column}, and the profile has no block {block}"
                    )
            if isinstance(stage, GroupPlaceStageConfig):
                for group_place in stage.places:
                    if group_place.group not in made:
                        raise ValueError(
                            f"the stage {stage.kind} gives a place to the group {group_place.group.value}, and the "
                            f"profile has no block {group_place.group.value}"
                        )
        self._check_reference_hit_stage(stages)

    def _check_reference_hit_stage(self, stages: Sequence[StageConfig]) -> None:
        """Refuses a stage `reference-hit` that is no final stage, a second one, and a library that was never
        registered: the builder reads one index for the profile's final stage, and `ProfileFiles` lists its files."""
        named = [stage for stage in stages if isinstance(stage, ReferenceHitStageConfig)]
        final = [stage for stage in self.final_stages or () if isinstance(stage, ReferenceHitStageConfig)]
        if len(named) > len(final):
            raise ValueError("the stage reference-hit is a final stage: it reads the order the ranking is cut from")
        if len(final) > 1:
            raise ValueError("a profile has one stage reference-hit: name every library in its references")
        for stage in final:
            unknown = [name for name in stage.references if name not in PUBLIC_REFERENCE_FILES]
            if unknown:
                raise ValueError(
                    f"the stage {stage.kind} reads the unknown library {unknown[0]!r}; known: "
                    f"{', '.join(PUBLIC_REFERENCE_FILES)}"
                )

    @property
    def reference_hit_stage(self) -> ReferenceHitStageConfig | None:
        return next((stage for stage in self.final_stages or () if isinstance(stage, ReferenceHitStageConfig)), None)

    def _check_view_order(self, view: ListViewConfig) -> None:
        """Refuses a view whose order reads what the profile does not give: the channel's order reads PubChem's group,
        the separation score and the channel's prior; the order fit-prior the separation score and the
        documentation."""
        if view.order == ViewOrder.OURS:
            return
        reader = f"the view {view.name}, ordered by {view.order.value},"
        if view.order == ViewOrder.TABLE_RANKER:

            if self.table_ranker is None:
                raise ValueError(f"{reader} reads the table ranker's score, and the profile has no block table_ranker")
            return
        self._check_fit(LeaderFit.SEPARATION, reader)
        if view.order == ViewOrder.CHANNEL:
            if view.groups != (PoolGroupName.PUBCHEM,):
                raise ValueError(
                    f"{reader} standardises PubChem's window's fit: it reads the group pubchem alone, not "
                    + "+".join(group.value for group in view.groups)
                )
            self._check_prior(PriorColumn.CHANNEL, reader)
        else:
            self._check_prior(PriorColumn.DOCUMENTATION, reader)

    def _check_prior(self, prior: PriorColumn, reader: str) -> None:
        """Refuses a rule that reads a prior no block of the profile fills."""
        if prior == PriorColumn.CHANNEL and (self.lists is None or self.lists.channel_prior is None):
            raise ValueError(
                f"{reader} reads the prior channel_prior, and the profile has no block lists.channel_prior"
            )
        if prior == PriorColumn.DOCUMENTATION and not self._documentation_tables():
            raise ValueError(
                f"{reader} reads the prior documentation, and the profile reads no table of documented structures"
            )

    @property
    def pool_groups(self) -> tuple[PoolGroupConfig, ...]:
        groups = []
        if self.edits is not None:
            groups.append(PoolGroupConfig(name=PoolGroupName.EDITS, penalty=self.edits.penalty))
        if self.pubchem is not None:
            groups.append(
                PoolGroupConfig(
                    name=PoolGroupName.PUBCHEM,
                    penalty=self.pubchem.penalty,
                    judged_apart=True,

                    kept=self.pubchem.generator.group_size_at_most
                    if self.pubchem.generator.has_lists
                    else self.pubchem.generator.pooled,
                )
            )
        if self.pubchem_edits is not None:
            groups.append(PoolGroupConfig(name=PoolGroupName.PUBCHEM_EDITS, penalty=self.pubchem_edits.penalty))
        if self.documented is not None:
            # Before the written structures, which defer to an earlier group: a documented structure the decoder
            # also wrote stays a documented one.
            groups.append(PoolGroupConfig(name=PoolGroupName.DOCUMENTED, penalty=self.documented.penalty))
        if self.written is not None:
            # Its structures are already the decoder's most probable 25: no second cut by the pool's order.
            groups.append(
                PoolGroupConfig(
                    name=PoolGroupName.WRITTEN,
                    penalty=self.written.penalty,
                    judged_apart=self.written.judged_apart,
                    defers_to_earlier=self.written.defers_to_earlier,
                )
            )
        if self.catalog_fingerprint is not None:
            groups.append(
                PoolGroupConfig(
                    name=PoolGroupName.CATALOG_FINGERPRINT,
                    penalty=self.catalog_fingerprint.penalty,
                    judged_apart=self.catalog_fingerprint.judged_apart,
                )
            )
        return tuple(groups)

    @property
    def selector_orderer_settings(self) -> dict[str, Any]:
        """`orderer_settings` as the profile's selector was fitted to them: honours `selector_pool_groups` (for
        `PoolSelector_R` separating `REGIOISOMERS`/`PUBCHEM_EDITS` with zero `WRITTEN`), `selector_decoder_temperature`
        (`tau = 4.0`), and PubChem's `fitted_pubchem_kept` when set. The generator and admission use the profile's
        actual `orderer_settings`."""
        settings = self.orderer_settings
        if self.selector_pool_groups is not None:
            settings["pool_groups"] = self.selector_pool_groups
        if self.selector_decoder_temperature is not None and settings["decoder_share"] is not None:
            settings["decoder_share"] = settings["decoder_share"].model_copy(
                update={"temperature": self.selector_decoder_temperature}
            )
        fitted = self.selector.fitted_pubchem_kept if self.selector is not None else None
        if fitted is None:
            return settings
        settings["pool_groups"] = tuple(
            group.model_copy(update={"kept": fitted}) if group.name == PoolGroupName.PUBCHEM else group
            for group in settings["pool_groups"]
        )
        return settings

    @property
    def orderer_settings(self) -> dict[str, Any]:
        """What `pool_orderer` takes beside the order and a fitted ranker: a block that is None takes nothing off
        and adds nothing."""
        return {
            "library_confidence": self.library.confidence,
            "tower_weight": self.towers.weight if self.towers else DEFAULT_TOWER_WEIGHT,
            "decoder_share": self.judge.share if self.judge else None,
            "pool_groups": self.pool_groups,
            "catalog_fingerprint_weight": self.catalog_fingerprint.weight if self.catalog_fingerprint else 0.0,
            "documentation_weight": self.documented.weight if self.documented else 0.0,
            "mass_error_term": self.mass_error,
            "likeness_weight": self.likeness.weight if self.likeness else 0.0,
            "likeness_groups": self.likeness.groups if self.likeness else (),
            "fragment_share": self.fragment_judge.share if self.fragment_judge else None,
        }

    @property
    def keeps_window_fit(self) -> bool:
        if self.lists is None or self.pubchem is None or self.fingerprint_separation is None:
            return False
        merge = self.lists.channel_merge
        channel = any(view.order == ViewOrder.CHANNEL for view in self.lists.views)
        return channel or (merge is not None and merge.lead_in_spreads)

    @property
    def reads_documentation(self) -> bool:
        return bool(self._documentation_tables())

    @property
    def documentation_table(self) -> str | None:
        """The table of documented structures a run reads (`reads_documentation`), the one every block names, as
        `DocumentedBlock.table` names it: None is PubChemLite's.

        Example: S35's profile with `selector=SelectorBlock(name="pch-st-r450w-n10-doc", documentation_table="pubchem")`
        reads `pubchem`; with `documentation_table="pubchemlite"` it reads None, PubChemLite's."""
        if self.documented is not None:
            return self.documented.table
        if self.documentation_rerank is not None:
            return self.documentation_rerank.table
        if self.pubchem_leader_gate is not None:
            return self.pubchem_leader_gate.table
        if self.selector is not None and self.selector.documentation_table not in (None, PUBCHEMLITE_TABLE):
            return self.selector.documentation_table
        if self.pubchem is not None and self.pubchem.documentation_table not in (None, PUBCHEMLITE_TABLE):
            return self.pubchem.documentation_table
        if self.table_ranker is not None and self.table_ranker.documentation_table not in (None, PUBCHEMLITE_TABLE):
            return self.table_ranker.documentation_table
        if self.lists is not None and self.lists.documentation_table not in (None, PUBCHEMLITE_TABLE):
            return self.lists.documentation_table
        return None

    def _documentation_tables(self) -> dict[str, str]:
        """Each block that reads a table of documented structures, with the table's name as a stored selector
        writes it (`pubchemlite` for PubChemLite's, which the other blocks name None)."""
        tables = {}
        if self.documented is not None:
            tables["documented"] = self.documented.table or PUBCHEMLITE_TABLE
        if self.documentation_rerank is not None:
            tables["documentation_rerank"] = self.documentation_rerank.table or PUBCHEMLITE_TABLE
        if self.pubchem_leader_gate is not None:
            tables["pubchem_leader_gate"] = self.pubchem_leader_gate.table or PUBCHEMLITE_TABLE
        if self.selector is not None and self.selector.documentation_table is not None:
            tables["selector"] = self.selector.documentation_table
        if self.pubchem is not None and self.pubchem.documentation_table is not None:
            tables["pubchem"] = self.pubchem.documentation_table
        if self.table_ranker is not None and self.table_ranker.documentation_table is not None:
            tables["table_ranker"] = self.table_ranker.documentation_table
        if self.lists is not None and self.lists.documentation_table is not None:
            tables["lists"] = self.lists.documentation_table
        return tables

    @property
    def record_reader(self) -> Literal["fragment_judge", "chooser_records"] | None:
        """The block whose synthetic records the generated tower reads: the fragment judge's when it reads records
        (a grid), else the choosers'; None when the pipeline reads no records."""
        if self.fragment_judge is not None and self.fragment_judge.grid is not None:
            return "fragment_judge"
        return "chooser_records" if self.chooser_records is not None else None

    def derived(self, **changes: Any) -> "PipelineProfile":
        """This profile with `changes` (fields by name), checked as any new profile is.

        Example: `PROFILE_A.derived(name="b", edits=EditsBlock(penalty=0.1))` is profile A with another penalty.
        """
        fields = {name: getattr(self, name) for name in type(self).model_fields}
        return type(self)(**{**fields, **changes})

    def shared_parent(self) -> "PipelineProfile":
        """B with the extra A ordering and final fusion removed."""
        return self.derived(
            shared_pubchem_arm=None, shared_pubchem_fingerprint=None, final_rank_fusion=None, table_ranker=None
        )

    def pubchem_arm_profile(self) -> "PipelineProfile":
        """The settings of A's ranking regime over the shared pool."""
        arm_submitted = (
            tuple(g for g in self.submitted_groups if g != PoolGroupName.PUBCHEM_EDITS) or None
            if self.submitted_groups
            else None
        )
        return self.derived(
            shared_pubchem_arm=None,
            shared_pubchem_fingerprint=None,
            final_rank_fusion=None,
            lists=self.shared_pubchem_arm,
            arm_fuser=None,
            documentation_rerank=None,
            pubchem_leader_gate=None,
            final_stages=None,
            selector_rank_correction=None,
            b_downstream=None,
            spectral_order=None,
            spectral_source_order=None,
            natural_fragnet=None,
            energy_library_rerank=None,
            pubchem_edit_augmenter=None,
            dual_arm_stage_a=None,
            dual_arm_arbitrator=None,
            selector_pool_groups=None,
            selector_decoder_temperature=None,
            two_pass_shortlist=self.two_pass_shortlist if self.regioisomers is not None else None,
            submitted_groups=arm_submitted,
        )

    @property
    def effective_pubchem_edit_augmenter_guard(self) -> RegioisomerConfig | None:
        """Resolved guard config for `pubchem_edit_augmenter` (explicit `guard`, else `regioisomers`, else `v2()`)."""
        if self.pubchem_edit_augmenter is None:
            return None
        return self.pubchem_edit_augmenter.guard or self.regioisomers or RegioisomerConfig.v2()

    @property
    def settings(self) -> dict[str, Any]:
        """Every setting, the defaults included, without the name, the description and whatever is None: what the
        settings' fingerprint is taken of."""
        return self.model_dump(mode="json", exclude={"name", "description"}, exclude_none=True)

    @property
    def settings_fingerprint(self) -> str:
        return content_fingerprint(self.settings)


class ProfileFile(FrozenModel):

    # What it is, for a message: `two towers tw-b`.
    label: str
    # What a Kaggle notebook attaches for it, under the data directory: a network's folder, or a table.
    attached: str
    # The file whose content is hashed, under the data directory: a network's weights, or the table itself.
    hashed: str
    exists: bool
    # False for a file a run goes on without: the external structures.
    required: bool = True
    # The SHA-256 of the hashed file's content; None when the file is missing or no hash is stored for it.
    sha256: str | None = None
    # Optional filenames inside an attached directory omitted during serving/Kaggle bundling (not part of run hash).
    omitted_files: tuple[str, ...] = ()


class StoredProfile(FrozenModel):

    profile: PipelineProfile
    settings_fingerprint: str
    # The settings and the files together. None when a file the profile reads had no stored hash.
    run_fingerprint: str | None = None
    files: tuple[ProfileFile, ...] = ()
