import re
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

import numpy as np
from pydantic import ConfigDict, Field, field_validator, model_validator

from src.candidates.stage_recorder import NULL_GROUP_RECORDER, GroupStageRecorder
from src.candidates.structure_index import StructureIndex
from src.chem.adduct import RELATED_ADDUCTS, Adduct
from src.chem.datamodels import FormulaEnumerationConfig
from src.chem.derivative_edits import EditSet
from src.common.datamodels import FrozenModel
from src.decoder.datamodels import FormulaHypothesis
from src.fingerprint.datamodels import FingerprintSimilarity
from src.forward.datamodels import PeakEvidence
from src.spectra.datamodels import ElementSignConfig, Spectrum


class MassEvidence(FrozenModel):

    molecule_id: str
    spectra: tuple[Spectrum, ...]
    adducts: tuple[Adduct, ...]
    neutral_masses: tuple[float, ...]
    skipped_spectra: int = 0
    # The same spectra as measured, before any peak cleaning, when `spectra` were cleaned: the signs of an element

    measured_spectra: tuple[Spectrum, ...] = ()

    @property
    def has_only_whole_precursors(self) -> bool:
        """Every observed precursor at a supported adduct is integer-valued, with at least one observation."""
        return bool(self.spectra) and all(s.precursor_mz.is_integer() for s in self.spectra)

    @property
    def neutral_mass(self) -> float:
        """The median of the spectra's neutral masses: the molecule's mass for a first search."""
        return float(np.median(self.neutral_masses))

    @property
    def mass_spread_ppm(self) -> float:
        """How far the worst spectrum's neutral mass is from the median, in ppm (rule H8). One molecule has one mass,
        so a large spread means a wrong adduct label or a wrong grouping. 0 without spectra.

        Example: neutral masses 302.0427, 302.0429 and 302.0497 have the median 302.0429 and a spread of 22.5 ppm.
        """
        if not self.neutral_masses:
            return 0.0
        masses = np.asarray(self.neutral_masses)
        return float(np.max(np.abs(masses - self.neutral_mass)) / self.neutral_mass * 1e6)


class ScanScore(FrozenModel):

    spectrum_id: str
    adduct: str
    has_reference: bool
    similarity: float


class Candidate(FrozenModel):
    """A structure proposed for a molecule, with the evidence behind it."""

    # The structure's key in its source: the training data's `inchikey14`.
    structure_key: str
    smiles: str
    # The generator's score, higher is better; 0 for padding.
    score: float
    # The median over the molecule's spectra of the precursor's error against this structure, in ppm.
    mass_error_ppm: float
    # False when the structure only pads a short pool: it failed the mass match.
    in_pool: bool = True

    # the structures the PubChem generator's first pass scored for the molecule, the same two numbers on each of its
    # candidates. None from every other generator, and from PubChem's in a profile without the block `lists`.
    window_fit_mean: float | None = None
    window_fit_spread: float | None = None
    # One-based seat in the standalone rich PubChem admission list, before the native group-score sort.
    # A direct-adduct fallback carries its actual native seat. Mixed-quota lists have no comparable single rank.
    pubchem_admission_rank: int | None = None


class RelatedAdductsConfig(FrozenModel):

    # For each query adduct, the factor the stand-in's similarity is multiplied by. An adduct missing from it gets no
    # stand-in; one without a related adduct is refused, so a misspelt name can't switch nothing on.
    discounts: dict[str, Annotated[float, Field(ge=0.0, le=1.0)]]

    @field_validator("discounts")
    @classmethod
    def _related_adducts_only(cls, discounts: dict[str, float]) -> dict[str, float]:
        unrelated = sorted(set(discounts) - set(RELATED_ADDUCTS))
        if unrelated:
            raise ValueError(
                f"no related adduct for {', '.join(unrelated)}: the adducts with one are {', '.join(RELATED_ADDUCTS)}"
            )
        return discounts

    @classmethod
    def for_every_related_adduct(cls, discount: float) -> "RelatedAdductsConfig":
        """One discount for every adduct that has a related one: what `--related-adducts DISCOUNT` sets."""
        return cls(discounts=dict.fromkeys(RELATED_ADDUCTS, discount))

    def stand_in(self, adduct: str) -> tuple[str, float] | None:
        """The adduct whose references stand in for `adduct`'s, and its discount; None when `adduct` gets none."""
        if adduct not in self.discounts:
            return None
        return RELATED_ADDUCTS[adduct], self.discounts[adduct]


class SpectralLibraryGeneratorConfig(FrozenModel):

    # Library structures within this window of the molecule's median neutral mass are checked; a cheap first search.
    search_tolerance_ppm: float = 50.0
    # A structure joins the pool when the median over the molecule's spectra of its abs(error) is at most this.
    mass_tolerance_ppm: float = 10.0
    # A shorter pool is padded with the library structures nearest in mass, up to this many candidates.
    min_candidates: int = 25


    related_adducts: RelatedAdductsConfig | None = None


class AnalogEvidenceForm(StrEnum):

    # The analogs' Tanimoto similarities to the candidate, averaged with the analogs' spectral similarities as weights.
    WEIGHTED = "weighted"
    # The best product of an analog's spectral similarity and its Tanimoto similarity to the candidate.
    BEST_PRODUCT = "best-product"


class AnalogGeneratorConfig(FrozenModel):


    search_tolerance_ppm: float = 50.0
    mass_tolerance_ppm: float = 10.0
    # Library spectra taken from the index for each of the molecule's spectra.
    hits: int = 200
    # Distinct structures kept among them, the most similar first: the analogs.
    analogs: int = 10
    form: AnalogEvidenceForm = AnalogEvidenceForm.WEIGHTED

    # structure's similarity is the weighted sum of its best similarity in each index.
    index_weights: tuple[float, ...] = (1.0,)


class FingerprintGeneratorConfig(FrozenModel):


    search_tolerance_ppm: float = 50.0
    mass_tolerance_ppm: float = 10.0
    similarity: FingerprintSimilarity = FingerprintSimilarity.TANIMOTO


class StructureScoreGeneratorConfig(FrozenModel):


    search_tolerance_ppm: float = 50.0
    mass_tolerance_ppm: float = 10.0


class PubchemChooserConfig(FrozenModel):

    weight: float = Field(default=1.0, ge=0.0)
    # At most this many records made at run time a molecule (the store's are free): the chooser reads the towers'
    # first structures up to the one whose record would be the next made, and the rest follow in the towers' order.
    # None: no bound.
    made_at_most: int | None = Field(default=None, ge=1)


PubchemAdmission = Literal["rte500", "rte200-image200-source100"]


class PubchemGeneratorConfig(FrozenModel):


    search_tolerance_ppm: float = 50.0
    mass_tolerance_ppm: float = 10.0
    # The structures proposed for a molecule: the ones the structure scorer rates highest among PubChem's structures
    # of its mass. On the exam the true structure is among the 300 best by the towers alone for 90% to 98%.
    proposed: int = 1000
    # Of those, the ones that join the pool: the best by the pool's own order, once they have their analog evidence.
    pooled: int = 300

    # towers and the records' match, and proposes only those. None: the towers alone, as before the field existed.
    chooser: PubchemChooserConfig | None = None

    # `separation_first` structures of the whole matched window by the separation score of the profile's block
    # `fingerprint_separation`, and the `documented_first` most documented structures of the window (the table the
    # profile names; a structure the table lacks is on no such list). The group is their union, a structure once.
    # None is 0, no such list: a profile without them proposes what it proposed before, with the same fingerprint.
    # Example: 100, 200 and 25 give a group of at most 325 structures, 280 at the median of the far cell.
    separation_first: int | None = Field(default=None, ge=1)
    documented_first: int | None = Field(default=None, ge=1)

    # matched window by the round-trip encoder's whole score (the profile's block `round_trip`), a structure key once.
    # None: no such list, and the same fingerprint as before the field existed.
    # Example: the chooser's first 300 and the encoder's first 100 give a group of 300 to 400 structures.
    round_trip_first: int | None = Field(default=None, ge=1)
    # A chooser-free policy gives each canonical connectivity one place in the same 500-place window.
    admission: PubchemAdmission | None = None
    # Optional cheap `RTE + pt-fp-sep-all` pre-cut (`proposed -> precut_limit`, e.g. `2500 -> 600`) before 2-FG
    # synthetic record generation (`GbdtPubchemChooser-v2`). None disables pre-cut and keeps S103-S107 fingerprints
    # bit-identical.
    precut_limit: int | None = Field(default=None, ge=1)
    precut_sep_weight: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    precut_rte_floor: int | None = Field(default=None, ge=0)
    precut_sep_floor: int | None = Field(default=None, ge=0)
    # Optional doc-aware seat quota `q` inside `pooled = K` for doc-protected quota union (`top-(K - q) doc-free +
    # top-q doc-aware`, e.g. `pooled=250, chooser_doc_quota=75` -> `175 + 75 = 250`). Requires a `GbdtPubchemChooser`
    # carrying a true doc-free booster twin. None disables quota union and keeps S103-S107 fingerprints bit-identical.
    chooser_doc_quota: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _lists_beside_the_chooser(self) -> Self:
        if self.admission is not None and (not self.round_trip_only or self.round_trip_first != 500):
            raise ValueError("PubChem admission requires a chooser-free round_trip_first of 500")
        if self.has_lists and self.chooser is None and not self.round_trip_only:
            raise ValueError(
                "PubChem's separation_first, documented_first and round_trip_first add lists beside the chooser's "
                "first pooled: they need the chooser (without it the group's cut is the pool's order, made after the "
                "generator), or a standalone round_trip_first with proposed=pooled=0"
            )
        if self.precut_limit is not None:
            if self.chooser is None:
                raise ValueError("PubChem's precut_limit requires a chooser")
            if self.precut_limit < self.pooled:
                raise ValueError(f"PubChem's precut_limit ({self.precut_limit}) must be >= pooled ({self.pooled})")
            floors = (self.precut_rte_floor or 0) + (self.precut_sep_floor or 0)
            if floors > self.precut_limit:
                raise ValueError(
                    f"PubChem's precut_rte_floor + precut_sep_floor ({floors}) must be <= precut_limit "
                    f"({self.precut_limit})"
                )
        elif (
            self.precut_sep_weight is not None or self.precut_rte_floor is not None or self.precut_sep_floor is not None
        ):
            raise ValueError("PubChem's precut_sep_weight/precut_rte_floor/precut_sep_floor require precut_limit")
        if self.chooser_doc_quota is not None:
            if self.chooser is None:
                raise ValueError("PubChem's chooser_doc_quota requires a chooser")
            if self.chooser_doc_quota > self.pooled:
                raise ValueError(
                    f"PubChem's chooser_doc_quota ({self.chooser_doc_quota}) must be <= pooled ({self.pooled})"
                )
        return self

    @property
    def round_trip_only(self) -> bool:
        """A standalone encoder list. No proposals or pool slots are reserved for a chooser."""
        return (
            self.round_trip_first is not None
            and self.proposed == self.pooled == 0
            and self.chooser is None
            and not self.separation_first
            and not self.documented_first
        )

    @property
    def has_lists(self) -> bool:
        return bool(self.separation_first or self.documented_first or self.round_trip_first)

    @property
    def group_size_at_most(self) -> int:
        """The most structures the generator proposes with a chooser: the lists' lengths together."""
        return self.pooled + (self.separation_first or 0) + (self.documented_first or 0) + (self.round_trip_first or 0)


class WindowFit(FrozenModel):

    mean: float
    spread: float
    structures: int


class DocumentedGeneratorConfig(FrozenModel):


    search_tolerance_ppm: float = 50.0
    mass_tolerance_ppm: float = 10.0
    # The documented structures proposed for a molecule, at most: the most documented of its mass first. The table
    # of PubChemLite has a median of 35 structures within 10 ppm of a mass, so the limit rarely cuts.
    proposed: int = Field(default=500, ge=1)


class AbsentStructures(FrozenModel):

    # By the structure database's key: left out when PubChem's structures of a mass are read.
    structure_keys: frozenset[str] = frozenset()
    # By the scorer's connectivity key: a tautomer of one, under another structure key, is left out of the ranking.
    connectivity_keys: frozenset[str] = frozenset()



# database (COCONUT 2024), the others are public structure tables (`build_public_sources structures NAME`).
NATURAL_PRODUCT_TABLES = ("coconut", "lotus-2026", "npatlas", "mibig", "streptomedb")
# PubChem's depositors whose deposit says a spectral library holds the structure (`SID-Map.gz`'s source names).
SPECTRAL_LIBRARY_DEPOSITORS = ("MassBank Europe", "MassBank of North America (MoNA)")
# A source named after NIST is never read (the host's rule): its spectra and their derivatives are forbidden. The
# rule of `public_references.permitted_library`, on the name in lower case: "NIST Chemistry WebBook" and
# "GNPS-NIST14-MATCHES" are named after NIST, "Agonist Library" is not.
_NIST_NAMED = re.compile(r"(?<![a-z])nist")


def _natural_tables_known(tables: tuple[str, ...]) -> tuple[str, ...]:
    unknown = [table for table in tables if table not in NATURAL_PRODUCT_TABLES]
    if unknown:
        raise ValueError(f"unknown natural-product tables {unknown}; known: {', '.join(NATURAL_PRODUCT_TABLES)}")
    if len(set(tables)) != len(tables):
        raise ValueError(f"a natural-product table is named twice in {tables}")
    return tables


class ChannelPriorSources(FrozenModel):

    depositors: tuple[str, ...] = Field(default=SPECTRAL_LIBRARY_DEPOSITORS, min_length=1)
    natural_tables: tuple[str, ...] = Field(default=("coconut", "lotus-2026", "npatlas"), min_length=1)

    @field_validator("depositors")
    @classmethod
    def _no_nist(cls, depositors: tuple[str, ...]) -> tuple[str, ...]:
        named = [depositor for depositor in depositors if _NIST_NAMED.search(depositor.casefold())]
        if named:
            raise ValueError(f"a depositor named after NIST is never read: {named}")
        return depositors

    @field_validator("natural_tables")
    @classmethod
    def _known_tables(cls, tables: tuple[str, ...]) -> tuple[str, ...]:
        return _natural_tables_known(tables)


class ChannelPriorConfig(FrozenModel):

    substances: float = Field(default=1.0, ge=0.0)
    articles: float = Field(default=1.0, ge=0.0)
    library: float = Field(default=0.5, ge=0.0)
    natural: float = Field(default=1.0, ge=0.0)
    lotus: float = Field(default=0.5, ge=0.0)
    synonyms: float = Field(default=0.5, ge=0.0)
    # The tables whose flag is the natural-product term. NPAtlas (CC BY-NC 4.0) is a column of its own that counts

    natural_tables: tuple[str, ...] = Field(default=("coconut", "lotus-2026"), min_length=1)

    @field_validator("natural_tables")
    @classmethod
    def _known_tables(cls, tables: tuple[str, ...]) -> tuple[str, ...]:
        return _natural_tables_known(tables)


class PoolGroupName(StrEnum):

    DATABASE = "database"

    EDITS = "edits"

    PUBCHEM = "pubchem"

    WRITTEN = "written"
    CATALOG_FINGERPRINT = "catalog-fingerprint"

    DOCUMENTED = "documented"

    PUBCHEM_EDITS = "pubchem-edits"

    REGIOISOMERS = "regioisomers"


class PoolGroupConfig(FrozenModel):

    name: PoolGroupName
    # Taken off the order's score of the group's candidates: a structure no database holds has to beat a database
    # candidate by this much to go ahead of it.
    penalty: float = Field(default=0.0, ge=0.0)
    # The decoder's share is a softmax among this group's candidates alone, not among the whole pool.
    judged_apart: bool = False
    # How many of the group's candidates enter the pool, the best by the pool's order once their analog evidence is
    # in. None: all.
    kept: int | None = Field(default=None, ge=0)
    # A structure an earlier group of the pool also proposed is left to that group: it doesn't join this one. True for

    # also made stays an edit product, and takes its share of the decoder's vote with the database's candidates.
    defers_to_earlier: bool = False

    @model_validator(mode="after")
    def _not_the_database(self) -> Self:
        if self.name == PoolGroupName.DATABASE:
            raise ValueError("the database is the pool's base, not a pool group: its candidates pay no penalty")
        return self


class PoolContext(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # The run's candidate database, by mass: a structure it holds is a database candidate, not a group's.
    structure_index: StructureIndex
    # The structures the run treats as absent from PubChem: a class 3 split's true structures.
    absent_structures: AbsentStructures = AbsentStructures()

    # among them is the documented group's candidate, not PubChem's.
    documented_structure_keys: frozenset[str] = frozenset()

    # recorder that keeps nothing by default.
    stage_recorder: GroupStageRecorder = NULL_GROUP_RECORDER

    # learned formulas correct a molecule's mass by. None read: no correction.
    precursor_offsets: "PrecursorOffsets" = Field(default_factory=lambda: PrecursorOffsets())
    # The run's analog generator, when available: lets opt-in rich edit-parent ranking reuse cached modified-cosine

    analog_generator: Any = None


class ParentChooserConfig(FrozenModel):

    recorded: int = Field(default=2_000, ge=1)
    weight: float = Field(default=1.0, ge=0.0)
    # False: the plain match, no ion moved (the spec's control).
    shifted: bool = True
    # At most this many records made at run time a molecule (the store's are free): the chooser reads the towers'
    # first parents up to the one whose record would be the next made, and the rest follow in the towers' order.
    # None: no bound.
    made_at_most: int | None = Field(default=None, ge=1)


class EditGeneratorConfig(FrozenModel):

    # The database's structures of the molecule's own mass, within this, are not proposed as products: the other
    # generators propose them.
    search_tolerance_ppm: float = 50.0
    # A database parent weighs the molecule's mass less the edit's mass change within this, and a product stays when

    mass_tolerance_ppm: float = 10.0
    # The parents edited: the ones the structure scorer rates highest against the molecule's spectra. A parent is a
    # structure under one edit.
    parents: int = 30
    # Parents are also read from PubChem's table, within this of the molecule's mass less each edit's mass change

    # and 370,000 at 50. None: the structure database's parents alone.
    pubchem_parent_tolerance_ppm: float | None = Field(default=None, gt=0.0)
    # At most this many parents from PubChem a molecule, across all edits: those nearest to their edit's shifted mass,
    # then by key, so a run on unseen molecules can't stall on a huge window. None: no cap.
    pubchem_parents_read: int | None = Field(default=None, ge=1)
    # The products proposed, the best by the structure scorer. None: all of them.
    products: int | None = Field(default=None, ge=1)

    # towers alone, as before the field existed.
    parent_chooser: ParentChooserConfig | None = None

    # bracket atom whose hydrogen count a reaction keeps, so a move that takes that hydrogen ("make a double bond",
    # "oxidize an alcohol to a carbonyl") makes a carbon of valence 5, which RDKit drops: `CC[C@H](C)CCO` gives 2
    # products under "make a double bond", `CCC(C)CCO` gives 5. The structure key ignores stereochemistry. None:
    # the parent as the database writes it, as before the field existed (no profile's settings change).
    flat_parents: bool | None = None
    # True: filter `(parent, edit)` pairs by exact RDKit reactant-template applicability before scoring (~40% dead

    filter_applicable: bool | None = None
    # True: iterate ranked parents until `parents` parents have each produced >= 1 novel mass-matched product,
    # skipping unproductive parents whose products are all already in DB or fail mass tolerance. None: legacy cut.
    productive_parents: bool | None = None

    # parents, protect every product of the top `protected_parents` parents, and fill remaining slots up to `products`
    # by descending hybrid exact-product (RTE + optional pt-fp-sep) + parent-ranker score. None: legacy cut.
    product_precut_parents: int | None = Field(default=None, ge=1)
    protected_parents: int | None = Field(default=None, ge=0)



# one CH2 less (add a methyl, to an O or an N, or to a ring carbon) and one O less (add a hydroxyl). They hold 53 of
# the 54 PubChem seeds of the organizer's held cell and 124 of the 128 of `t3-far`.
PUBCHEM_EDIT_MOVES = (
    "remove a methyl",
    "add a methyl to an oxygen or a nitrogen",
    "add a methyl to a ring carbon",
    "add a hydroxyl",
)


class WindowOrder(StrEnum):

    # The Tanimoto of a structure's Morgan bits to a named fingerprint network's reading of the spectra.
    TANIMOTO = "tanimoto"

    SEPARATION = "separation"
    # The round-trip encoder's whole score (`rte-1b-all` + `pubchem-b1`, optionally reading `pubchem-r2-4096` bits).
    ROUND_TRIP = "round-trip"


class ProductOrder(StrEnum):


    TOWERS = "towers"
    # The window's own reader (`WindowOrder`) on the product's bits.
    READER = "reader"
    # The product's rank by the towers plus its rank by the reader, ties to the towers' better.
    SUMMED_RANKS = "summed-ranks"


class PubchemEditGeneratorConfig(FrozenModel):

    window_order: WindowOrder = WindowOrder.TANIMOTO
    # The fingerprint network whose reading's Tanimoto orders a window (`window_order` tanimoto); None with the
    # separation score, which is the block `fingerprint_separation`'s network.
    network: str | None = None
    # A window's half-width around the molecule's mass less the move's change.
    tolerance_ppm: float = Field(default=10.0, gt=0.0)

    # formulas within this of the molecule's mass, less the window's group. None: no cut.
    formula_window_ppm: float | None = Field(default=None, gt=0.0)
    # At most this many structures of a window are read (after the cut): those nearest to the window's centre in mass,

    structures_per_window: int | None = Field(default=None, ge=1)
    parents_per_window: int = Field(default=30, ge=1)
    moves: tuple[str, ...] = PUBCHEM_EDIT_MOVES
    product_order: ProductOrder = ProductOrder.TOWERS
    # The products proposed, the first by `product_order`. None: all.
    products: int | None = Field(default=300, ge=1)

    mass_tolerance_ppm: float = Field(default=10.0, gt=0.0)
    # The database's structures of the molecule's mass within this are not proposed: the other generators do.
    search_tolerance_ppm: float = Field(default=50.0, gt=0.0)

    # stereocentre would otherwise make a carbon of valence 5.
    flat_parents: bool = True
    # Optional stored Morgan bit store in PubChem's row order (e.g. `pubchem-r2-4096`) used when
    # `window_order == WindowOrder.ROUND_TRIP` to skip per-SMILES RDKit fingerprinting across mass windows.
    stored_bits: str | None = None

    @model_validator(mode="after")
    def _network_with_the_tanimoto(self) -> Self:
        if (self.window_order == WindowOrder.TANIMOTO) != (self.network is not None):
            raise ValueError("a window ordered by the Tanimoto names its fingerprint network, and only then")
        if self.stored_bits is not None and self.window_order != WindowOrder.ROUND_TRIP:
            raise ValueError("stored_bits is used only when window_order is round-trip")
        if not self.moves:
            raise ValueError("PubChem's parents by window need at least one move")
        return self


class DerivativeOrder(StrEnum):

    # The screen alone: the separation score of the product's Morgan bits.
    SCREEN = "screen"
    # The forward match of the product's generated spectrum with the measured ones.
    MATCH = "match"
    # The product's rank by the screen plus its rank by the match, ties to the screen's better.
    SUMMED_RANKS = "summed-ranks"


class DerivativeGeneratorConfig(FrozenModel):

    edit_set: EditSet = EditSet.DERIVATIVES
    # A product of the molecule's mass within this is searched (its parent within this of the mass less the move's
    # change, in Da of the molecule's mass); a database structure within this is not proposed: the other generators do.
    search_tolerance_ppm: float = Field(default=50.0, gt=0.0)

    mass_tolerance_ppm: float = Field(default=10.0, gt=0.0)
    # The distinct connectivity keys the screen keeps, the best first.
    shortlist: int = Field(default=128, ge=1)
    product_order: DerivativeOrder = DerivativeOrder.MATCH
    # The products proposed, the first by `product_order`. None: the whole shortlist.
    products: int | None = Field(default=None, ge=1)


class FormulaScoringConfig(FrozenModel):


    # molecules, the square root of the intensity.
    # A part of the ion explains a peak within this of the peak's m/z, or within `peak_tolerance` Da, the larger.
    peak_tolerance_ppm: float = Field(default=10.0, gt=0.0)
    peak_tolerance: float = Field(default=0.0, ge=0.0)
    # R1: a part counts only when it could be an ion (ideas_papers R1), and the rest up to this many molecules lost
    # one after the other (None: the rest is not checked). With one, as R1 was written, two waters lost one after
    # the other are no loss, and the true formula explains 1 to 5 points less of the spectra.
    valid_parts_only: bool = True
    loss_molecules: int | None = Field(default=2, ge=1)
    # What a peak only a radical fragment explains counts for; 1 for one an even-electron fragment explains.
    radical_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    # The strongest peaks of the molecule that are scored, once its spectra of each adduct are read together.
    peaks: int = Field(default=40, ge=1)
    # A peak's weight: its intensity, as a share of its spectrum's largest peak, to this power.
    intensity_power: float = Field(default=0.5, gt=0.0)
    # Peaks above the precursor's m/z less this are the precursor's own and its isotopes': every formula of the
    # mass explains them, so they say nothing about which.
    precursor_window: float = Field(default=0.5, ge=0.0)
    # A peak an isotope's shift above a peak at least `isotope_parent_share` as tall is that peak's heavier isotope
    # (13C, two 13C, 37Cl, 81Br): no formula of the most common isotopes explains it. The organizer's instrument
    # keeps such peaks in 97% of its spectra (ideas_papers D1).
    drop_isotope_peaks: bool = True
    isotope_tolerance: float = Field(default=0.003, ge=0.0)
    isotope_parent_share: float = Field(default=0.8, ge=0.0)
    # The peaks of a molecule's spectra of one adduct within this of each other are one peak, at its highest
    # intensity: spectra at 20, 40 and 60 eV share their fragments.
    merge_tolerance_ppm: float = Field(default=10.0, ge=0.0)


class FormulaSignUse(StrEnum):

    # It is dropped: for a sign never wrong on our data.
    FILTER = "filter"
    # It goes after every formula the sign allows, in its own order: for a sign wrong at least once.
    PRIOR = "prior"
    OFF = "off"


class FormulaRuleConfig(FrozenModel):

    enumeration: FormulaEnumerationConfig = FormulaEnumerationConfig()
    scoring: FormulaScoringConfig = FormulaScoringConfig()
    signs: ElementSignConfig = ElementSignConfig()

    partner_use: FormulaSignUse = FormulaSignUse.FILTER
    # R6, the bromide ion: wrong once, on a public library's spectrum, so a prior.
    bromide_use: FormulaSignUse = FormulaSignUse.PRIOR

    tower_formulas: int = Field(default=2, ge=0)
    # A formula's score: the share of intensity it explains, less `ways_weight` times the mean over the peaks it
    # explains of log2 of the number of its parts that do (many ways to explain a peak is weak evidence), plus each
    # prior's weight times log10 of one more than its count for the formula:
    # - `composition_weight`: the run's database structures with the formula's heteroatoms (its N, P, S, F, Cl, Br
    #   and I), whatever their carbons, hydrogens and oxygens. C15H10O7 has the commonest pattern, none of them;
    #   C8H18N2O4S3 a rare one. It needs no file beyond the database;

    ways_weight: float = Field(default=0.05, ge=0.0)
    composition_weight: float = Field(default=0.2, ge=0.0)
    pubchem_weight: float = Field(default=0.0, ge=0.0)


class MassFormulaConfig(FrozenModel):

    # The name of the formula counts table (`decoder formula-counts CORPUS`): a development corpus for a validation
    # run, the everything corpus for a submission.
    counts: str

    # for 193, today's selector for 167.
    window_ppm: float = Field(default=1.0, gt=0.0)
    # How many of the mass's formulas come before the selector's own first, which keeps a molecule whose precursor
    # is further off than the window.
    from_mass: int = Field(default=2, ge=1)
    # The element set and the rules on a formula; its windows are not read (the window is `window_ppm`).
    enumeration: FormulaEnumerationConfig = FormulaEnumerationConfig()
    signs: ElementSignConfig = ElementSignConfig()


class PrecursorOffsetConfig(FrozenModel):


    organizer_positive_ppm: float = 2.14
    organizer_negative_ppm: float = 0.73
    minimum_pairs: int = Field(default=20, ge=1)


class PrecursorOffsets(FrozenModel):
    """The offsets a run's precursors are corrected by, in ppm of the neutral mass, and the evidence behind them."""

    positive_ppm: float = 0.0
    negative_ppm: float = 0.0
    # The molecules measured in both modes, and their median positive less negative mass (None without any).
    pairs: int = 0
    difference_ppm: float | None = None
    # The share of the organizer's offsets the difference reads as.
    share: float = 0.0

    # deviation) of the positive less negative differences, in ppm; None with fewer than `minimum_pairs` molecules
    # measured in both modes. A few tenths of a ppm on computed precursors, about 1.2 on the organizer's.
    difference_spread_ppm: float | None = None


class MassUncertaintyConfig(FrozenModel):
    """How far a molecule's corrected mass is from its true mass, as a robust standard deviation in ppm (1.4826 times
    the median absolute residual about each mode's centre, measured on the organizer's training structures): a
    molecule measured in both modes averages the two, which are uncorrelated."""

    positive_ppm: float = Field(default=0.9, gt=0.0)
    negative_ppm: float = Field(default=0.9, gt=0.0)


class MoleculeMass(FrozenModel):
    """A molecule's neutral mass corrected by the run's offsets (the mean of its modes' medians), with its
    uncertainty and how many spectra of each mode it has."""

    neutral_mass: float = Field(gt=0.0)
    uncertainty_ppm: float = Field(gt=0.0)
    positive_spectra: int = Field(ge=0)
    negative_spectra: int = Field(ge=0)

    # run's spread of that difference (`PrecursorOffsets.difference_spread_ppm`).
    mode_gap_ppm: float | None = None
    run_spread_ppm: float | None = None


class ScoredFormula(FrozenModel):

    formula: FormulaHypothesis
    tower_score: float
    structures: int = Field(ge=1)


class FormulaCandidates(FrozenModel):
    """A molecule's candidate formulas and what a ranker reads of each (`FORMULA_FEATURES`, one row a formula)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    formulas: list[FormulaHypothesis]
    features: np.ndarray


class FormulaBitFitConfig(FrozenModel):

    network: str
    shares: str


class FormulaRankingConfig(FrozenModel):

    # The window of the corrected mass the listed formulas lie in.
    window_ppm: float = Field(default=3.0, gt=0.0)
    # Of the listed formulas no corpus structure has, the nearest this many in mass are candidates too; with
    # `uncounted_by_explained`, the best this many by the share of the peaks they explain.
    uncounted: int = Field(default=10, ge=0)

    # `COVERAGE_RANKING` sets them all.
    # Only the formulas whose heteroatom pattern (N, P, S, F, Cl, Br, I) some corpus structure has: the wide limits
    # list 60,000 formulas within 5 ppm of 1,100 Da, this rule 8,700 (the narrow limits 5,800).
    known_patterns_only: bool = False
    # The uncounted formulas within this many of the molecule's uncertainties of its mass, at most `uncounted_scored`
    # of them, the nearest first, are scored by the share of the peaks they explain, and the `uncounted` best kept.
    uncounted_by_explained: bool = False
    uncounted_uncertainties: float = Field(default=2.0, gt=0.0)
    uncounted_scored: int = Field(default=750, ge=1)
    # Cations: each listed formula with a hydrogen more and a charge of +1 (the flavylium C16H13O7+ of a molecule
    # whose mass reads as C16H12O7), where some corpus structure has that cation's atoms. A charged formula's mass
    # error is read on its neutral equivalent, its mass less (plus, for an anion) a proton.
    cations: bool = False

    bit_fit: FormulaBitFitConfig | None = None
    enumeration: FormulaEnumerationConfig = FormulaEnumerationConfig()
    signs: ElementSignConfig = ElementSignConfig()
    scoring: FormulaScoringConfig = FormulaScoringConfig()
    offsets: PrecursorOffsetConfig = PrecursorOffsetConfig()
    uncertainty: MassUncertaintyConfig = MassUncertaintyConfig()



# and more), fluorine up to 9 (three CF3 groups), chlorine, bromine and sulfur up to 4; only the heteroatom patterns
# some corpus structure has.
COVERAGE_LIMITS = {"N": 8, "O": 60, "P": 2, "S": 4, "F": 9, "Cl": 4, "Br": 4, "I": 1}
COVERAGE_RANKING = {
    "enumeration": FormulaEnumerationConfig(limits=COVERAGE_LIMITS),
    "uncounted": 30,
    "known_patterns_only": True,
    "uncounted_by_explained": True,
    "cations": True,
}


class FormulaCalibration(FrozenModel):

    temperature: float = Field(default=1.0, gt=0.0)
    points_x: tuple[float, ...] = ()
    points_y: tuple[float, ...] = ()

    @model_validator(mode="after")
    def _points_pair(self) -> Self:
        if len(self.points_x) != len(self.points_y):
            raise ValueError("the isotonic map has as many x points as y points")
        return self


class FittedFormulaRanker(FrozenModel):

    ranking: FormulaRankingConfig
    features: tuple[str, ...]
    # The formula counts its corpus feature was read from; a run reads the same table (or its everything twin).
    counts: str
    # True when its training saw every structure, the validation and tuning ones among them: scored on Kaggle only.
    everything: bool = False
    fitted_on: str
    # The organizer's residuals about each mode's centre, in ppm (percentiles 0.5 to 99.5).
    residuals_positive_ppm: tuple[float, ...]
    residuals_negative_ppm: tuple[float, ...]
    model_text: str

    model_texts: tuple[str, ...] | None = None

    calibration: FormulaCalibration | None = None

    # round-trip encoder NAME in the towers' place). A run votes with the same scorer.
    vote: str = "towers"

    @property
    def vote_scorer(self) -> "PlaceScorer":
        """The scorer of the vote its rows read."""
        return (
            PlaceScorer.ROUND_TRIP if self.vote.startswith(f"{PlaceScorer.ROUND_TRIP.value}:") else PlaceScorer.TOWERS
        )


class LearnedFormulaConfig(FrozenModel):

    ranker: str
    counts: str


class WrittenChooserConfig(FrozenModel):

    weight: float = Field(default=0.5, ge=0.0)
    # The writer's most probable finished structures read by their records; the rest are dropped. At a beam of 100 a
    # molecule of `t3-far` has 286 on average and 627 at most, so 1,000 binds only for a wider beam.
    recorded_at_most: int = Field(default=1000, ge=1)
    # At most this many records made at run time a molecule (the store's are free), as PubChem's chooser's bound.
    # None: no bound.
    made_at_most: int | None = Field(default=None, ge=1)


class WrittenFormulaKeepConfig(FrozenModel):

    threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    weight: float = Field(default=0.0, ge=0.0)
    # The least probability inside the logarithm: the calibration can give a formula 0, whose log would be -inf.
    probability_floor: float = Field(default=1e-4, gt=0.0, le=1.0)
    # Opt-in scale-consistent score calibration before adding `formula_term` (`None` / `"raw"` preserves exact parity;
    # `"zipf"` maps per-member ranks via fixed infinite-horizon Zipf log-probabilities so `weight=1.0` matches scale).
    score_calibration: Literal["raw", "zipf"] | None = None
    zipf_c: float | None = Field(default=None, gt=0.0)
    zipf_alpha: float | None = Field(default=None, gt=1.0)
    # Opt-in nucleus (top-p) cumulative probability cutoff alongside `threshold` and `formulas`; formula 0 always kept.
    cumulative_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    # Opt-in adaptive probability-proportional beam budget across written formulas (`B_j ~ P(f_j)^beam_exponent`).
    beam_budget: int | None = Field(default=None, ge=1)
    beam_exponent: float | None = Field(default=None, gt=0.0)
    min_beam_width: int | None = Field(default=None, ge=1)
    max_beam_width: int | None = Field(default=None, ge=1)

    # `place_of[smiles]` maximizing `log_probability + formula_term(P(formula))` rather than raw/calibrated
    # `log_probability` alone. `None` keeps all S1-S115 profile fingerprints and legacy merge behavior bit-exact.
    merge_by_total_score: Literal[True] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _valid_beam_bounds(self) -> Self:
        if (
            self.min_beam_width is not None
            and self.max_beam_width is not None
            and self.min_beam_width > self.max_beam_width
        ):
            raise ValueError("min_beam_width must not exceed max_beam_width")
        return self


class WrittenEncoderKeepConfig(FrozenModel):

    # A round-trip encoder with the fragment leg (`round-trip-encoder train`; for Kaggle, trained on everything).
    network: str
    # The weight on the log of the formula's probability added to the encoder's score; 0 reads the encoder alone.
    formula_weight: float = Field(default=0.0, ge=0.0)
    # The weight on the writer's own log-probability of the structure added to the encoder's score.
    writer_weight: float = Field(default=0.0, ge=0.0)
    # The least probability inside the logarithm, as the formulas' keep rule floors it.
    probability_floor: float = Field(default=1e-4, gt=0.0, le=1.0)

    @property
    def formula_keep(self) -> WrittenFormulaKeepConfig:
        """The formula term's rule (`written_keep.formula_term`): the weight and the floor, no threshold."""
        return WrittenFormulaKeepConfig(weight=self.formula_weight, probability_floor=self.probability_floor)


class WrittenCombinedKeepConfig(FrozenModel):

    # A fragment generator (`forward train`; for Kaggle, trained on everything).
    judge: str
    # A round-trip encoder (`round-trip-encoder train`), read by its cosine alone.
    encoder: str
    # A fingerprint network with the separation head.
    fingerprint: str


class WrittenGeneratorConfig(FrozenModel):

    # The formula selector's first formulas: the decoder writes structures of each.
    formulas: int = Field(default=3, ge=1)
    # The decoder's most probable structures over all the hypotheses, kept before the database's own structures and
    # those whose mass misses are left out.
    kept: int = Field(default=25, ge=1)
    # Apply the limit after native database, mass and identity checks. An omitted setting preserves archived profiles.
    filter_before_limit: bool | None = None
    # The structures of the database within this of the molecule's mass are the ones a written structure may not be.
    search_tolerance_ppm: float = 50.0

    mass_tolerance_ppm: float = 10.0

    # by rules (sections 2 and 3), which keeps the towers' first and adds its own.
    formula_rules: FormulaRuleConfig | None = None

    mass_formulas: MassFormulaConfig | None = None

    # `mass_formulas`.
    learned_formulas: LearnedFormulaConfig | None = None

    # own most probable `kept`, as before, and no trace in a profile's settings fingerprint.
    chooser: WrittenChooserConfig | None = None

    # kept by the writer's log-probability alone, as before, and no trace in a profile's settings fingerprint.
    formula_keep: WrittenFormulaKeepConfig | None = None

    # writer's log-probability (and `formula_keep`), as before, and no trace in a profile's settings fingerprint.
    encoder_keep: WrittenEncoderKeepConfig | None = None
    # Optional native spectral-residual release to score the finished structures before the shortlist cut.
    fingerprint_keep: str | None = None

    # score alone, as before, and no trace in a profile's settings fingerprint. Needs `filter_before_limit`.
    combined_keep: WrittenCombinedKeepConfig | None = None
    # Opt-in shortlist cap before `combined_keep` scoring (bounds 1-bond leg CPU + FG time on wide beams). None = all.
    combined_keep_shortlist: int | None = Field(default=None, ge=1)
    # Opt-in spec-0074 fragment-peak weighting across multi-scan readings in the decoder writer. None = unweighted mean.
    peak_weight_readings: bool | None = None

    @model_validator(mode="after")
    def _one_formula_order(self) -> Self:
        if self.mass_formulas is not None and self.learned_formulas is not None:
            raise ValueError("the writer's formulas come from the mass by hand or by a learned ranker, not both")
        if self.formula_keep is not None and self.learned_formulas is None:
            raise ValueError("the formulas' keep rule reads the learned ranker's probabilities: set learned_formulas")
        if self.encoder_keep is not None and self.chooser is not None:
            raise ValueError("the written group keeps by the records' chooser or by the round-trip encoder, not both")
        if self.fingerprint_keep is not None and (self.encoder_keep is not None or self.chooser is not None):
            raise ValueError("the fingerprint keeper requires its own written shortlist")
        if self.encoder_keep is not None and self.encoder_keep.formula_weight > 0 and self.formula_keep is None:
            raise ValueError(
                "the encoder keeper's formula term reads the learned ranker's probabilities: set formula_keep"
            )
        if self.combined_keep is not None:
            if self.chooser is not None or self.encoder_keep is not None or self.fingerprint_keep is not None:
                raise ValueError("the combined keeper is the written group's one keeper: no chooser or other keeper")
            if not self.filter_before_limit:
                raise ValueError("the combined keeper orders the filtered structures: set filter_before_limit")
        return self


class PooledCandidate(FrozenModel):

    structure_key: str
    smiles: str
    mass_error_ppm: float
    # The spectral library's score: the candidate's own reference spectra against the molecule's. None when it has no
    # reference spectrum that resembles them at all.
    library_score: float | None = None

    analog_score: float | None = None

    # network.
    fingerprint_score: float | None = None

    # None without two towers.
    tower_score: float | None = None
    # One-based position in the actual learned PubChem admission list, independently of the native score.
    pubchem_admission_rank: int | None = Field(default=None, gt=0)

    # else proposed it. Several when several groups proposed it: an edit product PubChem holds is in `edits` and
    # `pubchem`.
    groups: frozenset[PoolGroupName] = frozenset()

    # spectra (the mean over them), and given its formula alone. None without a judge, or for a structure the judge
    # can't be asked about.
    decoder_score: float | None = None
    decoder_formula_score: float | None = None
    catalog_fingerprint_rank: int | None = None
    catalog_fingerprint_similarity: float | None = None

    # None for a structure the table of documented structures doesn't hold, and without the block `documented`.
    documentation: float | None = None

    # alone. None without the block `likeness`.
    natural_likeness: float | None = None

    # candidate's fragments explain, from 0 to 1. None without the block `fragment_judge`, for a candidate of a group
    # the block doesn't judge, and for a molecule none of whose spectra can vote.
    fragment_explanation: float | None = None

    # made from the fragment judge's own pass. None without a selector of the form `network`, for a candidate the
    # judge did not judge, and for a molecule none of whose spectra can vote: such a candidate is ordered by form C.
    selector_score: float | None = None

    # projected, with the molecule's spectra's tower vectors, averaged over them. None without the column, and for a
    # candidate the graph encoder cannot read.
    graph_score: float | None = None

    # molecule's readings, averaged over its adduct groups. None without the column.
    joint_score: float | None = None

    # Tanimoto of the network's mean predicted fingerprint over the molecule's spectra of its adducts to the
    # candidate's bits. Kept apart from `fingerprint_score`, the fingerprint generator's, which a profile orders by.
    # None without the column, and for a molecule with no spectrum of the network's adducts.
    fingerprint_network_score: float | None = None

    # its separation logits, averaged over the molecule's spectra of its adducts, over the candidate's set bits. Its
    # own column, so that it sits beside another network's Tanimoto in `fingerprint_network_score`. None without the
    # column, and for a molecule with no spectrum of the network's adducts.
    fingerprint_separation_score: float | None = None

    # cosine of the mean tower vector of its generated spectra with each measured spectrum's vector, averaged over
    # the measured spectra of one generator adduct. None without the column, for a molecule with no spectrum of the
    # generator's adducts, and for a candidate the generator makes no spectrum for.
    generated_tower_score: float | None = None

    # measured spectra of the candidate's nearest library structures against the molecule's, times their Tanimoto,
    # averaged over the molecule's spectra; 0 with no neighbour. None without the column.
    neighbour_match: float | None = None

    # one of the molecule's adducts, 0 with none at the table's floor. It reads no peak. None without the column.
    neighbour_likeness: float | None = None

    # molecule's table candidates. None without the block `table_ranker`, and for a candidate no table holds.
    table_ranker_score: float | None = None

    # candidate is the true structure against "none of the candidates with references is", from its own reference
    # spectra. None for a candidate without a reference of the molecule's adducts, and without the column.
    reference_evidence: float | None = None

    # column`): the mean over the molecule's spectra of cos(z, z') / 0.05, plus the fragment leg's b1 e1 + b2 e2 for a
    # network with the leg. None for a molecule without a spectrum of the reader's adducts, and without the column.
    round_trip_score: float | None = None

    # embedding form"; `round-trip-encoder embedding-column`): the product z̄ ⊙ z' (z̄ the mean of the molecule's
    # spectra's z) read on each direction over its spread, the leading first. None for a molecule without a spectrum
    # of the reader's adducts, for a structure RDKit cannot read, and without the column.
    round_trip_projection: tuple[float, ...] | None = None
    # Written beside it: the share of the molecule's spectra of the reader's adducts with under 5 fragment peaks
    # (peaks at least 2 Da below the precursor), the same on every candidate of a molecule. The selector reads it
    # times `round_trip_score` (the term `round-trip-few-peaks`). None without the column.
    round_trip_few_peaks: float | None = None

    # candidate, 0 for one the table lacks. None for every other candidate, and in a profile without the block
    # `lists.channel_prior`; the true structure scored beside a traced run has it as a PubChem candidate would.
    channel_prior: float | None = None

    # over every structure the PubChem generator's first pass scored for the molecule (the matched window, each
    # structure key once), not over the structures it kept. The same two numbers on each PubChem candidate of a
    # molecule; None for every other candidate, for a molecule whose window the separation score could not read, and
    # in a profile without the block `lists`. A kept pool writes the three columns only when one of them is filled, so
    # the kept pools of every other profile keep their bytes.
    window_fit_mean: float | None = None
    window_fit_spread: float | None = None

    # evidence of the candidate from the analogs one arm picks (the run's `analog_score` from another pick). Read by
    # `selector validate --analog-term reader` in `analog_score`'s place. None without the column.
    reader_analog_score: float | None = None

    # molecule's 100 best analogs, `tan` the candidate's Tanimoto to an analog and `sim` the analog's similarity: the
    # largest `tan x sim^4`, the largest `tan`, and `tan` to the analog of highest similarity. Written into kept pools
    # by `analogs max-columns`. None without the columns, and for a molecule without an analog.
    analog_max_product: float | None = None
    analog_max_tanimoto: float | None = None
    analog_best_tanimoto: float | None = None
    # The largest `tan x sim` over the analogs within 0.01 Da of the molecule's neutral mass (an isomer with a
    # spectrum); 0 for a molecule with analogs and none of its own mass.
    analog_isomer_product: float | None = None
    # The first two again over the analogs whose source is a natural-product library; 0 with none.
    analog_np_max_product: float | None = None
    analog_np_max_tanimoto: float | None = None
    # Zero-cost writer beam provenance: populated on ANY pool candidate (database, edits, pubchem, written) whose
    # structure key appeared in the writer's finished beam before database exclusion and `kept` truncation, WITHOUT
    # mutating `groups` (never triggers `penalty:written` or `judged_apart`). None when not written or without writer.
    writer_beam_rank: int | None = Field(default=None, gt=0)
    writer_keep_score: float | None = None
    writer_member_share: float | None = Field(default=None, gt=0.0, le=1.0)
    # Pure sequence-only writer score (`best[smiles]`, strictly without `formula_keep` mass-error log P(formula))
    # and its 1-based distinct-key rank over unfiltered beam candidates.
    writer_seq_score: float | None = None
    writer_seq_rank: int | None = Field(default=None, gt=0)
    # Pre-exclusion Zipf consensus weight, per-member membership flags (`wr1`, `ws-fp4`), Arm-D rank & CBW echo state.
    writer_zipf_weight: float | None = Field(default=None, ge=0.0)
    in_wr1: bool | None = None
    in_fp4: bool | None = None
    arm_d_rank: int | None = Field(default=None, gt=0)
    cbw_max_tan: float | None = None
    is_cbw_echo: bool | None = None
    # Query-level unfiltered Dual-Arm summary columns persisted for Stage-B Arbitrator parity.
    rho_novel_cat: float | None = None
    n_raw_beam: int | None = Field(default=None, ge=0)
    top1_in_cat: bool | None = None
    pc_rte_fg_tan: float | None = None

    @property
    def generated(self) -> bool:
        return bool(self.groups & {PoolGroupName.EDITS, PoolGroupName.WRITTEN})

    @property
    def pubchem_only(self) -> bool:
        return PoolGroupName.PUBCHEM in self.groups


class LeaderFit(StrEnum):


    SEPARATION = "fingerprint_separation_score"

    TOWERS = "tower_score"

    FRAGMENTS = "fragment_explanation"


class PubchemLeaderGateConfig(FrozenModel):

    fit: LeaderFit = LeaderFit.SEPARATION
    # How much of the documentation is added to the standardised fit.
    documentation_weight: float = Field(default=0.15, ge=0.0)
    # The leader's number must be over this.
    threshold: float = 4.0
    # And its documentation at least this.
    documentation_minimum: float = Field(default=5.0, ge=0.0)
    # The gate stays shut when a candidate's library score is this or more: the library has found the structure.
    # None: no such condition.
    library_ceiling: float | None = 0.9
    # A group smaller than this has no leader: a standard deviation of two or three candidates means little.
    smallest_group: int = Field(default=5, ge=2)


class PubchemLeader(FrozenModel):

    candidate: PooledCandidate
    # Its number S, its fit standardised within the group, and its documentation (0 when the table lacks it).
    score: float
    fit_z: float
    documentation: float
    # The pool's best library score; None when no candidate has one.
    best_library: float | None
    # The candidates of the group the fit was standardised over.
    group_size: int
    # Whether the gate fires: the leader goes first.
    fires: bool


class FragmentExplanationConfig(FrozenModel):

    # A fragment is cut out by this many bonds at most; a piece of a ring needs two.
    bonds: int = Field(default=2, ge=1, le=3)
    # A fragment gains or loses up to this many hydrogens when its bonds break.
    hydrogens: int = Field(default=2, ge=0)
    # A peak is explained by a fragment ion this near: the larger of the two.
    tolerance_ppm: float = Field(default=10.0, gt=0.0)
    tolerance_floor: float = Field(default=0.005, ge=0.0)
    # An explained peak counts exp(-bond_penalty x (bonds - 1)) of its intensity.
    bond_penalty: float = Field(default=0.5, ge=0.0)


class FragmentShareConfig(FrozenModel):

    weight: float = Field(default=0.2, ge=0.0)
    temperature: float = Field(default=0.05, gt=0.0)
    # Whose candidates are judged and take the term; empty is every candidate, the database's too. Where our networks
    # know the chemistry they are right about a rival 90% to 99% of the time and the fragment-explanation judge 70%,

    groups: tuple[PoolGroupName, ...] = (PoolGroupName.PUBCHEM,)

    # for the fragment generator on every candidate the plain score gained more on the fixed lists). None leaves the
    # settings' fingerprint as it was before the field existed.
    term: Literal["plain"] | None = None


class MassErrorTermConfig(FrozenModel):

    weight: float = Field(default=0.05, ge=0.0)
    # Beyond this the error says no more: a candidate 6 ppm off and one 9 ppm off are both another formula.
    cap: float = Field(default=5.0, gt=0.0)


class DecoderShareConfig(FrozenModel):

    # The share of the pool's probability a candidate holds is multiplied by this and added to its score.
    weight: float = 0.1
    # The softmax's temperature: larger spreads the pool's probability over more candidates (default 1.0 keeps every
    # existing selector and S103-S107 fingerprint bit-identical; tau=3..5 mitigates 5-30 nat softmax collapse).
    temperature: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    # How much of the log-probability from the formula alone is taken off the one given the spectra: what is left is
    # what the spectra add.
    formula_share: float = 0.75



# orders lead with such candidates, and the pool ranker sees it as a feature.
LIBRARY_CONFIDENCE = 0.8


class LinearPoolRankerWeights(FrozenModel):

    feature_names: tuple[str, ...]
    weights: tuple[float, ...]
    # Each feature's mean and spread over the candidates the ranker was fitted to.
    means: tuple[float, ...]
    scales: tuple[float, ...]
    # The penalty on large weights it was fitted with, and the pools it was fitted to.
    l2: float
    pools: int


class CandidateRuleName(StrEnum):

    # Rule H11: the atoms an adduct removes exist in the candidate.
    ADDUCT_ATOMS = "adduct-atoms"


class PoolOrder(StrEnum):

    # The spectral library's score alone: the baseline's order.
    LIBRARY = "library"
    # The analog evidence alone.
    ANALOG = "analog"
    # The larger of the two scores.
    LARGER = "larger"
    # Reciprocal rank fusion of the two rankings.
    RECIPROCAL_RANK = "rrf"

    MASS_ERROR = "mass"
    # A candidate whose own spectra match the molecule's well goes first; every other one is ordered by its analogs.
    CONFIDENT_LIBRARY = "library-first"

    FINGERPRINT = "fingerprint"
    # As `library-first`, with the rest ordered by the predicted fingerprint instead of the analogs.
    CONFIDENT_LIBRARY_THEN_FINGERPRINT = "library-first-fingerprint"
    # As `library-first`, with the rest ordered by the sum of the analog evidence and the fingerprint similarity.
    CONFIDENT_LIBRARY_THEN_BOTH = "library-first-both"
    # As `library-first-both`, with the two scores put on a common scale within the pool before they are added.
    CONFIDENT_LIBRARY_THEN_STANDARDIZED = "library-first-standardized"

    TOWERS = "towers"
    # As `library-first`, with the rest ordered by the analog evidence plus a share of the two towers' score.
    CONFIDENT_LIBRARY_THEN_ANALOG_AND_TOWERS = "library-first-towers"

    RANKER = "ranker"

    DOCUMENTATION = "documentation"

    NATURAL_LIKENESS = "natural-likeness"


class OrderTerm(StrEnum):

    # The named order; for `library-first-towers`, `library-first` on the analog evidence alone.
    BASE = "base"
    # `library-first-towers`: the analog evidence plus the towers' share.
    TOWERS = "towers"
    # The groups' penalties taken off.
    PENALTIES = "penalties"
    CATALOG_FINGERPRINT = "catalog-fingerprint"
    DOCUMENTATION = "documentation"
    MASS_ERROR = "mass-error"
    LIKENESS = "likeness"
    # The decoder's share added.
    DECODER = "decoder"
    # The fragment judge's term added.
    FRAGMENTS = "fragments"

    SELECTOR = "selector"

    # places filled again in the ranker's order.
    TABLE_RANKER = "table-ranker"


class World(StrEnum):

    # In the structure database, with reference spectra in the library (class 1; the cell `t1`).
    REFERENCES = "references"
    # In the structure database, without a spectrum (`t2-coconut`).
    DATABASE = "database"
    # Held by PubChem alone (`t2-far-pubchem`).
    PUBCHEM = "pubchem"
    # In no database (class 3; `t3-far`).
    NOWHERE = "nowhere"


class WorldPrior(FrozenModel):

    references: float = Field(ge=0.0)
    database: float = Field(ge=0.0)
    pubchem: float = Field(ge=0.0)
    nowhere: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _sums_to_one(self) -> Self:
        if abs(self.references + self.database + self.pubchem + self.nowhere - 1.0) > 1e-6:
            raise ValueError("a world prior's four shares sum to 1")
        return self

    def share(self, world: World) -> float:
        return getattr(self, world.value)

    @classmethod
    def normalized(cls, shares: dict[World, float]) -> "WorldPrior":
        """The prior of `shares`, each divided by their sum; a world missing from them has none."""
        total = sum(shares.values())
        if total <= 0:
            raise ValueError("a world prior needs a world with a share")
        return cls(**{world.value: shares.get(world, 0.0) / total for world in World})


class SeparationKind(StrEnum):
    """What the column `fingerprint_separation_score` holds when it is not a `pt-fp` network's separation score (the     profile block `fingerprint_separation`'s `kind`; None for that score)."""

    # A native fingerprint release's fit of the candidate, as A's PubChem channel computes it.
    NATIVE = "native"


class TowersTerm(StrEnum):


    TOWERS = "towers"
    # The round-trip encoder's whole score times 0.05 (`RoundTripPlaceScorer`): on kept pools of a profile whose
    # places are the towers', the column `round_trip_score` times 0.05 in the towers' place.
    ROUND_TRIP = "round-trip"
    # No term: the selector learns no weight for it.
    NONE = "none"


class PlaceScorer(StrEnum):


    TOWERS = "towers"
    # The round-trip encoder of the block `round_trip`, its whole score times 0.05 (`RoundTripPlaceScorer`).
    ROUND_TRIP = "round-trip"


class EditParentForm(StrEnum):

    # The parent scored as itself.
    OWN = "own"
    # The parent's bits with the product's formula, its fragment ions matched also at their mass plus the move's

    VIRTUAL_PRODUCT = "virtual-product"


class SelectorForm(StrEnum):

    # Today's sum, its numbers learned: the analog evidence's weight (the scale), the towers' and the two judges'
    # weights, and each group's penalty (form C).
    CONSTANTS = "constants"
    # A weight a feature of `selector_features` (form A).
    LINEAR = "linear"
    # Form C's numbers and a reader of each measured peak against each candidate's landed share (part 2's `sel-n0`).
    NETWORK = "network"


class SelectorExposure(StrEnum):

    # Selector pools, or the cells' pools of other folds: a reading of it is fair.
    SELECTOR_POOLS = "selector-pools"
    # Every pool, the cells' or the 250's: for Kaggle only, refused by local scoring.
    EVERYTHING = "everything"


class FittedPools(FrozenModel):
    """One run's kept pools of one split that a selector was fitted to."""

    run_id: str
    split: str

    run_fingerprint: str | None = None
    settings_fingerprint: str | None = None


class FittedSelector(FrozenModel):

    form: SelectorForm
    # `terms-v1` or `pool-v1`: the code refuses a set it does not compute.
    feature_set: str
    feature_names: tuple[str, ...]
    weights: tuple[float, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    # The library score from which a candidate leads by rule, ordered among such candidates by that score; None: no
    # guard.
    guard_confidence: float | None
    # The worlds' shares of the fit's weight, by the true candidate's world, over the pools the fit used.
    fitted_prior: WorldPrior
    l2: float
    # The labelled pools the fit used: by the molecule's world, then by its true candidate's world.
    pools: dict[World, dict[World, int]]
    # The molecules of each world the fit read, those whose pool does not hold the true structure counted too: with
    # `pools`, each world's recall, from which another make-up's prior follows (`moved_prior`).
    molecules: dict[World, int]

    make_up: WorldPrior
    fitted_on: tuple[FittedPools, ...]
    exposure: SelectorExposure
    # For `terms-v1`: the fingerprint of the order's settings with the learned numbers left out. A profile whose
    # order differs in anything else (the decoder's temperature, a group judged apart) is refused.
    order_fingerprint: str | None = None
    # The code's version.
    code: str
    # The form `network`: the peak reader's layers by name, each flattened (`PeakReaderNetwork.state`).
    reader_weights: dict[str, tuple[float, ...]] | None = None
    # The table of documented structures the term `documentation` was read from, by `selector fit

    # run of a profile that reads another table is refused.
    documentation_table: str | None = None

    # every whole pool at step 0, at step 300 and at its last step (`fit_peak_reader`). None in a selector fitted
    # before; no order reads them.
    seed: int | None = None
    steps: int | None = None
    whole_pool_losses: tuple[tuple[int, float], ...] | None = None

    # numbers are the fits' means and its reader holds every fit's hidden units side by side, so it orders as any
    # selector of its form. None for one fit, whose seed is `seed`.
    bag_seeds: tuple[int, ...] | None = None

    # copy) were left out of the fit's pools. None in a selector fitted before, which kept them as wrong candidates.
    true_twins_left_out: bool | None = None

    # `tower_score` is refused (`final_orderer`); `none` reads no such term and fits any profile.
    towers_term: TowersTerm = TowersTerm.TOWERS
    # What the column `fingerprint_separation_score` of the fit's pools held: None for a `pt-fp` network's separation

    # the term `fingerprint-separation`; a profile whose block `fingerprint_separation` is of another kind is refused.
    separation_kind: SeparationKind | None = None

    @model_validator(mode="after")
    def _one_number_a_feature(self) -> Self:
        if not len(self.feature_names) == len(self.weights) == len(self.means) == len(self.scales):
            raise ValueError("a fitted selector holds one weight, mean and scale a feature")
        return self

    def recipe(self) -> str:
        """What a selector is fitted as, without what it was fitted to: its form, feature set, make-up, guard and         documentation table."""
        make_up = ",".join(f"{self.make_up.share(world):.4f}" for world in World)
        return (
            f"form {self.form.value}; features {self.feature_set}; make-up {make_up}; guard {self.guard_confidence}; "
            f"documentation {self.documentation_table}"
            + (f"; towers term {self.towers_term.value}" if self.towers_term != TowersTerm.TOWERS else "")
        )

    @property
    def scale(self) -> float:
        """What turns the profile's units into a log-probability: for the forms `constants` and `network`, the analog
        evidence's weight; 1 for the form `linear`."""
        return self.weights[0] if self.form in (SelectorForm.CONSTANTS, SelectorForm.NETWORK) else 1.0

    def moved_prior(self, make_up: WorldPrior) -> WorldPrior:
        """The world prior of the fit's pools weighed by `make_up` in place of the fit's make-up: each molecule
        world's labelled pools by their true candidate's world, weighed by its share over its molecules."""
        shares = dict.fromkeys(World, 0.0)
        for molecule_world, by_candidate in self.pools.items():
            count = self.molecules.get(molecule_world, 0)
            if not count:
                continue
            for candidate_world, pools in by_candidate.items():
                shares[candidate_world] += make_up.share(molecule_world) * pools / count
        return WorldPrior.normalized(shares)


class TrustMap(FrozenModel):

    shares: tuple[float, ...]
    share_trusts: tuple[float, ...]
    library_scores: tuple[float, ...] = ()
    guard_trusts: tuple[float, ...] = ()

    @model_validator(mode="after")
    def _points_pair(self) -> Self:
        if len(self.shares) != len(self.share_trusts) or len(self.library_scores) != len(self.guard_trusts):
            raise ValueError("a trust map holds one trust a point")
        if not self.shares:
            raise ValueError("a trust map has at least one point of its share")
        return self


class StrengthBand(FrozenModel):

    cosine: float
    strength: float = Field(ge=0.0, lt=1.0)



SET_PASS_STRENGTHS = (
    StrengthBand(cosine=0.6, strength=0.17),
    StrengthBand(cosine=0.7, strength=0.36),
    StrengthBand(cosine=0.8, strength=0.65),
)


class SetPassModel(FrozenModel):

    # A source's first candidates read, and only those trusted this much or more.
    source_depth: int = 3
    trust_floor: float = 0.05
    # The target's first candidates the opposite moves are applied to, and over which `c` is counted.
    target_depth: int = 25
    strengths: tuple[StrengthBand, ...] = SET_PASS_STRENGTHS
    # The lift's weight: the order is the selector's score plus `weight x lift`.
    weight: float = 1.0
    # A molecule whose own leader is trusted this much or more keeps its leader.
    lock_trust: float = 0.9
    # The guard from below: the pass runs only with at least `guard_below_factor` times the links chance gives a set
    # of its size, `chance_links` among `chance_molecules` molecules (the visible test's 4 among 400), scaled by the
    # pairs of molecules.
    guard_below_factor: float = 4.0
    chance_links: float = 4.0
    chance_molecules: int = 400
    # The guard from above: the pass is abandoned when more than this share of molecules is linked, or would get a
    # new leader.
    guard_above_linked: float = 0.5
    guard_above_leaders: float = 0.15
    trust_map: TrustMap
    # The selector the trust map was fitted for: its name, its file's SHA-256, and its recipe (`selector_recipe`).
    selector_name: str
    selector_fingerprint: str
    selector_recipe: str
    # The out-of-fold scores the map was fitted on (by the names `selector validate --scores` gave them), and the
    # molecules of each left out.
    fitted_on: tuple[str, ...] = ()
    left_out: int = 0
    code: str = ""

    def strength(self, cosine: float) -> float:
        """A link's strength at `cosine`: the band's at or below it; 0 under the lowest band."""
        found = 0.0
        for band in sorted(self.strengths, key=lambda band: band.cosine):
            if cosine >= band.cosine:
                found = band.strength
        return found

    def links_needed(self, molecules: int) -> float:
        """The guard from below: the links a set of `molecules` must draw for the pass to run."""
        pairs = molecules * (molecules - 1) / 2
        chance_pairs = self.chance_molecules * (self.chance_molecules - 1) / 2
        return self.guard_below_factor * self.chance_links * pairs / chance_pairs


class TableRankerSettings(FrozenModel):

    num_leaves: int = Field(default=63, ge=2)
    learning_rate: float = Field(default=0.03, gt=0.0)
    min_data_in_leaf: int = Field(default=40, ge=1)
    feature_fraction: float = Field(default=0.7, gt=0.0, le=1.0)
    bagging_fraction: float = Field(default=0.8, gt=0.0, le=1.0)
    lambda_l2: float = Field(default=1.0, ge=0.0)
    rounds: int = Field(default=500, ge=1)
    truncation_level: int = Field(default=30, ge=1)
    # The threads a booster is fitted on; the same seeds on the same threads give the same booster.
    threads: int = Field(default=8, ge=1)
    # The weight of a molecule of each class, shared among that class's molecules of a fit (section 5.4): the
    # make-up of the test's table half by the probes, a setting with a name, not fitted. A molecule whose true
    # structure has reference spectra in the library (`references`, `t1`) is class 1; one a table holds without them
    # (`database`) is class 2.
    class_1_weight: float = Field(default=0.45, ge=0.0)
    class_2_weight: float = Field(default=0.55, ge=0.0)


class TableRankerExposure(StrEnum):

    # The development twin `tr-dev`: no cell molecule, no molecule of the organizer's held 250, none of the 250
    # validation molecules. A local reading of it is fair.
    DEVELOPMENT = "development"
    # The everything twin `tr-everything`: every kept pool, the cells' and the held ones among them. For Kaggle only;
    # local scoring refuses it.
    EVERYTHING = "everything"

    # fit world, the recipe of the gate reading. A local reading of it is fair on the 250's splits and the organizer's
    # held worlds; a split that holds a structure it was fitted on is refused (`fitted_structures`).
    CELLS = "cells"


class TableRankerPlace(StrEnum):

    # Its score is a column, `table_ranker_score`, that a selector may read; the order is the profile's.
    COLUMN = "column"
    # The profile's final order with the places its table candidates hold filled again in the ranker's order, the
    # guard's first by their library score (`table_ranker_order`, `refilled_table_places`).
    MAIN = "main"
    # The same for the table candidates without a reference match alone (no library score: `has_reference_match`):
    # every candidate with one keeps the order's place, whatever its library score, so the guard has nothing to lead

    MAIN_UNREFERENCED = "main-unreferenced"


class TableRankerPools(FrozenModel):
    """One run's kept pools of one split that a table ranker was fitted on, with the SHA-256 of their manifest."""

    run_id: str
    split: str
    molecules: int
    manifest_sha256: str
    # The molecules of the split left out of the fit because their true structure is held out (`fit --leave-out`).
    left_out: int = 0


class FittedTableRanker(FrozenModel):

    column_names: tuple[str, ...]
    # One LightGBM model text a seed of the bag.
    boosters: tuple[str, ...]
    settings: TableRankerSettings
    seeds: tuple[int, ...]
    exposure: TableRankerExposure
    fitted_on: tuple[TableRankerPools, ...] = ()
    # The molecules (groups) fitted on, by split, and the rows (table candidates).
    groups: dict[str, int] = Field(default_factory=dict)
    rows: int = 0
    code: str = ""
    # The table of documented structures its column `documentation` was read from (`pubchem`, `pubchemlite`); None
    # when it read none. A run's profile must read the same.
    documentation_table: str | None = None

    reading: str = ""
    # The true structures (connectivity keys) of every molecule its fit read: a local reading of a molecule whose
    # true structure is one of them is refused (`retrieve validate`, `table-ranker validate --ranker`).
    fitted_structures: tuple[str, ...] = ()
    # The splits whose molecules' structures were left out of the fit (`fit --leave-out`): the organizer's held 250.
    left_out: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _a_booster_a_seed(self) -> Self:
        if len(self.boosters) != len(self.seeds) or not self.boosters:
            raise ValueError(f"{len(self.boosters)} boosters for {len(self.seeds)} seeds: one booster a seed")
        return self





class DocumentationRerankConfig(FrozenModel):

    # How much of a candidate's documentation is added to its number.
    weight: float = Field(default=0.25, ge=0.0)
    # How much a place costs: the number falls by this much times the logarithm of the rank.
    rank_weight: float = Field(default=1.5, gt=0.0)
    # How many of the order's first candidates are ordered again.
    depth: int = Field(default=25, ge=2)
    # True: the first place never moves; the others of the first `depth` are ordered behind it.
    lock_first: bool = False


class RankedCandidate(FrozenModel):

    # The structure as the ranking and a kept pool read it: its key, its SMILES, its mass error, and the score the
    # list ordered it by.
    candidate: Candidate
    # The scorer's key: one vote an identity. None where nothing computed it: our arm's order holds the whole pool,
    # whose keys the stages and the ranking compute only as far as they read.
    connectivity_key: str | None = None
    # The list's own score.
    score: float | None = None
    # That score less the list's mean, over its spread; None for a score that is not finite.
    standardised: float | None = None
    # Every column of the pool for it.
    pooled: PooledCandidate | None = None
    # The list that put it here: `main`, `channel`, `second`, `ours`, or a fuser's list.
    origin: str

    @property
    def structure_key(self) -> str:
        return self.candidate.structure_key

    @property
    def smiles(self) -> str:
        return self.candidate.smiles

    @property
    def identity(self) -> tuple[str, str]:
        """The structure key and the SMILES: how the pool tells its candidates apart."""
        return self.candidate.structure_key, self.candidate.smiles


class RankedList(FrozenModel):

    name: str
    candidates: tuple[RankedCandidate, ...]
    tail: tuple[RankedCandidate, ...] = ()

    @property
    def in_order(self) -> tuple[RankedCandidate, ...]:
        """The candidates, then the tail."""
        return self.candidates + self.tail


class ReferenceRows(FrozenModel):

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    adducts: np.ndarray
    precursor_mzs: np.ndarray
    peak_offsets: np.ndarray
    mzs: np.ndarray
    intensities: np.ndarray
    structure_keys: np.ndarray
    smiles: np.ndarray
    exact_masses: np.ndarray

    @model_validator(mode="after")
    def _one_length(self) -> Self:
        rows = len(self.adducts)
        columns = (self.precursor_mzs, self.structure_keys, self.smiles, self.exact_masses)
        if any(len(column) != rows for column in columns) or len(self.peak_offsets) != rows + 1:
            raise ValueError("the columns of reference rows differ in length")
        if len(self.mzs) != len(self.intensities) or (rows and int(self.peak_offsets[-1]) != len(self.mzs)):
            raise ValueError("the peaks of reference rows do not fit their offsets")
        return self

    def __len__(self) -> int:
        return len(self.adducts)


class ReferenceName(FrozenModel):

    structure_key: str
    smiles: str
    exact_mass: float


class ReferenceHit(FrozenModel):

    score: float
    matched_peaks: int
    names: tuple[ReferenceName, ...]


class StageContext(FrozenModel):

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    evidence: MassEvidence
    # The molecule's pool with every column, as the judges left it.
    pool: tuple[PooledCandidate, ...]
    # Whether the ranking leaves a candidate out: a PubChem, documented or catalog candidate whose connectivity key
    # the split treats as absent (a class 3 split's true structure). Never for a run of the test.
    masked: Callable[[Candidate | PooledCandidate], bool] = lambda _: False

    energy_references: Callable[[str], Sequence[Spectrum]] | None = None

    submitted_groups: tuple[PoolGroupName, ...] | None = None
    # The precursor's mass error may not be read for this molecule (a public split of the tuning exam): a list's order
    # reads it as 0.
    mass_independent: bool = False
    # The public arm's lists by name as its views made them (after a list's own stages, before any fuser), for the

    # without the block `lists`.
    lists: dict[str, RankedList] = Field(default_factory=dict)
    # Per-query forward peak evidence and per-member scores cached from `pool/fragment-judge` so shortlist stages
    # (`wide-v4`, `D50`/`D100`, Pass-2) slice without repeating 2-FG/3-FG forward passes; never persisted past one
    # query molecule.
    forward_peak_evidence: PeakEvidence | None = None
    forward_peak_scores: np.ndarray | None = None
    forward_member_scores: tuple[np.ndarray | None, ...] | None = None
    forward_smiles_index: Mapping[str, int] | None = None
    forward_scorer_id: int | None = None
    forward_spectra: tuple[Spectrum, ...] | None = None

    unfiltered_beam_stats: Any | None = None


class ViewOrder(StrEnum):

    # The profile's own final order: the pool selector's, or the hand-set one. The main list's.
    OURS = "ours"
    # The channel's order (map row 6): `S = z + prior_weight x channel_prior`, z the separation score standardised by
    # the PubChem window's fit (the group's own mean and spread for a pool without it). PubChem's list.
    CHANNEL = "channel"
    # The same formula over the view's own candidates, with the documentation as the prior: the second list's first
    # order, before the table ranker.
    FIT_PRIOR = "fit-prior"

    # place `second`): the second list's. Needs the block `table_ranker`.
    TABLE_RANKER = "table-ranker"



CHANNEL_PRIOR_WEIGHT = 0.15


class ListViewConfig(FrozenModel):

    name: str = Field(min_length=1)
    groups: tuple[PoolGroupName, ...] = Field(min_length=1)
    order: ViewOrder = ViewOrder.OURS
    depth: int = Field(gt=0)
    # The prior's weight of the orders `channel` and `fit-prior`; None is `CHANNEL_PRIOR_WEIGHT`, and the order `ours`
    # takes none.
    prior_weight: float | None = Field(default=None, ge=0.0)

    @field_validator("groups")
    @classmethod
    def _sorted_once_each(cls, groups: tuple[PoolGroupName, ...]) -> tuple[PoolGroupName, ...]:
        return tuple(sorted(set(groups)))

    @model_validator(mode="after")
    def _weight_of_an_order_with_a_prior(self) -> Self:
        if self.prior_weight is not None and self.order == ViewOrder.OURS:
            raise ValueError(f"the view {self.name} is ordered by ours, which reads no prior: it takes no prior_weight")
        return self


class PriorColumn(StrEnum):


    DOCUMENTATION = "documentation"
    # The channel's prior of six terms (map row 6), on PubChem's candidates: the block `lists.channel_prior` fills it.
    CHANNEL = "channel_prior"


class ChannelOrderConfig(FrozenModel):

    groups: tuple[PoolGroupName, ...] = Field(min_length=1)
    prior: PriorColumn
    prior_weight: float = Field(default=CHANNEL_PRIOR_WEIGHT, ge=0.0)
    window: bool


class SlotMergeConfig(FrozenModel):

    main: str = "main"
    channel: str = "channel"
    library_shield: float = 0.9
    dense_lead: float = 600.0
    dense_slots: tuple[int, ...] = (2, 4, 6, 8, 10)
    sparse_slots: tuple[int, ...] = (4, 8, 12, 16, 20)
    promotion_score: float = 6.0
    promotion_prior: float = 5.0
    promotion_lead: float = 150.0
    # The column whose raw value is the fit, and the column read as the prior.
    fit: LeaderFit = LeaderFit.SEPARATION
    prior: PriorColumn = PriorColumn.DOCUMENTATION
    depth: int = Field(default=25, gt=0)
    # True: the two leads (`dense_lead`, `promotion_lead`) are read in units of the PubChem window's spread of the
    # fit (`window_fit_spread`; the channel's own spread for a pool without it), so that they move with the scorer

    lead_in_spreads: bool = False

    # notebook reads the best fit of its pool's table candidates, and our main list holds generated groups too. A
    # candidate of no group is the group `database`. None is every candidate of the main list, as step 2 built it.
    # Example: `("database",)`: an edit product's fit of 40 does not stand against the channel's leader at 35.
    fit_groups: tuple[PoolGroupName, ...] | None = None

    @field_validator("dense_slots", "sparse_slots")
    @classmethod
    def _places_from_one(cls, slots: tuple[int, ...]) -> tuple[int, ...]:
        if any(slot < 1 for slot in slots):
            raise ValueError(f"a slot is a place counted from 1, not {min(slots)}")
        return tuple(sorted(set(slots)))

    @field_validator("fit_groups")
    @classmethod
    def _groups_sorted_once_each(cls, groups: tuple[PoolGroupName, ...] | None) -> tuple[PoolGroupName, ...] | None:
        if groups is None:
            return None
        if not groups:
            raise ValueError("fit_groups names no group: the leads would be measured from nothing")
        return tuple(sorted(set(groups)))

    @model_validator(mode="after")
    def _two_lists(self) -> Self:
        if self.main == self.channel:
            raise ValueError(f"the merge reads two lists, and names {self.main} twice")
        return self


class ListWeight(FrozenModel):
    """One list's weight in a fusion by place."""

    name: str = Field(min_length=1)
    weight: float = Field(ge=0.0)


class LeaderAgreement(FrozenModel):

    leader_of: str = Field(default="second", min_length=1)
    within: str = Field(default="main", min_length=1)
    places: int = Field(default=2, ge=1)

    @model_validator(mode="after")
    def _two_lists(self) -> Self:
        if self.leader_of == self.within:
            raise ValueError(f"the agreement compares two lists, and names {self.within} twice")
        return self


class ReciprocalRankConfig(FrozenModel):

    name: str = Field(default="fused", min_length=1)
    weights: tuple[ListWeight, ...] = Field(min_length=1)
    k: float = Field(default=3.0, gt=0.0)
    kept: int = Field(default=40, gt=0)
    # None: the lists are always fused, as every fusion before the gate (no fingerprint moves).
    agreement: LeaderAgreement | None = None

    @model_validator(mode="after")
    def _each_list_once(self) -> Self:
        names = [weight.name for weight in self.weights]
        if len(set(names)) != len(names):
            raise ValueError(f"a fusion weighs each list once, and names {', '.join(names)}")
        if self.agreement is not None:
            for name in (self.agreement.leader_of, self.agreement.within):
                if name not in names:
                    raise ValueError(f"the fusion's agreement reads the list {name}, which the fusion does not weigh")
        return self

    @property
    def list_names(self) -> tuple[str, ...]:
        return tuple(weight.name for weight in self.weights)


class DocumentationRerankStageConfig(DocumentationRerankConfig):

    kind: Literal["documentation-rerank"] = "documentation-rerank"


class PubchemLeaderGateStageConfig(PubchemLeaderGateConfig):

    kind: Literal["pubchem-leader-gate"] = "pubchem-leader-gate"


class FormulaGroupStageConfig(FrozenModel):

    kind: Literal["formula-group"] = "formula-group"
    # A column of the pool (`PooledCandidate`): the fragment generator's match is `fragment_explanation` when the block
    # `fragment_judge` names the generator.
    column: str = Field(default="fragment_explanation", min_length=1)
    weight: float = Field(default=1.0, ge=0.0)
    max_heavy_atoms: int | None = Field(default=60, gt=0)

    @field_validator("column")
    @classmethod
    def _a_column_of_the_pool(cls, column: str) -> str:
        if column not in PooledCandidate.model_fields:
            raise ValueError(f"{column} is not a column of the pool")
        return column


class LeaderSecondStageConfig(FrozenModel):

    kind: Literal["leader-second"] = "leader-second"
    list: str = Field(default="second", min_length=1)
    depth: int = Field(default=25, gt=1)


class FillStageConfig(FrozenModel):

    kind: Literal["fill"] = "fill"
    lists: tuple[str, ...] = Field(default=("main", "second", "channel"), min_length=1)
    depth: int = Field(default=25, gt=0)


class GroupPlaceTest(StrEnum):

    # The leader is moved whenever it stands lower than its place.
    ALWAYS = "always"
    # Only when its value in a column of the pool is not under the ranking's first candidate's by more than a margin.
    MARGIN = "margin"


class GroupPlace(FrozenModel):

    group: PoolGroupName
    # A place of the ranking, counted from 1. The first place is never given: it never moves.
    place: int = Field(ge=2)

    @model_validator(mode="after")
    def _not_the_database(self) -> Self:
        if self.group == PoolGroupName.DATABASE:
            raise ValueError("a place is given to a pool group's leader, and the database is the pool's base")
        return self



FIRST_GROUP_PLACES = (
    GroupPlace(group=PoolGroupName.PUBCHEM, place=2),
    GroupPlace(group=PoolGroupName.EDITS, place=3),
    GroupPlace(group=PoolGroupName.WRITTEN, place=4),
)


class GroupPlaceStageConfig(FrozenModel):

    kind: Literal["group-place"] = "group-place"
    places: tuple[GroupPlace, ...] = Field(default=FIRST_GROUP_PLACES, min_length=1)
    test: GroupPlaceTest = GroupPlaceTest.MARGIN
    # A column of the pool (`PooledCandidate`): the fragment generator's match is `fragment_explanation` when the block
    # `fragment_judge` names the generator.
    column: str = Field(default="fragment_explanation", min_length=1)
    # In spreads of the column over the ranking's first `spread_places`.
    margin: float = Field(default=1.0, ge=0.0)
    spread_places: int = Field(default=25, ge=2)
    # None: no shield.
    library_shield: float | None = 0.9

    @field_validator("column")
    @classmethod
    def _a_column_of_the_pool(cls, column: str) -> str:
        if column not in PooledCandidate.model_fields:
            raise ValueError(f"{column} is not a column of the pool")
        return column

    @field_validator("places")
    @classmethod
    def _each_group_once_by_place(cls, places: tuple[GroupPlace, ...]) -> tuple[GroupPlace, ...]:
        groups = [place.group for place in places]
        if len(set(groups)) != len(groups):
            raise ValueError(f"a group has one place, and the places name {', '.join(groups)}")
        if len({place.place for place in places}) != len(places):
            raise ValueError("two groups cannot have the same place: the second would push the first under its own")
        # One method, one fingerprint: the places in the order they are given.
        return tuple(sorted(places, key=lambda place: place.place))



SYNTHESIS_REFERENCES = "gnps-synthesis"


class ReferenceHitStageConfig(FrozenModel):

    kind: Literal["reference-hit"] = "reference-hit"
    # The public libraries whose built reference files the index holds (`build_public_sources references NAME`).
    references: tuple[str, ...] = Field(default=(SYNTHESIS_REFERENCES,), min_length=1)
    # The table of label conflicts the index is screened by (`build_public_sources label-conflicts NAME`): a library
    # spectrum that copies a training spectrum under another structure is left out. None: no screen.
    label_conflicts: str | None = None
    # True: the index of a local reading, without every scan one of whose names is a held structure (a validation or
    # tuning structure, one of the local panel's, or a tautomer of one). False reads every scan, for Kaggle only.
    leave_out_held: bool = False
    first_score: float = Field(default=0.80, gt=0.0, le=1.0)
    # None: no second place.
    second_score: float | None = Field(default=0.72, gt=0.0, le=1.0)
    matched_peaks: int = Field(default=4, ge=1)
    precursor_tolerance_ppm: float = Field(default=10.0, ge=0.0)
    precursor_tolerance_da: float = Field(default=0.002, ge=0.0)
    mass_tolerance_ppm: float = Field(default=10.0, ge=0.0)
    mass_tolerance_da: float = Field(default=0.003, ge=0.0)
    # None: no shield.
    library_shield: float | None = Field(default=0.9, gt=0.0)
    # None: a best match is tried whatever the number of its names.
    max_names: int | None = Field(default=5, ge=1)
    # How many of the best match's names are listed, the first of their order; None lists them all. 1 with `max_names`
    # None is the public stack's own form: one structure of the best record.
    listed_names: int | None = Field(default=None, ge=1)
    # How many of the ranking's first places are read to find the names it already holds by connectivity key (a
    # tautomer of a name under another key). Deeper, a name is found by its structure key alone.
    held_places: int = Field(default=25, ge=1)

    @field_validator("references")
    @classmethod
    def _sorted_once_each(cls, references: tuple[str, ...]) -> tuple[str, ...]:
        # One method, one fingerprint, whatever the order the libraries were named in.
        return tuple(sorted(set(references)))

    @model_validator(mode="after")
    def _second_under_first(self) -> Self:
        if self.second_score is not None and self.second_score > self.first_score:
            raise ValueError(
                f"the second place's score {self.second_score} is over the first place's {self.first_score}"
            )
        return self



StageConfig = Annotated[
    DocumentationRerankStageConfig
    | PubchemLeaderGateStageConfig
    | FormulaGroupStageConfig
    | LeaderSecondStageConfig
    | FillStageConfig
    | GroupPlaceStageConfig
    | ReferenceHitStageConfig,
    Field(discriminator="kind"),
]
# The stages that read the documentation, and so need a table of documented structures.
DOCUMENTATION_STAGES = ("documentation-rerank", "pubchem-leader-gate")





class ReferenceAnnotation(StrEnum):

    MEASURED = "measured"
    PUTATIVE = "putative"


class ReferenceTag(FrozenModel):

    # The training file's `ingest_lib`, or the added library's name.
    source: str
    instrument_kind: str
    # The mean of the spectrum's collision energies when its unit is eV; None otherwise.
    collision_energy_ev: float | None = None
    annotation: ReferenceAnnotation = ReferenceAnnotation.MEASURED
    # With `putative`: how many isomers the library names for the scan.
    named_isomers: int = Field(default=1, ge=1)


class PairReading(FrozenModel):

    # The two spectra's ids (`train_<row>` for a training spectrum).
    query_id: str
    reference_id: str
    # `GreedyCosineSimilarity.score` of the two, to the last digit.
    cosine: float
    # The pairs of peaks the cosine took.
    matched: int
    # The largest single product of the pairs taken.
    top_product: float
    # The share of each spectrum's squared intensity that found a partner.
    query_explained: float
    reference_explained: float
    # The unweighted entropy similarity of the same pairs (1 for one spectrum against itself).
    entropy_similarity: float


class ReferenceReadings(FrozenModel):

    structure_key: str
    # The molecule's spectra, and how many of them the candidate has a reference of the adduct for.
    queries: int
    covered: int

    library_score: float
    # The mean of the best cosine over the covered spectra; the share of the spectra covered.
    library_covered: float
    coverage: float
    # The best and the worst of the covered spectra's best cosines.
    best: float
    worst: float
    # The mean over the covered spectra of the mean of the three best references' cosines (fewer when it has fewer).
    top3_covered: float
    # Of each covered spectrum's best pair, the mean: the entropy similarity, the pairs of peaks, the share of the
    # query's intensity matched; and whether any best pair rests on three pairs of peaks or fewer.
    entropy: float
    matched: float
    query_explained: float
    few_pairs: bool
    # Exact min/max matched peak pairs across covered query scans and whether every covered scan is thin (`<= 3`).
    # `few_pairs` keeps spec-0068 `any <= 3` semantics for `b-wide-v4` / `readings.parquet` parity; these optional
    # fields separate one sparse low-CE scan from an all-scans-sparse decoy for future ranker refits.
    min_matched: int | None = None
    max_matched: int | None = None
    all_few_pairs: bool | None = None
    # How many references were compared and from how many sources, mirror copies counted once.
    references: int
    sources: int
    # The library score's mean over references within 10 eV of the query's energy, both stating eV (None when no
    # covered spectrum has one); whether any does.
    library_energy: float | None
    energy_known: bool
    # The commonest instrument kind among the covered spectra's best references (the first by name on a tie).
    lead_instrument: str
    # The candidate's library score less the best other candidate's; the same of `library_covered`; whether it leads;
    # its rank among the candidates with references (1 the first: library score, then mass error, then SMILES).
    gap: float
    library_covered_gap: float
    leads: bool
    rank: int
    # One of its references is a mirror copy of another candidate's (one scan under two names).
    named_twice: bool
    # For "none": the best and the second-best library score of the set, its best `library_covered` and entropy
    # similarity, the number of candidates with references.
    set_best: float
    set_second: float
    set_best_covered: float
    set_best_entropy: float
    referenced: int


class ReferenceEvidenceExposure(StrEnum):

    # No molecule a local score reads, or the 250 read out of fold only: `re-dev`.
    HELD_OUT = "held-out"
    # Every molecule of every kind, the tuning structures and all 250: Kaggle only, refused by every local reading.
    EVERYTHING = "everything"


class FittedReferenceEvidence(FrozenModel):

    # The recipe's name (`plus`) and the candidate readings it reads, in order.
    recipe: str
    candidate_readings: tuple[str, ...]
    candidate_weights: tuple[float, ...]
    candidate_means: tuple[float, ...]
    candidate_spreads: tuple[float, ...]
    set_readings: tuple[str, ...]
    set_weights: tuple[float, ...]
    set_means: tuple[float, ...]
    set_spreads: tuple[float, ...]
    constant: float
    # The share of molecules whose true structure has references, at which the evidence is read (S20: 0.20).
    share: float = Field(gt=0.0, lt=1.0)
    l2: float
    # Each split's weight in the fit (1 for one not named), the reference readings fitted on, and how many sets of
    # each split and state (`p1|kept`).
    kind_weights: dict[str, float]
    readings: tuple[str, ...]
    fitted_sets: dict[str, int]
    # The true structures' connectivity keys of the molecules fitted on: a reading of one of them is refused.
    fitted_molecules: tuple[str, ...] = ()
    exposure: ReferenceEvidenceExposure

    @model_validator(mode="after")
    def _lengths_agree(self) -> Self:
        candidate = {len(self.candidate_weights), len(self.candidate_means), len(self.candidate_spreads)}
        set_lengths = {len(self.set_weights), len(self.set_means), len(self.set_spreads)}
        if candidate != {len(self.candidate_readings)} or set_lengths != {len(self.set_readings)}:
            raise ValueError("a fitted reference evidence has one weight, mean and spread a reading")
        return self


class ReferenceEvidenceFitConfig(FrozenModel):

    # A recipe of `RECIPES` (`src/candidates/reference_evidence.py`): the candidate readings the model reads.
    recipe: str = "plus"
    l2: float = 1e-3
    # The make-up stored with the model: the share of molecules whose true structure has references (S20's).
    share: float = 0.20
    # Each split's weight; a split not named weighs 1.
    kind_weights: dict[str, float] = Field(default_factory=dict)
    folds: int = 5
    seed: int = 0
