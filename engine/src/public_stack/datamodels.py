
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

import numpy as np
from pydantic import ConfigDict, Field

from src.candidates.datamodels import PooledCandidate
from src.candidates.pool_columns import PoolFacts
from src.common.datamodels import FrozenModel

# The most structures a molecule's ranking holds between two layers: their file holds 25, and so does ours.
RANKING_DEPTH = 25


class LayerStatus(StrEnum):
    """How a layer ended over a run's molecules."""

    # The layer's rankings took the place of the ones it was given.
    APPLIED = "applied"
    # The layer is switched off by its setting: the rankings are the ones it was given.
    OFF = "off"
    # It raised: every molecule keeps the ranking it had ("fail closed").
    KEPT_AFTER_ERROR = "kept: the layer raised"
    # Its rankings failed a check of the base class or its own: every molecule keeps the ranking it had.
    KEPT_AFTER_CHECK = "kept: a check failed"

    KEPT_BY_GUARD = "kept: the session's guard"


class LayerBudget(FrozenModel):
    """A layer's clocks, in seconds; None is no limit."""

    # What the layer may spend once it has started. A layer reads it itself: only it knows what a molecule past the
    # budget keeps.
    seconds: float | None = None

    session_seconds: float | None = None


class LayerReport(FrozenModel):
    """What a layer did over a run: their audit file's counts, in our words."""

    layer: str
    status: LayerStatus
    # Molecules whose ranking is not the one the layer was given, and those whose first place is another structure.
    changed: int = 0
    first_place_changed: int = 0
    seconds: float = 0.0

    budget_bound: bool = False
    # What went wrong, for the three kept statuses.
    problem: str | None = None
    # The layer's own counts: how often each of its rules fired.
    counts: dict[str, float] = Field(default_factory=dict)


# --- the pinned pipeline's lists -------------------------------------------------------------------------------


class PinnedLists(FrozenModel):
    """The lists the pinned pipeline leaves for the layers after it, a molecule's SMILES best first (their
    `e004_candidate_inputs.json`)."""

    # The main list with the channel's list woven in, before the fusion with the second list.
    prefusion: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    # The second engine's list.
    engine2: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    # The channel's list.
    pubchem: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    # The main list past its first 25.
    base_tail: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    # What the fusion left out of its 25.
    fusion_overflow: dict[str, tuple[str, ...]] = Field(default_factory=dict)


# --- the consensus and the fragment check ----------------------------------------------------------------------

# A structure for their layers' bookkeeping: the scorer's connectivity key with the heavy atoms' counts, sorted by
# element (their `metric_identity`). Ethanol `CCO` is `("LFQSCWFLJHTTHZ", (("C", 2), ("O", 1)))`.
MetricIdentity = tuple[str, tuple[tuple[str, int], ...]]


class QuerySpectrum(FrozenModel):
    """One spectrum of a test molecule as their layers read it: a row of the pinned pipeline's table of test spectra,
    which its export writes as `effective_query_spectra.parquet`.

    Their layers read the ionization mode and the list of collision energies as the file has them, which
    `src.spectra`'s `Spectrum` does not keep."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    molecule_id: str
    # The peaks as the file has them, float64, the i-th m/z with the i-th intensity.
    mzs: np.ndarray
    intensities: np.ndarray
    precursor_mz: float
    adduct: str
    # `positive` or `negative`; None when the file has none.
    ionization_mode: str | None = None
    # The file's list of collision energies in eV, a null entry as nan; None when the spectrum has no list.
    collision_energies: tuple[float, ...] | None = None
    # The pinned pipeline's neutral mass of this spectrum (their column `nm`); None where it has none.
    neutral_mass: float | None = None
    # The file's instrument (`timsTOF`); None when the file has none. Their second engine's networks read it.
    instrument_type: str | None = None


class PinnedPipelineState(FrozenModel):
    """What the pinned pipeline holds when it has written its ranking, and its export reads to describe each listed
    candidate. Every list is a molecule's SMILES, best first."""

    # The molecules the pipeline ranked. In a commit run these are 12, and every other molecule's ranking is the
    # placeholder `CCO`.
    processed: frozenset[str] = frozenset()
    # The main engine's first 25 (their `BASE[molecule][0]`), and the best library match it found (`BASE[...][2]`).
    main: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    library_match: dict[str, float | None] = Field(default_factory=dict)
    # The merged list before the fusion, the second engine's list and the channel's list.
    prefusion: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    engine2: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    pubchem: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    # The two forward models' scores of a molecule's candidates, each by the candidate's SMILES or by the engine's
    # key of it (the canonical tautomer's key, stereochemistry kept).
    iceberg: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    glacier: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    # The molecules whose GLACIER scores came from a proxy adduct (their `N1_GL_MIDS`).
    proxy_forward: frozenset[str] = frozenset()


class ListedCandidate(FrozenModel):
    """One structure of a molecule's pinned ranking with what the pinned pipeline knew of it: a row of their
    `frozen_candidate_evidence.parquet`. Their column's name follows each field."""

    molecule_id: str
    smiles: str
    # The scorer's connectivity key; None for a string RDKit cannot read. `metric_key`.
    connectivity_key: str | None = None
    # Its place in the pinned ranking, from 1. `baseline_rank`.
    pinned_place: int
    # Whether the pinned pipeline ranked the molecule (False for a commit run's placeholder). `processed`.
    processed: bool = True
    # The main engine's best library match of the molecule, the same on each of its rows; 0 without one.
    # `library_max`.
    library_match: float = 0.0
    # Whether the molecule's GLACIER scores came from a proxy adduct. `proxy_gl`.
    proxy_forward: bool = False
    # The two forward models' scores of the candidate; None where a model gave none. `ice`, `gl`.
    iceberg: float | None = None
    glacier: float | None = None
    # The first place of the candidate's identity in the main engine's 25, the merged list before the fusion, the
    # second engine's list and the channel's list; 0 when a list does not hold it. `main_rank`, `prefusion_rank`,
    # `engine2_rank`, `pubchem_rank`.
    main_place: int = 0
    prefusion_place: int = 0
    engine2_place: int = 0
    pubchem_place: int = 0


class OutsideCandidate(FrozenModel):
    """A structure one of the pinned pipeline's lists held and its ranking left out: a row of their
    `outsider_evidence.parquet`."""

    molecule_id: str
    smiles: str
    connectivity_key: str
    # The list it was found in (`fusion_overflow`, `engine2`, `main_tail`, `pubchem`) and its place there.
    source: str
    source_place: int
    # 26 for the first one kept of a molecule, 27 for the second: it only fixes their order. `baseline_rank`.
    order: int
    processed: bool = True


class NeuralScore(FrozenModel):
    """What the neural scorer says of one candidate against the molecule's spectra: the neural columns of their
    `neural_candidate_features.parquet`. All 0 with `scored` False when the molecule could not be scored."""

    # The candidate's score, the mean over the molecule's spectra. After the two scorers are joined it is the mean
    # of their two standardised scores. `neural_score`.
    score: float = 0.0
    # The mean cosine of the spectrum's and the structure's embeddings. `neural_cos`.
    cosine: float = 0.0
    # The mean agreement of the predicted fingerprint with the structure's bits. `neural_fp`.
    fingerprint: float = 0.0
    # The spread of the score over the spectra (the population's standard deviation). `neural_std`.
    spread: float = 0.0
    # The spectra the scorer used, and the molecule's distinct adducts. `n_spectra`, `n_adducts`.
    spectra: int = 0
    adducts: int = 0
    # `neural_ok`.
    scored: bool = False


class ScoredCandidate(FrozenModel):
    """A listed candidate with its neural score: a row of `neural_candidate_features.parquet`."""

    candidate: ListedCandidate
    neural: NeuralScore = NeuralScore()


class ScoredOutsideCandidate(FrozenModel):
    """An outside candidate with its neural score: a row of `outsider_neural_features.parquet`."""

    candidate: OutsideCandidate
    neural: NeuralScore = NeuralScore()


class NeuralEvidence(FrozenModel):
    """A run's listed and outside candidates with their neural scores, by molecule id: what the consensus, the
    fragment check and the fills read. A molecule's listed candidates are in the order of their pinned places, its
    outside candidates in the order they were kept; a molecule without an outside candidate is absent there."""

    listed: dict[str, tuple[ScoredCandidate, ...]] = Field(default_factory=dict)
    outside: dict[str, tuple[ScoredOutsideCandidate, ...]] = Field(default_factory=dict)


class ScoringQuery(FrozenModel):
    """One molecule for a scorer: its spectra and the structures to judge against them."""

    molecule_id: str
    spectra: tuple[QuerySpectrum, ...]
    smiles: tuple[str, ...]


class SpectrumCandidateScorerConfig(FrozenModel):
    """The shape of the public kit's scorer and how its two outputs make a score (the kit's `config.json`; the fields
    it needs to score, of the 32 the file holds)."""

    # The structure's Morgan bits, and the peaks a spectrum is read by: its `max_peaks` most intense, and none of a
    # spectrum with fewer than `min_peaks`.
    fp_bits: int = 2048
    max_peaks: int = 96
    min_peaks: int = 3
    width: int = 192
    heads: int = 6
    layers: int = 3
    embedding: int = 192
    dropout: float = 0.1
    # score = cosine / temperature + fp_score_weight x fingerprint agreement.
    temperature: float = 0.1
    fp_score_weight: float = 2.0


class OutsideCandidateConfig(FrozenModel):
    """How many outside candidates a molecule may have (their `OUTSIDERS_PER_MOLECULE`), and how many strings may be
    keyed to find them."""

    per_molecule: int = 20
    checks: int = 30
    # The string a commit run's unranked molecule holds; never an outside candidate.
    placeholder: str = "CCO"


class ConsensusWeights(FrozenModel):
    """One variant of the consensus by place: the neural rank's weight for the first place and for the others, and
    the last places an outside candidate may take.

    Example: their `CUSTOM` is `ConsensusWeights(first_place=0.25, later_places=0.75)`."""

    first_place: float = Field(ge=0.0)
    later_places: float = Field(ge=0.0)
    rescued_places: int = Field(default=0, ge=0)


class FragmentScoreConfig(FrozenModel):
    """One setting of the fragment score: what a peak explained by a fragment of two broken bonds is worth, how a
    peak's intensity weighs, and how near a peak must be."""

    # A peak explained by the whole structure or by a piece one broken bond leaves is worth 1.
    two_bond_credit: float = 0.6
    # Whether a peak weighs by the square root of its intensity; else by the intensity.
    root_intensity: bool = False
    tolerance_da: float = 0.005
    # The hydrogens a fragment may have gained (negative: lost).
    hydrogen_shifts: tuple[int, ...] = (-2, -1, 0, 1, 2, 3)
    # A structure with more bonds than this is cut one bond at a time only.
    two_bond_limit: int = 100


class FragmentCheckConfig(FrozenModel):
    """Every threshold of the fragment check (their `parallax_physical`), as their code has it."""

    # The spectra read: at least `valid_peaks` peaks each, its `peaks_kept` most intense; the `bucket_spectra` with
    # most peaks of each (adduct, energy) bucket; `spectra_read` at most; fewer than `spectra_needed` skips the
    # molecule. `unknown_energy` stands for a spectrum without one collision energy.
    valid_peaks: int = 5
    peaks_kept: int = 120
    bucket_spectra: int = 2
    spectra_read: int = 12
    spectra_needed: int = 2
    unknown_energy: float = 30.0
    # The first candidates of the control ranking that get a fragment score, and the shortest ranking judged.
    candidates_scored: int = 12
    shortest_ranking: int = 3

    # The leader rule: only under this library match, with this many spectra, for places 2 to `contender_places`.
    library_gate: float = 0.87
    leader_spectra: int = 3
    contender_places: int = 6
    new_score_floor: float = 0.27
    new_margin: float = 0.095
    old_margin: float = 0.028
    vote_margin: float = 0.025
    vote_share: float = 0.70
    neural_margin: float = 0.23
    cosine_lead: float = 0.003
    fingerprint_slack: float = 0.012
    source_places: int = 5
    simulator_drop: float = 0.35
    winner_neural_weight: float = 0.05
    winner_simulator_weight: float = 0.025
    winner_support_weight: float = 0.01

    # The swaps of neighbours: places 2 to `swap_last_place`, at most `swaps` of them.
    swap_last_place: int = 11
    swaps: int = 2
    swap_new_margin: float = 0.085
    swap_old_margin: float = 0.015
    swap_vote_margin: float = 0.010
    swap_vote_share: float = 0.65
    swap_neural_slack: float = 0.08

    # The last place: outside candidates of the leader's formula are scored when the ranking has `tail_ranking`
    # structures or more, at most `tail_candidates` of them, each in two source lists or in the first
    # `tail_overflow_places` of the fusion's overflow.
    tail_ranking: int = 20
    tail_candidates: int = 8
    tail_overflow_places: int = 3
    tail_score_floor: float = 0.28
    tail_new_margin: float = 0.065
    tail_old_margin: float = 0.02
    tail_vote_margin: float = 0.01
    tail_vote_share: float = 0.65
    tail_neural_lead: float = 0.22
    tail_support_weight: float = 0.015


    # a spectrum's score that go to a vote.
    session_end_seconds: float = 8.55 * 3600
    reserve_seconds: float = 120.0
    vote_spectra: int = 2


class FragmentCheckAudit(FrozenModel):
    """What the fragment check did with one molecule: a row of their `spectral_parallax_audit.csv`."""

    molecule_id: str
    # `unchanged`, `fragment_neural_top1`, `adjacent_fragment_consensus`, `tail_supported`, or why the molecule
    # was left: `evidence_mismatch`, `unscored`, `formula_missing`, `few_spectra`, `frag_unavailable`,
    # `not_processed`, `time_budget`, `error:<its kind>`.
    reason: str = "unchanged"
    first_place_changed: bool = False
    last_place_changed: bool = False
    swaps: int = 0
    spectra: int = 0
    candidates: int = 0
    first_place_fragment_margin: float = 0.0
    first_place_neural_margin: float = 0.0
    new_candidate_source: str = ""


# --- the mass prior, the bonuses and the mass rule -------------------------------------------------------------


class BonusCandidate(FrozenModel):
    """One structure of a molecule's list as the pinned pipeline left it, with the neural scorer's score (a row of
    their `neural_candidate_features.parquet`).

    Example: quercetin at the pinned pipeline's place 4 with a neural score of 0.31."""

    smiles: str
    # Its place in the pinned pipeline's list, 1 the first (their `baseline_rank`).
    pinned_place: int
    # The neural scorers' score, higher the likelier; the places 2 to 25 read its rank among the listed candidates.
    neural_score: float
    # The scorer's key as the pinned pipeline stored it (their `metric_key`); None where it stored none.
    stored_key: str | None = None


class RefillCandidate(FrozenModel):
    """A structure the pinned pipeline considered and left out of its 25, with the neural scorer's score (a row of
    their `outsider_neural_features.parquet`). It fills a place the dedup freed."""

    smiles: str
    # None where the file holds no number; such a candidate fills no place.
    neural_score: float | None = None
    # Whether the neural scorer ran for it (their `neural_ok`).
    scored: bool = True
    stored_key: str | None = None


class DocumentationFlags(FrozenModel):
    """What the documentation table says of one structure of the public pool (a row of their `pool_popularity.csv`).

    Example: caffeine has a documentation of 18.43 (ln(1 + substance records) + ln(1 + articles)), a spectral
    library deposited it (1) and no natural-product table lists it (0)."""

    # Their `pop`.
    documentation: float = 0.0
    # Their `src_spectral_library`: whether a spectral library is among the structure's depositors.
    spectral_library: float = 0.0
    # 1 when any of their three natural-product columns is set, or the structure is in their LOTUS table.
    natural_product: float = 0.0


class MassPriorConfig(FrozenModel):
    """The mass prior's constants (their `MASS_CENTER`, `MASS_FREE`, `MASS_FULL`, `MASS_W`).

    A candidate's error is `(its exact mass - the molecule's neutral mass) / the neutral mass`, in ppm. Its distance
    is how far that error lies from the centre. Example with the defaults: an error of +4.5 ppm lies 6.0 from the
    centre -1.5, 3.0 past the free band, so the candidate loses `0.15 x 3.0 / (8.0 - 3.0)` = 0.09."""

    # The error an exact precursor reads on the test's instrument, by their measurement.
    centre_ppm: float = -1.5
    # A candidate this near the centre loses nothing.
    free_ppm: float = 3.0
    # A candidate this far or further loses the whole weight.
    full_ppm: float = 8.0
    weight: float = 0.15
    # A spectrum whose neutral mass is not above this is left out of the molecule's median.
    smallest_neutral_mass: float = 50.0


class PlaceBonusConfig(FrozenModel):
    """The constants of the bonuses on places 2 to 25 (their "variant M": `POP_W`, `SPEC_W`, `NP_W`,
    `LIB_HIT_GATE`, `PIN_OLD_LEADER`, `OUTSIDER_FILL`, `ENABLE_K14_DEDUP`).

    Example: a candidate at the pinned place 4 and the neural rank 2 scores `1 / (3 + 4) + 0.75 / (3 + 2)` = 0.293;
    with a documentation of 10 it gains `0.12 x 10 / 20` = 0.06, and as a natural product 0.12 more."""

    # The offset of both reciprocal ranks, and the neural rank's weight: literals of their score.
    place_offset: float = 3.0
    neural_weight: float = 0.75
    documentation_weight: float = 0.12
    # The documentation is divided by this before its weight.
    documentation_scale: float = 20.0
    spectral_library_weight: float = 0.12
    natural_product_weight: float = 0.12
    # The spectral-library bonus counts only for a molecule whose best library match is at least this.
    library_gate: float = 0.78
    # When the fragment check moved another structure first, the leader it replaced goes second.
    pin_old_leader: bool = True
    # Outside candidates may fill a place the dedup freed.
    outsider_fill: bool = True
    # One structure a scorer's key: a later structure of a key already listed gives its place up.
    dedup: bool = True
    # The refill table's structures are taken within this share of the molecule's neutral mass: 15 ppm.
    refill_window_share: float = 15e-6
    # A refill structure's documentation, times this, is taken off its mass error before the refills are ordered.
    refill_documentation_step: float = 1e-7
    # A molecule's neutral mass must be above this for the refill table to be read.
    smallest_refill_mass: float = 50.0


class MassLeaderConfig(FrozenModel):
    """The mass rule for the first place (their `MASS_LEAD_OFF`, `MASS_LIB_TAU`). The centre and the free band are
    the mass prior's.

    Example: a leader whose error is +5.0 ppm lies 6.5 from the centre, past 5.0; the candidate at place 2 with an
    error of -0.5 ppm lies 1.0 from it, inside the free band of 3.0, and takes the first place."""

    # A leader further than this from the centre may lose the first place.
    leader_off_ppm: float = 5.0
    # A molecule whose best library match is at least this keeps its leader.
    library_shield: float = 0.90
    # The places after the first that may take it: 2 is places 2 and 3.
    contenders: int = 2


# --- the network passes and the two-mode rule ------------------------------------------------------------------


class ConsensusSpectrum(FrozenModel):
    """One spectrum made of all of a molecule's spectra of one adduct, as the network passes compare them: m/z
    rounded to bins, the strongest bins kept, amplitudes of unit length.

    Example: two spectra with peaks at 153.0182 (1.0) and 153.0187 (0.4) give one bin at 153.02 of intensity 1.0,
    whose amplitude is its square root over the length of all the kept bins' square roots."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # The bins' m/z, ascending, each a multiple of the bin width.
    mzs: np.ndarray
    amplitudes: np.ndarray
    # The median precursor m/z of the spectra it was made of.
    precursor_mz: float


class ConsensusSpectrumConfig(FrozenModel):
    """How a consensus spectrum is made."""

    # Peaks from this many Da under the precursor upwards are dropped.
    precursor_margin: float = 1.5
    # An m/z is rounded to this many decimals: bins of 0.01.
    bin_decimals: int = 2
    # The strongest bins kept.
    kept_bins: int = 120


class PeakMatchConfig(FrozenModel):
    """The network passes' similarity of two consensus spectra (a modified cosine)."""

    # Two peaks pair when their m/z, as they are or shifted by the precursors' difference, differ by at most this.
    tolerance: float = 0.0101
    # Two spectra whose precursors differ by more than this are not compared: their similarity is 0.
    largest_shift: float = 200.0


class MoleculeNetworkConfig(FrozenModel):
    """The network pass over every adduct (their `N1C_LAM`, `N1C_TAU`, `N1C_LIB_SHIELD`).

    Example: two test molecules whose `[M+H]+` consensus spectra reach 0.72 with 9 paired peaks are linked. A
    candidate of the first then gains `0.72^4 x (1 + the second's library match)` times its likeness to the second
    molecule's first five structures."""

    # The network score's weight beside the place's.
    network_weight: float = 0.35
    # A link needs at least this similarity with at least this many paired peaks.
    link_similarity: float = 0.60
    link_pairs: int = 6
    # A molecule whose best library match is at least this keeps its leader; None shields nobody.
    library_shield: float | None = 0.90
    # A linked molecule lends this many of its first structures, and a link counts by its similarity to this power.
    lent_structures: int = 5
    similarity_power: int = 4
    # The mass guard after a pass that may change the leader: the mass rule's own two constants.
    leader_off_ppm: float = 5.0
    contenders: int = 2


class AnchorNetworkConfig(FrozenModel):
    """The network pass with training anchors (their `N1C_DL1_LAM`, `N1C_DL1_LIB_K`, `_DL1_EDITS`).

    Example: a test molecule's `[M+H]+` spectrum reaches 0.81 with a training structure's consensus spectrum whose
    precursor is 162.053 heavier, one of the edit masses (a hexose). The anchor counts `0.81^4 x 1.0`; at a
    precursor difference that is no edit mass it would count half."""

    network_weight: float = 0.35
    link_similarity: float = 0.60
    link_pairs: int = 6
    lent_structures: int = 5
    similarity_power: int = 4
    # The adducts whose spectra are compared, in the order a tie between them falls.
    adducts: tuple[str, ...] = ("[M+H]+", "[M-H]-")
    # A training structure's consensus spectrum is made of the first this many of its rows of an adduct.
    anchor_rows: int = 8
    # The most anchors compared peak by peak a spectrum, the largest bounds first, and the anchors a molecule keeps.
    compared_anchors: int = 100
    kept_anchors: int = 5
    # A test spectrum's peak meets an anchor's in the bound when their bins differ by at most this many: the first
    # for a fragment, the second for a neutral loss.
    fragment_bin_reach: int = 1
    loss_bin_reach: int = 2
    # Spectra compared at a time in the bound.
    bound_block: int = 64
    # A link whose precursors differ by 0 or by one of these masses counts in full, any other by `off_edit_weight`.
    edit_masses: tuple[float, ...] = (
        2.01565,
        14.01565,
        15.0109,
        15.99491,
        18.01056,
        28.0313,
        30.01056,
        31.98983,
        33.96103,
        42.01056,
        43.98983,
        68.0626,
        79.95681,
        86.00039,
        104.02621,
        132.04226,
        146.03678,
        146.05791,
        152.01096,
        162.03169,
        162.05282,
        176.03209,
        176.04734,
    )
    off_edit_weight: float = 0.5
    # A precursor difference is an edit mass within the larger of these: Da, and this share of the larger precursor.
    edit_tolerance_da: float = 0.01
    edit_tolerance_share: float = 10e-6
    # A list whose network scores span no more than this keeps its order.
    smallest_score_range: float = 1e-12


class AnchorSpectra(FrozenModel):
    """The training anchors of one adduct: a consensus spectrum a training structure, as flat arrays.

    Anchor `j` has the bins `bins[starts[j] : starts[j + 1]]` (an m/z times 100, ascending) with their amplitudes,
    the precursor `precursor_mzs[j]` and the structure key `keys[j]`. The anchors follow each other in the order
    the training file first names each (structure, adduct)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    starts: np.ndarray
    bins: np.ndarray
    amplitudes: np.ndarray
    precursor_mzs: np.ndarray
    keys: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.keys)

    def spectrum(self, anchor: int) -> ConsensusSpectrum:
        peaks = slice(int(self.starts[anchor]), int(self.starts[anchor + 1]))
        return ConsensusSpectrum(
            mzs=self.bins[peaks] / 100.0,
            amplitudes=self.amplitudes[peaks],
            precursor_mz=float(self.precursor_mzs[anchor]),
        )


class AnchorLibrary(FrozenModel):
    """The training anchors of the second network pass: their consensus spectra by adduct, and each anchor
    structure's SMILES by its key."""

    spectra: dict[str, AnchorSpectra]
    structures: dict[str, str]


class TwoModeMassConfig(FrozenModel):
    """The two-mode mass rule (their `DUAL_MODE_MAX_PPM`, and the constants of its cell).

    Example: a molecule with `[M+H]+` at m/z 303.0499 and `[M-H]-` at 301.0354 reads the neutral masses 302.0431
    and 302.0431 (each scaled by 1.0000015); they agree within 25 ppm, so their mean is the molecule's mass, and a
    candidate of places 2 to 25 further than 3 ppm from it goes behind those within."""

    largest_error_ppm: float = 3.0
    # The two modes' neutral masses must agree within this for the rule to act.
    largest_spread_ppm: float = 25.0
    # The mass of a proton as their cell writes it.
    proton_mass: float = 1.007276466812
    # Each mode's neutral mass is multiplied by this: 1 - (-1.5 ppm), the mass prior's centre taken out.
    mass_scale: float = 1.0 - (-1.5) * 1e-6
    positive_adduct: str = "[M+H]+"
    negative_adduct: str = "[M-H]-"
    # The rule acts on a list of more than this many structures.
    smallest_list: int = 2


# --- the external libraries ------------------------------------------------------------------------------------


class ExternalLibraryConfig(FrozenModel):
    """The external libraries' rule (their `EXTLIB_TAU`, `EXTLIB_TIER2_TAU`, `EXTLIB_LIB_TAU`, `EXTLIB_K`,
    `EXTLIB_MAX_PPM`, `EXTLIB_NIST_CLEAN`).

    Example: a test spectrum of precursor 303.0499 is compared with every reference of its mode whose precursor
    lies within `303.0499 x 10 ppm + 0.002` = 0.005 Da. Its best reference with 4 paired peaks or more reaches 0.84:
    that reference's structure goes first, unless its exact mass is over 15 ppm from the spectrum's neutral mass."""

    # A match of at least this puts the reference's structure first.
    first_place_similarity: float = 0.80
    # A match of at least this, and under the first, puts it second; None switches the second place off.
    second_place_similarity: float | None = 0.72
    # A molecule whose best library match in the pinned pipeline is at least this is left as it is.
    library_shield: float = 0.90
    # A match needs at least this many paired peaks.
    paired_peaks: int = 4
    # The matched structure's exact mass must lie within this of the matching spectrum's neutral mass.
    largest_error_ppm: float = 15.0
    # A reference is compared when its precursor lies within this share of the spectrum's precursor plus this many Da.
    precursor_window_share: float = 10e-6
    precursor_window_da: float = 0.002
    # Two peaks pair when their m/z differ by at most this.
    peak_tolerance: float = 0.015
    # A test spectrum's peaks above its precursor plus this are left out.
    precursor_margin: float = 0.5
    # A reference needs at least this many peaks.
    smallest_reference: int = 3
    # A row whose source library's name holds this, in any case, is dropped (the host forbids NIST's data).
    forbidden_source: str | None = "NIST"
    # The shift of a proton as their cell writes it: MassBank's precursor is its exact mass plus or minus this, and
    # a test spectrum of an adduct outside their table reads its neutral mass with it.
    proton_shift: float = 1.007276


class MiddleLayersConfig(FrozenModel):
    """The configs of the layers from the bonuses to the external libraries and of the three parts they share, each
    with their run's constants by default (`src.public_stack.middle_layers`)."""

    mass_prior: MassPriorConfig = MassPriorConfig()
    place_bonus: PlaceBonusConfig = PlaceBonusConfig()
    mass_leader: MassLeaderConfig = MassLeaderConfig()
    consensus_spectrum: ConsensusSpectrumConfig = ConsensusSpectrumConfig()
    peak_match: PeakMatchConfig = PeakMatchConfig()
    molecule_network: MoleculeNetworkConfig = MoleculeNetworkConfig()
    anchor_network: AnchorNetworkConfig = AnchorNetworkConfig()
    two_mode_mass: TwoModeMassConfig = TwoModeMassConfig()
    external_library: ExternalLibraryConfig = ExternalLibraryConfig()


# --- the second pass of the main engine and the fragment re-ranker ---------------------------------------------


class FragmentQuerySpectrum(FrozenModel):
    """One test spectrum as the fragment re-ranker reads it: peaks, adduct, its mode as +1 or -1, precursor.

    Example: an `[M+H]+` spectrum of 21 peaks, mode 1, precursor 375.0702."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mzs: np.ndarray
    intensities: np.ndarray
    adduct: str
    mode: int
    precursor_mz: float


class MergedFragmentPeaks(FrozenModel):
    """A molecule's spectra merged into one table of fragment peaks, as the fragment re-ranker reads them: the
    strongest 48, each with its m/z, its height (the strongest 1) and whether it was seen in negative mode, and the
    charge carriers each mode's adducts allow, by mode (1, -1).

    Example: two `[M+H]+` spectra give their peaks merged within 0.005 and the carriers `{1: (1.007276...,), -1:
    ()}`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mzs: np.ndarray
    heights: np.ndarray
    negative: np.ndarray
    carriers: dict[int, tuple[float, ...]]


class FragmentListScores(FrozenModel):
    """The fragment re-ranker's scores of one molecule's ranking: a score a structure (nan: none), with how many
    merged peaks the molecule has and how many structures raised while they were read.

    Example: 25 scores, 31 peaks, no error."""

    scores: tuple[float, ...] = ()
    peaks: int = 0
    feature_errors: int = 0


class FragmentRerankConfig(FrozenModel):
    """The fragment re-ranker's layer (`FR325_W`, `_F3_KEEP`, `_F3_MIN_PEAKS`, `FR325_BUDGET_S`,
    `FR325_SESSION_S`): a structure from the third place on is ordered by `-place + weight x z`, z its score
    standardised over the ranking.

    Example: weight 3: a structure at place 7 whose score is 1.5 deviations over the mean has the key -7 + 4.5 =
    -2.5 and passes the structures of places 3 to 5 (keys -3 to -5) that score at the mean."""

    weight: float = 3.0
    locked_places: int = 2
    least_peaks: int = 3
    most_structures: int = RANKING_DEPTH


    seconds: float = 2400.0
    session_seconds: float = 8.2 * 3600
    session_floor: float = 300.0


class GeneratedStructure(FrozenModel):
    """One structure the main engine generated from an analog and admitted as a candidate.

    Example: `("OSZHETGCWPXLBD", "Cc1ccc(C(=O)O)c(CNCC2(c3ccc(Br)cc3)CC2)n1", 116841)`: made from the training
    structure of row 116,841 of their library."""

    # The engine's key of the structure (`TautomerKeyer`'s).
    key: str
    smiles: str
    # The row of the analog it was made from in their table of training structures (their `sid`).
    parent: int


class GenerationRecord(FrozenModel):
    """What the second pass kept of one molecule's generation step (their `p6`, `p5`, `n_tr`, `gen`, `called`).

    Example: of 40 analogs 11 can be turned into the molecule's mass; the first pass would have taken the six most
    similar as parents (`first_parents`), the second pass takes the six most similar of the 11
    (`reordered_parents`), and 39 of their products were admitted (`generated`)."""

    # Whether the engine reached its generation step and the step returned: it is skipped for a molecule without
    # an analog, and a step that raised leaves every field empty.
    called: bool = False
    # The parents the engine takes of the analogs as it ranks them: the first six with a similarity of 0.3 or more.
    first_parents: tuple[int, ...] = ()
    # The parents it took in this pass: the first six after the reorder.
    reordered_parents: tuple[int, ...] = ()
    # How many of the analogs with a similarity of 0.3 or more can be turned into the molecule's mass in one or
    # two of the engine's moves; None when the step was not reached.
    transformable: int | None = None
    # Every structure the step admitted, in the order it made them.
    generated: tuple[GeneratedStructure, ...] = ()

    def new_keys(self) -> frozenset[str]:
        """The keys of the structures made from a parent the first pass would not have used.

        Example: `first_parents` (1, 2) and structures made from the parents 2 and 7: only the second one's key."""
        first = set(self.first_parents)
        return frozenset(structure.key for structure in self.generated if structure.parent not in first)


class SecondPassRow(FrozenModel):
    """One structure of a molecule's main list in the second pass (a row of `base` in their `p5tail_e1.json`)."""

    smiles: str
    key: str
    # Whether the documentation re-rank marked it as generated: its formula ends in `|gen`. A generated structure
    # of a list of one, which the re-rank leaves alone, is not marked.
    generated: bool
    # Whether its key is one of `GenerationRecord.new_keys`: the first pass never made this structure.
    new: bool


class SecondPassMolecule(FrozenModel):
    """The second pass's reading of one molecule: its main list of at most 60 after the documentation re-rank, and
    its generation step."""

    rows: tuple[SecondPassRow, ...] = ()
    generation: GenerationRecord = GenerationRecord()

    def parents_changed(self) -> bool:
        """Whether the reorder gave the generation step other parents, or the same in another order."""
        return self.generation.first_parents[:6] != self.generation.reordered_parents[:6]


class GeneratorSettings(FrozenModel):
    """The settings of the engine's generation step that the second pass reads and must leave as they are (their
    `cfg`). The defaults are their run's."""

    generate: bool = True
    # Analogs taken as parents, and the most structures a molecule's step admits (`gen_n_analog`, `gen_max_total`).
    parents: int = 6
    most_generated: int = 150
    # The least similarity of a parent (`gen_min_sim`).
    least_similarity: float = 0.3
    # A product's mass may lie this far from the molecule's, in Da and in ppm, the larger of the two
    # (`gen_tol_da`, `ppm_win`).
    tolerance_da: float = 0.004
    window_ppm: float = 10.0


class SecondPassListing(FrozenModel):
    """What the second pass of the main engine hands the layer that merges its rows: their `p5tail_e1.json`.

    Example: on the visible test's 400 molecules their run has 4,242 new rows and other parents for 398."""

    # Every molecule the pass read, by id, in the test file's order.
    molecules: dict[str, SecondPassMolecule] = Field(default_factory=dict)
    # Molecules the engine raised on (`n_err`). Their run goes on: such a molecule has no rows.
    errors: int = 0
    # Whether the pass read the whole test (their scoring rerun) or a commit run's first molecules (`is_rerun`).
    whole_test: bool = True
    # `cuda` or `cpu` (`dev`).
    device: str = ""
    seconds: float = 0.0
    generator: GeneratorSettings = GeneratorSettings()

    def new_rows(self) -> int:
        return sum(row.new for molecule in self.molecules.values() for row in molecule.rows)

    def parents_changed(self) -> int:
        return sum(molecule.parents_changed() for molecule in self.molecules.values())


class AnalogReorder(FrozenModel):
    """What the second pass's reorder of one molecule's analogs gives its generation step to record.

    Example: of the analogs 1 to 9 by falling similarity, 1 to 8 reach 0.3 and 3, 7 and 8 can be turned into the
    molecule's mass: the first pass takes the parents 1 to 6, the second 3, 7, 8, 1, 2 and 4."""

    first_parents: tuple[int, ...] = ()
    reordered_parents: tuple[int, ...] = ()
    # How many of the analogs that reach the least similarity can be turned into the molecule's mass.
    transformable: int = 0


class SecondPassTailConfig(FrozenModel):
    """The constants of the P5 tail (their configuration cell's `P5_TAIL_*` and the layer's own `_P5_*`). The
    defaults are their run's."""


    # against (`P5_TAIL_SESSION_S`, 8 hours): the layer may spend the smaller of the budget and what is left of it.
    budget_seconds: float = 5400.0
    session_seconds: float = 8.0 * 3600
    # With less allowed than this the layer does not start (`allow < 600`).
    least_allowed: float = 600.0
    # Seconds kept back from the rerun for the merge: 900 in a scoring rerun (`_P5_MERGE_S`); in a commit run the
    # smaller of 120 and a quarter of what is allowed.
    merge_reserve: float = 900.0
    commit_merge_reserve: float = 120.0
    commit_merge_share: float = 0.25
    # The rerun is not started with less than this left of its own time.
    least_rerun: float = 120.0
    # The places the merge never moves, and the ranking's depth (`_P5_CAP`).
    locked_places: int = 2
    depth: int = 25
    # What the rerun must have run with: as many parents a molecule, and as many generated structures at most.
    parents: int = 6
    most_generated: int = 150


# --- the adduct-pattern prior and one structure a molecule -----------------------------------------------------


class SessionBudget(FrozenModel):

    seconds: float
    session_seconds: float
    floor_seconds: float
    reserve_seconds: float

    def layer_budget(self) -> LayerBudget:
        return LayerBudget(seconds=self.seconds, session_seconds=self.session_seconds - self.floor_seconds)

    def seconds_allowed(self, session_age: float) -> float:
        return min(self.seconds, self.session_seconds - session_age - self.reserve_seconds)


class ScorerReadiness(FrozenModel):
    """What a scorer says once a layer has made it ready: whether its own gate lets the layer act, and the numbers
    of its fit for the layer's report.

    Example: the likeness model fitted with a hold-out AUC of 0.9999 and a median of 1.0 on the 250 examples is
    trusted; one with a median of 0.4 is not, and the layer leaves every ranking as it was."""

    trusted: bool = True
    counts: dict[str, float] = Field(default_factory=dict)


class BoostedTreesConfig(FrozenModel):
    """A LightGBM classifier's settings, as their three run-time fits pass them to scikit-learn's wrapper."""

    trees: int = 300
    learning_rate: float = 0.05
    leaves: int = 63
    leaf_rows: int = 40
    # The share of rows drawn anew for every tree, and of columns for every tree.
    row_share: float = 0.8
    column_share: float = 0.5
    seed: int = 0
    threads: int = 4


# The adducts a training molecule or a test molecule must show one of to count, and the four whose presence is the
# pattern: their `_AP_TA` and `_AP_OBS`.
PATTERN_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-")
OBSERVED_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+")
SYNTHETIC_LIBRARY = "enveda-180"
EXAMPLES_LIBRARY = "enveda-np-examples"


class AdductPatternModelConfig(FrozenModel):
    """How the adduct-pattern models are fitted at run time (their `ap_train`).

    Example: of the 182,941 `enveda-180` structures, the 60,000 first of a seeded shuffle of the sorted keys of
    those seen with one of seven adducts; four labels a structure, one model a label."""

    library: str = SYNTHETIC_LIBRARY
    adducts: tuple[str, ...] = PATTERN_ADDUCTS
    observed_adducts: tuple[str, ...] = OBSERVED_ADDUCTS
    # Structures drawn (their `APRIOR_N_TRAIN`).
    structures: int = 60000
    trees: BoostedTreesConfig = BoostedTreesConfig()
    # A probability is kept this far from 0 and from 1 before its logarithm is taken.
    probability_clip: float = 1e-3


class AdductPatternConfig(FrozenModel):
    """The adduct-pattern prior's rule (their stage 8a).

    Example: a candidate at place 3 whose pattern log-likelihood is -0.4 scores -1.5 ln 3 + 0.5 x (-0.4) = -1.85;
    one at place 4 with -0.1 scores -2.13 and stays behind it."""

    enabled: bool = True
    # A molecule seen with none of these keeps its ranking.
    adducts: tuple[str, ...] = PATTERN_ADDUCTS
    # The weights of the logarithm of the place and of the log-likelihood (their `APRIOR_GAMMA`, `APRIOR_LAM`).
    place_weight: float = 1.5
    likelihood_weight: float = 0.5
    # The first place never moves (their `APRIOR_KEEP1`). With it off, the shield below keeps some.
    keep_first_place: bool = True
    # With the first place free: a molecule whose leader the external libraries changed, or whose best library
    # match is this or more, keeps its first place (their `APRIOR_PROTECT`, `APRIOR_PROTECT_LIB`).
    shield: bool = True
    shield_library_match: float = 0.90
    clocks: SessionBudget = SessionBudget(
        seconds=1500.0, session_seconds=8.65 * 3600, floor_seconds=450.0, reserve_seconds=240.0
    )


class LeaderSpectrumConfig(FrozenModel):
    """How a spectrum becomes the vector that one structure a molecule compares (their `_uniq_vec`, `_uniq_cos`).

    Example: a peak at m/z 153.0182 goes to bin 15302 (`rint(153.0182 x 100)`), and meets a reference peak in bins
    15301 to 15303."""

    bins_per_dalton: int = 100
    # Peaks from this far under the precursor's m/z upwards are dropped.
    precursor_margin: float = 1.5
    # A spectrum with fewer peaks left has no vector.
    fewest_peaks: int = 3
    # The strongest bins kept.
    bins_kept: int = 120
    # Two peaks meet when their bins are at most this far apart.
    neighbour_bins: int = 1


class OneStructureConfig(FrozenModel):
    """One structure a molecule (their stage 8b, "UNIQ 1.1").

    Example: a structure leads the molecules m_a (best reference match 0.95) and m_b (0.70). 0.95 is at least
    `own_match` and leads 0.70 by at least `own_lead`, so m_a keeps the structure and m_b's places 1 and 2 change
    places."""

    enabled: bool = True

    # (their `UNIQ_TAU_OWN`, `UNIQ_DELTA`).
    own_match: float = 0.60
    own_lead: float = 0.05


    sink: bool = True
    sink_match: float = 0.85
    sink_lead: float = 0.10
    # A match counts with this many paired peaks; a structure's first this many references an adduct are read.
    matched_peaks: int = 4
    references: int = 48
    rounds: int = 3
    # The fingerprint networks decide a group the references cannot (their `UNIQ_FP`): a claimant yields when the

    fingerprint: bool = True
    fingerprint_lead: float = 0.0
    fingerprint_places: int = 3
    # The networks get the smaller of this and what the layer has left less `fingerprint_reserve_seconds`, and
    # never under `fingerprint_floor_seconds`.
    fingerprint_seconds: float = 1200.0
    fingerprint_reserve_seconds: float = 60.0
    fingerprint_floor_seconds: float = 60.0
    spectrum: LeaderSpectrumConfig = LeaderSpectrumConfig()
    clocks: SessionBudget = SessionBudget(
        seconds=1800.0, session_seconds=8.75 * 3600, floor_seconds=300.0, reserve_seconds=180.0
    )


class TrainingRows(FrozenModel):
    """The training file's rows as the late layers read them, one entry a spectrum, in file order: its library
    (`ingest_lib`), its structure's key as the file writes it (`inchikey14`), its SMILES (`normalized_smiles`) and
    its adduct. None where the file has no value."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    libraries: np.ndarray
    keys: np.ndarray
    smiles: np.ndarray
    adducts: np.ndarray


# --- the likeness, the family prior and the synthetic library's demotion ---------------------------------------


class LikenessModelConfig(FrozenModel):
    """How the likeness model is fitted at run time (their `npx_train`).

    Example: 27,000 table natural products against 27,000 `enveda-180` structures no table lists, shuffled; the
    first 4,000 are held out and the model is fitted on the other 50,000."""

    synthetic_library: str = SYNTHETIC_LIBRARY
    examples_library: str = EXAMPLES_LIBRARY
    # Structures drawn a class: their `NPX_N_TRAIN` and the 2,000 they add to it.
    structures_a_class: int = 25000
    extra_structures_a_class: int = 2000
    # Held out: the first rows of the shuffle, at most this many and at most one row in `holdout_divisor`.
    holdout_rows: int = 4000
    holdout_divisor: int = 5
    # A leaf holds at least `trees.leaf_rows` rows, and no more than one fitted row in `leaf_divisor`.
    leaf_divisor: int = 8
    # `trees.seed` also seeds the two draws and the shuffle.
    trees: BoostedTreesConfig = BoostedTreesConfig()
    # The gate: the hold-out AUC, the examples scored and their median probability.
    gate_auc: float = 0.9
    gate_examples: int = 50
    gate_examples_median: float = 0.6
    # A pool structure of this source or above is a natural product (their `src >= 2`).
    pool_natural_source: int = 2


class LikenessConfig(FrozenModel):
    """The natural-product likeness rule (their stage 8c, "NPX").

    Example: a candidate at place 3 with a probability of 0.9 scores -1.5 ln 3 + 0.35 x ln(0.9 / 0.1) = -0.88 and
    passes the candidate at place 2 with a probability of 0.5, which scores -1.04."""

    enabled: bool = True
    # The weights of the logarithm of the place and of the clipped logit (their `NPX_GAMMA`, `NPX_LAM`, `NPX_CLIP`).
    place_weight: float = 1.5
    likeness_weight: float = 0.35
    logit_clip: float = 4.0
    # A probability is kept this far from 0 and from 1 before its logit is taken.
    probability_floor: float = 1e-6
    # The first place's rule (their `NPX_RANK1`): a leader under `leader_most` that no table lists yields to the
    # first table natural product above `challenger_least` among the first `challenger_depth` places.
    first_place_rule: bool = True
    leader_most: float = 0.02
    challenger_least: float = 0.60
    challenger_depth: int = 5
    # The fit may take this share of the layer's seconds.
    fit_share: float = 0.7
    clocks: SessionBudget = SessionBudget(
        seconds=1200.0, session_seconds=8.72 * 3600, floor_seconds=450.0, reserve_seconds=240.0
    )


class FamilyModelConfig(FrozenModel):
    """How the family prior is fitted at run time (their `npf_train`).

    Example: 63 of the 204 examples with a family are shikimates and phenylpropanoids, 19.2% of the table: the
    family's ratio is ((63 + 20 x 0.192) / (204 + 20)) / 0.192 = 1.55, ln 0.44."""

    examples_library: str = EXAMPLES_LIBRARY
    # A family under this share of the table is dropped.
    family_floor: float = 0.005
    # Table structures added to the examples in a family's ratio, shared out by the table's mix (their
    # `_NPF_SMOOTH`).
    smoothing: float = 20.0
    # Table structures drawn for the model (their `_NPF_N`).
    structures: int = 30000
    holdout_rows: int = 3000
    holdout_divisor: int = 5
    trees: BoostedTreesConfig = BoostedTreesConfig(trees=200, learning_rate=0.08, leaf_rows=30)
    # A family score is the logarithm of a sum of probability times ratio, the sum at least `score_floor`, kept
    # inside plus and minus `score_clip` (their `_NPF_CLIP`).
    score_clip: float = 2.0
    score_floor: float = 1e-9
    # The gate: examples with a family, the hold-out accuracy, and the largest |ln ratio| as their log rounds it.
    gate_examples: int = 100
    gate_accuracy: float = 0.6
    gate_log_ratio: float = 0.25
    log_ratio_digits: int = 3


class FamilyPriorConfig(FrozenModel):
    """The family prior's rule (their section 12.1, "NPF").

    Example: an alkaloid at place 4 (family score 0.666) scores -1.5 ln 4 + 0.35 x 0.666 = -1.85; a terpenoid at
    place 3 (-0.612) scores -1.86 and falls behind it."""

    enabled: bool = True
    place_weight: float = 1.5
    family_weight: float = 0.35
    # A ranking shorter than this is left alone.
    fewest_candidates: int = 3
    fit_share: float = 0.7
    clocks: SessionBudget = SessionBudget(
        seconds=1200.0, session_seconds=8.7 * 3600, floor_seconds=600.0, reserve_seconds=400.0
    )


class SyntheticLibraryConfig(FrozenModel):
    """The synthetic library's demotion (their stage 8d, "E180X").

    Example: a ranking (A, x, B, y), A an `enveda-180` structure no natural-product table lists and B a structure
    of another library that none lists, becomes (x, y, B, A)."""

    enabled: bool = True
    synthetic_library: str = SYNTHETIC_LIBRARY
    examples_library: str = EXAMPLES_LIBRARY
    # Whether the other libraries' structures are demoted too, below the first place (their `E180X_TIER_B`).
    second_tier: bool = True
    pool_natural_source: int = 2
    clocks: SessionBudget = SessionBudget(
        seconds=900.0, session_seconds=8.80 * 3600, floor_seconds=180.0, reserve_seconds=90.0
    )


class SyntheticLibraryTiers(FrozenModel):
    """The structure keys the demotion sinks.

    Example on the competition's training file: 182,895 keys of the first tier, 66,525 of the second."""

    # `enveda-180` structures no natural-product table lists: last at every place.
    first: frozenset[str]
    # The other libraries' structures that `enveda-180` lacks and no table lists: last but for the first tier, and
    # never from the first place.
    second: frozenset[str]
    counts: dict[str, float] = Field(default_factory=dict)


# --- the virtual tier ------------------------------------------------------------------------------------------


class TierConfig(FrozenModel):
    """The constants of a molecule's list from the virtual tier, each with their name for it."""

    # The window over the tier's masses: a row of mass m is in it when
    # error_low_ppm <= (M - m) / m x 1e6 <= error_high_ppm, M the molecule's neutral mass. The precursor's error as
    # their author measured it on the organizer's instrument. `ERR_LO`, `ERR_HI`.
    error_low_ppm: float = -3.0
    error_high_ppm: float = 4.6
    # The structures listed. `K`.
    listed: int = Field(default=50, ge=1)
    # The learned prior's weight in a row's score. `W_LP`. With 0 the prior's file is not opened.
    prior_weight: float = 0.25
    # The fitted rows a window needs for its fits to be standardised by their own mean and spread; with fewer the
    # mean is 0 and the spread 1.
    standardised_from: int = 5
    # The molecule's logits are 1.5 x 0.5 x (single + merged), from its first 16 spectra, as the channel's.
    logit_scale: float = 1.5
    spectra_read: int = Field(default=16, ge=1)
    # The main pool's window for the pool's fits, as a share of the mass. Their literal `10e-6`.
    pool_window: float = 10e-6
    # The listed structures the scorers reorder, and each scorer's weight, in the scorers' order. `NEURAL_K`,
    # `NEURAL`.
    neural_places: int = Field(default=40, ge=1)
    neural_weights: tuple[float, ...] = (0.125, 0.375, 0.15)
    # A structure a scorer could not score stands this many deviations under the mean.
    unscored_standing: float = -5.0
    # The seconds without a finished molecule after which the workers are stopped. `STALL_S`.
    stall_seconds: float = 900.0


class VirtualTierStore(FrozenModel):
    """The virtual tier as memory-mapped arrays, its rows by increasing mass. Row i's SMILES is
    `text[offsets[i] : offsets[i + 1]]`, ASCII.

    Example: their tier has 47,702,392 rows from 18.01 to 1,275.81 Da and 3.2 GB of SMILES text; row 0 is water,
    with the learned prior 10.19."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    masses: np.ndarray
    offsets: np.ndarray
    text: np.ndarray
    # 1 when PubChem holds the row's structure too; None when the tier ships no such array, and every row then
    # counts as PubChem's.
    in_pubchem: np.ndarray | None
    # The learned prior: the log-odds that the row is a real structure, float16, a value a row. None for a tier
    # read without it: every row's prior is then 0.
    learned_prior: np.ndarray | None


class TierWindowRows(FrozenModel):
    """The tier's rows of one mass window, in the tier's order: the order equal scores fall back on.

    Example: a window of three rows has three SMILES, three learned priors and three PubChem flags."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    smiles: tuple[str, ...]
    # The stored half-precision log-odds read as doubles.
    learned_prior: np.ndarray
    in_pubchem: np.ndarray


class TierCandidate(FrozenModel):
    """One listed structure of the virtual tier with what the tier's rule reads of it. Their field's name in
    `vt_lists.json` follows each of ours.

    Example: a row with the fit -34.1 in a window of mean -1,015.5 and spread 340.8 stands 2.88 deviations above the
    mean; with the learned prior -1.02 its prior term is -0.255 and its score 2.62."""

    smiles: str
    # The engine's key: the canonical tautomer's connectivity block, stereochemistry kept. `keys`.
    key: str
    # The sum of the molecule's logits over the structure's set bits, not standardised. `fz`.
    fit: float
    # The learned prior times its weight of 0.25. `prior`.
    prior: float
    # The fit standardised over the window's fitted rows, plus the prior term: what the guard compares. `s`.
    score: float
    # 1 when PubChem holds the structure too. `pc`.
    in_pubchem: int = 0


class TierList(FrozenModel):
    """The virtual tier's list for one molecule, with what its rule reads of the molecule's ranking: a record of
    their `vt_lists.json`. Their field's name follows each of ours."""

    molecule_id: str
    # The listed structures, at most 50, none whose key the main pool holds: by falling score as the list is made,
    # then the first 40 in the neural order once the scorers have read them. `smiles`, `keys`, `fz`, `prior`, `s`,
    # `pc`.
    candidates: tuple[TierCandidate, ...] = ()
    # The score the neural order sorted the first places by, a value a reordered place: each structure's own score
    # plus the scorers' weighted standings. None when the scorers did not reorder the list. `sn`.
    neural_scores: tuple[float, ...] | None = None
    # The rows of the mass window. `n_window`.
    window_rows: int = 0
    # The mean and the spread of the window's fits; 0 and 1 with fewer than five fitted rows, 0 and 0 for an empty
    # window. `fz_mean`, `fz_sd`.
    fit_mean: float = 0.0
    fit_spread: float = 0.0
    # The distinct keys of the walk that the main pool holds, each passed over. `n_in_pool`.
    pool_keys_passed: int = 0
    # The engine's key and the fit of each structure of the molecule's ranking as the layer was given it, with the
    # same logits; None for a structure without a key or without a fingerprint. `tower_keys`, `tower_fz`.
    ranking_keys: tuple[str | None, ...] = ()
    ranking_fits: tuple[float | None, ...] = ()
    # The seconds one worker spent on the molecule: the window's fits, the keys, the ranking's fits, and the
    # scorers' bits of the first 40 when the scorers ask for them. `secs`.
    seconds: float = 0.0
    # The largest and the mean fit among the main pool's structures within 10 ppm of the molecule's mass, and how
    # many they are; nan, nan and 0 when the pool has none there. Kept for the record: the rule reads none of the
    # three. `best_pool_fz`, `pool_fz_mean`, `n_pool`.
    best_pool_fit: float = float("nan")
    mean_pool_fit: float = float("nan")
    pool_structures: int = 0
    # The molecule's neutral mass: the median over its spectra. `target`.
    neutral_mass: float


class TierListing(FrozenModel):
    """What one run of the tier's list engine gave: the lists by molecule id, and how the run went.

    Example: 400 molecules, none failed, the budget not reached, 396 lists reordered by the scorers."""

    lists: dict[str, TierList] = Field(default_factory=dict)

    # check C6): the molecules without one keep their ranking.
    budget_bound: bool = False
    # The engine's own counts: molecules with logits, molecules whose list raised, lists the scorers reordered.
    counts: dict[str, float] = Field(default_factory=dict)


class TierRuleConfig(FrozenModel):
    """The constants of the rule that places the tier's structures in a ranking (their `VT_RULE`, mode `score`).

    Example: a ranking (A, B, C) whose structures stand 3.0, 0.5 and 0.1 deviations above the window's mean, and
    new tier structures v1 to v9 with v1's score 2.0: v1 does not reach 3.0 + 1.5, so A stays first; v1 beats
    0.5 + 1.0, so it goes second; then B, then v2 to v8 as a block, then C."""

    # What a tier structure's score must exceed a ranked structure's standing by to go in front of it: at the first
    # place, and at any other. `c1`, `c`.
    first_place_margin: float = 1.5
    margin: float = 1.0
    # The most structures the margin rule inserts. `kmax` (10 in the lineage's v3, 1 here).
    most_inserted: int = 1
    # The first place the margin rule may insert at. `pmin`.
    first_insert_place: int = 1
    # The block: the first `block_size` new tier structures that are not above place `block_from_place` take the
    # places from there on. `fill`.
    block_from_place: int = 3
    block_size: int = 8
    # The ranking's own first places that stay above the block.
    own_places_above_block: int = 2
    # The standing of a ranked structure without a fit: far under every tier structure's score.
    unfitted_standing: float = -50.0


class TierLayerConfig(FrozenModel):
    """The virtual tier's layer: its clocks, which molecules it acts on, and the rule."""

    enabled: bool = True

    # notebook's export: the layer starts only when more than 600 s are left after them.
    clocks: SessionBudget = SessionBudget(
        seconds=6000.0, session_seconds=8.75 * 3600, floor_seconds=1500.0, reserve_seconds=900.0
    )
    # A molecule whose best library match by the pinned pipeline reaches this is acted on.
    strong_library_match: float = 0.825
    # Their scoring rerun: missing inputs of the molecules' choice end the layer, and a molecule whose merge fails
    # keeps its ranking. False is their commit run: without those inputs every molecule with a list is acted on,
    # and a failed merge ends the layer.
    scoring_rerun: bool = True
    rule: TierRuleConfig = TierRuleConfig()


# --- the merge, the fusions and the fill -----------------------------------------------------------------------

# What their pinned pipeline writes for a molecule it has nothing for: ethanol. The fusions leave it out of a list
# before they read it, and the leader-second rule leaves alone a ranking that starts with it.
PLACEHOLDER_STRUCTURE = "CCO"


class MainList(FrozenModel):
    """The main engine's list for one molecule, a value a structure, best first (their `BASE[molecule]`)."""

    molecule_id: str
    smiles: tuple[str, ...] = ()
    # The engine's key of each: the canonical tautomer's connectivity block, stereochemistry kept.
    keys: tuple[str, ...] = ()
    # The ranker's score of each; after the documentation re-rank, the number the re-rank ordered it by.
    scores: tuple[float, ...] = ()
    # The molecular formula of each as the engine writes it.
    formulas: tuple[str, ...] = ()
    # The pool's row each came from; negative for a structure the engine generated.
    pool_rows: tuple[int, ...] = ()
    # The best match the engine found in its spectral library (their `lib_max`); 0.0 when it found none or failed.
    library_match: float = 0.0


class MainListRerankConfig(FrozenModel):
    """The documentation re-rank of the main list (their `POOLPOP_MU`): a pool structure's number is the
    standardised ranker score plus this weight times its documentation."""

    documentation_weight: float = 0.15


class SecondList(FrozenModel):
    """The second engine's list for one molecule as the fusions read it (their `ENG[molecule]`).

    Example: 40 structures, each with the engine's key; a structure InChI cannot write has the empty key, which
    the first fusion gives no vote."""

    smiles: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()


class ChannelMergeConfig(FrozenModel):
    """Every constant of the gated merge, with their name for it.

    Example: a molecule whose best library match is 0.42, whose channel's best fit leads the pool's best by 37:
    under 600, so the channel takes the places 4, 8, 12, 16 and 20; its leader's own lead is under 150 and its
    score 3.2 is under 6, so the leader is not promoted."""

    # A main list whose best library match is this or more is left as it is. `LIB_TAU`.
    library_shield: float = 0.9
    # The channel's lead over the pool past which it takes the dense places. `REL_TH`.
    dense_lead: float = 600.0
    # `SLOTS_AGG`, `SLOTS_GENTLE`.
    dense_places: tuple[int, ...] = (2, 4, 6, 8, 10)
    sparse_places: tuple[int, ...] = (4, 8, 12, 16, 20)
    # The channel's leader goes first when its score is over `promotion_score` and its prior at least
    # `promotion_prior` (`S_TAU`, `POP_TAU`), or when its own fit leads the pool's best by more than
    # `promotion_lead`.
    promotion_score: float = 6.0
    promotion_prior: float = 5.0
    promotion_lead: float = 150.0
    # The lead read for a molecule whose mass the pool has no structure of.
    lead_without_pool: float = 1e9
    depth: int = RANKING_DEPTH


class MergeGate(StrEnum):
    """Which way the merge took for a molecule; in brackets the name of their count."""

    # No channel list, or an empty one: the main list (`no_pc`).
    NO_CHANNEL = "no channel list"
    # The best library match is at the shield or over it: the main list (`untouched`).
    SHIELDED = "shielded"
    # The channel at the sparse places (`gentle`), or at the dense ones (`aggressive`).
    SPARSE = "sparse places"
    DENSE = "dense places"


class MergeDecision(FrozenModel):
    """What the merge decided for one molecule: a row of their `pubchem_promotion_audit.csv`, with the gate."""

    molecule_id: str
    gate: MergeGate
    promoted: bool = False
    # The channel's lead: its best fit outside the pool less the pool's best fit. `channel_rel`.
    channel_lead: float | None = None
    # The leader's own score, prior and lead. `candidate_S`, `candidate_pop`, `candidate_rel`.
    leader_score: float | None = None
    leader_prior: float | None = None
    leader_lead: float | None = None


class PlaceFusionConfig(FrozenModel):
    """The fusion by place of the merged list and the second list: a structure scores `1 / (offset + place)` in
    the merged list plus `second_weight / (offset + place)` in the second, and the best `kept` are fused.

    Example: first in the merged list and third in the second: 1/4 + 0.6/6 = 0.35. The second list's leader alone
    scores 0.6/4 = 0.15, between the merged list's third (0.167) and fourth (0.143)."""

    # `ALPHA`, `KRR`, and the window of their third fusion.
    second_weight: float = 0.6
    offset: float = 3.0
    kept: int = 40
    depth: int = RANKING_DEPTH


class ForwardReorderConfig(FrozenModel):
    """How the fused list is ordered again inside its formula groups: the weight of each column, and when a group
    is touched.

    Example: a group of three isomers with GLACIER scores for two of them is ordered again by
    `z(fusion score) + 1.0 x z(GLACIER)`; with a score for one of them it is left as it was."""

    # `ICE_LAM`, `GL_LAM`, and the fragment score's weight where no forward score exists.
    iceberg_weight: float = 1.0
    glacier_weight: float = 1.0
    fragment_weight: float = 0.5
    # A group is ordered again only when one column has a number for this many of its members.
    covered_members: int = 2
    # When two columns add to a group, sums are compared on this grid, so that two sums equal in exact arithmetic
    # stay a tie.
    tie_grid: float = 1e-9


class ForwardBranch(StrEnum):
    """Which columns ordered a molecule's fused list again; in brackets the word of their audit."""

    # Not ranked by the pipeline (`placeholder`), or no second list to fuse with (`no_engine`).
    PLACEHOLDER = "placeholder"
    NO_SECOND_LIST = "no second list"
    # GLACIER's scores, with ICEBERG's beside them for a molecule read through a proxy adduct (`glacier`).
    GLACIER = "glacier"
    # The fragment score, where neither forward model has a number (`frag_gap`).
    FRAGMENT = "fragment score"
    # ICEBERG's scores alone, where GLACIER has none (`ice_fallback`).
    ICEBERG = "iceberg alone"
    # Nothing (`unrescored`).
    NONE = "not ordered again"


class FusedCandidates(FrozenModel):
    """A fusion's list for one molecule: the structures by falling fusion score, the key each is looked up by in
    a forward model's scores, and the score.

    Example: 40 structures; the first scores 1/4 + 0.6/4 = 0.4, the leader of both lists."""

    smiles: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()
    scores: tuple[float, ...] = ()
    # The votes left out because their list had voted for the structure already (the identity fusion only).
    repeated_votes: int = 0


# --- the second engine -----------------------------------------------------------------------------------------

# The two bags' rows in their dataset, and the names their rows file gives its four blocks of features.
BASE_BLOCK = "base"
LIBRARY_BLOCK = "libx"
POLARITY_ANALOG_BLOCK = "anapol"
FRAGMENT_BLOCK = "fragx"


class SecondEngineConfig(FrozenModel):
    """The second engine's constants, each with their name for it.

    Example: a molecule of 374.0636 Da is given every table structure from 374.059859 to 374.067341 Da (10 ppm),
    and the 200 most similar library structures between 174.06 and 574.06 Da as its analogs."""

    # The half-width of the mass window over the candidate table and over the library, in ppm of the molecule's
    # neutral mass, and the wider one the table gets when the first holds no structure. `PPM_WIN`, `PPM_FALLBACK`.
    window_ppm: float = 10.0
    fallback_ppm: float = 30.0
    # A query spectrum keeps its peaks up to this far above its precursor, in Da.
    precursor_margin: float = 2.0
    # The cleaning of a spectrum: the floor as a share of the largest peak, the peaks kept, the power the
    # intensities are raised to, and whether a spectrum of low entropy is damped. `INT_FLOOR`, `MAX_PEAKS`,
    # `INT_POWER`, `ENT_WEIGHT`.
    intensity_floor: float = 0.002
    most_peaks: int = Field(default=256, ge=1)
    intensity_power: float = 1.0
    entropy_weighted: bool = True
    # Two peaks this near are one, in the similarity and in the fragment score, in Da. `MZ_TOL`.
    mz_tolerance: float = 0.01
    # The half-width of the analogs' mass window in Da, and the analogs kept. `ANALOG_WIN`; `N_ANALOG`, which
    # their module sets to 80 and their runner to 200.
    analog_window: float = 200.0
    analogs: int = Field(default=200, ge=1)
    # The candidates walked by falling blend, and the structures listed.
    walked: int = Field(default=80, ge=1)
    listed: int = Field(default=40, ge=1)
    # The weight of the bag that reads the networks' fit in the blend of ranks; the other bag has the rest.
    # `w_pv`.
    fit_bag_weight: float = 0.88
    # What the fit bag's probability adds to the blend beside its rank.
    probability_weight: float = 1e-6
    # The seconds their cell gives the engine's process; past them it is killed and no molecule has a list.
    seconds: float = 4 * 3600.0


class HistogramBagConfig(FrozenModel):
    """A bag of histogram gradient-boosted classifiers, as their engine fits one at run time: a model for each
    weight of the class 1 rows and each seed, in that order, every other setting scikit-learn's default.

    Example: the bag that reads the networks' fit has the weights (0.30, 0.60) and the seeds (0, 1, 2, 3): eight
    models, the third fitted with seed 2 on rows where a class 1 simulation weighs 0.30 and a class 2 one 0.70."""

    # The weight of a row of the class 1 simulation; a row of the class 2 simulation weighs one minus it.
    class_one_weights: tuple[float, ...]
    seeds: tuple[int, ...]
    depth: int = 6
    rounds: int = 500
    learning_rate: float = 0.03
    leaf_rows: int = 80
    l2_penalty: float = 1.0


# The bag of 31 features that reads the networks' fit (prvsiyan's, their `pv`), and the bag of 51 that does not
# (megayak's, their `ours`, with the weights and seeds their runner sets).
FIT_BAG = HistogramBagConfig(class_one_weights=(0.30, 0.60), seeds=(0, 1, 2, 3))
WIDE_BAG = HistogramBagConfig(class_one_weights=(0.35, 0.55), seeds=(0, 1))


class BagRows(FrozenModel):
    """The rows a bag is fitted on, as their dataset ships them: a row a candidate of a simulated query.

    Example: the wide bag's file holds 399,790 rows of 51 features, 4,500 of them the true structure, half of them
    from the simulation in which the true structure kept no reference spectrum."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # float32, a row a candidate.
    features: np.ndarray
    # 1 for the true structure, 0 for any other candidate, in the file's own number type.
    labels: np.ndarray
    # 0 for a row of the class 1 simulation (the true structure keeps reference spectra), 1 for one of the class 2
    # simulation (it has none).
    simulations: np.ndarray
    # The blocks of features the columns are, in order, as the file names them; None when it names none.
    blocks: tuple[str, ...] | None = None


class StructureTable(FrozenModel):
    """One of the tables of structures the second engine's candidates come from, a value a structure in the
    table's order.

    Example: their COCONUT table is 436,389 structures, each with 867 bytes of packed bits."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    # The selected fingerprint bits, packed eight to a byte, a row a structure, uint8.
    packed_fingerprints: np.ndarray
    # float64.
    masses: np.ndarray
    # Text a structure: the table's own key (the first block of an InChIKey) and its SMILES.
    keys: np.ndarray
    smiles: np.ndarray


class LibraryRows(FrozenModel):
    """The training file's rows as the second engine reads them, a value a row in the file's order, and all rows'
    peaks as one run.

    Example: the competition's training file is 2,539,608 rows and 133 million peaks; row 7's peaks are the run's
    entries `offsets[7]` to `offsets[8]`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Where each row's peaks start in the two runs, int64, one more entry than rows.
    offsets: np.ndarray
    # float32, in each row's own order.
    peak_mzs: np.ndarray
    peak_intensities: np.ndarray
    # float64, nan where the file has none.
    precursors: np.ndarray
    # Text a row, None where the file has none: the structure's key (`inchikey14`), its SMILES, the adduct, the
    # molecular formula, the ionization mode and the instrument.
    keys: np.ndarray
    smiles: np.ndarray
    adducts: np.ndarray
    formulas: np.ndarray
    ionization_modes: np.ndarray
    instruments: np.ndarray


class RepresentativeSpectra(FrozenModel):
    """One library spectrum a structure, cleaned once, by increasing neutral mass: what a molecule's analogs are
    searched in.

    Example: of the training file's usable rows 275,810 are representatives; a molecule of 374.06 Da is compared
    with those between 174.06 and 574.06 Da."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # A value a representative: its row in the library, its structure's row in the candidate table, and the
    # library's neutral mass of it (increasing).
    library_rows: np.ndarray
    table_rows: np.ndarray
    neutral_masses: np.ndarray
    # The cleaned spectra laid end to end: representative i's peaks are `store_offsets[i]` to
    # `store_offsets[i + 1]` of the float32 m/z and shares.
    store_offsets: np.ndarray
    store_mzs: np.ndarray
    store_shares: np.ndarray

    def __len__(self) -> int:
        return len(self.library_rows)


class SecondEngineQuery(FrozenModel):
    """A test molecule's spectra as the second engine reads them, a value a spectrum, in the file's order.

    Example: a molecule with two `[M+H]+` spectra at m/z 375.0709 and one `[M-H]-` at 373.0563 has the modes
    (1, 1, -1) and, by the adduct table, the neutral mass 374.06362354783, the middle one of three."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    molecule_id: str
    # Each spectrum's peaks up to the precursor plus the margin: the m/z and the intensities over the largest,
    # float32, in the file's order.
    peaks: tuple[tuple[np.ndarray, np.ndarray], ...]
    # float64.
    precursors: np.ndarray
    adducts: tuple[str, ...]
    # The file's instrument as text, `None` where it has none.
    instruments: tuple[str, ...]
    # +1.0 for a positive spectrum and -1.0 for any other, float64.
    modes: np.ndarray
    # The mean of a spectrum's collision energies in eV, float32: 25.0 for an empty list, nan without a list.
    energies: np.ndarray
    # The median of the spectra's neutral masses; None when no spectrum has an adduct the table knows.
    neutral_mass: float | None = None


class AnalogList(FrozenModel):
    """A molecule's analogs: library structures of another mass whose spectra resemble the molecule's, most similar
    first.

    Example: the first analog of a glycoside is its aglycone at similarity 0.71, table row 512,301."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # The analogs' rows in the candidate table, int64, and the similarity of each, float32.
    rows: np.ndarray
    similarities: np.ndarray

    def __len__(self) -> int:
        return len(self.rows)


class LibraryMatches(FrozenModel):
    """What the library says of the structures of a molecule's mass: a value a structure that has a usable library
    spectrum within the window.

    Example: a structure with three library spectra, queried by two spectra, has `count` 3, `best` the largest of
    six similarities and `mean` the mean over the two query spectra of each one's best of three."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # The structures' rows in the candidate table, increasing.
    rows: np.ndarray
    # float32 each: the best similarity over the query spectra, the mean over them, the best shifted similarity,
    # and the number of library spectra.
    best: np.ndarray
    mean: np.ndarray
    shifted: np.ndarray
    count: np.ndarray


class SearchedMolecule(FrozenModel):
    """A molecule after the second engine's searches, before its candidates' fragments are read.

    Example: a molecule of 374.0636 Da with 53 candidate rows, the library's say on 4 structures of that mass, 200
    analogs, 200 analogs by mode and 6,930 logits."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    query: SecondEngineQuery
    # The candidates' rows in the candidate table, increasing, int64; none when the table has no structure of the
    # molecule's mass.
    candidate_rows: np.ndarray
    library: LibraryMatches
    analogs: AnalogList
    polarity_analogs: AnalogList
    # The networks' logits, float32; None when no spectrum could be read.
    bit_logits: np.ndarray | None = None


class FragmentShares(FrozenModel):
    """How much of a molecule's spectra each candidate's fragments explain, float32, a value a candidate, under
    the four readings of the charge carrier and of the spectra.

    Example: a candidate whose pieces explain 0.62 of one spectrum and 0.40 of the other has `polarity` 0.62 and
    `mean` 0.51."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # The carrier by the molecule's mean mode, the best spectrum. Their `frag`.
    molecule_mode: np.ndarray
    # The carriers of each spectrum's adduct, the best spectrum. Their `frag_ad`.
    adduct: np.ndarray
    # The carrier by each spectrum's own mode: the mean over the spectra, and the best. Their `frag_mean`,
    # `frag_pol`.
    mean: np.ndarray
    polarity: np.ndarray


class SecondEngineMolecule(FrozenModel):
    """Everything the second engine holds of one molecule before it is scored: its candidates and the evidence of
    each.

    Example: a molecule of 374.0636 Da with 53 table structures in its window: 53 candidate rows, 53 values of each
    library and fragment reading, 200 analogs, and 6,930 logits."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    molecule_id: str
    neutral_mass: float
    # The candidates' rows in the candidate table, increasing (so by increasing mass), int64.
    candidate_rows: np.ndarray
    # A value a candidate, float32; 0.0 for one without a library spectrum in the window.
    library_best: np.ndarray
    library_mean: np.ndarray
    library_shifted: np.ndarray
    library_count: np.ndarray
    analogs: AnalogList
    polarity_analogs: AnalogList
    fragments: FragmentShares
    # The networks' logit of each selected fingerprint bit, float32; None when no spectrum could be read.
    bit_logits: np.ndarray | None = None


class SecondEngineList(FrozenModel):
    """The second engine's list for one molecule: a record of their `eng_lists.json`."""

    molecule_id: str
    # The listed structures, best first, at most 40, as the candidate table writes them.
    smiles: tuple[str, ...] = ()
    # The engine's key of each: the canonical tautomer's connectivity block, stereochemistry kept.
    keys: tuple[str, ...] = ()


# --- the channel and the forward models ------------------------------------------------------------------------


class MoleculeLogits(FrozenModel):
    """What a fingerprint network says of one molecule: a logit for each selected fingerprint bit, read twice."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    single: np.ndarray
    merged: np.ndarray
    single_elements: np.ndarray
    merged_elements: np.ndarray

    def mean(self) -> np.ndarray:
        """Half the single reading and half the merged one, float32: what their main engine fits candidates by."""
        return self.scaled_mean(1.0)

    def scaled_mean(self, scale: float) -> np.ndarray:
        """`scale x 0.5 x (single + merged)`, float32. The scale and the half are multiplied first, as doubles, and
        the sum of the two float32 rows is multiplied once: the order their channel computes it in."""
        return ((scale * 0.5) * (self.single + self.merged)).astype(np.float32)


class SpectrumView(FrozenModel):
    """One spectrum as the fingerprint network reads it: a single spectrum of the file, or a mode's spectra merged.

    Example: a spectrum with the energies (20, 40, 60) eV has `energy` 40, `energy_known` 1 and `merged_count` 3;
    one without an energy has 0, 0 and 1."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # The cleaned peaks by increasing m/z, float32: at most 160, the intensities as square roots of the share of
    # the base peak.
    mzs: np.ndarray
    intensities: np.ndarray
    precursor_mz: float
    # The adduct's place in the network's table of 60 (`PublicAdductTable.index`).
    adduct_index: int
    # The mean collision energy in eV, 0 when none is known, and whether one is.
    energy: float
    energy_known: float
    # How many acquisitions the view stands for, at most 8: a spectrum's number of energies, a merged view's sum.
    merged_count: int
    # +1 positive, -1 negative.
    mode: float


class ChannelConfig(FrozenModel):
    """The channel's constants, each with their name for it.

    Example: a molecule of 374.0636 Da is given every PubChem row from 374.0599 to 374.0674 Da (10 ppm); of 40,000
    readable rows the 5,000 of best partial fit and the 200 of highest prior are scored in full."""

    # The half-width of the mass window over PubChem's rows, in ppm of the molecule's neutral mass. `PPM`.
    tolerance_ppm: float = 10.0
    # The rows the first pass keeps by the partial fit, and the rows of highest prior added to them. `PC_N1`,
    # `POP_UNION`.
    first_pass_kept: int = Field(default=5000, ge=1)
    documented_added: int = Field(default=200, ge=1)
    # The structures listed. `K`.
    listed: int = Field(default=25, ge=1)
    within_formula_fit: bool = Field(default=False, exclude_if=lambda value: not value)
    early_b: bool = Field(default=False, exclude_if=lambda value: not value)
    # The prior's weight in the score `S`. `POP_LAM`.
    prior_weight: float = 0.15
    # The molecule's logits are 1.5 x 0.5 x (single + merged): with three networks in the bank, 1.5 times their mean
    # is the first two's mean plus half the third, the scale the merge's thresholds of 600 and 150 were set on.
    logit_scale: float = 1.5
    # The molecule's spectra the network reads, the file's first.
    spectra_read: int = Field(default=16, ge=1)
    # The main pool's window for the best pool fit, and the wider one taken when the first holds no structure, as
    # shares of the mass. Written as their literals `10e-6` and `30e-6`: `10.0 * 1e-6` is another double.
    pool_window: float = 10e-6
    pool_fallback_window: float = 30e-6


class ChannelPriorWeights(FrozenModel):
    """The weights of the channel prior's terms beside its first two, which count 1 each.

    Example: a row with ln(1 + substances) 2.565, ln(1 + articles) 1.386, a spectral library among its depositors,
    in a natural-product collection, 2 LOTUS references and ln(1 + synonyms) 3.714 has the prior
    2.565 + 1.386 + 0.5 + 1.0 + 0.5 x ln 3 + 0.5 x 3.714 = 7.857."""

    # A depositor of the chosen source group: a bit of `library_bits` set in the row's mask. `SRC_BONUS`, `SRC_BITS`.
    library: float = 0.5
    library_bits: int = 1
    # The row is in COCONUT, LOTUS or NPAtlas. `NP_BONUS`.
    natural: float = 1.0
    # ln(1 + LOTUS references). `LOTUS_W`.
    lotus: float = 0.5
    # The stored ln(1 + synonyms). `_SYN_W`.
    synonyms: float = 0.5


class TierStore(FrozenModel):
    """One table of PubChem structures sorted by mass, as memory-mapped arrays: their tier, or one of its two
    supplements. Row i's SMILES is `text[offsets[i] : offsets[i + 1]]`, ASCII; the six prior arrays hold a value a
    row.

    Example: the tier has 105,875,489 rows from 150.00 to 1,250.00 Da and 5.5 GB of SMILES text."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    masses: np.ndarray
    offsets: np.ndarray
    text: np.ndarray
    # ln(1 + substance records) and ln(1 + PubMed articles), float16.
    substances: np.ndarray
    articles: np.ndarray
    # A bit a source group among the row's depositors, uint16; bit 0 is the spectral libraries.
    sources: np.ndarray
    # Not 0 when a natural-product collection holds the row.
    natural: np.ndarray
    # The count of LOTUS references.
    lotus_references: np.ndarray
    # ln(1 + synonyms), float16.
    synonyms: np.ndarray


class WindowRows(FrozenModel):
    """The rows of a mass window, in the order the channel scores them and breaks ties by: each store's rows by
    mass, the tier's first, then each supplement's. A prior array holds a value a row.

    Example: a window with 3 tier rows and 1 row of the first supplement has 4 SMILES and `rows_by_store`
    `{"tier": 3, "delta_pc": 1, "growth_pc": 0}`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    smiles: tuple[str, ...]
    substances: np.ndarray
    articles: np.ndarray
    sources: np.ndarray
    natural: np.ndarray
    lotus_references: np.ndarray
    synonyms: np.ndarray
    rows_by_store: dict[str, int] = Field(default_factory=dict)


class PromotionEvidence(FrozenModel):
    """What the merge reads of one listed structure when it decides whether the channel's leader goes first: a
    value of their `promotion_evidence`."""

    smiles: str
    # The structure's fit: its selected bits times the molecule's logits, not standardised. `raw_fz`.
    fit: float
    # `S`: the fit standardised over the second pass's rows, plus 0.15 times the prior.
    score: float
    # `pop`.
    prior: float


class ChannelCounts(FrozenModel):
    """How far a molecule's rows got: their diagnostic counts."""

    # Rows in the mass window; rows the first pass kept; rows the second pass scored.
    window: int = 0
    first_pass: int = 0
    second_pass: int = 0
    # Rows whose key was computed, and distinct keys of the walk by `S` that the main pool holds.
    keyed: int = 0
    in_pool: int = 0
    seconds: float = 0.0


class ChannelList(FrozenModel):
    """The channel's list for one molecule, as it leaves the channel, before the forward models reorder it: a
    record of their `pc_lists.json`. Their field's name follows each of ours."""

    molecule_id: str
    # The listed structures by falling `S`, at most 25, none whose key the main pool holds. `pc`.
    smiles: tuple[str, ...] = ()
    # `S` of each listed structure, whatever their name for it says. `pc_fz`.
    scores: tuple[float, ...] = ()
    # The engine's key of each (the canonical tautomer's, stereochemistry kept). `pc_keys`.
    keys: tuple[str, ...] = ()
    # The best fit among the second pass's rows whose key the main pool lacks; None without such a row. `fz_top`.
    best_outside_fit: float | None = None
    # `S` of the leader: 0.0 when the second pass ran and nothing was listed, None when it did not run. `S`.
    leader_score: float | None = None
    # The leader's prior, 0.0 without a leader. `top_pop`.
    leader_prior: float = 0.0
    # By the listed structure's key. `promotion_evidence`.
    promotion_evidence: dict[str, PromotionEvidence] = Field(default_factory=dict)
    # The best fit among the main pool's structures of the molecule's mass; nan when the pool has none there.
    # `best_pool_fz`.
    best_pool_fit: float = float("nan")
    # The molecule's neutral mass: the median over its spectra. `target`.
    neutral_mass: float
    counts: ChannelCounts = ChannelCounts()



# block around them leaves for the merge.


class RunnerSpectrum(FrozenModel):
    """One test spectrum as a forward model's runner reads it: a record of their input file, the test file's row with
    its fields as written. Their record's name follows each of ours."""

    # `mz`, `it`: the peaks as floats; empty when the row has none.
    mzs: tuple[float, ...] = ()
    intensities: tuple[float, ...] = ()
    # `prec`.
    precursor_mz: float
    # `adduct`, `mode` (`positive` or `negative`), `instrument`: the text of the row, None for a missing value.
    adduct: str | None = None
    ionization_mode: str | None = None
    instrument: str | None = None
    # `ce_ev`: the row's collision energies in eV (a missing one as nan); None when the row has no list.
    collision_energies: tuple[float, ...] | None = None
    # `ce_orig`, `ce_units`: the energies as the row writes them, and their unit (`eV` or `NCE`).
    collision_energy_text: str | None = None
    collision_energy_units: str | None = None
    # Only a proxy's (`n1_src`, `sid`, `tag`): the adduct it was made from, its name (the index of its row among the
    # molecule's spectra and its tag) and its tag (`NH4p`, `WLp`).
    proxy_source: str | None = None
    spectrum_id: str | None = None
    tag: str | None = None


class ForwardRequest(FrozenModel):
    """One molecule as a forward model is asked about it: a record of the runner's input."""

    molecule_id: str
    spectra: tuple[RunnerSpectrum, ...] = ()
    candidates: tuple[str, ...] = ()


class ForwardHealth(FrozenModel):
    """How a forward model's run ended: its runner's own record (`out.json.meta.json`), the fields the notebook's
    checks read. A run that left no record has the status `missing`.

    Example: ICEBERG on the visible test: `ok`, on `cuda`, RDKit `2025.03.6`, 371 molecules covered and scored,
    25,696 candidates scored, three SMILES rejected (tin)."""

    status: str = "missing"
    device: str | None = None
    rdkit: str | None = None
    molecules: int = 0
    molecules_covered: int = 0
    molecules_scored: int = 0
    candidates_scored: int = 0
    failed_predictions: int = 0
    failed_features: int = 0
    errors: tuple[str, ...] = ()
    seconds: float = 0.0
    timed_out: bool = False


class ForwardRun(FrozenModel):
    """What a forward model gives back: each molecule's score of each candidate, None for a candidate it has no
    score for, and how its run ended.

    Example: ICEBERG gives every molecule it was sent an entry, a molecule it did not reach all None; the proxies'
    GLACIER only the molecules it finished."""

    scores: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    health: ForwardHealth = ForwardHealth()


class ForwardBudgets(FrozenModel):
    """The seconds each forward model's runner may spend (`ICE_BUDGET`, `GL_BUDGET`, `N1_BUDGET`): the scoring
    rerun's, and a commit run's where it differs. A molecule the runner did not reach has no score."""

    iceberg: float = 5400.0
    iceberg_commit: float = 300.0
    glacier: float = 4000.0
    proxies: float = 1200.0
    proxies_commit: float = 600.0


class GlacierProxyConfig(FrozenModel):
    """The proxies of a molecule without an `[M+H]+` spectrum (their bench's `glb_core`): an `[M+NH4]+` or
    `[M-H2O+H]+` spectrum read as `[M+H]+`.

    Example: an `[M+NH4]+` spectrum at 318.0338: M = 318.0338 - 18.033823 = 300.0000, its peaks from
    M + 1.007276 - 1.5 = 299.5073 up are dropped, and its precursor becomes 301.0073."""

    proton: float = 1.007276
    ammonium: float = 18.033823
    water: float = 18.010565
    # The peaks of a proxy start this far under its new precursor (`CUT_DA`).
    precursor_cut: float = 1.5
    # A proxy needs this many peaks, one of them above 0 (`MIN_PEAKS`).
    least_peaks: int = 1
    # A proxy's score lies within [0, 1], with this slack, or it is no score.
    score_slack: float = 1e-9


class LoadedRunnerConfig(FrozenModel):
    """How a runner of their dataset is started (their `run_ice`, `run_gl`, `n1_run`): its package folder, the file
    or our module it runs, and the arguments their notebook gives it.

    Example: ICEBERG: `python ice_runner.py PKG ice_in.json ice_out.json --device cuda --budget 5400.0 --site
    /kaggle/working/ice_site --any-rdkit`, killed at the budget plus 300 s if it has not ended."""

    package: Path
    # A file of the package (`ice_runner.py`), or a module of ours run with `-m` (the proxies' driver).
    runner: str
    runner_is_module: bool = False
    site: Path
    wheels: Path | None = None
    device: str = "cuda"
    budget_seconds: float
    extra_arguments: tuple[str, ...] = ()
    grace_seconds: float = 300.0
    # The proxies' driver is killed at its budget plus the grace whatever the budget; a runner only with a budget.
    grace_always: bool = False


class ForwardBlockConfig(FrozenModel):
    """Every constant of the block around the forward models, with their name for it."""

    # The main list's first 60 are read, and the second engine's first 40 (`TOPN`). The main list is then cut to 25.
    main_depth: int = 60
    second_depth: int = 40
    kept_depth: int = RANKING_DEPTH
    # The channel's list is read when the main list's best library match is under this (`LIB_TAU`).
    library_shield: float = 0.9
    channel_depth: int = RANKING_DEPTH
    # The forward models' weights in the channel's re-rank (`ICE_LAM`, `GL_LAM`).
    iceberg_weight: float = 1.0
    glacier_weight: float = 1.0
    # The spectra the runners score, and the one adduct GLACIER is given.
    covered_adducts: tuple[str, ...] = ("[M+H]+", "[M+Na]+")
    glacier_adduct: str = "[M+H]+"
    # What a commit run's checks ask of each run (their postflight): None asks nothing.
    expected_device: str | None = "cuda"
    expected_rdkit: str | None = "2025.03.6"


class ForwardCandidates(FrozenModel):
    """Which candidates the forward models are asked about, molecule by molecule, in the order they are asked
    (their `cands`), and the channel lists' formulas the block computed on the way (`pc_form`)."""

    candidates: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    channel_formulas: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    # Their `ICE_UNION` count: the candidates the union of the main and the second list gave.
    union_added: int = 0


class ProxyCounts(FrozenModel):
    """What the choice of proxies found (`N1_STATS`), in their words."""

    molecules: int = 0
    with_h: int = 0
    blind: int = 0
    blind_nh4_wl: int = 0
    n1: int = 0
    proxies: int = 0
    nh4p: int = 0
    wlp: int = 0
    proxy_empty: int = 0


class ForwardRequests(FrozenModel):
    """What the block sent: their `ice_in.json`, `gl_in.json` and `n1_in.json`."""

    iceberg: tuple[ForwardRequest, ...] = ()
    glacier: tuple[ForwardRequest, ...] = ()
    proxies: tuple[ForwardRequest, ...] = ()


class ForwardStage(FrozenModel):
    """How one forward stage ended, in the words their notebook records (`CLAW_ICE_HEALTH`, `CLAW_GL_HEALTH`,
    `N1_HEALTH`), with its run's own record."""

    name: str
    # `not run`, `ok`, or `failed: ...` with the error.
    outcome: str = "not run"
    health: ForwardHealth | None = None


class ForwardBlockResult(FrozenModel):
    """What the forward block leaves: the fields of `PinnedListInputs` it owns, and what it did.

    Example: on the parity set's 300 molecules, 300 have ICEBERG entries, 282 GLACIER entries (9 of them through a
    proxy), 231 channel lists are reordered, and every main list holds its first 25."""

    # Every main list cut to its first structures and keys (their `BASE` after the block).
    main: dict[str, MainList] = Field(default_factory=dict)
    # Every channel list, the ones the forward models reordered among them (`PC`).
    channel: dict[str, ChannelList] = Field(default_factory=dict)
    # `ICE_SCORES`, and `GL_SCORES` with the proxies' scores added.
    iceberg: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    glacier: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    # What `gl_of` reads for each main list's molecule: its GLACIER scores, or none unless one is a number.
    glacier_read: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    # `N1_GL_MIDS`: the molecules whose GLACIER scores came from a proxy.
    proxy_forward: frozenset[str] = frozenset()
    # `N1_MIDS`: the molecules a proxy was built for.
    proxy_molecules: frozenset[str] = frozenset()
    requests: ForwardRequests = ForwardRequests()
    stages: tuple[ForwardStage, ...] = ()
    # Their printed counts: `ICE_UNION`, the input's size, the proxies' counts, `ICE rerank stats`, `GL rerank stats`.
    counts: dict[str, float] = Field(default_factory=dict)


# --- the merge, the fusions and the fill: what goes in and what comes out -------------------------------------
# These two read the channel's list, so they stand after it and not under the merge's own heading.


class PinnedListInputs(FrozenModel):
    """What the three engines and the forward models hand the merge and the fusions: their notebook's memory when
    the merge starts.

    Example: a commit run has 400 molecule ids and 12 processed molecules; each of the 12 has a main list of 25, a
    tail of 60, a channel list of 25 and a second list of 40."""

    # Every molecule of the answer, in the sample file's order.
    molecule_ids: tuple[str, ...]
    # The molecules the engines read (the test file's). Every other molecule keeps the placeholder.
    processed: frozenset[str]
    # The main list after the forward block cut it to 25 (their `BASE`), and its 60 before the cut
    # (`BASE_TAIL_CANDIDATES`).
    main: dict[str, MainList] = Field(default_factory=dict)
    main_tail: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    # The channel's list after the forward models reordered it (`PC`).
    channel: dict[str, ChannelList] = Field(default_factory=dict)
    # `ENG`.
    second: dict[str, SecondList] = Field(default_factory=dict)
    # The forward models' scores of a molecule's candidates by SMILES (`ICE_SCORES`, `GL_SCORES`), and the molecules
    # whose GLACIER scores came from a proxy adduct (`N1_GL_MIDS`).
    iceberg: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    glacier: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    proxy_forward: frozenset[str] = frozenset()
    # The test spectra by molecule, in the file's order: the fragment score reads a molecule's first 16.
    spectra: dict[str, tuple[QuerySpectrum, ...]] = Field(default_factory=dict)
    # A molecule's neutral mass (the median over its spectra); read only by the fill from a mass table.
    neutral_masses: dict[str, float] = Field(default_factory=dict)


class PinnedListResult(FrozenModel):
    """What the merge, the fusions and the fill leave: the pinned pipeline's answer, the ranking after each step,
    and what the layers after the pinned pipeline read."""

    # Every molecule's ranking after the last step: their `submission.csv` when the pinned pipeline ends.
    rankings: dict[str, tuple[str, ...]]
    # Every molecule's ranking after each step, by the step's name, in run order.
    steps: dict[str, dict[str, tuple[str, ...]]] = Field(default_factory=dict)
    # Their `e004_candidate_inputs.json` and the memory their export reads.
    lists: PinnedLists = PinnedLists()
    state: PinnedPipelineState = PinnedPipelineState()
    # The fragment scores of the molecules without a forward score (`FRAG_GAP`).
    fragment_scores: dict[str, dict[str, float]] = Field(default_factory=dict)
    decisions: tuple[MergeDecision, ...] = ()
    # Which columns ordered each molecule's fused list again in the third fusion.
    branches: dict[str, ForwardBranch] = Field(default_factory=dict)
    # The leader-second layer's report.
    leader_second: LayerReport | None = None


# --- the whole run of their pipeline (Run T and Run O) ----------------------------------------------------------


class ConsensusOutcome(FrozenModel):
    """What the consensus block leaves (`ConsensusBlock`): the evidence, the neural scores, every consensus variant,
    the ranking after the consensus (their cell 9) and after the fragment check (their cell 10).

    Example: `variants["V2"]` is their `variants/submission_V2.csv`; `checked` is `submission.csv` after cell 10."""

    evidence: dict[str, tuple[ListedCandidate, ...]]
    neural: NeuralEvidence
    variants: dict[str, dict[str, tuple[str, ...]]]
    consensus: dict[str, tuple[str, ...]]
    consensus_report: LayerReport
    checked: dict[str, tuple[str, ...]]
    check_report: LayerReport
    check_audits: tuple[FragmentCheckAudit, ...] = ()


class StageSource(StrEnum):
    """Where a stage's rankings in a whole run came from."""

    # Our class computed them from the run's own earlier stages.
    OURS = "ours"
    # A kept reference run's stored answer for this stage, standing in for a block not yet ported; used only for
    # a molecule whose ranking before the stage is the reference run's, and said in every report.
    STORED = "stored"
    # The stage was not run: the rankings are the stage before's.
    SKIPPED = "skipped"


class StageRankings(FrozenModel):
    """Every molecule's ranking after one stage of a whole run, with where it came from.

    Example: the stage `molecule-network` is their cell 14; `cell` 14 says that `submission.csv` held these rankings
    once that cell had run."""

    stage: str
    source: StageSource
    rankings: dict[str, tuple[str, ...]]
    # Their notebook's cell after which `submission.csv` holds these rankings, and their working file of them; None
    # where they keep none.
    cell: int | None = None
    file: str | None = None
    report: LayerReport | None = None


class WholeRunResult(FrozenModel):
    """A whole run of their pipeline: each stage's rankings in run order, the last being the answer.

    Example: `stages[-1].rankings` is `submission.csv`; `stage("pinned")` is `submission_baseline0465.csv`."""

    stages: tuple[StageRankings, ...]
    # Seconds each stage took, by its name.
    seconds: dict[str, float] = Field(default_factory=dict)

    def stage(self, name: str) -> StageRankings:
        """The stage named `name`; raises KeyError when the run has none."""
        for stage in self.stages:
            if stage.stage == name:
                return stage
        raise KeyError(name)

    @property
    def rankings(self) -> dict[str, tuple[str, ...]]:
        """The answer: the last stage's rankings."""
        return self.stages[-1].rankings


# --- the main engine -------------------------------------------------------------------------------------------


class AnalogOrder(StrEnum):
    """The order in which the main engine's generation step is handed a molecule's analogs."""

    # As the engine ranks them, most similar first: the pinned pipeline's run.
    BY_SIMILARITY = "by-similarity"
    # The analogs that can be turned into the molecule's mass first: the second pass (their "P5").
    TRANSFORMABLE_FIRST = "transformable-first"


class MainEngineInputs(FrozenModel):
    """Where the loaded engine's driver finds what it reads, and where it works.

    Example: in the sandbox `input_folder` is `/kaggle/input` (their datasets as Kaggle mounts them, found below it
    by their own rule: the shortest path that ends as asked), `competition_folder` the run's `test.parquet` and
    `train.parquet`, and `working_folder` a folder of `/kaggle/working`."""

    input_folder: str
    competition_folder: str
    working_folder: str
    # A `slots.json` of fingerprint checkpoints in the place of their A, B or `full1` (`fingerprint_slots.py`).
    fingerprint_slots: str | None = None

    main_ranker: str | None = None
    # Keep every candidate's columns beside each pass's listing (`features.parquet`), to read other rankers on them.
    candidate_features: bool = False


class MainEngineConfig(FrozenModel):
    """The constants of the cells that drive the main engine, with their name for each."""

    # Distinct keys a molecule's main list keeps (`TOPN`).
    listed: int = 60
    # Threads each of the ranker's boosters predicts with (`num_threads`).
    ranker_threads: int = 4
    # The seed of torch and of its card (`torch.manual_seed`, `torch.cuda.manual_seed_all`).
    torch_seed: int = 0


class SourcePatchReceipt(FrozenModel):
    """What the one-line patch of the engine's source did (their `V43_DETERMINISM`).

    Example: their receipt names the original file `d914bf9d...` and the patched one `e4943fb2...`."""

    source_folder: str
    work_folder: str
    original_sha256: str
    patched_sha256: str


class ReferenceExtension(FrozenModel):
    """The engine's spectral library with public reference spectra appended, or why it has none.

    Example: their run adds 751 spectra of 469 training structures to the 2,539,625 of the training file."""

    # The folder of the extended library; None when a check failed and the engine reads the training file's alone.
    folder: str | None = None
    added: int = 0
    structures: int = 0
    base_spectra: int = 0
    error: str | None = None


class ReferenceExtensionPins(FrozenModel):
    """What the extension must find, or it is not made (their `_EXTERNAL_REFERENCE_PINS`). The defaults are the
    facts of their run."""

    # SHA-256 of the three files of public reference spectra, by name.
    files: dict[str, str] = Field(
        default_factory=lambda: {
            "external_delta.parquet": "e75558832935f28e85a5419022c4cfba4d0d4b49f1063544c317c8ae61c2ac41",
            "external_record_quality.parquet": "4f5b227d1c874624182c76e8f8406ba3ee86521744831cb461d6198c898b6c9e",
            "external_scorer_sid_links.parquet": "8cd61b8f110bfd6686684d330609a1d0f0d7cc96eab32b9cdd3352939ef443ef",
        }
    )
    # SHA-256 of the two tables of the engine's own that the links were made against.
    base_files: dict[str, str] = Field(
        default_factory=lambda: {
            "train_structs.parquet": "f20aa1cac23af42e430a6633707fda34e48dea97114bdc3e443897f692df3656",
            "pool_meta.parquet": "82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0",
        }
    )
    # Rows of the links' table, rows of the spectra's table, rows of the table of training structures.
    links: int = 782
    reference_rows: int = 1384
    structure_rows: int = 275810
    # Spectra the rules admit, and the structures they are of.
    added_rows: int = 751
    added_structures: int = 469


class EngineCandidates(FrozenModel):
    """Every candidate the main engine considered for one molecule, a value a candidate, in the engine's own order:
    the pool's structures of the molecule's mass by pool row, then the structures it generated.

    Example: a molecule of 300.136 Da has 151 pool structures within 10 ppm and 39 generated ones: 190 candidates,
    of which the ranker's order keeps 60."""

    smiles: tuple[str, ...] = ()
    # The engine's key of each (`TautomerKeyer`'s); None where the engine has none.
    keys: tuple[str | None, ...] = ()
    formulas: tuple[str, ...] = ()
    # The pool's row of each; -1 for a generated structure.
    pool_rows: tuple[int, ...] = ()
    # Their ranker's score of each: the mean of four boosters.
    ranker_scores: tuple[float, ...] = ()


class EngineMolecule(FrozenModel):
    """What the loaded engine's driver hands back for one molecule."""

    molecule_id: str
    # Spectra the driver read for it from the test file.
    spectra: int = 0
    # The median over its spectra of the neutral mass by their adduct table; None when no spectrum has one. The
    # engine is not run for such a molecule.
    neutral_mass: float | None = None
    # The engine's best library match (their `lib_max`); 0.0 when the engine was not run, found none or raised
    # before it got that far.
    library_match: float = 0.0
    candidates: EngineCandidates = EngineCandidates()
    # What the engine or the ranker raised on this molecule, as text; None when neither did.
    error: str | None = None
    seconds: float = 0.0
    # The generation step's record; None in a pass that does not reorder the analogs.
    generation: GenerationRecord | None = None


class EngineReceipt(FrozenModel):
    """How the loaded engine was set up for a pass: what their cells print and assert, kept as data."""

    analog_order: AnalogOrder = AnalogOrder.BY_SIMILARITY
    # `cuda` or `cpu`.
    device: str = ""
    # Files of the engine's manifest whose hash was checked: all of them, or the driver stops.
    manifest_files: int = 0
    families: tuple[str, ...] = ()
    patch: SourcePatchReceipt | None = None
    references: ReferenceExtension = ReferenceExtension()
    # The checkpoint of the engine's own fingerprint network, and its feature models' (`fe_A`, `fe_B`, `fe_D`).
    fingerprint_checkpoint: str = ""
    feature_networks: tuple[str, ...] = ()
    # The SHA-256 of the run's `slots.json` when fingerprint slots stood in their networks' place, and the slot
    # files the engine loaded once for several places (its fit and the `fe_A` and `fe_B` feature views).
    fingerprint_slots: str | None = None
    shared_slot_files: tuple[str, ...] = ()
    main_ranker_digest: str | None = None
    shared_evaluations: int = 0
    shared_cache_hits: int = 0
    # Structures of their pool: the documentation re-rank's table must have as many rows.
    pool_structures: int = 0
    ranker_features: int = 0
    ranker_boosters: int = 0
    generator: GeneratorSettings = GeneratorSettings()
    # The libraries the pass ran with, by name: python, numpy, pandas, torch, lightgbm, rdkit.
    versions: dict[str, str] = Field(default_factory=dict)
    hash_seed: str | None = None
    # Seconds to set the engine up, and over the molecules.
    setup_seconds: float = 0.0
    run_seconds: float = 0.0
    # The folder both passes share (`EngineSessionFolder`), and numba's own counts over the engine's kernels:
    # compiled in this pass's process, or loaded from the cache an earlier pass wrote. Their first pass compiles
    # every kernel; their second loads them.
    session_folder: str = ""
    kernels_compiled: int = 0
    kernels_loaded: int = 0


class EngineCandidateListing(FrozenModel):
    """A pass of the loaded engine over a run's molecules: each molecule's candidates, in the test file's order."""

    molecules: dict[str, EngineMolecule] = Field(default_factory=dict)
    receipt: EngineReceipt = EngineReceipt()

    def errors(self) -> dict[str, str]:
        """The molecules the engine raised on, each with what it raised."""
        return {
            molecule_id: molecule.error
            for molecule_id, molecule in self.molecules.items()
            if molecule.error is not None
        }


class MainEngineListing(FrozenModel):
    """The main engine's lists of a run: what their cell of the main lists leaves in memory."""

    # Every molecule the engine read, in the test file's order; an empty list for a molecule it has nothing for.
    lists: dict[str, MainList] = Field(default_factory=dict)
    before_rerank: dict[str, MainList] = Field(default_factory=dict)
    # Lists the documentation re-rank ordered again (their `n_pp`).
    reranked: int = 0
    receipt: EngineReceipt = EngineReceipt()

    def tails(self) -> dict[str, tuple[str, ...]]:
        """Each molecule's whole list as SMILES (their `BASE_TAIL_CANDIDATES`)."""
        return {molecule_id: main.smiles for molecule_id, main in self.lists.items()}


# --- the live inputs of a whole run (Run T from the test file) --------------------------------------------------


class RunScopeConfig(FrozenModel):
    """Their switch between a commit run and the scoring rerun (the pinned pipeline's "SMOKE switch" cell), with
    their names.

    Example: the visible test's 1,213 spectrum ids, sorted and joined by commas, hash to `visible_signature`; with no
    `KAGGLE_IS_COMPETITION_RERUN` set that is a commit run, whose engines read its first 12 molecules by sorted id."""

    # Kaggle sets this variable in the scoring rerun. Any value but the empty text counts, "0" too
    # (`bool(os.getenv(...))`).
    rerun_variable: str = "KAGGLE_IS_COMPETITION_RERUN"
    # The MD5 of the visible test's spectrum ids, sorted as text and joined by commas: any other test is the hidden one.
    visible_signature: str = "654e030e4173780e945252b4a5adf70b"
    # The molecules a commit run's engines read: the first of the test's ids in sorted order (`SMOKE_N`).
    commit_molecules: int = 12


class RunScope(FrozenModel):
    """What their switch decided for one test file.

    Example: the visible test with the rerun's variable set: `scoring_rerun` True, all 400 molecules processed."""

    scoring_rerun: bool
    # The MD5 their switch computed (`_sig`).
    signature: str
    # The molecules the engines read, in the test file's order: all of them in the scoring rerun.
    processed: tuple[str, ...]


class EngineInputsConfig(FrozenModel):
    """The clocks around the second engine and the channel: their cells run each in a process killed after four
    hours (`timeout=4 * 3600`), and then go on without that engine's lists."""

    second_engine_seconds: float = 4 * 3600.0
    channel_seconds: float = 4 * 3600.0


class InputStageReport(FrozenModel):
    """How one maker of the merge's inputs ended in a whole run: an engine or a forward model.

    Example: `second-engine`, `ok`, 1,011 s, 400 molecules listed, a budget of 14,400 s that did not bind."""

    stage: str
    # `ok`, or `failed: ...` with the error: a failed engine leaves no list of its own, as theirs.
    outcome: str
    seconds: float = 0.0
    # Molecules the stage gave a list or a score to.
    molecules: int = 0
    # The stage's own budget in seconds, None for none; whether it ended before every molecule was reached (spec
    # 0067, section 16.4, check C6).
    budget_seconds: float | None = None
    budget_bound: bool = False
    counts: dict[str, float] = Field(default_factory=dict)


class LiveInputsRecord(FrozenModel):
    """What the live inputs made on the way to the merge, kept for the run's files and its parity reading."""

    second: dict[str, SecondEngineList] = Field(default_factory=dict)
    channel: dict[str, ChannelList] = Field(default_factory=dict)
    main: MainEngineListing = MainEngineListing()
    forward_stages: tuple[ForwardStage, ...] = ()
    forward_counts: dict[str, float] = Field(default_factory=dict)
    stages: tuple[InputStageReport, ...] = ()
    # The merge's inputs as they were handed to it, without the spectra (their dump's `BASE`, `PC`, `ENG`, ...).
    merge_inputs: PinnedListInputs | None = None


# --- Run O: our models in their learned parts' places ----------------------------------------------------------


class LogitFingerprint(FrozenModel):

    # None: the pool's selection. Otherwise the number of Morgan bits of radius 2, which must be the first block's
    # 4,096.
    morgan_bits: int | None = None


class PartSource(StrEnum):
    """Whose model stands in a learned part of their pipeline."""

    THEIRS = "theirs"
    OURS = "ours"


class CutStage(StrEnum):

    # ICEBERG, GLACIER and the proxies: no forward score, every channel list as it was, every main list cut to 25;
    # the fusions fall back to their own cut-based fragment score. 532 s of Run T's 3,171 in the sandbox.
    FORWARD_MODELS = "forward-models"
    # The virtual tier: the answer is the rankings before it (their `submission_before_vt.csv`). 439 s of 3,171.
    VIRTUAL_TIER = "virtual-tier"
    # The main engine's second pass and its P5 tail (cell 18): the pass never runs, every ranking passes as given.
    # With the re-ranker, 366 s of Run T's 3,171 in the sandbox.
    SECOND_PASS = "second-pass"
    # The fragment re-ranker of places 3 to 25 (cell 19): its network is never loaded, every ranking passes as given.
    FRAGMENT_RERANKER = "fragment-reranker"


class FairRunPart(StrEnum):

    # Their main engine's ranker (`ranker_v4b` over 160 features): our table ranker over the same candidates.
    MAIN_RANKER = "main-ranker"
    # Their bank of three fingerprint networks, read by the channel, the virtual tier and one structure a molecule:
    # `pt-fp-sep-all`'s separation logits with its own fingerprint.
    FINGERPRINT_NETWORKS = "fingerprint-networks"
    # The second engine's two bags and two networks: our table ranker over its candidates.
    SECOND_ENGINE = "second-engine"
    # ICEBERG, GLACIER and GLACIER on the proxies: our fragment generator's match.
    FORWARD_MODELS = "forward-models"
    # The consensus's two neural scorers and the tier's three: our towers.
    NEURAL_SCORERS = "neural-scorers"
    # The fragment re-ranker of places 3 to 25: our fragment generator's match.
    FRAGMENT_RERANKER = "fragment-reranker"
    # The tier's learned prior: none of ours, its weight 0.
    TIER_PRIOR = "tier-prior"


class OurModels(FrozenModel):

    towers: str = "tw-b-everything-msg"
    fingerprint_network: str = "pt-fp-sep-all"
    fragment_generator: str = "fg-s1-everything"
    table_ranker: str = "tr-everything"
    # The profile that names the table ranker: its judges give the engines' candidates the ranker's columns (S43's
    # judges with the separation score: the towers, the decoder `r4-50-everything`, the fragment generator, the
    # separation network, the documentation of `pubchem`), as it gives a database candidate of its pool.
    judges_profile: str = (
        "b-written-shifted-stack-generator-pubchem-chooser-judge-writer-r450-selector-st-r450w-n10-mass-formulas-"
        "documentation-term-separation-table-ranker-main-unreferenced"
    )


class FairRunParts(FrozenModel):

    ours: frozenset[FairRunPart] = frozenset()
    models: OurModels = OurModels()

    @classmethod
    def run_t(cls) -> "FairRunParts":
        return cls()

    @classmethod
    def run_o(cls, models: OurModels | None = None) -> "FairRunParts":
        return cls(ours=frozenset(FairRunPart), models=models or OurModels())

    @classmethod
    def ours_in(cls, parts: Sequence[FairRunPart], models: OurModels | None = None) -> "FairRunParts":
        return cls(ours=frozenset(parts), models=models or OurModels())

    def source(self, part: FairRunPart) -> PartSource:
        return PartSource.OURS if part in self.ours else PartSource.THEIRS

    def is_ours(self, part: FairRunPart) -> bool:
        return part in self.ours

    def described(self) -> dict[str, str]:
        """Each part with whose model stands in it, in the parts' order: what a run's record keeps."""
        return {part.value: self.source(part).value for part in FairRunPart}


class JudgedCandidates(FrozenModel):

    candidates: tuple[PooledCandidate, ...] = ()
    facts: PoolFacts = PoolFacts()
