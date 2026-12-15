import datetime
from enum import StrEnum

from pydantic import Field

from src.common.datamodels import FrozenModel


class RankingScore(FrozenModel):

    molecules: int
    # The competition's metric: the mean over molecules of 1 / the rank of the first candidate whose connectivity key
    # is the true structure's, 0 when none of the first 25 is.
    mean_reciprocal_rank: float
    # The share of molecules whose true structure is among the first 1, 5 and 25 candidates.
    hit_at_1: float
    hit_at_5: float
    hit_at_25: float
    # Solution molecules the submission has no row for; each scores 0.
    missing_molecules: int
    # Candidates RDKit can't read or make an InChI of, among the first 25 of each ranking. Each keeps its rank and
    # never matches.
    unkeyed_candidates: int


class StudyVerdict(StrEnum):

    # A floor or a baseline that other runs are compared with.
    REFERENCE = "reference"
    # Better than its reference by more than noise.
    WORKED = "worked"
    # Within noise of its reference.
    NO_GAIN = "no gain"
    # Worse than its reference by more than noise.
    WORSE = "worse"
    # The run can't answer its question: too few molecules, a flawed split, a bug found later.
    INCONCLUSIVE = "inconclusive"
    # Recorded and not judged yet.
    PENDING = "pending"


class StudyRun(FrozenModel):

    # The study's name (`R0`, `B1`) and the split it was scored on (`p1`, `p2-oracle`, `dev`): together, the row's key.
    run_id: str
    split: str
    date: datetime.date
    # The spec that describes the method, `0003`.
    spec: str
    # What was run, in a few words.
    method: str
    # The validation molecules the scores are over.
    molecules: int

    mrr_at_25: float
    hit_at_1: float | None = None
    hit_at_5: float | None = None
    hit_at_25: float | None = None
    candidate_recall: float | None = None
    pool_size_median: float | None = None
    seconds: float | None = None
    # The commit of the code that ran, or `scratch` for a script outside the repository.
    code: str
    verdict: StudyVerdict = StudyVerdict.PENDING
    # Why the verdict: what the run was compared with, and what it showed.
    comment: str = ""

    # settings; and the fingerprint of the settings with the content of the files they read. Empty for a run
    # recorded before profiles, or by a command without one.
    profile: str | None = None
    settings_fingerprint: str | None = None
    run_fingerprint: str | None = None


class TuningExamConfig(FrozenModel):

    # How the networks' trainers drew the tuning structures (`FingerprintTrainingConfig`, `EncoderTrainingConfig`):
    # the exam must draw the same ones, or a network would be examined on structures it trained on.
    tuning_share: float = 0.02
    tuning_seed: int = 0
    # At most this many molecules a split, drawn at random.
    molecules: int = 500
    # A molecule has at most this many spectra, drawn at random: a test molecule has 1 to 9.
    max_spectra: int = 9
    # The seed of the exam's own draws: each structure's source, its spectra, and the molecules of a split.
    seed: int = 0

    # the edit products alone and the written structures alone find the far structures of `t3-public` at MRR@25 0.002
    # and 0.025, about what they find of the test's molecules outside our database (0.02 each).
    far_similarity: float = 0.5


class PairedDifference(FrozenModel):

    molecules: int
    first_mean: float
    second_mean: float
    # The second run's mean reciprocal rank less the first's, and that difference's standard error: the spread of the
    # molecules' own differences over the square root of their number.
    difference: float
    standard_error: float
    # Molecules whose true structure ranks higher in the second run, lower, and the same.
    better: int
    worse: int
    same: int


class SubmissionKind(StrEnum):

    # It competes: its score is what we would keep.
    COMPETE = "compete"

    PROBE = "probe"


class SubmissionRecord(FrozenModel):


    submission_id: str
    submitted_utc: str = ""
    kaggle_ref: str = ""
    notebook_version: str = ""
    kind: SubmissionKind = SubmissionKind.COMPETE
    profile: str = ""
    run_fingerprint: str = ""
    # The commit the notebook's code wheel was built from.
    code: str = ""
    # Our scores for the same profile, from recorded runs: the dev score of `dev_run`, the exam mark of `exam_run`.
    # Empty when no run of the profile is recorded; `note` then says what stands in.
    dev_run: str = ""
    dev_score: float | None = None
    exam_run: str = ""
    exam_mark: float | None = None
    # A probe's expected public score, written before the score: one value or a range, with what it assumes.
    predicted_public: str = ""
    # Kaggle's.
    status: str = "pending"
    public_score: float | None = None
    private_score: float | None = None
    # When `submission-log refresh` first saw the score (UTC, as `submitted_utc`): the rerun for the score took at

    scored_seen_utc: str = ""
    note: str = ""


class LikeTheTestWeights(FrozenModel):

    # The kind scheme's properties, in their merge order, with the bands of the numeric ones.
    properties: list[str]
    bands: dict[str, list[float]]
    minimum: int
    merges: list[str]
    # The weight of each kind; none negative, summing to 1.
    weights: dict[str, float]
    kind_sizes: dict[str, int]
    # Each molecule (`cell/molecule_id`) and its kind.
    molecule_kinds: dict[str, str]
    kind_worlds: dict[str, str]
    world_totals: dict[str, float]
    penalty: float
    # The weights fitted again on molecules drawn anew within each cell: their spread is the weights' uncertainty.
    resampled: list[dict[str, float]] = Field(default_factory=list)
    # The probes fitted to, with their board scores, and the runs their local copies were read from.
    probes: dict[str, float]
    probe_runs: dict[str, dict[str, str]]
    code: str
    fitted_on: datetime.date


class ReferenceEvidenceSummary(FrozenModel):

    split: str
    # Kept sets whose true structure has a reference: how many, whose leader is true by the library score and by the
    # model, and both; the paired difference (model less library) in molecules, and its standard error.
    with_true: int
    library_leaders: int
    model_leaders: int
    both_leaders: int
    leader_difference: int
    leader_difference_error: float
    # "One of them is true" (a kept set with its true structure) against "none" (a hidden set): by the best library
    # score, by 1 - P(none). None without both kinds of set.
    library_auc: float | None
    model_auc: float | None
    # Of 100 molecules at the make-up: how many the rule at 0.8 puts a leader first for, how many of them rightly,
    # and how many of as many of the model's most probable leaders are right.
    rule_fires: float
    rule_right: float
    model_right_at_rule_rate: float
    # By fifths of the model leader's probability: (the fifth's lower edge, the mean said, the share found right,
    # molecules of 100 in it).
    said_and_found: tuple[tuple[float, float, float, float], ...]


class ListReading(FrozenModel):
    """One list's answers on a set of molecules: how many it holds at any depth, and its score as a ranking of 25."""

    name: str
    molecules: int
    # Molecules whose true structure is anywhere in the list, however deep.
    listed: int
    mrr_at_25: float
    # Counts of molecules, not shares: the true structure first, in the first 5, in the first 25.
    hit_at_1: int
    hit_at_5: int
    hit_at_25: int


class StageStep(FrozenModel):

    reading: ListReading
    # The stage's reciprocal ranks less the previous stage's, paired by molecule; none for the first stage.
    change: PairedDifference | None
    # True structures that entered and left the first 25, and first places gained and lost, against the stage before.
    entered: int
    left: int
    first_gained: int
    first_lost: int


class StageFunnelReport(FrozenModel):
    """Where a staged pipeline holds and loses the true structure on one set of molecules."""

    molecules: int
    # The lists the first stage was made of.
    sources: list[ListReading]
    steps: list[StageStep]
    # Molecules whose true structure is in a source list or in any stage's first 25: the answer-assisted ceiling of
    # a perfect choice and order is this count over `molecules`.
    reachable: int
    # The same for the last stage's first 25 alone: the ceiling of a perfect order of the finished list.
    finished: int
    # For the reachable answers the last stage does not hold: the stage after the last one that held them (the first
    # stage when none did), and how many it lost.
    lost_at: dict[str, int]
