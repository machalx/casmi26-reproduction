
import math
from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np
from pydantic import ConfigDict

from src.candidates.datamodels import PooledCandidate
from src.chem.adduct import TEST_ADDUCTS
from src.chem.formula import smiles_formula
from src.common.datamodels import FrozenModel
from src.spectra.datamodels import Spectrum


# a second opinion that read the first one's score would be its echo.
CANDIDATE_COLUMNS = (
    "library_score",
    "analog_score",
    "neighbour_match",
    "fingerprint_score",
    "fingerprint_network_score",
    "fingerprint_separation_score",
    "tower_score",
    "generated_tower_score",
    "graph_score",
    "joint_score",
    "fragment_explanation",
    "decoder_score",
    "decoder_formula_score",
    "documentation",
    "natural_likeness",
)
# The precursor's mass error, signed and absolute. Named but not in `TABLE_RANKER_COLUMNS_V1`: project rules forbid
# reading the precursor mass error on the exam's public splits (their libraries store a computed precursor), and the
# cells `t1` and `t2-coconut` are drawn from them.
MASS_ERROR_COLUMN = "mass_error_ppm"
ABS_MASS_ERROR_COLUMN = "abs_mass_error_ppm"
LOWER_IS_BETTER = frozenset({ABS_MASS_ERROR_COLUMN})
FORMS = ("missing", "rank", "gap", "z", "formula_rank", "formula_gap", "formula_z", "top")

POOL_PREFIX = "pool:"
POOL_STATISTICS = tuple(
    f"{POOL_PREFIX}{name}"
    for name in (
        "log_candidates",
        "formulas",
        "formula_share",
        "spectra",
        "positive_spectra",
        "negative_spectra",
        "neutral_mass",
        "mean_log_peaks",
        "best_library",
        "best_analog",
        "best_separation",
        "separation_entropy",
    )
)
AGREE_PREFIX = "agree:"
AGREEMENT = tuple(
    f"{AGREE_PREFIX}{name}"
    for name in (
        "worst_rank",
        "best_rank",
        "rank_spread",
        "judges_first",
        "library_x_separation",
        "analog_x_separation",
    )
)
# The judges whose ranks the agreement reads (their `model_views`, our judges): the towers, the separation score, the
# fragment generator's match (`fragment_explanation` when the fragment judge is the generator), the analog evidence
# and the library.
AGREEMENT_JUDGES = (
    "tower_score",
    "fingerprint_separation_score",
    "fragment_explanation",
    "analog_score",
    "library_score",
)
ORIGIN_PREFIX = "origin:"
# Whether the run's spectral library scored the candidate at all: it has reference spectra that resemble the
# molecule's. The spec's other three flags (COCONUT holds it, an added table holds it, how many reference spectra it
# has) are not columns: a kept pool does not carry them, and read from the whole training file or the structure

ORIGIN = (f"{ORIGIN_PREFIX}library",)


def column_forms(column: str) -> tuple[str, ...]:
    """The value of `column` and its eight forms: `tower_score`, `tower_score:missing`, ..., `tower_score:top`."""
    return (column, *(f"{column}:{form}" for form in FORMS))



# pool's statistics and the agreement. 153 names.
TABLE_RANKER_COLUMNS_V1 = (
    *(name for column in CANDIDATE_COLUMNS for name in column_forms(column)),
    *POOL_STATISTICS,
    *AGREEMENT,
)


class PoolFacts(FrozenModel):
    """What the pool's statistics read of the molecule beside its pool: its spectra, by count and polarity, its
    neutral mass and its peaks. `PoolFacts()` knows nothing: those statistics are NaN."""

    spectra: int = 0
    positive_spectra: int = 0
    negative_spectra: int = 0
    # The median over its spectra of the neutral mass their precursor and adduct give, in Da; None with no spectrum
    # of a known adduct.
    neutral_mass: float | None = None
    # The mean over its spectra of the natural logarithm of one plus the peak count.
    mean_log_peaks: float | None = None

    @classmethod
    def of_spectra(cls, spectra: Sequence[Spectrum]) -> "PoolFacts":
        """The facts of a molecule's spectra. A spectrum of an adduct the test does not use counts by its sign alone.

        Example: two `[M+H]+` spectra at 303.0499 with 12 and 30 peaks give a neutral mass of 302.0426, two positive
        spectra and a mean log peak count of (ln 13 + ln 31) / 2 = 3.00."""
        masses = [TEST_ADDUCTS[s.adduct].neutral_mass(s.precursor_mz) for s in spectra if s.adduct in TEST_ADDUCTS]
        positive = sum(s.adduct.endswith("+") for s in spectra)
        negative = sum(s.adduct.endswith("-") for s in spectra)
        return cls(
            spectra=len(spectra),
            positive_spectra=positive,
            negative_spectra=negative,
            neutral_mass=float(np.median(masses)) if masses else None,
            mean_log_peaks=float(np.mean([math.log1p(len(s.mzs)) for s in spectra])) if spectra else None,
        )


# A molecule whose spectra are not known: its spectra's statistics are NaN.
NO_FACTS = PoolFacts()


class PoolColumns(FrozenModel):
    """A pool as a named matrix: a row a candidate in the pool's order, a column a name."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    names: tuple[str, ...]
    # [candidates, names], float32; NaN for a candidate's missing value.
    values: np.ndarray
    structure_keys: tuple[str, ...]

    def column(self, name: str) -> np.ndarray:
        return self.values[:, self.names.index(name)]


@lru_cache(maxsize=500_000)
def candidate_formula(smiles: str) -> str | None:
    """The molecular formula a candidate's formula group is named by; None when RDKit cannot read the SMILES."""
    return smiles_formula(smiles)


def pool_columns(
    pool: Sequence[PooledCandidate],
    names: Sequence[str],
    facts: PoolFacts = NO_FACTS,
    formula_of: Callable[[str], str | None] = candidate_formula,
) -> PoolColumns:
    """The columns `names` of every candidate of `pool`, each form over `pool` as given: the table ranker passes its
    table candidates alone. Raises ValueError for a name no column or statistic has."""
    reader = _PoolReader(pool, facts, formula_of)
    values = np.empty((len(pool), len(names)), dtype=np.float32)
    for position, name in enumerate(names):
        values[:, position] = reader.column(name)
    return PoolColumns(
        names=tuple(names), values=values, structure_keys=tuple(candidate.structure_key for candidate in pool)
    )


def forms_of(values: np.ndarray, groups: np.ndarray, lower_is_better: bool = False) -> dict[str, np.ndarray]:
    """The eight forms of one column's `values` (NaN for missing) over a pool whose formula groups are `groups` (one
    integer a candidate): what `pool_columns` gives a judge's column, and an added column read before it is built
    (`table-ranker validate --extra-columns`)."""
    values = np.asarray(values, dtype=np.float64)
    missing = np.isnan(values)
    oriented = -values if lower_is_better else values
    rank, gap, z = _relative(oriented, missing)
    formula_rank, formula_gap, formula_z = np.zeros_like(rank), np.zeros_like(rank), np.zeros_like(rank)
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        formula_rank[members], formula_gap[members], formula_z[members] = _relative(oriented[members], missing[members])
    top = (~missing & (gap == 0.0)).astype(np.float64)
    return {
        "missing": missing.astype(np.float64),
        "rank": rank,
        "gap": gap,
        "z": z,
        "formula_rank": formula_rank,
        "formula_gap": formula_gap,
        "formula_z": formula_z,
        "top": top,
    }


def _relative(values: np.ndarray, missing: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rank (0 best, 1 last, a tie the better place, missing last), gap to the best and z of `values` (higher is
    better) over their own candidates."""
    count = len(values)
    rank = np.ones(count) if count > 1 else np.zeros(count)
    gap, z = np.zeros(count), np.zeros(count)
    present = ~missing
    if not present.any():
        return rank, gap, z
    known = values[present]
    descending = np.sort(known)[::-1]
    # The number of present values strictly better than each.
    better = np.searchsorted(-descending, -known, side="left")
    rank[present] = better / (count - 1) if count > 1 else 0.0
    gap[present] = known - descending[0]
    spread = known.std()
    if len(known) > 1 and spread > 0:
        z[present] = (known - known.mean()) / spread
    return rank, gap, z


class _PoolReader:
    """Computes the named columns of one pool, each column's forms once."""

    def __init__(self, pool: Sequence[PooledCandidate], facts: PoolFacts, formula_of: Callable[[str], str | None]):
        self.pool = pool
        self.facts = facts
        formulas = [formula_of(candidate.smiles) for candidate in pool]
        # A candidate without a formula is a group of its own.
        labels = [formula if formula is not None else f"#{place}" for place, formula in enumerate(formulas)]
        _, self.groups, self.group_sizes = np.unique(labels, return_inverse=True, return_counts=True)
        self._forms: dict[str, dict[str, np.ndarray]] = {}
        self._raw: dict[str, np.ndarray] = {}

    def raw(self, column: str) -> np.ndarray:
        if column not in self._raw:
            if column == ABS_MASS_ERROR_COLUMN:
                values = [abs(candidate.mass_error_ppm) for candidate in self.pool]
            elif column == MASS_ERROR_COLUMN or column in CANDIDATE_COLUMNS:
                values = [getattr(candidate, column) for candidate in self.pool]
            else:
                raise ValueError(f"no pool column {column!r}")
            self._raw[column] = np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)
        return self._raw[column]

    def forms(self, column: str) -> dict[str, np.ndarray]:
        if column not in self._forms:
            self._forms[column] = forms_of(self.raw(column), self.groups, column in LOWER_IS_BETTER)
        return self._forms[column]

    def column(self, name: str) -> np.ndarray:
        if name == f"{POOL_PREFIX}formula_share":
            # The share of the pool that has this candidate's formula.
            return self.group_sizes[self.groups] / max(len(self.pool), 1)
        if name.startswith(POOL_PREFIX):
            return np.full(len(self.pool), self._statistic(name.removeprefix(POOL_PREFIX)))
        if name.startswith(AGREE_PREFIX):
            return self._agreement(name.removeprefix(AGREE_PREFIX))
        if name.startswith(ORIGIN_PREFIX):
            if name != ORIGIN[0]:
                raise ValueError(f"no pool column {name!r}")
            return 1.0 - self.forms("library_score")["missing"]
        column, _, form = name.partition(":")
        if not form:
            return self.raw(column)
        if form not in FORMS:
            raise ValueError(f"no form {form!r} of a pool column: one of {', '.join(FORMS)}")
        return self.forms(column)[form]

    def _statistic(self, name: str) -> float:
        facts, count = self.facts, len(self.pool)
        best = {
            "best_library": "library_score",
            "best_analog": "analog_score",
            "best_separation": "fingerprint_separation_score",
        }
        if name in best:
            values = self.raw(best[name])
            return float(np.nanmax(values)) if not np.isnan(values).all() else np.nan
        simple = {
            "log_candidates": math.log(count) if count else np.nan,
            "formulas": float(len(self.group_sizes)),
            "spectra": float(facts.spectra),
            "positive_spectra": float(facts.positive_spectra),
            "negative_spectra": float(facts.negative_spectra),
            "neutral_mass": facts.neutral_mass / 1000.0 if facts.neutral_mass is not None else np.nan,
            "mean_log_peaks": facts.mean_log_peaks if facts.mean_log_peaks is not None else np.nan,
        }
        if name in simple:
            return float(simple[name])
        if name == "separation_entropy":
            values = self.raw("fingerprint_separation_score")
            known = values[~np.isnan(values)]
            if not len(known):
                return np.nan
            shares = np.exp(known - known.max())
            shares /= shares.sum()
            return float(-(shares * np.log(np.clip(shares, 1e-300, None))).sum())
        raise ValueError(f"no pool statistic {POOL_PREFIX}{name}")

    def _agreement(self, name: str) -> np.ndarray:
        if name == "library_x_separation" or name == "analog_x_separation":
            judge = "library_score" if name.startswith("library") else "analog_score"
            values = np.nan_to_num(self.raw(judge), nan=0.0)
            return values * (1.0 - self.forms("fingerprint_separation_score")["rank"])
        ranks = np.stack([self.forms(judge)["rank"] for judge in AGREEMENT_JUDGES], axis=1)
        present = np.stack([self.forms(judge)["missing"] == 0 for judge in AGREEMENT_JUDGES], axis=1)
        held = present.sum(axis=1)
        if name == "worst_rank":
            return np.where(held > 0, np.where(present, ranks, -np.inf).max(axis=1), 1.0)
        if name == "best_rank":
            return np.where(held > 0, np.where(present, ranks, np.inf).min(axis=1), 1.0)
        if name == "rank_spread":
            spread = np.zeros(len(self.pool))
            for row in np.flatnonzero(held > 1):
                spread[row] = ranks[row, present[row]].std()
            return spread
        if name == "judges_first":
            return ((ranks == 0.0) & present).sum(axis=1).astype(np.float64)
        raise ValueError(f"no agreement column {AGREE_PREFIX}{name}")
