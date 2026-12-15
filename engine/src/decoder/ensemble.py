
import math
from collections.abc import Sequence
from functools import lru_cache

from src.decoder.base import BaseStructureJudge, BaseStructureWriter
from src.decoder.datamodels import (
    CatalogAnalogOverride,
    EnsemblePooling,
    FormulaHypothesis,
    StructureLogProbabilities,
    WrittenStructure,
)
from src.spectra.datamodels import Spectrum

DEFAULT_RRF_K = 10.0
DEFAULT_ZIPF_C = 2.0
DEFAULT_ZIPF_ALPHA = 2.0
_ZIPF_EXACT_TERMS = 2000


@lru_cache(maxsize=64)
def zipf_infinite_z(c: float = DEFAULT_ZIPF_C, alpha: float = DEFAULT_ZIPF_ALPHA) -> float:
    """Infinite-horizon Zipf partition function `sum_{r=1..inf} (c + r)^(-alpha)` for `c > 0`, `alpha > 1`.

    Uses exact summation over the first 2,000 terms plus the 3-term Euler-Maclaurin remainder (error < 1e-14).
    Fixed across beam widths so shorter secondary-formula beams never inflate their top-1 probabilities.
    """
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError(f"zipf_c must be finite and > 0, got {c!r}")
    if not math.isfinite(alpha) or alpha <= 1.0:
        raise ValueError(f"zipf_alpha must be finite and > 1, got {alpha!r}")
    head = sum((c + r) ** (-alpha) for r in range(1, _ZIPF_EXACT_TERMS + 1))
    a = c + _ZIPF_EXACT_TERMS + 1.0
    tail = (a ** (1.0 - alpha)) / (alpha - 1.0) + 0.5 * (a ** (-alpha)) + (alpha / 12.0) * (a ** (-alpha - 1.0))
    return head + tail


def zipf_calibrated(
    structures: Sequence[WrittenStructure],
    *,
    c: float = DEFAULT_ZIPF_C,
    alpha: float = DEFAULT_ZIPF_ALPHA,
) -> list[WrittenStructure]:
    """Map one formula's finished structures to fixed-horizon Zipf conditional log-probabilities.

    For `EnsembleWrittenStructure`, computes each member's 1-based rank `r_m` and returns the mixture
    `log(mean_m((c + r_m)^(-alpha) / Z_inf(c, alpha)))` (missing members count 0), preserving exact
    two-copies-of-one-writer invariance and sharpness invariance. For a single writer, maps 1-based rank `r`
    to `log((c + r)^(-alpha) / Z_inf(c, alpha))`.
    """
    if not structures:
        return []
    z = zipf_infinite_z(c, alpha)
    log_z = math.log(z)
    if all(isinstance(structure, EnsembleWrittenStructure) for structure in structures):
        ensemble_items = [structure for structure in structures if isinstance(structure, EnsembleWrittenStructure)]
        member_count = len(ensemble_items[0].members)
        values: dict[str, list[float | None]] = {}
        for item in ensemble_items:
            row = values.setdefault(item.smiles, [None] * member_count)
            for member, score in enumerate(item.members):
                if score is not None and (row[member] is None or score > row[member]):
                    row[member] = score
        ranks = _member_ranks(values, member_count)
        calibrated: list[WrittenStructure] = []
        for smiles, row in values.items():
            prob = sum(((c + r) ** (-alpha)) / z for r in ranks[smiles] if r is not None) / member_count
            calibrated.append(
                EnsembleWrittenStructure(smiles=smiles, log_probability=math.log(prob), members=tuple(row))
            )
        return sorted(calibrated, key=lambda structure: -structure.log_probability)
    best: dict[str, float] = {}
    for structure in structures:
        if structure.smiles not in best or structure.log_probability > best[structure.smiles]:
            best[structure.smiles] = structure.log_probability
    ordered = sorted(best.items(), key=lambda item: -item[1])
    return [
        WrittenStructure(smiles=smiles, log_probability=-alpha * math.log(c + rank) - log_z)
        for rank, (smiles, _) in enumerate(ordered, start=1)
    ]


class EnsembleWrittenStructure(WrittenStructure):
    """A structure the ensemble wrote: `log_probability` is the members' mixture (`mixture_log_probability`)."""

    # Each member's log-probability of writing it (its beam's best), in the members' order; None for a member whose
    # beam did not finish it.
    members: tuple[float | None, ...]


def mixture_log_probability(values: Sequence[float | None]) -> float:
    """The log of the mean of the members' probabilities, a member without a value (None) counting 0. Raises
    ValueError when no member has one. Example: -2.0 and None give -2.69; -2.0 and -2.0 give -2.0."""
    finite = [value for value in values if value is not None]
    if not finite:
        raise ValueError("no member wrote the structure")
    top = max(finite)
    return top + math.log(sum(math.exp(value - top) for value in finite) / len(values))


def _normalized_member_scores(
    values: dict[str, list[float | None]], member_count: int, temperature: float
) -> dict[str, list[float | None]]:
    """Per-member temperature-scaled log-softmax over each member's finished structures so every member sums to 1."""
    normalized: dict[str, list[float | None]] = {smiles: [None] * member_count for smiles in values}
    for member in range(member_count):
        present = [(smiles, row[member] / temperature) for smiles, row in values.items() if row[member] is not None]
        if not present:
            continue
        top = max(score for _, score in present)
        log_z = top + math.log(sum(math.exp(score - top) for _, score in present))
        for smiles, score in present:
            normalized[smiles][member] = score - log_z
    return normalized


def _member_ranks(values: dict[str, list[float | None]], member_count: int) -> dict[str, list[int | None]]:
    """1-based rank of each finished structure within each member's own beam (None if not finished by that member)."""
    ranks: dict[str, list[int | None]] = {smiles: [None] * member_count for smiles in values}
    for member in range(member_count):
        ordered = sorted(
            ((smiles, row[member]) for smiles, row in values.items() if row[member] is not None),
            key=lambda item: -item[1],
        )
        for rank, (smiles, _) in enumerate(ordered, start=1):
            ranks[smiles][member] = rank
    return ranks


def pooled_written(
    lists: Sequence[Sequence[WrittenStructure]],
    *,
    pooling: EnsemblePooling | None = None,
    temperature: float | None = None,
    rrf_k: float | None = None,
) -> list[EnsembleWrittenStructure]:
    """The members' structures of one formula (one list a member, in the members' order), one a canonical SMILES at
    each member's best log-probability, pooled according to `pooling` (None / `mixture` = exact probability mixture;
    `normalized` = per-member temperature-scaled log-softmax before mixture; `rank` = reciprocal rank fusion; `union` =
    round-robin union-before-cut); the most probable first, ties in first-seen member order."""
    member_count = len(lists)
    values: dict[str, list[float | None]] = {}
    for member, structures in enumerate(lists):
        for structure in structures:
            row = values.setdefault(structure.smiles, [None] * member_count)
            if row[member] is None or structure.log_probability > row[member]:
                row[member] = structure.log_probability
    mode = EnsemblePooling.MIXTURE if pooling is None else pooling
    if mode == EnsemblePooling.MIXTURE:
        pooled = [
            EnsembleWrittenStructure(smiles=smiles, log_probability=mixture_log_probability(row), members=tuple(row))
            for smiles, row in values.items()
        ]
    elif mode == EnsemblePooling.NORMALIZED:
        temp = 1.0 if temperature is None else temperature
        normalized = _normalized_member_scores(values, member_count, temp)
        pooled = [
            EnsembleWrittenStructure(
                smiles=smiles,
                log_probability=mixture_log_probability(normalized[smiles]),
                members=tuple(row),
            )
            for smiles, row in values.items()
        ]
    elif mode == EnsemblePooling.RANK:
        k = DEFAULT_RRF_K if rrf_k is None else rrf_k
        ranks = _member_ranks(values, member_count)
        pooled = [
            EnsembleWrittenStructure(
                smiles=smiles,
                log_probability=math.log(sum(1.0 / (k + r) for r in ranks[smiles] if r is not None) / member_count),
                members=tuple(row),
            )
            for smiles, row in values.items()
        ]
    elif mode == EnsemblePooling.UNION:
        ranks = _member_ranks(values, member_count)
        miss_rank = max((len(member_list) for member_list in lists), default=0) + 1
        pooled = []
        for smiles, row in values.items():
            member_ranks = ranks[smiles]
            best_rank = min(r for r in member_ranks if r is not None)
            mean_rank = sum(miss_rank if r is None else r for r in member_ranks) / member_count
            pooled.append(
                EnsembleWrittenStructure(
                    smiles=smiles,
                    log_probability=-float(best_rank) - 1e-4 * mean_rank,
                    members=tuple(row),
                )
            )
    else:
        raise ValueError(f"unknown ensemble pooling mode: {mode!r}")
    return sorted(pooled, key=lambda structure: -structure.log_probability)


def member_written(written: Sequence[Sequence[EnsembleWrittenStructure]], member: int) -> list[list[WrittenStructure]]:
    """What member `member` alone wrote for each formula of `written` (the ensemble's lists): its structures at its
    own log-probability, the most probable first (a tie in the ensemble's order)."""
    return [
        sorted(
            (
                WrittenStructure(smiles=structure.smiles, log_probability=structure.members[member])
                for structure in structures
                if structure.members[member] is not None
            ),
            key=lambda structure: -structure.log_probability,
        )
        for structures in written
    ]


class EnsembleStructureWriter(BaseStructureWriter):
    """Writes with every member and pools their structures by the mixture (`pooled_written`). `names`: the members'
    releases, in their order, for the trace's lists (`writer-list:NAME`)."""

    def __init__(
        self,
        members: Sequence[BaseStructureWriter],
        names: Sequence[str],
        *,
        pooling: EnsemblePooling | None = None,
        temperature: float | None = None,
        rrf_k: float | None = None,
    ):
        if len(members) < 2 or len(members) != len(names):
            raise ValueError("an ensemble of writers has at least two members, each with its release's name")
        self.members = tuple(members)
        self.names = tuple(names)
        self.pooling = pooling
        self.temperature = temperature
        self.rrf_k = rrf_k

    def written(self, spectra: Sequence[Spectrum], formula: FormulaHypothesis) -> list[WrittenStructure]:
        return self.written_for_hypotheses(spectra, [formula])[0]

    def written_for_hypotheses(
        self,
        spectra: Sequence[Spectrum],
        hypotheses: Sequence[FormulaHypothesis],
        *,
        catalog_override: CatalogAnalogOverride | None = None,
        beam_widths: Sequence[int] | None = None,
    ) -> list[list[WrittenStructure]]:
        """Each member reads the spectra once for all `hypotheses`, as it does alone."""
        if beam_widths is not None:
            if len(beam_widths) != len(hypotheses):
                raise ValueError("beam_widths must match hypotheses in length")
            if any(width < 1 for width in beam_widths):
                raise ValueError("every beam width must be at least 1")
        by_member = []
        for member in self.members:
            kwargs: dict = {}
            if catalog_override is not None and getattr(member, "analog_retriever", None) is not None:
                kwargs["catalog_override"] = catalog_override
            if beam_widths is not None:
                kwargs["beam_widths"] = beam_widths
            by_member.append(member.written_for_hypotheses(spectra, hypotheses, **kwargs))
        return [
            pooled_written(
                [lists[place] for lists in by_member],
                pooling=self.pooling,
                temperature=self.temperature,
                rrf_k=self.rrf_k,
            )
            for place in range(len(hypotheses))
        ]


class EnsembleStructureJudge(BaseStructureJudge):
    """Judges every structure with every member; each answer is the members' mean, None when a member has none."""

    def __init__(self, members: Sequence[BaseStructureJudge]):
        if len(members) < 2:
            raise ValueError("an ensemble of judges has at least two members")
        self.members = tuple(members)

    def log_probabilities(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> StructureLogProbabilities:
        answers = [member.log_probabilities(spectra, structures) for member in self.members]
        return StructureLogProbabilities(
            given_spectra=_means([answer.given_spectra for answer in answers]),
            given_formula=_means([answer.given_formula for answer in answers]),
        )


def _means(columns: Sequence[Sequence[float | None]]) -> tuple[float | None, ...]:
    """Each structure's mean over the members' answers (one sequence a member); None where any member has none."""
    return tuple(
        None if any(value is None for value in values) else sum(values) / len(values)
        for values in zip(*columns, strict=True)
    )
