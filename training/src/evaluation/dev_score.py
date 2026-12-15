
from collections.abc import Mapping
from fractions import Fraction

from src.evaluation.validation_split import TYPICAL_COVERAGE_SPLIT, NoveltyProtocol

DEFAULT_WEIGHTS = "1/3,1/3,1/3"
# The split whose MRR@25 is each protocol's term of the dev score.
DEV_SCORE_SPLITS = {
    NoveltyProtocol.P1: TYPICAL_COVERAGE_SPLIT,
    NoveltyProtocol.P2: NoveltyProtocol.P2.value,
    NoveltyProtocol.P3: NoveltyProtocol.P3.value,
}


def parse_weights(text: str) -> dict[NoveltyProtocol, float]:
    """`text` as the weights of P1, P2 and P3, comma separated, as decimals or fractions: `1/3,1/3,1/3` or
    `0.5,0.3,0.2`. Raises ValueError unless there are three, none negative, summing to 1."""
    weights = [Fraction(part.strip()) for part in text.split(",")]
    if len(weights) != len(NoveltyProtocol):
        raise ValueError(f"expected {len(NoveltyProtocol)} weights (P1, P2, P3), got {len(weights)}: {text!r}")
    if any(weight < 0 for weight in weights) or sum(weights) != 1:
        raise ValueError(f"weights must be non-negative and sum to 1, got {text!r}")
    return {protocol: float(weight) for protocol, weight in zip(NoveltyProtocol, weights, strict=True)}


def dev_score(mrr_by_protocol: Mapping[NoveltyProtocol, float], weights: Mapping[NoveltyProtocol, float]) -> float:
    """The weighted mean of the protocols' MRR@25. Raises ValueError when a protocol's score is missing."""
    missing = [protocol for protocol in NoveltyProtocol if protocol not in mrr_by_protocol]
    if missing:
        raise ValueError(f"the dev score needs every protocol; missing {[protocol.value for protocol in missing]}")
    return sum(weights[protocol] * mrr_by_protocol[protocol] for protocol in NoveltyProtocol)
