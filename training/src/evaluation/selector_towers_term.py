
import math
from collections.abc import Sequence

from src.candidates.datamodels import PooledCandidate, TowersTerm
from src.candidates.round_trip_place_scorer import ROUND_TRIP_PLACE_SCALE
from src.evaluation.selector_reading import ReadMolecule


def round_trip_in_towers_place(candidate: PooledCandidate) -> PooledCandidate:
    """`candidate` with `round_trip_score` times 0.05 as its `tower_score`; None without a finite score (the term
    then reads 0, as a run's place gives 0 to a molecule without a spectrum of the encoder's adducts)."""
    value = candidate.round_trip_score
    score = value * ROUND_TRIP_PLACE_SCALE if value is not None and math.isfinite(value) else None
    return candidate.model_copy(update={"tower_score": score})


def towers_term_read_molecules(
    molecules: Sequence[ReadMolecule], towers_term: TowersTerm, places_term: TowersTerm | None
) -> list[ReadMolecule]:
    """`molecules` as a selector of `towers_term` reads them, from kept pools whose `tower_score` the run's places
    filled with `places_term`'s score (None: places of two kinds). Unchanged for `none`, and when the two terms are
    one; for `round-trip` on the towers' places, every pool candidate (and the kept answer) with
    `round_trip_in_towers_place`. Raises ValueError when the pools do not hold the score the term reads: the towers'
    score of places given to the encoder, or one score of places of two kinds."""
    if towers_term == TowersTerm.NONE or towers_term == places_term:
        return list(molecules)
    if places_term is None:
        raise ValueError(
            "the run's places put the towers' score in some candidates' tower_score and the encoder's in others': "
            "only --towers-term none reads its pools"
        )
    if towers_term == TowersTerm.TOWERS:
        raise ValueError("the run's places are the encoder's: its pools hold no towers' score to read")
    read = []
    for molecule in molecules:
        kept = molecule.molecule
        pool = tuple(round_trip_in_towers_place(candidate) for candidate in kept.pool)
        answer = round_trip_in_towers_place(kept.answer) if kept.answer is not None else None
        read.append(molecule.model_copy(update={"molecule": kept.model_copy(update={"pool": pool, "answer": answer})}))
    return read


def candidates_without_round_trip(molecules: Sequence[ReadMolecule]) -> tuple[int, int]:
    """How many pool candidates of `molecules` have no finite `round_trip_score`, and how many there are."""
    values = [candidate.round_trip_score for molecule in molecules for candidate in molecule.molecule.pool]
    return sum(value is None or not math.isfinite(value) for value in values), len(values)
