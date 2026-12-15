
from collections.abc import Sequence
from enum import StrEnum

from src.candidates.datamodels import PooledCandidate
from src.evaluation.selector_reading import ReadMolecule


class AnalogTerm(StrEnum):
    """What the selector's analog term reads."""


    ANALOG = "analog"
    # A reader's analog evidence (`analogs readers`) in its place.
    READER = "reader"


def reader_in_analog_place(candidate: PooledCandidate) -> PooledCandidate:
    """`candidate` with `reader_analog_score` as its `analog_score` (None, read as 0, where the column has none)."""
    return candidate.model_copy(update={"analog_score": candidate.reader_analog_score})


def analog_term_read_molecules(molecules: Sequence[ReadMolecule], analog_term: AnalogTerm) -> list[ReadMolecule]:
    """`molecules` as a selector of `analog_term` reads them: unchanged for `analog`; for `reader`, every pool
    candidate and the kept answer with `reader_in_analog_place`."""
    if analog_term == AnalogTerm.ANALOG:
        return list(molecules)
    read = []
    for molecule in molecules:
        kept = molecule.molecule
        pool = tuple(reader_in_analog_place(candidate) for candidate in kept.pool)
        answer = reader_in_analog_place(kept.answer) if kept.answer is not None else None
        read.append(molecule.model_copy(update={"molecule": kept.model_copy(update={"pool": pool, "answer": answer})}))
    return read


def candidates_without_reader(molecules: Sequence[ReadMolecule]) -> tuple[int, int]:
    """How many pool candidates of `molecules` have no `reader_analog_score`, and how many there are."""
    values = [candidate.reader_analog_score for molecule in molecules for candidate in molecule.molecule.pool]
    return sum(value is None for value in values), len(values)
