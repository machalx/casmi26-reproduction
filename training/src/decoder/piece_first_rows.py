
from collections import Counter
from collections.abc import Collection, Sequence

import numpy as np
import torch
from pydantic import ConfigDict

from src.chem.fragment_crossover import anchored_cuts
from src.common.datamodels import FrozenModel
from src.decoder.action_limiter import Connection, atom_kinds_of, walk_true_path
from src.decoder.completion_starts import piece_first_spelling, piece_first_start
from src.decoder.datamodels import FormulaHypothesis
from src.decoder.structure_tokens import END_TOKEN, START_TOKEN, StructureDescription
from src.decoder.trainer import GIVEN

TOKENS = "tokens"
# Why a piece of a structure gets no row in a table, and that it got one.
KEPT = "kept"
NO_START = "no spelling of the piece ends on its attachment atom"
READS_BACK_OTHERWISE = "the spelling does not read back as the structure"
UNKNOWN_TOKEN_IN_SPELLING = "a token outside the decoder's vocabulary"
TOO_LONG = "more tokens than the decoder reads"
LIMITER_REFUSES = "the action limiter refuses it"


class PieceFirstSpeller:
    """Spells a structure's pieces piece-first as the token numbers one decoder is trained on, and says why a piece
    is left out. A spelling is kept only when the decoder could write it at the test: every token is in its
    vocabulary, it is within its length, and the action limiter with every rule and the decoder's table of
    connections lets every token and the end pass (`walk_true_path`)."""

    def __init__(self, vocabulary: Sequence[str], connections: Collection[Connection], max_tokens: int):
        self.number_of = {token: number for number, token in enumerate(vocabulary)}
        self.atom_kinds = atom_kinds_of(vocabulary)
        self.connections = frozenset(connections)
        self.max_tokens = max_tokens

    def spellings(self, description: StructureDescription) -> tuple[list[tuple[list[int], int]], Counter[str]]:
        """The kept spellings of a structure, each its token numbers (the start token, the tokens, the end token)
        and its piece's token count, in the order of `anchored_cuts`; and the count of its pieces by what became of
        them (`KEPT` or a reason)."""
        kept: list[tuple[list[int], int]] = []
        counts: Counter[str] = Counter()
        formula = FormulaHypothesis.of_structure(description.smiles)
        for piece, rest in anchored_cuts(description.smiles):
            if piece_first_start(piece) is None:
                counts[NO_START] += 1
                continue
            spelling = piece_first_spelling(description.smiles, piece, rest)
            if spelling is None:
                counts[READS_BACK_OTHERWISE] += 1
            elif any(token not in self.number_of for token in spelling.tokens):
                counts[UNKNOWN_TOKEN_IN_SPELLING] += 1
            elif len(spelling.tokens) > self.max_tokens:
                counts[TOO_LONG] += 1
            elif (walk := walk_true_path(spelling.tokens, formula, self.atom_kinds, self.connections)).refusal:
                counts[f"{LIMITER_REFUSES}: {walk.refusal}"] += 1
            else:
                counts[KEPT] += 1
                numbers = [START_TOKEN, *(self.number_of[token] for token in spelling.tokens), END_TOKEN]
                kept.append((numbers, spelling.start_length))
        return kept, counts


class PieceFirstTable(FrozenModel):
    """Every piece-first spelling of some structures. Structure s has the spellings `structure_ends[s - 1]` up to
    `structure_ends[s]`; spelling p has the tokens `tokens[spelling_ends[p - 1] : spelling_ends[p]]` (the start
    token, the spelling's token numbers, the end token) of which the first `start_lengths[p]` after the start token
    are the piece."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tokens: np.ndarray
    spelling_ends: np.ndarray
    start_lengths: np.ndarray
    structure_ends: np.ndarray

    @property
    def structures(self) -> int:
        return len(self.structure_ends)

    @property
    def spellings(self) -> int:
        return len(self.spelling_ends)

    def spelling_range(self, structures: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The first spelling of each of `structures` and how many it has; none (0) for a structure of -1."""
        known = structures >= 0
        safe = np.where(known, structures, 0)
        ends = np.asarray(self.structure_ends)[safe]
        firsts = np.where(safe > 0, np.asarray(self.structure_ends)[np.maximum(safe - 1, 0)], 0)
        return firsts, np.where(known, ends - firsts, 0)

    def spelling(self, place: int) -> tuple[np.ndarray, int]:
        """The tokens of spelling `place` (the start and end tokens included) and its piece's token count."""
        first = int(self.spelling_ends[place - 1]) if place else 0
        return np.asarray(self.tokens[first : int(self.spelling_ends[place])]), int(self.start_lengths[place])


class PieceFirstRows(FrozenModel):
    """The table as one training reads it: the table's structure of each row of the measured structures
    (`MeasuredPairs.structures`) and of each row of the corpus, -1 for a structure the table does not hold (it has
    no piece, or the table's gates left it out)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    table: PieceFirstTable
    measured_structures: np.ndarray
    corpus_structures: np.ndarray


class PieceFirstDrawer:
    """Spells a share of a step's rows piece-first. Each row is drawn on its own: with the chance `share` it takes
    one of its structure's spellings, each as likely; a row whose structure the table lacks keeps its canonical
    spelling. The draws come from `generator` alone, so the trainer's other draws are what they are without it."""

    def __init__(self, table: PieceFirstTable, share: float, generator: torch.Generator, device: torch.device):
        if not 0.0 < share <= 1.0:
            raise ValueError("the share of piece-first rows is above 0 and at most 1")
        self.table = table
        self.share = share
        self.generator = generator
        self.device = device
        # Rows drawn piece-first and rows offered, since the last `counts_since`: the share the log reports.
        self._respelled = 0
        self._offered = 0

    def state(self) -> torch.Tensor:
        """What a checkpoint keeps of the drawer: its random state."""
        return self.generator.get_state()

    def restore(self, state: torch.Tensor) -> None:
        self.generator.set_state(state)

    def counts_since(self) -> tuple[int, int]:
        """The rows spelled piece-first and the rows offered since the last call."""
        counts = (self._respelled, self._offered)
        self._respelled = self._offered = 0
        return counts

    def respelled(self, batch: dict[str, torch.Tensor], structures: np.ndarray) -> dict[str, torch.Tensor]:
        """`batch` (one row a structure: `tokens` and what else a loss reads) with the drawn rows spelled piece-first
        and `given`, each row's count of tokens the loss leaves out: the piece's for a row drawn, 0 for the others.
        `structures`: the table's structure of each row, -1 for none. Two numbers are drawn for every row, whatever
        its structure, so the random state after a step depends on the step's size alone."""
        count = len(structures)
        chances = torch.rand(count, generator=self.generator).numpy()
        picks = torch.rand(count, generator=self.generator).numpy()
        firsts, spellings = self.table.spelling_range(np.asarray(structures, dtype=np.int64))
        drawn = np.flatnonzero((chances < self.share) & (spellings > 0))
        self._offered += count
        self._respelled += len(drawn)
        tokens = batch[TOKENS]
        given = torch.zeros(count, dtype=torch.long, device=tokens.device)
        if len(drawn):
            width = tokens.shape[1]
            rows = np.zeros((len(drawn), width), dtype=np.int64)
            lengths = np.zeros(len(drawn), dtype=np.int64)
            # A pick of exactly 1.0 never comes from `torch.rand`; the minimum guards a rounding all the same.
            chosen = firsts[drawn] + np.minimum(
                (picks[drawn] * spellings[drawn]).astype(np.int64), spellings[drawn] - 1
            )
            for place, spelling in enumerate(chosen):
                numbers, lengths[place] = self.table.spelling(int(spelling))
                if len(numbers) > width:
                    raise ValueError(f"a spelling of {len(numbers)} tokens in rows of {width}")
                rows[place, : len(numbers)] = numbers
            index = torch.as_tensor(drawn, device=tokens.device)
            tokens = tokens.clone()
            tokens[index] = torch.as_tensor(rows, device=tokens.device).to(tokens.dtype)
            given[index] = torch.as_tensor(lengths, device=tokens.device)
        return {**batch, TOKENS: tokens, GIVEN: given}
