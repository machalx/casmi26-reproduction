
import logging
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from src.chem.formula import formula_slots
from src.common.datamodels import FrozenModel
from src.forward.forward_scorer import ForwardMatchScorer
from src.glmr.retrieval import conservative_isomer_order
from src.spectra.datamodels import Spectrum, SpectrumPreprocessingConfig
from src.spectra.preprocessing import SpectrumPreprocessor

logger = logging.getLogger(__name__)

# The molecules whose candidates' features are made at once, then forgotten (about 50 KB a candidate).
VOTE_CHUNK = 40
# The judge's weight: S93's served form, and the equal form registered as a diagnostic (B 1, the judge 1).
S93_WEIGHT, EQUAL_WEIGHT = 0.25, 1.0


def query_scans(raw: Iterable[Spectrum]) -> list[Spectrum]:
    """A molecule's scans as the judge reads them: the profile's default cleaning (S70's), their acquisition kept.
    A scan without a peak is left out."""
    preprocessor = SpectrumPreprocessor(SpectrumPreprocessingConfig())
    return [preprocessor.preprocess(spectrum) for spectrum in raw if len(spectrum.mzs)]


def judge_order(members: Sequence[str], scores: Sequence[float]) -> list[str]:
    """`members` by the judge's score, highest first; a tie keeps B's order.

    Example: B's order a, b, c scored 0.2, 0.5, 0.2 gives b, a, c."""
    if len(members) != len(scores):
        raise ValueError("a score for each candidate")
    order = sorted(range(len(members)), key=lambda index: -float(scores[index]))
    return [members[index] for index in order]


def formula_seat_vote(
    listed: Sequence[str], scores: Mapping[str, float], judge_weight: float = S93_WEIGHT
) -> tuple[list[str], int]:
    """`listed` (B's order) with each formula's seats ordered by S93's vote of B's order and the judge's (the judge's
    place weighing `judge_weight`); and the formula groups that voted (two or more scored candidates). A candidate
    without a finite score keeps its seat.

    Example: a list of one formula's three candidates, the judge's scores 0.1, 0.2, 0.3: the judge reverses them, and
    the weights 0.25 + 0.0417, 0.20 + 0.05 and 0.1667 + 0.0625 keep B's order."""
    if len(set(listed)) != len(listed):
        raise ValueError("a list names a candidate twice")
    voted, groups = list(listed), 0
    for seats in formula_slots(listed):
        scored = [int(seat) for seat in seats if np.isfinite(scores.get(listed[seat], np.nan))]
        if len(scored) < 2:
            continue
        members = [listed[seat] for seat in scored]
        ranked = judge_order(members, [scores[smiles] for smiles in members])
        joined = conservative_isomer_order(members, ranked, judge_weight=judge_weight)
        for seat, smiles in zip(scored, joined, strict=True):
            voted[seat] = smiles
        groups += 1
    return voted, groups


def member_scores(scorer: ForwardMatchScorer, scans: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
    """One generator's forward score of each structure from `scans`: NaN for a structure it generates no spectrum
    of, and NaN for all when no scan can vote (no scan of its adducts with peaks left)."""
    values, evidence = scorer.explained_by_peak(scans, structures)
    if values is None or evidence is None:
        return np.full(len(structures), np.nan)
    return np.where(evidence.generated, values, np.nan)


def mean_scores(by_member: Sequence[np.ndarray]) -> np.ndarray:
    """The ensemble's score (arm E2's first form): the mean of the members' scores, NaN where a member has none."""
    if not by_member:
        raise ValueError("a judge has at least one generator")
    return np.mean(np.stack([np.asarray(values, dtype=np.float64) for values in by_member]), axis=0)


class VoteReceipt(FrozenModel):
    """What a served vote did, for the run's receipt."""

    molecules: int
    # Molecules with a scan of the generators' adducts and two or more candidates.
    judged: int
    # Formula groups in which two or more candidates were scored.
    groups: int
    # Lists whose order changed.
    changed: int
    # Molecules whose scoring raised: they keep B's order (the message is logged).
    failed: int


class GeneratorVote:
    """The served vote: one generator or the mean of several as the judge, applied to B's finished lists.

    The members share one set of candidate features (`MeanSpectrumPredictor.prepare`'s rule), so they must break the
    same number of bonds."""

    def __init__(self, scorers: Sequence[ForwardMatchScorer], workers: int = 1, judge_weight: float = S93_WEIGHT):
        if not scorers:
            raise ValueError("a judge has at least one generator")
        if len({scorer.predictor.network.config.max_bonds for scorer in scorers}) != 1:
            raise ValueError("the members break a different number of bonds: they cannot share a fragment set")
        self.scorers = tuple(scorers)
        self.workers = workers
        self.judge_weight = judge_weight

    def prepare(self, structures: Iterable[str]) -> None:
        structures = list(structures)
        first = self.scorers[0].predictor
        first.prepare(structures, self.workers)
        for other in self.scorers[1:]:
            other.predictor.add_features(first.known_features(structures))

    def clear(self) -> None:
        for scorer in self.scorers:
            scorer.predictor.clear_features()

    def scores(self, scans: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        """The judge's score of each structure (NaN where it has none)."""
        return mean_scores([member_scores(scorer, scans, structures) for scorer in self.scorers])

    def vote(
        self, lists: Mapping[str, Sequence[str]], scans: Mapping[str, Sequence[Spectrum]], *, strict: bool = False
    ) -> tuple[dict[str, list[str]], VoteReceipt]:
        """Each molecule's list after the vote, and the receipt. `scans` are a molecule's query scans as
        `query_scans` makes them; a molecule without scans, with fewer than two candidates or whose scoring raises
        keeps its list. With `strict` a raise is not caught (a local reading must not hide one)."""
        voted = {molecule: list(listed) for molecule, listed in lists.items()}
        judged = groups = failed = 0
        molecules = [molecule for molecule, listed in lists.items() if len(listed) > 1 and scans.get(molecule)]
        for start in range(0, len(molecules), VOTE_CHUNK):
            chunk = molecules[start : start + VOTE_CHUNK]
            try:
                self.prepare({smiles for molecule in chunk for smiles in lists[molecule]})
            except Exception:
                if strict:
                    raise
                logger.exception("the vote's features failed for %d molecules: they keep B's order", len(chunk))
                failed += len(chunk)
                self.clear()
                continue
            for molecule in chunk:
                listed = list(lists[molecule])
                try:
                    values = self.scores(scans[molecule], listed)
                    if not np.isfinite(values).any():
                        continue
                    order, voted_groups = formula_seat_vote(
                        listed, dict(zip(listed, values.tolist(), strict=True)), self.judge_weight
                    )
                    if sorted(order) != sorted(listed):
                        raise ValueError(f"the vote changed the candidates of {molecule}")
                except Exception:
                    if strict:
                        raise
                    logger.exception("the vote failed on %s: it keeps B's order", molecule)
                    failed += 1
                    continue
                voted[molecule] = order
                judged += 1
                groups += voted_groups
            self.clear()
        receipt = VoteReceipt(
            molecules=len(lists),
            judged=judged,
            groups=groups,
            changed=sum(voted[molecule] != list(listed) for molecule, listed in lists.items()),
            failed=failed,
        )
        return voted, receipt
