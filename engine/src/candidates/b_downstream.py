"""B's selector residual on actual PubChem admission ranks."""

from collections import Counter
from collections.abc import Sequence
from typing import Annotated

import numpy as np
from pydantic import Field, FiniteFloat

from src.candidates.datamodels import PoolGroupName, RankedList, StageContext
from src.candidates.ranked_lists import vote_key
from src.chem.adduct import STANDARD_IONS
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.datamodels import FrozenModel

Positive = Annotated[FiniteFloat, Field(gt=0)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
MEASURED_LEADER = 0.8


class DownstreamCalibration(FrozenModel):
    """The optional coefficients and the exact installed S64 assets they calibrate."""

    selector_sha256: Digest
    correction_sha256: Digest
    selector_weights: tuple[Positive, FiniteFloat] | None = None
    margin_scale: Positive = 1.0


def eligible_query(context: StageContext, leader_library_score: float | None) -> bool:
    return (
        (leader_library_score or 0) < MEASURED_LEADER
        and bool(context.evidence.measured_spectra)
        and not any(s.adduct in STANDARD_IONS for s in context.evidence.measured_spectra)
        and any(c.pubchem_admission_rank is not None for c in context.pool)
    )


def selector_contest(ranking: RankedList, context: StageContext, keyer: ConnectivityKeyer):
    """Eligible pure PubChem slots and their two rank features, in stock selector order."""
    entries = ranking.in_order
    identities = [vote_key(entry, keyer) for entry in entries]
    multiplicity = Counter(identities)
    pure = {PoolGroupName.PUBCHEM}
    places = [
        i
        for i, entry in enumerate(entries)
        if entry.pooled is not None and entry.pooled.groups == pure and not context.masked(entry.candidate)
    ]
    eligible = [
        (i, within_rank, entries[i].pooled.pubchem_admission_rank)
        for within_rank, i in enumerate(places, 1)
        if entries[i].pooled.pubchem_admission_rank is not None
        and identities[i] is not None
        and multiplicity[identities[i]] == 1
    ]
    if len(eligible) < 2:
        return (), np.empty((0, 2))
    slots, within, admission = zip(*eligible, strict=True)
    return slots, -np.log(np.column_stack((within, admission)))


def permute_slots(ranking: RankedList, slots: Sequence[int], order: Sequence[int]) -> RankedList:
    """Replace candidates in the named slots while keeping every other candidate at its exact old place."""
    if all(i == source for i, source in enumerate(order)):
        return ranking
    entries = list(ranking.in_order)
    replacement = [entries[slots[i]] for i in order]
    for i, candidate in zip(slots, replacement, strict=True):
        entries[i] = candidate
    depth = len(ranking.candidates)
    return ranking.model_copy(update={"candidates": tuple(entries[:depth]), "tail": tuple(entries[depth:])})


def selector_reordered(ranking, slots, features, weights):
    if weights is None or not slots:
        return ranking
    return permute_slots(ranking, slots, np.argsort(-(features @ weights), kind="stable"))
