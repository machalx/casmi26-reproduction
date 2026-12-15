"""Restore selected PoolSelector_R preferences within the catalog slots emitted by wide-v6."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.candidates.datamodels import PooledCandidate, PoolGroupName

if TYPE_CHECKING:
    from src.candidates.wide_v6_arbitrator import WideV6ArbitratorResult


def _catalog(candidate: PooledCandidate) -> PoolGroupName | None:
    if PoolGroupName.PUBCHEM in candidate.groups:
        return PoolGroupName.PUBCHEM
    if not candidate.groups or PoolGroupName.DATABASE in candidate.groups:
        return PoolGroupName.DATABASE
    return None


def _recover_leader(
    incumbent: PooledCandidate, challenger: PooledCandidate, source: PoolGroupName, position: int, batch: int
) -> bool:
    """Compare two candidates of one catalog. Position is the challenger's current one-based rank."""
    old_lib = incumbent.library_score or 0.0
    new_lib = challenger.library_score or 0.0
    if not math.isfinite(old_lib) or not math.isfinite(new_lib):
        return False

    if source == PoolGroupName.DATABASE and old_lib > 0:
        # A near-perfect reference can resolve a dispute between two measured matches.
        return batch >= 2 and position <= 5 and new_lib >= 0.95 and new_lib - old_lib >= 0.05

    fg = incumbent.fragment_explanation
    rte = incumbent.tower_score
    other_rte = challenger.tower_score
    if fg is None or rte is None or other_rte is None:
        return False
    if not all(map(math.isfinite, (fg, rte, other_rte))) or fg >= 0.75:
        return False

    if source == PoolGroupName.PUBCHEM:
        # Let the selector resolve a weak fragment match only when the spectral scores are close.
        other_fg = challenger.fragment_explanation
        return (
            position <= 5
            and other_fg is not None
            and math.isfinite(other_fg)
            and other_fg >= fg - 0.10
            and abs(rte - other_rte) <= 0.10
        )
    # With weak database evidence require independent round-trip support for the selector leader.
    return new_lib < 0.50 and rte < 0.75 and other_rte > rte


def recover_retrieval_order(
    result: WideV6ArbitratorResult, selector_smiles: Sequence[str], *, batch: int = 1
) -> WideV6ArbitratorResult:
    """Use the pre-correction selector order. Preserve Arm D, edit and other catalog positions.

    Batch 1 recovers a weakly contested catalog leader in the first five. Batch 2 allows ten
    places for a database challenger and resolves strong reference matches. Batch 3 also checks
    second place after the two rankings agree on first. A missing selector leader abstains.
    """
    candidates = result.ranked_candidates
    if batch < 1 or not selector_smiles or not candidates or result.ranked_is_arm_d[0]:
        return result
    source = _catalog(candidates[0])
    if source is None:
        return result
    depth = 10 if batch >= 2 and source == PoolGroupName.DATABASE else 5
    slots = [
        i
        for i in range(min(depth, len(candidates)))
        if not result.ranked_is_arm_d[i] and _catalog(candidates[i]) == source
    ]
    order = list(range(len(candidates)))
    head = next((i for i in slots if candidates[i].smiles == selector_smiles[0]), None)
    if head is None:
        return result
    if head:
        if not _recover_leader(candidates[0], candidates[head], source, head + 1, batch):
            return result
        _promote(order, slots, head)

    if batch >= 3 and len(selector_smiles) >= 2 and 1 in slots:
        second = next((i for i in slots if 1 < i < 5 and candidates[order[i]].smiles == selector_smiles[1]), None)
        if second is not None and (
            source == PoolGroupName.PUBCHEM
            or all((candidates[order[i]].library_score or 0.0) <= 0 for i in (1, second))
        ):
            _promote(order, slots[1:], second)

    if order == list(range(len(candidates))):
        return result
    return result.model_copy(
        update={
            "ranked_candidates": tuple(candidates[i] for i in order),
            "ranked_keys": tuple(result.ranked_keys[i] for i in order),
            "ranked_probabilities": tuple(result.ranked_probabilities[i] for i in order),
        }
    )


def _promote(order: list[int], slots: list[int], position: int) -> None:
    """Move one candidate to the first eligible slot, preserving relative order in the rest."""
    first = order[position]
    for j in range(slots.index(position), 0, -1):
        order[slots[j]] = order[slots[j - 1]]
    order[slots[0]] = first
