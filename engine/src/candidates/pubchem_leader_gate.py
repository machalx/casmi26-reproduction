
from collections.abc import Callable, Sequence

import numpy as np

from src.candidates.datamodels import Candidate, PooledCandidate, PubchemLeader, PubchemLeaderGateConfig

# Added to the group's standard deviation, so that a group whose fits are all equal gives 0, not a division by 0.
SPREAD_FLOOR = 1e-9


def pubchem_leader(
    pool: Sequence[PooledCandidate],
    documentation_of: Callable[[PooledCandidate], float | None],
    config: PubchemLeaderGateConfig,
    live: Callable[[PooledCandidate], bool] = lambda _: True,
) -> PubchemLeader | None:
    """PubChem's leader of `pool` and whether the gate fires for it; None when the group is smaller than     `config.smallest_group`."""
    fit = config.fit.value
    group = [
        candidate
        for candidate in pool
        if candidate.pubchem_only and getattr(candidate, fit) is not None and live(candidate)
    ]
    if len(group) < config.smallest_group:
        return None
    fits = np.array([getattr(candidate, fit) for candidate in group], dtype=float)
    z = (fits - fits.mean()) / (fits.std(ddof=1) + SPREAD_FLOOR)
    documentation = np.array([documentation_of(candidate) or 0.0 for candidate in group])
    scores = z + config.documentation_weight * documentation
    position = int(scores.argmax())
    library = [c.library_score for c in pool if c.library_score is not None and live(c)]
    best_library = max(library) if library else None
    fires = bool(
        scores[position] > config.threshold
        and documentation[position] >= config.documentation_minimum
        and (config.library_ceiling is None or best_library is None or best_library < config.library_ceiling)
    )
    return PubchemLeader(
        candidate=group[position],
        score=float(scores[position]),
        fit_z=float(z[position]),
        documentation=float(documentation[position]),
        best_library=best_library,
        group_size=len(group),
        fires=fires,
    )


def leader_first[CandidateT: Candidate | PooledCandidate](
    ordered: Sequence[CandidateT], leader: PooledCandidate | None
) -> list[CandidateT]:
    """`ordered` with `leader` (matched by structure key and SMILES) moved to the first place, every other candidate
    in its order behind it; `ordered` as it is when `leader` is None or not in it.

    Example: the order A, B, P, C with P the leader becomes P, A, B, C."""
    if leader is None:
        return list(ordered)
    identity = (leader.structure_key, leader.smiles)
    position = next(
        (i for i, candidate in enumerate(ordered) if (candidate.structure_key, candidate.smiles) == identity), None
    )
    if position is None:
        return list(ordered)
    return [ordered[position], *ordered[:position], *ordered[position + 1 :]]


def pubchem_leader_gated[CandidateT: Candidate | PooledCandidate](
    ordered: Sequence[CandidateT],
    pool: Sequence[PooledCandidate],
    documentation_of: Callable[[PooledCandidate], float | None],
    config: PubchemLeaderGateConfig,
    live: Callable[[PooledCandidate], bool] = lambda _: True,
) -> list[CandidateT]:
    """`ordered` (the pool's final order, best first) with PubChem's leader of `pool` first when the gate fires
    (`pubchem_leader`); as it is otherwise."""
    leader = pubchem_leader(pool, documentation_of, config, live)
    return leader_first(ordered, leader.candidate if leader is not None and leader.fires else None)
