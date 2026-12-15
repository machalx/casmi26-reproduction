
from collections.abc import Sequence
from typing import Self

import numpy as np
import torch
from pydantic import ConfigDict, model_validator

from src.candidates.datamodels import World
from src.candidates.peak_reader import CompactPeakTokens, PeakReaderNetwork, PeakTokensLike
from src.candidates.selector_network import NetworkInputs, PoolSelectorNetwork, tensors
from src.common.datamodels import FrozenModel


class LabelledPool(FrozenModel):
    """One pool of a fit: its candidates that no rule leads, which of them is the true structure, and its weight."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # [candidates, features]: for the form `constants` the profile's terms (`ConstantTerms.terms`), for the form
    # `linear` the feature set's row.
    features: np.ndarray
    # [candidates, penalized groups] and [candidates]: the groups whose penalty a candidate may pay, and whether a
    # group without a penalty frees it of them (the form `constants`; empty for `linear`).
    groups: np.ndarray
    unpenalized: np.ndarray
    label: int
    weight: float
    # The world of the molecule's split, and of the true candidate.
    molecule_world: World
    true_world: World
    # The form `network`: each candidate's peak tokens, and its score by the profile's hand-set numbers (what a
    # pool is cut by in training).
    peak_tokens: PeakTokensLike | None = None
    hand_scores: np.ndarray | None = None
    # `sel-n1`: each candidate's network inputs.
    network_inputs: NetworkInputs | None = None

    @model_validator(mode="after")
    def _label_in_the_pool(self) -> Self:
        if not 0 <= self.label < len(self.features) or len(self.features) < 2:
            raise ValueError("a labelled pool holds two candidates or more, its true structure among them")
        return self


class _Stacked:
    """Labelled pools as flat tensors: a row a candidate, each row's pool, each pool's true row and weight."""

    def __init__(self, pools: Sequence[LabelledPool], labels: Sequence[int] | None = None):
        if not pools:
            raise ValueError("a selector is fitted to one labelled pool or more")
        offsets = np.cumsum([0, *(len(pool.features) for pool in pools)])
        self.features = torch.tensor(np.vstack([pool.features for pool in pools]), dtype=torch.float64)
        self.groups = torch.tensor(np.vstack([pool.groups for pool in pools]), dtype=torch.bool)
        self.unpenalized = torch.tensor(np.concatenate([pool.unpenalized for pool in pools]), dtype=torch.bool)
        self.segment = torch.tensor(
            np.concatenate([np.full(len(pool.features), position) for position, pool in enumerate(pools)]),
            dtype=torch.long,
        )
        chosen = labels if labels is not None else [pool.label for pool in pools]
        self.target = torch.tensor(offsets[:-1] + np.asarray(chosen), dtype=torch.long)
        weights = torch.tensor([pool.weight for pool in pools], dtype=torch.float64)
        self.weight = weights / weights.sum()
        self.pools = len(pools)


def _segment_logsumexp(scores: torch.Tensor, segment: torch.Tensor, pools: int) -> torch.Tensor:
    top = torch.full((pools,), -torch.inf, dtype=scores.dtype).scatter_reduce(0, segment, scores, reduce="amax")
    total = torch.zeros(pools, dtype=scores.dtype).index_add_(0, segment, torch.exp(scores - top[segment]))
    return torch.log(total) + top


def listwise_loss(scores: torch.Tensor, stacked: _Stacked) -> torch.Tensor:
    """The weighed mean over the pools of minus the log of the true candidate's softmax share."""
    return (
        stacked.weight * (_segment_logsumexp(scores, stacked.segment, stacked.pools) - scores[stacked.target])
    ).sum()


def triplet_loss(scores: torch.Tensor, stacked: _Stacked, margin: float = 1.0) -> torch.Tensor:
    violation = torch.relu(margin + scores - scores[stacked.target][stacked.segment])
    wrong = torch.ones_like(scores)
    wrong[stacked.target] = 0.0
    violation = violation * wrong
    active = torch.zeros(stacked.pools, dtype=scores.dtype).index_add_(0, stacked.segment, (violation > 0).double())
    per_pool = torch.zeros(stacked.pools, dtype=scores.dtype).index_add_(0, stacked.segment, violation)
    return (stacked.weight * per_pool / active.clamp_min(1.0)).sum()


def _constants_scores(numbers: torch.Tensor, stacked: _Stacked) -> torch.Tensor:
    width = stacked.features.shape[1]
    scores = stacked.features @ numbers[:width]
    if stacked.groups.shape[1] == 0:
        return scores
    penalties = numbers[width:].expand(len(scores), -1)
    smallest = torch.where(stacked.groups, penalties, torch.full_like(penalties, torch.inf)).min(dim=1).values
    paid = torch.where(stacked.groups.any(dim=1) & ~stacked.unpenalized, smallest, torch.zeros_like(smallest))
    return scores - paid


def _minimized(parameters: list[torch.Tensor], objective) -> None:
    """L-BFGS with a strong Wolfe line search, to convergence: the fit is deterministic."""
    optimizer = torch.optim.LBFGS(
        parameters, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        value = objective()
        value.backward()
        return value

    for _ in range(4):
        optimizer.step(closure)


def fit_constants(
    pools: Sequence[LabelledPool], start: Sequence[float], l2: float = 0.0, labels: Sequence[int] | None = None
) -> tuple[float, ...]:
    """The numbers of today's sum (the terms' weights, then the groups' penalties) that minimize the listwise loss,
    from `start` (the hand-set numbers times 10, as the designer's probes started). `labels` replaces each pool's
    true candidate: the shuffled control."""
    stacked = _Stacked(pools, labels)
    numbers = torch.tensor([float(value) for value in start], dtype=torch.float64, requires_grad=True)

    def objective():
        return listwise_loss(_constants_scores(numbers, stacked), stacked) + 0.5 * l2 * (numbers**2).sum()

    _minimized([numbers], objective)
    return tuple(float(value) for value in numbers.detach())


def constants_loss(pools: Sequence[LabelledPool], numbers: Sequence[float]) -> float:
    """The listwise loss of `numbers` on `pools`, without the penalty on their size."""
    stacked = _Stacked(pools)
    with torch.no_grad():
        values = torch.tensor([float(value) for value in numbers], dtype=torch.float64)
        return float(listwise_loss(_constants_scores(values, stacked), stacked))


def standardization(pools: Sequence[LabelledPool]) -> tuple[np.ndarray, np.ndarray]:
    """Each feature's mean and spread over the fit's candidates; a feature that never moves keeps a spread of 1."""
    features = np.vstack([pool.features for pool in pools])
    spread = features.std(axis=0)
    return features.mean(axis=0), np.where(spread > 1e-9, spread, 1.0)


def fit_linear(
    pools: Sequence[LabelledPool],
    l2: float = 0.01,
    loss: str = "listwise",
    labels: Sequence[int] | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """A weight a feature, on the features standardized over the fit's candidates: the weights, the means, the
    scales. `loss` is `listwise` (L-BFGS, to convergence) or `triplet` (Adam, 400 steps, as the designer's
    probes)."""
    mean, scale = standardization(pools)
    stacked = _Stacked(pools, labels)
    standardized = (stacked.features - torch.tensor(mean)) / torch.tensor(scale)
    weights = torch.zeros(standardized.shape[1], dtype=torch.float64, requires_grad=True)
    loss_function = {"listwise": listwise_loss, "triplet": triplet_loss}[loss]

    def objective():
        return loss_function(standardized @ weights, stacked) + 0.5 * l2 * (weights**2).sum()

    if loss == "listwise":
        _minimized([weights], objective)
    else:
        optimizer = torch.optim.Adam([weights], lr=0.02)
        for _ in range(400):
            optimizer.zero_grad()
            objective().backward()
            optimizer.step()
    return tuple(float(value) for value in weights.detach()), tuple(mean.tolist()), tuple(scale.tolist())



# by their weight, each pool cut to its true structure, the first of the hand-set order and some others.
READER_STEPS, READER_BATCH, READER_FIRST, READER_OTHERS, READER_L2 = 300, 48, 60, 30, 1e-3
# A fit until converged (`selector fit --until-converged`, review B5): the loss over every whole pool is read every
# `CONVERGENCE_EVERY` steps, and the fit stops at the first reading after `READER_STEPS` less than
# `CONVERGENCE_TOLERANCE` of itself below the one before (a fall of under 0.1% in 100 steps), or at `CONVERGENCE_CAP`
# steps. It never stops before today's 300 steps, so that step 300's loss and the last one tell whether 300 sufficed.
CONVERGENCE_EVERY, CONVERGENCE_TOLERANCE, CONVERGENCE_CAP = 100, 1e-3, 5_000


def _pool_scores(numbers: torch.Tensor, pool: LabelledPool, index: np.ndarray) -> torch.Tensor:
    width = pool.features.shape[1]
    terms = torch.from_numpy(pool.features[index]).double()
    scores = terms @ numbers[:width]
    groups = torch.from_numpy(pool.groups[index])
    if groups.shape[1]:
        penalties = numbers[width:].expand(len(index), -1)
        smallest = torch.where(groups, penalties, torch.full_like(penalties, torch.inf)).min(dim=1).values
        unpenalized = torch.from_numpy(pool.unpenalized[index])
        scores = scores - torch.where(groups.any(dim=1) & ~unpenalized, smallest, torch.zeros_like(smallest))
    return scores


def _prepare_cut(n: int, order: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Precompute `(first, rest)` for `_cut` so repeated sampling avoids re-sorting the pool every step."""
    if order is None:
        return np.arange(0, dtype=np.int64), np.arange(n, dtype=np.int64)
    ranked = np.argsort(-order, kind="stable")
    first = ranked[:READER_FIRST]
    rest = np.setdiff1d(np.arange(n), first)
    return first, rest


def _cut_prepared(first: np.ndarray, rest: np.ndarray, label: int, rng: np.random.Generator) -> np.ndarray:
    others = rng.choice(rest, size=min(READER_OTHERS, len(rest)), replace=False) if len(rest) else rest
    return np.unique(np.concatenate([[label], first, others])).astype(np.int64)


def _cut(pool: LabelledPool, label: int, rng: np.random.Generator, order: np.ndarray | None = None) -> np.ndarray:
    """A pool in training: its true structure, the first of an order (the hand-set one by default) and some others
    drawn."""
    first, rest = _prepare_cut(len(pool.features), order if order is not None else pool.hand_scores)
    return _cut_prepared(first, rest, label, rng)


def whole_pool_loss(
    pools: Sequence[LabelledPool],
    numbers: torch.Tensor,
    network: PeakReaderNetwork,
    labels: Sequence[int] | None = None,
) -> float:
    """The listwise loss over every candidate of every pool, each pool by its weight: what an order of the whole pool
    reads, where a training step reads a pool cut to its true structure and a few rivals. Draws nothing.

    Example: two pools of weight 1 and 3 whose true structures hold a share 0.5 and 0.25 of their pool's probability
    give (log 2 + 3 log 4) / 4 = 1.213."""
    total = 0.0
    with torch.no_grad():
        for position, pool in enumerate(pools):
            label = pool.label if labels is None else labels[position]
            whole = np.arange(len(pool.features))
            scores = _pool_scores(numbers, pool, whole)
            if pool.peak_tokens is not None:
                tokens = (
                    pool.peak_tokens.materialize(whole)
                    if isinstance(pool.peak_tokens, CompactPeakTokens)
                    else pool.peak_tokens.rows(whole)
                )
                scores = scores + network(
                    torch.from_numpy(tokens.tokens).double(), torch.from_numpy(tokens.weights).double()
                )
            total += float(torch.logsumexp(scores, 0) - scores[label]) * pool.weight
    return total / sum(pool.weight for pool in pools)


def _converged(read: list[tuple[int, float]], step: int) -> bool:
    """Whether the whole-pool loss read at `step` is less than `CONVERGENCE_TOLERANCE` of itself below the one read
    `CONVERGENCE_EVERY` steps before (a rise counts as converged). Example: 0.9000 at step 400 after 0.9005 at step
    300 has fallen by 0.06%: converged."""
    before = [value for at, value in read if at == step - CONVERGENCE_EVERY]
    return bool(before) and before[0] - read[-1][1] < CONVERGENCE_TOLERANCE * abs(read[-1][1])


def fit_peak_reader(
    pools: Sequence[LabelledPool],
    start: Sequence[float],
    seed: int = 0,
    labels: Sequence[int] | None = None,
    until_converged: bool = False,
    losses: list[tuple[int, float]] | None = None,
    l2: float = READER_L2,
    cut_by_form_c: bool = False,
) -> tuple[tuple[float, ...], dict[str, tuple[float, ...]]]:
    """Form C's numbers and the peak reader, fitted together by the listwise loss (part 2's `sel-n0`): the numbers,     and the reader's layers."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    network = PeakReaderNetwork().double()
    numbers = torch.nn.Parameter(torch.tensor([float(value) for value in start], dtype=torch.float64))
    weights = np.array([pool.weight for pool in pools], dtype=np.float64)
    probability = weights / weights.sum()
    optimizer = torch.optim.Adam([numbers, *network.parameters()], lr=0.02)
    # Precompute each pool's top-60 hard-negative cut and remainder once.
    if cut_by_form_c:
        form_c_numbers = torch.tensor(fit_constants(pools, start, 0.0, labels=labels), dtype=torch.float64)
        with torch.no_grad():
            prepared_cuts = [
                _prepare_cut(
                    len(pool.features), _pool_scores(form_c_numbers, pool, np.arange(len(pool.features))).numpy()
                )
                for pool in pools
            ]
    else:
        prepared_cuts = [_prepare_cut(len(pool.features), pool.hand_scores) for pool in pools]
    # The whole-pool loss is read only when asked for (`losses`) or needed (`until_converged`): `selector validate`'s
    # many fits read none, as before.
    reads = losses is not None or until_converged
    read: list[tuple[int, float]] = [] if losses is None else losses
    if reads:
        read.append((0, whole_pool_loss(pools, numbers, network, labels)))
    step, cap = 0, CONVERGENCE_CAP if until_converged else READER_STEPS
    while step < cap:
        if reads and step and (step == READER_STEPS or (until_converged and step % CONVERGENCE_EVERY == 0)):
            read.append((step, whole_pool_loss(pools, numbers, network, labels)))
            if until_converged and step > READER_STEPS and step % CONVERGENCE_EVERY == 0 and _converged(read, step):
                break
        step += 1
        optimizer.zero_grad()
        loss = torch.zeros((), dtype=torch.float64)
        for position in rng.choice(len(pools), size=READER_BATCH, p=probability):
            pool = pools[position]
            label = pool.label if labels is None else labels[position]
            first, rest = prepared_cuts[position]
            index = _cut_prepared(first, rest, label, rng)
            scores = _pool_scores(numbers, pool, index)
            if pool.peak_tokens is not None:
                tokens = pool.peak_tokens.materialize(index)
                scores = scores + network(
                    torch.from_numpy(tokens.tokens).double(), torch.from_numpy(tokens.weights).double()
                )
            loss = loss + torch.logsumexp(scores, 0) - scores[int(np.flatnonzero(index == label)[0])]
        penalty = sum((p**2).sum() for name, p in network.named_parameters() if name.endswith("weight"))
        (loss / READER_BATCH + l2 * penalty).backward()
        optimizer.step()
    if reads and read[-1][0] != step:
        read.append((step, whole_pool_loss(pools, numbers, network, labels)))
    return tuple(float(value) for value in numbers.detach()), network.float().state


# `sel-n1`'s step: its layers are wider than the reader's, so it learns more slowly.
NETWORK_LEARNING_RATE = 0.005
# How often the held-out pools' loss is read, in steps.
HELD_OUT_EVERY = 25


def fit_selector_network(
    pools: Sequence[LabelledPool],
    start: Sequence[float],
    seed: int = 0,
    labels: Sequence[int] | None = None,
    held_out: Sequence[LabelledPool] = (),
    staged: bool = False,
    curve: list[tuple[int, float]] | None = None,
) -> tuple[tuple[float, ...], dict[str, tuple[float, ...]]]:
    """Form C's numbers and `sel-n1` fitted by the listwise loss (section 16): the numbers and the network's layers,     `pool-v1` standardized over the fit's candidates."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    features = np.vstack([pool.network_inputs.features for pool in pools if pool.network_inputs is not None])
    spread = features.std(axis=0)
    network = PoolSelectorNetwork(features.mean(axis=0), np.where(spread > 1e-9, spread, 1.0))
    numbers = torch.nn.Parameter(
        torch.tensor([float(value) for value in start], dtype=torch.float64), requires_grad=not staged
    )
    orders = None
    if staged:
        with torch.no_grad():
            orders = [_pool_scores(numbers, pool, np.arange(len(pool.features))).numpy() for pool in pools]
    weights = np.array([pool.weight for pool in pools], dtype=np.float64)
    probability = weights / weights.sum()
    groups = [{"params": network.parameters(), "lr": NETWORK_LEARNING_RATE}]
    if not staged:
        groups.append({"params": [numbers], "lr": 0.02})
    optimizer = torch.optim.Adam(groups)
    best = (float("inf"), tuple(float(value) for value in numbers.detach()), network.state)

    def held_out_loss() -> float:
        total = 0.0
        with torch.no_grad():
            for pool in held_out:
                whole = np.arange(len(pool.features))
                scores = _pool_scores(numbers, pool, whole)
                if pool.network_inputs is not None:
                    scores = scores + network(tensors(pool.network_inputs)).double()
                total += float(torch.logsumexp(scores, 0) - scores[pool.label]) * pool.weight
        return total / sum(pool.weight for pool in held_out)

    for step in range(READER_STEPS + 1):
        if held_out and step % HELD_OUT_EVERY == 0:
            value = held_out_loss()
            if curve is not None:
                curve.append((step, value))
            if value < best[0]:
                best = (value, tuple(float(v) for v in numbers.detach()), network.state)
        if step == READER_STEPS:
            break
        optimizer.zero_grad()
        loss = torch.zeros((), dtype=torch.float64)
        for position in rng.choice(len(pools), size=READER_BATCH, p=probability):
            pool = pools[position]
            label = pool.label if labels is None else labels[position]
            index = _cut(pool, label, rng, None if orders is None else orders[position])
            scores = _pool_scores(numbers, pool, index)
            if pool.network_inputs is not None:
                scores = scores + network(tensors(pool.network_inputs.rows(index))).double()
            loss = loss + torch.logsumexp(scores, 0) - scores[int(np.flatnonzero(index == label)[0])]
        penalty = sum((p**2).sum() for name, p in network.named_parameters() if name.endswith("weight"))
        (loss / READER_BATCH + READER_L2 * penalty).backward()
        optimizer.step()
    if held_out:
        return best[1], best[2]
    return tuple(float(value) for value in numbers.detach()), network.state
