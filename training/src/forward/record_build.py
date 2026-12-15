
import logging
import multiprocessing
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from multiprocessing.pool import Pool

import torch

from src.forward.record_maker import PreparedStructure, RecordMaker, StructurePreparer

logger = logging.getLogger(__name__)
# Structures a worker reads at a time, and structures the main process gives the network at once.
CHUNK = 64
MADE_AT_ONCE = 1_536

_preparer: StructurePreparer | None = None


def _prepared_chunk(rows: Sequence[tuple[str, str, int]]) -> tuple[list[PreparedStructure], float]:
    started = time.perf_counter()
    found = [_preparer.prepare(key, smiles, trained) for key, smiles, trained in rows]
    return found, time.perf_counter() - started


def preparing_pool(preparer: StructurePreparer, workers: int) -> Pool:
    """Worker processes that read structures with `preparer`. Start it before anything touches the GPU: the
    workers are forked."""
    global _preparer
    _preparer = preparer
    return multiprocessing.get_context("fork").Pool(workers)


def prepared(pool: Pool, rows: Sequence[tuple[str, str, int]], ahead: int) -> Iterator[tuple[PreparedStructure, float]]:
    """`rows` (key, SMILES, the plan's trained flag) read by the pool, in order, with each chunk's seconds of one
    worker spread over its structures; at most `ahead` chunks wait."""
    pending: deque = deque()
    for start in range(0, len(rows), CHUNK):
        pending.append(pool.apply_async(_prepared_chunk, (rows[start : start + CHUNK],)))
        if len(pending) >= ahead:
            yield from _spread(pending.popleft().get())
    while pending:
        yield from _spread(pending.popleft().get())


def _spread(result: tuple[list[PreparedStructure], float]) -> Iterator[tuple[PreparedStructure, float]]:
    found, seconds = result
    for structure in found:
        yield structure, seconds / max(len(found), 1)


class ShardTiming:
    """Seconds of one shard: reading structures (summed over the workers), the network, records and writing."""

    def __init__(self):
        self.features = 0.0
        self.network = 0.0
        self.records = 0.0
        self.writing = 0.0
        self.wall = 0.0

    def as_dict(self) -> dict[str, float]:
        return {name: round(value, 1) for name, value in vars(self).items()}


def made_records(
    maker: RecordMaker,
    pool: Pool,
    rows: Sequence[tuple[str, str, int]],
    workers: int,
    progress: Callable[[int], None] | None = None,
    card: Callable[[], AbstractContextManager] = nullcontext,
) -> tuple[list, ShardTiming]:
    """The records of `rows`, in their order, and the seconds they took. `card` is entered for each network pass
    (the GPU lock) and left while the workers read."""
    timing = ShardTiming()
    started = time.perf_counter()
    network_before, records_before = maker.timing.network, maker.timing.records
    records, waiting = [], []
    for structure, seconds in prepared(pool, rows, 4 * workers):
        timing.features += seconds
        waiting.append(structure)
        if len(waiting) == MADE_AT_ONCE:
            records += _made_holding(maker, waiting, card)
            waiting = []
            if progress is not None:
                progress(len(records))
    if waiting:
        records += _made_holding(maker, waiting, card)
    timing.network = maker.timing.network - network_before
    timing.records = maker.timing.records - records_before
    timing.wall = time.perf_counter() - started
    return records, timing


def _made_holding(
    maker: RecordMaker, prepared_structures: list[PreparedStructure], card: Callable[[], AbstractContextManager]
) -> list:
    """`maker.made` with the card held; on the GPU the pass is finished and the cache handed back before the card is
    let go, so that the next holder finds its memory free."""
    with card():
        found = maker.made(prepared_structures)
        if maker.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    return found
