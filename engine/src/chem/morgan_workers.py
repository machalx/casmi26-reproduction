
import logging
import sys
import types
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

logger = logging.getLogger(__name__)

# A batch smaller than this stays in the calling process: shipping it to workers costs about what it saves. Measured

# 31 ms, 2,000 189 and 107 ms.
PARALLEL_THRESHOLD = 500
# The smallest chunk a worker is given; a batch is cut into about four chunks a worker so the workers end together.
SMALLEST_CHUNK = 128
CHUNKS_PER_WORKER = 4
# A batch whose workers have not answered by then is computed in the calling process (a hung worker).
BATCH_TIMEOUT_SECONDS = 300.0
# After this many failed batches the pool is no longer started again: every batch stays in the calling process.
FAILURES_BEFORE_GIVING_UP = 3

# The worker's generators, one a shape, built on a worker's first chunk of that shape.
_GENERATORS: dict[tuple[int, int], rdFingerprintGenerator.FingerprintGenerator64] = {}


def bit_dtype(size: int) -> type[np.signedinteger]:
    """The integer type that holds a bit of a fingerprint of `size` bits, and `size` itself (the padding of
    `StructureFingerprinter.set_bits`)."""
    return np.int16 if size < 2**15 else np.int32


def chunk_on_bits(structures: list[str], radius: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """The Morgan bits of each of `structures` as one flat array of set bits and a count each; a count of -1 for a
    structure RDKit can't read (or one without atoms), as `StructureFingerprinter.fingerprint` gives None for it.

    Example: structures with bits {1, 5}, an unreadable one and {2} give counts [2, -1, 1] and bits [1, 5, 2]."""
    shape = (radius, size)
    if shape not in _GENERATORS:
        _GENERATORS[shape] = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=size)
    generator = _GENERATORS[shape]
    counts = np.empty(len(structures), dtype=np.int32)
    bits: list[int] = []
    with rdBase.BlockLogs():
        for position, smiles in enumerate(structures):
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None or molecule.GetNumAtoms() == 0:
                counts[position] = -1
                continue
            on_bits = list(generator.GetFingerprint(molecule).GetOnBits())
            counts[position] = len(on_bits)
            bits += on_bits
    return counts, np.asarray(bits, dtype=bit_dtype(size))


def chunk_on_bits_and_formulas(
    structures: list[str], radius: int, size: int
) -> tuple[np.ndarray, np.ndarray, list[str | None]]:
    """The Morgan bits and RDKit Hill formula of each of `structures` from one `Chem.MolFromSmiles` parse per SMILES.
    Matches `chunk_on_bits` and `smiles_formula` bit-for-bit: a count of -1 marks an unreadable or atomless SMILES, and
    formula is None only when RDKit cannot parse the SMILES."""
    shape = (radius, size)
    if shape not in _GENERATORS:
        _GENERATORS[shape] = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=size)
    generator = _GENERATORS[shape]
    counts = np.empty(len(structures), dtype=np.int32)
    bits: list[int] = []
    formulas: list[str | None] = [None] * len(structures)
    with rdBase.BlockLogs():
        for position, smiles in enumerate(structures):
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                counts[position] = -1
                continue
            formulas[position] = CalcMolFormula(molecule)
            if molecule.GetNumAtoms() == 0:
                counts[position] = -1
                continue
            on_bits = list(generator.GetFingerprint(molecule).GetOnBits())
            counts[position] = len(on_bits)
            bits += on_bits
    return counts, np.asarray(bits, dtype=bit_dtype(size)), formulas


def _ready() -> bool:
    """A task that does nothing: the pool sends one to each new worker so that all of them start at once."""
    return True


@contextmanager
def _main_module_hidden() -> Iterator[None]:
    """`__main__` replaced by an empty module while workers start: a spawned worker then imports only what its task
    names, not the parent's `python -m cli.retrieve` with torch."""
    main_module = sys.modules.get("__main__")
    sys.modules["__main__"] = types.ModuleType("__main__")
    try:
        yield
    finally:
        if main_module is not None:
            sys.modules["__main__"] = main_module


class MorganWorkerPool:
    """Worker processes for the Morgan bits of large batches, started on the first such batch and kept until
    `close`. With `workers` 1 it never starts and every batch stays in the calling process.

    A batch the workers fail (a worker that dies or hangs) is computed in the calling process instead: logged on the
    first failure and counted in `fallbacks`. After `FAILURES_BEFORE_GIVING_UP` failures the pool stays closed."""

    def __init__(
        self,
        workers: int,
        threshold: int = PARALLEL_THRESHOLD,
        timeout_seconds: float = BATCH_TIMEOUT_SECONDS,
        smallest_chunk: int = SMALLEST_CHUNK,
    ):
        if workers < 1:
            raise ValueError(f"the Morgan workers are at least 1, not {workers}")
        self.workers = workers
        self.threshold = threshold
        self.timeout_seconds = timeout_seconds
        self.smallest_chunk = smallest_chunk
        # Batches the workers failed and the calling process computed.
        self.fallbacks = 0
        # Batches the workers computed.
        self.batches = 0
        self._executor: ProcessPoolExecutor | None = None

    def takes(self, count: int) -> bool:
        """Whether a batch of `count` structures goes to the workers."""
        return self.workers > 1 and count >= self.threshold and self.fallbacks < FAILURES_BEFORE_GIVING_UP

    def on_bits(self, structures: Sequence[str], radius: int, size: int) -> list[np.ndarray | None] | None:
        """The set bits of each of `structures` (None for one RDKit can't read), in their order; None when the
        workers failed, and the caller computes the batch itself."""
        try:
            executor = self._started()
            chunk = max(self.smallest_chunk, -(-len(structures) // (self.workers * CHUNKS_PER_WORKER)))
            with _main_module_hidden():
                futures: list[Future] = [
                    executor.submit(chunk_on_bits, list(structures[start : start + chunk]), radius, size)
                    for start in range(0, len(structures), chunk)
                ]
            results = [future.result(timeout=self.timeout_seconds) for future in futures]
        except Exception as error:
            # Any failure of the workers (a dead or hung worker, a start that failed) leaves the batch to the caller.
            self._failed(error, len(structures))
            return None
        self.batches += 1
        on_bits: list[np.ndarray | None] = []
        for counts, bits in results:
            first = 0
            for count in counts.tolist():
                if count < 0:
                    on_bits.append(None)
                    continue
                on_bits.append(bits[first : first + count])
                first += count
        return on_bits

    def on_bits_and_formulas(
        self, structures: Sequence[str], radius: int, size: int
    ) -> tuple[list[np.ndarray | None], list[str | None]] | None:
        """The set bits and Hill formula of each of `structures` in one worker pass; None when the workers failed."""
        try:
            executor = self._started()
            chunk = max(self.smallest_chunk, -(-len(structures) // (self.workers * CHUNKS_PER_WORKER)))
            with _main_module_hidden():
                futures: list[Future] = [
                    executor.submit(chunk_on_bits_and_formulas, list(structures[start : start + chunk]), radius, size)
                    for start in range(0, len(structures), chunk)
                ]
            results = [future.result(timeout=self.timeout_seconds) for future in futures]
        except Exception as error:
            self._failed(error, len(structures))
            return None
        self.batches += 1
        on_bits: list[np.ndarray | None] = []
        formulas: list[str | None] = []
        for counts, bits, chunk_formulas in results:
            first = 0
            for count in counts.tolist():
                if count < 0:
                    on_bits.append(None)
                    continue
                on_bits.append(bits[first : first + count])
                first += count
            formulas.extend(chunk_formulas)
        return on_bits, formulas

    def close(self) -> None:
        """Stops the workers; a later large batch starts them again."""
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        if self.fallbacks:
            logger.warning(
                "%d Morgan batches were computed in the calling process after the workers failed", self.fallbacks
            )

    def __enter__(self) -> "MorganWorkerPool":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def _started(self) -> ProcessPoolExecutor:
        if self._executor is None:
            executor = ProcessPoolExecutor(max_workers=self.workers, mp_context=get_context("spawn"))
            self._executor = executor
            # One task a worker submitted at once: each finds no idle worker, so all of them start here, inside the
            # hidden `__main__`, and none later.
            with _main_module_hidden():
                warm_up = [executor.submit(_ready) for _ in range(self.workers)]
            for future in warm_up:
                future.result(timeout=self.timeout_seconds)
            logger.info("Started %d Morgan workers", self.workers)
        return self._executor

    def _failed(self, error: BaseException, count: int) -> None:
        self.fallbacks += 1
        if self.fallbacks == 1:
            logger.warning(
                "The Morgan workers failed on a batch of %d structures (%s: %s); it is computed in the calling "
                "process, and so is every batch they fail after it",
                count,
                type(error).__name__,
                error,
            )
        if self.fallbacks == FAILURES_BEFORE_GIVING_UP:
            logger.warning(
                "The Morgan workers failed %d batches: every later batch stays in the calling process", self.fallbacks
            )
        executor, self._executor = self._executor, None
        if executor is not None:
            # A hung worker would keep `shutdown` waiting: end the processes first. `_processes` is the executor's
            # own table of its workers (CPython 3.13); without it the workers end with the parent.
            for process in list((getattr(executor, "_processes", None) or {}).values()):
                process.terminate()
            executor.shutdown(wait=False, cancel_futures=True)
