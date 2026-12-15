
import sys
from collections import OrderedDict
from collections.abc import Sequence

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src.chem.formula import smiles_formula
from src.chem.morgan_workers import MorganWorkerPool, bit_dtype

# What the cache holds for a structure it has not seen; None is a structure RDKit can't read.
_UNSEEN = object()


class StructureFingerprinter:
    """Morgan fingerprints of SMILES, remembered, and the Tanimoto similarities between them.

    `cache_size`: the structures whose set bits are remembered, the least recently used forgotten first; None
    remembers all, 0 none. `morgan_pool`: worker processes that compute the bits of a large batch (`bits`,
    `set_bits`) of structures not remembered yet; without it, or for a small batch, every fingerprint is computed in
    the calling process. The bits are the same either way, and those the workers compute are remembered too."""

    def __init__(
        self,
        radius: int = 2,
        size: int = 2048,
        cache_size: int | None = 1_000_000,
        morgan_pool: MorganWorkerPool | None = None,
    ):
        self.radius = radius
        self.size = size
        self.cache_size = cache_size
        self.morgan_pool = morgan_pool
        self._generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=size)
        self._dtype = bit_dtype(size)
        # A structure's set bits, ascending, or None for one RDKit can't read.
        self._cache: OrderedDict[str, np.ndarray | None] = OrderedDict()
        # Optional Hill formula cache kept in sync with `_cache` (interned strings, zero extra RDKit parses).
        self._formulas: dict[str, str | None] = {}

    def fingerprint(self, smiles: str) -> DataStructs.ExplicitBitVect | None:
        """The fingerprint of `smiles`, or None when RDKit can't read it; its bits remembered."""
        on_bits = self._remembered(smiles)
        if on_bits is _UNSEEN:
            fingerprint = self._fingerprint(smiles)
            self._remember(smiles, None if fingerprint is None else self._array(fingerprint))
            return fingerprint
        return None if on_bits is None else self._bit_vector(on_bits)

    def clear_cache(self) -> None:
        """Forgets every remembered structure."""
        self._cache.clear()
        self._formulas.clear()

    def on_bits(self, structures: Sequence[str]) -> list[np.ndarray | None]:
        """The set bits of each of `structures`, ascending (None for one RDKit can't read), in their order. The
        structures not remembered go to `morgan_pool` when it takes a batch of their number."""
        found: dict[str, np.ndarray | None] = {}
        unseen: list[str] = []
        for smiles in structures:
            if smiles in found:
                continue
            on_bits = self._remembered(smiles)
            if on_bits is _UNSEEN:
                found[smiles] = None
                unseen.append(smiles)
            else:
                found[smiles] = on_bits
        computed = None
        if unseen and self.morgan_pool is not None and self.morgan_pool.takes(len(unseen)):
            computed = self.morgan_pool.on_bits(unseen, self.radius, self.size)
        if computed is None:
            fingerprints = (self._fingerprint(smiles) for smiles in unseen)
            computed = [None if fingerprint is None else self._array(fingerprint) for fingerprint in fingerprints]
        for smiles, on_bits in zip(unseen, computed, strict=True):
            found[smiles] = on_bits
            self._remember(smiles, on_bits)
        return [found[smiles] for smiles in structures]

    def on_bits_and_formulas(self, structures: Sequence[str]) -> tuple[list[np.ndarray | None], list[str | None]]:
        """The set bits and RDKit Hill formula of each of `structures` from one `Chem.MolFromSmiles` parse per
        unseen SMILES (using `morgan_pool` when it takes the batch). Matches `on_bits` and `smiles_formula`
        bit-for-bit."""
        found_bits: dict[str, np.ndarray | None] = {}
        found_formulas: dict[str, str | None] = {}
        unseen: list[str] = []
        need_formula: list[str] = []
        for smiles in structures:
            if smiles in found_bits:
                continue
            on_bits = self._remembered(smiles)
            if on_bits is _UNSEEN:
                found_bits[smiles] = None
                found_formulas[smiles] = None
                unseen.append(smiles)
            else:
                found_bits[smiles] = on_bits
                cached_formula = self._formulas.get(smiles, _UNSEEN)
                if cached_formula is _UNSEEN:
                    found_formulas[smiles] = None
                    need_formula.append(smiles)
                else:
                    found_formulas[smiles] = cached_formula
        if unseen:
            computed = None
            if self.morgan_pool is not None and self.morgan_pool.takes(len(unseen)):
                computed = self.morgan_pool.on_bits_and_formulas(unseen, self.radius, self.size)
            if computed is None:
                bits_list: list[np.ndarray | None] = []
                formula_list: list[str | None] = []
                with rdBase.BlockLogs():
                    for smiles in unseen:
                        molecule = Chem.MolFromSmiles(smiles)
                        if molecule is None:
                            bits_list.append(None)
                            formula_list.append(None)
                            continue
                        formula_list.append(CalcMolFormula(molecule))
                        if molecule.GetNumAtoms() == 0:
                            bits_list.append(None)
                            continue
                        bits_list.append(self._array(self.molecule_fingerprint(molecule)))
            else:
                bits_list, formula_list = computed
            for smiles, on_bits, formula in zip(unseen, bits_list, formula_list, strict=True):
                interned = sys.intern(formula) if formula is not None else None
                found_bits[smiles] = on_bits
                found_formulas[smiles] = interned
                self._remember(smiles, on_bits, interned)
        for smiles in need_formula:
            formula = smiles_formula(smiles)
            interned = sys.intern(formula) if formula is not None else None
            found_formulas[smiles] = interned
            if self.cache_size != 0 and smiles in self._cache:
                self._formulas[smiles] = interned
        return [found_bits[smiles] for smiles in structures], [found_formulas[smiles] for smiles in structures]

    def _remembered(self, smiles: str) -> object:
        on_bits = self._cache.get(smiles, _UNSEEN)
        if on_bits is not _UNSEEN:
            self._cache.move_to_end(smiles)
        return on_bits

    def _remember(self, smiles: str, on_bits: np.ndarray | None, formula: object = _UNSEEN) -> None:
        if self.cache_size == 0:
            return
        self._cache[smiles] = on_bits
        if formula is not _UNSEEN:
            self._formulas[smiles] = formula  # type: ignore[assignment]
        if self.cache_size is not None and len(self._cache) > self.cache_size:
            evicted, _ = self._cache.popitem(last=False)
            self._formulas.pop(evicted, None)

    def _array(self, fingerprint: DataStructs.ExplicitBitVect) -> np.ndarray:
        return np.array(fingerprint.GetOnBits(), dtype=self._dtype)

    def _bit_vector(self, on_bits: np.ndarray) -> DataStructs.ExplicitBitVect:
        fingerprint = DataStructs.ExplicitBitVect(self.size)
        fingerprint.SetBitsFromList(on_bits.tolist())
        return fingerprint

    def _fingerprint(self, smiles: str) -> DataStructs.ExplicitBitVect | None:
        """The fingerprint of `smiles` computed here, or None when RDKit can't read it."""
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            return None
        return self.molecule_fingerprint(molecule)

    def molecule_fingerprint(self, molecule: Chem.Mol) -> DataStructs.ExplicitBitVect:
        """Morgan bits of an already parsed molecule."""
        return self._generator.GetFingerprint(molecule)

    def similarities(self, structures: Sequence[str], references: Sequence[str]) -> np.ndarray:
        """The Tanimoto similarity of each of `structures` (rows) to each of `references` (columns); 0 where either
        can't be read."""
        reference_fingerprints = [self.fingerprint(smiles) for smiles in references]
        readable = [position for position, fingerprint in enumerate(reference_fingerprints) if fingerprint is not None]
        readable_fingerprints = [reference_fingerprints[position] for position in readable]
        similarities = np.zeros((len(structures), len(references)))
        for row, smiles in enumerate(structures):
            fingerprint = self.fingerprint(smiles)
            if fingerprint is not None and readable:
                similarities[row, readable] = DataStructs.BulkTanimotoSimilarity(fingerprint, readable_fingerprints)
        return similarities

    def bits(self, structures: Sequence[str]) -> np.ndarray:
        """The fingerprint bits of each of `structures`, one row each; a row of zeros for one RDKit can't read."""
        rows, _, flat = self._bit_places(structures)
        bits = np.zeros((len(structures), self.size), dtype=bool)
        bits[rows, flat] = True
        return bits

    def set_bits(self, structures: Sequence[str]) -> np.ndarray:
        """The positions of each structure's set bits, one row each, padded with `size` (one past the last bit) to
        the longest row; a row of padding for a structure RDKit can't read. The compact form of `bits` for many
        structures: 700,000 structures of 4,096 bits take 0.3 GB this way and 2.9 GB as bits.

        Example with `size` 8: structures with bits {1, 5} and {2} give [[1, 5], [2, 8]].
        """
        rows, places, flat = self._bit_places(structures)
        width = int(places.max()) + 1 if len(places) else 0
        padded = np.full((len(structures), width), self.size, dtype=self._dtype)
        padded[rows, places] = flat
        return padded

    def _bit_places(self, structures: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every set bit of `structures` as three arrays of one entry a bit: its structure's row, its place among
        that structure's set bits, and the bit. Example: bits {1, 5} and {2} give rows [0, 0, 1], places [0, 1, 0]
        and bits [1, 5, 2]."""
        arrays = [np.empty(0, self._dtype) if bits is None else bits for bits in self.on_bits(structures)]
        counts = np.fromiter(map(len, arrays), dtype=np.int64, count=len(arrays))
        flat = np.concatenate(arrays) if arrays else np.empty(0, self._dtype)
        rows = np.repeat(np.arange(len(arrays)), counts)
        places = np.arange(len(flat)) - np.repeat(np.cumsum(counts) - counts, counts)
        return rows, places, flat
