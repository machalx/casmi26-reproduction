
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

# The raw fingerprint's blocks in their order, each with its size in bits.
RAW_BLOCKS = (
    ("morgan radius 2", 4096),
    ("morgan radius 3", 4096),
    ("feature morgan radius 2", 2048),
    ("paths to 6 bonds", 2048),
    ("atom pairs", 2048),
    ("topological torsions", 2048),
    ("maccs keys", 167),
)
RAW_BITS = sum(size for _, size in RAW_BLOCKS)
SELECTED_LAYOUT = "frequency-selected-seven-rdkit-blocks"
FIRST_BLOCK_BITS = RAW_BLOCKS[0][1]
FIRST_BLOCK_RADIUS = 2
LONGEST_PATH = 6
MACCS_BLOCK = "maccs keys"
# The blocks of a raw fingerprint by name, in its order: the main engine's seven, and the second engine's four.
MAIN_LAYOUT = tuple(name for name, _ in RAW_BLOCKS)
SECOND_ENGINE_LAYOUT = ("morgan radius 2", "morgan radius 3", "paths to 6 bonds", MACCS_BLOCK)


def _block_generator(name: str) -> object:
    """RDKit's generator of the block `name`; the MACCS keys have none."""
    generators = rdFingerprintGenerator
    if name == "morgan radius 2":
        return generators.GetMorganGenerator(radius=FIRST_BLOCK_RADIUS, fpSize=FIRST_BLOCK_BITS)
    if name == "morgan radius 3":
        return generators.GetMorganGenerator(radius=3, fpSize=4096)
    if name == "feature morgan radius 2":
        return generators.GetMorganGenerator(
            radius=2, fpSize=2048, atomInvariantsGenerator=generators.GetMorganFeatureAtomInvGen()
        )
    if name == "paths to 6 bonds":
        return generators.GetRDKitFPGenerator(fpSize=2048, maxPath=LONGEST_PATH)
    if name == "atom pairs":
        return generators.GetAtomPairGenerator(fpSize=2048)
    if name == "topological torsions":
        return generators.GetTopologicalTorsionGenerator(fpSize=2048)
    raise ValueError(f"no block of the raw fingerprint is named {name!r}")


class SelectedFingerprint:
    """Computes the raw fingerprint of a structure and cuts it to the selected bits.

    `selection` holds the positions of the raw fingerprint that are kept, in the order the networks' logits are in;
    `layout` names the raw fingerprint's blocks in their order, the main engine's seven when not given.

    Example: with the selection (2, 5, 4100), a structure whose raw fingerprint has the bits 5 and 4100 set gives
    the selected bits (0, 1, 1); its first-pass bits are (0, 1), the two selected positions under 4,096."""

    def __init__(self, selection: np.ndarray, layout: tuple[str, ...] = MAIN_LAYOUT):
        selection = np.asarray(selection)
        if selection.ndim != 1 or not len(selection):
            raise ValueError("the bit selection is one row of positions")
        if not layout or layout[0] != MAIN_LAYOUT[0]:
            raise ValueError(f"a raw fingerprint starts with the block {MAIN_LAYOUT[0]!r}")
        sizes = dict(RAW_BLOCKS)
        self.raw_bit_count = sum(sizes[name] for name in layout)
        if selection.min() < 0 or selection.max() >= self.raw_bit_count:
            raise ValueError(
                f"the bit selection names a position outside the raw fingerprint's {self.raw_bit_count} bits"
            )
        self.selection = selection
        self.layout = layout
        # Which of the selected bits lie in the first block, and their positions in it.
        self.first_block_places = np.where(selection < FIRST_BLOCK_BITS)[0]
        self.first_block_selection = selection[self.first_block_places]
        self._first_block = _block_generator(MAIN_LAYOUT[0])
        # A block's generator in the layout's order; None stands for the MACCS keys.
        self._blocks = tuple(None if name == MACCS_BLOCK else _block_generator(name) for name in layout)

    @property
    def bit_count(self) -> int:
        return len(self.selection)

    def raw_bits(self, smiles: str, *, first_block: np.ndarray | None = None) -> np.ndarray | None:
        """The raw bits of `smiles` as uint8 zeros and ones (16,551 in the main layout); None when RDKit cannot
        read the structure or raises on one of the fingerprints (their code reads every such error as "no
        fingerprint")."""
        try:
            with rdBase.BlockLogs():
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None:
                    return None
                return self.molecule_raw_bits(molecule, first_block=first_block)
        except Exception:  # their fingerprint reads any RDKit error as "no fingerprint"
            return None

    def molecule_raw_bits(self, molecule: Chem.Mol, *, first_block: np.ndarray | None = None) -> np.ndarray:
        """The raw bits of a structure RDKit has read. It lets RDKit's errors rise: the caller decides what an
        unreadable structure is."""
        if first_block is None:
            first_block = self._first_block.GetFingerprintAsNumPy(molecule)
        remaining = [
            np.array(list(MACCSkeys.GenMACCSKeys(molecule)), dtype=np.uint8)
            if generator is None
            else generator.GetFingerprintAsNumPy(molecule).astype(np.uint8)
            for generator in self._blocks[1:]
        ]
        return np.concatenate([first_block, *remaining])

    def selected_bits(self, smiles: str) -> np.ndarray | None:
        """The selected bits of `smiles`, uint8, in the selection's order; None as `raw_bits`."""
        raw = self.raw_bits(smiles)
        return None if raw is None else raw[self.selection]

    def first_block_bits(self, molecule: Chem.Mol) -> np.ndarray:
        """The selected bits of the first block alone, for a structure RDKit has read: what the channel's first pass
        scores a row by. They are the first `len(first_block_places)` of `selected_bits`."""
        return self._first_block.GetFingerprintAsNumPy(molecule)[self.first_block_selection]

    def packed(self, selected: np.ndarray) -> np.ndarray:
        """Selected bits as a pool row stores them: eight to a byte, the first the highest."""
        return np.packbits(selected)

    def unpacked(self, packed_rows: np.ndarray) -> np.ndarray:
        """Pool rows back as selected bits: a row a structure, uint8 zeros and ones, the padding cut."""
        return np.unpackbits(np.asarray(packed_rows), axis=1)[:, : self.bit_count]
