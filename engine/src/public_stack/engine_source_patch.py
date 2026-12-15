
import hashlib
from pathlib import Path

from src.public_stack.datamodels import SourcePatchReceipt

# The file of the package that is patched, below the package's code folder.
PATCHED_FILE = "casmi/engine.py"
# What the shipped line asks the most frequent adduct of, and what the patched line asks it of.
REPLACED = "ad = max(set(adducts), key=adducts.count)"
REPLACEMENT = "ad = max(adducts, key=adducts.count)"
# The SHA-256 of the shipped file and of the patched one, as their run's receipt has them.
SHIPPED_SHA256 = "d914bf9d5eb56cfff434b5d53a4d55881b97697aa834a627d9932a4f8c650d27"
PATCHED_SHA256 = "e4943fb26a8141f47ea95e744910c2d0f4746e36e72ef43e3263e7f327cfc0b5"
COMPILED_FOLDER = "__pycache__"
COMPILED_SUFFIX = ".pyc"


class EngineSourcePatch:
    """Lays the engine's package out in a working folder with one line of one file replaced.

    `shipped_sha256` and `patched_sha256` are what the two files must hash to; None checks neither (a test's tree).

    Example: `EngineSourcePatch().applied(code, work)` leaves `work/casmi/engine.py` as a file of 26,444 bytes and
    `work/casmi/chem.py` as a link to `code/casmi/chem.py`."""

    def __init__(
        self,
        patched_file: str = PATCHED_FILE,
        replaced: str = REPLACED,
        replacement: str = REPLACEMENT,
        shipped_sha256: str | None = SHIPPED_SHA256,
        patched_sha256: str | None = PATCHED_SHA256,
    ):
        self.patched_file = patched_file
        self.replaced = replaced
        self.replacement = replacement
        self.shipped_sha256 = shipped_sha256
        self.patched_sha256 = patched_sha256

    def applied(self, source_folder: Path, work_folder: Path) -> SourcePatchReceipt:
        """The package of `source_folder` laid out in `work_folder`, patched. Raises ValueError when the shipped
        file does not hold the replaced text exactly once, when the working folder is inside the source or holds
        something else already, and when a hash is not the expected one."""
        source_folder = source_folder.resolve(strict=True)
        shipped_file = source_folder / self.patched_file
        shipped = shipped_file.read_bytes()
        text = shipped.decode("utf-8")
        if text.count(self.replaced) != 1:
            raise ValueError(f"{shipped_file} holds the patched line {text.count(self.replaced)} times, not once")
        patched = text.replace(self.replaced, self.replacement, 1).encode("utf-8")
        receipt = SourcePatchReceipt(
            source_folder=str(source_folder),
            work_folder=str(work_folder),
            original_sha256=hashlib.sha256(shipped).hexdigest(),
            patched_sha256=hashlib.sha256(patched).hexdigest(),
        )
        self._checked_hashes(receipt)
        resolved_work = work_folder.resolve()
        if source_folder == resolved_work or source_folder in resolved_work.parents:
            raise ValueError(f"the working folder {work_folder} is the shipped package or inside it")
        work_folder.mkdir(parents=True, exist_ok=True)
        for source in sorted(source_folder.rglob("*")):
            if COMPILED_FOLDER in source.parts or source.suffix == COMPILED_SUFFIX:
                continue
            target = work_folder / source.relative_to(source_folder)
            if source.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif source == shipped_file:
                self._written(target, patched)
            else:
                self._linked(target, source)
        if shipped_file.read_bytes() != shipped:
            raise ValueError(f"{shipped_file} changed while it was being patched")
        return receipt

    def _checked_hashes(self, receipt: SourcePatchReceipt) -> None:
        if self.shipped_sha256 is not None and receipt.original_sha256 != self.shipped_sha256:
            raise ValueError(f"the shipped {self.patched_file} hashes to {receipt.original_sha256}: another release")
        if self.patched_sha256 is not None and receipt.patched_sha256 != self.patched_sha256:
            raise ValueError(f"the patched {self.patched_file} hashes to {receipt.patched_sha256}, not to theirs")

    @staticmethod
    def _written(target: Path, patched: bytes) -> None:
        if target.is_symlink():
            raise ValueError(f"{target} is a link: the patched file must be a file of the working folder")
        if target.exists():
            if target.read_bytes() != patched:
                raise ValueError(f"{target} exists with other content than the patch writes")
            return
        target.write_bytes(patched)

    @staticmethod
    def _linked(target: Path, source: Path) -> None:
        if target.is_symlink():
            if target.resolve(strict=True) != source.resolve(strict=True):
                raise ValueError(f"{target} links to another file than {source}")
            return
        if target.exists():
            raise ValueError(f"{target} exists and is not a link to the shipped file")
        target.symlink_to(source)
