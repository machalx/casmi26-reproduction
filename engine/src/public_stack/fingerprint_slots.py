
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from src.common.content_hash import file_sha256
from src.common.datamodels import FrozenModel
from src.public_stack.spectral_residual_model import MANIFEST_FILE

SLOTS_FILE = "slots.json"
SLOTS = ("A", "B", "full1", "fold0")
CHANNEL_SLOTS = ("A", "B", "fold0")
PORTABLE_BANKS = (frozenset(CHANNEL_SLOTS), frozenset(SLOTS))
PHYSICAL = "project_physical_view"
# Each slot's file names in the main engine's process: its feature models, its fit, and the fit's fallback.
ENGINE_FILES = {"A": ("fe_A.pt", "fpnet_0.pt"), "B": ("fe_B.pt",), "full1": ("fpnet_full1.pt",), "fold0": ()}


class SlotFile(FrozenModel):
    """One slot's checkpoint file, its hash, where its weights come from and the export's output check."""

    file: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source: str
    release: dict[str, str | int] | None = None
    checked_views: int = Field(gt=0)


class FingerprintSlots(FrozenModel):
    """The slots a run fills, read from `slots.json`. Example: `{"A": SlotFile(file="A.pt", ...)}`."""

    slots: dict[str, SlotFile]
    # Old recorded packages predate model-bound thresholds. New channel replacements require a fitted sidecar.
    requires_channel_calibration: bool = False
    channel_gate_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @property
    def single(self) -> SlotFile | None:
        return self.slots.get("single")

    @property
    def bindings(self) -> dict[str, SlotFile]:
        return dict.fromkeys(SLOTS, self.single) if self.single else self.slots

    @model_validator(mode="after")
    def known_slots(self):
        if self.channel_gate_sha256 and not self.requires_channel_calibration:
            raise ValueError("A pinned gate artifact must be a required dependency")
        if self.single:
            if (
                set(self.slots) != {"single"}
                or self.single.file != MANIFEST_FILE
                or not self.requires_channel_calibration
            ):
                raise ValueError("A single fingerprint provider requires one portable release and calibrated gates")
            return self
        if not self.slots or not set(self.slots) <= set(SLOTS):
            raise ValueError(f"fingerprint slots are some of {SLOTS}")
        if any(slot.file == MANIFEST_FILE for slot in self.slots.values()) and (
            set(self.slots) not in PORTABLE_BANKS
            or len({(slot.file, slot.sha256) for slot in self.slots.values()}) != 1
        ):
            raise ValueError("One portable model must fill all four slots or the three PubChem slots")
        return self


class ResolvedSlots:
    """The slot files of one `slots.json`, their hashes checked: the overrides each consumer reads.

    Example: `ResolvedSlots.read(path).network_paths()` maps `NETWORK_A` to the folder's `A.pt`, and
    `engine_path("fe_A.pt", default)` gives the same file to the main engine's features."""

    def __init__(self, manifest: Path, slots: FingerprintSlots, sha256: str):
        self.manifest = manifest
        self.slots = slots
        self.sha256 = sha256

    @classmethod
    def read(cls, manifest: Path) -> "ResolvedSlots":
        manifest = manifest.resolve()
        slots = FingerprintSlots.model_validate_json(manifest.read_text(encoding="utf-8"))
        for name, slot in slots.slots.items():
            path = manifest.parent / slot.file
            if path.parent != manifest.parent or file_sha256(path) != slot.sha256:
                raise ValueError(f"the {name} slot file differs from {manifest.name}: {slot.file}")
        return cls(manifest, slots, file_sha256(manifest))

    def path(self, slot: str) -> Path:
        return self.manifest.parent / self.slots.bindings[slot].file

    def network_paths(self) -> dict[str, Path]:
        """The slot files by the network path our banks load (`NETWORK_A`, `NETWORK_B`, `FULL_NETWORK`)."""
        return {slot_network(slot): self.path(slot) for slot in self.slots.bindings}

    def engine_path(self, file_name: str, default: Path) -> Path:
        """The file the main engine's process loads for one of their file names: a slot's, or `default`."""
        if self.slots.single and file_name == "fe_D.pt":
            return self.path("A")
        for slot in self.slots.bindings:
            if file_name in ENGINE_FILES[slot]:
                return self.path(slot)
        return default

    def files(self) -> set[str]:
        """The slot files, as the main engine's process names the paths it loads."""
        return {str(self.path(slot)) for slot in self.slots.bindings}

    def record(self) -> dict[str, str]:
        """What a run keeps of its slots: the manifest's hash and each slot's file hash and source."""
        record = {"fingerprint_slots": self.sha256}
        if self.slots.single:
            record["single_main_provider"] = self.slots.single.sha256
        for name, slot in sorted(self.slots.bindings.items()):
            record[f"fingerprint_slot.{name}"] = f"{slot.source} {slot.sha256}"
        return record


def slot_network(slot: str) -> str:
    """The network path under their input folder that a slot stands in for, as our banks name it. Imported here, so
    that the main engine's process, which reads only `engine_path`, loads none of our networks' code."""
    from src.public_stack.repository.fingerprint_checkpoint_repository import (
        FOLD_SAFE_NETWORK,
        FULL_NETWORK,
        NETWORK_A,
        NETWORK_B,
    )

    return {"A": NETWORK_A, "B": NETWORK_B, "full1": FULL_NETWORK, "fold0": FOLD_SAFE_NETWORK}[slot]


class OnceBank:
    """One slot file that the main engine reads in several places (its fit and the `fe_A` and `fe_B` feature views),     as one of their banks of one network, loaded once."""

    def __init__(self, bank: Any, remembered: int = 4):
        self.bank = bank
        self.models = bank.models
        self.nbits = bank.nbits
        self.remembered = remembered
        self.computed = 0
        self.cache_hits = 0
        self._recent: list[tuple[tuple, Any]] = []

    def logits_el_each(self, items: Sequence[dict], bs: int = 64) -> Any:
        key = tuple(_item_key(item) for item in items)
        for seen, outputs in self._recent:
            if seen == key:
                self.cache_hits += 1
                return outputs
        outputs = self.bank.logits_el_each(items, bs)
        self.computed += 1
        self._recent = [*self._recent[1 - self.remembered :], (key, outputs)]
        return outputs

    def logits_el(self, items: Sequence[dict], bs: int = 64) -> Any:
        logits, elements = self.logits_el_each(items, bs)
        return logits[0], elements[0]

    def logits(self, items: Sequence[dict], bs: int = 64) -> Any:
        return self.logits_el(items, bs)[0]


def _item_key(item: dict) -> tuple:
    """A view item of their engine as comparable values: its peaks' bytes and its acquisition numbers."""
    fields = (item[name] for name in ("mz", "it", "prec", "adduct_ix", "ce", "ce_known", "n_merged", "mode"))
    return (item.get(PHYSICAL), *(value.tobytes() if hasattr(value, "tobytes") else value for value in fields))
