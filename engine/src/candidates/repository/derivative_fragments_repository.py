"""The fragments of a derivative table's rows (`fingerprint derivative-fragments`), in `data/external/derivative_fragments/NAME/`."""

import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np

from src.common.content_hash import file_sha256

DERIVATIVE_FRAGMENTS_DIRECTORY = Path("external") / "derivative_fragments"
MANIFEST_FILE = "manifest.json"
PART_ARRAYS = ("first_row", "counts", "offsets", "masses", "costs")
MASS_ONLY_ARRAYS = ("first_row", "counts", "offsets", "masses")
DEFAULT_MAX_CACHED_PARTS = 4


class DerivativeFragmentsRepository:
    """Saves and loads the shards of a derivative table's fragments by name, in `data_dir`."""

    def __init__(self, data_dir: Path, *, max_cached_parts: int = DEFAULT_MAX_CACHED_PARTS):
        self.directory = data_dir / DERIVATIVE_FRAGMENTS_DIRECTORY
        # Bounded LRU of recently read parts (default 4: holds main PubChem window + 3 edit windows without thrashing).
        self._max_cached_parts = max(1, int(max_cached_parts))
        self._parts_cache: OrderedDict[tuple[str, int], dict[str, np.ndarray]] = OrderedDict()
        self._manifests: dict[str, dict] = {}

    def folder(self, name: str) -> Path:
        return self.directory / name

    def part_path(self, name: str, number: int) -> Path:
        return self.folder(name) / f"part-{number:05d}.npz"

    def has_part(self, name: str, number: int) -> bool:
        return self.part_path(name, number).exists()

    def save_part(
        self,
        name: str,
        number: int,
        first_row: int,
        counts: np.ndarray,
        offsets: np.ndarray,
        masses: np.ndarray,
        costs: np.ndarray,
    ) -> Path:
        """Write one part whole: compressed, to a temporary file, then renamed."""
        if len(offsets) != len(counts) + 1 or int(offsets[-1]) != len(masses) or len(masses) != len(costs):
            raise ValueError("a part's offsets do not fit its counts, masses and costs")
        path = self.part_path(name, number)
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(f".{path.stem}.unfinished.npz")
        np.savez_compressed(
            staging,
            first_row=np.asarray([first_row], dtype=np.int64),
            counts=counts.astype(np.int32, copy=False),
            offsets=offsets.astype(np.int64, copy=False),
            masses=masses.astype(np.uint32, copy=False),
            costs=costs.astype(np.uint8, copy=False),
        )
        os.replace(staging, path)
        return path

    def load_part(self, name: str, number: int) -> dict[str, np.ndarray]:
        with np.load(self.part_path(name, number), allow_pickle=False) as arrays:
            return {key: arrays[key] for key in PART_ARRAYS}

    def load_part_masses(self, name: str, number: int) -> dict[str, np.ndarray]:
        """Load one shard without the unused `costs` array (for one-bond stores read via `row_masses`)."""
        with np.load(self.part_path(name, number), allow_pickle=False) as arrays:
            return {key: arrays[key] for key in MASS_ONLY_ARRAYS}

    def has_manifest(self, name: str) -> bool:
        return (self.folder(name) / MANIFEST_FILE).exists()

    def save_manifest(self, name: str, manifest: dict) -> Path:
        path = self.folder(name) / MANIFEST_FILE
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        self._manifests[name] = manifest
        return path

    def manifest(self, name: str) -> dict:
        cached = self._manifests.get(name)
        if cached is not None:
            return cached
        path = self.folder(name) / MANIFEST_FILE
        if not path.exists():
            raise FileNotFoundError(f"{self.folder(name)} has no {MANIFEST_FILE}: the fragments are unfinished")
        loaded = json.loads(path.read_text())
        self._manifests[name] = loaded
        return loaded

    def manifest_path(self, name: str) -> Path:
        return self.folder(name) / MANIFEST_FILE

    def content_hash(self, name: str) -> str:
        return file_sha256(self.manifest_path(name))

    def _row_slices(self, name: str, rows: np.ndarray) -> tuple[list[dict], np.ndarray, np.ndarray]:
        parts = self.manifest(name)["parts"]
        firsts = np.array([part["first_row"] for part in parts], dtype=np.int64)
        wanted = np.asarray(rows, dtype=np.int64)
        if not len(wanted):
            return parts, wanted, np.empty(0, dtype=np.int64)
        places = np.searchsorted(firsts, wanted, side="right") - 1
        ends = np.array([part["first_row"] + part["rows"] for part in parts], dtype=np.int64)
        invalid = (places < 0) | (wanted >= ends[np.clip(places, 0, max(len(ends) - 1, 0))])
        if invalid.any():
            bad = int(wanted[np.flatnonzero(invalid)[0]])
            raise ValueError(f"the fragments {name!r} hold no row {bad}")
        return parts, wanted, places

    def rows(self, name: str, rows: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each of `rows`' fragment masses (uint32, 0.00001 Da, increasing) and costs, in the order given; empty for a         row RDKit could not read."""
        parts, wanted, places = self._row_slices(name, rows)
        found: list[tuple[np.ndarray, np.ndarray]] = [(np.zeros(0, np.uint32), np.zeros(0, np.uint8))] * len(wanted)
        if not len(wanted):
            return found
        for place in np.unique(places):
            part = parts[int(place)]
            arrays = self._part(name, int(part["number"]))
            offsets, masses, costs = arrays["offsets"], arrays["masses"], arrays["costs"]
            indices = np.flatnonzero(places == place)
            locals_ = wanted[indices] - int(part["first_row"])
            starts = offsets[locals_]
            stops = offsets[locals_ + 1]
            for idx, start, stop in zip(indices.tolist(), starts.tolist(), stops.tolist(), strict=True):
                found[idx] = (masses[start:stop].copy(), costs[start:stop].copy())
        return found

    def row_masses(self, name: str, rows: np.ndarray) -> list[np.ndarray]:
        """Each of `rows`' fragment masses alone (uint32, 0.00001 Da, increasing), avoiding unused `costs` copies for
        one-bond stores (`pubchem-b1`)."""
        parts, wanted, places = self._row_slices(name, rows)
        found: list[np.ndarray] = [np.zeros(0, np.uint32)] * len(wanted)
        if not len(wanted):
            return found
        for place in np.unique(places):
            part = parts[int(place)]
            arrays = self._part(name, int(part["number"]), include_costs=False)
            offsets, masses = arrays["offsets"], arrays["masses"]
            indices = np.flatnonzero(places == place)
            locals_ = wanted[indices] - int(part["first_row"])
            starts = offsets[locals_]
            stops = offsets[locals_ + 1]
            for idx, start, stop in zip(indices.tolist(), starts.tolist(), stops.tolist(), strict=True):
                found[idx] = masses[start:stop].copy()
        return found

    def _part(self, name: str, number: int, *, include_costs: bool = True) -> dict[str, np.ndarray]:
        key = (name, number)
        cached = self._parts_cache.get(key)
        if cached is not None and (not include_costs or "costs" in cached):
            self._parts_cache.move_to_end(key)
            return cached
        loaded = self.load_part(name, number) if include_costs else self.load_part_masses(name, number)
        self._parts_cache[key] = loaded
        self._parts_cache.move_to_end(key)
        while len(self._parts_cache) > self._max_cached_parts:
            self._parts_cache.popitem(last=False)
        return loaded
