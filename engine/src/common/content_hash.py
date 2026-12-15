
import hashlib
import json
from pathlib import Path
from typing import Any

# The key of the weights' hash in a network's description (`model.json`).
WEIGHTS_HASH_KEY = "weights_sha256"
# Appended to a table's file name: `structure_database.parquet.sha256` holds that table's hash.
HASH_SUFFIX = ".sha256"
_CHUNK_BYTES = 1 << 22

FINGERPRINT_LENGTH = 10


def file_sha256(path: Path) -> str:
    """The SHA-256 of the content of `path`, as 64 hexadecimal characters."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def content_sha256(content: Any) -> str:
    """SHA-256 of JSON content independent of whitespace and dictionary key order."""
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def content_fingerprint(content: Any) -> str:
    """The first ten characters of the canonical JSON content hash."""
    return content_sha256(content)[:FINGERPRINT_LENGTH]


def described_hash(description_path: Path, key: str = WEIGHTS_HASH_KEY) -> str | None:
    """The hash stored under `key` in the network description at `description_path`: the weights' unless another
    key is named. None when it has none, or when there is no description."""
    if not description_path.exists():
        return None
    return json.loads(description_path.read_text(encoding="utf-8")).get(key)


def describe_hash(description_path: Path, hashed_path: Path, key: str = WEIGHTS_HASH_KEY) -> str:
    """Compute the hash of `hashed_path` (the weights, or another file of the network) and store it under `key` in
    the description at `description_path`, whose other entries stay as they are. Returns the hash."""
    description = json.loads(description_path.read_text(encoding="utf-8"))
    description[key] = file_sha256(hashed_path)
    description_path.write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
    return description[key]


def hash_file_beside(path: Path) -> Path:
    """Where the hash of the table at `path` is kept: `table.parquet` has `table.parquet.sha256`."""
    return path.with_name(path.name + HASH_SUFFIX)


def stored_hash(path: Path) -> str | None:
    """The hash stored beside the table at `path`; None when it has none."""
    hash_path = hash_file_beside(path)
    return hash_path.read_text(encoding="utf-8").strip() if hash_path.exists() else None


def store_hash(path: Path) -> str:
    """Compute the hash of the table at `path` and store it beside the table. Returns the hash."""
    content_hash = file_sha256(path)
    hash_file_beside(path).write_text(content_hash + "\n", encoding="utf-8")
    return content_hash
