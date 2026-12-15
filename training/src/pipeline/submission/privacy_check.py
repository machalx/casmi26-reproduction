"""Pre-push privacy checks and JSON manifest sanitization for Kaggle uploads."""

import json
import re
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from src.common.content_hash import file_sha256
from src.pipeline.submission.dataset_files import place

TEXT_SUFFIXES = frozenset({".json", ".jsonl", ".txt", ".md", ".tsv", ".yaml", ".yml", ".ipynb", ".py"})
MAX_TEXT_SCAN_BYTES = 20_000_000
_LOCAL_HOME_PREFIX = re.compile(r"^(file:)?(/(?:h[o]me|u[s]ers)/.+)$", re.I)
_URL_PATTERN = re.compile(r"https?://\S+")
_INCHIKEY14_PATTERN = re.compile(r"\b[A-Z]{14}\b")
_STRUCTURAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local-home-path", re.compile(r"(?:^|[\s\"'=:,(])(?:file:)?/(?:h[o]me|u[s]ers)/[A-Za-z0-9._-]+", re.I)),
    (
        "private-ipv4",
        re.compile(
            r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d{1,3}\.\d{1,3}\b"
        ),
    ),
    ("infrastructure-vm-name", re.compile(r"\binstance-\d{8}-\d{6}\b", re.I)),
    ("infrastructure-zone", re.compile(r"\b(?:eu|us|asia)[a-z]*-(?:west|east|central|north|south)\d-[a-z]\b", re.I)),
    ("infrastructure-project-id", re.compile(r"\bproject-[0-9a-f]{8}\b", re.I)),
    ("hidden-local-path", re.compile(r"\.[a-z][a-z0-9_-]*/[a-z][a-z0-9_-]*/", re.I)),
    ("generated-footer", re.compile(r"Generated with \[[^\]]+\]\(https?://", re.I)),
)


def relative_source_path(path: Path, data_dir: Path | None = None) -> str:
    """Represent a local source path without OS home prefixes: relative to `data_dir`, after `data/`, or basename."""
    if not path.is_absolute():
        return path.as_posix()
    resolved = path.resolve()
    if data_dir is not None:
        try:
            return resolved.relative_to(data_dir.resolve()).as_posix()
        except ValueError:
            pass
    parts = resolved.parts
    if "data" in parts:
        last_data = len(parts) - 1 - parts[::-1].index("data")
        tail = parts[last_data + 1 :]
        if tail:
            return PurePosixPath(*tail).as_posix()
    return resolved.name


def relativize_local_path(text: str, data_dir: Path | None = None) -> str:
    """Strip any OS home directory prefix from a local path string (optionally prefixed with `file:`)."""
    match = _LOCAL_HOME_PREFIX.match(text)
    if match is None:
        return text
    prefix, raw_path = match.group(1) or "", match.group(2)
    if data_dir is not None:
        base = data_dir.resolve().as_posix().rstrip("/") + "/"
        if raw_path.startswith(base):
            return f"{prefix}{raw_path[len(base) :]}"
    if "/data/" in raw_path:
        tail = raw_path.rsplit("/data/", 1)[1]
        if tail:
            return f"{prefix}{tail}"
    return f"{prefix}{PurePosixPath(raw_path).name}"


def sanitize_json_value(value: Any, data_dir: Path | None = None) -> tuple[Any, bool]:
    """Recursively relativize local home paths and drop string-valued `machine` keys from a JSON object."""
    if isinstance(value, str):
        cleaned = relativize_local_path(value, data_dir=data_dir)
        return cleaned, cleaned != value
    if isinstance(value, list):
        changed = False
        items = []
        for item in value:
            cleaned, item_changed = sanitize_json_value(item, data_dir=data_dir)
            items.append(cleaned)
            changed = changed or item_changed
        return items, changed
    if isinstance(value, dict):
        changed = False
        result: dict[str, Any] = {}
        for key, item in value.items():
            if key == "machine" and isinstance(item, str):
                changed = True
                continue
            cleaned_key = relativize_local_path(key, data_dir=data_dir) if isinstance(key, str) else key
            cleaned_item, item_changed = sanitize_json_value(item, data_dir=data_dir)
            result[cleaned_key] = cleaned_item
            changed = changed or item_changed or cleaned_key != key
        return result, changed
    return value, False


def place_sanitized(source: Path, destination: Path, data_dir: Path | None = None) -> None:
    """Stage `source` at `destination`, writing a sanitized copy for JSON files that hold local paths or `machine`."""
    resolved = source.resolve(strict=True)
    if resolved.suffix.lower() != ".json":
        place(resolved, destination)
        return
    try:
        parsed = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        place(resolved, destination)
        return
    sanitized, changed = sanitize_json_value(parsed, data_dir=data_dir)
    if not changed:
        place(resolved, destination)
        return
    encoded = (json.dumps(sanitized, indent=2) + "\n").encode("utf-8")
    if destination.exists():
        if destination.read_bytes() != encoded:
            raise ValueError(f"{destination} exists with other content")
        return
    destination.write_bytes(encoded)


def check_text_privacy(label: str, text: str) -> list[str]:
    """Scan text line-by-line for structural local-path, private-IP, host, or hidden-local leaks."""
    findings: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        scrubbed = _INCHIKEY14_PATTERN.sub("", line)
        no_urls = _URL_PATTERN.sub("", scrubbed)
        for rule, pattern in _STRUCTURAL_PATTERNS:
            target = scrubbed if rule == "generated-footer" else no_urls
            if pattern.search(target):
                findings.append(f"{label}:{lineno} ({rule}): {line.strip()[:120]}")
    return findings


def check_kernel_metadata(metadata_path: Path) -> list[str]:
    """Verify a Kaggle kernel's metadata keeps the notebook private and offline."""
    if not metadata_path.is_file():
        return [f"{metadata_path}: missing kernel-metadata.json"]
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"{metadata_path}: unreadable JSON ({error})"]
    findings: list[str] = []
    if metadata.get("is_private") is not True:
        findings.append(f"{metadata_path}: is_private must be true (got {metadata.get('is_private')!r})")
    if metadata.get("enable_internet") is not False:
        findings.append(f"{metadata_path}: enable_internet must be false (got {metadata.get('enable_internet')!r})")
    return findings


def check_wheel_privacy(wheel_path: Path) -> list[str]:
    """Scan text members inside a built project wheel for structural privacy violations."""
    findings: list[str] = []
    if zipfile.is_zipfile(wheel_path):
        with zipfile.ZipFile(wheel_path) as archive:
            for member in archive.namelist():
                if member.endswith("/RECORD"):
                    continue
                suffix = PurePosixPath(member).suffix.lower()
                if (
                    suffix
                    and suffix not in TEXT_SUFFIXES
                    and not member.endswith(("/METADATA", "/WHEEL", "/entry_points.txt"))
                ):
                    continue
                text = archive.read(member).decode("utf-8", errors="replace")
                findings.extend(check_text_privacy(f"{wheel_path.name}:{member}", text))
        return findings
    if wheel_path.is_file() and wheel_path.stat().st_size <= MAX_TEXT_SCAN_BYTES:
        text = wheel_path.read_text(encoding="utf-8", errors="replace")
        findings.extend(check_text_privacy(wheel_path.name, text))
    return findings


def check_kaggle_bundle_privacy(notebook_folder: Path, dataset_folder: Path | None = None) -> list[str]:
    """Run pre-push privacy checks on a Kaggle notebook folder and (when present) its staged dataset folder."""
    findings = check_kernel_metadata(notebook_folder / "kernel-metadata.json")
    for path in sorted(notebook_folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES and path.stat().st_size <= MAX_TEXT_SCAN_BYTES:
            text = path.read_text(encoding="utf-8", errors="replace")
            findings.extend(check_text_privacy(path.relative_to(notebook_folder).as_posix(), text))
    if dataset_folder is not None and dataset_folder.is_dir():
        for path in sorted(dataset_folder.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(dataset_folder).as_posix()
            if path.name.startswith("casmi26-") and path.suffix == ".whl":
                findings.extend(check_wheel_privacy(path))
            elif path.suffix.lower() in TEXT_SUFFIXES and path.stat().st_size <= MAX_TEXT_SCAN_BYTES:
                text = path.read_text(encoding="utf-8", errors="replace")
                findings.extend(check_text_privacy(rel, text))
    return findings


def staged_file_digest(path: Path) -> tuple[str, int]:
    """Return `(sha256, size)` of a staged file on disk."""
    return file_sha256(path), path.stat().st_size
