"""Spectral library files read as data: MGF text, and JSON arrays too large to load at once (MoNA, GNPS).

Nothing in a library file is ever run: an MGF is read line by line, a JSON array one item at a time with the
standard library's decoder.

Example MGF record: the lines between `BEGIN IONS` and `END IONS`; `KEY=value` lines are fields (keys upper-cased),
lines of two numbers are peaks.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

# Characters read from a JSON stream at a time.
JSON_CHUNK = 1 << 22


TIMSTOF = "timsTOF"
ORBITRAP = "Orbitrap"
QTOF = "QTOF"
ION_TRAP = "ion trap"
OTHER = "other"
UNKNOWN = "unknown"


def instrument_kind(*descriptions: str | None) -> str:
    """The kind of mass analyser the descriptions name, the first that names one: timsTOF (the test's), Orbitrap,
    QTOF, ion trap, other, or unknown. Example: ("Bruker timsTOF Pro 2", "Q-TOF") is timsTOF; "LC-ESI-QFT" (a
    Q Exactive) is Orbitrap; "LC-ESI-QTOF" is QTOF."""
    for description in descriptions:
        text = (description or "").strip().casefold()
        if not text or text in {"nan", "none", "n/a", "unknown"}:
            continue
        if "tims" in text:
            return TIMSTOF
        if any(word in text for word in ("orbitrap", "exactive", "qft", "-ft", "itft", "fusion", "lumos", "id-x")):
            return ORBITRAP
        if any(word in text for word in ("tof", "synapt", "xevo", "impact", "maxis", "compact", "tripletof")):
            return QTOF
        if any(word in text for word in ("trap", "lcq", "ltq", "-it", "qit", "amazon", "esquire")):
            return ION_TRAP
        return OTHER
    return UNKNOWN


def mgf_records(path: Path) -> Iterator[tuple[dict[str, str], list[tuple[float, float]]]]:
    """Each record of an MGF file: its fields and its peaks (m/z, intensity). A peak line that isn't two numbers is
    skipped."""
    fields: dict[str, str] = {}
    peaks: list[tuple[float, float]] = []
    inside = False
    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            if line == "BEGIN IONS":
                fields, peaks, inside = {}, [], True
            elif line == "END IONS":
                if inside:
                    yield fields, peaks
                inside = False
            elif inside:
                if line[0].isdigit():
                    values = line.replace("\t", " ").split()
                    try:
                        peaks.append((float(values[0]), float(values[1])))
                    except (IndexError, ValueError):
                        continue
                elif "=" in line:
                    key, _, value = line.partition("=")
                    fields[key.strip().upper()] = value.strip()


def msp_records(path: Path) -> Iterator[tuple[dict[str, str], list[tuple[float, float]]]]:
    """Each record of an MSP file (MS-DIAL's, NIST's text format): its fields, names upper-cased ("Comment" and
    "COMMENT" are one), and its peaks (m/z, intensity) after "Num Peaks". A blank line ends a record."""
    fields: dict[str, str] = {}
    peaks: list[tuple[float, float]] = []
    with path.open(encoding="utf-8", errors="replace") as file:
        for raw in file:
            line = raw.strip()
            if not line:
                if fields:
                    yield fields, peaks
                fields, peaks = {}, []
                continue
            if line[0].isdigit() and "NUM PEAKS" in fields:
                values = line.replace("\t", " ").split()
                try:
                    peaks.append((float(values[0]), float(values[1])))
                except (IndexError, ValueError):
                    continue
            elif ":" in line:
                key, _, value = line.partition(":")
                fields[key.strip().upper()] = value.strip()
    if fields:
        yield fields, peaks


def json_array_items(stream: TextIO) -> Iterator[Any]:
    """Each item of the JSON array `stream` holds, decoded one at a time, so a 5 GB file never sits in memory whole.

    Example: a stream of `[{"a": 1}, {"a": 2}]` yields {"a": 1}, then {"a": 2}.
    """
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    started = False
    finished = False
    while not finished:
        chunk = stream.read(JSON_CHUNK)
        buffer = buffer[position:] + chunk
        position = 0
        while True:
            while position < len(buffer) and buffer[position] in " \t\r\n,":
                position += 1
            if not started:
                if position < len(buffer):
                    if buffer[position] != "[":
                        raise ValueError("the stream is not a JSON array")
                    started = True
                    position += 1
                    continue
                break
            if position < len(buffer) and buffer[position] == "]":
                finished = True
                break
            try:
                item, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                if not chunk:
                    raise
                break
            yield item
            position = end
        if not chunk and not finished:
            if buffer[position:].strip():
                raise ValueError("the JSON array ends early")
            break
