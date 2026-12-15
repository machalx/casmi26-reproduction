
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import pyarrow.parquet as pq

from src.candidates.repository.pubchem_structure_repository import pubchem_members
from src.candidates.structure_table import EXACT_MASS
from src.chem.adduct import TEST_ADDUCTS
from src.common.content_hash import file_sha256
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE, ORGANIZER_SOURCES
from src.spectra.repository.competition_data_repository import ADDUCT, SOURCE, STRUCTURE_KEY

_FULL_KEY = re.compile("[A-Z]{14}-[A-Z]{10}-[A-Z]")


def catalog_diff(old_core: Path, new_core: Path, old_pubchem: Path, new_pubchem: Path) -> dict:
    """Count COCONUT key changes and their overlap with both PubChem releases."""

    def masses(path: Path) -> dict[str, float]:
        table = pq.read_table(path, columns=[STRUCTURE_KEY, EXACT_MASS])
        return dict(zip(*(column.to_pylist() for column in table.columns), strict=True))

    old, new = masses(old_core), masses(new_core)
    added = new.keys() - old.keys()
    removed = old.keys() - new.keys()
    kept = old.keys() & new.keys()
    wanted = added | removed
    old_members = pubchem_members(old_pubchem, wanted)
    new_members = pubchem_members(new_pubchem, wanted)

    def mass_counts(keys: set[str], masses_by_key: dict[str, float]) -> dict:
        bins = tuple(pairwise((0, 157, 300, 500, 800, 1159, float("inf"))))
        counts = dict.fromkeys([f"{lo:g}-{hi:g}" for lo, hi in bins], 0)
        for key in keys:
            mass = masses_by_key[key]
            for lo, hi in bins:
                if lo <= mass < hi:
                    counts[f"{lo:g}-{hi:g}"] += 1
                    break
        return counts

    return {
        "previous": {"core_keys": len(old), "pubchem_rows": pq.ParquetFile(old_pubchem).metadata.num_rows},
        "current": {"core_keys": len(new), "pubchem_rows": pq.ParquetFile(new_pubchem).metadata.num_rows},
        "added": {
            "keys": len(added),
            "by_mass_da": mass_counts(added, new),
            "in_previous_pubchem": len(added & old_members),
            "in_current_pubchem": len(added & new_members),
        },
        "removed": {
            "keys": len(removed),
            "by_mass_da": mass_counts(removed, old),
            "in_previous_pubchem": len(removed & old_members),
            "in_current_pubchem": len(removed & new_members),
        },
        "kept": {"keys": len(kept), "by_mass_da": mass_counts(kept, new)},
    }


def training_census(train_path: Path) -> dict:
    """Count scans and distinct deposited structures per original source, before split exclusions."""
    keys = defaultdict(set)
    counts = defaultdict(Counter)
    units = defaultdict(Counter)
    instruments = defaultdict(Counter)
    adducts = defaultdict(Counter)
    first_energy = {}
    paired_keys = defaultdict(set)
    paired_protonated = defaultdict(set)
    columns = [SOURCE, STRUCTURE_KEY, ADDUCT, "instrument_type", "collision_energy_orig_units", "collision_energy_ev"]
    for batch in pq.ParquetFile(train_path).iter_batches(columns=columns):
        for source, key, adduct, instrument, unit, energies in zip(
            *(c.to_pylist() for c in batch.columns), strict=True
        ):
            source = source or "(missing)"
            row = counts[source]
            row["scans"] += 1
            if key:
                keys[source].add(key)
            units[source][unit or "(missing)"] += 1
            instruments[source][instrument or "(missing)"] += 1
            adducts[source][adduct or "(missing)"] += 1
            if adduct in TEST_ADDUCTS:
                row["test_adduct_scans"] += 1
                finite = sum(e is not None and math.isfinite(e) for e in energies or [])
                if finite == 0:
                    row["no_energy"] += 1
                elif finite == 1:
                    row["single_energy"] += 1
                else:
                    row["multiple_energies"] += 1
                if key and unit == "eV" and len(energies or []) == 1 and finite == 1:
                    previous = first_energy.setdefault((source, key, adduct), energies[0])
                    if previous != energies[0]:
                        paired_keys[source].add(key)
                        if adduct == "[M+H]+":
                            paired_protonated[source].add(key)
    source_count = Counter(key for members in keys.values() for key in members)
    return {
        "schema_version": 1,
        "training_sha256": file_sha256(train_path),
        "scans": sum(row["scans"] for row in counts.values()),
        "unique_keys": len(set().union(*keys.values())),
        "sources": {
            source: {
                **{
                    k: counts[source][k]
                    for k in ("scans", "test_adduct_scans", "no_energy", "single_energy", "multiple_energies")
                },
                "keys": len(keys[source]),
                "keys_exclusive_to_source": sum(source_count[k] == 1 for k in keys[source]),
                "keys_with_paired_single_ev": len(paired_keys[source]),
                "protonated_keys_with_paired_single_ev": len(paired_protonated[source]),
                "original_energy_units": units[source],
                "instruments": instruments[source],
                "adducts": adducts[source],
            }
            for source in counts
        },
    }


def panel_inventory(train_path: Path, structures_path: Path) -> dict:
    """Count candidate molecules for new panels before model, family and acquisition exclusions."""
    organizer_sources = {*ORGANIZER_SOURCES, DEFAULT_HELD_OUT_SOURCE}
    historical = set()
    organizer_timstof = set()
    public = set()
    source_keys = defaultdict(set)
    columns = [SOURCE, STRUCTURE_KEY, ADDUCT, "instrument_type"]
    for batch in pq.ParquetFile(train_path).iter_batches(columns=columns):
        for source, key, adduct, instrument in zip(*(c.to_pylist() for c in batch.columns), strict=True):
            if source == DEFAULT_HELD_OUT_SOURCE and key:
                historical.add(key)
            if not key or not source or adduct not in TEST_ADDUCTS:
                continue
            source_keys[source].add(key)
            if source in organizer_sources:
                if (instrument or "").casefold() == "timstof":
                    organizer_timstof.add(key)
            else:
                public.add(key)
    database = set(pq.read_table(structures_path, columns=[STRUCTURE_KEY]).column(0).unique().to_pylist())
    occurrences = Counter(k for members in source_keys.values() for k in members)
    multiple_sources = {k for k, count in occurrences.items() if count >= 2}
    cohorts = {
        "historical_with_test_adduct": historical & set(occurrences),
        "organizer_timstof_excluding_historical": organizer_timstof - historical,
        "public_excluding_historical": public - historical,
        "organizer_timstof_and_public_excluding_historical": (organizer_timstof & public) - historical,
    }
    return {
        "schema_version": 1,
        "training_sha256": file_sha256(train_path),
        "structure_table_sha256": file_sha256(structures_path),
        "cohorts": {
            name: {
                "keys": len(members),
                "in_external_structure_table": len(members & database),
                "in_multiple_ingest_sources": len(members & multiple_sources),
                "in_structure_table_and_multiple_sources": len(members & database & multiple_sources),
            }
            for name, members in cohorts.items()
        },
    }


def _massbank_records(path: Path) -> Iterator[dict]:
    fields = {"Spectrum_type", "Instrument_type", "InChIKey", "Precursor_type", "Num Peaks"}
    record = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("Name:"):
                if record is not None:
                    yield record
                record = {}
            elif record is not None:
                field, _, value = line.partition(":")
                if field in fields:
                    record[field] = value.strip()
    if record is not None:
        yield record


def _reference_pairs(path: Path, source_format: str) -> Iterator[tuple[str, str] | None]:
    """Yield one outcome per input row, including rejected rows in the denominator."""
    if source_format == "massbank-msp":
        for row in _massbank_records(path):
            if (
                row.get("Spectrum_type", "").upper() == "MS2"
                and "LC-ESI" in row.get("Instrument_type", "").upper()
                and int(row.get("Num Peaks", 0)) > 0
            ):
                yield _eligible_pair(row.get("InChIKey"), row.get("Precursor_type"))
            else:
                yield None
    elif source_format == "gnps-slim":
        for row in json.loads(path.read_text(encoding="utf-8")):
            yield _eligible_pair(row.get("inchikey"), row.get("adduct"))
    else:
        raise ValueError(f"unknown reference format {source_format!r}")


def _eligible_pair(key: str | None, adduct: str | None) -> tuple[str, str] | None:
    if adduct in TEST_ADDUCTS and _FULL_KEY.fullmatch(key or ""):
        return key[:14], adduct
    return None


def reference_coverage(train_path: Path, structures_path: Path, manifest_path: Path, sources_dir: Path) -> dict:
    """Read pinned inputs, count each source independently, and deduplicate keys and pairs across their union."""
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema_version"] != 1 or not manifest["sources"]:
        raise ValueError("Expected a v1 manifest with sources")
    records = Counter()
    eligible = Counter()
    pairs = defaultdict(set)
    digests = {}
    reserved_names = {"all", *(source["format"] for source in manifest["sources"])}
    for source in manifest["sources"]:
        name = source["file"]
        if name in digests or name in reserved_names or Path(name).name != name:
            raise ValueError(f"Expected a unique source filename: {name}")
        path = sources_dir / name
        digests[name] = file_sha256(path)
        if digests[name] != source["sha256"]:
            raise ValueError(f"Source digest mismatch for {name}")
        groups = ("all", source["format"], name)
        for pair in _reference_pairs(path, source["format"]):
            records.update(groups)
            if pair:
                eligible.update(groups)
                for group in groups:
                    pairs[group].add(pair)

    wanted = {k for k, _ in pairs["all"]}
    known_pairs = set()
    for batch in pq.ParquetFile(train_path).iter_batches(columns=[STRUCTURE_KEY, ADDUCT]):
        known_pairs.update((k, a) for k, a in zip(*(c.to_pylist() for c in batch.columns), strict=True) if k in wanted)
    known_keys = {k for k, _ in known_pairs}
    structure_keys = set(pq.read_table(structures_path, columns=[STRUCTURE_KEY]).column(0).unique().to_pylist())
    summaries = {}
    for group in {"all", *digests, *(source["format"] for source in manifest["sources"])}:
        found = {k for k, _ in pairs[group]}
        summaries[group] = {
            "records": records[group],
            "eligible_rows": eligible[group],
            "keys": len(found),
            "new_to_train": len(found - known_keys),
            "new_to_train_and_structure_table": len(found - known_keys - structure_keys),
            "new_adduct_pairs_on_known_keys": sum(k in known_keys for k, _ in pairs[group] - known_pairs),
        }
    return {
        "schema_version": 1,
        "manifest_sha256": file_sha256(manifest_path),
        "training_sha256": file_sha256(train_path),
        "structure_table_sha256": file_sha256(structures_path),
        "sources_sha256": digests,
        "coverage": summaries,
    }


def verify_snapshot(report: dict, manifest: dict, view: str) -> None:
    """Verify local input identities and the recorded subset of the view, including zero counts."""
    required_inputs = ["training_sha256"]
    if view != "census":
        required_inputs.append("structure_table_sha256")
    for field in required_inputs:
        if report[field] != manifest["baseline_inputs"][field]:
            raise ValueError(f"Baseline input mismatch for {field}")
    expected = manifest["expected_views"].get(view)
    if not expected:
        raise ValueError(f"No expected counts for {view}")
    actual = report["coverage"] if view == "coverage" else report
    _check_counts(actual, expected, view)


def _check_counts(actual: dict, expected: dict, path: str) -> None:
    for field, target in expected.items():
        location = f"{path}/{field}"
        measured = actual[field]
        if isinstance(target, dict):
            _check_counts(measured, target, location)
        elif measured != target:
            raise ValueError(f"{location}: expected {target}, measured {measured}")
