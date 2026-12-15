"""Audit versioned measured-library records, permissions and marginal coverage offline."""

import json
import math
import re
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import rdBase

from src.candidates.repository.pubchem_structure_repository import pubchem_members
from src.chem.adduct import TEST_ADDUCTS, mass_error_ppm
from src.common.content_hash import file_sha256
from src.evaluation.audit_identities import Identity, identities
from src.evaluation.audit_quality import (
    FULL_KEY,
    MISSING,
    QUALITY_VERSION,
    REASON_BITS,
    REASONS,
    ROW_SCHEMA,
    SourceCounts,
    duplicate_groups,
    energy_kind,
    identity_reasons,
    ion_reasons,
    numeric,
    peak_checks,
    read_column,
)
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE, ORGANIZER_SOURCES
from src.spectra.repository.competition_data_repository import STRUCTURE_KEY

_ENERGY_NUMBER = re.compile(r"(?<![\d.])(?:\d+(?:\.\d+)?|\.\d+)")
_ENERGY_UNIT = re.compile(r"(?<![A-Za-z])(eV|NCE|V|%)(?![A-Za-z])", re.IGNORECASE)
_USES = ("inventory", "local_fit", "local_evaluation", "kaggle_attachment", "redistribution")


class Record(NamedTuple):
    record_id: str | None
    full_key: str | None
    smiles: str | None
    adduct: str | None
    polarity: str | None
    precursor: float
    measured_precursor: float
    instrument: str | None
    ms_level: str | None
    experimental_energy: str | None
    pairs: list[tuple[float, float]]
    declared_peaks: int | None
    licence: str | None
    contributor: str | None
    package_class: str | None
    confidence: str | None
    original_file: str | None
    original_scan: str | None
    splash: str | None


EXTERNAL_SCHEMA = ROW_SCHEMA.append(pa.field("deposited_full_key", pa.string())).append(
    pa.field("raw_smiles", pa.string())
)
for _name in (
    "polarity",
    "instrument",
    "original_energy",
    "licence",
    "contributor",
    "package_class",
    "confidence",
    "original_file",
    "original_scan",
    "splash",
    "computed_raw_key",
):
    EXTERNAL_SCHEMA = EXTERNAL_SCHEMA.append(pa.field(_name, pa.string()))
EXTERNAL_SCHEMA = EXTERNAL_SCHEMA.append(pa.field("precursor_mz", pa.float64())).append(
    pa.field("measured_precursor_mz", pa.float64())
)
EXTERNAL_SCHEMA = EXTERNAL_SCHEMA.append(pa.field("computed_precursor_mz", pa.float64())).append(
    pa.field("measured_precursor_error_ppm", pa.float64())
)


def msp_records(path: Path) -> Iterator[tuple[dict, list[tuple[float, float]]]]:
    fields: dict = {}
    peaks: list = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("Name:") and fields:
                yield fields, peaks
                fields, peaks = {}, []
            if line[0].isdigit() or line[0] in {"-", "+", "."} or "Num Peaks" in fields:
                values = line.split()
                if values:
                    peaks.append((numeric(values[0]), numeric(values[1] if len(values) >= 2 else None)))
            elif ": " in line:
                key, _, value = line.partition(": ")
                fields[key] = value.strip()
    if fields:
        yield fields, peaks


def _archive_metadata(path: Path) -> dict[str, dict]:
    release = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if (
                not member.isfile()
                or not Path(member.name).name.startswith("MSBNK-")
                or not member.name.endswith(".txt")
            ):
                continue
            metadata = {}
            for line in archive.extractfile(member).read().decode("utf-8").splitlines():
                field, _, value = line.partition(": ")
                if field in {"ACCESSION", "LICENSE", "AUTHORS", "CH$COMPOUND_CLASS"}:
                    metadata[field] = value.strip()
                elif field == "COMMENT":
                    tag, _, detail = value.strip().partition(" ")
                    if tag in {
                        "CONFIDENCE",
                        "DATASET",
                        "ORIGINAL_ACQUISITION_NO",
                        "ORIGINAL_PRECURSOR_SCAN_NO",
                        "RAW_DATA",
                    }:
                        metadata[tag] = detail.strip()
            accession = metadata["ACCESSION"]
            if accession in release:
                raise ValueError(f"Duplicate MassBank archive accession {accession}")
            release[accession] = metadata
    return release


def _massbank(path: Path, archive: Path) -> Iterator[Record]:
    metadata = _archive_metadata(archive)
    for fields, peaks in msp_records(path):
        accession = fields.get("DB#")
        original = metadata.get(accession, {})
        precursor = numeric(fields.get("PrecursorMZ"))
        count = numeric(fields.get("Num Peaks"))
        acquisition = original.get("ORIGINAL_ACQUISITION_NO")
        dataset = original.get("DATASET")
        yield Record(
            accession,
            fields.get("InChIKey"),
            fields.get("SMILES"),
            fields.get("Precursor_type"),
            fields.get("Ion_mode"),
            precursor,
            precursor,
            fields.get("Instrument_type"),
            fields.get("Spectrum_type"),
            fields.get("Collision_energy"),
            peaks,
            int(count) if math.isfinite(count) and count.is_integer() else -1,
            original.get("LICENSE"),
            original.get("AUTHORS"),
            original.get("CH$COMPOUND_CLASS"),
            original.get("CONFIDENCE"),
            original.get("RAW_DATA") or (f"{dataset}/{acquisition}" if dataset and acquisition else None),
            original.get("ORIGINAL_PRECURSOR_SCAN_NO"),
            fields.get("Splash"),
        )


def _gnps(slim: Path, full: Path, licence: str | None) -> Iterator[Record]:
    slim_rows = json.loads(slim.read_text(encoding="utf-8"))
    full_rows = json.loads(full.read_text(encoding="utf-8"))
    slim_by_id = {row["spectrum_id"]: row for row in slim_rows}
    full_ids = [row["metadata"]["SPECTRUMID"] for row in full_rows]
    if len(slim_by_id) != len(slim_rows) or Counter(full_ids) != Counter(slim_by_id.keys()):
        raise ValueError(f"{slim.name} and {full.name} must have the same unique accessions")
    for row in full_rows:
        metadata = row["metadata"]
        accession = metadata["SPECTRUMID"]
        basic = slim_by_id[accession]
        pairs = []
        for pair in row.get("peaks") or []:
            if not isinstance(pair, list) or len(pair) != 2:
                pairs.append((math.nan, math.nan))
            else:
                pairs.append((numeric(pair[0]), numeric(pair[1])))
        yield Record(
            accession,
            basic.get("inchikey"),
            basic.get("smiles"),
            basic.get("adduct"),
            basic.get("ion_mode"),
            numeric(basic.get("precursor_mz")),
            numeric(basic.get("precursor_mz_experimental")),
            basic.get("instrument"),
            str(metadata.get("MSLEVEL", "")),
            metadata.get("COLLISION_ENERGY"),
            pairs,
            None,
            licence,
            metadata.get("PI"),
            "natural-product collection",
            str(metadata.get("LIBRARYQUALITY", "")),
            metadata.get("FILENAME"),
            metadata.get("EXTRACTSCAN"),
            metadata.get("SPLASH"),
        )


def _energy(raw: str | None) -> tuple[str, str]:
    raw = raw or ""
    units = {value.casefold() for value in _ENERGY_UNIT.findall(raw)}
    # Numeric metadata with an unspecified unit stays untyped, including bare GNPS collision energies.
    unit = next(iter(units)) if len(units) == 1 else "mixed" if units else MISSING
    unit = {"ev": "eV", "v": "V", "nce": "NCE"}.get(unit, unit)
    return unit, energy_kind([float(value) for value in _ENERGY_NUMBER.findall(raw)])


def rights(licence: str | None) -> dict[str, str]:
    """Project intake evidence for the intended uses and source's declared terms."""
    result = dict.fromkeys(_USES, "unresolved")
    result["inventory"] = "public_metadata"
    licence = (licence or "").strip().upper()
    if licence in {"CC0", "CC0 1.0 (GNPS DEFAULT)"}:
        return dict.fromkeys(_USES, "terms_recorded")
    if licence in {"CC BY", "CC BY-SA", "CC BY-NC", "CC BY-NC-SA", "CC BY-NC-ND"}:
        result["local_fit"] = result["local_evaluation"] = (
            "noncommercial_terms" if "-NC" in licence else "attribution_terms"
        )
        result["kaggle_attachment"] = result["redistribution"] = "conditions_review"
    return result


def _evidence(record: Record, configured: str | None) -> str:
    if configured:
        return configured
    raw = (record.package_class or "").casefold()
    if "natural product" in raw or "natural-product" in raw:
        return "source_natural_product_annotation"
    return "source_other_class" if raw else "unknown"


def _source_rows(
    records: list[Record], source: dict, output: Path, workers: int, core_keys: set[str], digests: dict[str, str]
) -> tuple[dict, set[tuple[str, str]], set[tuple[str, str]]]:
    structures = identities((row.smiles for row in records), workers)
    id_counts = Counter(row.record_id for row in records)
    counters = SourceCounts()
    precursor = Counter()
    provenance = Counter()
    licences = Counter()
    annotation = Counter()
    uses = {purpose: Counter() for purpose in _USES}
    measured_pairs = set()
    deposit_pairs = set()
    accession_examples = []
    acquisition_rows = Counter()
    splashes = Counter()
    contributors = set()
    family_counts = defaultdict(Counter)
    exported = []
    for position, row in enumerate(records):
        analyzed = structures.get(row.smiles, Identity(None, None, None))
        key = row.full_key[:14] if FULL_KEY.fullmatch(row.full_key or "") else None
        reasons = identity_reasons(row.full_key, key, row.smiles, analyzed)
        if not row.record_id:
            reasons.append("missing_identifier")
        elif id_counts[row.record_id] > 1:
            reasons.append("repeated_identifier")
        if (row.ms_level or "").upper() not in {"MS2", "2"}:
            reasons.append("outside_ms2_scope")
        if source["format"] == "massbank-msp" and "LC-ESI" not in (row.instrument or "").upper():
            reasons.append("outside_lc_esi_scope")
        reasons.extend(ion_reasons(row.adduct, row.polarity, row.precursor))
        peaks = np.asarray(row.pairs, dtype=np.float64).reshape(-1, 2)
        peak_reasons, fingerprint = peak_checks(peaks[:, 0], peaks[:, 1], row.declared_peaks)
        reasons.extend(peak_reasons)
        unit, shape = _energy(row.experimental_energy)
        condition = (
            row.instrument or MISSING,
            row.adduct or MISSING,
            unit,
            shape,
            _evidence(row, source.get("np_evidence")),
        )
        acquisition = (
            (row.contributor, row.original_file, row.original_scan) if row.original_file and row.original_scan else None
        )
        first = counters.update(
            reasons, key, row.full_key, analyzed, row.measured_precursor, condition, acquisition=acquisition
        )
        status = "eligible" if first is None else "rejected"
        licences[(row.licence or MISSING, status)] += 1
        annotation[(row.confidence or MISSING, status)] += 1
        family_counts[row.package_class or MISSING][status] += 1
        for purpose, decision in rights(row.licence).items():
            uses[purpose][f"{decision}_{status}"] += 1
        if math.isfinite(row.measured_precursor) and row.measured_precursor > 0:
            precursor["present"] += 1
        if row.contributor:
            contributors.add(row.contributor)
        if acquisition:
            provenance["with_source_file_and_scan"] += 1
            acquisition_rows[acquisition] += 1
        if row.splash:
            splashes[row.splash] += 1
        if first is None:
            measured_pairs.add((analyzed.scorer_key, row.adduct))
            deposit_pairs.add((key, row.adduct))
            if key not in core_keys and len(accession_examples) < 8:
                accession_examples.append(row.record_id)
        adduct = TEST_ADDUCTS.get(row.adduct)
        computed = adduct.precursor_mz(analyzed.exact_mass) if adduct and analyzed.exact_mass is not None else None
        error = (
            mass_error_ppm(row.measured_precursor, computed)
            if computed and computed > 0 and math.isfinite(row.measured_precursor) and row.measured_precursor > 0
            else None
        )
        exported.append(
            (
                position,
                row.record_id,
                source["id"],
                first,
                sum(REASON_BITS[reason] for reason in reasons),
                fingerprint,
                key,
                analyzed.scorer_key,
                row.adduct,
                row.full_key,
                row.smiles,
                row.polarity,
                row.instrument,
                row.experimental_energy,
                row.licence,
                row.contributor,
                row.package_class,
                row.confidence,
                row.original_file,
                row.original_scan,
                row.splash,
                analyzed.raw_key,
                row.precursor,
                row.measured_precursor,
                computed,
                error,
            )
        )
    columns = list(zip(*exported, strict=True)) or [[] for _ in EXTERNAL_SCHEMA]
    schema = EXTERNAL_SCHEMA.with_metadata(
        {
            b"source_asset_sha256": json.dumps(digests, sort_keys=True).encode(),
            b"quality_version": str(QUALITY_VERSION).encode(),
        }
    )
    temporary = output.with_suffix(".tmp")
    pq.write_table(pa.Table.from_arrays(columns, schema=schema), temporary, compression="zstd")
    temporary.replace(output)
    return (
        {
            **counters.report(),
            "measured_precursor_present": precursor["present"],
            "with_original_file_and_scan": provenance["with_source_file_and_scan"],
            "distinct_reported_file_scan_references": len(acquisition_rows),
            "different_contributor_labels": len(contributors),
            "repeated_file_scan_references": sum(count > 1 for count in acquisition_rows.values()),
            "repeated_splash_identifiers": sum(count > 1 for count in splashes.values()),
            "repeated_accessions": sum(n > 1 for accession, n in id_counts.items() if accession),
            "licences": {f"{licence} | {status}": count for (licence, status), count in licences.items()},
            "annotation_confidence": {
                f"{confidence} | {status}": count for (confidence, status), count in annotation.items()
            },
            "source_compound_class": family_counts,
            "rights_by_use": uses,
            "example_accessions_outside_core_deposited_keys": accession_examples,
        },
        measured_pairs,
        deposit_pairs,
    )


def _training_baseline(paths: Path) -> tuple[set[str], set[tuple[str, str]], set[tuple[str, str]]]:
    organizer_sources = {DEFAULT_HELD_OUT_SOURCE, *ORGANIZER_SOURCES}
    deposited = set()
    all_pairs = set()
    measured_pairs = set()
    for batch in pq.ParquetFile(paths).iter_batches(
        columns=["source", "first_rejection", "scorer_key", "deposited_key", "adduct"]
    ):
        for source, rejection, scorer, raw, adduct in zip(
            *(column.to_pylist() for column in batch.columns), strict=True
        ):
            if raw:
                deposited.add(raw)
            if scorer:
                all_pairs.add((scorer, adduct))
                if rejection is None and source not in organizer_sources:
                    measured_pairs.add((scorer, adduct))
    return deposited, all_pairs, measured_pairs


def _incremental(source_pairs: dict, source_deposited: dict, baseline: tuple, core: set, pubchem: set | None) -> dict:
    train_deposited, train_pairs, measured_pairs = baseline
    train_scorer = {key for key, _ in train_pairs}
    measured_scorer = {key for key, _ in measured_pairs}
    union = set().union(*source_pairs.values())
    union_deposited = set().union(*source_deposited.values())
    running = set(train_pairs)
    running_keys = set(train_scorer)
    gains = {}
    for source, pairs in source_pairs.items():
        keys = {key for key, _ in pairs}
        gains[source] = {"added_pairs": len(pairs - running), "added_keys": len(keys - running_keys)}
        running.update(pairs)
        running_keys.update(keys)
    summaries = {}
    source_key_sets = {source: {key for key, _ in pairs} for source, pairs in source_pairs.items()}
    for source, pairs in [*source_pairs.items(), ("union", union)]:
        deposited = {key for key, _ in source_deposited.get(source, union_deposited)}
        scorer = {key for key, _ in pairs}
        source_exclusive = (
            None
            if source == "union"
            else len(scorer - set().union(*(keys for name, keys in source_key_sets.items() if name != source)))
        )
        summaries[source] = {
            "scorer_keys": len(scorer),
            "pairs": len(pairs),
            "scorer_keys_exclusive_to_release": source_exclusive,
            "scorer_keys_absent_from_train": len(scorer - train_scorer),
            "scorer_keys_absent_from_eligible_public_train": len(scorer - measured_scorer),
            "pairs_absent_from_train": len(pairs - train_pairs),
            "pairs_absent_from_eligible_public_train": len(pairs - measured_pairs),
            "pairs_for_known_train_keys_new_adduct": sum(key in train_scorer for key, _ in pairs - train_pairs),
            "deposited_keys": len(deposited),
            "deposited_keys_absent_from_train": len(deposited - train_deposited),
            "deposited_keys_in_core": len(deposited & core),
            "deposited_keys_in_pubchem_snapshot": len(deposited & pubchem) if pubchem is not None else None,
            "unmeasured_deposited_keys_in_core": len((deposited - train_deposited) & core),
            "unmeasured_deposited_keys_in_pubchem_snapshot": len((deposited - train_deposited) & pubchem)
            if pubchem is not None
            else None,
        }
    return {
        "source_and_union": summaries,
        "source_pairwise_overlap": {
            f"{left} × {right}": {  # noqa: RUF001
                "scorer_keys": len(source_key_sets[left] & source_key_sets[right]),
                "pairs": len(source_pairs[left] & source_pairs[right]),
            }
            for left, right in combinations(sorted(source_pairs), 2)
        },
        "marginal_gain_order": list(source_pairs),
        "marginal_gains_above_train": gains,
    }


_BUCKETS = ("core_and_pubchem", "core_only", "pubchem_only", "neither", "unknown")
_CUTS = ("technical", "local_fit_terms_screen", "local_evaluation_trace_screen", "kaggle_attachment_cc0_terms_screen")
_CC0 = {"CC0", "CC0 1.0 (GNPS default)"}


def _new_key_rows(
    source_paths: dict[str, Path], train_keys: set[str]
) -> tuple[dict[str, list[dict]], dict[str, set[str]]]:
    fields = [
        "scorer_key",
        "deposited_key",
        "first_rejection",
        "peak_fingerprint",
        "licence",
        "confidence",
        "original_file",
        "original_scan",
        "measured_precursor_error_ppm",
    ]
    sources = {}
    aliases = defaultdict(set)
    for name, path in source_paths.items():
        rows = [
            row
            for row in pq.read_table(path, columns=fields).to_pylist()
            if row["first_rejection"] is None and row["scorer_key"] not in train_keys
        ]
        for row in rows:
            aliases[row["scorer_key"]].update((row["scorer_key"], row["deposited_key"]))
        sources[name] = rows
    return sources, aliases


def _matched_train_fingerprints(train_rows: Path, wanted: set[bytes]) -> set[bytes]:
    matches = set()
    query = pa.array(sorted(wanted), type=pa.binary(16))
    for batch in pq.ParquetFile(train_rows).iter_batches(columns=["peak_fingerprint"]):
        fingerprints = batch.column(0)
        matches.update(pc.unique(pc.filter(fingerprints, pc.is_in(fingerprints, value_set=query))).to_pylist())
        if matches == wanted:
            break
    return matches


def _key_inventory(
    rows: dict[str, list[dict]], aliases: dict[str, set[str]], train_rows: Path, core: set, pubchem: set | None
) -> dict:
    fingerprints = {row["peak_fingerprint"] for source in rows.values() for row in source} - {None}
    train_matches = _matched_train_fingerprints(train_rows, fingerprints)
    buckets = {}
    for key, search in aliases.items():
        if pubchem is None:
            buckets[key] = "unknown"
        elif search & core:
            buckets[key] = "core_and_pubchem" if search & pubchem else "core_only"
        else:
            buckets[key] = "pubchem_only" if search & pubchem else "neither"
    selected = defaultdict(lambda: defaultdict(set))
    row_counts = defaultdict(Counter)
    for source, records in rows.items():
        for row in records:
            licence = row["licence"]
            standard = (row["confidence"] or "").casefold().startswith(
                ("reference standard", "standard compound", "pure standard")
            ) or row["confidence"] == "1"
            candidate_use = ["technical"]
            if licence in _CC0 or licence == "CC BY":
                candidate_use.append("local_fit_terms_screen")
                error = row["measured_precursor_error_ppm"]
                if (
                    standard
                    and row["original_file"]
                    and row["original_scan"]
                    and row["peak_fingerprint"]
                    and row["peak_fingerprint"] not in train_matches
                    and error is not None
                    and abs(error) <= 20
                ):
                    candidate_use.append("local_evaluation_trace_screen")
            if licence in _CC0:
                candidate_use.append("kaggle_attachment_cc0_terms_screen")
            for use in candidate_use:
                for group in (source, "union"):
                    selected[group][use].add(row["scorer_key"])
                    row_counts[group][use] += 1

    def summarize(group: str, use: str) -> dict:
        keys = selected[group][use]
        counts = Counter(buckets[key] for key in keys)
        return {
            "scorer_keys": len(keys),
            "eligible_rows": row_counts[group][use],
            **dict.fromkeys(_BUCKETS, 0),
            **counts,
        }

    return {group: {use: summarize(group, use) for use in _CUTS} for group in [*rows, "union"]}


def reference_quality(
    manifest: dict,
    source_dir: Path,
    output_dir: Path,
    core_path: Path,
    workers: int,
    pubchem_path: Path | None,
    panel_labels: Path | None,
) -> dict:
    if manifest["schema_version"] != QUALITY_VERSION or not manifest["sources"]:
        raise ValueError("Invalid reference quality manifest")
    core = read_column(core_path, STRUCTURE_KEY)
    train_rows = output_dir / "train_rows.parquet"
    metadata = pq.read_schema(train_rows).metadata or {}
    if metadata.get(b"quality_version") != str(QUALITY_VERSION).encode():
        raise ValueError("Unknown competition row audit version, run quality before reference-quality")
    training_sha256 = metadata[b"training_sha256"].decode()
    if training_sha256 != manifest["baseline_inputs"]["training_sha256"]:
        raise ValueError("Stale competition row audit, run quality for the pinned training file")
    sources = {}
    digests = {}
    scorer_pairs = {}
    deposited_pairs = {}
    paths = {}
    for source in manifest["sources"]:
        name = source["id"]
        if name in sources or Path(name).name != name or name in {"union", "train", "visible_test"}:
            raise ValueError(f"Invalid or repeated source ID {name!r}")
        inputs = []
        for asset in source["assets"]:
            filename = asset["file"]
            if Path(filename).name != filename:
                raise ValueError(f"Expected plain source filename, got {filename!r}")
            path = source_dir / filename
            digest = file_sha256(path)
            if digest != asset["sha256"]:
                raise ValueError(f"Source digest mismatch for {filename}")
            digests[filename] = digest
            inputs.append(path)
        if source["format"] == "massbank-msp":
            records = list(_massbank(*inputs))
        elif source["format"] == "gnps-json":
            records = list(_gnps(*inputs, source.get("licence")))
        else:
            raise ValueError(f"Unknown reference format {source['format']!r}")
        if not records:
            raise ValueError(f"Source contains no spectra: {name}")
        path = output_dir / f"{name}.parquet"
        source_digests = {asset["file"]: digests[asset["file"]] for asset in source["assets"]}
        sources[name], scorer_pairs[name], deposited_pairs[name] = _source_rows(
            records, source, path, workers, core, source_digests
        )
        paths[name] = path
        del records
    baseline = _training_baseline(train_rows)
    new_records, aliases = _new_key_rows(paths, {key for key, _ in baseline[1]})
    wanted = {key for pairs in deposited_pairs.values() for key, _ in pairs}
    wanted.update(key for search in aliases.values() for key in search)
    pubchem = pubchem_members(pubchem_path, wanted) if pubchem_path else None
    panel = None
    if panel_labels:
        panel = defaultdict(set)
        for row in pq.read_table(panel_labels, columns=["arm", "domain", "scorer_key"]).to_pylist():
            panel[f"{row['arm']}/{row['domain']}"].add(row["scorer_key"])
        panel = {
            stratum: {
                "panel_keys": len(keys),
                **{source: len(keys & {key for key, _ in pairs}) for source, pairs in scorer_pairs.items()},
            }
            for stratum, keys in sorted(panel.items())
        }
    return {
        "schema_version": QUALITY_VERSION,
        "rdkit_version": rdBase.rdkitVersion,
        "first_reason_precedence": REASONS,
        "training_sha256": training_sha256,
        "training_rows_sha256": file_sha256(train_rows),
        "structure_table_sha256": file_sha256(core_path),
        "pubchem_sha256": file_sha256(pubchem_path) if pubchem_path else None,
        "sources_sha256": digests,
        "row_manifests": {path.name: file_sha256(path) for path in paths.values()},
        "sources": sources,
        "incremental": _incremental(scorer_pairs, deposited_pairs, baseline, core, pubchem),
        "new_scorer_key_inventory": _key_inventory(new_records, aliases, train_rows, core, pubchem),
        "panel_labels_sha256": file_sha256(panel_labels) if panel_labels else None,
        "panel_overlap": panel,
        "peak_duplicates": duplicate_groups({"train": train_rows, **paths}),
    }
