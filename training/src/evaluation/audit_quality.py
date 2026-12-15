
import csv
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import rdBase

from src.chem.adduct import TEST_ADDUCTS, mass_error_ppm
from src.common.content_hash import file_sha256
from src.evaluation.audit_identities import Identity, identities, training_identities
from src.evaluation.dataset_audit import _check_counts
from src.spectra.peak_identity import peak_checks as peak_checks
from src.spectra.repository.competition_data_repository import (
    ADDUCT,
    INTENSITIES,
    MOLECULE_ID,
    MZS,
    PRECURSOR_MZ,
    SMILES,
    SOURCE,
    SPECTRUM_ID,
    STRUCTURE_KEY,
)

QUALITY_VERSION = 1
FULL_KEY = re.compile(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")
SHORT_KEY = re.compile(r"[A-Z]{14}")
MISSING = "(missing)"

REASONS = (
    "missing_identifier",
    "repeated_identifier",
    "malformed_deposited_key",
    "inconsistent_deposited_keys",
    "missing_structure",
    "invalid_structure",
    "deposited_connectivity_mismatch",
    "outside_ms2_scope",
    "outside_lc_esi_scope",
    "unsupported_adduct",
    "unverified_polarity",
    "polarity_adduct_mismatch",
    "invalid_precursor",
    "missing_peaks",
    "peak_length_mismatch",
    "declared_peak_count_mismatch",
    "invalid_fragment_mz",
    "invalid_fragment_intensity",
    "nonpositive_signal",
)
REASON_BITS = {reason: 1 << i for i, reason in enumerate(REASONS)}
ROW_SCHEMA = pa.schema(
    [
        ("row", pa.int64()),
        ("record_id", pa.string()),
        ("source", pa.string()),
        ("first_rejection", pa.string()),
        ("rejection_bits", pa.uint32()),
        ("peak_fingerprint", pa.binary(16)),
        ("deposited_key", pa.string()),
        ("scorer_key", pa.string()),
        ("adduct", pa.string()),
    ]
)


def numeric(value: str | float | None) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def identity_reasons(full_key: str | None, key: str | None, smiles: str | None, analyzed: Identity) -> list[str]:
    reasons = []
    if not FULL_KEY.fullmatch(full_key or "") or not SHORT_KEY.fullmatch(key or ""):
        reasons.append("malformed_deposited_key")
    elif full_key[:14] != key:
        reasons.append("inconsistent_deposited_keys")
    if not smiles:
        reasons.append("missing_structure")
    elif not analyzed.raw_key or not analyzed.scorer_key:
        reasons.append("invalid_structure")
    elif key and analyzed.raw_key[:14] != key:
        reasons.append("deposited_connectivity_mismatch")
    return reasons


def ion_reasons(adduct: str | None, polarity: str | None, precursor: float) -> list[str]:
    reasons = []
    mode = (polarity or "").strip().casefold()
    if adduct not in TEST_ADDUCTS:
        reasons.append("unsupported_adduct")
    if mode not in {"positive", "negative"}:
        reasons.append("unverified_polarity")
    elif adduct in TEST_ADDUCTS and (TEST_ADDUCTS[adduct].charge > 0) != (mode == "positive"):
        reasons.append("polarity_adduct_mismatch")
    if not math.isfinite(precursor) or precursor <= 0:
        reasons.append("invalid_precursor")
    return reasons


def energy_kind(values: list[float | None] | None) -> str:
    finite = sum(value is not None and math.isfinite(value) for value in values or [])
    return "missing" if not finite else "single" if finite == 1 else "multiple"


def read_column(path: Path, name: str) -> set[str]:
    return set(pc.unique(pq.read_table(path, columns=[name]).column(name)).to_pylist()) - {None}


class SourceCounts:
    """Accumulate full funnels and eligibility denominators by source and condition."""

    def __init__(self) -> None:
        self.scans = 0
        self.first = Counter()
        self.all = Counter()
        self.identity = Counter()
        self.precursor = Counter()
        self.mass_domain = defaultdict(Counter)
        self.conditions = defaultdict(Counter)
        self.condition_molecules = defaultdict(set)
        self.condition_acquisitions = defaultdict(set)
        self.missing_energy = 0
        self.keys_by_deposited = defaultdict(set)
        self.keys_by_scorer = defaultdict(set)
        self.keys = set()

    def update(
        self,
        reasons: list[str],
        key: str | None,
        full_key: str | None,
        analyzed: Identity,
        precursor: float,
        condition: tuple[str, str, str, str, str],
        molecule_id: str | None = None,
        acquisition: tuple[str | None, str, str] | None = None,
    ) -> str | None:
        first = min(reasons, key=REASON_BITS.__getitem__, default=None)
        self.scans += 1
        self.first[first or "eligible"] += 1
        self.all.update(reasons)
        values = self.conditions[condition]
        values["scans"] += 1
        values["eligible_scans"] += first is None
        self.missing_energy += condition[3] == "missing"
        if acquisition:
            values["scans_with_file_scan_reference"] += 1
            self.condition_acquisitions[condition].add(acquisition)
        identifier = molecule_id or analyzed.scorer_key or key
        if identifier:
            self.keys.add(identifier)
            self.condition_molecules[condition].add(identifier)
        if analyzed.raw_key and full_key:
            self.identity["full_key_compared"] += 1
            self.identity["full_key_disagrees"] += analyzed.raw_key != full_key
        if key and analyzed.scorer_key and full_key:
            self.identity["scorer_key_compared"] += 1
            self.identity["scorer_key_differs_from_deposited"] += key != analyzed.scorer_key
            self.keys_by_deposited[key].add(analyzed.scorer_key)
            self.keys_by_scorer[analyzed.scorer_key].add(key)
        if analyzed.raw_key and analyzed.scorer_key and analyzed.raw_key[:14] != analyzed.scorer_key:
            self.identity["scorer_changes_computed_raw_connectivity"] += 1
        mass = analyzed.exact_mass
        if mass is None:
            mass_bin = MISSING
        elif mass >= 1000:
            mass_bin = "1000+"
        else:
            lower = int(mass // 100) * 100
            mass_bin = f"{lower}-{lower + 100}"
        self.mass_domain[mass_bin]["eligible" if first is None else "rejected"] += 1
        adduct = TEST_ADDUCTS.get(condition[1])
        if mass is not None and adduct and math.isfinite(precursor) and precursor > 0:
            theoretical = adduct.precursor_mz(mass)
            if theoretical > 0:
                error = abs(mass_error_ppm(precursor, theoretical))
                self.precursor["compared"] += 1
                self.precursor["over_10_ppm"] += error > 10
                self.precursor["over_20_ppm"] += error > 20
                self.precursor["over_100_ppm"] += error > 100
        return first

    def report(self) -> dict:
        return {
            "scans": self.scans,
            "distinct_molecule_identifiers": len(self.keys),
            "first_reason": {"eligible": self.first["eligible"], **self.first},
            "all_reasons": self.all,
            "identity": self.identity,
            "distinct_identity_pairs": sum(map(len, self.keys_by_deposited.values())),
            "scorer_keys_with_multiple_deposited_keys": sum(len(keys) > 1 for keys in self.keys_by_scorer.values()),
            "deposited_keys_with_multiple_scorer_keys": sum(len(keys) > 1 for keys in self.keys_by_deposited.values()),
            "precursor_errors": self.precursor,
            "missing_energy_fraction": self.missing_energy / self.scans if self.scans else None,
            "mass_domain_da": self.mass_domain,
            "conditions": [
                {
                    "instrument": instrument,
                    "adduct": adduct,
                    "original_unit": unit,
                    "energy_shape": shape,
                    "natural_product_evidence": evidence,
                    **counts,
                    "molecules": len(self.condition_molecules[condition]),
                    "distinct_reported_file_scan_references": len(self.condition_acquisitions[condition]),
                }
                for condition, counts in sorted(self.conditions.items())
                for instrument, adduct, unit, shape, evidence in [condition]
            ],
        }


def _list_values(column: pa.Array) -> tuple[np.ndarray, np.ndarray]:
    return column.offsets.to_numpy(), column.values.to_numpy(zero_copy_only=False)


def _visible_solutions(path: Path | None, workers: int) -> tuple[dict[str, str], dict[str, Identity]]:
    if path is None:
        return {}, {}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    solutions = {row[MOLECULE_ID]: row["smiles"] for row in rows}
    if len(solutions) != len(rows):
        raise ValueError(f"{path}: duplicate molecule_id in visible solution")
    return solutions, identities(solutions.values(), workers)


def _competition_rows(
    path: Path,
    digest: str,
    output: Path,
    analyzed_structures: dict[str, Identity],
    core_keys: set[str],
    solutions: dict[str, str] | None = None,
) -> tuple[dict, set[str]]:
    training = solutions is None
    parquet = pq.ParquetFile(path)
    counters = defaultdict(SourceCounts)
    ids = Counter()
    visible_ids = set()
    if not training:
        ids.update(pq.read_table(path, columns=[SPECTRUM_ID]).column(0).to_pylist())
    row_position = 0
    temporary = output.with_suffix(".tmp")
    identity_name = b"training_sha256" if training else b"test_sha256"
    schema = ROW_SCHEMA.with_metadata(
        {identity_name: digest.encode(), b"quality_version": str(QUALITY_VERSION).encode()}
    )
    with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
        for batch in parquet.iter_batches(batch_size=16_384):
            columns = {
                name: batch.column(name).to_pylist() for name in batch.schema.names if name not in (MZS, INTENSITIES)
            }
            mz_offsets, mz_values = _list_values(batch.column(MZS))
            intensity_offsets, intensity_values = _list_values(batch.column(INTENSITIES))
            indexed = []
            for index in range(batch.num_rows):
                row = {name: values[index] for name, values in columns.items()}
                if training:
                    source, record, molecule = row[SOURCE] or MISSING, None, None
                    key, full_key, smiles = row[STRUCTURE_KEY], row["inchikey"], row[SMILES]
                    analyzed = analyzed_structures.get(smiles, Identity(None, None, None))
                    reasons = [] if source != MISSING else ["missing_identifier"]
                    reasons.extend(identity_reasons(full_key, key, smiles, analyzed))
                else:
                    source, record, molecule = "visible_test", row[SPECTRUM_ID], row[MOLECULE_ID]
                    visible_ids.add(molecule)
                    reasons = [] if record and molecule else ["missing_identifier"]
                    if record and ids[record] > 1:
                        reasons.append("repeated_identifier")
                    smiles = solutions.get(molecule)
                    analyzed = analyzed_structures.get(smiles, Identity(None, None, None))
                    full_key = analyzed.raw_key
                    key = full_key[:14] if full_key else None
                precursor = numeric(row[PRECURSOR_MZ])
                reasons.extend(ion_reasons(row[ADDUCT], row["ionization_mode"], precursor))
                peak_reasons, fingerprint = peak_checks(
                    mz_values[mz_offsets[index] : mz_offsets[index + 1]],
                    intensity_values[intensity_offsets[index] : intensity_offsets[index + 1]],
                    row.get("num_peaks"),
                )
                reasons.extend(peak_reasons)
                condition = (
                    row["instrument_type"] or MISSING,
                    row[ADDUCT] or MISSING,
                    row["collision_energy_orig_units"] or MISSING,
                    energy_kind(row["collision_energy_ev"]),
                    "core_member" if key in core_keys else "unknown",
                )
                first = counters[source].update(
                    reasons, key, full_key if training else None, analyzed, precursor, condition, molecule
                )
                indexed.append(
                    (
                        row_position,
                        record,
                        source,
                        first,
                        sum(REASON_BITS[reason] for reason in reasons),
                        fingerprint,
                        key if training else None,
                        analyzed.scorer_key if training else None,
                        row[ADDUCT],
                    )
                )
                row_position += 1
            writer.write_table(pa.Table.from_arrays(list(zip(*indexed, strict=True)), schema=schema))
    temporary.replace(output)
    return {name: values.report() for name, values in sorted(counters.items())}, visible_ids - {None}


def duplicate_groups(paths: dict[str, Path]) -> dict:
    """Find copies across row manifests using sorted compact fingerprints."""
    fields = ["row", "record_id", "source", "peak_fingerprint", "deposited_key", "scorer_key"]
    vectors, validity = [], []
    offsets = [0]
    tables = []
    for path in paths.values():
        table = pq.read_table(path, columns=fields)
        tables.append(table)
        vector = table.column("peak_fingerprint").combine_chunks()
        data = np.frombuffer(vector.buffers()[1], dtype="V16", count=len(vector))
        vectors.append(data)
        validity.append(vector.is_valid().to_numpy(zero_copy_only=False))
        offsets.append(offsets[-1] + len(vector))
    signatures = np.concatenate(vectors)
    retained = np.flatnonzero(np.concatenate(validity))
    order = retained[np.argsort(signatures[retained], kind="stable")]
    sorted_signatures = signatures[order]
    boundary = (
        np.flatnonzero(np.r_[True, sorted_signatures[1:] != sorted_signatures[:-1], True])
        if len(order)
        else np.array([0])
    )
    sizes = np.diff(boundary)
    mask = sizes > 1
    selected_rows = order[np.repeat(mask, sizes)]
    selected = pa.concat_tables(tables).drop_columns(["peak_fingerprint"]).take(pa.array(selected_rows)).to_pylist()
    split_names = np.asarray(list(paths))[np.searchsorted(offsets[1:], selected_rows, side="right")]
    source_pairs = Counter()
    split_pairs = Counter()
    conflicts = 0
    examples = []
    start = 0
    for position, size in zip(boundary[:-1][mask], sizes[mask], strict=True):
        end = start + size
        members = selected[start:end]
        datasets = set(split_names[start:end])
        sources = {row["source"] for row in members}
        source_pairs.update(" × ".join(pair) for pair in combinations(sorted(sources), 2))  # noqa: RUF001
        split_pairs.update(" × ".join(pair) for pair in combinations(sorted(datasets), 2))  # noqa: RUF001
        conflicting = len({row["scorer_key"] for row in members if row["scorer_key"]}) > 1
        conflicts += conflicting
        if (conflicting or len(datasets) > 1) and len(examples) < 20:
            examples.append({"fingerprint": sorted_signatures[position].tobytes().hex(), "members": members[:8]})
        start = end
    return {
        "groups": int(np.count_nonzero(mask)),
        "rows_in_groups": len(selected),
        "rows_fingerprinted": len(order),
        "groups_with_conflicting_scorer_keys": conflicts,
        "cross_source_groups": source_pairs,
        "cross_dataset_groups": split_pairs,
        "examples": examples,
    }


def competition_quality(
    train: Path, test: Path, core: Path, output_dir: Path, workers: int, visible_solution: Path | None = None
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    training_sha256 = file_sha256(train)
    test_sha256 = file_sha256(test)
    analyzed = training_identities(train, training_sha256, output_dir / "train_identities.parquet", workers)
    core_keys = read_column(core, STRUCTURE_KEY)
    solutions, visible = _visible_solutions(visible_solution, workers)
    train_counts, _ = _competition_rows(train, training_sha256, output_dir / "train_rows.parquet", analyzed, core_keys)
    test_counts, visible_ids = _competition_rows(
        test, test_sha256, output_dir / "test_rows.parquet", visible, core_keys, solutions
    )
    train_keys = {record.scorer_key for record in analyzed.values()} - {None}
    scoreable_visible = {
        molecule
        for molecule in visible_ids
        if visible.get(solutions.get(molecule), Identity(None, None, None)).scorer_key
    }
    return {
        "schema_version": QUALITY_VERSION,
        "rdkit_version": rdBase.rdkitVersion,
        "training_sha256": training_sha256,
        "test_sha256": test_sha256,
        "structure_table_sha256": file_sha256(core),
        "visible_solution_sha256": file_sha256(visible_solution) if visible_solution else None,
        "first_reason_precedence": REASONS,
        "sources": {**train_counts, **test_counts},
        "training_distinct_scorer_keys": len(train_keys),
        "test_molecules": len(visible_ids),
        "materialized_visible_label_audit": None
        if not visible_solution
        else {
            "provided_molecules": len(solutions),
            "matched_molecules": len(visible_ids & solutions.keys()),
            "matched_with_scorer_identity": len(scoreable_visible),
            "scorer_keys_in_training": len(
                {visible[solutions[molecule]].scorer_key for molecule in scoreable_visible} & train_keys
            ),
        },
        "row_manifests": {
            "train_rows.parquet": file_sha256(output_dir / "train_rows.parquet"),
            "test_rows.parquet": file_sha256(output_dir / "test_rows.parquet"),
        },
    }


def verify_quality(report: dict, manifest: dict, view: str) -> None:
    if report["schema_version"] != manifest["schema_version"]:
        raise ValueError("Quality audit schema version mismatch")
    baseline = manifest["baseline_inputs"]
    for field in (
        "training_sha256",
        "test_sha256",
        "structure_table_sha256",
        "pubchem_sha256",
        "visible_solution_sha256",
        "panel_labels_sha256",
    ):
        if report.get(field) is not None and report[field] != baseline[field]:
            raise ValueError(f"Baseline input mismatch for {field}")
    if report.get("rdkit_version") is not None and report["rdkit_version"] != manifest["rdkit_version"]:
        raise ValueError("Scorer RDKit version mismatch")
    _check_counts(report, manifest["expected_views"][view], view)
    if report.get("visible_solution_sha256") and "visible_labels" in manifest["expected_views"]:
        _check_counts(
            report["materialized_visible_label_audit"], manifest["expected_views"]["visible_labels"], "visible_labels"
        )
    if report.get("pubchem_sha256") and "pubchem_coverage" in manifest["expected_views"]:
        _check_counts(report, manifest["expected_views"]["pubchem_coverage"], "pubchem_coverage")
    if report.get("panel_labels_sha256") and "panel_overlap" in manifest["expected_views"]:
        _check_counts(report["panel_overlap"], manifest["expected_views"]["panel_overlap"], "panel_overlap")
