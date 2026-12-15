"""Build a local prediction library from the audited MassBank 2026.11 release."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.chem.structure_admission import default_structure_admission
from src.common.content_hash import file_sha256, store_hash
from src.evaluation.audit_quality import QUALITY_VERSION, peak_checks
from src.evaluation.audit_references import msp_records
from src.spectra.datamodels import Spectrum, SpectrumPreprocessingConfig
from src.spectra.preprocessing import SpectrumPreprocessor
from src.spectra.repository.competition_data_repository import (
    ADDUCT,
    INTENSITIES,
    MZS,
    PRECURSOR_MZ,
    SMILES,
    SOURCE,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)

RELEASE = "massbank-2026.11"
MSP_FILE = "MassBank_NISTformat.msp"
LOCAL_LICENCES = ("CC0", "CC BY")
REFERENCE_SCHEMA = pa.schema(
    [
        (STRUCTURE_KEY, pa.string()),
        (SMILES, pa.string()),
        (SOURCE, pa.string()),
        (ADDUCT, pa.string()),
        (PRECURSOR_MZ, pa.float64()),
        (MZS, pa.list_(pa.float64())),
        (INTENSITIES, pa.list_(pa.float64())),
        ("ionization_mode", pa.string()),
        ("accession", pa.string()),
        ("licence", pa.string()),
        ("contributor", pa.string()),
        ("original_file", pa.string()),
        ("original_scan", pa.string()),
    ]
)


def _audited_schema(path: Path) -> dict[bytes, bytes]:
    metadata = pq.read_schema(path).metadata or {}
    if metadata.get(b"quality_version") != str(QUALITY_VERSION).encode():
        raise ValueError(f"{path} is not from quality audit version {QUALITY_VERSION}")
    return metadata


def _training_signatures(
    competition: CompetitionDataRepository, train_audit: Path, references: dict[int, dict]
) -> set[tuple[str, str, bytes]]:
    pairs = {(row["scorer_key"], row["adduct"]) for row in references.values()}
    short_pairs = {(row["scorer_key"], row["adduct"]) for row in references.values() if row["peak_fingerprint"] is None}
    audited = pq.read_table(
        train_audit,
        columns=["row", "scorer_key", "adduct", "peak_fingerprint"],
        filters=[("scorer_key", "in", sorted({key for key, _ in pairs}))],
    ).to_pydict()
    signatures = set()
    short_rows = []
    for position, key, adduct, fingerprint in zip(*audited.values(), strict=True):
        if fingerprint is not None and (key, adduct) in pairs:
            signatures.add((key, adduct, fingerprint))
        elif fingerprint is None and (key, adduct) in short_pairs:
            short_rows.append((position, key, adduct))
    positions = [position for position, _, _ in short_rows]
    for (_, key, adduct), spectrum in zip(short_rows, competition.read_training_spectra(positions), strict=True):
        _, fingerprint = peak_checks(spectrum.mzs, spectrum.intensities, minimum_fingerprint_peaks=1)
        if fingerprint is not None:
            signatures.add((key, adduct, fingerprint))
    return signatures


def build_massbank_references(
    competition: CompetitionDataRepository, audit_dir: Path, msp_path: Path, output: Path
) -> dict:
    """Join audited accessions to their peaks and publish a standalone, deduplicated Parquet."""
    train_audit = audit_dir / "train_rows.parquet"
    reference_audit = audit_dir / f"{RELEASE}.parquet"
    train_digest = file_sha256(competition.train_path)
    if _audited_schema(train_audit).get(b"training_sha256") != train_digest.encode():
        raise ValueError(f"{train_audit} does not describe {competition.train_path}")
    source_assets = json.loads(_audited_schema(reference_audit)[b"source_asset_sha256"])
    if source_assets.get(MSP_FILE) != file_sha256(msp_path):
        raise ValueError(f"{reference_audit} does not describe {msp_path}")

    audit = pq.ParquetFile(reference_audit)
    references = {
        row["row"]: row
        for row in audit.read().to_pylist()
        if row["first_rejection"] is None and row["licence"] in LOCAL_LICENCES
    }
    signatures = _training_signatures(competition, train_audit, references)
    admission = default_structure_admission()
    admitted = {
        smiles for smiles in {row["raw_smiles"] for row in references.values()} if not admission.broken_rule(smiles)
    }
    preprocessor = SpectrumPreprocessor(SpectrumPreprocessingConfig())
    kept = []
    counts: Counter[str] = Counter()
    raw_count = 0
    for position, (fields, peaks) in enumerate(msp_records(msp_path)):
        raw_count += 1
        row = references.get(position)
        if row is None:
            continue
        accession = row["record_id"]
        if fields.get("DB#") != accession:
            raise ValueError(f"{accession} differs from the MSP accession at row {position}")
        smiles = row["raw_smiles"]
        if smiles not in admitted:
            counts["rejected_structure"] += 1
            continue
        mzs, intensities = np.asarray(peaks, dtype=np.float64).T
        fingerprint = row["peak_fingerprint"]
        if fingerprint is None:
            _, fingerprint = peak_checks(mzs, intensities, minimum_fingerprint_peaks=1)
        signature = (row["scorer_key"], row["adduct"], fingerprint)
        if signature in signatures:
            counts["duplicate_peaks"] += 1
            continue
        spectrum = Spectrum(
            spectrum_id=accession,
            adduct=row["adduct"],
            precursor_mz=row["precursor_mz"],
            mzs=mzs,
            intensities=intensities / intensities.max(),
        )
        if not preprocessor.preprocess(spectrum).mzs.size:
            counts["empty_after_preprocessing"] += 1
            continue
        kept.append(
            {
                STRUCTURE_KEY: row["deposited_key"],
                SMILES: smiles,
                SOURCE: RELEASE,
                ADDUCT: spectrum.adduct,
                PRECURSOR_MZ: spectrum.precursor_mz,
                MZS: spectrum.mzs.tolist(),
                INTENSITIES: spectrum.intensities.tolist(),
                "ionization_mode": row["polarity"],
                "accession": accession,
                "licence": row["licence"],
                "contributor": row["contributor"],
                "original_file": row["original_file"],
                "original_scan": row["original_scan"],
            }
        )
        signatures.add(signature)
    if raw_count != audit.metadata.num_rows:
        raise ValueError(f"{reference_audit} and {msp_path} have different row counts")

    schema = REFERENCE_SCHEMA.with_metadata(
        {
            b"training_sha256": train_digest.encode(),
            b"source_asset_sha256": json.dumps(source_assets, sort_keys=True).encode(),
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        pq.write_table(pa.Table.from_pylist(kept, schema=schema), staged, compression="zstd")
        staged.replace(output)
    digest = store_hash(output)
    return {
        "file": str(output),
        "sha256": digest,
        "spectra": len(kept),
        "structures": len({row[STRUCTURE_KEY] for row in kept}),
        "licences": dict(Counter(row["licence"] for row in kept)),
        "eligible_before_deduplication": len(references),
        "skipped": dict(counts),
    }
