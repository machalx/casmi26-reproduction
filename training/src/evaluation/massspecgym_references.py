
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.chem.adduct import TEST_ADDUCTS
from src.chem.structure_admission import default_structure_admission
from src.common.content_hash import file_sha256, store_hash
from src.evaluation.massspecgym_audit import (
    AUDIT_VERSION,
    BEST_COSINE,
    TRAINING_ROW,
    TRAINING_SOURCE,
)
from src.spectra.datamodels import Spectrum, SpectrumPreprocessingConfig
from src.spectra.preprocessing import SpectrumPreprocessor
from src.spectra.repository.competition_data_repository import (
    ADDUCT,
    COLLISION_ENERGIES,
    ENERGY_UNIT,
    INSTRUMENT,
    INTENSITIES,
    MZS,
    PRECURSOR_MZ,
    SMILES,
    SOURCE,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)
from src.spectra.repository.massspecgym_repository import (
    DEPOSITED_ENERGY,
    FOLD,
    IDENTIFIER,
    MASSSPECGYM_RELEASE,
    MassSpecGymRepository,
)

LICENCE = "MIT"
# MassSpecGym gives an energy without its unit: eV for some spectra, NCE for others. The networks read it as unknown.
UNKNOWN_UNIT = "unknown"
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
        (INSTRUMENT, pa.string()),
        (COLLISION_ENERGIES, pa.list_(pa.float64())),
        (ENERGY_UNIT, pa.string()),
        ("accession", pa.string()),
        ("licence", pa.string()),
        (FOLD, pa.string()),
        (TRAINING_ROW, pa.int64()),
        (TRAINING_SOURCE, pa.string()),
        (BEST_COSINE, pa.float64()),
    ]
)


def _audited_rows(path: Path, training_sha256: str, massspecgym_sha256: str) -> pd.DataFrame:
    metadata = pq.read_schema(path).metadata or {}
    if metadata.get(b"audit_version") != str(AUDIT_VERSION).encode():
        raise ValueError(f"{path} is not from MassSpecGym audit version {AUDIT_VERSION}")
    if metadata.get(b"training_sha256") != training_sha256.encode():
        raise ValueError(f"{path} was audited against another training file")
    if metadata.get(b"massspecgym_sha256") != massspecgym_sha256.encode():
        raise ValueError(f"{path} was audited from another MassSpecGym file")
    return pd.read_parquet(path)


def build_massspecgym_references(
    competition: CompetitionDataRepository,
    massspecgym_repository: MassSpecGymRepository,
    audit_rows: Path,
    output: Path,
) -> dict:
    """Write MassSpecGym's spectra that are not the same measurement as a training spectrum to `output`, and store
    its hash beside it. Returns what was kept and why the rest was not."""
    training_sha256 = file_sha256(competition.train_path)
    massspecgym_sha256 = file_sha256(massspecgym_repository.path)
    audited = _audited_rows(audit_rows, training_sha256, massspecgym_sha256)
    massspecgym = massspecgym_repository.read()
    if len(audited) != len(massspecgym) or not (audited["identifier"].to_numpy() == massspecgym[IDENTIFIER]).all():
        raise ValueError(f"{audit_rows} and {massspecgym_repository.path} disagree on the spectra")
    admission = default_structure_admission()
    admitted = {smiles for smiles in set(massspecgym[SMILES]) if not admission.broken_rule(smiles)}
    preprocessor = SpectrumPreprocessor(SpectrumPreprocessingConfig())
    counts: Counter[str] = Counter()
    kept = []
    same_measurement = audited["same_measurement"].to_numpy(dtype=bool)
    best_rows = audited[TRAINING_ROW].to_numpy()
    best_sources = audited[TRAINING_SOURCE].to_numpy()
    best_cosines = audited[BEST_COSINE].to_numpy(dtype=float)
    for position, row in enumerate(massspecgym.itertuples(index=False)):
        if same_measurement[position]:
            counts["same_measurement_as_training"] += 1
            continue
        smiles = getattr(row, SMILES)
        if smiles not in admitted:
            counts["rejected_structure"] += 1
            continue
        adduct = getattr(row, ADDUCT)
        if adduct not in TEST_ADDUCTS:
            counts["unknown_adduct"] += 1
            continue
        mzs, intensities = getattr(row, MZS), getattr(row, INTENSITIES)
        spectrum = Spectrum(
            spectrum_id=getattr(row, IDENTIFIER),
            adduct=adduct,
            precursor_mz=getattr(row, PRECURSOR_MZ),
            mzs=mzs,
            intensities=intensities,
        )
        if not preprocessor.preprocess(spectrum).mzs.size:
            counts["empty_after_preprocessing"] += 1
            continue
        energy = getattr(row, DEPOSITED_ENERGY)
        kept.append(
            {
                STRUCTURE_KEY: getattr(row, STRUCTURE_KEY),
                SMILES: smiles,
                SOURCE: MASSSPECGYM_RELEASE,
                ADDUCT: adduct,
                PRECURSOR_MZ: float(getattr(row, PRECURSOR_MZ)),
                MZS: mzs.tolist(),
                INTENSITIES: intensities.tolist(),
                "ionization_mode": "positive" if TEST_ADDUCTS[adduct].charge > 0 else "negative",
                INSTRUMENT: getattr(row, INSTRUMENT) if isinstance(getattr(row, INSTRUMENT), str) else None,
                COLLISION_ENERGIES: [] if pd.isna(energy) else [float(energy)],
                ENERGY_UNIT: UNKNOWN_UNIT,
                "accession": getattr(row, IDENTIFIER),
                "licence": LICENCE,
                FOLD: getattr(row, FOLD),
                TRAINING_ROW: int(best_rows[position]),
                TRAINING_SOURCE: best_sources[position] if isinstance(best_sources[position], str) else None,
                BEST_COSINE: None if np.isnan(best_cosines[position]) else float(best_cosines[position]),
            }
        )
    schema = REFERENCE_SCHEMA.with_metadata(
        {
            b"training_sha256": training_sha256.encode(),
            b"massspecgym_sha256": massspecgym_sha256.encode(),
            b"audit_version": str(AUDIT_VERSION).encode(),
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
        "by_fold": dict(sorted(Counter(row[FOLD] for row in kept).items())),
        "read": len(massspecgym),
        "skipped": dict(sorted(counts.items())),
    }
