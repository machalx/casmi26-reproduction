"""Convert the pinned LOTUS subset of ISDB 5.0.0 into offline predicted spectral references."""

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

from src.chem.adduct import adduct_named
from src.chem.connectivity_key import CONNECTIVITY_KEY_LENGTH
from src.chem.structure_admission import default_structure_admission
from src.common.content_hash import store_hash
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

RECORD = "14887271"
RAW_DIR = Path("external/lotus") / RECORD
LOTUS_FILE = RAW_DIR / "references.parquet"
LOTUS_SOURCE = "predicted:lotus-isdb-5.0.0"
LOTUS_ANALOG_DISCOUNT = 0.5
# Published MD5 checksums of the two LOTUS energySum files in the release.
ASSETS = {
    "isdb_lotus_pos_energySum.mgf": ("[M+H]+", "c025e3365ca913b46ec4f6637d381911"),
    "isdb_lotus_neg_energySum.mgf": ("[M-H]-", "030bafb2b7b17b4ce49aa4d6ed9d2ef3"),
}
SCHEMA = pa.schema(
    [
        (STRUCTURE_KEY, pa.string()),
        (SMILES, pa.string()),
        ("exact_mass", pa.float64()),
        (SOURCE, pa.string()),
        (ADDUCT, pa.string()),
        (PRECURSOR_MZ, pa.float64()),
        (MZS, pa.list_(pa.float64())),
        (INTENSITIES, pa.list_(pa.float32())),
        ("molecular_formula", pa.string()),
        ("ionization_mode", pa.string()),
        ("collision_energy_orig", pa.string()),
        ("predictor", pa.string()),
        ("source_file", pa.string()),
        ("source_record", pa.int64()),
    ],
    metadata={
        "doi": f"10.5281/zenodo.{RECORD}",
        "creators": "Pierre-Marie Allard, Jonathan Bisson, Adriano Rutz",
        "license": "CC BY 4.0",
        "asset_md5": json.dumps({k: v[1] for k, v in ASSETS.items()}, sort_keys=True),
    },
)


class LotusReferenceRepository(CompetitionDataRepository):
    """The predicted spectra and their mass-checked structures in matching file order."""

    def __init__(self, data_dir: Path):
        super().__init__(data_dir, training_file=LOTUS_FILE)

    def structure_rows(self) -> pd.DataFrame:
        return pq.read_table(self.train_path, columns=[STRUCTURE_KEY, SMILES, "exact_mass"]).to_pandas()


def _ions(path: Path) -> Iterator[tuple[dict[str, str], list[float], list[float]]]:
    headers = None
    with path.open(encoding="utf-8") as reader:
        for number, line in enumerate(reader, 1):
            line = line.strip()
            if not line:
                continue
            if line == "BEGIN IONS" and headers is None:
                headers, mzs, intensities = {}, [], []
            elif headers is None or line == "BEGIN IONS":
                raise ValueError(f"{path}:{number}: unexpected MGF block boundary")
            elif line == "END IONS":
                if len(mzs) != int(headers["NUM_PEAKS"]):
                    raise ValueError(f"{path}:{number}: peak count differs from NUM_PEAKS")
                yield headers, mzs, intensities
                headers = None
            elif "=" in line:
                key, value = line.split("=", 1)
                headers[key] = value
            else:
                mz, intensity = line.split()
                mzs.append(float(mz))
                intensities.append(float(intensity))
    if headers is not None:
        raise ValueError(f"{path}: unfinished MGF block")


@lru_cache(maxsize=300_000)
def _identity(smiles: str) -> tuple[str, float] | None:
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or not molecule.GetNumAtoms():
            return None
        if any(rule.rejects(molecule) for rule in default_structure_admission().rules):
            return None
        try:
            key = Chem.MolToInchiKey(molecule)
        except (RuntimeError, ValueError):
            return None
        return key[:CONNECTIVITY_KEY_LENGTH], Descriptors.ExactMolWt(molecule)


def reference_rows(path: Path, adduct: str, counts: Counter) -> Iterator[dict]:
    """Keep admitted structures with consistent identities and a signal below the precursor."""
    ion = adduct_named(adduct)
    polarity = "positive" if ion.charge > 0 else "negative"
    for number, (meta, mzs, intensities) in enumerate(_ions(path), 1):
        if (meta["ADDUCT"], meta["IONMODE"].lower(), meta["COLLISION_ENERGY"]) != (adduct, polarity, "energySum"):
            raise ValueError(f"{path}: unexpected acquisition conditions at record {number}")
        precursor = float(meta["PRECURSOR_MZ"])
        if not math.isfinite(precursor) or precursor <= 0:
            counts["invalid precursor"] += 1
            continue
        if any(not math.isfinite(x) or x <= 0 for values in (mzs, intensities) for x in values):
            counts["invalid peaks"] += 1
            continue
        if not mzs or min(mzs) >= precursor - 0.01:
            counts["no fragment below precursor"] += 1
            continue
        identity = _identity(meta["SMILES"])
        if identity is None or identity[0] != meta["INCHIKEY"].split("-")[0]:
            counts["structure or identity"] += 1
            continue
        key, mass = identity
        if abs(ion.neutral_mass(precursor) - mass) > mass * 10e-6:
            counts["mass mismatch"] += 1
            continue
        counts[adduct] += 1
        yield {
            STRUCTURE_KEY: key,
            SMILES: meta["SMILES"],
            "exact_mass": mass,
            SOURCE: LOTUS_SOURCE,
            ADDUCT: adduct,
            PRECURSOR_MZ: precursor,
            MZS: mzs,
            INTENSITIES: intensities,
            "molecular_formula": meta.get("MOLECULAR_FORMULA"),
            "ionization_mode": polarity,
            "collision_energy_orig": meta["COLLISION_ENERGY"],
            "predictor": meta["CONFIDENCE"],
            "source_file": path.name,
            "source_record": number,
        }


def build_lotus_references(data_dir: Path) -> Counter:
    """Verify both raw assets and publish one complete Parquet file, preserving a previous build on failure."""
    output = data_dir / LOTUS_FILE
    for name, (_, checksum) in ASSETS.items():
        path = output.parent / name
        with path.open("rb") as raw:
            if hashlib.file_digest(raw, "md5").hexdigest() != checksum:
                raise ValueError(f"MD5 mismatch for {path}")
    counts = Counter()
    with NamedTemporaryFile(dir=output.parent, suffix=".parquet", delete=False) as temp:
        staging = Path(temp.name)
    try:
        with pq.ParquetWriter(staging, SCHEMA, compression="zstd") as writer:
            for name, (adduct, _) in ASSETS.items():
                rows = []
                for row in reference_rows(output.parent / name, adduct, counts):
                    rows.append(row)
                    if len(rows) >= 4096:
                        writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                        rows.clear()
                if rows:
                    writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                if not counts[adduct]:
                    raise ValueError(f"No admissible spectra from {name}")
        staging.replace(output)
        store_hash(output)
    finally:
        staging.unlink(missing_ok=True)
        _identity.cache_clear()
    return counts
