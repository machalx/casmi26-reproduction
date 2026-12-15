"""FooDB's compound catalog and verified original experimental tandem spectra."""

import csv
import io
import json
import re
import tarfile
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from itertools import chain, islice
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

from src.common.content_hash import file_sha256
from src.evaluation.public_references import (
    MONA_LICENCE,
    RECORD_COLUMNS,
    _energy_unit,
    _metadata_value,
    energies_of,
    explicit_ion,
    open_licence,
    restricted_provenance,
)
from src.spectra.library_formats import instrument_kind, json_array_items

LICENCE = "CC BY-NC 4.0"
CITATION = "The Metabolomics Innovation Centre, FooDB, https://foodb.ca/"
DOWNLOADS = "https://foodb.ca/downloads"
CSV_ARCHIVE = "foodb_2020_4_7_csv.tar.gz"
MS2_XML = "foodb_experimental_msms_spectra.zip"
MS2_LIST = "foodb_experimental_msms_peak_lists.zip"
CATALOG = "compounds.parquet"
PEAK_LISTS = "experimental-msms-peak-lists.parquet"
INTAKE = "experimental-msms-references.parquet"
PROVENANCE = "experimental-msms-provenance.parquet"
MASSBANK_AUDIT = Path("audits/quality-2026-11-18/massbank-2026.11.parquet")
MONA_EXPORT = Path("external/mona/MoNA-export-LC-MS-MS_Spectra-json.zip")
MASSBANK_DUMP = Path("external/reference-audit/MassBank-2026.11.tar.gz")
GNPS_REFERENCES = (Path("external/gnps_references.parquet"), Path("external/gnps_imports_references.parquet"))
REFERENCE_ASSETS = (MONA_EXPORT, MASSBANK_AUDIT, MASSBANK_DUMP, *GNPS_REFERENCES)
_XML_NAME = re.compile(r"(FDB\d+)_ms_ms_spectrum_(\d+)_experimental\.xml", re.I)
_PEAK_NAME = re.compile(r"(FDB\d+)_msms_(\d+)_(\d+)_experimental\.(?:txt|tsv)", re.I)
_BLOCK = re.compile(r"[A-Z]{14}")
_FULL_KEY = re.compile(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")
XML_UPSTREAM_MZ_TOLERANCE = 0.01


def _structure(raw_smiles: str, inchi: str, deposited: str) -> tuple[str | None, str | None, str]:
    deposited = deposited.strip().upper()
    if deposited and not _FULL_KEY.fullmatch(deposited):
        return None, None, "invalid deposited InChIKey"
    intrinsic = Chem.InchiToInchiKey(inchi) if inchi else ""
    if inchi and not intrinsic:
        return None, None, "invalid InChI"
    molecule = Chem.MolFromSmiles(raw_smiles) if raw_smiles else Chem.MolFromInchi(inchi) if inchi else None
    if molecule is None:
        return None, intrinsic or None, "invalid SMILES" if raw_smiles else "missing or invalid structure"
    computed = Chem.MolToInchiKey(molecule)
    evidence = {key for key in (deposited, intrinsic, computed) if key}
    if not computed or len(evidence) != 1:
        return None, computed or None, "full InChIKey mismatch"
    return raw_smiles or Chem.MolToSmiles(molecule), computed, "verified" if deposited else "no deposited InChIKey"


def _catalog(reader: Iterator[dict]) -> Iterator[dict]:
    # The 2020 download's column labels come from a different catalog layout than its chemical values.
    preview = list(islice(reader, 48))
    shifted = any(
        _FULL_KEY.fullmatch(row["moldb_smiles"]) or row["moldb_inchikey"].startswith("InChI=") for row in preview
    )
    fields = (
        ("cas_number", "moldb_inchikey", "moldb_smiles", "moldb_inchi")
        if shifted
        else ("moldb_smiles", "moldb_inchi", "moldb_inchikey", "moldb_mono_mass")
    )
    with rdBase.BlockLogs():
        for row in chain(preview, reader):
            raw_smiles, inchi, key, mass = (row.get(field, "").strip() for field in fields)
            smiles, computed, status = _structure(raw_smiles, inchi, key)
            structure_source = row.get("structure_source", "")
            compound_source = row.get("compound_source", "")
            yield {
                "foodb_id": row["public_id"],
                "number": int(row["id"]),
                "name": row["name"],
                "smiles": smiles,
                "inchikey": key.upper() or computed,
                "computed_inchikey": computed,
                "raw_smiles": raw_smiles or None,
                "inchi": inchi or None,
                "structure_status": status,
                "catalog_layout": "2020 shifted" if shifted else "named columns",
                "formula_mass": _positive_number(mass),
                "chemical_class": row["klass"] or None,
                "structure_source": structure_source or None,
                "compound_source": compound_source or None,
                "upstream_restricted": restricted_provenance(structure_source, compound_source),
            }


def compounds(path: Path) -> Iterator[dict]:
    found = False
    with tarfile.open(path, "r|*") as src:
        for member in src:
            if not member.isfile() or Path(member.name).name != "Compound.csv":
                continue
            if found:
                raise ValueError("FooDB requires one Compound.csv")
            found = True
            with src.extractfile(member) as content:
                txt = io.StringIO(content.read().decode("utf-8-sig"), newline="")
                yield from _catalog(csv.DictReader(txt))
    if not found:
        raise ValueError("FooDB requires one Compound.csv")


def structure_rows(catalog: pd.DataFrame) -> Iterator[tuple[str, str]]:
    for row in catalog.itertuples(index=False):
        if isinstance(row.smiles, str) and row.smiles.strip() and not row.upstream_restricted:
            yield row.foodb_id, row.smiles


def _peak_pairs(lines: Iterable[str]) -> np.ndarray:
    numbered = False
    peaks = []
    for line in lines:
        tokens = line.strip().split()
        if len(tokens) >= 3 and tokens[0].lower().rstrip(".") == "no" and tokens[1].lower() in {"mz", "m/z"}:
            numbered = True
            continue
        try:
            values = [float(t) for t in tokens]
        except ValueError:
            continue
        if numbered and len(values) >= 3 and values[0].is_integer():
            peaks.append(values[1:3])
        elif not numbered and len(values) == 2:
            peaks.append(values)
    array = np.asarray(peaks, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(array).all() or (array[:, 0] <= 0).any() or (array[:, 1] < 0).any():
        return np.empty((0, 2))
    array = array[array[:, 1] > 0]
    if len(array):
        array[:, 1] /= array[:, 1].max()
    return array[np.argsort(array[:, 0], kind="stable")]


def _list_members(src: zipfile.ZipFile) -> Iterator[tuple[zipfile.ZipInfo, dict]]:
    for entry in src.infolist():
        match = _PEAK_NAME.fullmatch(Path(entry.filename).name)
        if match:
            yield (
                entry,
                {
                    "foodb_id": match[1].upper(),
                    "spectrum_id": match[2],
                    "peak_list_id": match[3],
                    "peak_list_member": entry.filename,
                },
            )


def peak_list_inventory(path: Path) -> Iterator[dict]:
    with zipfile.ZipFile(path) as src:
        for _, fields in _list_members(src):
            yield fields


def measured_lists(path: Path, eligible: set[str]) -> Iterator[dict]:
    """Decode only peak vectors whose XML and upstream provenance have already been admitted."""
    with zipfile.ZipFile(path) as src:
        for entry, fields in _list_members(src):
            if fields["spectrum_id"] not in eligible:
                continue
            peaks = _peak_pairs(src.read(entry).decode("utf-8-sig", errors="replace").splitlines())
            yield {**fields, "ms2_mzs": peaks[:, 0], "ms2_normalized_intensities": peaks[:, 1]}


def _field(root: ET.Element, *names: str) -> str:
    for name in names:
        value = (root.findtext(name) or "").strip()
        if value:
            return value
    return ""


def _positive_number(raw) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def _block(value) -> str | None:
    first = value.split("-", 1)[0].upper() if isinstance(value, str) else ""
    return first if _BLOCK.fullmatch(first) else None


def metadata(path: Path) -> Iterator[dict]:
    with zipfile.ZipFile(path) as src:
        for entry in src.infolist():
            name = _XML_NAME.fullmatch(Path(entry.filename).name)
            if not name:
                continue
            root = ET.fromstring(src.read(entry))
            for node in root.iter():
                node.tag = node.tag.rsplit("}", 1)[-1]
            compound, accession = name.groups()
            compound = compound.upper()
            actual = _field(root, "id")
            identifier = _field(root, "database-id").upper()
            source = _field(root, "data-source")
            origin_id = _field(root, "data-source-id")
            mode = _field(root, "ionization-mode", "ion-mode").casefold()
            raw_adduct = _field(root, "adduct", "precursor-type")
            sign = _field(root, "adduct-type")
            provenance = " ".join(
                [entry.filename, _field(root, "notes"), source, origin_id]
                + [part for ref in root.findall("references/reference") for part in ref.itertext()]
            )
            yield {
                "foodb_id": compound,
                "spectrum_id": accession,
                "structure_id": _field(root, "structure-id"),
                "xml_member": entry.filename,
                "valid_xml_id": identifier == compound and actual == accession,
                "experimental": root.tag == "ms-ms" and _field(root, "predicted").casefold() == "false",
                "deposited_precursor": _positive_number(_field(root, "precursor-mz", "precursor-mass-to-charge")),
                "xml_adduct_mass": _positive_number(_field(root, "adduct-mass")),
                "raw_adduct": raw_adduct,
                "ion": explicit_ion(raw_adduct, sign, mode),
                "ionization_mode": mode,
                "instrument": _field(root, "instrument-type", "analyzer-type"),
                "energy_raw": _field(root, "collision-energy", "collision-energy-voltage"),
                "upstream_source": source,
                "upstream_accession": origin_id,
                "upstream_restricted": restricted_provenance(provenance),
                "xml_splash": _field(root, "splash-key"),
            }


def _massbank(path: Path, archive: Path, accessions: set[str]) -> dict[str, list[dict]]:
    import pyarrow.parquet as pq

    recorded_assets = json.loads(pq.read_schema(path).metadata[b"source_asset_sha256"])
    if file_sha256(archive) != recorded_assets[archive.name]:
        raise ValueError("the MassBank acquisition audit does not match the official record archive")
    columns = [
        "record_id",
        "licence",
        "adduct",
        "deposited_key",
        "measured_precursor_mz",
        "instrument",
        "original_energy",
        "contributor",
    ]
    table = pd.read_parquet(path, columns=columns)
    wanted = defaultdict(list)
    for row in table.itertuples(index=False):
        if not isinstance(row.record_id, str):
            continue
        alias = row.record_id.rsplit("-", 1)[-1]
        for accession in {row.record_id, alias} & accessions:
            wanted[row.record_id].append((accession, row))
    groups = defaultdict(list)
    with tarfile.open(archive, "r|*") as src:
        for member in src:
            name = Path(member.name).stem
            if not member.isfile() or name not in wanted:
                continue
            with src.extractfile(member) as content:
                header = content.read().decode("utf-8", errors="replace").partition("PK$PEAK:")[0]
            match = re.search(r"^MS\$FOCUSED_ION:\s+PRECURSOR_M/Z\s+(\S+)", header, re.M)
            measured = _positive_number(match[1]) if match else None
            for accession, row in wanted[name]:
                groups[accession].append(
                    {
                        "source_record": row.record_id,
                        "precursor": measured if measured == _positive_number(row.measured_precursor_mz) else None,
                        "ion": row.adduct,
                        "key": _block(row.deposited_key),
                        "licence": row.licence,
                        "restricted": restricted_provenance(row.record_id, header),
                        "origin": "MassBank 2026.11 measured PRECURSOR_M/Z",
                        "instrument": row.instrument,
                        "energy": row.original_energy,
                        "contributor": row.contributor,
                    }
                )
    return groups


def _mona(path: Path, accessions: set[str]) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    with zipfile.ZipFile(path) as archive:
        (member,) = [name for name in archive.namelist() if name.endswith(".json")]
        with archive.open(member) as raw:
            for item in json_array_items(io.TextIOWrapper(raw, encoding="utf-8")):
                accession = item.get("id")
                if accession not in accessions:
                    continue
                meta = item.get("metaData") or []
                library = item.get("library") or {}
                tags = [tag.get("text") or "" for tag in item.get("tags") or []]
                mode = (_metadata_value(meta, "ionization mode") or "").casefold()
                keys = {_block(compound.get("inchiKey")) for compound in item.get("compound") or []}
                origin = library.get("library") or _metadata_value(meta, "origin") or "MoNA"
                kind = (_metadata_value(meta, "ms level") or "").casefold()
                annotations = [
                    str(field.get("value") or "")
                    for field in meta
                    if str(field.get("name") or "").casefold() in {"origin", "comment", "comments", "source", "library"}
                ]
                groups[accession].append(
                    {
                        "source_record": accession,
                        "precursor": _positive_number(_metadata_value(meta, "precursor m/z")),
                        "ion": explicit_ion(_metadata_value(meta, "precursor type") or "", "", mode),
                        "key": next(iter(keys)) if len(keys) == 1 else None,
                        "licence": _metadata_value(meta, "license", "licence") or item.get("license") or MONA_LICENCE,
                        "restricted": restricted_provenance(origin, accession, *tags, *annotations)
                        or "in-silico" in {tag.casefold() for tag in tags}
                        or kind not in {"2", "ms2", "ms/ms"},
                        "origin": origin,
                        "instrument": _metadata_value(meta, "instrument", "instrument type"),
                        "energy": _metadata_value(meta, "collision energy"),
                        "contributor": _metadata_value(meta, "author", "authors"),
                    }
                )
    return groups


def _gnps(data: Path, accessions: set[str]) -> dict[tuple[str, str], list[dict]]:
    groups = defaultdict(list)
    for relative in GNPS_REFERENCES:
        path = data / relative
        if not path.is_file():
            continue
        columns = [
            "accession",
            "library",
            "inchikey14",
            "adduct",
            "licence",
            "precursor_mz",
            "instrument_type",
            "collision_energy_ev",
            "collision_energy_orig_units",
            "contributor",
        ]
        rows = pd.read_parquet(path, columns=columns, filters=[("accession", "in", list(accessions))])
        for row in rows.itertuples(index=False):
            energy = " ".join(str(value) for value in row.collision_energy_ev)
            if energy and row.collision_energy_orig_units:
                energy = f"{energy} {row.collision_energy_orig_units}"
            groups["gnps", row.accession].append(
                {
                    "source_record": row.accession,
                    "precursor": _positive_number(row.precursor_mz),
                    "ion": row.adduct,
                    "key": _block(row.inchikey14),
                    "licence": row.licence,
                    "restricted": restricted_provenance(row.library, str(row.contributor)),
                    "origin": row.library,
                    "instrument": row.instrument_type,
                    "energy": energy,
                    "contributor": row.contributor,
                }
            )
    return groups


def _upstream_rows(data: Path, rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    needed = defaultdict(set)
    for row in rows:
        if row["upstream_accession"]:
            needed[row["upstream_source"].casefold()].add(row["upstream_accession"])
    massbank = (
        _massbank(data / MASSBANK_AUDIT, data / MASSBANK_DUMP, needed["massbank"] | needed["mona"])
        if (needed["massbank"] or needed["mona"])
        else {}
    )
    mona = _mona(data / MONA_EXPORT, needed["mona"]) if needed["mona"] else {}
    tables = {("massbank", name): records for name, records in massbank.items()}
    for name, records in mona.items():
        # MoNA's MassBank import may supply a calculated precursor even when MassBank has no measured one.
        sources = massbank.get(name, []) if all(r["origin"].casefold() == "massbank" for r in records) else records
        if any(record["restricted"] or not open_licence(record["licence"]) for record in records):
            sources = [dict(record, restricted=True) for record in records]
        tables["mona", name] = sources
    if needed["gnps"]:
        tables.update(_gnps(data, needed["gnps"]))
    return tables


def _identity(row) -> tuple:
    return tuple(
        row[field]
        for field in (
            "ion",
            "deposited_precursor",
            "xml_adduct_mass",
            "upstream_source",
            "upstream_accession",
            "instrument",
            "energy_raw",
            "xml_splash",
        )
    )


def _peak_identity(row) -> tuple[bytes, bytes]:
    return row["ms2_mzs"].astype("<f8").tobytes(), row["ms2_normalized_intensities"].astype("<f8").tobytes()


def _measurement(group, lists, catalog, upstream) -> tuple[str, dict | None]:
    if any(row["upstream_restricted"] for row in group):
        return "restricted XML provenance", None
    if not all(row["experimental"] and row["valid_xml_id"] for row in group):
        return "invalid or nonexperimental XML", None
    first = group[0]
    members = {row["foodb_id"] for row in group}
    listed = {row["foodb_id"] for row in lists}
    labels = [catalog.get(name, []) for name in members | listed]
    if any(len(label) != 1 for label in labels):
        return "missing or ambiguous catalog mapping", None
    structures = [label[0] for label in labels]
    keys = {_block(label["inchikey"]) for label in structures}
    if (
        len(keys) != 1
        or None in keys
        or any(
            label["upstream_restricted"] or not isinstance(label["smiles"], str) or not label["smiles"].strip()
            for label in structures
        )
    ):
        return "conflicting or restricted structure assignments", None
    if len({_identity(row) for row in group}) != 1:
        return "conflicting XML metadata", None
    if first["ion"] is None:
        return "no explicit supported ion", None
    if first["upstream_source"] or first["upstream_accession"]:
        matches = upstream.get((first["upstream_source"].casefold(), first["upstream_accession"]), [])
        if any(entry["restricted"] or not open_licence(entry["licence"]) for entry in matches):
            return "restricted upstream accession or licence", None
        if len(matches) != 1:
            return "unverified or ambiguous upstream accession", None
        origin = matches[0]
        if origin["key"] not in keys or origin["ion"] != first["ion"]:
            return "upstream structure or ion conflicts", None
        precursor = origin["precursor"]
        declared = first["deposited_precursor"] or first["xml_adduct_mass"]
        if precursor is None or declared is None:
            return "no deposited measured precursor", None
        if abs(precursor - declared) > XML_UPSTREAM_MZ_TOLERANCE:
            return "upstream precursor conflicts", None
        authority = origin["origin"]
        source_id = origin["source_record"]
        licence = origin["licence"]
        energy, instrument = origin["energy"], origin["instrument"]
        contributor = origin["contributor"] or authority
    else:
        precursor = first["deposited_precursor"]
        if precursor is None:
            return "no deposited measured precursor", None
        authority, source_id, licence = "FooDB precursor m/z", first["spectrum_id"], LICENCE
        energy, instrument, contributor = first["energy_raw"], first["instrument"], CITATION
    attribution = f"{CITATION} | {authority} | {source_id} | {contributor} | {licence}"
    return "eligible", {
        "spectrum_id": first["spectrum_id"],
        "foodb_ids": sorted(members),
        "xml_members": sorted(row["xml_member"] for row in group),
        "xml_adduct_mass": first["xml_adduct_mass"],
        "upstream_source": first["upstream_source"],
        "upstream_accession": first["upstream_accession"],
        "upstream_measured_record": source_id,
        "precursor_authority": authority,
        "upstream_licence": licence,
        "deposited_key": next(iter(keys)),
        "raw_adduct": first["ion"],
        "ionization_mode": first["ionization_mode"],
        "precursor_mz": precursor,
        "instrument_type": instrument or first["instrument"] or None,
        "instrument_kind": instrument_kind(instrument, first["instrument"]),
        "collision_energy_ev": energies_of(energy),
        "collision_energy_orig_units": _energy_unit(energy),
        "spectrum_kind": "experimental MS2",
        "library": "foodb:experimental-msms",
        "licence": LICENCE,
        "contributor": attribution,
    }


def _measured_product(record, peaks, catalog) -> tuple[str, dict | None]:
    candidates = [p for p in peaks if p["foodb_id"] in record["foodb_ids"] and len(p["ms2_mzs"])]
    if not candidates:
        return "no joined experimental peak list", None
    if len({_peak_identity(row) for row in candidates}) != 1:
        return "conflicting experimental peak lists", None
    chosen = min(candidates, key=lambda row: (row["foodb_id"], row["peak_list_member"]))
    structure = catalog[chosen["foodb_id"]][0]
    return "eligible", {
        **record,
        **chosen,
        "normalized_smiles": structure["smiles"],
        "accession": f"{chosen['foodb_id']}/{record['spectrum_id']}",
    }


def intake(
    data: Path, catalog: pd.DataFrame, xml_rows: list[dict], path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Resolve acquisition provenance and identities before decoding any deposited peak arrays."""
    by_compound, by_spectrum, by_list = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in catalog.to_dict("records"):
        by_compound[row["foodb_id"]].append(row)
    for row in xml_rows:
        by_spectrum[row["spectrum_id"]].append(row)
    for row in peak_list_inventory(path):
        by_list[row["spectrum_id"]].append(row)
    origins = _upstream_rows(data, xml_rows)
    candidates, details = {}, {}
    for accession, group in by_spectrum.items():
        decision, result = _measurement(group, by_list.get(accession, []), by_compound, origins)
        details[accession] = {
            "spectrum_id": accession,
            "foodb_ids": sorted({row["foodb_id"] for row in group}),
            "xml_members": sorted(row["xml_member"] for row in group),
            "peak_list_members": sorted(row["peak_list_member"] for row in by_list.get(accession, [])),
            "upstream_sources": sorted({row["upstream_source"] for row in group if row["upstream_source"]}),
            "upstream_accessions": sorted({row["upstream_accession"] for row in group if row["upstream_accession"]}),
            "decision": decision,
        }
        if result is not None:
            candidates[accession] = result

    physical = defaultdict(list)
    for peak in measured_lists(path, set(candidates)):
        physical[peak["spectrum_id"]].append(peak)
    accepted = {}
    groups = defaultdict(set)
    for accession, candidate in candidates.items():
        decision, result = _measured_product(candidate, physical[accession], by_compound)
        details[accession]["decision"] = decision
        if result is not None:
            accepted[accession] = result
            groups[_peak_identity(result)].add(result["deposited_key"])
    for accession, result in tuple(accepted.items()):
        if len(groups[_peak_identity(result)]) > 1:
            details[accession]["decision"] = "exact peak list with conflicting structures"
            del accepted[accession]

    result = pd.DataFrame(accepted.values()) if accepted else pd.DataFrame(columns=RECORD_COLUMNS)
    peak_records = [
        {
            key: item[key]
            for key in (
                "foodb_id",
                "spectrum_id",
                "peak_list_id",
                "peak_list_member",
                "ms2_mzs",
                "ms2_normalized_intensities",
            )
        }
        for item in accepted.values()
    ]
    peak_frame = pd.DataFrame.from_records(
        peak_records,
        columns=[
            "foodb_id",
            "spectrum_id",
            "peak_list_id",
            "peak_list_member",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    )
    counts = {
        "xml_members": len(xml_rows),
        "xml_members_restricted": sum(row["upstream_restricted"] for row in xml_rows),
        "unique_xml_spectrum_ids": len(by_spectrum),
        "xml_multi_label_spectrum_ids": sum(len({r["foodb_id"] for r in group}) > 1 for group in by_spectrum.values()),
        "matched_xml_raw_adduct_mass_members": sum(row["xml_adduct_mass"] is not None for row in xml_rows),
        "experimental_peak_list_members": sum(len(rows) for rows in by_list.values()),
        "peak_list_spectrum_ids": len(by_list),
        "peak_list_ids_without_xml": len(set(by_list) - set(by_spectrum)),
        "decoded_peak_list_members": sum(len(rows) for rows in physical.values()),
        "eligible_spectra": len(result),
        "eligible_deposited_keys": len({row["deposited_key"] for row in accepted.values()}),
        "decisions": dict(sorted(Counter(row["decision"] for row in details.values()).items())),
    }
    return result, pd.DataFrame(details.values()), peak_frame, counts


def verified_table(folder: Path, name: str) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads((folder / "downloads.json").read_text())
    path = folder / name
    if file_sha256(path) != manifest["tables"][name]:
        raise ValueError(f"{path}: FooDB normalized intake differs from its manifest")
    return pd.read_parquet(path), manifest


def reference_records(frame: pd.DataFrame) -> Iterator[dict]:
    """Restore library arrays for the common official reference builder."""
    for row in frame[RECORD_COLUMNS].to_dict("records"):
        for field in ("ms2_mzs", "ms2_normalized_intensities"):
            row[field] = np.asarray(row[field], dtype=np.float64)
        row["collision_energy_ev"] = list(row["collision_energy_ev"])
        yield row
