
import csv
import gzip
import io
import json
import multiprocessing
import re
import sys
import tarfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

from src.candidates.structure_table import EXACT_MASS
from src.chem.connectivity_key import CONNECTIVITY_KEY_LENGTH
from src.chem.structure_admission import default_structure_admission
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY

SOURCE_IDS = "source_ids"
LICENCE = "licence"
NO_KEY = "RDKit makes an InChIKey"
# SMILES handed to one worker process at a time.
CHUNK_SIZE = 20_000


def npatlas_rows(path: Path) -> Iterator[tuple[str, str]]:
    """(NPAtlas id, SMILES) of each compound of NPAtlas's TSV download (`NPAtlas_download.tsv`)."""
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if row.get("compound_smiles"):
                yield row["npaid"], row["compound_smiles"]


def mibig_rows(path: Path) -> Iterator[tuple[str, str]]:
    """(MIBiG accession and compound name, SMILES) of each compound with a structure in MIBiG's JSON archive
    (`mibig_json_4.0.tar.gz`, one JSON file a gene cluster), read from the archive without unpacking it."""
    with tarfile.open(path) as archive:
        for member in archive:
            if not (member.isfile() and member.name.endswith(".json")):
                continue
            entry = json.load(archive.extractfile(member))
            for compound in entry.get("compounds") or []:
                if compound.get("structure"):
                    yield f"{entry.get('accession')}:{compound.get('name')}", compound["structure"]


def sdf_property_rows(path: Path, id_field: str, smiles_field: str) -> Iterator[tuple[str, str]]:
    """(id, SMILES) of each record of an SD file whose data fields hold both, read as text: StreptomeDB's
    `streptomedb.sdf` gives `compound_id` and `canonical_smiles`. The molecule blocks are not parsed."""
    fields: dict[str, str] = {}
    name: str | None = None
    with path.open(encoding="utf-8", errors="replace") as file:
        for raw in file:
            line = raw.rstrip("\n")
            if line.startswith("$$$$"):
                if fields.get(id_field) and fields.get(smiles_field):
                    yield fields[id_field], fields[smiles_field]
                fields, name = {}, None
            elif line.startswith(">"):
                found = re.search(r"<([^>]+)>", line)
                name = found.group(1) if found else None
            elif name is not None:
                if line.strip():
                    fields.setdefault(name, line.strip())
                else:
                    name = None


def lotus_rows(path: Path) -> Iterator[tuple[str, str]]:
    """(Wikidata id, SMILES) of each structure of a LOTUS frozen export's metadata (`*_frozen_metadata.csv.gz`, one
    row a structure, organism and reference): each structure once, by its 2D SMILES where given."""
    seen: set[str] = set()
    columns = ["structure_wikidata", "structure_smiles_2D", "structure_smiles"]
    for chunk in pd.read_csv(path, usecols=columns, dtype=str, chunksize=200_000):
        for wikidata, flat, smiles in zip(*(chunk[column] for column in columns), strict=True):
            chosen = flat if isinstance(flat, str) and flat else smiles
            if isinstance(chosen, str) and chosen and wikidata not in seen:
                seen.add(wikidata)
                yield str(wikidata).rsplit("/", 1)[-1], chosen


def chebi_rows(structures_path: Path, compounds_path: Path, minimum_stars: int = 0) -> Iterator[tuple[str, str]]:
    """(ChEBI accession, SMILES) of each default structure of ChEBI's flat files (`structures.tsv.gz`,
    `compounds.tsv.gz`) whose compound has at least `minimum_stars` (3: checked by ChEBI's curators)."""
    compounds = pd.read_csv(compounds_path, sep="\t", usecols=["id", "chebi_accession", "stars"], dtype=str)
    stars = pd.to_numeric(compounds["stars"], errors="coerce").fillna(0)
    chosen = compounds[stars >= minimum_stars]
    accession = dict(zip(chosen["id"], chosen["chebi_accession"], strict=True))
    for row in _tsv_rows(structures_path, ["compound_id", "smiles", "default_structure"]):
        compound = accession.get(row["compound_id"])
        if compound and row["smiles"] and row["default_structure"].strip().lower() in {"t", "true", "1"}:
            yield compound, row["smiles"]


def chebi_cross_references(
    accessions_path: Path, compounds_path: Path, sources_path: Path, source_name: str
) -> dict[str, list[str]]:
    """ChEBI's accessions of each id of another database (`database_accession.tsv.gz`), the database named as
    ChEBI's `source.tsv.gz` names it (`LIPID MAPS`). Example: {"LMFA01010001": ["CHEBI:15756"]}."""
    compounds = pd.read_csv(compounds_path, sep="\t", usecols=["id", "chebi_accession"], dtype=str)
    accession = dict(zip(compounds["id"], compounds["chebi_accession"], strict=True))
    sources = pd.read_csv(sources_path, sep="\t", usecols=["id", "name"], dtype=str)
    wanted = set(sources.loc[sources["name"] == source_name, "id"])
    references: dict[str, list[str]] = defaultdict(list)
    for row in _tsv_rows(accessions_path, ["compound_id", "accession_number", "source_id"]):
        if row["source_id"] in wanted and row["compound_id"] in accession:
            references[row["accession_number"]].append(accession[row["compound_id"]])
    return dict(references)


def pubchem_depositor_compounds(sid_map_path: Path, depositor: str) -> dict[int, list[str]]:
    """The PubChem compounds (CID) a depositor's substances stand for, with the depositor's own ids, from PubChem's
    `SID-Map.gz` (SID, source, the source's id, CID). Example: {5280450: ["LMFA01030120"]}."""
    compounds: dict[int, list[str]] = defaultdict(list)
    with gzip.open(sid_map_path, "rt", encoding="utf-8", errors="replace") as file:
        for line in file:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 4 and fields[1] == depositor and fields[3]:
                compounds[int(fields[3])].append(fields[2])
    return dict(compounds)


def pubchem_smiles(cid_smiles_path: Path, wanted: Iterable[int]) -> dict[int, str]:
    """The SMILES of the `wanted` CIDs, from PubChem's `CID-SMILES.gz` (CID, SMILES)."""
    wanted_set = set(wanted)
    found: dict[int, str] = {}
    with gzip.open(cid_smiles_path, "rt", encoding="utf-8") as file:
        for line in file:
            cid, _, smiles = line.rstrip("\n").partition("\t")
            if int(cid) in wanted_set:
                found[int(cid)] = smiles
    return found


def lipid_maps_rows(
    sid_map_path: Path,
    cid_smiles_path: Path,
    chebi_structures_path: Path,
    chebi_compounds_path: Path,
    chebi_accessions_path: Path,
    chebi_sources_path: Path,
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """(LMSD id, SMILES) of the LIPID MAPS structures that PubChem's LIPID MAPS records and ChEBI's cross-references
    reach, and how many ids each route gave."""
    by_cid = pubchem_depositor_compounds(sid_map_path, "LIPID MAPS")
    smiles_of_cid = pubchem_smiles(cid_smiles_path, by_cid)
    rows = [(lmsd_id, smiles_of_cid[cid]) for cid, ids in by_cid.items() if cid in smiles_of_cid for lmsd_id in ids]
    references = chebi_cross_references(chebi_accessions_path, chebi_compounds_path, chebi_sources_path, "LIPID MAPS")
    chebi_smiles = dict(chebi_rows(chebi_structures_path, chebi_compounds_path))
    chebi_routed = [
        (lmsd_id, chebi_smiles[accession])
        for lmsd_id, accessions in references.items()
        for accession in accessions
        if accession in chebi_smiles
    ]
    routes = {
        "pubchem_compounds": len(by_cid),
        "pubchem_ids": len({lmsd_id for ids in by_cid.values() for lmsd_id in ids}),
        "chebi_ids": len({lmsd_id for lmsd_id, _ in chebi_routed}),
    }
    return rows + chebi_routed, routes


def _tsv_rows(path: Path, columns: list[str]) -> Iterator[dict[str, str]]:
    """The `columns` of each row of a (gzipped) TSV whose fields may hold quoted line breaks (ChEBI's molfiles)."""
    previous_limit = csv.field_size_limit(sys.maxsize)
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file, delimiter="\t"):
                yield {column: row.get(column) or "" for column in columns}
    finally:
        csv.field_size_limit(previous_limit)


def _keyed(rows: list[tuple[str, str]]) -> list[tuple[str, str, str, float] | tuple[str, str, None, None]]:
    """For each (source id, SMILES): (source id, SMILES, inchikey14, exact mass), or the broken rule's name in
    place of the key and None for the mass."""
    admission = default_structure_admission()
    keyed = []
    for source_id, smiles in rows:
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
            broken = admission.molecule_broken_rule(molecule)
            if broken is not None:
                keyed.append((source_id, smiles, None, broken))
                continue
            try:
                key = Chem.MolToInchiKey(molecule)[:CONNECTIVITY_KEY_LENGTH]
            except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
                key = ""
        if not key:
            keyed.append((source_id, smiles, None, NO_KEY))
        else:
            keyed.append((source_id, smiles, key, Descriptors.ExactMolWt(molecule)))
    return keyed


def _keyed_smiles(smiles: list[str]) -> list[tuple[str | None, float | str]]:
    return [(key, mass_or_reason) for _, _, key, mass_or_reason in _keyed([("", one) for one in smiles])]


def structure_keys(smiles: Iterable[str], workers: int = 1) -> dict[str, tuple[str | None, float | str]]:
    distinct = sorted(set(smiles))
    chunks = [distinct[start : start + CHUNK_SIZE] for start in range(0, len(distinct), CHUNK_SIZE)]
    if workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            keyed = [item for part in executor.map(_keyed_smiles, chunks) for item in part]
    else:
        keyed = [item for chunk in chunks for item in _keyed_smiles(chunk)]
    return dict(zip(distinct, keyed, strict=True))


def admitted_structure_table(
    rows: Iterable[tuple[str, str]], licence: str, workers: int = 1
) -> tuple[pd.DataFrame, dict[str, int]]:
    """One row a structure key of the admitted `rows` (source id, SMILES): its first SMILES, exact mass, every source
    id that wrote it (sorted, comma-joined) and `licence`; and the counts of rows read, admitted and rejected by
    reason. Example: rows ("A", "CCO"), ("B", "OCC"), ("C", "[Na+].[Cl-]") give one row, ethanol with "A,B", and
    one rejection for the fragment rule."""
    rows = list(rows)
    chunks = [rows[start : start + CHUNK_SIZE] for start in range(0, len(rows), CHUNK_SIZE)]
    if workers > 1 and len(chunks) > 1:
        # Spawned, not forked: a fork of a process with threads can deadlock.
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            keyed = [item for part in executor.map(_keyed, chunks) for item in part]
    else:
        keyed = [item for chunk in chunks for item in _keyed(chunk)]
    counts: dict[str, int] = defaultdict(int)
    counts["rows_read"] = len(rows)
    first: dict[str, tuple[str, float]] = {}
    ids: dict[str, set[str]] = defaultdict(set)
    for source_id, smiles, key, mass_or_reason in keyed:
        if key is None:
            counts[f"rejected: {mass_or_reason}"] += 1
            continue
        counts["rows_admitted"] += 1
        first.setdefault(key, (smiles, float(mass_or_reason)))
        ids[key].add(source_id)
    table = pd.DataFrame(
        {
            STRUCTURE_KEY: list(first),
            SMILES: [smiles for smiles, _ in first.values()],
            EXACT_MASS: np.array([mass for _, mass in first.values()], dtype=np.float64),
            SOURCE_IDS: [",".join(sorted(ids[key])) for key in first],
            LICENCE: licence,
        }
    )
    counts["structures"] = len(table)
    return table.sort_values(EXACT_MASS, kind="stable").reset_index(drop=True), dict(counts)


def structures_new_to(tables: dict[str, pd.DataFrame], known_keys: Iterable[str]) -> tuple[pd.DataFrame, dict]:
    known = set(known_keys)
    parts, counts = [], {}
    for name, table in tables.items():
        new = table[~table[STRUCTURE_KEY].isin(known)]
        counts[name] = {"structures": len(table), "new": len(new)}
        ids = [",".join(f"{name}:{one}" for one in str(joined).split(",")) for joined in new[SOURCE_IDS]]
        parts.append(new.assign(**{SOURCE_IDS: ids}))
    joined = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[STRUCTURE_KEY])
    grouped = joined.groupby(STRUCTURE_KEY, sort=False)
    table = grouped.first().reset_index()
    table[SOURCE_IDS] = grouped[SOURCE_IDS].agg(",".join).to_numpy()
    table[LICENCE] = grouped[LICENCE].agg(lambda values: "; ".join(dict.fromkeys(values))).to_numpy()
    counts["structures"] = len(table)
    return table.sort_values(EXACT_MASS, kind="stable").reset_index(drop=True), counts
