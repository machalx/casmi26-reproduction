"""Build a private molecule- and family-disjoint local challenge from measured spectra (0041)."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Field, model_validator
from rdkit import rdBase

from src.candidates.repository.structure_database_repository import STRUCTURE_DATABASE_FILE
from src.candidates.structure_table import EXACT_MASS
from src.chem.adduct import TEST_ADDUCTS
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.content_hash import file_sha256
from src.common.datamodels import FrozenModel
from src.common.paths import ROOT_DIR
from src.evaluation.panel_structures import index_structures
from src.evaluation.submission import read_rankings
from src.spectra.repository.competition_data_repository import (
    ADDUCT,
    INTENSITIES,
    MZS,
    PRECURSOR_MZ,
    SMILES,
    SOURCE,
    STRUCTURE_KEY,
    TRAIN_FILE,
)

ARMS = ("tune", "confirm")
DEFAULT_CONFIG = ROOT_DIR / "audits/local-panel-v2.json"
SPECTRUM_COLUMNS = [
    ADDUCT,
    PRECURSOR_MZ,
    MZS,
    INTENSITIES,
    "collision_energy_ev",
    "collision_energy_orig_units",
    "collision_energy_orig",
    "instrument_type",
    "ionization_mode",
    "base_peak_intensity",
]


class PanelConfig(FrozenModel):
    version: str
    expected_manifest_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$", exclude=True)
    seed: str
    tune_source: str
    confirm_source: str
    organizer_source: str
    historical_source: str
    public_queries_per_arm: int = Field(gt=0)
    scans_per_query: int = Field(gt=0)
    mass_min: float = Field(gt=0)
    mass_max: float
    candidate_ppm: float = Field(gt=0)
    tune_family_bucket: int = Field(ge=0)
    confirm_family_bucket: int = Field(ge=0)
    family_buckets: int = Field(ge=3)

    @model_validator(mode="after")
    def disjoint(self):
        buckets = {self.tune_family_bucket, self.confirm_family_bucket}
        sources = {self.tune_source, self.confirm_source, self.organizer_source, self.historical_source}
        if (
            len(buckets) != 2
            or max(buckets) >= self.family_buckets
            or len(sources) != 4
            or self.mass_max < self.mass_min
        ):
            raise ValueError("panel sources, family buckets or mass bounds are inconsistent")
        return self


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def store_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def reserve_confirmation(register: Path, decision: dict) -> None:
    """Reserve one frozen decision before scoring a held cohort. Permit exact reproduction of that decision."""
    with TemporaryDirectory(dir=register.parent) as tmp:
        proposed = Path(tmp) / "decision.json"
        store_json(proposed, decision)
        try:
            os.link(proposed, register)
        except FileExistsError:
            if json.loads(register.read_text()) != decision:
                raise ValueError("confirmation was already opened for a different frozen decision") from None


def prepare_index(data: Path, work: Path, workers: int) -> tuple[Path, dict]:
    """A reusable index, versioned by input bytes, RDKit version and family definition."""
    if workers < 1:
        raise ValueError("workers must be positive")
    work.mkdir(parents=True, exist_ok=True)
    path = work / "structures-v1.parquet"
    meta = work / "structures-v1.json"
    expected = {
        "train": file_sha256(data / TRAIN_FILE),
        "core": file_sha256(data / STRUCTURE_DATABASE_FILE),
        "rdkit": rdBase.rdkitVersion,
        "algorithm": 1,
    }
    if meta.exists():
        actual = json.loads(meta.read_text())
        if any(actual[k] != v for k, v in expected.items()) or actual["index"] != file_sha256(path):
            raise ValueError("structure index or inputs changed; select a new work directory")
        return path, actual
    with TemporaryDirectory(dir=work) as directory:
        tmp = Path(directory)
        index_structures(data / TRAIN_FILE, data / STRUCTURE_DATABASE_FILE, workers).to_parquet(
            tmp / path.name, index=False
        )
        expected["index"] = file_sha256(tmp / path.name)
        store_json(tmp / meta.name, expected)
        os.replace(tmp / path.name, path)
        os.replace(tmp / meta.name, meta)
    return path, expected


def previously_scored(data: Path, keyer: ConnectivityKeyer) -> set[str]:
    """Union the answers of all recorded local runs, including older per-split files."""
    seen_files = set()
    smiles = set()
    for path in (data / "validation").rglob("solution.csv"):
        identity = file_sha256(path)
        if identity not in seen_files:
            seen_files.add(identity)
            smiles.update(s for candidates in read_rankings(path).values() for s in candidates)
    return {key for s in smiles if (key := keyer.key(s))}


def scanned_rows(data: Path, quality: Path, train_hash: str) -> pd.DataFrame:
    parquet = pq.ParquetFile(quality)
    meta = parquet.schema_arrow.metadata or {}
    if meta.get(b"training_sha256", b"").decode() != train_hash:
        raise ValueError("the row-quality evidence must identify the exact training parquet")
    qa = parquet.read(columns=["row", "first_rejection", "peak_fingerprint", "scorer_key"]).to_pandas()
    raw = pq.read_table(data / TRAIN_FILE, columns=[SOURCE, STRUCTURE_KEY, ADDUCT, PRECURSOR_MZ, "instrument_type"])
    frame = raw.to_pandas(categories=[SOURCE, STRUCTURE_KEY, ADDUCT, "instrument_type"])
    if len(qa) != len(frame) or not np.array_equal(qa["row"].to_numpy(), np.arange(len(frame))):
        raise ValueError("QA evidence does not cover every training row in order")
    frame["scorer_key"] = qa.scorer_key.astype("category")
    frame["peak_fingerprint"] = qa.peak_fingerprint
    frame["valid"] = qa.first_rejection.isna() & qa.peak_fingerprint.notna() & qa.scorer_key.notna()
    return frame


def _family_bucket(seed: str, family: str, buckets: int) -> int:
    return int(digest(seed + "|" + family)[:12], 16) % buckets


def held_family_roles(config: PanelConfig, families, organizer_families: set[str]) -> dict[str, str]:
    roles = {}
    for family in families:
        bucket = _family_bucket(config.seed, family, config.family_buckets)
        if family in organizer_families:
            roles[family] = ARMS[_family_bucket(config.seed + "-organizer", family, 2)]
        elif bucket == config.tune_family_bucket:
            roles[family] = "tune"
        elif bucket == config.confirm_family_bucket:
            roles[family] = "confirm"
    return roles


def choose_panel(
    config: PanelConfig, rows: pd.DataFrame, structures: pd.DataFrame, prior: set[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Return private query metadata, selected scan rows, allowed fit rows and permitted fit DB."""
    # Ambiguous graph families and invalid structures cannot certify family disjointness.
    family_groups = structures.groupby(STRUCTURE_KEY)["family"]
    usable = set(family_groups.nunique().loc[lambda x: x == 1].index)
    usable -= set(structures.loc[structures.family.isna(), STRUCTURE_KEY])
    base = structures[structures[STRUCTURE_KEY].isin(usable)].drop_duplicates(STRUCTURE_KEY).set_index(STRUCTURE_KEY)
    core_keys = set(structures.loc[structures.in_core, STRUCTURE_KEY])
    historical = rows[SOURCE] == config.historical_source
    historical_keys = set(rows.loc[historical, "scorer_key"].dropna()) | prior
    valid = rows.valid & rows[ADDUCT].isin(TEST_ADDUCTS)
    # An identical peak list associated with distinct scorer identities is never an independent experiment.
    collisions = rows[["peak_fingerprint", "scorer_key"]].dropna().drop_duplicates()
    conflicts = set(collisions.loc[collisions.peak_fingerprint.duplicated(keep=False), "peak_fingerprint"])
    # pandas' isin can strip trailing NULs when coercing a set of bytes to a NumPy array.
    # Fingerprints are opaque 16-byte digests. Python set membership compares every byte.
    valid &= ~rows.peak_fingerprint.map(conflicts.__contains__)
    keys = rows[STRUCTURE_KEY]
    eligible_keys = set(base.index[base[EXACT_MASS].between(config.mass_min, config.mass_max)]) & core_keys
    eligible = rows[valid & keys.isin(eligible_keys) & ~rows.scorer_key.isin(historical_keys)]
    org = eligible[(eligible[SOURCE] == config.organizer_source) & (eligible.instrument_type.str.lower() == "timstof")]
    org_families = set(base.loc[base.index.isin(org[STRUCTURE_KEY].unique()), "family"])
    family_roles = held_family_roles(config, base.family.unique(), org_families)
    base = base.assign(arm=base.family.map(family_roles))
    # One scorer identity may occur under several deposited keys. Exclude all its variants from fitting
    # if any held family contains it. Exclude identities with conflicting assignments from the query draws.
    graph_id = rows.loc[rows.scorer_key.notna(), [STRUCTURE_KEY, "scorer_key"]].drop_duplicates()
    assigned = graph_id.merge(base[["family", "arm"]], on=STRUCTURE_KEY, how="left")
    ambiguous = assigned.groupby("scorer_key", observed=True).family.nunique().loc[lambda s: s > 1].index
    eligible = eligible[~eligible.scorer_key.isin(ambiguous)]
    held_scorers = set(assigned.loc[assigned.arm.notna() | assigned.family.isna(), "scorer_key"])
    query_meta, query_scans = [], []
    draw_counts = {}
    used_identities = set()
    for arm, source in zip(ARMS, (config.tune_source, config.confirm_source), strict=True):
        for domain, subset in (
            ("organizer", eligible.loc[eligible.index.intersection(org.index)]),
            ("public", eligible[eligible[SOURCE] == source]),
        ):
            subset = subset[subset[STRUCTURE_KEY].isin(base.index[base.arm == arm])]
            subset = subset[~subset.scorer_key.isin(used_identities)]
            by_key = subset.groupby("scorer_key", observed=True)
            ordered = sorted(by_key.groups, key=lambda k: digest(config.seed + "|" + k))
            draw_counts[f"{arm}/{domain}"] = len(ordered)
            if domain == "public":
                ordered = ordered[: config.public_queries_per_arm]
            for scorer in ordered:
                scans = by_key.get_group(scorer)
                # Sample unique acquisitions from one source, independent of precursor precision and answer rank.
                scans = (
                    scans.sort_values("peak_fingerprint")
                    .drop_duplicates("peak_fingerprint")
                    .iloc[: config.scans_per_query]
                )
                key = str(scans.iloc[0][STRUCTURE_KEY])
                graph = base.loc[key]
                query_id = "q_" + digest(config.seed + "|id|" + scorer)[:20]
                used_identities.add(scorer)
                query_meta.append(
                    {
                        "molecule_id": query_id,
                        "arm": arm,
                        "domain": domain,
                        "source": str(scans.iloc[0][SOURCE]),
                        "family": graph.family,
                        "scorer_key": scorer,
                        STRUCTURE_KEY: key,
                        SMILES: graph[SMILES],
                    }
                )
                query_scans.extend({"molecule_id": query_id, "row": int(i)} for i in scans.index)
    labels = pd.DataFrame(query_meta)
    if labels.empty or set(labels.arm) != set(ARMS):
        raise ValueError(f"no eligible public/organizer queries on one side of the split: {draw_counts}")
    scan_ids = pd.DataFrame(query_scans)
    held_sources = rows[SOURCE].isin([config.tune_source, config.confirm_source, config.historical_source])
    held_fingerprints = set(rows.loc[held_sources | rows.scorer_key.isin(held_scorers), "peak_fingerprint"].dropna())
    fit = rows[
        valid
        & ~held_sources
        & keys.isin(base.index[base.arm.isna()])
        & ~rows.scorer_key.isin(held_scorers | historical_keys)
        & ~rows.peak_fingerprint.map(held_fingerprints.__contains__)
    ]
    fit = fit.drop_duplicates(subset=["peak_fingerprint", "scorer_key", ADDUCT])
    fit_keys = fit[[STRUCTURE_KEY, SOURCE]].copy()
    fit_keys.insert(0, "row", fit.index)
    allowed = structures[structures.in_core & structures[STRUCTURE_KEY].isin(base.index[base.arm.isna()])].copy()
    prohibited_deposited = set(graph_id.loc[graph_id.scorer_key.isin(held_scorers | historical_keys), STRUCTURE_KEY])
    allowed = allowed[~allowed[STRUCTURE_KEY].isin(prohibited_deposited)]
    # Bare historical structures from another deposited representation are excluded by the trainer's
    # normal P3 masking. Held-out molecules' generic atom/bond topology is invariant to tautomerism.
    stats = {
        "draw_eligible": draw_counts,
        "prior_scored_identities": len(prior),
        "conflicting_signatures": len(conflicts),
        "organizer_families": len(org_families),
        "fit_scans": len(fit),
        "fit_keys": fit[STRUCTURE_KEY].nunique(),
        "fit_sources": {str(k): int(v) for k, v in fit[SOURCE].value_counts().items() if v},
        "fit_core_keys": allowed[STRUCTURE_KEY].nunique(),
        "query_scans": len(scan_ids),
        "cells": labels.groupby(["arm", "domain"]).size().rename("queries").reset_index().to_dict("records"),
    }
    return labels, scan_ids, fit_keys, allowed, stats


def _read_selected(path: Path, rows: pd.DataFrame) -> pa.Table:
    selected = rows.set_index("row").molecule_id
    chunks = []
    pos = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=SPECTRUM_COLUMNS, batch_size=32768):
        group = selected[(selected.index >= pos) & (selected.index < pos + len(batch))]
        if len(group):
            kept = pa.Table.from_batches([batch]).take(pa.array(group.index - pos))
            chunks.append(
                kept.append_column("row", pa.array(group.index)).append_column("molecule_id", pa.array(group))
            )
        pos += len(batch)
    return pa.concat_tables(chunks)


def candidate_windows(scans: pa.Table, structures: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    """Propose the complete COCONUT window using the measured ions, without labels or mass-error ranking."""
    core = structures[structures.in_core & structures[EXACT_MASS].notna()].drop_duplicates(STRUCTURE_KEY)
    core = core.sort_values(EXACT_MASS, kind="stable")
    masses = core[EXACT_MASS].to_numpy()
    out = []
    for ident, group in scans.select(["molecule_id", ADDUCT, PRECURSOR_MZ]).to_pandas().groupby("molecule_id"):
        neutral = np.median(
            [TEST_ADDUCTS[a].neutral_mass(m) for a, m in zip(group[ADDUCT], group[PRECURSOR_MZ], strict=True)]
        )
        margin = neutral * tolerance * 1e-6
        lo, hi = np.searchsorted(masses, neutral - margin), np.searchsorted(masses, neutral + margin, side="right")
        candidates = core.iloc[lo:hi].sort_values(STRUCTURE_KEY)
        out.extend(
            {"molecule_id": ident, STRUCTURE_KEY: k, SMILES: s}
            for k, s in candidates[[STRUCTURE_KEY, SMILES]].itertuples(index=False, name=None)
        )
    return pd.DataFrame(out, columns=["molecule_id", STRUCTURE_KEY, SMILES])


def build_panel(data: Path, config: PanelConfig, work: Path, destination: Path, quality: Path, workers: int) -> dict:
    if destination.exists():
        raise ValueError(f"panel already exists at {destination}; use check or build a new version")
    path, index_meta = prepare_index(data, work, workers)
    structures = pd.read_parquet(path)
    rows = scanned_rows(data, quality, index_meta["train"])
    prior = previously_scored(data, ConnectivityKeyer())
    labels, scan_ids, fit, allowed, stats = choose_panel(config, rows, structures, prior)
    target = destination.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as parent:
        staging = Path(parent) / "panel"
        staging.mkdir()
        labels.sort_values("molecule_id").to_parquet(staging / "labels.parquet", index=False)
        scans = _read_selected(data / TRAIN_FILE, scan_ids)
        pq.write_table(scans, staging / "queries.parquet")
        candidates = candidate_windows(scans, structures, config.candidate_ppm)
        candidates.to_parquet(staging / "candidates.parquet", index=False)
        fit.to_parquet(staging / "fit_rows.parquet", index=False)
        allowed[[STRUCTURE_KEY, SMILES, EXACT_MASS]].drop_duplicates(STRUCTURE_KEY).to_parquet(
            staging / "fit_core.parquet", index=False
        )
        # The legacy training CLI expects the 250's source to exist and removes it (including tautomers) itself.
        # These rows are kept outside fit_rows and are never learner inputs.
        historic = rows.index[rows[SOURCE] == config.historical_source].to_numpy()
        pd.DataFrame({"row": historic}).to_parquet(staging / "legacy_validation_rows.parquet", index=False)
        manifest = {
            "schema_version": 1,
            "config": config.model_dump(),
            "rdkit": rdBase.rdkitVersion,
            "inputs": index_meta,
            "quality_sha256": file_sha256(quality),
            "prior_scorers_sha256": digest("\n".join(sorted(prior))),
            "statistics": stats,
            "files": {p.name: file_sha256(p) for p in sorted(staging.iterdir())},
        }
        store_json(staging / "manifest.json", manifest)
        if (
            config.expected_manifest_sha256
            and file_sha256(staging / "manifest.json") != config.expected_manifest_sha256
        ):
            raise ValueError(
                "rebuilt panel differs from the published release; check inputs and historical solutions "
                "or choose a new version"
            )
        staging.rename(target)
    return manifest


def check_panel(panel: Path) -> dict:
    manifest = json.loads((panel / "manifest.json").read_text())
    published = PanelConfig.model_validate_json(DEFAULT_CONFIG.read_text())
    if (
        manifest["config"]["version"] == published.version
        and file_sha256(panel / "manifest.json") != published.expected_manifest_sha256
    ):
        raise ValueError("panel manifest differs from the published release")
    names = {
        "labels.parquet",
        "queries.parquet",
        "candidates.parquet",
        "fit_rows.parquet",
        "fit_core.parquet",
        "legacy_validation_rows.parquet",
    }
    if manifest["schema_version"] != 1 or set(manifest["files"]) != names:
        raise ValueError("panel format or file list differs")
    for filename, identity in manifest["files"].items():
        if file_sha256(panel / filename) != identity:
            raise ValueError(f"panel artifact changed: {filename}")
    labels = pd.read_parquet(panel / "labels.parquet")
    queries = pd.read_parquet(panel / "queries.parquet", columns=["row", "molecule_id"])
    fit = pd.read_parquet(panel / "fit_rows.parquet", columns=["row", STRUCTURE_KEY, SOURCE])
    if (
        labels.scorer_key.duplicated().any()
        or labels.molecule_id.duplicated().any()
        or labels.groupby("family").arm.nunique().max() > 1
    ):
        raise ValueError("a query identity or family crosses evaluation roles")
    if set(queries.molecule_id) != set(labels.molecule_id) or queries.row.duplicated().any():
        raise ValueError("query scans do not identify unique labelled molecules")
    if np.intersect1d(fit.row, queries.row).size or set(fit[STRUCTURE_KEY]) & set(labels[STRUCTURE_KEY]):
        raise ValueError("query/fit overlap")
    cfg = PanelConfig.model_validate(manifest["config"])
    if set(fit[SOURCE]) & {cfg.tune_source, cfg.confirm_source, cfg.historical_source}:
        raise ValueError("held source in the fitting rows")
    return manifest


def materialize_fit(panel: Path, original: Path, destination: Path, max_structures: int | None) -> dict:
    """A new CASMI_DATA_DIR for existing trainers, with both spectral and bare-structure roles masked."""
    manifest = check_panel(panel)
    if file_sha256(original / TRAIN_FILE) != manifest["inputs"]["train"]:
        raise ValueError("original training bytes differ from the panel")
    if destination.exists():
        raise ValueError(f"fit dataset already exists at {destination}")
    if max_structures is not None and max_structures < 1:
        raise ValueError("max_structures must be positive")
    allowed = pd.read_parquet(panel / "fit_rows.parquet")
    if max_structures is not None:
        distinct = allowed[STRUCTURE_KEY].astype(str).unique()
        ordered = sorted(distinct, key=lambda s: digest(manifest["config"]["seed"] + "|fit|" + s))
        allowed = allowed[allowed[STRUCTURE_KEY].isin(ordered[:max_structures])]
    legacy = pd.read_parquet(panel / "legacy_validation_rows.parquet").row.to_numpy()
    kept = np.sort(np.concatenate([allowed.row.to_numpy(), legacy]))
    if len(np.unique(kept)) != len(kept):
        raise ValueError("historical and training roles overlap")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        target = Path(directory) / "fit"
        (target / STRUCTURE_DATABASE_FILE.parent).mkdir(parents=True)
        reader = pq.ParquetFile(original / TRAIN_FILE)
        with pq.ParquetWriter(target / TRAIN_FILE, reader.schema_arrow) as writer:
            start = 0
            for batch in reader.iter_batches(batch_size=32768):
                i, j = np.searchsorted(kept, [start, start + len(batch)])
                if j > i:
                    writer.write_batch(batch.take(pa.array(kept[i:j] - start)))
                start += len(batch)
        # A mutable training workspace must not share a writable inode with the frozen panel.
        shutil.copyfile(panel / "fit_core.parquet", target / STRUCTURE_DATABASE_FILE)
        info = {
            "schema_version": 1,
            "panel_sha256": file_sha256(panel / "manifest.json"),
            "panel_id": manifest["config"]["version"],
            "historical_source": manifest["config"]["historical_source"],
            "training_sha256": file_sha256(target / TRAIN_FILE),
            "structure_table_sha256": manifest["files"]["fit_core.parquet"],
            "fit_keys": allowed[STRUCTURE_KEY].nunique(),
            "fit_scans": len(allowed),
            "legacy_validation_scans": len(legacy),
            "max_fit_structures": max_structures,
        }
        store_json(target / "fit-manifest.json", info)
        (target / STRUCTURE_DATABASE_FILE).with_suffix(".parquet.sha256").write_text(
            info["structure_table_sha256"] + "\n"
        )
        target.rename(destination)
    return info


def inspect_roles(panel: Path, original: Path, quality: Path) -> dict:
    """Rejoin actual fit and query rows to independent whole-file identity/peak evidence. Fail closed on overlap."""
    manifest = check_panel(panel)
    ph = file_sha256(quality)
    if ph != manifest["quality_sha256"] or file_sha256(original / TRAIN_FILE) != manifest["inputs"]["train"]:
        raise ValueError("source data or row-quality manifest differs from the frozen panel")
    idx_path, idx_meta = prepare_index(original, original / "local-eval", 1)
    if idx_meta != manifest["inputs"]:
        raise ValueError("family index differs from the frozen panel")
    index = pd.read_parquet(idx_path, columns=[STRUCTURE_KEY, SMILES, "family", EXACT_MASS])
    qa = pq.read_table(
        quality, columns=["row", "first_rejection", "scorer_key", "peak_fingerprint", "source", "deposited_key"]
    ).to_pandas()
    if not np.array_equal(qa.row.to_numpy(), np.arange(len(qa))):
        raise ValueError("quality rows changed their order")
    labels = pd.read_parquet(panel / "labels.parquet")
    scans = pd.read_parquet(panel / "queries.parquet", columns=["row", "molecule_id"])
    actual = scans.merge(
        labels[["molecule_id", "scorer_key", STRUCTURE_KEY, "source"]], on="molecule_id", validate="many_to_one"
    )
    qry = qa.iloc[actual.row.to_numpy()]
    fit_rows = pd.read_parquet(panel / "fit_rows.parquet")
    fit = qa.iloc[fit_rows.row.to_numpy()]
    if (
        list(qry.scorer_key) != list(actual.scorer_key)
        or list(qry.source) != list(actual.source)
        or list(qry.deposited_key) != list(actual[STRUCTURE_KEY])
        or list(fit.deposited_key) != list(fit_rows[STRUCTURE_KEY])
        or list(fit.source) != list(fit_rows[SOURCE])
    ):
        raise ValueError("stored query or fit assignments disagree with the original row identities")
    known = set(labels.scorer_key)
    families = set(labels.family)
    fit_core = pd.read_parquet(panel / "fit_core.parquet")
    fit_keys = set(fit_rows[STRUCTURE_KEY]) | set(fit_core[STRUCTURE_KEY])
    indexed_fit = index[index[STRUCTURE_KEY].isin(fit_keys)]
    from src.evaluation.validation_split import structures_keyed_as

    query_masses = index.loc[index[STRUCTURE_KEY].isin(labels[STRUCTURE_KEY]), EXACT_MASS].dropna().unique()
    held_sources = [manifest["config"][k] for k in ("tune_source", "confirm_source", "historical_source")]
    held_signatures = set(qa.loc[qa.source.isin(held_sources), "peak_fingerprint"].dropna())
    overlap = {
        "rejected_query_scans": int(qry.first_rejection.notna().sum()),
        "rejected_fit_scans": int(fit.first_rejection.notna().sum()),
        "missing_signatures": int(qry.peak_fingerprint.isna().sum() + fit.peak_fingerprint.isna().sum()),
        "queried_scorer_keys_in_fit": len(known & set(fit.scorer_key)),
        "queried_families_in_fit_or_bare_structures": len(families & set(indexed_fit.family)),
        "queried_peak_signatures_in_fit": len(set(qry.peak_fingerprint) & set(fit.peak_fingerprint)),
        "held_source_signatures_in_fit": len(held_signatures & set(fit.peak_fingerprint)),
        "queried_scorer_keys_in_bare_structure_table": len(
            structures_keyed_as(ConnectivityKeyer(), fit_core, known, query_masses)
        ),
        "duplicate_fit_rows": int(fit_rows.row.duplicated().sum()),
        "queried_signatures_in_visible_smoke_test": None,
    }
    visible = quality.with_name("test_rows.parquet")
    if visible.exists():
        test = pq.read_table(visible, columns=["peak_fingerprint"]).column(0).to_pylist()
        overlap["queried_signatures_in_visible_smoke_test"] = len(set(test) & set(qry.peak_fingerprint))
    problems = {k: v for k, v in overlap.items() if v}
    if problems:
        raise ValueError(f"role violations: {problems}")
    return {
        "panel_sha256": file_sha256(panel / "manifest.json"),
        "fit_scans": len(fit),
        "query_scans": len(qry),
        "queried_scorer_keys": len(known),
        "held_families": len(families),
        "overlap": overlap,
    }
