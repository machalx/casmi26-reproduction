
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, rdBase

from src.candidates.public_structure_sources import structure_keys
from src.candidates.structure_table import EXACT_MASS
from src.chem.adduct import TEST_ADDUCTS
from src.chem.adduct_notation import canonical_adduct
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.neutral_form import NeutralFormer
from src.common.content_hash import file_sha256, store_hash
from src.evaluation.added_catalog import held_out_keys
from src.evaluation.b_panel import PANEL_NAME
from src.evaluation.massspecgym_audit import (
    BEST_COSINE,
    COPY_COSINE,
    TRAINING_ROW,
    TRAINING_SOURCE,
    SameMeasurementRule,
    _compare_group,
)
from src.spectra.datamodels import Spectrum, SpectrumPreprocessingConfig
from src.spectra.library_formats import instrument_kind, json_array_items, mgf_records, msp_records
from src.spectra.peak_list_copies import peak_list_signatures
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
from src.spectra.repository.prediction_reference_repository import is_prediction_reference_export

BUILD_VERSION = 1
ACCESSION = "accession"
LIBRARY = "library"
LICENCE = "licence"
CONTRIBUTOR = "contributor"
ION_MODE = "ionization_mode"
INSTRUMENT_KIND = "instrument_kind"
SPECTRUM_KIND = "spectrum_kind"
RAW_ADDUCT = "raw_adduct"
HELD_OUT_AS = "held_out_as"
RECORD_COLUMNS = [
    ACCESSION,
    LIBRARY,
    SMILES,
    RAW_ADDUCT,
    ION_MODE,
    PRECURSOR_MZ,
    INSTRUMENT,
    INSTRUMENT_KIND,
    COLLISION_ENERGIES,
    ENERGY_UNIT,
    LICENCE,
    CONTRIBUTOR,
    SPECTRUM_KIND,
    MZS,
    INTENSITIES,
]
REFERENCE_SCHEMA = pa.schema(
    [
        (STRUCTURE_KEY, pa.string()),
        (SMILES, pa.string()),
        (SOURCE, pa.string()),
        (ADDUCT, pa.string()),
        (PRECURSOR_MZ, pa.float64()),
        (MZS, pa.list_(pa.float64())),
        (INTENSITIES, pa.list_(pa.float64())),
        (ION_MODE, pa.string()),
        (INSTRUMENT, pa.string()),
        (INSTRUMENT_KIND, pa.string()),
        (COLLISION_ENERGIES, pa.list_(pa.float64())),
        (ENERGY_UNIT, pa.string()),
        (SPECTRUM_KIND, pa.string()),
        (ACCESSION, pa.string()),
        (LIBRARY, pa.string()),
        (LICENCE, pa.string()),
        (CONTRIBUTOR, pa.string()),
        (EXACT_MASS, pa.float64()),
        (TRAINING_ROW, pa.int64()),
        (TRAINING_SOURCE, pa.string()),
        (BEST_COSINE, pa.float64()),
        (HELD_OUT_AS, pa.string()),
    ]
)
# The files each library is written to, under the data directory, in the order they are built.
PUBLIC_REFERENCE_FILES = {
    "enveda-zenodo": Path("external") / "enveda_zenodo_references.parquet",
    "msnlib": Path("external") / "msnlib_references.parquet",
    "gnps": Path("external") / "gnps_references.parquet",
    "mona": Path("external") / "mona_references.parquet",

    "gnps-imports": Path("external") / "gnps_imports_references.parquet",
    # MS-DIAL's experimental MSP files, without BMDMS-NP.
    "msdial": Path("external") / "msdial_references.parquet",

    # The reference-hit stage reads it; no profile's block `public_sources` names it.
    "gnps-synthesis": Path("external") / "gnps_synthesis_references.parquet",
    "foodb": Path("external") / "foodb_references.parquet",
    "phenolicsdb": Path("external") / "phenolicsdb_references.parquet",
}
EARLIER_REFERENCE_FILES = (
    Path("external") / "massbank_references.parquet",
    Path("external") / "massspecgym_references.parquet",
)
HELD_OUT_FILE = Path("audits") / "public-sources" / "held_out_structures.parquet"
HELD_OUT_REASON = "reason"
# A library's spectra compared with the training file at a time (`partitioned_matches`).
PARTITION_ROWS = 200_000
# MSnLib's "pseudo MS2": a whole MSn tree merged into one spectrum, which no test spectrum resembles.
PSEUDO_MS2 = "ALL_MSN_TO_PSEUDO_MS2"
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


# A licence that allows our use, by the host's rule (the pinned topic "Clarification regarding permitted external data
# sources": "solutions can use external data that is open sourced with noncommercial provisions"): CC0, public domain
# or CC BY, with or without a non-commercial or share-alike term. A no-derivatives term (ND) stays out: a built
# reference file and a trained network are adaptations. A record that states no licence is open only when its
# source's own page states one for the whole collection (`MONA_LICENCE`, `GNPS_IMPORT_LICENCES`), which its reader
# then writes into the record, so that every row's ground is on record.
_NO_DERIVATIVES = re.compile(r"(?<![a-z])nd(?![a-z])")
_OPEN_TERMS = re.compile(r"cc0|cc[ -]?by|public domain")
# A library named after NIST: the host forbids NIST's data and what is derived from it (the pinned topic

# spectra labelled by a match to NIST's licensed library: 20 of the GNPS references we built.
_NIST_NAMED = re.compile(r"(?<![a-z])nist")

_UNVERIFIED_PROPRIETARY = re.compile(r"\bmetlin\b|\bmzcloud\b|\bwiley registry\b", re.I)


def open_licence(licence: object) -> bool:
    """Whether a spectrum's stated licence allows its use as a reference and in training: "CC BY 4.0", "CC-BY",
    "CC0 (GNPS default)", "License CC-BY-NC-SA 4.0 International" and "CC BY-SA 4.0" do; "CC BY-NC-ND 4.0",
    "imported: the source's own" and a missing licence (None, or pandas' NaN) do not."""
    text = licence.casefold() if isinstance(licence, str) else ""
    return bool(_OPEN_TERMS.search(text)) and not _NO_DERIVATIVES.search(text.replace("cc-by", "cc by"))


def permitted_library(library: object) -> bool:
    """Whether a spectrum's library is one a run may read whatever its licence: not one named after NIST.
    "gnps:GNPS-NIST14-MATCHES" is not; "gnps:GNPS-LIBRARY", "msnlib:20241003_nihnp" and a missing name are."""
    return not (isinstance(library, str) and _NIST_NAMED.search(library.casefold()))


def restricted_provenance(*values: str) -> bool:
    return any(not permitted_library(value) or _UNVERIFIED_PROPRIETARY.search(value) for value in values if value)


def explicit_ion(raw: str, sign: str, mode: str) -> str | None:
    """The deposited ion and recorded polarity must agree, with no polarity-only fallback."""
    if not raw or not mode.startswith(("pos", "neg")):
        return None
    if sign in {"+", "-"} and raw.startswith("M"):
        raw = f"[{raw}]{sign}"
    if not raw.endswith(("+", "-")) or (sign and not raw.endswith(sign)):
        return None
    adduct = canonical_adduct(raw, mode)
    if adduct is None or (TEST_ADDUCTS[adduct].charge > 0) != mode.startswith("pos"):
        return None
    return adduct


def readable_spectrum_mask(path: Path) -> np.ndarray:
    """For each spectrum of a public library's built file, whether a run may read it: its licence is open
    (`open_licence`) and its library is not named after NIST (`permitted_library`). A file without the library's
    column is judged by the licence alone."""
    columns = [LICENCE, LIBRARY] if LIBRARY in pq.read_schema(path).names else [LICENCE]
    table = pq.read_table(path, columns=columns)
    licences = table.column(LICENCE).to_pylist()
    libraries = table.column(LIBRARY).to_pylist() if LIBRARY in columns else [None] * len(licences)
    readable = [
        open_licence(licence) and permitted_library(library)
        for licence, library in zip(licences, libraries, strict=True)
    ]
    return np.array(readable, dtype=bool)


def licensed_supplement_rows(data_dir: Path, supplements: Iterable[Path]) -> np.ndarray | None:
    """The positions, among `supplements` taken together (data-relative files, as `PredictionReferenceRepository`
    numbers them), of the spectra a run may read: every row of a file that is not a public library's (MassBank's,
    MassSpecGym's), and a public library's rows under an open licence whose library is not named after NIST. None when
    every row is kept."""
    public = set(PUBLIC_REFERENCE_FILES.values())
    masks = []
    for supplement in supplements:
        path = data_dir / supplement
        if Path(supplement) in public:
            masks.append(readable_spectrum_mask(path))
        else:
            masks.append(np.ones(pq.ParquetFile(path).metadata.num_rows, dtype=bool))
    kept = np.concatenate(masks) if masks else np.zeros(0, dtype=bool)
    return None if kept.all() else np.flatnonzero(kept)


def supplement_names(values: Iterable[str]) -> tuple[str, ...]:
    """The public libraries a training is asked to add (`--supplement`, repeated or comma-separated), each once, in
    the order given. Example: ["enveda-zenodo,gnps", "mona"] gives ("enveda-zenodo", "gnps", "mona"). An unknown name
    raises ValueError."""
    names = tuple(dict.fromkeys(name.strip() for value in values for name in value.split(",") if name.strip()))
    unknown = [name for name in names if name not in PUBLIC_REFERENCE_FILES]
    if unknown:
        raise ValueError(f"unknown supplement {unknown[0]!r}; known: {', '.join(PUBLIC_REFERENCE_FILES)}")
    return names


def supplement_path(data_dir: Path, name: str) -> Path:
    """Where the public library `name` is built under `data_dir`; FileNotFoundError, naming the command that builds
    it, when it is not there."""
    path = data_dir / PUBLIC_REFERENCE_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"no supplement at {path}: `build_public_sources references {name}`")
    return path


def trainable_supplement_rows(
    path: Path,
    everything: bool,
    training_signatures: np.ndarray | None = None,
    allowed_keys: Collection[str] | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    if is_prediction_reference_export(path):
        raise ValueError(f"{path} is for prediction; training needs its original reference file")
    readable = readable_spectrum_mask(path)
    held = pq.read_table(path, columns=[HELD_OUT_AS]).column(HELD_OUT_AS).is_valid().to_numpy(zero_copy_only=False)
    kept = readable if everything else readable & ~held
    left_out = {
        "left_out_held": 0 if everything else int((held & readable).sum()),
        "left_out_licence": int((~readable).sum()),
    }
    if allowed_keys is not None:
        allowed = {str(key) for key in allowed_keys}
        keys = pq.read_table(path, columns=[STRUCTURE_KEY]).column(STRUCTURE_KEY).to_pylist()
        known = np.array([key is not None and str(key) in allowed for key in keys], dtype=bool)
        left_out["left_out_unknown"] = int((kept & ~known).sum())
        kept = kept & known
    if training_signatures is not None:
        copies = training_copies(path, training_signatures)
        left_out["left_out_training_copies"] = int((copies & kept).sum())
        kept = kept & ~copies
    return np.flatnonzero(kept), left_out


_DEFAULT_HELD_PANEL_CELLS = (
    "o-new-held",
    "s-timstof-held.database",
    "s-timstof-held.pubchem",
    "s-timstof-held.nowhere",
)


def known_supplement_exclusions(
    data_dir: Path,
    training_structures: pd.DataFrame,
    *,
    everything: bool,
    library_rows: np.ndarray | None = None,
    tuning_table: pd.DataFrame | None = None,
    candidate_keys: Collection[str] | None = None,
    connectivity_keyer: ConnectivityKeyer | None = None,
    training_table: pd.DataFrame | None = None,
    panel_cells: Collection[str] | None = None,
    exclude_panel: bool = True,
    exclude_fresh_250: bool = True,
) -> tuple[set[str], pd.DataFrame, dict[str, int]]:
    """Allowed `inchikey14` keys, excluded `(inchikey14, smiles)` table, and counts for `--supplement-known-only`."""
    raw_keys = (
        training_structures[STRUCTURE_KEY].to_numpy()[library_rows]
        if (library_rows is not None and not everything)
        else training_structures[STRUCTURE_KEY].to_numpy()
    )
    base_keys = {str(key) for key in raw_keys}
    if candidate_keys is not None:
        base_keys &= {str(key) for key in candidate_keys}
    counts: dict[str, int] = {
        "candidate_known_keys": len(base_keys),
        "excluded_tuning_twins": 0,
        "excluded_panel_twins": 0,
        "excluded_fresh_250_twins": 0,
    }
    empty_excluded = pd.DataFrame({STRUCTURE_KEY: pd.Series(dtype=str), SMILES: pd.Series(dtype=str)})
    if everything:
        counts["allowed_known_keys"] = len(base_keys)
        return base_keys, empty_excluded, counts

    keyer = connectivity_keyer or ConnectivityKeyer()
    table = training_table if training_table is not None else training_structures.drop_duplicates(STRUCTURE_KEY)
    library_table = table[table[STRUCTURE_KEY].astype(str).isin(base_keys)].drop_duplicates(STRUCTURE_KEY)
    if EXACT_MASS not in library_table.columns and len(library_table):
        from src.candidates.structure_table import structure_table

        library_table = structure_table(library_table)

    excluded_parts: list[pd.DataFrame] = []
    excluded: set[str] = set()

    def _exclude(reason: str, frame: pd.DataFrame) -> None:
        if frame.empty:
            return
        dedup = frame[[STRUCTURE_KEY, SMILES]].dropna().astype(str).drop_duplicates(STRUCTURE_KEY)
        if dedup.empty:
            return
        excluded_parts.append(dedup)
        hits = set(dedup[STRUCTURE_KEY])
        if len(library_table):
            hits |= held_out_keys(keyer, library_table, dedup)
        counts[reason] = len(hits & base_keys)
        excluded.update(hits)

    if tuning_table is not None and len(tuning_table):
        _exclude("excluded_tuning_twins", tuning_table)

    if exclude_panel:
        roster_path = data_dir / "validation" / PANEL_NAME / "roster.parquet"
        if roster_path.exists():
            cols = (
                ["cell", "answer_inchikey14", "answer_smiles"]
                if panel_cells is not None
                else ["answer_inchikey14", "answer_smiles"]
            )
            roster = pd.read_parquet(roster_path, columns=cols)
            if panel_cells is not None:
                roster = roster[roster["cell"].isin(panel_cells)]
            if len(roster):
                panel_df = roster[["answer_inchikey14", "answer_smiles"]].rename(
                    columns={"answer_inchikey14": STRUCTURE_KEY, "answer_smiles": SMILES}
                )
                counts["panel_roster_structures"] = int(panel_df[STRUCTURE_KEY].nunique())
                _exclude("excluded_panel_twins", panel_df)

    if exclude_fresh_250:
        runs_dir = data_dir / "validation" / "runs"
        fit_paths = sorted(runs_dir.glob("*/s-timstof-fit.*/kept_molecules.parquet")) if runs_dir.exists() else []
        if fit_paths:
            fit_df = pd.concat(
                [pq.read_table(path, columns=["true_structure_key", "true_smiles"]).to_pandas() for path in fit_paths],
                ignore_index=True,
            ).rename(columns={"true_structure_key": STRUCTURE_KEY, "true_smiles": SMILES})
            counts["fresh_250_fit_structures"] = int(fit_df[STRUCTURE_KEY].nunique())
            _exclude("excluded_fresh_250_twins", fit_df)

    excluded_table = (
        pd.concat(excluded_parts, ignore_index=True).drop_duplicates(STRUCTURE_KEY)
        if excluded_parts
        else empty_excluded
    )
    allowed = base_keys - excluded
    counts["allowed_known_keys"] = len(allowed)
    return allowed, excluded_table, counts


def known_supplement_keys(
    data_dir: Path,
    training_structures: pd.DataFrame,
    *,
    everything: bool,
    library_rows: np.ndarray | None = None,
    tuning_table: pd.DataFrame | None = None,
    connectivity_keyer: ConnectivityKeyer | None = None,
    training_table: pd.DataFrame | None = None,
    candidate_keys: Collection[str] | None = None,
) -> set[str]:
    """The `inchikey14` keys a `--supplement-known-only` run permits from a supplement file."""
    if not everything and library_rows is None:
        raise ValueError("library_rows is required when everything=False")
    allowed, _, _ = known_supplement_exclusions(
        data_dir,
        training_structures,
        everything=everything,
        library_rows=library_rows,
        tuning_table=tuning_table,
        candidate_keys=candidate_keys,
        connectivity_keyer=connectivity_keyer,
        training_table=training_table,
        panel_cells=_DEFAULT_HELD_PANEL_CELLS,
        exclude_fresh_250=False,
    )
    return allowed


def assert_zero_supplement_overlap(
    added_keys: Collection[str],
    allowed_base_keys: Collection[str],
    excluded_table: pd.DataFrame,
    smiles_by_key: Mapping[str, str],
    connectivity_keyer: ConnectivityKeyer | None = None,
) -> None:
    """Enforce at runtime that `--supplement-known-only` adds zero unseen structures and zero InChIKey-14 or
    tautomer-canonical `ConnectivityKeyer` overlap with `excluded_table`."""
    added = {str(key) for key in added_keys}
    base = {str(key) for key in allowed_base_keys}
    unseen = added - base
    if unseen:
        raise ValueError(
            f"--supplement-known-only attempted to add {len(unseen)} unseen structures: {sorted(unseen)[:5]}"
        )
    if excluded_table.empty or not added:
        return
    excluded_iks = set(excluded_table[STRUCTURE_KEY].astype(str))
    ik_overlap = added & excluded_iks
    if ik_overlap:
        raise ValueError(
            f"--supplement-known-only leaked {len(ik_overlap)} excluded InChIKey-14s: {sorted(ik_overlap)[:5]}"
        )
    keyer = connectivity_keyer or ConnectivityKeyer()
    excluded_cks = {
        key for smiles in excluded_table[SMILES].dropna().astype(str).unique() if (key := keyer.key(smiles)) is not None
    }
    added_cks = {
        key for ik in added if (smiles := smiles_by_key.get(ik)) is not None and (key := keyer.key(smiles)) is not None
    }
    ck_overlap = added_cks & excluded_cks
    if ck_overlap:
        raise ValueError(
            f"--supplement-known-only leaked {len(ck_overlap)} excluded connectivity keys (tautomers): "
            f"{sorted(ck_overlap)[:5]}"
        )


def training_copies(path: Path, training_signatures: np.ndarray) -> np.ndarray:
    """A mask of a library's rows whose exact peak list (`peak_list_signature`) is a training file's spectrum."""
    signatures = peak_list_signatures(
        CompetitionDataRepository(path.parent, training_file=path).iter_training_peak_batches()
    )
    known = np.asarray(training_signatures, dtype=np.int64)
    return (signatures != 0) & np.isin(signatures, known[known != 0])


def energies_of(raw: object) -> list[float]:
    """The collision energies a library's field holds, as absolute values: "20,40,60" and "[20.0, 45.0]" give
    [20, 40, 60] and [20, 45]; "-40" gives [40]; a missing field gives []."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    return [abs(float(value)) for value in _NUMBER.findall(str(raw))]


def _peaks(pairs: Iterable) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray([(float(mz), float(intensity)) for mz, intensity in pairs], dtype=np.float64).reshape(-1, 2)
    keep = np.isfinite(array).all(axis=1) & (array[:, 1] > 0) & (array[:, 0] > 0)
    array = array[keep]
    array = array[np.argsort(array[:, 0], kind="stable")]
    return array[:, 0], array[:, 1] / array[:, 1].max() if len(array) else array[:, 1]


def _record(**values) -> dict:
    return {column: values.get(column) for column in RECORD_COLUMNS}


def msnlib_records(paths: Iterable[Path]) -> Iterator[dict]:
    """MSnLib's MS2 records (Brungs et al. 2025, Zenodo), one MGF file at a time; the library is the file's
    collection (`20250828_targetmol_hts_np`)."""
    for path in sorted(paths):
        library = re.sub(r"_(pos|neg)_ms2$", "", path.stem)
        for fields, pairs in mgf_records(path):
            if fields.get("MSLEVEL", "2") != "2":
                continue
            mzs, intensities = _peaks(pairs)
            yield _record(
                **{
                    ACCESSION: fields.get("USI") or f"{path.stem}:{fields.get('SPECTRUMID')}",
                    LIBRARY: f"msnlib:{library}",
                    SMILES: fields.get("SMILES"),
                    RAW_ADDUCT: fields.get("ADDUCT"),
                    ION_MODE: fields.get("IONMODE", "").casefold(),
                    PRECURSOR_MZ: float(fields["PEPMASS"].split()[0]) if fields.get("PEPMASS") else np.nan,
                    INSTRUMENT: fields.get("SOURCE_INSTRUMENT") or fields.get("INSTRUMENT_TYPE"),
                    INSTRUMENT_KIND: instrument_kind(fields.get("SOURCE_INSTRUMENT"), fields.get("INSTRUMENT_TYPE")),
                    COLLISION_ENERGIES: energies_of(fields.get("COLLISION_ENERGY")),
                    # Orbitrap HCD energies are normalized collision energies.
                    ENERGY_UNIT: "NCE",
                    LICENCE: "CC BY 4.0",
                    CONTRIBUTOR: "; ".join(filter(None, (fields.get("PI"), fields.get("DATACOLLECTOR")))),
                    SPECTRUM_KIND: fields.get("SPECTYPE"),
                    MZS: mzs,
                    INTENSITIES: intensities,
                }
            )


def enveda_records(path: Path, batch_rows: int = 50_000) -> Iterator[dict]:
    """The organizer's Enveda-180 release (Zenodo record 21346580, the filtered parquet), every spectrum."""
    columns = ["title", "pepmass", "adduct", "ionmode", "instrument", "collision_energies", "smiles", "mzs"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=[*columns, "intensities"]):
        table = batch.to_pydict()
        for position in range(batch.num_rows):
            energies = energies_of(table["collision_energies"][position])
            peak_mzs, peak_intensities = table["mzs"][position] or [], table["intensities"][position] or []
            mzs, intensities = _peaks(zip(peak_mzs, peak_intensities, strict=False))
            yield _record(
                **{
                    ACCESSION: table["title"][position],
                    LIBRARY: "enveda-180-zenodo-v3",
                    SMILES: table["smiles"][position],
                    RAW_ADDUCT: table["adduct"][position],
                    ION_MODE: (table["ionmode"][position] or "").casefold(),
                    PRECURSOR_MZ: float(table["pepmass"][position]),
                    INSTRUMENT: table["instrument"][position],
                    INSTRUMENT_KIND: instrument_kind(table["instrument"][position]),
                    COLLISION_ENERGIES: energies,
                    ENERGY_UNIT: "eV",
                    LICENCE: "CC BY 4.0",
                    CONTRIBUTOR: "Enveda Biosciences (Krettler et al.)",
                    SPECTRUM_KIND: "merged energies" if len(energies) > 1 else "single energy",
                    MZS: mzs,
                    INTENSITIES: intensities,
                }
            )


def _metadata_value(metadata: list[dict], *names: str) -> str | None:
    wanted = {name.casefold() for name in names}
    for item in metadata:
        if str(item.get("name", "")).casefold() in wanted and item.get("value") not in (None, ""):
            return str(item["value"])
    return None


# MoNA's licence page (https://mona.fiehnlab.ucdavis.edu/documentation/license, "Content"): "The content of the MoNA
# database is licensed under CC BY 4.0 by default. [...] Once your data are submitted our default license will apply."
MONA_LICENCE = "CC BY 4.0 (MoNA's default for its content, mona.fiehnlab.ucdavis.edu/documentation/license)"


def mona_records(zip_path: Path, skip_libraries: Iterable[str]) -> Iterator[dict]:
    """MoNA's LC-MS/MS export (a zipped JSON array), without its in-silico spectra and without the libraries in
    `skip_libraries` (matched against a record's tags and library name, case-insensitive), which have builds of
    their own. A record's licence is MoNA's per-record field when it has one, MoNA's default (`MONA_LICENCE`) when
    it has none."""
    skipped = {name.casefold() for name in skip_libraries}
    with zipfile.ZipFile(zip_path) as archive:
        (member,) = [name for name in archive.namelist() if name.endswith(".json")]
        with archive.open(member) as raw:
            for item in json_array_items(io.TextIOWrapper(raw, encoding="utf-8")):
                tags = {str(tag.get("text", "")).casefold() for tag in item.get("tags") or []}
                library = item.get("library") or {}
                library_name = str(library.get("library") or "")
                if "in-silico" in tags or tags & skipped or library_name.casefold() in skipped:
                    continue
                metadata = item.get("metaData") or []
                if (_metadata_value(metadata, "ms level") or "MS2").upper() not in {"MS2", "2"}:
                    continue
                compound = (item.get("compound") or [{}])[0]
                smiles = _metadata_value(compound.get("metaData") or [], "SMILES")
                pairs = [peak.split(":") for peak in str(item.get("spectrum") or "").split()]
                mzs, intensities = _peaks(pair for pair in pairs if len(pair) == 2)
                precursor = _metadata_value(metadata, "precursor m/z")
                try:
                    precursor_mz = float(precursor.split()[0]) if precursor else np.nan
                except ValueError:
                    precursor_mz = np.nan
                instrument = _metadata_value(metadata, "instrument")
                instrument_type = _metadata_value(metadata, "instrument type")
                energy = _metadata_value(metadata, "collision energy")
                submitter = item.get("submitter") or {}
                yield _record(
                    **{
                        ACCESSION: item.get("id"),
                        LIBRARY: f"mona:{library_name or next(iter(sorted(tags)), '')}",
                        SMILES: smiles,
                        RAW_ADDUCT: _metadata_value(metadata, "precursor type"),
                        ION_MODE: (_metadata_value(metadata, "ionization mode") or "").casefold(),
                        PRECURSOR_MZ: precursor_mz,
                        INSTRUMENT: " / ".join(filter(None, (instrument, instrument_type))),
                        INSTRUMENT_KIND: instrument_kind(instrument_type, instrument),
                        COLLISION_ENERGIES: energies_of(energy),
                        ENERGY_UNIT: _energy_unit(energy),
                        LICENCE: _metadata_value(metadata, "license", "licence") or item.get("license") or MONA_LICENCE,
                        CONTRIBUTOR: _metadata_value(metadata, "author", "authors")
                        or " ".join(filter(None, (submitter.get("firstName"), submitter.get("lastName"))))
                        or submitter.get("institution"),
                        SPECTRUM_KIND: _metadata_value(metadata, "spectrum type") or "MS2",
                        MZS: mzs,
                        INTENSITIES: intensities,
                    }
                )


def _energy_unit(raw: str | None) -> str:
    text = (raw or "").casefold()
    if not text:
        return "missing"
    if "nce" in text or "%" in text or "normalized" in text:
        return "NCE"
    if "ev" in text or "v" in text:
        return "eV"
    return "unknown"


# GNPS2's libraries of type IMPORT (`gnpslibrary.json`): copies of other libraries, under their own licences.
GNPS_IMPORTS = frozenset(
    {
        "BMDMS-NP",
        "MASSBANK",
        "MASSBANKEU",
        "MONA",
        "RESPECT",
        "HMDB",
        "CASMI",
        "SUMNER",
        "BIRMINGHAM-UHPLC-MS-POS",
        "BIRMINGHAM-UHPLC-MS-NEG",
    }
)


UNKNOWN_IMPORT_LICENCE = "imported: the source's own"
# The licence each imported library's own source states for the whole collection (spec 0021, section 10; the pages
# and their words are in docs/competition.md, "Rules"). An import not named here keeps `UNKNOWN_IMPORT_LICENCE` and is
# not read.
GNPS_IMPORT_LICENCES: dict[str, str] = {
    # ReSpect's licence page (spectra.psc.riken.jp/menta.cgi/respect/licence/licence, archived; the site closed in
    # 2024): "This work is licensed under a Creative Commons Attribution - Noncommercial 2.1 Japan License"; MassBank's
    # ReSpect records state "LICENSE: CC BY-NC".
    "RESPECT": "CC BY-NC 2.1 JP (ReSpect's licence page)",
    # HMDB's about page (hmdb.ca/about, archived): "All data and metadata in the HMDB are released under the Creative
    # Commons (CC) Attribution-NonCommercial (NC) 4.0 International Licensing condition."
    "HMDB": "CC BY-NC 4.0 (HMDB's about page)",
    # CASMI 2016's spectra: casmi-contest.org states no licence; MassBank's CASMI_2016 records state "LICENSE: CC BY".
    "CASMI": "CC BY (CASMI 2016 as MassBank's CASMI_2016 records state)",
    # MassBank's records each state CC0, CC BY, CC BY-SA, CC BY-NC or CC BY-NC-SA; GNPS's copy drops the field.
    "MASSBANK": "CC BY family, per record (MassBank's own records)",
    "MASSBANKEU": "CC BY family, per record (MassBank's own records)",
    "MONA": MONA_LICENCE,
    # Out: BMDMS-NP (its source states no data licence and gives the data only on request), SUMNER and the two
    # BIRMINGHAM libraries (no licence stated at any source found).
}
_ELECTRONVOLTS = re.compile(r"(\d+(?:\.\d+)?)\s*ev(?![a-z])")


def gnps_licence(library: str) -> str:
    """The licence a GNPS2 record of `library` is read under: CC0 for a library contributed to GNPS (its default),
    the source's own for an import whose source states one (`GNPS_IMPORT_LICENCES`), else `UNKNOWN_IMPORT_LICENCE`."""
    if library.upper() not in GNPS_IMPORTS:
        return "CC0 (GNPS default)"
    return GNPS_IMPORT_LICENCES.get(library.upper(), UNKNOWN_IMPORT_LICENCE)


def _gnps_energies(item: dict) -> list[float]:
    """A GNPS2 record's collision energy where an imported library wrote it into the instrument ("Quattro_QQQ:10eV",
    HMDB) or the compound's name ("Dexamethasone - 40.0 eV", Birmingham); [] when neither names one."""
    for text in (item.get("Instrument"), item.get("Compound_Name")):
        found = _ELECTRONVOLTS.search(str(text or "").casefold())
        if found:
            return [float(found.group(1))]
    return []


def gnps_records(
    json_path: Path, skip_libraries: Iterable[str], only_libraries: Iterable[str] | None = None
) -> Iterator[dict]:
    """GNPS2's `ALL_GNPS_NO_PROPOGATED` export (a JSON array), without the libraries in `skip_libraries` (by their
    GNPS name, `library_membership`), which other builds hold, and, when `only_libraries` is given, with those alone.
    A record's licence is `gnps_licence`'s."""
    skipped = {name.casefold() for name in skip_libraries}
    only = None if only_libraries is None else {name.casefold() for name in only_libraries}
    with json_path.open(encoding="utf-8") as stream:
        for item in json_array_items(stream):
            library = str(item.get("library_membership") or "")
            if library.casefold() in skipped or (only is not None and library.casefold() not in only):
                continue
            if str(item.get("ms_level") or item.get("MS_Level") or "2") not in {"2", "MS2"}:
                continue
            peaks = item.get("peaks_json")
            if isinstance(peaks, str):
                peaks = json.loads(peaks)
            mzs, intensities = _peaks(pair for pair in peaks or [] if isinstance(pair, list) and len(pair) == 2)
            try:
                precursor_mz = float(item.get("Precursor_MZ") or "nan")
            except ValueError:
                precursor_mz = np.nan
            energies = _gnps_energies(item)
            yield _record(
                **{
                    ACCESSION: item.get("spectrum_id"),
                    LIBRARY: f"gnps:{library}",
                    SMILES: item.get("Smiles") if item.get("Smiles") not in ("N/A", " ", "") else None,
                    RAW_ADDUCT: item.get("Adduct"),
                    ION_MODE: str(item.get("Ion_Mode") or "").casefold(),
                    PRECURSOR_MZ: precursor_mz,
                    INSTRUMENT: item.get("Instrument"),
                    INSTRUMENT_KIND: instrument_kind(item.get("Instrument"), item.get("Ion_Source")),
                    COLLISION_ENERGIES: energies,
                    ENERGY_UNIT: "eV" if energies else "missing",
                    LICENCE: gnps_licence(library),
                    CONTRIBUTOR: "; ".join(filter(None, (item.get("PI"), item.get("Data_Collector")))),
                    SPECTRUM_KIND: f"library class {item.get('Library_Class')}",
                    MZS: mzs,
                    INTENSITIES: intensities,
                }
            )


# GNPS's `MULTIPLEX-SYNTHESIS-LIBRARY` (Patan, Xing, ..., Dorrestein, bioRxiv 2025, doi:10.1101/2025.11.18.689170):
# spectra of the products of pooled reactions. A product's structure was enumerated by computer and given to every
# scan whose precursor fits its mass, so a record is "one of the isomers this scan may be", not a measured standard.
# GNPS lists it as a propagated library, which `gnps` (the export without propagated libraries) does not hold.
GNPS_SYNTHESIS_SOURCE = "gnps-synthesis"
# What a record's `spectrum_kind` says: its structure is one of the names its library gives the scan.
PUTATIVE_KIND = "putative"


def gnps_synthesis_records(paths: Iterable[Path]) -> Iterator[dict]:
    neutral_former = NeutralFormer()
    for path in sorted(paths, key=lambda path: ("FILTERED" not in path.name, path.name)):
        for fields, pairs in mgf_records(path):
            if fields.get("MSLEVEL", "2") != "2":
                continue
            mzs, intensities = _peaks(pairs)
            name = fields.get("NAME") or ""
            smiles = fields.get("SMILES")
            library = fields.get("ORGANISM") or path.stem
            try:
                precursor_mz = float(fields["PEPMASS"].split()[0]) if fields.get("PEPMASS") else np.nan
            except ValueError:
                precursor_mz = np.nan
            yield _record(
                **{
                    ACCESSION: fields.get("SPECTRUMID") or fields.get("USI"),
                    LIBRARY: f"{GNPS_SYNTHESIS_SOURCE}:{library}",
                    SMILES: neutral_former.neutral_smiles(smiles) if smiles and smiles != "N/A" else None,
                    RAW_ADDUCT: name.rsplit(" ", 1)[-1] if name else None,
                    ION_MODE: (fields.get("IONMODE") or "").casefold(),
                    PRECURSOR_MZ: precursor_mz,
                    INSTRUMENT: fields.get("SOURCE_INSTRUMENT"),
                    INSTRUMENT_KIND: instrument_kind(fields.get("SOURCE_INSTRUMENT")),
                    COLLISION_ENERGIES: [],
                    ENERGY_UNIT: "missing",
                    LICENCE: gnps_licence(library),
                    CONTRIBUTOR: "; ".join(filter(None, (fields.get("PI"), fields.get("DATACOLLECTOR")))),
                    SPECTRUM_KIND: PUTATIVE_KIND,
                    MZS: mzs,
                    INTENSITIES: intensities,
                }
            )


# MS-DIAL's MSP kit (Zenodo record 13261737, cc-by-4.0; systemsomicslab.github.io/compms/license/main.html: "All
# files including MSP format files are licensed by CC-BY."): a compilation. A component whose own source states a
# licence keeps it; BMDMS-NP, whose source states none and gives its data only on request, is skipped.
MSDIAL_LICENCE = "CC BY 4.0 (MS-DIAL's MSP kit, Zenodo 13261737)"
MSDIAL_SKIPPED = ("BMDMS-NP",)
_MSDIAL_COMPONENT_LICENCES = {
    "massbank": "CC BY family, per record (MassBank's own records)",
    "riken ms^n spectral database for phytochemicals": GNPS_IMPORT_LICENCES["RESPECT"],
    "global natural product social molecular networking library": "CC0 (GNPS default)",
    "vaniya/fiehn natural products library": MONA_LICENCE,
    "fiehn lab hilic library": MONA_LICENCE,
    # MoNA's MetaboBASE records state "License CC-BY-NC-SA 4.0 International".
    "bruker sumner metabobase": "CC BY-NC-SA 4.0 (MetaboBASE, as its MoNA records state)",
}
_ORIGIN = re.compile(r"origin=([^;]+)")
_IDENTIFIER = re.compile(r"(?:DB#|spec_id)=([^;]+)")


def msdial_origin(comment: str | None) -> str:
    """The component library an MS-DIAL record came from, by its comment: "DB#=PS012; origin=RIKEN MS^n Spectral
    Database for Phytochemicals" gives that origin, "registered in RIKEN PlaSMA" gives "RIKEN PlaSMA", a MetaboLights
    study the study, and anything else "unnamed"."""
    text = comment or ""
    found = _ORIGIN.search(text)
    if found:
        return found.group(1).strip()
    if "plasma" in text.casefold():
        return "RIKEN PlaSMA"
    study = re.search(r"MTBLS\d+", text)
    return f"MetaboLights {study.group(0)}" if study else "unnamed"


def msdial_licence(origin: str) -> str:
    """The licence an MS-DIAL record of `origin` is read under: its component's own where its source states one
    (MassBank's, ReSpect's, GNPS's, MoNA's), else MS-DIAL's CC BY for its files."""
    lowered = origin.casefold()
    for name, licence in _MSDIAL_COMPONENT_LICENCES.items():
        if lowered.startswith(name):
            return licence
    return MSDIAL_LICENCE


def msdial_records(paths: Iterable[Path], skip_origins: Iterable[str] = MSDIAL_SKIPPED) -> Iterator[dict]:
    """MS-DIAL's experimental MSP files, one record at a time, without the components in `skip_origins`; the library
    is the record's component (`msdial:<origin>`)."""
    skipped = {name.casefold() for name in skip_origins}
    for path in sorted(paths):
        for number, (fields, pairs) in enumerate(msp_records(path)):
            origin = msdial_origin(fields.get("COMMENT"))
            if origin.casefold() in skipped:
                continue
            identifier = _IDENTIFIER.search(fields.get("COMMENT") or "")
            mzs, intensities = _peaks(pairs)
            try:
                precursor_mz = float(fields.get("PRECURSORMZ") or "nan")
            except ValueError:
                precursor_mz = np.nan
            instrument = fields.get("INSTRUMENT") or fields.get("INSTRUMENTTYPE")
            energy = fields.get("COLLISIONENERGY")
            yield _record(
                **{
                    ACCESSION: f"{origin}:{identifier.group(1)}" if identifier else f"{path.stem}:{number}",
                    LIBRARY: f"msdial:{origin}",
                    SMILES: fields.get("SMILES") or None,
                    RAW_ADDUCT: fields.get("PRECURSORTYPE"),
                    ION_MODE: (fields.get("IONMODE") or "").casefold(),
                    PRECURSOR_MZ: precursor_mz,
                    INSTRUMENT: " / ".join(filter(None, (fields.get("INSTRUMENT"), fields.get("INSTRUMENTTYPE")))),
                    INSTRUMENT_KIND: instrument_kind(fields.get("INSTRUMENTTYPE"), instrument),
                    COLLISION_ENERGIES: energies_of(energy),
                    ENERGY_UNIT: _energy_unit(energy),
                    LICENCE: msdial_licence(origin),
                    CONTRIBUTOR: origin,
                    SPECTRUM_KIND: "MS2",
                    MZS: mzs,
                    INTENSITIES: intensities,
                }
            )


PHENOLICSDB_REVISION = "381693c8435a851710953f6b818f6008e2227377"
PHENOLICSDB_URL = f"https://github.com/CooperstoneLab/PhenolicsDB/tree/{PHENOLICSDB_REVISION}"
PHENOLICSDB_LICENCE = "CC BY 4.0"
PHENOLICSDB_CITATION = "Cristian Quiroz-Moreno and Jessica Cooperstone, PhenolicsDB"
PHENOLICSDB_FILES = {
    "LICENSE.md": "2a82ac9bbc3e3ee066908381e8d373896db5a6025d083fbd59692fe9ccfb9111",
    "PhenolicsDB_neg.msp": "3f6c414f23afff04936149e2a3e9b15d61c70eaed2dc5a1b8ecd86474d0b30ee",
    "PhenolicsDB_pos.msp": "eee4e94ac2a7b2208694ba917502d4aabca8f02e2570e2f397ee5fcf014de33a",
}


def phenolicsdb_files(data_dir: Path) -> tuple[Path, ...]:
    folder = data_dir / "external" / "phenolicsdb" / PHENOLICSDB_REVISION
    for name, digest in PHENOLICSDB_FILES.items():
        path = folder / name
        if file_sha256(path) != digest:
            raise ValueError(f"{path}: PhenolicsDB record changed from the pinned CC BY release")
    return tuple(folder / name for name in PHENOLICSDB_FILES if name.endswith(".msp"))


def _phenolics_structure(smiles: str, inchikey: str) -> str | None:
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        computed = Chem.MolToInchiKey(molecule) if molecule is not None else ""
    claimed = inchikey.split("-", 1)[0].upper()
    return claimed if len(claimed) == 14 and computed.startswith(claimed + "-") else None


def _precursor(raw: str) -> float | None:
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if np.isfinite(value) and value > 0 else None


def phenolicsdb_intake(paths: Iterable[Path]) -> tuple[list[tuple[str, str]], list[dict], dict]:
    """Read pinned authentic standards, checking declared labels and the observed-ion metadata."""
    counts: Counter[str] = Counter()
    structure_ids = []
    measurements = []
    labels_at_peaks = defaultdict(set)
    origin_fields = ("SOURCE", "ORIGIN", "LIBRARY", "ACCESSION", "COMMENT", "REFERENCE", "CONTRIBUTOR")
    for path in sorted(paths):
        file_mode = "negative" if path.stem.endswith("_neg") else "positive"
        for number, (fields, pairs) in enumerate(msp_records(path), 1):
            counts["records_read"] += 1
            licence = fields.get("LICENSE") or fields.get("LICENCE") or PHENOLICSDB_LICENCE
            if restricted_provenance(*(fields.get(name, "") for name in origin_fields)) or not open_licence(licence):
                counts["restricted_provenance_or_licence"] += 1
                continue
            accession = f"{path.stem}:{number}"
            smiles = fields.get("SMILES", "")
            deposited = _phenolics_structure(smiles, fields.get("INCHIKEY", ""))
            if deposited is None:
                counts["missing_or_conflicting_structure"] += 1
                continue
            structure_ids.append((accession, smiles))
            mode = (fields.get("IONMODE") or "").casefold()
            ion = explicit_ion(fields.get("PRECURSORTYPE", ""), "", mode)
            precursor = _precursor(fields.get("PRECURSORMZ", ""))
            mzs, intensities = _peaks(pairs)
            if ion is None or mode != file_mode or precursor is None:
                counts["missing_or_conflicting_precursor_and_ion"] += 1
                continue
            if not len(mzs) or fields.get("NUM PEAKS") != str(len(pairs)):
                counts["missing_or_incomplete_peaks"] += 1
                continue
            instrument = fields.get("INSTRUMENTTYPE")
            energy = fields.get("COLLISIONENERGY")
            identity = (mzs.tobytes(), intensities.tobytes())
            labels_at_peaks[identity].add(deposited)
            measurements.append(
                (
                    identity,
                    deposited,
                    _record(
                        **{
                            ACCESSION: accession,
                            LIBRARY: "phenolicsdb:authentic-standards",
                            SMILES: smiles,
                            RAW_ADDUCT: ion,
                            ION_MODE: mode,
                            PRECURSOR_MZ: precursor,
                            INSTRUMENT: instrument,
                            INSTRUMENT_KIND: instrument_kind(instrument),
                            COLLISION_ENERGIES: energies_of(energy),
                            ENERGY_UNIT: _energy_unit(energy),
                            SPECTRUM_KIND: "experimental MS2",
                            LICENCE: licence,
                            CONTRIBUTOR: PHENOLICSDB_CITATION,
                            MZS: mzs,
                            INTENSITIES: intensities,
                        }
                    ),
                )
            )
    accepted = [(key, record) for tag, key, record in measurements if len(labels_at_peaks[tag]) == 1]
    counts["exact_peak_lists_with_conflicting_structures"] = len(measurements) - len(accepted)
    return (
        structure_ids,
        [r for _, r in accepted],
        {
            **counts,
            "catalog_rows_with_structure": len(structure_ids),
            "eligible_spectra": len(accepted),
            "eligible_deposited_keys": len({key for key, _ in accepted}),
        },
    )


def restated_licence(library: object, licence: object) -> object:
    """The licence a built spectrum carries by its reader's present rules: a MoNA spectrum that states none takes
    MoNA's default, a GNPS import's takes its source's (`gnps_licence`); any other is unchanged. Example:
    ("mona:lc-ms", None) gives `MONA_LICENCE`; ("gnps:GNPS-LIBRARY", "CC0 (GNPS default)") is unchanged."""
    name = library if isinstance(library, str) else ""
    stated = isinstance(licence, str) and licence != ""
    if name.startswith("mona:") and not stated:
        return MONA_LICENCE
    if name.startswith("gnps:") and licence == UNKNOWN_IMPORT_LICENCE:
        return gnps_licence(name.removeprefix("gnps:"))
    return licence


def restate_licences(path: Path, output: Path) -> dict[str, dict[str, int]]:
    """Write `path`'s rows to `output` with the licence column restated by `restated_licence`, every other column     and the file's metadata kept, and store its hash."""
    if output.resolve() == path.resolve():
        raise ValueError(f"{path} would be rewritten in place: a run may have read it; write a new file")
    table = pq.read_table(path)
    before = table.column(LICENCE).to_pylist()
    after = [
        restated_licence(library, licence)
        for library, licence in zip(table.column(LIBRARY).to_pylist(), before, strict=True)
    ]
    position = table.schema.get_field_index(LICENCE)
    table = table.set_column(position, table.schema.field(position), pa.array(after, type=pa.string()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        pq.write_table(table, staged, compression="zstd")
        staged.replace(output)
    store_hash(output)
    return {
        "before": _counts("missing" if value is None else value for value in before),
        "after": _counts("missing" if value is None else value for value in after),
    }


def held_out_frames(path: Path) -> dict[str, pd.DataFrame]:
    """The held-out structures (key and SMILES) by reason, as `held-out` saved them."""
    table = pd.read_parquet(path)
    return {
        reason: group[[STRUCTURE_KEY, SMILES]].reset_index(drop=True)
        for reason, group in table.groupby(HELD_OUT_REASON)
    }


def _signature(key: str, adduct: str, precursor: float, mzs: np.ndarray, intensities: np.ndarray) -> tuple:
    """A spectrum's identity for duplicates inside one library: structure, adduct, precursor to 0.01 Da, and its
    peaks above 1% with m/z to 0.01 Da and intensity to 0.01. Two energies of one ion share m/z, not intensities."""
    strong = intensities >= 0.01
    return (
        key,
        adduct,
        round(float(precursor), 2),
        tuple(np.round(mzs[strong], 2).tolist()),
        tuple(np.round(intensities[strong], 2).tolist()),
    )


def _reference_spectra(
    reference_path: Path, pairs: set[tuple[str, str]], readable: np.ndarray | None = None
) -> dict[tuple[str, str], list[tuple[int, np.ndarray, np.ndarray, float, str]]]:
    """The spectra of `reference_path` (a file in the training file's columns) whose structure key and adduct are
    one of `pairs`, each as (row, m/z, intensities, precursor, source). Only those rows' peaks are converted, from
    Arrow's buffers, so a 3 GB training file never sits in Python lists."""
    found: dict[tuple[str, str], list] = defaultdict(list)
    parquet = pq.ParquetFile(reference_path)
    first_row = 0
    for group in range(parquet.num_row_groups):
        labels = parquet.read_row_group(group, columns=[STRUCTURE_KEY, ADDUCT]).to_pydict()
        wanted = [
            position
            for position, pair in enumerate(zip(labels[STRUCTURE_KEY], labels[ADDUCT], strict=True))
            if pair in pairs and (readable is None or readable[first_row + position])
        ]
        if wanted:
            table = parquet.read_row_group(group, columns=[PRECURSOR_MZ, MZS, INTENSITIES, SOURCE]).take(wanted)
            mzs, intensities = table.column(MZS).combine_chunks(), table.column(INTENSITIES).combine_chunks()
            # `flatten` starts at the first offset, which a sliced list need not have at 0.
            mz_offsets = mzs.offsets.to_numpy() - mzs.offsets.to_numpy()[0]
            mz_values = mzs.flatten().to_numpy(zero_copy_only=False)
            height_offsets = intensities.offsets.to_numpy() - intensities.offsets.to_numpy()[0]
            height_values = intensities.flatten().to_numpy(zero_copy_only=False)
            precursors = table.column(PRECURSOR_MZ).to_pylist()
            sources = table.column(SOURCE).to_pylist()
            for number, position in enumerate(wanted):
                peak_mzs = mz_values[mz_offsets[number] : mz_offsets[number + 1]].astype(np.float64)
                if not len(peak_mzs):
                    continue
                heights = height_values[height_offsets[number] : height_offsets[number + 1]].astype(np.float64)
                pair = (labels[STRUCTURE_KEY][position], labels[ADDUCT][position])
                found[pair].append((first_row + position, peak_mzs, heights, precursors[number], sources[number]))
        first_row += len(labels[STRUCTURE_KEY])
    return found


def lean_training_matches(
    frame: pd.DataFrame, reference_path: Path, rule: SameMeasurementRule, readable: np.ndarray | None = None
) -> pd.DataFrame:
    """`training_matches` in one process and with only the needed reference spectra read (`_reference_spectra`):
    for each spectrum of `frame`, its best spectrum of `reference_path` of the same structure key and adduct (row,
    cosine, source; row -1 when none) and the best cosine among those the rule's precursor and peak checks admit."""
    queries: dict[tuple[str, str], list] = defaultdict(list)
    for row, key, adduct, mzs, intensities, precursor in zip(
        range(len(frame)),
        frame[STRUCTURE_KEY],
        frame[ADDUCT],
        frame[MZS],
        frame[INTENSITIES],
        frame[PRECURSOR_MZ],
        strict=True,
    ):
        queries[(key, adduct)].append((row, mzs, intensities, precursor))
    references = _reference_spectra(reference_path, set(queries), readable) if queries else {}
    matches = pd.DataFrame(
        {
            TRAINING_ROW: np.full(len(frame), -1, dtype=np.int64),
            BEST_COSINE: np.full(len(frame), np.nan),
            COPY_COSINE: np.full(len(frame), np.nan),
            TRAINING_SOURCE: pd.Series([None] * len(frame), dtype=object),
        },
        index=frame.index,
    )
    found = [result for pair, group in references.items() for result in _compare_group((queries[pair], group, rule))]
    if found:
        rows, best_rows, best_cosines, copy_cosines, sources = zip(*found, strict=True)
        positions = np.asarray(rows)
        matches.iloc[positions, 0] = best_rows
        matches.iloc[positions, 1] = best_cosines
        matches.iloc[positions, 2] = copy_cosines
        matches.iloc[positions, 3] = sources
    return matches


def partitioned_matches(
    frame: pd.DataFrame,
    reference_path: Path,
    rule: SameMeasurementRule,
    partition_rows: int,
    readable: np.ndarray | None = None,
) -> pd.DataFrame:
    """`lean_training_matches` of `frame` against `reference_path`, a part of the structure keys at a time, so that
    a library of a million spectra (Enveda-180) is never compared at once: each part holds about `partition_rows`
    of the library's spectra, and reads the reference file once."""
    parts = max(1, -(-len(frame) // partition_rows))
    if parts == 1:
        return lean_training_matches(frame, reference_path, rule, readable)
    part_of_key = {key: number % parts for number, key in enumerate(sorted(set(frame[STRUCTURE_KEY])))}
    part = frame[STRUCTURE_KEY].map(part_of_key).to_numpy()
    pieces = []
    for number in range(parts):
        positions = np.flatnonzero(part == number)
        piece = lean_training_matches(frame.iloc[positions].reset_index(drop=True), reference_path, rule, readable)
        pieces.append(piece.set_index(pd.Index(positions)))
    return pd.concat(pieces).sort_index().set_index(frame.index)


def build_public_references(
    records: Iterable[dict],
    train_path: Path,
    earlier_files: Iterable[Path],
    held_out: Mapping[str, pd.DataFrame],
    connectivity_keyer: ConnectivityKeyer,
    output: Path,
    source_description: dict,
    rule: SameMeasurementRule | None = None,
    workers: int = 1,
    progress: Callable[[str], None] = print,
    exclude_spectrum_kinds: Iterable[str] = (PSEUDO_MS2,),
    partition_rows: int = PARTITION_ROWS,
    licensed_earlier_only: bool = False,
) -> dict:
    """Keep the `records` (rows of `RECORD_COLUMNS`) that are new and admissible (see the module), write them to
    `output` in the training file's columns, store its hash, and return the counts: what was read, why the rest
    was dropped, and what was kept by adduct, instrument kind, collision energy, mass and held-out reason."""
    rule = rule or SameMeasurementRule()
    excluded_kinds = set(exclude_spectrum_kinds)
    counts: Counter[str] = Counter()
    rows = []
    for record in records:
        counts["read"] += 1
        if record[SPECTRUM_KIND] in excluded_kinds:
            counts["dropped: excluded spectrum kind"] += 1
            continue
        adduct = canonical_adduct(record[RAW_ADDUCT], record[ION_MODE])
        if adduct is None:
            counts["dropped: not a test adduct"] += 1
            continue
        if not record[SMILES]:
            counts["dropped: no structure"] += 1
            continue
        if len(record[MZS]) == 0 or not np.isfinite(record[PRECURSOR_MZ]):
            counts["dropped: no peaks or precursor"] += 1
            continue
        rows.append({**record, ADDUCT: adduct})
    progress(f"{counts['read']} records read, {len(rows)} with a test adduct, a structure and peaks")
    frame = pd.DataFrame.from_records(rows, columns=[*RECORD_COLUMNS, ADDUCT])
    del rows
    keys = structure_keys(frame[SMILES], workers) if len(frame) else {}
    frame[STRUCTURE_KEY] = [keys[smiles][0] for smiles in frame[SMILES]] if len(frame) else []
    frame[EXACT_MASS] = (
        [keys[smiles][1] if keys[smiles][0] is not None else np.nan for smiles in frame[SMILES]] if len(frame) else []
    )
    for reason, number in Counter(keys[smiles][1] for smiles in frame[SMILES] if keys[smiles][0] is None).items():
        counts[f"dropped: structure rule {reason}"] += number
    frame = frame[frame[STRUCTURE_KEY].notna()].reset_index(drop=True)
    signatures = [
        _signature(key, adduct, precursor, mzs, intensities)
        for key, adduct, precursor, mzs, intensities in zip(
            frame[STRUCTURE_KEY], frame[ADDUCT], frame[PRECURSOR_MZ], frame[MZS], frame[INTENSITIES], strict=True
        )
    ]
    repeated = pd.Series(signatures).duplicated().to_numpy()
    counts["dropped: a copy inside the library"] += int(repeated.sum())
    frame = frame[~repeated].reset_index(drop=True)
    progress(f"{len(frame)} spectra of admitted structures, compared with the training file")
    matches = partitioned_matches(frame, train_path, rule, partition_rows)
    copy = (matches[COPY_COSINE].fillna(-1.0) >= rule.minimum_cosine).to_numpy()
    counts["dropped: same measurement as a training spectrum"] += int(copy.sum())
    frame, matches = frame[~copy].reset_index(drop=True), matches[~copy].reset_index(drop=True)
    for earlier in earlier_files:
        if not earlier.exists() or not len(frame):
            continue
        mask = (
            readable_spectrum_mask(earlier)
            if licensed_earlier_only and LICENCE in pq.read_schema(earlier).names
            else None
        )
        earlier_matches = partitioned_matches(frame, earlier, rule, partition_rows, mask)
        copy = (earlier_matches[COPY_COSINE].fillna(-1.0) >= rule.minimum_cosine).to_numpy()
        counts[f"dropped: same measurement as {earlier.stem}"] += int(copy.sum())
        frame, matches = frame[~copy].reset_index(drop=True), matches[~copy].reset_index(drop=True)
    preprocessor = SpectrumPreprocessor(SpectrumPreprocessingConfig())
    keep = np.array(
        [
            preprocessor.preprocess(
                Spectrum(spectrum_id=str(accession), adduct=adduct, precursor_mz=precursor, mzs=mzs, intensities=values)
            ).mzs.size
            > 0
            for accession, adduct, precursor, mzs, values in zip(
                frame[ACCESSION], frame[ADDUCT], frame[PRECURSOR_MZ], frame[MZS], frame[INTENSITIES], strict=True
            )
        ],
        dtype=bool,
    )
    counts["dropped: empty after preprocessing"] += int((~keep).sum())
    frame, matches = frame[keep].reset_index(drop=True), matches[keep].reset_index(drop=True)
    structures = frame.drop_duplicates(STRUCTURE_KEY)[[STRUCTURE_KEY, SMILES, EXACT_MASS]]
    held_as = pd.Series([None] * len(frame), dtype=object)
    for reason, held_structures in held_out.items():
        found = held_out_keys(connectivity_keyer, structures, held_structures)
        held_as[frame[STRUCTURE_KEY].isin(found).to_numpy() & held_as.isna().to_numpy()] = reason
    frame[HELD_OUT_AS] = held_as.to_numpy()
    frame[SOURCE] = frame[LIBRARY].str.split(":").str[0]
    frame[TRAINING_ROW] = matches[TRAINING_ROW].to_numpy()
    frame[TRAINING_SOURCE] = matches[TRAINING_SOURCE].to_numpy()
    frame[BEST_COSINE] = matches[BEST_COSINE].to_numpy()
    frame[MZS] = [values.tolist() for values in frame[MZS]]
    frame[INTENSITIES] = [values.tolist() for values in frame[INTENSITIES]]
    training_sha256 = file_sha256(train_path)
    schema = REFERENCE_SCHEMA.with_metadata(
        {
            b"build_version": str(BUILD_VERSION).encode(),
            b"training_sha256": training_sha256.encode(),
            b"source": json.dumps(source_description, sort_keys=True).encode(),
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        table = (
            pa.Table.from_pandas(frame[[field.name for field in schema]], schema=schema, preserve_index=False)
            if len(frame)
            else pa.Table.from_pylist([], schema=schema)
        )
        pq.write_table(table, staged, compression="zstd")
        staged.replace(output)
    digest = store_hash(output)
    return {
        "file": str(output),
        "sha256": digest,
        "spectra": len(frame),
        "structures": int(frame[STRUCTURE_KEY].nunique()),
        "counts": dict(sorted(counts.items())),
        "kept_by": kept_breakdown(frame),
    }


def kept_breakdown(frame: pd.DataFrame) -> dict:
    """The kept spectra by library, adduct, instrument kind, whether a collision energy is given, mass band,
    licence and held-out reason."""
    bands = pd.cut(frame[EXACT_MASS], [0, 200, 300, 400, 500, 700, 1000, np.inf], right=False).astype(str)
    return {
        "library": _counts(frame[LIBRARY]),
        "adduct": _counts(frame[ADDUCT]),
        "instrument_kind": _counts(frame[INSTRUMENT_KIND]),
        "collision_energy_given": _counts(frame[COLLISION_ENERGIES].map(len) > 0),
        "mass": _counts(bands),
        "licence": _counts(frame[LICENCE].fillna("missing")),
        "held_out_as": _counts(frame[HELD_OUT_AS].fillna("none")),
        "spectrum_kind": _counts(frame[SPECTRUM_KIND].fillna("missing")),
        "ion_mode": _counts(frame[ADDUCT].map(lambda adduct: TEST_ADDUCTS[adduct].charge > 0)),
    }


def _counts(values: Iterable) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))
