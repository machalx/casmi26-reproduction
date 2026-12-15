"""CASMI round trip encoder."""

import multiprocessing
import time
from collections import Counter
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import typer
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from cli.decoder_reading import CHUNK_ENDED, gpu_lock
from cli.fingerprint import _every_training_row, _training_rows
from cli.fingerprint_near import p2_split
from cli.fingerprint_synthetic import _forbidden_structures
from src.candidates.derivative_fragments import UNREADABLE as FRAGMENTS_UNREADABLE
from src.candidates.derivative_fragments import sparse_fragments
from src.candidates.derivative_table import DERIVATIVE_ROW, FORMULA
from src.candidates.repository.derivative_table_repository import DerivativeTableRepository
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_index import StructureIndex
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.derivative_edits import EditSet, edits_of
from src.chem.formula import FORMULA_ELEMENTS, formula_text
from src.chem.structure_edit import StructureEditor, without_stereochemistry
from src.common.code_version import code_version
from src.common.content_hash import WEIGHTS_HASH_KEY, file_sha256
from src.common.log import configure_logging
from src.common.paths import ROOT_DIR
from src.common.settings import AppSettings
from src.decoder.repository.structure_corpus_repository import StructureCorpusRepository
from src.evaluation.public_references import supplement_names, supplement_path, trainable_supplement_rows
from src.evaluation.repository.organizer_new_cell_repository import OrganizerNewCellRepository
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE, ORGANIZER_SOURCES
from src.fingerprint.datamodels import FingerprintTrainingConfig
from src.fingerprint.derivative_bits import sparse_morgan_bits
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.fingerprint.repository.formula_bit_share_repository import FormulaBitShareRepository
from src.fingerprint.repository.near_isomer_repository import NearIsomerTableRepository
from src.fingerprint.trainer import structures_of_roles
from src.round_trip_encoder.datamodels import (
    HeldRowsManifest,
    HeldSet,
    RoundTripEncoderConfig,
    RoundTripTrainingConfig,
    TrainingRows,
    TrainingRowsExtension,
    TrainingRowsManifest,
)
from src.round_trip_encoder.formula_counts import (
    candidate_formulas,
    formula_counts,
    formula_exact_mass,
    neutral_formula,
)
from src.round_trip_encoder.held_rows import HeldLookup, no_held_set, one_move_product_keys, refuse_held
from src.round_trip_encoder.peak_pairs import read_peak_pairs
from src.round_trip_encoder.repository.held_rows_repository import (
    AS_PRODUCT,
    BY_CONNECTIVITY_KEY,
    BY_STRUCTURE_KEY,
    HeldRowsRepository,
)
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.repository.training_rows_repository import TrainingRowsRepository
from src.round_trip_encoder.trainer import RoundTripEncoderTrainer, TrainingSpectra
from src.round_trip_encoder.training_mix import balanced_draw_shares, mix_table, supplemented_labels
from src.spectra.chemistry_domain import chemistry_domains
from src.spectra.peak_arrays import (
    appended_peak_arrays,
    kept_peak_arrays,
    spectra_without_peaks,
    training_peak_arrays,
)
from src.spectra.repository.competition_data_repository import (
    SMILES,
    SOURCE,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)
from src.spectra.repository.natural_product_keys_repository import NaturalProductKeysRepository

app = typer.Typer(add_completion=False, no_args_is_help=True)

# The kinds of `near-v1` that are real structures (section 3); its edit siblings wait for part 2.
REAL_NEAR_KINDS = ("library", "coconut", "pubchem")
# Rows a worker reads at a time.
ROWS_AT_A_TIME = 20_000
STRUCTURES_AT_A_TIME = 2_000
# The candidate formulas of a mass (section 1.4): within this of the formula's mass, the nearest first, at most this
# many with the formula's own.
CANDIDATE_FORMULA_PPM = 10.0
CANDIDATE_FORMULAS = 64
# The lists of wrong structures kept a true structure, the draw's pool (section 3).
FORMULA_POOL = 64
MASS_POOL = 64
MASS_POOL_PPM = 10.0
TUNING_RIVALS = 64
# The tuning structures' rivals without spectra (section 12.3): the trainer's second figure.
TUNING_RIVALS_WITHOUT_SPECTRA = 32

SAME_FORMULA_DA = 2e-5
# The cells a tuning panel structure may not be a molecule of (section 9).
READING_CELLS = "t3-far,t3-public,t3-timstof,s-timstof"
# E_c's joined part (section 12.4) and the run's kept weights (section 12.3).
STRUCTURE_SIDES = ("layers", "linear")
KEEP_RULES = ("last", "best")
# The shape E_c, D_fp and D_f share with the network `--structure-side-from` names.
STRUCTURE_PART_FIELDS = (
    "embedding_size",
    "bits_width",
    "formula_width",
    "joined_width",
    "fingerprint_head_width",
    "formula_temperature",
    "structure_side",
)
# The tuning structures tried for the panel at most, and the panel's search window for parents (ppm).
PANEL_TRIES = 4_000
PANEL_SEARCH_PPM = 10.0
# The held set's name in the manifest of rows built with --everything (the Kaggle refit): none is held.
EVERYTHING_HELD_ROWS = "none (--everything)"

_WORKER: dict = {}


@app.callback()
def round_trip_encoder() -> None:
    pass


def _seconds(started: float) -> str:
    return f"{time.perf_counter() - started:.0f} s"


# ---- the held set -----------------------------------------------------------------------------------------------


def _identity(smiles: str) -> tuple[str, str, str]:
    """A held structure's `inchikey14` (RDKit's, of the SMILES as written), connectivity key and neutral formula;
    empty strings where RDKit fails."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            return "", "", ""
        try:
            key = Chem.MolToInchiKey(molecule)[:14]
        except Exception:  # one structure never stops the held set
            key = ""
        formula = neutral_formula(CalcMolFormula(molecule))
    return key, _WORKER["keyer"].key(smiles) or "", formula


def _products(smiles: str) -> list[str]:
    editor_45, editor_15 = _WORKER["editors"]
    return sorted(
        one_move_product_keys(smiles, editor_45, editor_45.edits)
        | one_move_product_keys(smiles, editor_15, editor_15.edits)
    )


def _start_held_worker() -> None:
    torch.set_num_threads(1)
    _WORKER["keyer"] = ConnectivityKeyer()
    _WORKER["editors"] = (StructureEditor(edits_of(EditSet.DERIVATIVES)), StructureEditor(edits_of(EditSet.NATIVE)))


def _held_set(app_settings: AppSettings, source: str, pool) -> HeldSet:
    """The held set of section 4.2: the validation structures, the tuning structures (the networks' and the exam's;
    the organizer's `s-timstof` molecules are among them), `o-new`'s structures, their connectivity keys and formulas,
    and the `inchikey14` of their one-move products by the 45 moves and the 15."""
    data_repository = CompetitionDataRepository(app_settings.data_dir)
    training_structures, split = p2_split(data_repository, source)
    keys, _ = _forbidden_structures(data_repository, training_structures, split)
    smiles_of = dict(
        zip(training_structures[STRUCTURE_KEY].astype(str), training_structures[SMILES].astype(str), strict=True)
    )
    validation = {split.true_structure_keys[molecule]: smiles for molecule, smiles in split.solution.items()}
    entries = {key: (smiles, "validation") for key, smiles in validation.items()}
    for key in sorted(keys):
        if key not in entries and key in smiles_of:
            entries[key] = (smiles_of[key], "tuning")
    cell = OrganizerNewCellRepository(app_settings.data_dir).load().molecules
    for key, smiles in zip(cell[STRUCTURE_KEY].astype(str), cell["smiles"].astype(str), strict=True):
        entries.setdefault(key, (smiles, "o-new"))
    given = sorted(entries)
    smiles = [entries[key][0] for key in given]
    identities = pool.map(_identity, smiles, chunksize=16)
    products = set().union(*pool.map(_products, smiles, chunksize=4))
    rows = []
    for key, text, (own_key, connectivity, formula) in zip(given, smiles, identities, strict=True):
        rows.append((key, text, connectivity, formula, entries[key][1]))
        if own_key and own_key != key:
            # The table names a structure by RDKit's key of the SMILES as written: the data's key may differ.
            rows.append((own_key, text, connectivity, formula, entries[key][1]))
    structures = pd.DataFrame(rows, columns=["inchikey14", "smiles", "connectivity_key", "formula", "kind"])
    return HeldSet(structures=structures, product_keys=np.array(sorted(products), dtype="U14"))


def _start_lookup_worker(lookup: HeldLookup) -> None:
    torch.set_num_threads(1)
    _WORKER["lookup"] = lookup
    _WORKER["keyer"] = ConnectivityKeyer(cache_size=0)


def _timed_key(smiles: str) -> float:
    began = time.perf_counter()
    _WORKER["keyer"].key(smiles)
    return time.perf_counter() - began


class _TimedKeyer:
    def __init__(self, keyer: ConnectivityKeyer):
        self.keyer = keyer
        self.seconds = 0.0

    def key(self, smiles: str) -> str | None:
        started = time.perf_counter()
        try:
            return self.keyer.key(smiles)
        finally:
            self.seconds += time.perf_counter() - started


def _row_kinds(chunk: tuple[list[str], list[str], list[str]]) -> tuple[np.ndarray, int, float]:
    keys, formulas, smiles = chunk
    keyer = _TimedKeyer(_WORKER["keyer"])
    kinds, keyed = _WORKER["lookup"].kinds(keys, [neutral_formula(f) for f in formulas], smiles, keyer)
    return kinds, keyed, keyer.seconds


@app.command("held-rows")
def held_rows(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The list's name (`data/round_trip_encoder/held_rows/NAME/`).")],
    table: Annotated[str, typer.Option(help="The derivative table (`fingerprint derivative-table`).")] = "vt0",
    rows: Annotated[
        int | None, typer.Option(min=1, help="Only the table's first N rows: the sample's count.")
    ] = None,
    workers: Annotated[int, typer.Option(min=1, help="Processes.")] = 8,
    source: Annotated[str, typer.Option(help="The source of the validation molecules.")] = DEFAULT_HELD_OUT_SOURCE,
    time_keys: Annotated[
        int, typer.Option(min=0, help="Rows of held formulas drawn over the whole table to time a key on.")
    ] = 2_000,
    count_only: Annotated[
        bool, typer.Option("--count-only", help="Count and time only: no list is read or written.")
    ] = False,
    seed: Annotated[int, typer.Option(help="The timing sample's seed.")] = 0,
) -> None:
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    repository = HeldRowsRepository(app_settings.data_dir)
    if repository.exists(name):
        raise typer.BadParameter(f"the held rows {name!r} exist: a list is written once")
    tables = DerivativeTableRepository(app_settings.data_dir)
    manifest = tables.manifest(table)
    with multiprocessing.get_context("fork").Pool(workers, initializer=_start_held_worker) as pool:
        held_set = _held_set(app_settings, source, pool)
    lookup = HeldLookup(held_set)
    by_kind = Counter(held_set.structures.drop_duplicates("smiles")["kind"])
    typer.echo(
        f"The held set: {len(held_set.structure_keys())} structure keys ({dict(by_kind)}), "
        f"{len(held_set.connectivity_keys())} connectivity keys, {len(held_set.formulas())} formulas, "
        f"{len(held_set.product_keys)} one-move product keys ({_seconds(started)})"
    )
    of_held_formulas = []
    for part in manifest["parts"]:
        formulas = tables.load_part(table, part["number"], [FORMULA])[FORMULA].map(neutral_formula)
        of_held_formulas.append(part["first_row"] + np.flatnonzero(formulas.isin(lookup.formulas).to_numpy()))
    of_held_formulas = np.concatenate(of_held_formulas)
    held_formula_rows = len(of_held_formulas)
    timed = np.sort(
        np.random.default_rng(seed).choice(of_held_formulas, min(time_keys, held_formula_rows), replace=False)
    )
    timed_smiles = []
    for part in manifest["parts"]:
        chosen = timed[(timed >= part["first_row"]) & (timed < part["first_row"] + part["rows"])]
        if len(chosen):
            frame = tables.load_part(table, part["number"], [SMILES])
            timed_smiles += frame[SMILES].to_numpy()[chosen - part["first_row"]].tolist()
    with multiprocessing.get_context("fork").Pool(workers, initializer=_start_held_worker) as pool:
        key_seconds_sample = np.array(pool.map(_timed_key, timed_smiles, chunksize=8))
    sample_milliseconds = 1000.0 * float(key_seconds_sample.mean()) if len(key_seconds_sample) else 0.0
    total = manifest["rows"] if rows is None else min(rows, manifest["rows"])
    typer.echo(
        f"{held_formula_rows} of the table's {manifest['rows']} rows share a held formula "
        f"({held_formula_rows / manifest['rows']:.2%}). Keyed {len(timed_smiles)} of them drawn over the whole table: "
        f"{sample_milliseconds:.1f} ms a key on one core (median {1000 * np.median(key_seconds_sample):.1f}, 99th "
        f"percentile {1000 * np.quantile(key_seconds_sample, 0.99):.0f}): keying them all would take "
        f"{held_formula_rows * sample_milliseconds / 3.6e6:.1f} core-hours ({_seconds(started)})"
    )
    if count_only:
        return
    typer.echo(f"Reading the first {total} rows")
    found_rows, found_kinds, keyed, key_seconds = [], [], 0, 0.0
    with multiprocessing.get_context("fork").Pool(
        workers, initializer=_start_lookup_worker, initargs=(lookup,)
    ) as pool:
        for part in manifest["parts"]:
            if part["first_row"] >= total:
                break
            frame = tables.load_part(table, part["number"], [DERIVATIVE_ROW, STRUCTURE_KEY, SMILES, FORMULA])
            frame = frame[frame[DERIVATIVE_ROW] < total]
            chunks = [
                (
                    frame[STRUCTURE_KEY].iloc[start : start + ROWS_AT_A_TIME].tolist(),
                    frame[FORMULA].iloc[start : start + ROWS_AT_A_TIME].tolist(),
                    frame[SMILES].iloc[start : start + ROWS_AT_A_TIME].tolist(),
                )
                for start in range(0, len(frame), ROWS_AT_A_TIME)
            ]
            results = pool.map(_row_kinds, chunks, chunksize=1)
            kinds = np.concatenate([found[0] for found in results]) if results else np.zeros(0, dtype=np.uint8)
            keyed += sum(found[1] for found in results)
            key_seconds += sum(found[2] for found in results)
            held = np.flatnonzero(kinds)
            found_rows.append(frame[DERIVATIVE_ROW].to_numpy()[held])
            found_kinds.append(kinds[held])
            typer.echo(
                f"part {part['number'] + 1}: {len(held)} held of {len(frame)} rows, {keyed} keyed so far "
                f"({_seconds(started)})"
            )
    held_rows_found = np.concatenate(found_rows) if found_rows else np.zeros(0, dtype=np.int64)
    held_kinds = np.concatenate(found_kinds) if found_kinds else np.zeros(0, dtype=np.uint8)
    order = np.argsort(held_rows_found, kind="stable")
    held_rows_found, held_kinds = held_rows_found[order], held_kinds[order]
    milliseconds = 1000.0 * key_seconds / max(keyed, 1)
    result = HeldRowsManifest(
        name=name,
        table=table,
        rows_read=total,
        table_rows=manifest["rows"],
        held_structures=int(held_set.structures["smiles"].nunique()),
        held_structure_keys=len(held_set.structure_keys()),
        held_connectivity_keys=len(held_set.connectivity_keys()),
        held_formulas=len(held_set.formulas()),
        held_product_keys=len(held_set.product_keys),
        rows_of_held_formulas=held_formula_rows,
        keyed_rows=keyed,
        milliseconds_a_key=round(milliseconds, 3),
        milliseconds_a_key_over_the_table=round(sample_milliseconds, 3),
        held_by_structure_key=int(((held_kinds & BY_STRUCTURE_KEY) > 0).sum()),
        held_by_connectivity_key=int(((held_kinds & BY_CONNECTIVITY_KEY) > 0).sum()),
        held_as_products=int(((held_kinds & AS_PRODUCT) > 0).sum()),
        held_rows=len(held_rows_found),
        projected_key_core_hours=round(held_formula_rows * sample_milliseconds / 3.6e6, 2),
        held_set_by_kind=dict(by_kind),
        seconds=round(time.perf_counter() - started, 1),
        code=code_version(ROOT_DIR),
    )
    folder = repository.save(name, held_set, held_rows_found, held_kinds, result)
    typer.echo(
        f"{len(held_rows_found)} held rows of {total} read: {result.held_by_structure_key} by a held structure key, "
        f"{result.held_by_connectivity_key} by a held connectivity key (tautomer twins), {result.held_as_products} as "
        f"one-move products. {keyed} rows keyed at {milliseconds:.2f} ms a key (one core); over the whole table, "
        f"{sample_milliseconds:.1f} ms a key: its {held_formula_rows} rows of held formulas take "
        f"{result.projected_key_core_hours} core-hours. "
        f"Saved {folder} ({_seconds(started)})"
    )


# ---- the training rows ----------------------------------------------------------------------------------------------


def _start_describe_worker() -> None:
    torch.set_num_threads(1)
    _WORKER["keyer"] = ConnectivityKeyer(cache_size=0)


def _describe(smiles_chunk: list[str]) -> list[tuple[str, np.ndarray | None]]:
    """Each structure's neutral formula and set bits (radius 2, 4,096); an empty formula and None where RDKit fails."""
    counts, offsets, bits = sparse_morgan_bits(smiles_chunk)
    found = []
    with rdBase.BlockLogs():
        for row, text in enumerate(smiles_chunk):
            molecule = Chem.MolFromSmiles(text)
            if molecule is None or counts[row] < 0:
                found.append(("", None))
                continue
            found.append((neutral_formula(CalcMolFormula(molecule)), bits[offsets[row] : offsets[row + 1]].copy()))
    return found


def _connectivity_keys(smiles_chunk: list[str]) -> list[str]:
    return [_WORKER["keyer"].key(text) or "" for text in smiles_chunk]


def _chunks(values: list, size: int) -> list[list]:
    return [values[start : start + size] for start in range(0, len(values), size)]


def _start_panel_worker(keys: np.ndarray, smiles: np.ndarray, masses: np.ndarray) -> None:
    torch.set_num_threads(1)
    _WORKER["index"] = StructureIndex(list(keys), list(smiles), masses)
    _WORKER["editor"] = StructureEditor(edits_of(EditSet.DERIVATIVES))
    _WORKER["keyer"] = ConnectivityKeyer(cache_size=0)


def _panel_products(task: tuple[str, str, float, str]) -> tuple[str, list[tuple[str, str]]] | None:
    """The eligible products of the tuning structure's formula by the 45 moves from the index's parents, when the
    structure is among them (by its `inchikey14`), its tautomer twins left out; None otherwise."""
    true_key, true_smiles, true_mass, true_formula = task
    index: StructureIndex = _WORKER["index"]
    editor: StructureEditor = _WORKER["editor"]
    known = set(index.keys[index.within(true_mass, PANEL_SEARCH_PPM)])
    made: dict[str, str] = {}
    for edit in editor.edits:
        centre = true_mass - edit.mass_change
        if centre <= 0:
            continue
        for position in index.within(centre, PANEL_SEARCH_PPM * true_mass / centre):
            if abs(float(index.masses[position]) + edit.mass_change - true_mass) > SAME_FORMULA_DA:
                continue
            try:
                products = editor.products(without_stereochemistry(str(index.smiles[position])), edit)
            except Exception:  # one parent never stops the panel
                continue
            for key, smiles in products.items():
                if key not in known and "." not in smiles:
                    made.setdefault(key, smiles)
    if true_key not in made:
        return None
    keyer = _WORKER["keyer"]
    true_connectivity = keyer.key(true_smiles)
    rivals = []
    with rdBase.BlockLogs():
        for key, smiles in made.items():
            if key == true_key:
                continue
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None or neutral_formula(CalcMolFormula(molecule)) != true_formula:
                continue
            if keyer.key(smiles) == true_connectivity:
                continue
            rivals.append((key, smiles))
    return true_key, rivals


@app.command()
def rows(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The rows' name (`data/round_trip_encoder/rows/NAME/`).")],
    held_rows_name: Annotated[
        str | None,
        typer.Option("--held-rows", help="The held set (`round-trip-encoder held-rows`); none with --everything."),
    ] = None,
    everything: Annotated[
        bool,
        typer.Option(
            "--everything",
            help="The Kaggle refit's rows: no held set, every training spectrum's structure a true structure (the validation and tuning structures among them), no tuning structure and no panel; NEAR-TABLE built on everything (near-v1-everything). Only `train --everything` reads them.",
        ),
    ] = False,
    with_rows: Annotated[
        bool, typer.Option("--with-rows", help="Part 2's rows: made by `rows-derivatives` (section 6.9), refused.")
    ] = False,
    near_table: Annotated[
        str, typer.Option(help="The near table whose real kinds are wrong structures.")
    ] = "near-v1",
    corpus: Annotated[
        str, typer.Option(help="The structure corpus of the structure-only examples.")
    ] = "all-2026-11",
    corpus_structures: Annotated[int, typer.Option(min=0, help="Corpus structures drawn.")] = 1_000_000,
    formula_counts_name: Annotated[
        str, typer.Option("--formula-counts", help="The corpus' formulas, candidates of D_f.")
    ] = "all-2026-11",
    panel_structures: Annotated[int, typer.Option(min=0, help="The tuning same-formula panel's structures.")] = 500,
    workers: Annotated[int, typer.Option(min=1, help="Processes.")] = 14,
    seed: Annotated[int, typer.Option(help="The draws' seed.")] = 0,
    source: Annotated[str, typer.Option(help="The source of the validation molecules.")] = DEFAULT_HELD_OUT_SOURCE,
    exam_molecules: Annotated[int, typer.Option(min=1)] = 500,
) -> None:
    if everything == (held_rows_name is not None):
        raise typer.BadParameter(
            "--held-rows names a development training's held set; --everything holds none: give exactly one of them"
        )
    if with_rows:
        raise typer.BadParameter(
            "part 2's rows extend rows already built: round-trip-encoder rows-derivatives SOURCE NAME (section 6.9)"
        )
    app_settings: AppSettings = ctx.obj
    data_dir = app_settings.data_dir
    started = time.perf_counter()
    repository = TrainingRowsRepository(data_dir)
    if repository.exists(name):
        raise typer.BadParameter(f"the training rows {name!r} exist: they are written once")
    near = NearIsomerTableRepository(data_dir).load(near_table)
    if bool(near.about.get("everything", False)) != everything:
        raise typer.BadParameter(
            f"--near-table {near_table!r} was built {'without' if everything else 'with'} --everything: rows built "
            "with --everything read a near table built on everything, and only such rows do"
        )
    held_name = held_rows_name or EVERYTHING_HELD_ROWS
    lookup = HeldLookup(no_held_set() if everything else HeldRowsRepository(data_dir).held_set(held_rows_name))
    generator = np.random.default_rng(seed)

    # The true and tuning structures: `pt-fp`'s training spectra and its tuning structures; with --everything every
    # training spectrum of its adducts, and no tuning structure.
    data_repository = CompetitionDataRepository(data_dir)
    reader = RoundTripEncoderConfig().reader
    if everything:
        training_structures, library_rows = _every_training_row(data_repository, reader.adducts)
    else:
        training_structures, library_rows = _training_rows(data_repository, source, reader.adducts)
    spectrum_keys = training_structures[STRUCTURE_KEY].to_numpy()[library_rows].astype(str)
    if everything:
        trained, tuning = set(spectrum_keys.tolist()), set()
    else:
        trained, tuning = structures_of_roles(spectrum_keys, FingerprintTrainingConfig())
    smiles_of = dict(
        zip(training_structures[STRUCTURE_KEY].astype(str), training_structures[SMILES].astype(str), strict=True)
    )
    entries: dict[str, tuple[str, str]] = {}
    for key in sorted(trained):
        entries[key] = (smiles_of[key], "training")
    for key in sorted(tuning):
        entries.setdefault(key, (smiles_of[key], "tuning"))
    real_near = near.structures[near.structures["source"].isin(REAL_NEAR_KINDS)]
    for key, smiles in zip(real_near["key"].astype(str), real_near["smiles"].astype(str), strict=True):
        entries.setdefault(key, (smiles, "near"))
    database = StructureDatabaseRepository(data_dir).load()
    for key, smiles in zip(
        database["inchikey14"].astype(str), database["normalized_smiles"].astype(str), strict=True
    ):
        entries.setdefault(key, (smiles, "database"))
    corpus_keys = StructureCorpusRepository(data_dir).keys(corpus)
    drawn = generator.choice(len(corpus_keys), size=min(corpus_structures, len(corpus_keys)), replace=False)
    corpus_table = pd.read_parquet(
        StructureCorpusRepository(data_dir).structures_path(corpus), columns=["inchikey14", "normalized_smiles"]
    ).iloc[np.sort(drawn)]
    corpus_drawn = corpus_table["inchikey14"].astype(str).tolist()
    for key, smiles in zip(corpus_drawn, corpus_table["normalized_smiles"].astype(str), strict=True):
        entries.setdefault(key, (smiles, "corpus"))
    keys = list(entries)
    smiles = [entries[key][0] for key in keys]
    roles = np.array([entries[key][1] for key in keys], dtype=object)
    typer.echo(f"{len(keys)} structures to describe: {dict(Counter(roles))} ({_seconds(started)})")

    with multiprocessing.get_context("fork").Pool(workers, initializer=_start_describe_worker) as pool:
        described = [
            found for part in pool.imap(_describe, _chunks(smiles, STRUCTURES_AT_A_TIME)) for found in part
        ]
        formulas = np.array([formula for formula, _ in described], dtype=object)
        readable = np.array(
            [bits is not None and formula_counts(formula) is not None for formula, bits in described]
        )
        typer.echo(f"{int(readable.sum())} of {len(keys)} read: formulas and bits ({_seconds(started)})")
        training_formulas = set(formulas[roles == "training"]) | set(formulas[roles == "tuning"])
        # The connectivity keys a structure needs: of a training or tuning formula (twins of a true structure) or of
        # a held formula (the held set's cheap form); near-v1 gives its own.
        known_keys = dict(zip(near.structures["key"].astype(str), near.structures["connectivity_key"], strict=True))
        connectivity = np.array([known_keys.get(key) or "" for key in keys], dtype=object)
        to_key = np.flatnonzero(
            readable
            & (connectivity == "")
            & np.array([formula in training_formulas or formula in lookup.formulas for formula in formulas])
        )
        found_keys = [
            key
            for part in pool.imap(_connectivity_keys, _chunks([smiles[i] for i in to_key], STRUCTURES_AT_A_TIME))
            for key in part
        ]
        connectivity[to_key] = found_keys
        typer.echo(f"{len(to_key)} structures keyed ({_seconds(started)})")
    held = lookup.held(keys, [key or None for key in connectivity])
    drawable = readable & ~held & np.isin(roles, ["training", "near", "database", "corpus"])
    left_out_true = int(((roles == "training") & held).sum())
    typer.echo(
        f"Held: {int(held.sum())} of the catalogue, {left_out_true} of them training structures, left out as true "
        "structures"
    )
    kept = np.flatnonzero(readable & (drawable | (roles == "tuning")))

    # The formulas: the catalogue's and the corpus' counts.
    corpus_formula_table = pd.read_parquet(data_dir / "external" / f"formula_counts__{formula_counts_name}.parquet")
    corpus_formulas = [
        formula_text(vector) for vector in corpus_formula_table[list(FORMULA_ELEMENTS)].to_numpy(dtype=np.int64)
    ]
    formula_list = sorted(set(formulas[kept]) | {neutral_formula(f) for f in corpus_formulas if f})
    formula_list = [formula for formula in formula_list if formula_counts(formula) is not None]
    formula_id = {formula: place for place, formula in enumerate(formula_list)}
    formula_count_rows = np.stack([formula_counts(formula) for formula in formula_list])
    formula_masses = np.array(
        [
            formula_exact_mass(counts, formula)
            for counts, formula in zip(formula_count_rows, formula_list, strict=True)
        ]
    )
    candidates = _formula_candidates(formula_masses)
    typer.echo(f"{len(formula_list)} formulas with their candidates of the mass ({_seconds(started)})")

    bits = [described[i][1] for i in kept]
    bit_starts = np.zeros(len(kept) + 1, dtype=np.int64)
    np.cumsum([len(found) for found in bits], out=bit_starts[1:])
    bit_indices = np.concatenate(bits).astype(np.int16) if bits else np.zeros(0, dtype=np.int16)
    bit_hashes = np.array([hash(found.tobytes()) for found in bits], dtype=np.int64)
    catalogue = pd.DataFrame(
        {
            "inchikey14": [keys[i] for i in kept],
            "smiles": [smiles[i] for i in kept],
            "role": roles[kept],
            "formula_id": [formula_id[formulas[i]] for i in kept],
            "connectivity_key": connectivity[kept],
            "exact_mass": formula_masses[[formula_id[formulas[i]] for i in kept]],
        }
    )
    refuse_held(
        catalogue["inchikey14"][catalogue["role"] != "tuning"].tolist(),
        [key or None for key in catalogue["connectivity_key"][catalogue["role"] != "tuning"]],
        lookup,
    )
    true_ids = np.flatnonzero(catalogue["role"].to_numpy() == "training")
    tuning_ids = np.flatnonzero(catalogue["role"].to_numpy() == "tuning")
    near_wrong = _near_wrong(near, catalogue, true_ids)
    formula_wrong = _same_formula_lists(
        catalogue, true_ids, bit_hashes, generator, FORMULA_POOL, ("training", "near", "database")
    )
    tuning_rivals = _same_formula_lists(catalogue, tuning_ids, bit_hashes, generator, TUNING_RIVALS, ("training",))
    mass_wrong = _mass_lists(catalogue, true_ids, generator)
    structure_only_ids = np.flatnonzero(
        catalogue["inchikey14"].isin(set(corpus_drawn)).to_numpy() & (catalogue["role"].to_numpy() != "tuning")
    )
    typer.echo(
        f"{len(true_ids)} true structures: {int((near_wrong >= 0).any(axis=1).sum())} with a real near isomer, "
        f"{int((formula_wrong >= 0).any(axis=1).sum())} with a real structure of their formula, "
        f"{int((mass_wrong >= 0).any(axis=1).sum())} with a database structure of their mass and another formula; "
        f"{len(tuning_ids)} tuning structures, {int((tuning_rivals >= 0).any(axis=1).sum())} with a true structure of "
        f"their formula; {len(structure_only_ids)} structure-only examples ({_seconds(started)})"
    )

    catalogue, bit_starts, bit_indices, panel_ids, panel_starts, panel_products = _panel(
        app_settings,
        catalogue,
        bit_starts,
        bit_indices,
        formula_id,
        tuning_ids,
        0 if everything else panel_structures,
        workers,
        generator,
        source,
        exam_molecules,
        started,
    )
    rows_found = TrainingRows(
        catalogue=catalogue,
        bit_starts=bit_starts,
        bit_indices=bit_indices,
        formula_texts=np.asarray(formula_list, dtype=str),
        formula_counts=formula_count_rows,
        formula_masses=formula_masses,
        formula_candidates=candidates,
        true_ids=true_ids,
        near_wrong=near_wrong,
        formula_wrong=formula_wrong,
        mass_wrong=mass_wrong,
        tuning_ids=tuning_ids,
        tuning_rivals=tuning_rivals,
        structure_only_ids=structure_only_ids,
        panel_ids=panel_ids,
        panel_starts=panel_starts,
        panel_products=panel_products,
        manifest={},
    )
    true_formulas = catalogue["formula_id"].to_numpy()[true_ids]
    manifest = TrainingRowsManifest(
        name=name,
        held_rows=held_name,
        catalogue_structures=len(catalogue),
        by_role=dict(Counter(catalogue["role"])),
        true_structures=len(true_ids),
        true_structures_left_out_as_held=left_out_true,
        tuning_structures=len(tuning_ids),
        formulas=len(formula_list),
        structures_with_real_near=int((near_wrong >= 0).any(axis=1).sum()),
        structures_with_formula_wrong=int((formula_wrong >= 0).any(axis=1).sum()),
        structures_with_mass_wrong=int((mass_wrong >= 0).any(axis=1).sum()),
        candidate_formulas_median=float(np.median((candidates[true_formulas] >= 0).sum(axis=1))),
        true_formula_among_candidates=float((candidates[true_formulas, 0] == true_formulas).mean()),
        panel_structures=len(panel_ids),
        panel_products=len(panel_products),
        held_in_catalogue_as_wrong=0,
        inputs={
            "held_rows": held_name,
            "near_table": f"{near_table}:{NearIsomerTableRepository(data_dir).content_hash(near_table)}",
            "corpus": corpus,
            "formula_counts": formula_counts_name,
            "structure_database": StructureDatabaseRepository(data_dir).content_hash() or "",
        },
        seconds=round(time.perf_counter() - started, 1),
        code=code_version(ROOT_DIR),
        everything=everything,
    )
    folder = repository.save(name, rows_found, manifest)
    for key, value in manifest.model_dump().items():
        typer.echo(f"  {key}: {value}")
    typer.echo(f"Saved {folder} ({_seconds(started)})")


def _one_bond_fragments(smiles_chunk: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Each structure's count of one-bond fragment masses (`UNREADABLE` for one RDKit cannot read) and the masses,
    in a worker."""
    counts, _, masses, _ = sparse_fragments(smiles_chunk, 1)
    return counts, masses


def _start_fragment_worker() -> None:
    torch.set_num_threads(1)


def _bit_hashes(bit_starts: np.ndarray, bit_indices: np.ndarray) -> np.ndarray:
    """A hash of each structure's set bits (equal bits, equal hash), within this process."""
    return np.array(
        [hash(bit_indices[bit_starts[i] : bit_starts[i + 1]].tobytes()) for i in range(len(bit_starts) - 1)],
        dtype=np.int64,
    )


def rivals_without_spectra(rows_found: TrainingRows, width: int, seed: int) -> np.ndarray:
    """For each tuning structure, up to `width` catalogue structures of its formula of the roles `near`, `database` and
    `corpus` that are no true structure (none of a true structure's connectivity key, none of the tuning structure's
    own, none of exactly its bits), drawn with `seed`; -1 past the last (section 12.3)."""
    catalogue = rows_found.catalogue
    roles = catalogue["role"].to_numpy()
    connectivity = catalogue["connectivity_key"].to_numpy()
    true_keys = frozenset(str(key) for key in connectivity[roles == "training"] if key)
    return _same_formula_lists(
        catalogue,
        rows_found.tuning_ids,
        _bit_hashes(rows_found.bit_starts, rows_found.bit_indices),
        np.random.default_rng(seed),
        width,
        ("near", "database", "corpus"),
        true_keys,
    )


@app.command("rows-extend")
def rows_extend(
    ctx: typer.Context,
    source: Annotated[str, typer.Argument(help="The training rows extended (`round-trip-encoder rows`).")],
    name: Annotated[str, typer.Argument(help="The extended copy's name (`data/round_trip_encoder/rows/NAME/`).")],
    workers: Annotated[int, typer.Option(min=1, help="Processes that cut fragments.")] = 14,
    seed: Annotated[int, typer.Option(help="The seed of the rivals without spectra.")] = 0,
) -> None:
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    repository = TrainingRowsRepository(app_settings.data_dir)
    if repository.exists(name):
        raise typer.BadParameter(f"the training rows {name!r} exist: they are written once")
    try:
        rows_found = repository.load(source)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    if rows_found.fragment_starts is not None:
        raise typer.BadParameter(f"the training rows {source!r} are extended already")
    smiles = rows_found.catalogue["smiles"].astype(str).tolist()
    typer.echo(f"{source}: {len(smiles)} catalogue structures, their hashes checked ({_seconds(started)})")
    with multiprocessing.get_context("fork").Pool(workers, initializer=_start_fragment_worker) as pool:
        parts = pool.map(_one_bond_fragments, _chunks(smiles, STRUCTURES_AT_A_TIME), chunksize=1)
    counts = np.concatenate([part[0] for part in parts])
    masses = np.concatenate([part[1] for part in parts]) if parts else np.zeros(0, dtype=np.uint32)
    starts = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(np.maximum(counts, 0), out=starts[1:])
    readable = counts[counts >= 0]
    typer.echo(
        f"one-bond fragments: {len(masses)} masses, {int((counts == FRAGMENTS_UNREADABLE).sum())} structures RDKit "
        f"cannot read; a structure's fragments: median {np.median(readable):.0f}, 99th percentile "
        f"{np.percentile(readable, 99):.0f}, largest {int(readable.max()) if len(readable) else 0} "
        f"({_seconds(started)})"
    )
    rivals = rivals_without_spectra(rows_found, TUNING_RIVALS_WITHOUT_SPECTRA, seed)
    with_rival = (rivals >= 0).any(axis=1)
    typer.echo(
        f"rivals without spectra: {int(with_rival.sum())} of {len(rivals)} tuning structures have one, a median of "
        f"{np.median((rivals >= 0).sum(axis=1)[with_rival]) if with_rival.any() else 0:.0f} for those "
        f"({_seconds(started)})"
    )
    extension = TrainingRowsExtension(
        extends=source,
        structures=len(counts),
        structures_without_fragments=int((counts <= 0).sum()),
        fragments=len(masses),
        fragments_median=float(np.median(readable)) if len(readable) else 0.0,
        fragments_99th_percentile=float(np.percentile(readable, 99)) if len(readable) else 0.0,
        fragments_largest=int(readable.max()) if len(readable) else 0,
        tuning_structures=len(rivals),
        tuning_structures_with_rival_without_spectra=int(with_rival.sum()),
        rivals_without_spectra_median=float(np.median((rivals >= 0).sum(axis=1)[with_rival]))
        if with_rival.any()
        else 0.0,
        rival_width=TUNING_RIVALS_WITHOUT_SPECTRA,
        seed=seed,
        seconds=round(time.perf_counter() - started, 1),
        code=code_version(ROOT_DIR),
    )
    arrays = {
        "fragment_starts": starts,
        "fragment_masses": masses.astype(np.uint32),
        "tuning_rivals_without_spectra": rivals,
    }
    try:
        folder = repository.extend(source, name, arrays, extension)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    typer.echo(f"Saved {folder}, extending {source} ({_seconds(started)})")


def _formula_candidates(masses: np.ndarray) -> np.ndarray:
    """Each formula's candidates (`candidate_formulas` within `CANDIDATE_FORMULA_PPM`, `CANDIDATE_FORMULAS` at most)."""
    return candidate_formulas(masses, CANDIDATE_FORMULA_PPM, CANDIDATE_FORMULAS)


def _near_wrong(near, catalogue: pd.DataFrame, true_ids: np.ndarray) -> np.ndarray:
    """Each true structure's real near isomers in the catalogue (nearest first, up to 16), -1 past the last."""
    place_of = {key: place for place, key in enumerate(catalogue["inchikey14"])}
    near_keys = near.structures["key"].astype(str).to_numpy()
    real = near.structures["source"].isin(REAL_NEAR_KINDS).to_numpy()
    rivals = near.rivals.sort_values(["true_key", "place"], kind="stable")
    width = int(rivals["place"].max()) + 1 if len(rivals) else 1
    true_place = {int(place): row for row, place in enumerate(true_ids)}
    roles = catalogue["role"].to_numpy()
    found = np.full((len(true_ids), width), -1, dtype=np.int64)
    filled = np.zeros(len(true_ids), dtype=np.int64)
    for true_key, near_row in zip(rivals["true_key"].astype(str), rivals["near"].to_numpy(), strict=True):
        own = place_of.get(true_key)
        row = None if own is None else true_place.get(own)
        if row is None or not real[near_row]:
            continue
        place = place_of.get(near_keys[near_row])
        if place is None or roles[place] == "tuning":
            continue
        found[row, filled[row]] = place
        filled[row] += 1
    return found


def _same_formula_lists(
    catalogue: pd.DataFrame,
    owners: np.ndarray,
    bit_hashes: np.ndarray,
    generator: np.random.Generator,
    width: int,
    member_roles: tuple[str, ...],
    excluded_connectivity: frozenset[str] = frozenset(),
) -> np.ndarray:
    formula_ids = catalogue["formula_id"].to_numpy()
    connectivity = catalogue["connectivity_key"].to_numpy()
    members = np.flatnonzero(catalogue["role"].isin(member_roles).to_numpy())
    if excluded_connectivity:
        members = members[~np.isin(connectivity[members].astype(str), list(excluded_connectivity))]
    by_formula: dict[int, np.ndarray] = {}
    order = members[np.argsort(formula_ids[members], kind="stable")]
    bounds = np.flatnonzero(np.diff(formula_ids[order])) + 1
    for group in np.split(order, bounds):
        if len(group):
            by_formula[int(formula_ids[group[0]])] = group
    found = np.full((len(owners), width), -1, dtype=np.int64)
    for row, owner in enumerate(owners):
        group = by_formula.get(int(formula_ids[owner]))
        if group is None:
            continue
        drawn = group[generator.permutation(len(group))[: 2 * width]] if len(group) > 2 * width else group
        own_key = connectivity[owner]
        kept = [
            place
            for place in drawn
            if place != owner
            and not (own_key and connectivity[place] == own_key)
            and bit_hashes[place] != bit_hashes[owner]
        ][:width]
        found[row, : len(kept)] = kept
    return found


def _mass_lists(catalogue: pd.DataFrame, true_ids: np.ndarray, generator: np.random.Generator) -> np.ndarray:
    """For each true structure, up to `MASS_POOL` database or training structures within `MASS_POOL_PPM` of its mass
    with another formula, drawn at random; -1 past the last."""
    members = np.flatnonzero(catalogue["role"].isin(["training", "database"]).to_numpy())
    masses = catalogue["exact_mass"].to_numpy()
    formula_ids = catalogue["formula_id"].to_numpy()
    order = members[np.argsort(masses[members], kind="stable")]
    sorted_masses = masses[order]
    found = np.full((len(true_ids), MASS_POOL), -1, dtype=np.int64)
    for row, owner in enumerate(true_ids):
        mass = masses[owner]
        low, high = np.searchsorted(
            sorted_masses, [mass * (1 - MASS_POOL_PPM * 1e-6), mass * (1 + MASS_POOL_PPM * 1e-6)]
        )
        window = order[low:high]
        window = window[formula_ids[window] != formula_ids[owner]]
        if len(window) > MASS_POOL:
            window = window[generator.permutation(len(window))[:MASS_POOL]]
        found[row, : len(window)] = window
    return found


def _panel(
    app_settings: AppSettings,
    catalogue: pd.DataFrame,
    bit_starts: np.ndarray,
    bit_indices: np.ndarray,
    formula_id: dict[str, int],
    tuning_ids: np.ndarray,
    count: int,
    workers: int,
    generator: np.random.Generator,
    source: str,
    exam_molecules: int,
    started: float,
):
    """The tuning same-formula panel (section 9): up to `count` tuning structures, none a molecule of a reading cell,
    that a move of the 45 makes from a database or training structure, with the eligible products of their formula
    (their tautomer twins left out) added to the catalogue as `panel`."""
    empty = (
        catalogue,
        bit_starts,
        bit_indices,
        np.zeros(0, np.int64),
        np.zeros(1, np.int64),
        np.zeros(0, np.int64),
    )
    if not count:
        return empty
    from cli.retrieve import _external_structures, validation_splits

    data_repository = CompetitionDataRepository(app_settings.data_dir)
    _, splits, _ = validation_splits(
        data_repository,
        data_repository.read_training_structures(),
        _external_structures(app_settings, True),
        ConnectivityKeyer(),
        READING_CELLS,
        source,
        exam_molecules,
    )
    cell_keys = {key for split in splits for key in split.true_structure_keys.values()}
    from src.joint.repository.rival_table_repository import RivalTableRepository

    _, rival_molecules = RivalTableRepository(app_settings.data_dir).load("rv-tune-v1")
    keyer = ConnectivityKeyer()
    cell_smiles = {text for split in splits for text in split.solution.values()} | set(
        rival_molecules["true_smiles"]
    )
    cell_connectivity = {keyer.key(text) for text in cell_smiles}
    cell_keys |= set(rival_molecules["true_key"].astype(str))
    drawable = catalogue[catalogue["role"].isin(["training", "near", "database", "corpus"])]
    overlap = int(drawable["inchikey14"].isin(cell_keys).sum()) + int(
        drawable["connectivity_key"].isin(cell_connectivity - {None, ""}).sum()
    )
    typer.echo(f"Overlap of the drawable structures with the reading cells' true structures (risk 6): {overlap}")
    if overlap:
        raise typer.BadParameter(f"{overlap} drawable structures are a reading cell's true structure or its twin")
    tuning = catalogue.iloc[tuning_ids]
    allowed = [
        place
        for place, key, connectivity in zip(
            tuning_ids, tuning["inchikey14"], tuning["connectivity_key"], strict=True
        )
        if key not in cell_keys and connectivity not in cell_connectivity
    ]
    tries = np.asarray(allowed)[generator.permutation(len(allowed))][:PANEL_TRIES]
    typer.echo(
        f"Panel: {len(allowed)} tuning structures on no reading cell; trying up to {len(tries)} ({_seconds(started)})"
    )
    parents = catalogue[catalogue["role"].isin(["training", "database"])]
    formula_texts = {place: formula for formula, place in formula_id.items()}
    keys = catalogue["inchikey14"].to_numpy()
    smiles = catalogue["smiles"].to_numpy()
    masses = catalogue["exact_mass"].to_numpy()
    formula_ids = catalogue["formula_id"].to_numpy()
    tasks = [
        (str(keys[place]), str(smiles[place]), float(masses[place]), formula_texts[int(formula_ids[place])])
        for place in tries
    ]
    found: list[tuple[int, list[tuple[str, str]]]] = []
    tried = 0
    with multiprocessing.get_context("fork").Pool(
        workers,
        initializer=_start_panel_worker,
        initargs=(parents["inchikey14"].to_numpy(), parents["smiles"].to_numpy(), parents["exact_mass"].to_numpy()),
    ) as pool:
        for place, result in zip(tries, pool.imap(_panel_products, tasks, chunksize=1), strict=False):
            tried += 1
            if result is not None and result[1]:
                found.append((int(place), result[1]))
            if len(found) >= count:
                pool.terminate()
                break
    typer.echo(f"Panel: {len(found)} tuning structures qualify of {tried} tried ({_seconds(started)})")
    place_of = {key: place for place, key in enumerate(catalogue["inchikey14"])}
    new_keys, new_smiles = [], []
    for _, products in found:
        for key, smiles in products:
            if key not in place_of:
                place_of[key] = len(catalogue) + len(new_keys)
                new_keys.append(key)
                new_smiles.append(smiles)
    described = _describe(new_smiles) if new_smiles else []
    new_bits = [bits if bits is not None else np.zeros(0, dtype=np.uint16) for _, bits in described]
    # A product of a panel structure has its formula: the eligible products were kept by it.
    own_formula = {key: int(formula_ids[place]) for place, products in found for key, _ in products}
    new_formulas = [own_formula[key] for key in new_keys]
    added = pd.DataFrame(
        {
            "inchikey14": new_keys,
            "smiles": new_smiles,
            "role": "panel",
            "formula_id": new_formulas,
            "connectivity_key": "",
            "exact_mass": [0.0] * len(new_keys),
        }
    )
    catalogue = pd.concat([catalogue, added], ignore_index=True)
    lengths = np.array([len(bits) for bits in new_bits], dtype=np.int64)
    bit_starts = np.concatenate([bit_starts, bit_starts[-1] + np.cumsum(lengths)])
    bit_indices = (
        np.concatenate([bit_indices, *[bits.astype(np.int16) for bits in new_bits]]) if new_bits else bit_indices
    )
    panel_ids = np.array([place for place, _ in found], dtype=np.int64)
    product_lists = [[place_of[key] for key, _ in products] for _, products in found]
    panel_starts = np.zeros(len(found) + 1, dtype=np.int64)
    np.cumsum([len(products) for products in product_lists], out=panel_starts[1:])
    panel_products = (
        np.concatenate([np.asarray(p, dtype=np.int64) for p in product_lists]) if found else np.zeros(0, np.int64)
    )
    sizes = np.diff(panel_starts)
    if len(sizes):
        typer.echo(
            f"Panel: {len(found)} structures, eligible products of their formula a structure: median "
            f"{np.median(sizes):.0f}, quartiles {np.quantile(sizes, 0.25):.0f} and {np.quantile(sizes, 0.75):.0f}"
        )
    return catalogue, bit_starts, bit_indices, panel_ids, panel_starts, panel_products


# ---- the training ---------------------------------------------------------------------------------------------------


def _training_spectra(
    app_settings: AppSettings,
    rows_found: TrainingRows,
    config: RoundTripEncoderConfig,
    source: str,
    everything: bool = False,
) -> TrainingSpectra:
    """`pt-fp`'s training spectra (P2's library of its adducts; with `everything` every training spectrum of them,
    the validation structures' included), each with its structure's place in the catalogue (a true or a tuning
    structure; -1 for a held one) and whether it is a public library's. A training spectrum without a valid peak is not
    drawn (review C10); a tuning one is kept for the readings."""
    data_repository = CompetitionDataRepository(app_settings.data_dir)
    if everything:
        training_structures, library_rows = _every_training_row(data_repository, config.reader.adducts)
    else:
        training_structures, library_rows = _training_rows(data_repository, source, config.reader.adducts)
    peak_arrays = training_peak_arrays(data_repository.iter_training_peak_batches(), config.reader, library_rows)
    keys = training_structures[STRUCTURE_KEY].to_numpy()[peak_arrays.rows].astype(str)
    sources = training_structures[SOURCE].to_numpy()[peak_arrays.rows]
    catalogue = rows_found.catalogue
    readable = catalogue["role"].isin(["training", "tuning"]).to_numpy()
    place_of = {key: place for place, key in enumerate(catalogue["inchikey14"]) if readable[place]}
    structures = np.array([place_of.get(key, -1) for key in keys], dtype=np.int64)
    empty = spectra_without_peaks(peak_arrays)
    is_training = np.isin(structures, rows_found.true_ids)
    structures[empty & is_training] = -1
    organizer = {*ORGANIZER_SOURCES, DEFAULT_HELD_OUT_SOURCE}
    typer.echo(
        f"{len(keys)} spectra of pt-fp's adducts: {int((structures >= 0).sum())} of a true or tuning structure, "
        f"{int((empty & is_training).sum())} training spectra without a valid peak left out"
    )
    return TrainingSpectra(
        peak_arrays=peak_arrays, structures=structures, public=~np.isin(sources.astype(str), list(organizer))
    )


# The public libraries that are the organizer's own measurements: their spectra are not a public library's for D_f's
# reading (`TrainingSpectra.public`).
ORGANIZER_SUPPLEMENTS = ("enveda-zenodo",)


def _with_supplement_spectra(
    app_settings: AppSettings,
    rows_found: TrainingRows,
    config: RoundTripEncoderConfig,
    spectra: TrainingSpectra,
    names: tuple[str, ...],
    everything: bool,
) -> tuple[TrainingSpectra, dict]:
    data_dir = app_settings.data_dir
    keys = rows_found.catalogue["inchikey14"].to_numpy().astype(str)
    place_of = {keys[place]: int(place) for place in rows_found.true_ids}
    arrays, structures, public = spectra.peak_arrays, np.asarray(spectra.structures), np.asarray(spectra.public)
    labels = np.full(len(structures), "", dtype=object)
    offset = pq.ParquetFile(CompetitionDataRepository(data_dir).train_path).metadata.num_rows
    counts = {}
    for name in names:
        path = supplement_path(data_dir, name)
        trainable, left_out = trainable_supplement_rows(path, everything)
        library = CompetitionDataRepository(data_dir, training_file=path)
        table = library.read_training_structures()
        found = training_peak_arrays(library.iter_training_peak_batches(), config.reader, trainable)
        found_keys = table[STRUCTURE_KEY].to_numpy()[found.rows].astype(str)
        places = np.array([place_of.get(key, -1) for key in found_keys], dtype=np.int64)
        kept = (places >= 0) & ~spectra_without_peaks(found)
        arrays = appended_peak_arrays(arrays, kept_peak_arrays(found, kept), offset)
        offset += len(table)
        structures = np.concatenate([structures, places[kept]])
        public = np.concatenate([public, np.full(int(kept.sum()), name not in ORGANIZER_SUPPLEMENTS)])
        labels = np.concatenate([labels, np.full(int(kept.sum()), name, dtype=object)])
        counts[name] = {
            "sha256": file_sha256(path),
            "spectra": int(kept.sum()),
            "structures": len(np.unique(places[kept])),
            "of_other_structures": int((places < 0).sum()),
            "without_a_valid_peak": int(((places >= 0) & ~kept).sum()),
            **left_out,
        }
        typer.echo(
            f"Supplement {name}: {counts[name]['spectra']} spectra of {counts[name]['structures']} true structures "
            f"added; {counts[name]['of_other_structures']} of structures the rows do not train on and "
            f"{left_out['left_out_held']} of validation or tuning structures left out"
        )
    found = {"peak_arrays": arrays, "structures": structures, "public": public, "supplement_sources": labels}
    return spectra.model_copy(update=found), counts


class _FormulaShares:
    def __init__(self, shares, formula_texts: np.ndarray, size: int, device: torch.device):
        known = [place for place, text in enumerate(formula_texts) if str(text) in shares.position]
        self.row_of = torch.full((len(formula_texts),), -1, dtype=torch.long, device=device)
        self.row_of[torch.as_tensor(known, dtype=torch.long, device=device)] = torch.arange(
            len(known), device=device
        )
        table = (
            np.stack([shares.shares(str(formula_texts[place]), size) for place in known])
            if known
            else np.zeros((0, size), dtype=np.float32)
        )
        self.table = torch.as_tensor(
            np.concatenate([table, np.full((1, size), np.nan, dtype=np.float32)]), device=device
        )

    def __call__(self, formula_ids: torch.Tensor) -> torch.Tensor:
        rows = self.row_of[formula_ids]
        return self.table[torch.where(rows >= 0, rows, len(self.table) - 1)]


@app.command()
def train(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The network's name (`data/models/round_trip_encoder/NAME/`).")],
    rows_name: Annotated[str, typer.Option("--rows", help="The training rows (`round-trip-encoder rows`).")],
    initialize_from: Annotated[
        str, typer.Option(help="The fingerprint network whose reader E_s starts from.")
    ] = "pt-fp",
    steps: Annotated[int, typer.Option(min=1)] = RoundTripTrainingConfig().steps,
    batch_size: Annotated[int, typer.Option(min=2)] = RoundTripTrainingConfig().batch_size,
    cycle_weight: Annotated[float, typer.Option(min=0.0, help="The cycle's weight; 0 for `rte-a-nocycle`.")] = 0.5,
    telling_weight: Annotated[
        float, typer.Option(min=0.0, help="ALPHA of D_fp's telling weight (section 1.3).")
    ] = 0.0,
    formula_bit_shares: Annotated[
        str | None, typer.Option(help="With --telling-weight: the formula bit shares (vt0-train2).")
    ] = None,
    seed: Annotated[int, typer.Option(help="The seed of the weights and the steps' draws.")] = 0,
    chunk_minutes: Annotated[
        float | None, typer.Option(min=1.0, help="End this chunk after this many minutes, once a job waits.")
    ] = None,
    gpu_lock_path: Annotated[
        Path | None, typer.Option("--gpu-lock", help="The machine's GPU lock (flock).")
    ] = None,
    peak_arrays_on_cpu: Annotated[
        bool, typer.Option(help="Store the static peak arrays on CPU and transfer only the rows used by the card.")
    ] = False,
    checkpoint_reader_activations: Annotated[
        bool, typer.Option(help="Recompute spectrum reader activations during backward, preserving dropout draws.")
    ] = False,
    resume: Annotated[bool, typer.Option(help="Go on from the run's last checkpoint.")] = False,
    stop_at: Annotated[
        int | None, typer.Option(min=1, help="End at this step with a checkpoint (a smoke).")
    ] = None,
    everything: Annotated[
        bool,
        typer.Option(
            "--everything",
            help="The Kaggle refit: ROWS built with --everything, every training spectrum, E_s from a reader trained on everything (--initialize-from pt-fp-all), the last step's weights. For Kaggle only: every local reading refuses the network.",
        ),
    ] = False,
    keep: Annotated[
        str, typer.Option(help="The run's network: the last step's weights (part 1b) or the best tuning step's.")
    ] = "last",
    reader_learning_rate: Annotated[
        float, typer.Option(min=0.0, help="E_s's reader's rate; 0 leaves its weights fixed (`rte-1b-reader0`).")
    ] = RoundTripTrainingConfig().learning_rate_reader,
    structure_side: Annotated[
        str, typer.Option(help="E_c's joined part: two layers (part 1) or one linear layer (`rte-1b-lin`).")
    ] = "layers",
    structure_side_from: Annotated[
        str | None,
        typer.Option(help="E_c, D_fp and D_f from this network (`train-structures`), fixed (`rte-1b-fixed`)."),
    ] = None,
    fragment_leg: Annotated[
        bool, typer.Option("--fragment-leg", help="The fragment leg of section 12.5 (extended rows).")
    ] = False,
    fragment_bonds: Annotated[
        int,
        typer.Option(
            min=1,
            max=2,
            help="The leg's fragments by one broken bond (part 1b) or by one and two (`rte-1b-all-b2`; rows with "
            "two-bond fragments, `rows-two-bonds`).",
        ),
    ] = 1,
    fragment_input: Annotated[
        bool,
        typer.Option(
            "--fragment-input",
            help="The joint embedding (`rte2-joint`): E_c reads each structure's one-bond fragments into z' beside "
            "its bits and formula (extended rows; no cycle).",
        ),
    ] = False,
    with_rows: Annotated[
        bool,
        typer.Option(
            "--with-rows",
            help="Part 2 (section 6.9): the rows of ROWS (`rows-derivatives`) as wrong structures level with the real "
            "ones (8 near isomers, 4 of the formula, 4 of the mass, then up to 12 + 4 rows), half the structure-only "
            "examples rows, and the mask of identical inputs.",
        ),
    ] = False,
    loss_log_every: Annotated[
        int,
        typer.Option(
            min=0,
            help="Keep and log each loss's mean over every this many steps (the screen of this model); 0 keeps none.",
        ),
    ] = 0,
    evaluate_every: Annotated[
        int, typer.Option(min=1, help="The tuning readings (the held-out curve) every this many steps.")
    ] = RoundTripTrainingConfig().evaluate_every,
    tuning_sample_seed: Annotated[
        int | None,
        typer.Option(
            help="Draw the readings' tuning spectra by this seed and not the run's, so that two seeds of a recipe are "
            "read on the same spectra (with --keep last)."
        ),
    ] = None,
    identity_temperature: Annotated[
        float,
        typer.Option(min=0.001, help="The identity loss's temperature (the score's cosine is divided by it)."),
    ] = RoundTripEncoderConfig().identity_temperature,
    embedding_size: Annotated[int, typer.Option(min=2, help="The length of z and z'.")] = (
        RoundTripEncoderConfig().embedding_size
    ),
    reader_extra_layers: Annotated[
        int,
        typer.Option(
            min=0, help="Transformer layers added to E_s after pt-fp's own, each the identity at its start."
        ),
    ] = 0,
    reader_peaks: Annotated[
        int | None,
        typer.Option(
            min=1, help="Number of the tallest cleaned peaks E_s reads; by default the initializer's count."
        ),
    ] = None,
    reader_peak_context: Annotated[
        bool, typer.Option(help="Add a zero-start projection of adjacent peak mass gaps and relative heights.")
    ] = False,
    fingerprint_weight: Annotated[float, typer.Option(min=0.0, help="D_fp's loss's weight.")] = (
        RoundTripTrainingConfig().fingerprint_weight
    ),
    formula_weight: Annotated[float, typer.Option(min=0.0, help="D_f's loss's weight.")] = (
        RoundTripTrainingConfig().formula_weight
    ),
    peak_reconstruction_weight: Annotated[
        float, typer.Option(min=0.0, help="Auxiliary nominal fragment reconstruction from z, zero disables it.")
    ] = 0.0,
    peak_reconstruction_loss: Annotated[
        str, typer.Option(help="Auxiliary loss: cosine or cross-entropy (scaled by the uniform loss).")
    ] = "cosine",
    peak_reconstruction_pairs: Annotated[
        Path | None,
        typer.Option(
            help="Vetted paired-scan NPZ and sibling manifest. Use fit pairs; otherwise target the source scan."
        ),
    ] = None,
    round_trip_weight: Annotated[
        float, typer.Option(min=0.0, help="The structure round trip's weight (0 with --structure-side-from).")
    ] = RoundTripTrainingConfig().round_trip_weight,
    fragment_tolerance_ppm: Annotated[
        float, typer.Option(min=0.1, help="The leg: a peak matches a fragment ion within this, or the floor.")
    ] = RoundTripEncoderConfig().fragment_tolerance_ppm,
    fragment_tolerance_floor: Annotated[
        float, typer.Option(min=0.0, help="The leg's tolerance in Da, where it is the larger of the two.")
    ] = RoundTripEncoderConfig().fragment_tolerance_floor,
    formula_wrong: Annotated[
        int | None,
        typer.Option(min=0, help="Real structures of the formula drawn at random (8; part 2 sets its own)."),
    ] = None,
    mass_wrong: Annotated[
        int | None,
        typer.Option(min=0, help="Structures of the mass with another formula (8; part 2 sets its own)."),
    ] = None,
    domain_shares: Annotated[
        str | None,
        typer.Option(
            help="A balanced draw: each chemistry domain's share of a step's examples, its structures drawn evenly within it, as `natural-product=0.34,organizer=0.33,other-public=0.33`."
        ),
    ] = None,
    source_shares: Annotated[
        str | None,
        typer.Option(
            help="A share of a step's examples drawn from one source's spectra alone, as "
            "`enveda-np-examples=0.05` (the Kaggle refit's weight on the 250 examples' timsTOF scans)."
        ),
    ] = None,
    supplement: Annotated[
        list[str] | None,
        typer.Option(
            help="Also train on a public library's spectra of the rows' true structures, as `build_public_sources references` built them (`enveda-zenodo`; repeat or comma-separate for several). No structure is added and no spectrum of a held structure is read."
        ),
    ] = None,
    source: Annotated[str, typer.Option(help="The source of the validation molecules.")] = DEFAULT_HELD_OUT_SOURCE,
) -> None:
    if keep not in KEEP_RULES or structure_side not in STRUCTURE_SIDES:
        raise typer.BadParameter(f"--keep is one of {KEEP_RULES}; --structure-side one of {STRUCTURE_SIDES}")
    if peak_reconstruction_loss not in ("cosine", "cross-entropy"):
        raise typer.BadParameter("--peak-reconstruction-loss is cosine or cross-entropy")
    if peak_reconstruction_weight == 0 and (peak_reconstruction_loss != "cosine" or peak_reconstruction_pairs):
        raise typer.BadParameter("peak reconstruction options require --peak-reconstruction-weight above zero")
    app_settings: AppSettings = ctx.obj
    data_dir = app_settings.data_dir
    started = time.perf_counter()
    rows_repository = TrainingRowsRepository(data_dir)
    rows_found = rows_repository.load(rows_name)
    if (fragment_leg or fragment_input) and rows_found.fragment_starts is None:
        raise typer.BadParameter(f"the catalogue's fragments are read: {rows_name} is not extended")
    if fragment_bonds == 2 and (not fragment_leg or fragment_input or rows_found.two_bond_starts is None):
        raise typer.BadParameter(
            f"--fragment-bonds 2 is the leg's (--fragment-leg, no --fragment-input) on rows with two-bond fragments "
            f"(rows-two-bonds): not {rows_name}"
        )
    if with_rows and not rows_found.with_rows:
        raise typer.BadParameter(f"--with-rows draws part 2's rows: {rows_name} holds none (rows-derivatives)")
    if fragment_input and cycle_weight > 0:
        raise typer.BadParameter("--fragment-input trains without the cycle: --cycle-weight 0")
    if with_rows and (formula_wrong is not None or mass_wrong is not None):
        raise typer.BadParameter("--with-rows sets its own wrong structures (8 near, 4 and 4, then the rows)")
    if structure_side_from is not None and round_trip_weight != RoundTripTrainingConfig().round_trip_weight:
        raise typer.BadParameter("--structure-side-from learns no structure round trip: leave --round-trip-weight")
    models = FingerprintModelRepository(data_dir)
    refusal = everything_refusal(
        everything,
        rows_name,
        bool(rows_found.manifest.get("everything", False)),
        initialize_from,
        models.trained_on_everything(initialize_from),
        keep,
        structure_side_from,
    )
    if refusal is not None:
        raise typer.BadParameter(refusal)
    if everything:
        typer.echo("--everything: the validation and tuning structures are trained on too; for Kaggle only")
    reader_network = models.load(initialize_from, torch.device("cpu"), local_scoring=not everything)
    reader_config = reader_network.config.model_copy(update={"separation_head": False})
    if reader_peaks is not None:
        transformer = reader_config.peak_transformer
        if transformer is None:
            raise typer.BadParameter("--reader-peaks needs a peak-transformer initializer")
        cap = reader_config.preprocessing.max_peaks
        if reader_peaks > cap:
            raise typer.BadParameter(
                f"--reader-peaks {reader_peaks} exceeds the initializer's preprocessing cap {cap}"
            )
        reader_config = reader_config.model_copy(
            update={"peak_transformer": transformer.model_copy(update={"peaks": reader_peaks})}
        )
    network_config = RoundTripEncoderConfig(
        reader=reader_config,
        structure_side=structure_side,
        fragment_leg=fragment_leg,
        fragment_input=fragment_input,
        fragment_bonds=fragment_bonds,
        identity_temperature=identity_temperature,
        embedding_size=embedding_size,
        reader_extra_layers=reader_extra_layers,
        reader_peak_context=reader_peak_context,
        fragment_tolerance_ppm=fragment_tolerance_ppm,
        fragment_tolerance_floor=fragment_tolerance_floor,
    )
    structure_state, structure_source = None, None
    if structure_side_from is not None:
        structure_state, structure_source = _structure_part(data_dir, structure_side_from, network_config)
    training_config = RoundTripTrainingConfig(
        steps=steps,
        batch_size=batch_size,
        cycle_weight=cycle_weight,
        telling_weight=telling_weight,
        formula_bit_shares=formula_bit_shares,
        seed=seed,
        keep=keep,
        learning_rate_reader=reader_learning_rate,
        fixed_structure_side=structure_side_from is not None,
        round_trip_weight=0.0 if structure_side_from is not None else round_trip_weight,
        fingerprint_weight=fingerprint_weight,
        formula_weight=formula_weight,
        peak_reconstruction_weight=peak_reconstruction_weight,
        peak_reconstruction_loss=peak_reconstruction_loss,
        evaluate_every=evaluate_every,
        domain_shares=parsed_shares(domain_shares),
        source_shares=parsed_shares(source_shares),
        **(
            {"with_rows": True, "mask_identical_inputs": True, "near_wrong": 8, "formula_wrong": 4, "mass_wrong": 4}
            if with_rows
            else {
                name: count
                for name, count in (("formula_wrong", formula_wrong), ("mass_wrong", mass_wrong))
                if count is not None
            }
        ),
    )
    spectra = _training_spectra(app_settings, rows_found, network_config, source, everything)
    supplement_counts = None
    if supplement:
        if peak_reconstruction_pairs is not None:
            raise typer.BadParameter("--supplement adds spectra the peak pairs do not cover")
        try:
            spectra, supplement_counts = _with_supplement_spectra(
                app_settings, rows_found, network_config, spectra, supplement_names(supplement), everything
            )
        except (FileNotFoundError, ValueError) as error:
            raise typer.BadParameter(str(error), param_hint="--supplement") from error
    spectra, natural_tables = _with_domains(app_settings, rows_found, spectra, training_config)
    peak_pair_record = None
    if peak_reconstruction_pairs is not None:
        try:
            partners, peak_pair_record = read_peak_pairs(
                peak_reconstruction_pairs,
                CompetitionDataRepository(data_dir).train_path,
                spectra.peak_arrays,
                spectra.structures,
                rows_found,
            )
        except (OSError, KeyError, ValueError) as error:
            raise typer.BadParameter(str(error), param_hint="--peak-reconstruction-pairs") from error
        spectra = spectra.model_copy(update={"peak_partners": partners})
        typer.echo(
            f"Independent fit peak pairs: {peak_pair_record['used_pairs']} of {peak_pair_record['fit_pairs']}"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shares = None
    if telling_weight > 0:
        shares = _FormulaShares(
            FormulaBitShareRepository(data_dir).load(formula_bit_shares),
            rows_found.formula_texts,
            network_config.fingerprint_size,
            device,
        )
    identity = {
        "rows": f"{rows_name}:{rows_repository.content_hash(rows_name)}",
        "held_rows": rows_found.manifest["held_rows"],
        "inputs": rows_found.manifest["inputs"],
        "initialized_from": {"name": initialize_from, "weights_hash": models.weights_hash(initialize_from)},
        "formula_bit_shares": formula_bit_shares,
    }
    if structure_source is not None:
        identity["structure_side_from"] = structure_source
    if peak_pair_record is not None:
        identity["peak_reconstruction_pairs"] = peak_pair_record
    if everything:
        identity["everything"] = True
    if training_config.balanced_draw:
        identity["natural_product_tables"] = natural_tables
    if supplement_counts is not None:
        identity["supplements"] = supplement_counts
    typer.echo(f"Data read in {_seconds(started)}; training on {device}")
    checkpoints = RoundTripEncoderRepository(data_dir).checkpoints(name)
    if resume and not checkpoints.exists():
        typer.echo(f"No checkpoint yet in {checkpoints.directory}; starting fresh (idempotent --resume)")
        resume = False
    if tuning_sample_seed is not None and keep != "last":
        raise typer.BadParameter("--tuning-sample-seed reads another draw of the tuning spectra: with --keep last")
    trainer = RoundTripEncoderTrainer(
        network_config,
        training_config,
        device,
        checkpoints,
        loss_log_every,
        tuning_sample_seed,
        peak_arrays_on_cpu=peak_arrays_on_cpu,
        checkpoint_reader_activations=checkpoint_reader_activations,
    )
    try:
        with gpu_lock(gpu_lock_path):
            network, measurements = trainer.train(
                rows_found,
                spectra,
                identity,
                reader_state=reader_network.state_dict(),
                formula_shares=shares,
                structure_state=structure_state,
                resume=resume,
                stop_after_minutes=chunk_minutes,
                others_waiting=None,
                stop_at=stop_at,
            )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    if trainer.chunk_ended:
        typer.echo(f"The chunk ended at step {trainer.last_step}, in {_seconds(started)}: resume with --resume")
        raise typer.Exit(CHUNK_ENDED)
    if trainer.stopped:
        typer.echo(
            f"Stopped at step {trainer.last_step} with a checkpoint, in {_seconds(started)}: --resume goes on"
        )
        return
    directory = RoundTripEncoderRepository(data_dir).save(
        name,
        network,
        training_config,
        measurements,
        {
            "kept_step": trainer.kept_step,
            "identity": identity,
            "rows_name": rows_name,
            "code": code_version(ROOT_DIR),
            **({"loss_curve": trainer.loss_curve} if trainer.loss_curve else {}),
        },
        trained_on_everything=everything,
    )
    typer.echo(
        f"Saved {directory}: the weights of step {trainer.kept_step}, in {_seconds(started)}"
        + (": trained on everything, for Kaggle only" if everything else "")
    )


def parsed_shares(text: str | None) -> dict[str, float] | None:
    """`a=0.5,b=0.5` as {"a": 0.5, "b": 0.5}; None for no text. Example: `enveda-np-examples=0.05`."""
    if text is None:
        return None
    try:
        return {name.strip(): float(share) for name, share in (part.split("=", 1) for part in text.split(","))}
    except ValueError as error:
        raise typer.BadParameter(f"shares are written NAME=SHARE,NAME=SHARE: {text!r}") from error


def _with_domains(
    app_settings: AppSettings, rows_found: TrainingRows, spectra: TrainingSpectra, training: RoundTripTrainingConfig
) -> tuple[TrainingSpectra, dict | None]:
    """`spectra` with each spectrum's chemistry domain as its reading group (`src/spectra/chemistry_domain.py`), and,
    for a training whose settings name a balance, each spectrum's share of a step's examples
    (`balanced_draw_shares`); and the natural-product tables' hashes. Without the two tables the spectra are left as
    they are, and a balance is refused."""
    data_dir = app_settings.data_dir
    try:
        natural = NaturalProductKeysRepository(data_dir).load()
    except FileNotFoundError as error:
        if training.balanced_draw:
            raise typer.BadParameter(f"a balanced draw reads the chemistry domains: {error}") from error
        return spectra, None
    training_structures = CompetitionDataRepository(data_dir).read_training_structures()
    keys, sources = training_structures[STRUCTURE_KEY], training_structures[SOURCE]
    rows, structures = spectra.peak_arrays.rows, np.asarray(spectra.structures)
    # A supplement's spectra lie past the training file's rows: each has its structure's domain and its library's
    # name as its source.
    own = rows < len(sources)
    try:
        domains = supplemented_labels(
            chemistry_domains(keys, sources, natural.keys(), ORGANIZER_SOURCES), rows, structures
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    spectrum_sources = np.empty(len(rows), dtype=object)
    spectrum_sources[own] = sources.to_numpy()[rows[own]]
    if not own.all():
        spectrum_sources[~own] = np.asarray(spectra.supplement_sources, dtype=object)[~own]
    found = {"reading_groups": domains}
    if training.balanced_draw:
        places = np.where(np.isin(structures, rows_found.true_ids), structures, -1)
        try:
            found["draw_shares"] = balanced_draw_shares(
                places,
                domains,
                training.domain_shares,
                spectrum_sources,
                training.source_shares,
            )
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
        table = mix_table(pd.DataFrame({"domain": domains[places >= 0]}), places[places >= 0], ["domain"])
        typer.echo("A balanced draw; the even draw would give:\n" + table.round(4).to_string(index=False))
    return spectra.model_copy(update=found), natural.hashes


def everything_refusal(
    everything: bool,
    rows_name: str,
    rows_everything: bool,
    reader_name: str,
    reader_everything: bool,
    keep: str,
    structure_side_from: str | None,
) -> str | None:
    if rows_everything and not everything:
        return (
            f"{rows_name} was built with --everything (the validation and tuning structures are true structures in "
            "it): only a training with --everything reads it"
        )
    if reader_everything and not everything:
        return f"--initialize-from {reader_name} was trained on everything: it starts only a training with --everything"
    if not everything:
        return None
    if not rows_everything:
        return f"--everything trains on rows built with --everything: {rows_name} holds the held set out"
    if not reader_everything:
        return f"--everything starts E_s from a reader trained on everything (pt-fp-all), not {reader_name}"
    if keep != "last":
        return "--everything sets nothing aside to choose a step by: --keep last"
    if structure_side_from is not None:
        return "--everything takes no --structure-side-from: no stage S network is trained on everything"
    return None


def _structure_part(data_dir: Path, name: str, network_config: RoundTripEncoderConfig) -> tuple[dict, dict]:
    """The weights of E_c, D_fp and D_f of the network `name` and its name and weights' hash for the run's identity;
    refused when its shape differs from `network_config`'s or it is not stage S's or a trained network."""
    repository = RoundTripEncoderRepository(data_dir)
    source = repository.load(name, torch.device("cpu"), local_scoring=True, structure_part=True)
    differing = [
        field for field in STRUCTURE_PART_FIELDS if getattr(source.config, field) != getattr(network_config, field)
    ]
    if source.config.fingerprint_size != network_config.fingerprint_size:
        differing.append("fingerprint_size")
    if differing:
        raise typer.BadParameter(f"{name}'s structure side has another {', '.join(differing)}")
    weights_hash = repository.description(name)[WEIGHTS_HASH_KEY]
    return source.state_dict(), {"name": name, "weights_hash": weights_hash}


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
