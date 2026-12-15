"""CASMI rte simulated."""

import hashlib
import time
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import torch
import typer

from cli.decoder_reading import CHUNK_ENDED, gpu_lock
from cli.fingerprint_synthetic import _joined_pairs
from cli.round_trip_encoder import (
    FORMULA_POOL,
    _mass_lists,
    _same_formula_lists,
    _training_spectra,
    _with_domains,
    _with_supplement_spectra,
    parsed_shares,
)
from src.candidates.derivative_fragments import sparse_fragments
from src.chem.adduct import TEST_ADDUCTS
from src.chem.fingerprint import StructureFingerprinter
from src.common.code_version import code_version
from src.common.log import configure_logging
from src.common.paths import ROOT_DIR
from src.common.settings import AppSettings
from src.evaluation.b_panel import FOLDS, panel_fold
from src.evaluation.public_references import supplement_names
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE
from src.fingerprint.repository.synthetic_pairs_repository import SyntheticPairsRepository
from src.fingerprint.synthetic_pairs import SyntheticPairs, dense_pairs
from src.forward.condition_grid import GRIDS
from src.forward.datamodels import Exposure, RecordState
from src.forward.record_maker import KEPT_IONS
from src.forward.repository.fragment_generator_repository import FragmentGeneratorRepository, selection_keys
from src.forward.repository.synthetic_record_repository import SyntheticRecordRepository
from src.round_trip_encoder.added_structures import addable, with_added_structures, with_true_structures
from src.round_trip_encoder.datamodels import HeldSet, RoundTripTrainingConfig, TrainingRows
from src.round_trip_encoder.repository.held_rows_repository import HeldRowsRepository
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.repository.training_rows_repository import TrainingRowsRepository
from src.round_trip_encoder.simulated_examples import SimulatedSpectra, shuffled_rows
from src.round_trip_encoder.trainer import RoundTripEncoderTrainer, TrainingSpectra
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

# The catalogue roles a strict simulated structure may hold: a real structure without a training spectrum, never a
# tuning structure (the rows hold no validation structure, tautomer twin or one-move product of one in these roles).
SIMULATED_ROLES = ("near", "database")

# simulated too. They enter the catalogue in memory under this role, which no list draws as a wrong structure or a
# structure-only example; the runs that read them are named with the suffix.
DATABASE_WORLD_ROLE = "simulated-only"
DATABASE_WORLD_SUFFIX = "-dbw"
VALIDATION_KIND = "validation"
# Arm F1's fold proof: the examples of the other folds become true structures under this role, with their scans.
FOLD_ROLE = "added-true"


@app.callback()
def rte_simulated() -> None:
    pass


def simulated_places(catalogue_keys: np.ndarray, roles: np.ndarray, natural_keys: frozenset[str]) -> np.ndarray:
    """The catalogue places a strict fine-tune may simulate: structures of `SIMULATED_ROLES` whose key a
    natural-product table holds.

    Example: keys (A, B, C) of roles (near, tuning, database) with A and B natural products give place 0 alone: B is
    a tuning structure and C is in no natural-product table."""
    allowed = np.isin(np.asarray(roles).astype(str), SIMULATED_ROLES)
    natural = np.fromiter(
        (str(key) in natural_keys for key in catalogue_keys), dtype=bool, count=len(catalogue_keys)
    )
    return np.flatnonzero(allowed & natural)


def simulated_structures(catalogue: pd.DataFrame, natural_keys: frozenset[str]) -> pd.DataFrame:
    """The structures a strict fine-tune simulates, as `forward synthesize --from file:` reads them: `inchikey14` and
    `normalized_smiles` of the catalogue places `simulated_places` gives, each key once, in the catalogue's order.

    Example: keys (A, B, C) of roles (near, tuning, database), all natural products, give A and C with their SMILES."""
    keys = catalogue["inchikey14"].to_numpy().astype(str)
    places = simulated_places(keys, catalogue["role"].to_numpy(), natural_keys)
    found = pd.DataFrame({STRUCTURE_KEY: keys[places], SMILES: catalogue["smiles"].to_numpy().astype(str)[places]})
    return found.drop_duplicates(STRUCTURE_KEY, ignore_index=True)


@app.command()
def structures(
    rows_name: Annotated[str, typer.Argument(help="The training rows whose catalogue names the structures.")],
    output: Annotated[Path, typer.Argument(help="The parquet file written: inchikey14 and normalized_smiles.")],
    database_world: Annotated[
        bool,
        typer.Option(
            "--database-world",
            help="The 250 examples of the rows' held set instead, for the database-world reading's simulation.",
        ),
    ] = False,
) -> None:
    data_dir = AppSettings().data_dir
    if output.exists():
        raise typer.BadParameter(f"{output} exists: a structure file is written once")
    rows_found = TrainingRowsRepository(data_dir).load(rows_name)
    if database_world:
        found = _validation_structures(data_dir, rows_found).rename(columns={"smiles": SMILES})[
            [STRUCTURE_KEY, SMILES]
        ]
    else:
        found = simulated_structures(rows_found.catalogue, NaturalProductKeysRepository(data_dir).load().keys())
    output.parent.mkdir(parents=True, exist_ok=True)
    found.to_parquet(output, index=False)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    typer.echo(f"Wrote {output}: {len(found)} structures of {rows_name}; sha256 {digest}")


def step_sizes(batch: int, share: float, on_top: bool) -> tuple[int, float]:
    """A fine-tune's batch and simulated share. Arm S1 (ON_TOP false): the simulated examples are SHARE of the
    recipe's BATCH, the measured ones the rest. Arm S1b (ON_TOP true): the recipe's BATCH of measured examples stays
    whole, drawn as the measured-alone fine-tune draws them, and round(BATCH x SHARE) simulated examples are added.

    Example: (512, 0.5, False) gives (512, 0.5), 256 measured and 256 simulated; (512, 0.5, True) gives (768, 1/3),
    512 measured and 256 simulated."""
    if not on_top:
        return batch, share
    added = round(batch * share)
    return batch + added, added / (batch + added)


def unseen_records(exposures: np.ndarray) -> np.ndarray:
    """Which records a simulated set may keep: those whose structure the generator neither trained on nor was chosen
    on (`Exposure.UNSEEN`). A structure of the generator's held-out lists is chosen on (`Exposure.SELECTION`): its
    measured spectra picked the generator's recipe and weights, so a spectrum simulated for it is left out too.

    Example: exposures (0, 1, 2) give (True, False, False)."""
    return np.asarray(exposures) == int(Exposure.UNSEEN)


def held_overlap(keys: np.ndarray, catalogue: pd.DataFrame, held: HeldSet) -> dict[str, int]:
    """How many of the simulated structures `keys` the rows' held set names: by structure key, by connectivity key (a
    stereo form or tautomer twin under another key) and as a one-move product. A strict set holds none.

    Example: a key whose catalogue connectivity key is a tuning structure's counts once under connectivity keys."""
    keys = pd.Index(np.asarray(keys).astype(str))
    connectivity = catalogue.drop_duplicates("inchikey14").set_index("inchikey14")["connectivity_key"].reindex(keys)
    products = {str(key) for key in held.product_keys}
    return {
        "held_structure_keys": int(keys.isin(held.structure_keys()).sum()),
        "held_connectivity_keys": int(connectivity.isin(held.connectivity_keys()).sum()),
        "held_one_move_products": int(keys.isin(products).sum()),
    }


@app.command()
def pairs(
    rows_name: Annotated[str, typer.Argument(help="The training rows whose catalogue names the structures.")],
    name: Annotated[str, typer.Argument(help="The pairs' name (data/fingerprint/synthetic/NAME/pairs).")],
    store: Annotated[str, typer.Option(help="The record store read (`forward synthesize`).")],
    table: Annotated[str, typer.Option(help="The store's table read.")] = "held",
    limit: Annotated[
        int | None, typer.Option(min=2, help="Keep this many structures drawn at random (a plumbing run).")
    ] = None,
    seed: Annotated[int, typer.Option(help="The seed of --limit's draw.")] = 0,
    database_world: Annotated[
        bool,
        typer.Option(
            "--database-world",
            help="The pairs of the database-world reading: the 250 examples' own structures (the rows' held set), "
            "never their measured spectra. NAME ends with -dbw.",
        ),
    ] = False,
) -> None:
    app_settings = AppSettings()
    data_dir = app_settings.data_dir
    started = time.perf_counter()
    repository = SyntheticPairsRepository(data_dir)
    if repository.has_pairs(name):
        raise typer.BadParameter(f"the pairs {name!r} exist: pairs are written once")
    if database_world != name.endswith(DATABASE_WORLD_SUFFIX):
        raise typer.BadParameter(f"database-world pairs, and only they, are named with {DATABASE_WORLD_SUFFIX}")
    rows_repository = TrainingRowsRepository(data_dir)
    rows_found = rows_repository.load(rows_name)
    catalogue = rows_found.catalogue
    natural = NaturalProductKeysRepository(data_dir).load()
    if database_world:
        wanted = set(_validation_structures(data_dir, rows_found)["inchikey14"])
        typer.echo(f"{rows_name}: the {len(wanted)} examples of its held set, for the database-world reading")
    else:
        keys = catalogue["inchikey14"].to_numpy().astype(str)
        places = simulated_places(keys, catalogue["role"].to_numpy(), natural.keys())
        wanted = set(keys[places])
        typer.echo(f"{rows_name}: {len(wanted)} natural products without a measured spectrum ({_seconds(started)})")
    record_repository = SyntheticRecordRepository(data_dir)
    records = record_repository.store(store, local_scoring=True)
    grid = GRIDS[records.grid_name]
    if any(abs(TEST_ADDUCTS[adduct].charge) != 1 for adduct in grid.adducts):
        raise typer.BadParameter("the pairs' precursors are made for singly charged adducts")
    shifts = [TEST_ADDUCTS[adduct].mass_shift for adduct in grid.adducts]
    parts = []
    counts = {
        "records_read": 0,
        "of_a_wanted_structure": 0,
        "not_ok": 0,
        "trained": 0,
        "chosen_on": 0,
        "without_ions": 0,
    }
    for batch in records.shards(table):
        counts["records_read"] += len(batch)
        asked = np.fromiter((str(key) in wanted for key in batch.structure_keys), dtype=bool, count=len(batch))
        if not asked.any():
            continue
        mzs, roots, precursors, bit_starts, bit_indices = dense_pairs(
            batch.structure_keys,
            batch.exact_masses,
            batch.mzs,
            batch.shares,
            batch.ion_offsets,
            batch.bits,
            batch.bit_offsets,
            shifts,
            KEPT_IONS,
        )
        ok = batch.states == int(RecordState.OK)
        unseen = unseen_records(batch.exposures)
        trained = np.asarray(batch.exposures) == int(Exposure.TRAINED)
        with_ions = np.stack([np.diff(offsets) > 0 for offsets in batch.ion_offsets], axis=1).all(axis=1)
        kept = asked & ok & unseen & with_ions
        counts["of_a_wanted_structure"] += int(asked.sum())
        counts["not_ok"] += int((asked & ~ok).sum())
        counts["trained"] += int((asked & ok & trained).sum())
        counts["chosen_on"] += int((asked & ok & ~unseen & ~trained).sum())
        counts["without_ions"] += int((asked & ok & unseen & ~with_ions).sum())
        kept_rows = np.flatnonzero(kept)
        kept_starts = np.zeros(len(kept_rows) + 1, dtype=np.int64)
        np.cumsum(np.diff(bit_starts)[kept_rows], out=kept_starts[1:])
        kept_bits = np.concatenate(
            [bit_indices[bit_starts[row] : bit_starts[row + 1]] for row in kept_rows]
            or [np.zeros(0, dtype=np.int16)]
        )
        parts.append((batch.structure_keys[kept], mzs[kept], roots[kept], precursors[kept], kept_starts, kept_bits))
        typer.echo(f"  shard: {len(batch)} records, {len(kept_rows)} kept ({_seconds(started)})")
    if not parts:
        raise typer.BadParameter(f"{store}/{table} holds no record of a wanted structure")
    weights = np.ones((len(grid.adducts), len(grid.settings)))
    found = _joined_pairs(parts, grid.adducts, weights)
    found = _once_a_structure(found)
    if limit is not None and limit < len(found):
        found = _rows_of(found, np.sort(np.random.default_rng(seed).permutation(len(found))[:limit]))
    found_keys = found.keys.astype(str)
    held_lists = selection_keys(FragmentGeneratorRepository(data_dir).description(records.manifest["generator"]))
    checks = {"in_the_generators_held_lists": sum(key in held_lists for key in found_keys)}
    if not database_world:
        held = HeldRowsRepository(data_dir).held_set(rows_found.manifest["held_rows"])
        checks |= held_overlap(found_keys, catalogue, held)
    typer.echo(f"Checks, each 0 for a strict set: {checks}")
    if any(checks.values()):
        raise typer.BadParameter(f"the pairs would hold structures they must not: {checks}; nothing written")
    about = {
        "entry": "EXP-rte-retrain",
        "arm": "S1",
        "rows": f"{rows_name}:{rows_repository.content_hash(rows_name)}",
        "store": store,
        "store_sha256": record_repository.content_hash(store),
        "generator": records.manifest["generator"],
        "grid": grid.name,
        "table": table,
        "roles": [DATABASE_WORLD_ROLE] if database_world else list(SIMULATED_ROLES),
        "database_world": database_world,
        "natural_product_tables": natural.hashes,
        "wanted": len(wanted),
        **counts,
        "checks": checks,
        "limit": limit,
        "seed": seed,
        "kept": len(found),
        "code": code_version(ROOT_DIR),
        "seconds": round(time.perf_counter() - started),
    }
    directory = repository.save_pairs(name, found, about)
    typer.echo(
        f"Saved {directory}: {len(found)} structures of {len(wanted)} wanted; {counts} ({_seconds(started)})"
    )


def _rows_of(pairs: SyntheticPairs, rows: np.ndarray) -> SyntheticPairs:
    """`pairs` cut to `rows`, in their order."""
    starts, counts = pairs.bit_starts[rows], np.diff(pairs.bit_starts)[rows]
    new_starts = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum(counts, out=new_starts[1:])
    bits = np.concatenate(
        [pairs.bit_indices[start : start + count] for start, count in zip(starts, counts, strict=True)]
        or [np.zeros(0, dtype=np.int16)]
    )
    return SyntheticPairs(
        keys=pairs.keys[rows],
        mzs=pairs.mzs[rows],
        roots=pairs.roots[rows],
        precursor_mzs=pairs.precursor_mzs[rows],
        bit_starts=new_starts,
        bit_indices=bits.astype(np.int16),
        adducts=pairs.adducts,
        condition_weights=pairs.condition_weights,
    )


def _once_a_structure(pairs: SyntheticPairs) -> SyntheticPairs:
    """`pairs` with each structure key once: its first record (a table may hold a structure from two sources)."""
    _, first = np.unique(pairs.keys.astype(str), return_index=True)
    return pairs if len(first) == len(pairs) else _rows_of(pairs, np.sort(first))


def _validation_structures(data_dir: Path, rows: TrainingRows) -> pd.DataFrame:
    """The validation structures of the rows' held set (the 250 examples): `inchikey14`, `smiles`,
    `connectivity_key`, `formula`."""
    held = HeldRowsRepository(data_dir).held_set(rows.manifest["held_rows"]).structures
    return held[held["kind"].astype(str) == VALIDATION_KIND].drop(columns="kind").reset_index(drop=True)


def _joined(first: SyntheticPairs, second: SyntheticPairs) -> SyntheticPairs:
    """`second`'s structures after `first`'s: the same adducts and condition weights."""
    if first.adducts != second.adducts or not np.array_equal(first.condition_weights, second.condition_weights):
        raise ValueError("pairs of two grids are not joined: make both from stores of one grid")
    parts = [
        (found.keys, found.mzs, found.roots, found.precursor_mzs, found.bit_starts, found.bit_indices)
        for found in (first, second)
    ]
    return _joined_pairs(parts, first.adducts, np.asarray(first.condition_weights))


def with_database_world(
    rows: TrainingRows, validation: pd.DataFrame, pairs: SyntheticPairs, world: SyntheticPairs
) -> tuple[TrainingRows, SyntheticPairs, dict]:
    known = validation.set_index("inchikey14")
    keys = world.keys.astype(str)
    outside = [key for key in keys if key not in known.index]
    if outside:
        raise ValueError(f"{len(outside)} database-world pairs are not the held set's validation structures")
    structures = known.loc[keys].reset_index()
    kept = addable(rows, structures["inchikey14"].tolist(), structures["formula"].tolist())
    chosen = _rows_of(world, np.flatnonzero(kept))
    structures = structures[kept].reset_index(drop=True)
    bits = [chosen.bit_indices[chosen.bit_starts[row] : chosen.bit_starts[row + 1]] for row in range(len(chosen))]
    fragments = None
    if rows.fragment_starts is not None:
        _, starts, masses, _ = sparse_fragments(structures["smiles"].tolist(), 1)
        fragments = [masses[starts[row] : starts[row + 1]] for row in range(len(structures))]
    extended, places = with_added_structures(rows, structures, bits, fragments, role=DATABASE_WORLD_ROLE)
    counts = {
        "examples": len(keys),
        "added": len(places),
        "left_out_in_the_catalogue_or_of_an_unknown_formula": int((~kept).sum()),
    }
    return extended, _joined(pairs, chosen), counts


def fold_examples(validation: pd.DataFrame, fold: int) -> pd.DataFrame:
    """The validation structures a fold's fit trains on: those of every other fold of the panel (`panel_fold` of the
    connectivity key). The held fold's own are never among them.

    Example: fold 2's fit trains on the examples whose fold is 0, 1, 3 or 4."""
    folds = validation["connectivity_key"].map(panel_fold)
    return validation[folds != fold].reset_index(drop=True)


def with_fold_examples(
    data_dir: Path,
    rows: TrainingRows,
    spectra: TrainingSpectra,
    reader,
    fold: int,
    seed: int,
    source: str,
) -> tuple[TrainingRows, TrainingSpectra, dict]:
    examples = fold_examples(_validation_structures(data_dir, rows), fold)
    kept = addable(rows, examples["inchikey14"].tolist(), examples["formula"].tolist())
    structures = examples[kept].reset_index(drop=True)
    fingerprinter = StructureFingerprinter(reader.fingerprint_radius, reader.fingerprint_size, cache_size=0)
    bits = fingerprinter.on_bits(structures["smiles"].tolist())
    fragments = None
    if rows.fragment_starts is not None:
        _, starts, masses, _ = sparse_fragments(structures["smiles"].tolist(), 1)
        fragments = [masses[starts[row] : starts[row + 1]] for row in range(len(structures))]
    extended, places = with_added_structures(rows, structures, bits, fragments, role=FOLD_ROLE)
    catalogue = extended.catalogue
    bit_starts, bit_indices = extended.bit_starts, extended.bit_indices
    bit_hashes = np.array(
        [hash(bit_indices[bit_starts[place] : bit_starts[place + 1]].tobytes()) for place in range(len(catalogue))],
        dtype=np.int64,
    )
    generator = np.random.default_rng(seed)
    extended = with_true_structures(
        extended,
        places,
        _same_formula_lists(
            catalogue, places, bit_hashes, generator, FORMULA_POOL, ("training", "near", "database")
        ),
        _mass_lists(catalogue, places, generator),
    )
    data_repository = CompetitionDataRepository(data_dir)
    table = data_repository.read_training_structures()
    place_of = dict(zip(structures["inchikey14"].astype(str), places.tolist(), strict=True))
    wanted = (table[SOURCE].astype(str) == source) & table[STRUCTURE_KEY].astype(str).isin(set(place_of))
    found = training_peak_arrays(
        data_repository.iter_training_peak_batches(), reader, np.flatnonzero(wanted.to_numpy())
    )
    found = kept_peak_arrays(found, ~spectra_without_peaks(found))
    keys = table[STRUCTURE_KEY].to_numpy()[found.rows].astype(str)
    update = {
        "peak_arrays": appended_peak_arrays(spectra.peak_arrays, found, 0),
        "structures": np.concatenate([np.asarray(spectra.structures), [place_of[key] for key in keys]]),
        "public": np.concatenate([np.asarray(spectra.public), np.zeros(len(keys), dtype=bool)]),
    }
    counts = {
        "fold": fold,
        "examples_of_other_folds": len(examples),
        "added_as_true_structures": len(places),
        "left_out_in_the_catalogue_or_of_an_unknown_formula": int((~kept).sum()),
        "scans": len(keys),
        "structures_with_a_scan": len(set(keys)),
    }
    return extended, spectra.model_copy(update=update), counts


def simulated_spectra(
    rows: TrainingRows,
    pairs: SyntheticPairs,
    seed: int,
    shuffle: bool,
    roles: tuple[str, ...] = SIMULATED_ROLES,
) -> SimulatedSpectra:
    """`pairs` as a fine-tune's simulated spectra on `rows`: each structure's place in the catalogue and its wrong
    structures' lists, built as the rows' own are (`round-trip-encoder rows`): up to 64 real structures of its
    formula, none of its connectivity key or of exactly its bits, and up to 64 database or training structures of its
    mass with another formula. A structure outside the catalogue or of another role than `roles` is refused. With
    `shuffle`, each structure is given another's spectrum (the control)."""
    catalogue = rows.catalogue
    place_of = {key: place for place, key in enumerate(catalogue["inchikey14"].astype(str))}
    places = np.array([place_of.get(str(key), -1) for key in pairs.keys], dtype=np.int64)
    if (places < 0).any():
        raise ValueError(f"{int((places < 0).sum())} simulated structures are not in the rows' catalogue")
    found_roles = catalogue["role"].to_numpy().astype(str)[places]
    refused = sorted({str(role) for role in found_roles} - set(roles))
    if refused:
        raise ValueError(
            f"this fine-tune simulates structures of the roles {', '.join(roles)}, not {', '.join(refused)}"
        )
    starts, indices = rows.bit_starts, rows.bit_indices
    bit_hashes = np.array(
        [hash(indices[starts[place] : starts[place + 1]].tobytes()) for place in range(len(catalogue))],
        dtype=np.int64,
    )
    generator = np.random.default_rng(seed)
    return SimulatedSpectra(
        pairs=pairs,
        structures=places,
        formula_wrong=_same_formula_lists(
            catalogue, places, bit_hashes, generator, FORMULA_POOL, ("training", "near", "database")
        ),
        mass_wrong=_mass_lists(catalogue, places, generator),
        shuffled_from=shuffled_rows(len(pairs), seed) if shuffle else None,
    )


def start_supplements(description: dict) -> tuple[str, ...]:
    """The public libraries a trained encoder's measured spectra were supplemented with (`train --supplement`, kept
    in its identity), in their order.

    Example: arm D2z's description gives ("enveda-zenodo",); the control's gives ()."""
    return tuple((description.get("identity") or {}).get("supplements") or {})


@app.command("fine-tune")
def fine_tune(
    name: Annotated[str, typer.Argument(help="The fine-tuned network's name.")],
    start: Annotated[str, typer.Option("--from", help="The trained round-trip encoder it starts from.")],
    simulated_pairs: Annotated[
        str | None,
        typer.Option(help="The simulated pairs drawn beside the measured spectra (`pairs`); none: measured alone."),
    ] = None,
    simulated_share: Annotated[
        float, typer.Option(min=0.01, max=0.95, help="With --simulated-pairs: their share of a step's examples.")
    ] = 0.5,
    shuffle_simulated: Annotated[
        bool, typer.Option(help="The control: each simulated structure is given another structure's spectrum.")
    ] = False,
    simulated_on_top: Annotated[
        bool,
        typer.Option(
            help="Arm S1b: the recipe's batch of measured examples stays whole, drawn as the measured-alone fine-tune "
            "draws them, and SIMULATED-SHARE x that batch simulated examples are added to each step."
        ),
    ] = False,
    database_world_pairs: Annotated[
        str | None,
        typer.Option(
            help="The database-world reading (a labelled diagnostic, arm S1 only): pairs of the 250 examples' own "
            "structures (`pairs --database-world`), simulated beside the others. NAME ends with -dbw."
        ),
    ] = None,
    example_fold: Annotated[
        int | None,
        typer.Option(
            min=0,
            max=FOLDS - 1,
            help="Arm F1's fold proof: the 250 examples of every other panel fold become true structures with their "
            "timsTOF scans (give --source-shares enveda-np-examples=0.05). The fit is read on this fold only and is "
            "never served.",
        ),
    ] = None,
    source_shares: Annotated[
        str | None, typer.Option(help="A share of a step's examples from one source's spectra alone, as `train`'s.")
    ] = None,
    rows_name: Annotated[
        str | None, typer.Option("--rows", help="The training rows; the start's own by default.")
    ] = (None),
    steps: Annotated[int, typer.Option(min=1)] = 10_000,
    domain_shares: Annotated[
        str | None, typer.Option(help="The measured examples' balance by chemistry domain, as `train`'s.")
    ] = None,
    supplement: Annotated[
        list[str] | None,
        typer.Option(
            help="The public libraries whose spectra of the rows' true structures the measured examples add, as "
            "`train --supplement`; must match the start's own unless --allow-new-supplements is set."
        ),
    ] = None,
    allow_new_supplements: Annotated[
        bool,
        typer.Option(
            help="Explicitly allow --supplement libraries that START was not trained with (e.g. adding known-only "
            "`enveda-zenodo` spectra when fine-tuning from `rte-1b-all` with frozen E_c)."
        ),
    ] = False,
    seed: Annotated[int, typer.Option(help="The seed of the steps' draws, the lists and the shuffle.")] = 0,
    evaluate_every: Annotated[int, typer.Option(min=1, help="The tuning readings every this many steps.")] = 1_000,
    loss_log_every: Annotated[
        int, typer.Option(min=0, help="Log the losses' mean every this many steps; 0: none.")
    ] = 0,
    chunk_minutes: Annotated[
        float | None, typer.Option(min=1.0, help="End this chunk after this many minutes, once a job waits.")
    ] = None,
    gpu_lock_path: Annotated[
        Path | None, typer.Option("--gpu-lock", help="The machine's GPU lock (flock).")
    ] = None,
    peak_arrays_on_cpu: Annotated[bool, typer.Option(help="Store the static peak arrays in host memory.")] = False,
    checkpoint_reader_activations: Annotated[
        bool, typer.Option(help="Recompute the reader's activations in the backward pass.")
    ] = False,
    resume: Annotated[bool, typer.Option(help="Go on from the run's last checkpoint.")] = False,
    stop_at: Annotated[int | None, typer.Option(min=1, help="End at this step with a checkpoint.")] = None,
    source: Annotated[str, typer.Option(help="The source of the validation molecules.")] = DEFAULT_HELD_OUT_SOURCE,
) -> None:
    app_settings = AppSettings()
    data_dir = app_settings.data_dir
    started = time.perf_counter()
    try:
        libraries = supplement_names(supplement or ())
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--supplement") from error
    if (database_world_pairs is not None) != name.endswith(DATABASE_WORLD_SUFFIX):
        raise typer.BadParameter(f"a database-world run, and only it, is named with {DATABASE_WORLD_SUFFIX}")
    if database_world_pairs is not None and simulated_pairs is None:
        raise typer.BadParameter("--database-world-pairs are simulated beside --simulated-pairs")
    encoders = RoundTripEncoderRepository(data_dir)
    if not encoders.exists(start):
        raise typer.BadParameter(f"no round-trip encoder {start!r}", param_hint="--from")
    if encoders.trained_on_everything(start):
        raise typer.BadParameter(f"{start} is trained on everything: a fine-tune read locally starts from a twin")
    description = encoders.description(start)
    if not allow_new_supplements and sorted(libraries) != sorted(start_supplements(description)):
        raise typer.BadParameter(
            f"{start} was trained with the supplements {sorted(start_supplements(description)) or 'none'}: give the "
            "same with --supplement (or pass --allow-new-supplements to opt in to new measured supplements)"
        )
    network = encoders.load(start, torch.device("cpu"), local_scoring=True)
    network_config = network.config
    rows_name = rows_name or description.get("rows_name") or str(description["identity"]["rows"]).split(":", 1)[0]
    rows_repository = TrainingRowsRepository(data_dir)
    rows_found = rows_repository.load(rows_name)
    if rows_found.manifest.get("everything", False):
        raise typer.BadParameter(
            f"{rows_name} holds the validation structures: a fine-tune read locally needs a twin's"
        )
    if simulated_on_top and simulated_pairs is None:
        raise typer.BadParameter("--simulated-on-top adds simulated examples: give --simulated-pairs")
    batch_size, share = step_sizes(
        RoundTripTrainingConfig.model_fields["batch_size"].default, simulated_share, simulated_on_top
    )
    training_config = RoundTripTrainingConfig(
        steps=steps,
        batch_size=batch_size,
        cycle_weight=0.0,
        round_trip_weight=0.0,
        fixed_structure_side=True,
        fixed_fragment_leg=network_config.fragment_leg,
        simulated_share=share if simulated_pairs is not None else 0.0,
        seed=seed,
        keep="last",
        evaluate_every=evaluate_every,
        domain_shares=parsed_shares(domain_shares),
        source_shares=parsed_shares(source_shares),
    )
    spectra = _training_spectra(app_settings, rows_found, network_config, source)
    fold_counts = None
    if example_fold is not None:
        if database_world_pairs is not None or source_shares is None:
            raise typer.BadParameter(
                "--example-fold is arm F1's proof: with --source-shares, without database-world"
            )
        rows_found, spectra, fold_counts = with_fold_examples(
            data_dir, rows_found, spectra, network_config.reader, example_fold, seed, source
        )
        typer.echo(
            f"Arm F1's fold proof: {fold_counts}. This fit is read on fold {example_fold} only, never served"
        )
    supplement_counts = None
    if libraries:
        try:
            spectra, supplement_counts = _with_supplement_spectra(
                app_settings, rows_found, network_config, spectra, libraries, False
            )
        except (FileNotFoundError, ValueError) as error:
            raise typer.BadParameter(str(error), param_hint="--supplement") from error
    spectra, natural_tables = _with_domains(app_settings, rows_found, spectra, training_config)
    identity = {
        "rows": f"{rows_name}:{rows_repository.content_hash(rows_name)}",
        "held_rows": rows_found.manifest["held_rows"],
        "inputs": rows_found.manifest["inputs"],
        "fine_tuned_from": {"name": start, "weights_hash": encoders.weights_hash(start)},
    }
    if training_config.balanced_draw:
        identity["natural_product_tables"] = natural_tables
    if fold_counts is not None:
        identity["example_fold"] = fold_counts
    if supplement_counts is not None:
        identity["supplements"] = supplement_counts
    if simulated_pairs is not None:
        pairs_repository = SyntheticPairsRepository(data_dir)
        roles = SIMULATED_ROLES
        try:
            found = pairs_repository.load_pairs(simulated_pairs)
            strict_hash = found.content_hash
            if pairs_repository.pairs_description(simulated_pairs).get("database_world"):
                raise ValueError("database-world pairs are given with --database-world-pairs")
            if database_world_pairs is not None:
                world = pairs_repository.load_pairs(database_world_pairs)
                if not pairs_repository.pairs_description(database_world_pairs).get("database_world"):
                    raise ValueError(f"{database_world_pairs} are not database-world pairs")
                rows_found, found, world_counts = with_database_world(
                    rows_found, _validation_structures(data_dir, rows_found), found, world
                )
                roles = (*SIMULATED_ROLES, DATABASE_WORLD_ROLE)
                identity["database_world_pairs"] = {
                    "name": database_world_pairs,
                    "content_hash": world.content_hash,
                    **world_counts,
                }
                typer.echo(
                    f"The database-world reading: {world_counts}. Their measured spectra are not read; the owner "
                    "allowed it for arm S1 on 2026-12-07 as a labelled diagnostic"
                )
            simulated = simulated_spectra(rows_found, found, seed, shuffle_simulated, roles)
        except (FileNotFoundError, ValueError) as error:
            raise typer.BadParameter(str(error), param_hint="--simulated-pairs") from error
        about = pairs_repository.pairs_description(simulated_pairs)
        identity["simulated_pairs"] = {
            "name": simulated_pairs,
            "content_hash": strict_hash,
            "generator": about.get("generator"),
            "store": about.get("store"),
            "shuffled": shuffle_simulated,
            "on_top": simulated_on_top,
        }
        spectra = spectra.model_copy(update={"simulated": simulated})
        simulated_count = training_config.simulated_examples
        typer.echo(
            f"A step holds {training_config.batch_size - simulated_count} measured and {simulated_count} simulated "
            "examples" + (" (arm S1b: the measured batch kept whole)" if simulated_on_top else "")
        )
        typer.echo(
            f"{len(simulated)} simulated structures of {about.get('generator')}'s store {about.get('store')}: "
            f"{int((simulated.formula_wrong >= 0).any(axis=1).sum())} with a real structure of their formula, "
            f"{int((simulated.mass_wrong >= 0).any(axis=1).sum())} with one of their mass"
            + ("; their spectra shuffled between them (the control)" if shuffle_simulated else "")
        )
    elif shuffle_simulated:
        raise typer.BadParameter("--shuffle-simulated shuffles simulated pairs: give --simulated-pairs")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    typer.echo(f"Data read in {_seconds(started)}; fine-tuning {start} on {device}")
    trainer = RoundTripEncoderTrainer(
        network_config,
        training_config,
        device,
        encoders.checkpoints(name),
        loss_log_every,
        peak_arrays_on_cpu=peak_arrays_on_cpu,
        checkpoint_reader_activations=checkpoint_reader_activations,
    )
    state = {key: value.clone() for key, value in network.state_dict().items()}
    try:
        with gpu_lock(gpu_lock_path):
            tuned, measurements = trainer.train(
                rows_found,
                spectra,
                identity,
                structure_state=state,
                initial_state=state,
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
    directory = encoders.save(
        name,
        tuned,
        training_config,
        measurements,
        {
            "kept_step": trainer.kept_step,
            "identity": identity,
            "rows_name": rows_name,
            "code": code_version(ROOT_DIR),
            **({"loss_curve": trainer.loss_curve} if trainer.loss_curve else {}),
        },
        trained_on_everything=False,
    )
    typer.echo(f"Saved {directory}: the weights of step {trainer.kept_step}, in {_seconds(started)}")


def _seconds(started: float) -> str:
    return f"{time.perf_counter() - started:.0f} s"


if __name__ == "__main__":
    configure_logging()
    app()
