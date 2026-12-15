"""CASMI fingerprint near."""

import gc
import multiprocessing
import time
from collections.abc import Callable, Sequence
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_table import structure_table
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.common.settings import AppSettings
from src.evaluation.datamodels import TuningExamConfig
from src.evaluation.tuning_exam import TuningExamSplitter
from src.evaluation.validation_split import (
    DEFAULT_HELD_OUT_SOURCE,
    NoveltyProtocol,
    NoveltySplitter,
    ValidationSplit,
)
from src.fingerprint.datamodels import FingerprintNetworkConfig, FingerprintTrainingConfig
from src.fingerprint.near_isomers import (
    FEWEST_NEAR_ISOMERS,
    RIVAL_COLUMNS,
    NearIsomerTable,
    compressed_bits,
    dense_bits,
    kept_near_isomers,
    nearest_by_tanimoto,
)
from src.fingerprint.repository.near_isomer_repository import NearIsomerTableRepository
from src.fingerprint.trainer import structures_of_roles
from src.forward.repository.isomer_table_repository import IsomerTableRepository
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY, CompetitionDataRepository

# Structures a process reads at a time (formula and Morgan bits, or connectivity key).
READ_AT_A_TIME = 2_000
# The isomer table's kinds a near isomer may come from, beside the training structures and the structure database
# (which hold its `library` and `coconut` kinds whole).
ISOMER_KINDS = ("edits", "pubchem")

SOURCES = ("library", "edits", "coconut", "pubchem")

DIFFERING_BINS = ((1, 8), (9, 16), (17, 32), (33, 4096))
# Training structures sampled to compare the near isomers with the draw of before.
COMPARED_STRUCTURES = 5_000


def p2_split(repository: CompetitionDataRepository, source: str) -> tuple[pd.DataFrame, ValidationSplit]:
    training_structures = repository.read_training_structures()
    split = NoveltySplitter(ConnectivityKeyer(), source).split(
        training_structures, structure_table(training_structures), [NoveltyProtocol.P2]
    )[NoveltyProtocol.P2]
    return training_structures, split


def near_isomers(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The near table's name.")],
    isomers: Annotated[
        str, typer.Option(help="The isomer table whose edit siblings and PubChem isomers nominate.")
    ] = ("iso-v1"),
    count: Annotated[int, typer.Option(min=1, help="Near isomers kept a training structure.")] = 16,
    candidates: Annotated[
        int, typer.Option(min=1, help="The nearest keyed a structure, of which the first COUNT allowed are kept.")
    ] = 20,
    workers: Annotated[int, typer.Option(min=1, help="Processes.")] = 14,
    source: Annotated[
        str, typer.Option(help="The source whose structures are validation molecules (`train`'s --source).")
    ] = DEFAULT_HELD_OUT_SOURCE,
    seed: Annotated[int, typer.Option(help="The draw of the structures compared with the draw of before.")] = 0,
    everything: Annotated[
        bool,
        typer.Option(
            "--everything",
            help="For `fingerprint train --everything` (Kaggle only): every training structure of the network's "
            "adducts, the validation and tuning ones included, as a true structure and as a near isomer; nothing "
            "is left out but a structure's own key and bits. Use the isomer table made with --everything.",
        ),
    ] = False,
) -> None:
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    tables = NearIsomerTableRepository(app_settings.data_dir)
    if tables.exists(name):
        raise typer.BadParameter(f"the near table {name!r} exists: a table is written once")
    network_config = FingerprintNetworkConfig()
    data_repository = CompetitionDataRepository(app_settings.data_dir)
    adducts = data_repository.read_training_adducts()
    if everything:
        training_structures, split = data_repository.read_training_structures(), None
        rows = np.flatnonzero(np.isin(adducts, list(network_config.adducts)))
        trained = set(training_structures[STRUCTURE_KEY].to_numpy()[rows].astype(str).tolist())
        tuning, exam, validation = set(), [], set()
    else:
        training_structures, split = p2_split(data_repository, source)
        library_rows = np.asarray(sorted(split.library_rows), dtype=np.int64)
        rows = library_rows[np.isin(adducts[library_rows], list(network_config.adducts))]
        spectrum_keys = training_structures[STRUCTURE_KEY].to_numpy()[rows].astype(str)
        trained, tuning = structures_of_roles(spectrum_keys, FingerprintTrainingConfig())
        exam = TuningExamSplitter(ConnectivityKeyer(), TuningExamConfig()).tuning_structure_keys(
            training_structures, adducts, split.library_rows
        )
        validation = set(split.true_structure_keys.values())
    forbidden = validation | tuning | {str(key) for key in exam}
    smiles_of = dict(
        zip(training_structures[STRUCTURE_KEY].astype(str), training_structures[SMILES].astype(str), strict=True)
    )
    solution = set() if split is None else set(split.solution.values())
    forbidden_smiles = sorted({smiles_of[key] for key in forbidden if key in smiles_of} | solution)
    # The processes are forked from what is left: not the training file's table nor the split.
    del training_structures, split
    gc.collect()
    context = multiprocessing.get_context("fork")
    with context.Pool(workers) as pool:
        forbidden_connectivity = {key for key in _keys_of(pool, forbidden_smiles) if key}
        typer.echo(
            f"{len(trained)} training structures, {len(tuning)} tuning structures of the network, {len(exam)} of the "
            f"exam, {len(validation)} validation structures: {len(forbidden_connectivity)} connectivity keys never "
            f"shown as a wrong structure ({_seconds(started)})"
        )

        true_keys = sorted(trained)
        nominees = _nominees(app_settings, isomers, true_keys, smiles_of, forbidden)
        del smiles_of
        table = build_near_table(
            pool,
            nominees,
            len(true_keys),
            forbidden,
            forbidden_connectivity,
            count,
            candidates,
            network_config,
            seed,
            lambda text: typer.echo(f"{text} ({_seconds(started)})"),
        )
    table.about.update(
        {"isomer_table": isomers, "everything": everything, "build_seconds": round(time.perf_counter() - started)}
    )
    directory = tables.save(name, table)
    typer.echo(f"Saved {directory} in {_seconds(started)}:")
    for key, value in table.about.items():
        typer.echo(f"  {key}: {value}")


def build_near_table(
    pool,
    nominees: pd.DataFrame,
    true_count: int,
    forbidden: set[str],
    forbidden_connectivity: set[str],
    count: int,
    candidates: int,
    network_config: FingerprintNetworkConfig,
    seed: int,
    echo: Callable[[str], None],
) -> NearIsomerTable:
    """The near table of `nominees` (`key`, `smiles`, `source`; the first `true_count` the training structures, each
    given its near isomers), read on the pool's processes: the nearest `candidates` of each training structure's
    formula by Tanimoto, keyed, of which the first `count` that are neither of its connectivity key nor of one of
    `forbidden_connectivity` are kept. A training structure of a forbidden connectivity key gets none. Refused when a
    near isomer is of `forbidden` (InChIKeys) or of `forbidden_connectivity`."""
    counts = nominees["source"].value_counts().reindex(list(SOURCES), fill_value=0).to_dict()
    echo(f"{len(nominees)} structures, by source {counts}")
    formulas, bit_starts, bit_indices = _formulas_and_bits(pool, nominees["smiles"].tolist(), network_config)
    echo("formulas and Morgan bits read")
    groups = _nearest_in_formula(formulas, bit_starts, bit_indices, true_count, candidates, network_config)
    echo(f"{len(groups)} training structures with a nominee of their formula; the nearest {candidates} found")
    keyed = sorted(set(range(true_count)) | {int(p) for places, _, _ in groups.values() for p in places})
    connectivity = dict(zip(keyed, _keys_of(pool, nominees["smiles"].to_numpy()[keyed].tolist()), strict=True))
    echo(f"{len(keyed)} connectivity keys read")

    true_keys = nominees["key"].to_numpy()[:true_count]
    rivals_rows, dropped = [], {"same_key": 0, "forbidden": 0, "true_forbidden": 0}
    for true, (places, tanimoto, differing) in sorted(groups.items()):
        true_connectivity = connectivity[true]
        if true_connectivity is None or true_connectivity in forbidden_connectivity:
            dropped["true_forbidden"] += 1
            continue
        kept = kept_near_isomers(places.tolist(), true_connectivity, connectivity, forbidden_connectivity, count)
        # Among the `candidates` nearest: those of the true structure's key and those of a forbidden one.
        dropped["same_key"] += sum(connectivity[p] == true_connectivity for p in places.tolist())
        dropped["forbidden"] += sum(connectivity[p] in forbidden_connectivity for p in places.tolist())
        where = {int(place): position for position, place in enumerate(places.tolist())}
        rivals_rows += [
            (str(true_keys[true]), place, near, float(tanimoto[where[near]]), int(differing[where[near]]))
            for place, near in enumerate(kept)
        ]
    rivals = pd.DataFrame(rivals_rows, columns=list(RIVAL_COLUMNS))
    near_rows = np.unique(rivals["near"].to_numpy()).astype(np.int64)
    renumbered = {int(row): position for position, row in enumerate(near_rows)}
    rivals["near"] = rivals["near"].map(renumbered).astype(np.int64)
    structures = nominees.iloc[near_rows][["key", "smiles", "source"]].reset_index(drop=True)
    structures["connectivity_key"] = [connectivity[int(row)] for row in near_rows]
    _check_nothing_forbidden(structures, forbidden, forbidden_connectivity)
    starts, indices = compressed_bits([bit_indices[bit_starts[row] : bit_starts[row + 1]] for row in near_rows])
    about = _about(rivals, structures, groups, connectivity, formulas, bit_starts, bit_indices, true_count, seed)
    about.update(
        {
            "count": count,
            "candidates": candidates,
            "training_structures": true_count,
            "forbidden_structure_keys": len(forbidden),
            "forbidden_connectivity_keys": len(forbidden_connectivity),
            "nominees_by_source": counts,
            "dropped": dropped,
        }
    )
    return NearIsomerTable(
        rivals=rivals,
        structures=structures,
        bit_starts=starts,
        bit_indices=indices,
        fingerprint_size=network_config.fingerprint_size,
        about=about,
    )


def _nominees(
    app_settings: AppSettings,
    isomers: str,
    true_keys: Sequence[str],
    smiles_of: dict[str, str],
    forbidden: set[str],
) -> pd.DataFrame:
    """Every structure that may be a near isomer, a row each (`key`, `smiles`, `source`): the training structures
    first (in the order of `true_keys`, so that structure i is the training structure i), then the isomer table's
    edit siblings, the structure database and the isomer table's PubChem isomers. A key is kept once, from the first
    source that has it; no key of `forbidden` (validation and tuning structures) is one."""
    frames = [pd.DataFrame({"key": list(true_keys), "smiles": [smiles_of[key] for key in true_keys]})]
    frames[0]["source"] = "library"
    table = IsomerTableRepository(app_settings.data_dir).load(isomers)
    table = table[table["kind"].isin(ISOMER_KINDS)]
    database = StructureDatabaseRepository(app_settings.data_dir).load()
    for kind, frame in (
        ("edits", table[table["kind"] == "edits"][["key", "smiles"]]),
        ("coconut", database[[STRUCTURE_KEY, SMILES]].rename(columns={STRUCTURE_KEY: "key", SMILES: "smiles"})),
        ("pubchem", table[table["kind"] == "pubchem"][["key", "smiles"]]),
    ):
        frames.append(frame.astype(str).assign(source=kind))
    nominees = pd.concat(frames, ignore_index=True)
    is_training = np.arange(len(nominees)) < len(true_keys)
    nominees = nominees[is_training | ~nominees["key"].isin(forbidden).to_numpy()]
    return nominees.drop_duplicates("key", keep="first").reset_index(drop=True)


def _formulas_and_bits(
    pool, smiles: list[str], network_config: FingerprintNetworkConfig
) -> tuple[list[str | None], np.ndarray, np.ndarray]:
    """Each structure's formula and Morgan bits (compressed rows), read on the pool's processes."""
    chunks = [
        (smiles[start : start + READ_AT_A_TIME], network_config.fingerprint_radius, network_config.fingerprint_size)
        for start in range(0, len(smiles), READ_AT_A_TIME)
    ]
    formulas: list[str | None] = []
    lengths, indices = [], []
    for chunk_formulas, chunk_lengths, chunk_indices in pool.imap(_read_chunk, chunks):
        formulas += chunk_formulas
        lengths.append(chunk_lengths)
        indices.append(chunk_indices)
    lengths = np.concatenate(lengths) if lengths else np.zeros(0, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return formulas, starts, np.concatenate(indices) if indices else np.zeros(0, dtype=np.int16)


def _read_chunk(chunk: tuple[list[str], int, int]) -> tuple[list[str | None], np.ndarray, np.ndarray]:
    smiles, radius, size = chunk
    fingerprinter = StructureFingerprinter(radius, size, cache_size=0)
    formulas, lengths, indices = [], [], []
    for one in smiles:
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(one)
        if molecule is None or molecule.GetNumAtoms() == 0:
            formulas.append(None)
            lengths.append(0)
            continue
        formulas.append(CalcMolFormula(molecule))
        bits = list(fingerprinter.molecule_fingerprint(molecule).GetOnBits())
        lengths.append(len(bits))
        indices.append(np.asarray(bits, dtype=np.int16))
    return (
        formulas,
        np.asarray(lengths, dtype=np.int64),
        np.concatenate(indices) if indices else np.zeros(0, dtype=np.int16),
    )


def _keys_of(pool, smiles: list[str]) -> list[str | None]:
    """The connectivity key of each of `smiles`, read on the pool's processes."""
    chunks = [smiles[start : start + READ_AT_A_TIME] for start in range(0, len(smiles), READ_AT_A_TIME)]
    return [key for chunk in pool.imap(_chunk_keys, chunks) for key in chunk]


def _chunk_keys(smiles: list[str]) -> list[str | None]:
    keyer = ConnectivityKeyer(cache_size=0)
    return [keyer.key(one) for one in smiles]


def _nearest_in_formula(
    formulas: list[str | None],
    bit_starts: np.ndarray,
    bit_indices: np.ndarray,
    true_count: int,
    candidates: int,
    network_config: FingerprintNetworkConfig,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """For each training structure (the first `true_count` structures) with another structure of its formula: the
    places of the nearest `candidates` of them by Tanimoto (`nearest_by_tanimoto`), with the Tanimoto and the bits
    that differ."""
    codes, _ = pd.factorize(pd.Series(formulas, dtype=object), use_na_sentinel=True)
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    edges = np.flatnonzero(np.diff(sorted_codes)) + 1
    found: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for members in np.split(order, edges):
        if len(members) < 2 or codes[members[0]] < 0:
            continue
        trues = members[members < true_count]
        if not len(trues):
            continue
        member_bits = dense_bits(bit_starts, bit_indices, members, network_config.fingerprint_size)
        # A stable sort keeps a group's members in their order, so its training structures come first.
        places, tanimoto, differing = nearest_by_tanimoto(member_bits[: len(trues)], member_bits, candidates)
        for row, true in enumerate(trues):
            real = places[row] >= 0
            if real.any():
                found[int(true)] = (members[places[row][real]], tanimoto[row][real], differing[row][real])
    return found


def _check_nothing_forbidden(
    structures: pd.DataFrame, forbidden: set[str], forbidden_connectivity: set[str]
) -> None:
    """The last guard: no near isomer is a validation or tuning structure, nor of such a connectivity key."""
    by_key = structures["key"].isin(forbidden)
    by_connectivity = structures["connectivity_key"].isin(forbidden_connectivity)
    if by_key.any() or by_connectivity.any():
        raise RuntimeError(
            f"{int(by_key.sum())} near isomers are validation or tuning structures and {int(by_connectivity.sum())} "
            "share their connectivity key: the table is not written"
        )


def _about(
    rivals: pd.DataFrame,
    structures: pd.DataFrame,
    groups: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    connectivity: dict[int, str | None],
    formulas: list[str | None],
    bit_starts: np.ndarray,
    bit_indices: np.ndarray,
    true_count: int,
    seed: int,
) -> dict:
    """What the build counted: the structures with near isomers, the near isomers by source, how many bits they
    differ in, and the same for the draw of before (a training structure of the formula with another connectivity
    key, at random) on `COMPARED_STRUCTURES` training structures."""
    per_structure = rivals.groupby("true_key").size()
    sources = structures["source"].iloc[rivals["near"].to_numpy()].value_counts() if len(rivals) else pd.Series()
    about = {
        "structures_with_near_isomers": len(per_structure),
        f"structures_with_at_least_{FEWEST_NEAR_ISOMERS}": int((per_structure >= FEWEST_NEAR_ISOMERS).sum()),
        "near_isomers": len(rivals),
        "distinct_near_isomers": len(structures),
        "near_isomers_by_source": {source: int(sources.get(source, 0)) for source in SOURCES},
        "differing_bits_median": float(np.median(rivals["differing_bits"])) if len(rivals) else None,
        "differing_bits_median_nearest": float(np.median(rivals[rivals["place"] == 0]["differing_bits"]))
        if len(rivals)
        else None,
        "near_isomers_by_differing_bits": _binned(rivals["differing_bits"].to_numpy()),
    }
    # The draw of before: a training structure of the same formula with another connectivity key.
    by_formula: dict[str, list[int]] = {}
    for structure in range(true_count):
        if formulas[structure] is not None:
            by_formula.setdefault(formulas[structure], []).append(structure)
    rng = np.random.default_rng(seed)
    with_isomers = [structure for structure in groups if len(by_formula.get(formulas[structure], ())) > 1]
    sampled = rng.choice(with_isomers, size=min(COMPARED_STRUCTURES, len(with_isomers)), replace=False)
    differing = []
    for structure in sampled.tolist():
        others = [o for o in by_formula[formulas[structure]] if connectivity.get(o) != connectivity.get(structure)]
        if not others:
            continue
        other = int(rng.choice(others))
        mine = set(bit_indices[bit_starts[structure] : bit_starts[structure + 1]].tolist())
        theirs = set(bit_indices[bit_starts[other] : bit_starts[other + 1]].tolist())
        differing.append(len(mine ^ theirs))
    about["todays_draw_sampled"] = len(differing)
    about["todays_draw_differing_bits_median"] = float(np.median(differing)) if differing else None
    about["todays_draw_by_differing_bits"] = _binned(np.asarray(differing))
    return about


def _binned(differing: np.ndarray) -> dict[str, float]:
    """The share of `differing` in each of `DIFFERING_BINS`."""
    if not len(differing):
        return {}
    return {
        f"{low}-{high}" if high < 4096 else f"{low}+": round(
            float(((differing >= low) & (differing <= high)).mean()), 4
        )
        for low, high in DIFFERING_BINS
    }


def _seconds(started: float) -> str:
    return f"{time.perf_counter() - started:.0f} s"
