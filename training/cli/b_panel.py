"""CASMI b panel."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import typer

from cli.retrieve import validation_splits
from src.candidates.structure_table import EXACT_MASS, structure_table
from src.chem.adduct import TEST_ADDUCTS
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.content_hash import file_sha256
from src.common.log import configure_logging
from src.common.settings import AppSettings
from src.evaluation.b_panel import CELLS, PANEL_NAME, PANEL_SALT, T1_TIMS
from src.evaluation.datamodels import TuningExamConfig
from src.evaluation.mirror_copies import MirrorCopyFinder
from src.evaluation.validation_split import (
    DEFAULT_HELD_OUT_SOURCE,
    NoveltyProtocol,
    NoveltySplitter,
    structures_keyed_as,
)
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.fingerprint.trainer import structures_of_roles
from src.spectra.repository.competition_data_repository import (
    INSTRUMENT,
    SMILES,
    SOURCE,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback()
def commands() -> None:
    """Training subcommands."""


ORGANIZER = "enveda-180"
NOT_PUBLIC = ("enveda-180", "enveda-np-examples")
# A test molecule has 1 to 16 spectra (the host); the drawn query keeps at most this many.
T1_TIMS_MAX_SPECTRA = 16
# The cell `t1-tims` leaves out the structures already in this class 1 cell, so the cells stay disjoint.
T1_OWN = next(cell for cell in CELLS if cell.name == "t1-own")


def panel_dir(data: Path) -> Path:
    return data / "validation" / PANEL_NAME


def _write(frame: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return file_sha256(path)


@app.command("t1-tims-build")
def t1_tims_build() -> None:
    data = AppSettings().data_dir
    repository = CompetitionDataRepository(data)
    structures = repository.read_training_structures()
    adducts = repository.read_training_adducts()
    sources = structures[SOURCE].to_numpy()
    keys = structures[STRUCTURE_KEY].to_numpy()
    organizer = sources == ORGANIZER
    public = ~np.isin(sources, NOT_PUBLIC)
    both = np.intersect1d(np.unique(keys[organizer]), np.unique(keys[public]))
    table = structure_table(structures)
    in_both = table[table[STRUCTURE_KEY].isin(set(both))].sort_values(STRUCTURE_KEY)
    keyer = ConnectivityKeyer()
    answer_key = {row[STRUCTURE_KEY]: keyer.key(row[SMILES]) for _, row in in_both.iterrows()}
    _, (own,), _ = validation_splits(
        repository, structures, None, keyer, T1_OWN.split, DEFAULT_HELD_OUT_SOURCE, TuningExamConfig().molecules
    )
    t1_own_keys = {keyer.key(smiles) for smiles in own.solution.values()}
    # Every training structure of an answer's connectivity key: the answer and its tautomer twins.
    wanted = {key for key in answer_key.values() if key}
    twins = structures_keyed_as(keyer, table, wanted, in_both[EXACT_MASS].tolist())
    twin_key = {
        inchikey: keyer.key(smiles)
        for inchikey, smiles in zip(table[STRUCTURE_KEY], table[SMILES], strict=True)
        if inchikey in twins
    }
    rows_of_key: dict[str, list[int]] = {}
    held = np.isin(keys, list(twins))
    for row in np.flatnonzero(held):
        rows_of_key.setdefault(twin_key[keys[row]], []).append(int(row))
    test_adduct = np.isin(adducts, list(TEST_ADDUCTS))
    inchikeys_of: dict[str, list[str]] = {}
    for inchikey, key in sorted(answer_key.items()):
        inchikeys_of.setdefault(key or "", []).append(inchikey)
    counts = {
        "structures in both": len(both),
        "left out: RDKit gives no key": len(inchikeys_of.pop("", [])),
        "left out: a t1-own structure": sum(len(inchikeys_of.pop(key)) for key in t1_own_keys & set(inchikeys_of)),
        "left out: no organizer spectrum of a test adduct": 0,
    }
    generator = np.random.default_rng(PANEL_SALT)
    chosen, query_rows, reference_rows = [], {}, {}
    for key in sorted(inchikeys_of):
        group = np.asarray(rows_of_key[key])
        organizer_queries = group[(sources[group] == ORGANIZER) & test_adduct[group]]
        # One molecule a connectivity key: the first of its structures (by InChIKey) with an organizer query.
        measured = [inchikey for inchikey in inchikeys_of[key] if (keys[organizer_queries] == inchikey).any()]
        if not measured:
            counts["left out: no organizer spectrum of a test adduct"] += len(inchikeys_of[key])
            continue
        inchikey = measured[0]
        queries = organizer_queries[keys[organizer_queries] == inchikey]
        if len(queries) > T1_TIMS_MAX_SPECTRA:
            queries = np.sort(generator.choice(queries, size=T1_TIMS_MAX_SPECTRA, replace=False))
        molecule_id = f"tims_{len(chosen) + 1:04d}"
        query_rows[molecule_id] = [int(row) for row in queries]
        reference_rows[molecule_id] = [int(row) for row in group[public[group]]]
        chosen.append({"molecule_id": molecule_id, "answer_key": key, "answer_inchikey14": inchikey})
    molecules = pd.DataFrame(chosen)
    smiles_of = dict(zip(table[STRUCTURE_KEY], table[SMILES], strict=True))
    molecules["answer_smiles"] = molecules.answer_inchikey14.map(smiles_of)
    mirrors = MirrorCopyFinder(repository).mirror_copies(query_rows, reference_rows)
    organizer_hidden = np.flatnonzero(held & organizer)
    mirror_hidden = sorted({row for found in mirrors.values() for row in found})
    hidden = pd.DataFrame(
        {
            "row": np.concatenate([organizer_hidden, np.asarray(mirror_hidden, dtype=np.int64)]),
            "reason": ["organizer"] * len(organizer_hidden) + ["mirror copy"] * len(mirror_hidden),
        }
    ).drop_duplicates("row")
    molecules["query_rows"] = molecules.molecule_id.map(query_rows)
    molecules["public_references"] = [len(set(reference_rows[m]) - set(mirrors[m])) for m in molecules.molecule_id]
    molecules["mirror_copies"] = [len(mirrors[m]) for m in molecules.molecule_id]
    rows = [(m, row) for m in molecules.molecule_id for row in query_rows[m]]
    spectra = repository.read_training_spectra([row for _, row in rows])
    instruments = repository.read_training_acquisition([INSTRUMENT])[INSTRUMENT].to_numpy()
    queries = pd.DataFrame(
        {
            "molecule_id": [m for m, _ in rows],
            "row": [row for _, row in rows],
            "adduct": [s.adduct for s in spectra],
            "precursor_mz": [s.precursor_mz for s in spectra],
            "instrument_type": [instruments[row] for _, row in rows],
            "mzs": [np.asarray(s.mzs, dtype=np.float64) for s in spectra],
            "intensities": [np.asarray(s.intensities, dtype=np.float64) for s in spectra],
        }
    )
    folder = panel_dir(data) / T1_TIMS
    counts.update(
        {
            "molecules": len(molecules),
            "query spectra": len(queries),
            "hidden organizer spectra": len(organizer_hidden),
            "hidden mirror copies": len(mirror_hidden),
            "molecules with no public reference left": int((molecules.public_references == 0).sum()),
        }
    )
    files = {
        "molecules.parquet": _write(molecules, folder / "molecules.parquet"),
        "queries.parquet": _write(queries, folder / "queries.parquet"),
        "hidden_rows.parquet": _write(hidden, folder / "hidden_rows.parquet"),
    }
    manifest = {
        "cell": T1_TIMS,
        "salt": PANEL_SALT,
        "max_spectra": T1_TIMS_MAX_SPECTRA,
        "counts": counts,
        "files": files,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for name, count in counts.items():
        typer.echo(f"{name}: {count}")
    typer.echo(f"Wrote {folder}")


# A library match at or over this leads B's order (the library guard).
# Molecules read at once by `t1-tims-read`, so that one batch's windows hold a manageable library.


def _fingerprint_roles(
    repository: CompetitionDataRepository, structures: pd.DataFrame, network: str, data: Path
) -> tuple[set[str], set[str]]:
    """The InChIKeys a development fingerprint network trained on and its tuning structures, drawn as `fingerprint
    train` drew them (P2's library of its adducts; `fingerprint training-overlap`'s recipe)."""
    models = FingerprintModelRepository(data)
    adducts = models.load(network, torch.device("cpu")).config.adducts
    training = models.training(network)
    if training.leave_out_tuning_tautomers or models.fold(network) is not None:
        raise typer.BadParameter(f"{network}: a fold network or one without tuning tautomers is not read here")
    split = NoveltySplitter(ConnectivityKeyer(), DEFAULT_HELD_OUT_SOURCE).split(
        structures, structure_table(structures), [NoveltyProtocol.P2]
    )[NoveltyProtocol.P2]
    rows = np.asarray(sorted(split.library_rows), dtype=np.int64)
    rows = rows[np.isin(repository.read_training_adducts()[rows], list(adducts))]
    return structures_of_roles(structures[STRUCTURE_KEY].to_numpy()[rows].astype(str), training)


# The out-of-fold readings of that recipe (`GC3-RR-C-OWN`), by the correction's own folds (`partition` % 5).


LEDGER_CELLS = tuple(cell for cell in CELLS if cell.table or cell.name == "o-new-held")


# The kept run whose pools hold each correction table's candidates, by the table's split.
# The spectrum-free rule's columns: the candidate's group and its size, whether it has a reference, its documentation.


# candidate's run, the control's run and the split, by cell.


if __name__ == "__main__":
    configure_logging()
    app()
