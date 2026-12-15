"""CASMI formula ranker."""

import multiprocessing
import time
from pathlib import Path
from typing import Annotated

import lightgbm
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import typer

from cli.retrieve import retrieval_pipeline_builder
from src.candidates.base import BaseFormulaPrior
from src.candidates.datamodels import (
    COVERAGE_RANKING,
    FittedFormulaRanker,
    FormulaCalibration,
    FormulaCandidates,
    FormulaRankingConfig,
    MassUncertaintyConfig,
    PrecursorOffsetConfig,
)
from src.candidates.factory import candidate_rule_set
from src.candidates.formula_calibration import fitted_calibration
from src.candidates.formula_features import FIRST_FORMULA_FEATURES, FORMULA_FEATURES, FormulaFeatureMaker
from src.candidates.formula_softmax import softmax
from src.candidates.formula_spectrum_scorer import FormulaSpectrumScorer
from src.candidates.heteroatom_pattern_counts import HeteroatomPatternCounts
from src.candidates.listwise_bagging import subsample_query_groups
from src.candidates.mass_evidence import mass_evidence
from src.candidates.mass_match import mass_matched_positions
from src.candidates.precursor_offset import PrecursorOffsetEstimator, molecule_mass
from src.candidates.repository.formula_count_repository import FormulaCountRepository
from src.candidates.repository.formula_ranker_repository import FormulaRankerRepository
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_index import StructureIndex
from src.candidates.structure_table import EXACT_MASS, structure_table
from src.candidates.tower_formula_selector import scored_formulas
from src.candidates.tree_formula_ranker import calibrated_probabilities
from src.chem.adduct import UnknownAdductError, adduct_named
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.formula import FormulaEnumerator, smiles_formula_vector
from src.chem.fragment_formula import FragmentExplainer
from src.chem.mass import exact_mass
from src.common.log import configure_logging
from src.common.settings import AppSettings
from src.decoder.datamodels import FormulaHypothesis
from src.evaluation.added_catalog import held_out_keys
from src.evaluation.datamodels import TuningExamConfig
from src.evaluation.formula_order import calibration as calibration_reading
from src.evaluation.noised_precursors import PrecursorNoiser
from src.evaluation.tuning_exam import TuningExamSplitter
from src.evaluation.validation_split import NoveltyProtocol, NoveltySplitter
from src.pipeline.builder import retrieval_config
from src.pipeline.datamodels import PipelineProfile
from src.pipeline.factory import named_profile
from src.pipeline.library_reading import prepared_evidences
from src.pipeline.formula_vote import with_encoder_places
from src.spectra.datamodels import Molecule, Spectrum
from src.spectra.element_signs import ElementSignReader
from src.spectra.preprocessing import SpectrumPreprocessor
from src.spectra.repository.competition_data_repository import (
    ADDUCT,
    PRECURSOR_MZ,
    SMILES,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)

app = typer.Typer(help=__doc__.split("\n\n")[0], no_args_is_help=True)


TOWERS_PROFILE = "b-written-shifted-stack-generator-pubchem-chooser-judge-writer-r450-twin"

# `rte-1b-all-everything`), or explicit `round-trip:NAME`.
TOWERS_VOTE, ROUND_TRIP_VOTE, RTE_VOTE = "towers", "round-trip", "rte"
DEFAULT_RTE_TWIN = "rte-1b-all"
DEFAULT_RTE_EVERYTHING = "rte-1b-all-everything"
DEVELOPMENT_COUNTS = "all-2026-11"
EVERYTHING_COUNTS = "all-2026-11-everything"
OBJECTIVES = ("lambdarank", "listwise-softmax")


def corpus_structures_path(counts_name: str) -> Path:
    """The corpus structures parquet for `counts_name` (`all-2026-11` or `all-2026-11-everything`)."""
    return Path("decoder") / "corpora" / counts_name / "structures.parquet"


ORGANIZER_LIBRARY = "enveda-180"
SOURCE = "ingest_lib"
WINDOWS = (1.0, 2.0, 3.0, 5.0)
SPECTRA = 30
# Molecules whose spectra are read and rows written at a time.
CHUNK = 2_000
DRAW_SEED = 7
TUNING_SEED = 11

TAIL_SEED = 13
PUBLIC_KIND, TAILED_KIND, EXACT_KIND = "public", "tailed", "exact"
# A library's computed precursor, to this many decimals of the m/z.
COMPUTED_DECIMALS = 4
# The worlds a molecule is put in, each the Morgan likeness to the true structure from which a database structure is
# left out of its towers' formulas.
WORLDS = {"near": 0.9, "far": 0.5}
# A spectrum this many ppm from its true mass has a wrong adduct or structure: left out of the residuals.
RESIDUAL_LIMIT_PPM = 20.0
RESIDUAL_QUANTILES = np.linspace(0.0005, 0.9995, 1000)
ROWS_DIRECTORY = Path("models") / "formula_ranker" / "rows"

PARAMETERS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [1, 3],
    "lambdarank_truncation_level": 10,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 3,
}


class LeaveOneOutFormulaPrior(BaseFormulaPrior):
    """A corpus' counts with one structure of one formula taken off: the training molecule's own, which a molecule of
    the test, in no corpus, never has."""

    def __init__(self, formula_prior: BaseFormulaPrior, own_formula: np.ndarray | None):
        self.formula_prior = formula_prior
        self.own_formula = own_formula

    def structure_counts(self, formulas: np.ndarray) -> np.ndarray:
        counts = self.formula_prior.structure_counts(formulas)
        if self.own_formula is not None and len(formulas):
            own = np.all(np.asarray(formulas) == self.own_formula, axis=1)
            counts = np.maximum(counts - own.astype(np.int64), 0)
        return counts


def resolve_vote(vote: str, everything: bool = False) -> str:
    """Resolve `rte` shorthand to canonical `round-trip:rte-1b-all` (or `round-trip:rte-1b-all-everything`)."""
    if vote == RTE_VOTE:
        network = DEFAULT_RTE_EVERYTHING if everything else DEFAULT_RTE_TWIN
        return f"{ROUND_TRIP_VOTE}:{network}"
    return vote


def vote_profile(vote: str, everything: bool = False) -> PipelineProfile:
    resolved = resolve_vote(vote, everything=everything)
    profile = named_profile(TOWERS_PROFILE)
    if resolved == TOWERS_VOTE:
        return profile
    kind, _, network = resolved.partition(":")
    if kind != ROUND_TRIP_VOTE or not network:
        raise typer.BadParameter(f"--vote is {TOWERS_VOTE}, {RTE_VOTE}, or {ROUND_TRIP_VOTE}:NAME, not {vote!r}")
    return with_encoder_places(profile, ["formula_vote"], network=network, name=f"{profile.name}-vote-{network}")


def organizer_residuals(
    training_structures: pd.DataFrame,
    rows: np.ndarray,
    adducts: np.ndarray,
    precursors: np.ndarray,
    smiles_of: dict,
) -> dict[bool, np.ndarray]:
    """For each mode (True: positive), the organizer's per-structure median neutral-mass error at `rows`, in ppm,
    about the mode's own median: what a public molecule's errors are drawn from."""
    known: dict[str, object] = {}
    frame = pd.DataFrame({"key": training_structures[STRUCTURE_KEY].to_numpy()[rows], "row": rows})
    neutral, positive = np.full(len(rows), np.nan), np.zeros(len(rows), dtype=bool)
    for position, row in enumerate(rows):
        name = adducts[row]
        if name not in known:
            try:
                known[name] = adduct_named(name)
            except UnknownAdductError:
                known[name] = None
        adduct = known[name]
        if adduct is not None:
            neutral[position], positive[position] = adduct.neutral_mass(float(precursors[row])), adduct.charge > 0
    masses = {key: exact_mass(smiles_of[key]) for key in frame["key"].unique()}
    frame["true"] = frame["key"].map(masses)
    frame["ppm"] = (neutral - frame["true"]) / frame["true"] * 1e6
    frame["positive"] = positive
    frame = frame[frame["ppm"].abs() <= RESIDUAL_LIMIT_PPM]
    medians = frame.groupby(["key", "positive"])["ppm"].median().reset_index()
    return {
        bool(mode): part["ppm"].to_numpy() - float(np.median(part["ppm"]))
        for mode, part in medians.groupby("positive")
    }


def _uncertainty(residuals: dict[bool, np.ndarray]) -> MassUncertaintyConfig:
    spread = {mode: 1.4826 * float(np.median(np.abs(values))) for mode, values in residuals.items()}
    return MassUncertaintyConfig(positive_ppm=spread[True], negative_ppm=spread[False])


def _rows_frame(candidates: FormulaCandidates, true_formula: FormulaHypothesis, base: dict, window: float):
    frame = pd.DataFrame(candidates.features.astype(np.float32), columns=list(FORMULA_FEATURES))
    frame.insert(0, "label", np.array([formula == true_formula for formula in candidates.formulas], dtype=np.int8))
    frame.insert(0, "formula", [formula_text(formula) for formula in candidates.formulas])
    frame.insert(0, "window", np.float32(window))
    for position, (key, value) in enumerate(base.items()):
        frame.insert(position, key, value)
    return frame


def formula_text(formula: FormulaHypothesis) -> str:
    charge = f"{formula.charge:+d}" if formula.charge else ""
    return "".join(f"{symbol}{count}" for symbol, count in formula.elements) + f"H{formula.hydrogens}{charge}"


def _seconds(started: float) -> str:
    return f"{time.perf_counter() - started:.0f} s"


@app.command()
def rows(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The rows' name: `models/formula_ranker/rows/NAME.parquet`.")],
    organizer: Annotated[int, typer.Option(min=0, help="Organizer molecules drawn.")] = 25_000,
    public: Annotated[int, typer.Option(min=0, help="Public molecules drawn.")] = 25_000,
    everything: Annotated[
        bool, typer.Option(help="Draw from every structure, the validation and tuning ones included: for Kaggle.")
    ] = False,
    windows: Annotated[str, typer.Option(help="The windows written, ppm.")] = ",".join(f"{w:g}" for w in WINDOWS),
    coverage: Annotated[
        bool,
        typer.Option(help="this model fix 1: the wide limits, the patterns, the uncounted by explained share."),
    ] = False,
    tailed: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="this model fix 2: the share of the public molecules tailed.")
    ] = 0.0,
    exact: Annotated[
        float,
        typer.Option(
            min=0.0, max=1.0, help="The share of the public molecules with computed precursors and a tail."
        ),
    ] = 0.0,
    tail_share: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="A tailed kind's molecules drawn wide.")
    ] = 0.1,
    tail_width: Annotated[float, typer.Option(min=1.0, help="How many times the residuals a wide draw is.")] = 3.0,
    workers: Annotated[int, typer.Option(min=1, help="Forked processes that make the molecules' rows.")] = 1,
    vote: Annotated[
        str,
        typer.Option(
            help="Who ranks the database candidates' formulas for the four vote features: `towers` (the twin's), `rte` (resolving to `round-trip:rte-1b-all` or `round-trip:rte-1b-all-everything`), or explicit `round-trip:NAME`."
        ),
    ] = TOWERS_VOTE,
) -> None:
    """The training rows of the formula ranker (one row a candidate formula, molecule and window), with a file of
    the drawn molecules beside them (`NAME.molecules.parquet`: kind, world, structure, connectivity key, spectra and
    the precursors read)."""
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    if tailed + exact > 1.0:
        raise typer.BadParameter("the tailed and exact shares of the public molecules sum to at most 1")
    if workers > 1:
        if torch.cuda.is_available():
            raise typer.BadParameter("forked processes cannot run the towers on the card: CUDA_VISIBLE_DEVICES=''")
        # The forked processes each run the towers on one thread; the parent never runs them.
        torch.set_num_threads(1)
    resolved_vote = resolve_vote(vote, everything=everything)
    profile = vote_profile(resolved_vote, everything=everything)
    repository = CompetitionDataRepository(app_settings.data_dir)
    training_structures = repository.read_training_structures()
    adducts = repository.read_training_adducts()
    connectivity_keyer = ConnectivityKeyer()
    external = StructureDatabaseRepository(app_settings.data_dir).load()
    training_table = structure_table(training_structures)
    splits = NoveltySplitter(connectivity_keyer).split(
        training_structures, training_table, [NoveltyProtocol.P2, NoveltyProtocol.P3], external
    )
    all_keys = training_structures[STRUCTURE_KEY].to_numpy()
    database = splits[NoveltyProtocol.P3].candidate_database
    if everything:
        library_rows, left_out = np.arange(len(training_structures)), set()
    else:
        library_rows = np.sort(splits[NoveltyProtocol.P2].library_rows)
        tuning_keys = set(
            TuningExamSplitter(connectivity_keyer, TuningExamConfig()).tuning_structure_keys(
                training_structures, adducts, library_rows
            )
        )
        validation_keys = set(all_keys) - set(all_keys[library_rows])
        held_out = training_table[training_table[STRUCTURE_KEY].isin(validation_keys | tuning_keys)][
            [STRUCTURE_KEY, SMILES]
        ]
        left_out = held_out_keys(connectivity_keyer, database, held_out) | validation_keys | tuning_keys
        left_out |= held_out_keys(connectivity_keyer, training_table, held_out)
    database = database[~database[STRUCTURE_KEY].isin(left_out)].reset_index(drop=True)
    index = StructureIndex(
        database[STRUCTURE_KEY].tolist(), database[SMILES].tolist(), database[EXACT_MASS].to_numpy()
    )
    typer.echo(f"{len(left_out)} structures held out; a database of {len(database)}, in {_seconds(started)}")

    drawable = pd.DataFrame({"row": library_rows, "key": all_keys[library_rows]})
    drawable["source"] = training_structures[SOURCE].to_numpy()[library_rows]
    drawable = drawable[~drawable["key"].isin(left_out)]
    random = np.random.default_rng(DRAW_SEED)
    organizer_rows = drawable[drawable["source"] == ORGANIZER_LIBRARY]
    public_rows = drawable[drawable["source"] != ORGANIZER_LIBRARY]
    organizer_keys = random.permutation(organizer_rows["key"].unique())[:organizer]
    public_keys = random.permutation(np.setdiff1d(public_rows["key"].unique(), organizer_keys))[:public]

    public_kinds = np.random.default_rng(TAIL_SEED).choice(
        np.array([PUBLIC_KIND, TAILED_KIND, EXACT_KIND]),
        size=len(public_keys),
        p=[1 - tailed - exact, tailed, exact],
    )
    kind_of = dict(zip(public_keys, public_kinds, strict=True))
    smiles_of = dict(zip(training_table[STRUCTURE_KEY], training_table[SMILES], strict=True))
    chosen = []
    for kind, keys, frame in (("organizer", organizer_keys, organizer_rows), ("public", public_keys, public_rows)):
        for key, part in frame[frame["key"].isin(set(keys))].groupby("key"):
            if kind == "public":
                part = part[part["source"] == part["source"].value_counts().index[0]]
            molecule_rows = part["row"].to_numpy()
            if len(molecule_rows) > SPECTRA:
                molecule_rows = np.sort(random.choice(molecule_rows, SPECTRA, replace=False))
            chosen.append((kind_of.get(key, kind), key, tuple(int(row) for row in molecule_rows)))
    precursors = pq.read_table(repository.train_path, columns=[PRECURSOR_MZ]).column(PRECURSOR_MZ).to_numpy()
    adduct_names = (
        pq.read_table(repository.train_path, columns=[ADDUCT]).column(ADDUCT).to_numpy(zero_copy_only=False)
    )
    residuals = organizer_residuals(
        training_structures, organizer_rows["row"].to_numpy(), adduct_names, precursors, smiles_of
    )
    uncertainty = _uncertainty(residuals)
    # What the drawing needed and the rows don't: the training file's tables, the splits and the drawable rows.
    chosen_keys = {key for _, key, _ in chosen}
    smiles_of = {key: smiles_of[key] for key in chosen_keys}
    del training_structures, training_table, splits, external, database, drawable, organizer_rows, public_rows
    kinds_drawn = pd.Series([kind for kind, _, _ in chosen]).value_counts().to_dict()
    typer.echo(
        f"{len(chosen)} molecules drawn ({kinds_drawn}); the organizer's residuals give {uncertainty}, in "
        f"{_seconds(started)}"
    )

    counts_name = EVERYTHING_COUNTS if everything else DEVELOPMENT_COUNTS
    corpus_keys = chosen_keys & set(
        pq.read_table(app_settings.data_dir / corpus_structures_path(counts_name), columns=["inchikey14"])
        .column("inchikey14")
        .to_pylist()
    )
    prior = FormulaCountRepository(app_settings.data_dir).load(counts_name)
    builder = retrieval_pipeline_builder(app_settings, repository, connectivity_keyer)
    structure_scorer = builder.structure_scorer(profile)
    rules = candidate_rule_set(profile.rules.names)
    generator = profile.written.generator
    # The masses first, from the stored precursors alone (no peak read): each public molecule's noised precursors
    # are drawn once here and kept, and each kind's offsets are read from all its molecules. A kind is a run.
    noisers = {
        PUBLIC_KIND: PrecursorNoiser(residuals[True], residuals[False], DRAW_SEED),
        TAILED_KIND: PrecursorNoiser(
            residuals[True], residuals[False], TAIL_SEED, tail_share=tail_share, tail_width=tail_width
        ),
        EXACT_KIND: PrecursorNoiser(
            residuals[True],
            residuals[False],
            TAIL_SEED + 1,
            scale=0.0,
            tail_share=tail_share,
            tail_width=tail_width,
            decimals=COMPUTED_DECIMALS,
        ),
    }
    precursor_of: dict[int, float] = {}
    light: dict[str, list] = {}
    for number, (kind, key, molecule_rows) in enumerate(chosen):
        molecule = Molecule(
            molecule_id=f"{kind}-{number}",
            spectra=tuple(
                Spectrum(
                    spectrum_id=str(row),
                    adduct=str(adduct_names[row]),
                    precursor_mz=float(precursors[row]),
                    mzs=np.zeros(0),
                    intensities=np.zeros(0),
                )
                for row in molecule_rows
            ),
        )
        if kind in noisers:
            molecule = noisers[kind].noised(molecule, exact_mass(smiles_of[key]))
        precursor_of.update((int(spectrum.spectrum_id), spectrum.precursor_mz) for spectrum in molecule.spectra)
        light.setdefault(kind, []).append(mass_evidence(molecule))
    del precursors, adduct_names
    estimator = PrecursorOffsetEstimator(PrecursorOffsetConfig())
    offsets = {kind: estimator.offsets(evidences) for kind, evidences in light.items()}
    del light
    typer.echo(f"offsets read: {offsets}")
    ranking = FormulaRankingConfig(uncertainty=uncertainty, **(COVERAGE_RANKING if coverage else {}))
    patterns = HeteroatomPatternCounts.of_formula_counts(prior.counts) if ranking.known_patterns_only else None
    maker = FormulaFeatureMaker(
        prior,
        FormulaEnumerator(ranking.enumeration),
        ElementSignReader(ranking.signs),
        FormulaSpectrumScorer(FragmentExplainer(), ranking.scoring),
        ranking,
        patterns,
    )
    worlds = ["near" if draw < 0.5 else "far" for draw in random.random(len(chosen))]
    _ROW_MAKING.update(
        maker=maker,
        prior=prior,
        patterns=patterns,
        windows=_numbers(windows),
        offsets=offsets,
        uncertainty=uncertainty,
        index=index,
        generator=generator,
        rules=rules,
        structure_scorer=structure_scorer,
        smiles_of=smiles_of,
        corpus_keys=corpus_keys,
        connectivity_keyer=connectivity_keyer,
        fingerprinter=StructureFingerprinter(),
    )
    preprocessor = SpectrumPreprocessor(retrieval_config(profile).preprocessing)
    path = app_settings.data_dir / ROWS_DIRECTORY / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    writer, written, molecules_written, described = None, 0, 0, []
    pool = multiprocessing.get_context("fork").Pool(workers, initializer=_one_thread) if workers > 1 else None
    try:
        # A chunk of molecules at a time: their spectra read, their rows written, so that memory stays bounded.
        for chunk_start in range(0, len(chosen), CHUNK):
            chunk = chosen[chunk_start : chunk_start + CHUNK]
            spectra = iter(repository.read_training_spectra([row for _, _, rows in chunk for row in rows]))
            molecules = []
            for number, (kind, _, molecule_rows) in enumerate(chunk, start=chunk_start):
                molecule_spectra = []
                for row in molecule_rows:
                    spectrum = next(spectra)
                    molecule_spectra.append(spectrum.model_copy(update={"precursor_mz": precursor_of[row]}))
                molecules.append(Molecule(molecule_id=f"{kind}-{number}", spectra=tuple(molecule_spectra)))
            evidences, _, _ = prepared_evidences(molecules, preprocessor, 10.0)
            numbered = enumerate(zip(evidences, chunk, strict=True), start=chunk_start)
            tasks = [(evidence, kind, key, worlds[number]) for number, (evidence, (kind, key, _)) in numbered]
            made = pool.map(_molecule_rows, tasks, chunksize=8) if pool is not None else map(_molecule_rows, tasks)
            frames = []
            for found, (kind, key, molecule_rows), evidence, task in zip(
                made, chunk, molecules, tasks, strict=True
            ):
                if found is None:
                    continue
                molecule_frames, connectivity = found
                frames += molecule_frames
                molecules_written += 1
                described.append(
                    {
                        "molecule": evidence.molecule_id,
                        "kind": kind,
                        "world": task[3],
                        "structure": key,
                        "connectivity": connectivity,
                        "smiles": smiles_of[key],
                        "spectrum_rows": list(molecule_rows),
                        "precursor_mzs": [precursor_of[row] for row in molecule_rows],
                    }
                )
            table = pa.Table.from_pandas(pd.concat(frames, ignore_index=True), preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema)
            writer.write_table(table.cast(writer.schema))
            written += table.num_rows
            typer.echo(f"{chunk_start + len(chunk)} of {len(chosen)} molecules, in {_seconds(started)}")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    if writer is not None:
        writer.close()
    pd.DataFrame(described).to_parquet(path.with_suffix(".molecules.parquet"), index=False)
    residual_path = path.with_suffix(".residuals.json")
    residual_path.write_text(
        pd.Series(
            {
                "positive": np.quantile(residuals[True], RESIDUAL_QUANTILES).tolist(),
                "negative": np.quantile(residuals[False], RESIDUAL_QUANTILES).tolist(),
                "uncertainty": uncertainty.model_dump(),
                "everything": everything,
                "counts": counts_name,
                "ranking": ranking.model_dump(mode="json"),
                "offsets": {kind: found.model_dump(mode="json") for kind, found in offsets.items()},
                "tail": {"tailed": tailed, "exact": exact, "tail_share": tail_share, "tail_width": tail_width},
                "vote": resolved_vote,
            }
        ).to_json()
    )
    typer.echo(f"{written} rows of {molecules_written} molecules in {path}, in {_seconds(started)}")


# What a forked process of `rows` reads, set before the processes are forked.
_ROW_MAKING: dict = {}


def _one_thread() -> None:
    torch.set_num_threads(1)


def _molecule_rows(task) -> tuple[list[pd.DataFrame], str | None] | None:
    """One drawn molecule's rows at each window, and its structure's connectivity key; None when it has no formula,
    mass or spectrum."""
    evidence, kind, key, world = task
    state = _ROW_MAKING
    true_smiles = state["smiles_of"][key]
    true_formula = FormulaHypothesis.of_structure(true_smiles)
    mass = molecule_mass(evidence, state["offsets"][kind], state["uncertainty"])
    if true_formula is None or mass is None or not evidence.spectra:
        return None
    index, generator = state["index"], state["generator"]
    matched = mass_matched_positions(index, evidence, generator.search_tolerance_ppm, generator.mass_tolerance_ppm)
    structures = [index.smiles[position] for position, _ in matched]
    structures = [smiles for smiles in structures if state["rules"].broken_rule(smiles, evidence) is None]
    if structures:
        likeness = state["fingerprinter"].similarities([true_smiles], structures)[0]
        structures = [s for s, like in zip(structures, likeness, strict=True) if like < WORLDS[world]]
    towers = (
        scored_formulas(structures, state["structure_scorer"].scores(evidence.spectra, structures))
        if structures
        else []
    )
    own = smiles_formula_vector(true_smiles) if key in state["corpus_keys"] else None
    maker = state["maker"]
    maker.formula_prior = LeaveOneOutFormulaPrior(state["prior"], own)
    if state["patterns"] is not None:
        maker.heteroatom_patterns = state["patterns"].without(own)
    connectivity = state["connectivity_keyer"].key(true_smiles)
    base = {"molecule": evidence.molecule_id, "kind": kind, "world": world, "structure": key}
    base["connectivity"] = connectivity or key
    frames = [
        _rows_frame(maker.candidates(evidence, mass, towers, window), true_formula, base, window)
        for window in state["windows"]
    ]
    return frames, connectivity


def make_formula_listwise_softmax_fobj(group_sizes: np.ndarray, group_weights: np.ndarray | None = None):
    sizes = np.asarray(group_sizes, dtype=np.int64)
    starts = np.cumsum(np.concatenate(([0], sizes[:-1]))) if len(sizes) else np.empty(0, dtype=np.int64)
    weights = (
        np.ones(len(sizes), dtype=np.float64)
        if group_weights is None
        else np.asarray(group_weights, dtype=np.float64)
    )

    def fobj(preds: np.ndarray, dataset: lightgbm.Dataset) -> tuple[np.ndarray, np.ndarray]:
        if not len(sizes):
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        labels = dataset.get_label()
        y_sums = np.add.reduceat(labels, starts)
        has_pos = y_sums > 0.0
        row_max = np.repeat(np.maximum.reduceat(preds, starts), sizes)
        exp_v = np.exp(preds - row_max)
        exp_sum = np.repeat(np.add.reduceat(exp_v, starts), sizes)
        probs = exp_v / exp_sum
        row_w = np.repeat(np.where(has_pos, weights, 0.0), sizes)
        row_ysum = np.repeat(np.where(has_pos, y_sums, 1.0), sizes)
        y_norm = labels / row_ysum
        grad = row_w * (probs - y_norm)
        hess = row_w * np.maximum(probs * (1.0 - probs), 1e-6)
        return grad, hess

    return fobj


def make_formula_listwise_softmax_feval(group_sizes: np.ndarray):
    """Per-molecule mean softmax cross-entropy NLL for validation early stopping under `listwise-softmax`."""
    sizes = np.asarray(group_sizes, dtype=np.int64)
    starts = np.cumsum(np.concatenate(([0], sizes[:-1]))) if len(sizes) else np.empty(0, dtype=np.int64)

    def feval(preds: np.ndarray, dataset: lightgbm.Dataset) -> tuple[str, float, bool]:
        if not len(sizes):
            return "softmax_nll", 0.0, False
        labels = dataset.get_label()
        y_sums = np.add.reduceat(labels, starts)
        has_pos = y_sums > 0.0
        if not has_pos.any():
            return "softmax_nll", 0.0, False
        row_max = np.repeat(np.maximum.reduceat(preds, starts), sizes)
        shifted = preds - row_max
        log_sum = np.log(np.add.reduceat(np.exp(shifted), starts))
        log_probs = shifted - np.repeat(log_sum, sizes)
        row_ysum = np.repeat(np.where(has_pos, y_sums, 1.0), sizes)
        y_norm = labels / row_ysum
        nll = -np.add.reduceat(y_norm * log_probs, starts)[has_pos]
        return "softmax_nll", float(np.mean(nll)), False

    return feval


def predict_boosters(
    boosters: list[lightgbm.Booster] | tuple[lightgbm.Booster, ...],
    values: np.ndarray,
    threads: int = 1,
) -> np.ndarray:
    """Mean raw score across one or more fitted formula boosters."""
    if len(boosters) == 1:
        b = boosters[0]
        return np.asarray(b.predict(values, num_iteration=b.best_iteration, num_threads=threads), dtype=np.float64)
    preds = [
        np.asarray(b.predict(values, num_iteration=b.best_iteration, num_threads=threads), dtype=np.float64)
        for b in boosters
    ]
    return np.mean(preds, axis=0)


def ranked_places(
    booster: lightgbm.Booster | list[lightgbm.Booster] | tuple[lightgbm.Booster, ...],
    frame: pd.DataFrame,
    features: tuple[str, ...] = FIRST_FORMULA_FEATURES,
) -> pd.Series:
    """The true formula's place by the trees' score, by molecule (0 when it is no candidate)."""
    boosters = list(booster) if isinstance(booster, (list, tuple)) else [booster]
    frame = frame.assign(score=predict_boosters(boosters, frame[list(features)].to_numpy()))
    frame = frame.sort_values(["molecule", "score", "formula"], ascending=[True, False, True])
    frame["place"] = frame.groupby("molecule").cumcount() + 1
    found = frame[frame["label"] == 1].groupby("molecule")["place"].min()
    return found.reindex(frame["molecule"].unique(), fill_value=0)


def train_formula_boosters(
    train_frame: pd.DataFrame,
    valid_frame: pd.DataFrame,
    features: tuple[str, ...],
    *,
    objective: str = "lambdarank",
    bag: int = 1,
    rounds: int = 2000,
    num_leaves: int = 31,
    min_data_in_leaf: int = 50,
    lambda_l2: float = 1.0,
    learning_rate: float = 0.05,
    feature_fraction: float = 0.8,
    bagging_fraction: float = 0.8,
    native_query_bagging: bool = False,
    threads: int = 8,
    train_weights: np.ndarray | None = None,
) -> list[lightgbm.Booster]:
    """Fit one or `bag` seeded formula-ranking boosters with ghost-row filtering and query-level bagging."""
    if objective not in OBJECTIVES:
        raise ValueError(f"Choose objective from {', '.join(OBJECTIVES)}, not {objective!r}")
    # Filter ghost lists (no positive label) *after* any group weights are aligned, preserving min_data_in_leaf.
    train_has_pos = train_frame.groupby("molecule")["label"].transform("max").to_numpy() > 0
    valid_has_pos = valid_frame.groupby("molecule")["label"].transform("max").to_numpy() > 0
    train_active = train_frame.loc[train_has_pos].reset_index(drop=True)
    valid_active = valid_frame.loc[valid_has_pos].reset_index(drop=True)
    train_groups = train_active.groupby("molecule", sort=False).size().to_numpy()
    valid_groups = valid_active.groupby("molecule", sort=False).size().to_numpy()
    active_group_weights = None
    if train_weights is not None:
        w_arr = np.asarray(train_weights, dtype=np.float64)[train_has_pos]
        offsets = (
            np.cumsum(np.concatenate(([0], train_groups[:-1])))
            if len(train_groups)
            else np.empty(0, dtype=np.int64)
        )
        active_group_weights = w_arr[offsets] if len(offsets) else np.empty(0, dtype=np.float64)

    x_train, y_train = train_active[list(features)].to_numpy(), train_active["label"].to_numpy()
    x_valid, y_valid = valid_active[list(features)].to_numpy(), valid_active["label"].to_numpy()
    boosters: list[lightgbm.Booster] = []
    for member in range(bag):
        seed = int(PARAMETERS["seed"]) + member
        # The submitted all-data model used native, per-iteration sampling.
        # The later development twin sampled each member's groups once in Python.
        if native_query_bagging:
            member_groups = train_groups
            member_weights = active_group_weights
            train_ds = lightgbm.Dataset(x_train, y_train, free_raw_data=False)
        else:
            q_idx, r_idx = subsample_query_groups(train_groups, fraction=bagging_fraction, seed=seed + 31)
            member_groups = train_groups[q_idx]
            member_weights = active_group_weights[q_idx] if active_group_weights is not None else None
            train_ds = lightgbm.Dataset(x_train[r_idx], y_train[r_idx], free_raw_data=False)
        train_ds.set_group(member_groups)
        valid_ds = lightgbm.Dataset(x_valid, y_valid, reference=train_ds, free_raw_data=False)
        valid_ds.set_group(valid_groups)
        params: dict = {
            **PARAMETERS,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "min_data_in_leaf": min_data_in_leaf,
            "feature_fraction": feature_fraction,
            "bagging_fraction": bagging_fraction if native_query_bagging else 1.0,
            "bagging_freq": 1 if native_query_bagging else 0,
            "lambda_l2": lambda_l2,
            "num_threads": threads,
            "seed": seed,
            "feature_fraction_seed": seed + 17,
            "bagging_seed": seed + 31,
            "deterministic": True,
            "force_col_wise": True,
        }
        feval = None
        if objective == "listwise-softmax":
            params["objective"] = make_formula_listwise_softmax_fobj(member_groups, member_weights)
            params["metric"] = "None"
            params.pop("eval_at", None)
            params.pop("lambdarank_truncation_level", None)
            if native_query_bagging and bagging_fraction < 1.0:
                params["bagging_by_query"] = True
            feval = make_formula_listwise_softmax_feval(valid_groups)
        elif member_weights is not None:
            train_ds.set_weight(np.repeat(member_weights, member_groups))
        booster = lightgbm.train(
            params,
            train_ds,
            num_boost_round=rounds,
            valid_sets=[valid_ds],
            feval=feval,
            callbacks=[lightgbm.early_stopping(50, verbose=False)],
        )
        boosters.append(booster)
    return boosters


@app.command()
def fit(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The ranker's name: `models/formula_ranker/NAME.json`.")],
    rows_name: Annotated[str, typer.Option("--rows", help="The training rows (`formula-ranker rows`).")],
    window: Annotated[
        float, typer.Option(help="The window of the corrected mass the candidates lie in, ppm.")
    ] = 3.0,
    kinds: Annotated[
        str | None, typer.Option(help="The molecules' kinds fitted on, KIND,... (all the rows' when none).")
    ] = None,
    leave_out: Annotated[str, typer.Option(help="Features the trees do not read, NAME,...")] = "",
    calibrate: Annotated[bool, typer.Option(help="Fit the calibration of this model")] = True,
    objective: Annotated[
        str,
        typer.Option(help="LightGBM objective: `lambdarank` (default) or `listwise-softmax`."),
    ] = "lambdarank",
    bag: Annotated[int, typer.Option(min=1, help="Number of seeded boosters to bag (5 for `fr-f12x-v2`).")] = 1,
    rounds: Annotated[int, typer.Option(min=1, help="Maximum boosting rounds (early stopping at 50).")] = 2000,
    num_leaves: Annotated[int, typer.Option(min=2)] = 31,
    min_data_in_leaf: Annotated[int, typer.Option(min=1)] = 50,
    lambda_l2: Annotated[float, typer.Option(min=0.0)] = 1.0,
    learning_rate: Annotated[float, typer.Option(min=1e-6)] = 0.05,
    threads: Annotated[int, typer.Option(min=1)] = 8,
    native_query_bagging: Annotated[
        bool, typer.Option(help="Use the original all-data LightGBM sampling.")
    ] = False,
) -> None:
    """Fit the trees on one window's rows, a tenth of the structures (by connectivity key when the rows hold it) held
    for early stopping and the calibration, and save the ranker. The trees read every feature of `FORMULA_FEATURES`
    the rows hold, less `--leave-out`."""
    if objective not in OBJECTIVES:
        raise typer.BadParameter(f"Choose --objective from {', '.join(OBJECTIVES)}, not {objective!r}")
    app_settings: AppSettings = ctx.obj
    path = app_settings.data_dir / ROWS_DIRECTORY / f"{rows_name}.parquet"
    stored = pd.read_json(path.with_suffix(".residuals.json"), typ="series")
    table = pd.read_parquet(path, filters=[("window", "==", window)])
    if kinds:
        table = table[table["kind"].isin(_names(kinds))]
    # Every feature the rows hold a value of, less those left out: a feature never read (NaN in every row) is none.
    features = tuple(
        feature
        for feature in FORMULA_FEATURES
        if feature in table.columns and feature not in _names(leave_out) and table[feature].notna().any()
    )
    table = table.sort_values(["molecule", "formula"]).reset_index(drop=True)
    every_molecule = table
    table = table[table.groupby("molecule")["label"].transform("max") > 0]

    fold_key = "connectivity" if "connectivity" in table.columns else "structure"
    structures = np.sort(every_molecule[fold_key].unique())
    held = set(np.random.default_rng(TUNING_SEED).permutation(structures)[: len(structures) // 10])
    held_rows = table[fold_key].isin(held).to_numpy()
    boosters = train_formula_boosters(
        table[~held_rows],
        table[held_rows],
        features,
        objective=objective,
        bag=bag,
        rounds=rounds,
        num_leaves=num_leaves,
        min_data_in_leaf=min_data_in_leaf,
        lambda_l2=lambda_l2,
        learning_rate=learning_rate,
        threads=threads,
        native_query_bagging=native_query_bagging,
    )
    held_frame = every_molecule[every_molecule[fold_key].isin(held)]
    held_frame = held_frame.assign(score=predict_boosters(boosters, held_frame[list(features)].to_numpy(), threads))
    calibration = _fitted_calibration(held_frame) if calibrate else None
    places = ranked_places(boosters, table[held_rows], features)
    tree_counts = [b.best_iteration for b in boosters]
    mean_trees = float(np.mean(tree_counts))
    typer.echo(
        f"{mean_trees:.0f} trees ({objective}, bag={bag}, per-seed {tree_counts}) on {len(features)} features, "
        f"{table['molecule'].nunique()} molecules (folds by {fold_key}); the held structures' {len(places)} molecules: "
        f"the true formula first {int((places == 1).sum())}, in the first three {int(places.between(1, 3).sum())}"
    )
    _echo_held(held_frame, calibration)
    uncertainty = MassUncertaintyConfig.model_validate(stored["uncertainty"])
    ranking = (
        FormulaRankingConfig.model_validate(stored["ranking"])
        if "ranking" in stored and isinstance(stored["ranking"], dict)
        else FormulaRankingConfig(uncertainty=uncertainty)
    )
    model_texts = tuple(b.model_to_string(num_iteration=b.best_iteration) for b in boosters)
    fitted = FittedFormulaRanker(
        ranking=ranking.model_copy(update={"window_ppm": window, "uncertainty": uncertainty}),
        features=features,
        counts=str(stored["counts"]),
        everything=bool(stored["everything"]),
        fitted_on=(
            f"formula-ranker rows {rows_name}, window {window:g} ppm, kinds {kinds or 'all'}, "
            f"{objective}, bag {bag}, {mean_trees:.0f} trees"
        ),
        residuals_positive_ppm=tuple(float(value) for value in stored["positive"]),
        residuals_negative_ppm=tuple(float(value) for value in stored["negative"]),
        model_text=model_texts[0],
        model_texts=model_texts if bag > 1 else None,
        calibration=calibration,
        vote=str(stored["vote"]) if "vote" in stored else TOWERS_VOTE,
    )
    saved = FormulaRankerRepository(app_settings.data_dir).save(name, fitted)
    gains = np.mean([b.feature_importance("gain") for b in boosters], axis=0)
    importance = pd.Series(gains, index=list(features))
    shares = (importance / importance.sum()).sort_values(ascending=False)
    typer.echo("the features' shares of the gain: " + ", ".join(f"{k} {v:.3f}" for k, v in shares.head(14).items()))
    typer.echo(f"Saved {saved}")


def _held_groups(held_frame: pd.DataFrame) -> list[tuple[str, np.ndarray, int | None]]:
    """Each held molecule's kind, its candidates' scores (by formula) and its true formula's row (None when the true
    formula is no candidate)."""
    groups = []
    for _, part in held_frame.sort_values(["molecule", "formula"]).groupby("molecule", sort=False):
        labels = part["label"].to_numpy()
        true_rows = np.flatnonzero(labels == 1)
        groups.append(
            (str(part["kind"].iloc[0]), part["score"].to_numpy(), int(true_rows[0]) if len(true_rows) else None)
        )
    return groups


def _fitted_calibration(held_frame: pd.DataFrame) -> FormulaCalibration:
    groups = _held_groups(held_frame)
    return fitted_calibration([scores for _, scores, _ in groups], [row for _, _, row in groups])


def _echo_held(held_frame: pd.DataFrame, calibration: FormulaCalibration | None) -> None:
    """The held molecules by kind: the first formula right, and its calibration before and after the map."""
    groups = _held_groups(held_frame)
    for kind in sorted({kind for kind, _, _ in groups}):
        firsts = {"softmax": [], "calibrated": []}
        right = []
        for group_kind, scores, row in groups:
            if group_kind != kind or not len(scores):
                continue
            first = int(np.argmax(np.nan_to_num(scores, nan=-np.inf)))
            right.append(row is not None and first == row)
            firsts["softmax"].append(float(softmax(scores)[first]))
            if calibration is not None:
                firsts["calibrated"].append(float(calibrated_probabilities(scores, calibration)[first]))
        texts = []
        for form, values in firsts.items():
            if values:
                found = calibration_reading(np.array(values), np.array(right))
                texts.append(f"{form} expected error {found.expected_error:.3f}")
        typer.echo(f"  held {kind}: {len(right)} molecules, first right {int(np.sum(right))}; " + ", ".join(texts))
    if calibration is not None:
        typer.echo(f"  calibration: temperature {calibration.temperature:.3f}, {len(calibration.points_x)} points")


def _names(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _numbers(text: str) -> tuple[float, ...]:
    return tuple(float(part) for part in _names(text))


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
