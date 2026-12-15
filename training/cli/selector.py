"""CASMI selector."""

import csv
import datetime
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import torch
import typer

from cli.pool_funnel import _profile
from cli.retrieve import validation_splits
from cli.validation_report import MOLECULE_SCORES_FILE, RUNS_DIRECTORY, write_molecule_scores
from src.candidates.base import BasePoolOrderer
from src.candidates.datamodels import (
    FittedPools,
    FittedSelector,
    LeaderFit,
    PoolGroupName,
    SelectorExposure,
    SelectorForm,
    SeparationKind,
    TowersTerm,
    World,
    WorldPrior,
)
from src.candidates.documented_structures import DocumentedStructures
from src.candidates.factory import pool_orderer, selector_orderer
from src.candidates.peak_reader import LANDED_FEATURE_SET, PeakReaderNetwork
from src.candidates.pool_selector import selector_units
from src.candidates.repository.documented_structure_repository import (
    PUBCHEM_TABLE,
    PUBCHEMLITE_TABLE,
    DocumentedStructureRepository,
)
from src.candidates.repository.pool_selector_repository import PoolSelectorRepository
from src.candidates.selector_bag import bagged_selector
from src.candidates.selector_features import (
    DOCUMENTATION_TERM,
    EXTRA_TERM_SETS,
    FINGERPRINT_SEPARATION_TERM,
    POOL_FEATURE_NAMES,
    POOL_FEATURE_SET,
    STANDARDIZED_FEATURE_SETS,
    STANDARDIZINGS,
    STANDING_ROW_TERMS,
    TERMS_FEATURE_SET,
    ConstantTerms,
    TermsOrder,
    extra_term_columns,
    extra_term_value,
    extra_terms,
)
from src.candidates.selector_fit import (
    READER_L2,
    LabelledPool,
    fit_constants,
    fit_linear,
    fit_peak_reader,
    fit_selector_network,
)
from src.candidates.selector_network import NETWORK_FEATURE_SET
from src.candidates.wide_v6_arbitrator import ALLOWED_ARM_R_WORLDS
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.code_version import code_version
from src.common.log import configure_logging
from src.common.paths import ROOT_DIR
from src.common.settings import AppSettings
from src.evaluation.datamodels import StudyRun, StudyVerdict
from src.evaluation.organizer_new_cell import MOLECULE_ID, PART, world_parts, worlds_from_sources
from src.evaluation.pool_funnel import MASKED_GROUPS, true_formula_keys
from src.evaluation.repository.kept_pool_repository import MANIFEST_FILE, KeptPoolRepository
from src.evaluation.repository.organizer_new_cell_repository import OrganizerNewCellRepository
from src.evaluation.repository.run_trace_repository import PROFILE_FILE as RUN_PROFILE_FILE
from src.evaluation.repository.run_trace_repository import RunTraceRepository
from src.evaluation.repository.selector_score_repository import SelectorScoreRepository, SelectorScoresAbout
from src.evaluation.repository.validation_metrics import ValidationMetrics
from src.evaluation.selector_analog_term import AnalogTerm, analog_term_read_molecules, candidates_without_reader
from src.evaluation.selector_documentation import (
    DocumentationRerankedOrderer,
    DocumentationRerankSettings,
    documented_read_molecules,
    split_documentation_readers,
    true_structures_undocumented,
)
from src.evaluation.selector_fast import (
    CompactReadMolecule,
    compact_labelled_pools,
    compact_score_columns,
    load_compact_split,
    rank_compact_molecules,
    score_compact_pool,
    split_structure_keys,
)
from src.evaluation.selector_pools import (
    FIT_SUFFIX,
    HELD_SUFFIX,
    MADE_WORLDS,
    SelectorPools,
    canonical_held_out_ids,
    held_out_ids,
    split_part,
    world_landed,
)
from src.evaluation.selector_pubchem_gate import (
    PubchemGatedOrderer,
    PubchemGateSettings,
    firing_candidate,
    gate_counts,
    gate_table_rows,
    read_molecule_leaders,
)
from src.evaluation.selector_reading import (
    CELLS,
    VALIDATION_SPLIT_WORLDS,
    PairedReading,
    ReadMolecule,
    RememberingKeyer,
    SelectorRanker,
    fit_members,
    fitted_only_for_kaggle,
    fitted_shares,
    labelled_pools,
    leader_rows,
    paired_reading,
    parse_make_up,
    pool_weights,
    pools_by_world,
    read_molecules,
    read_world,
    reciprocal_rank,
    selector_pools,
    selector_score_rows,
    structure_folds,
    swapped_standing,
    swapped_tokens,
)
from src.evaluation.selector_towers_term import candidates_without_round_trip, towers_term_read_molecules
from src.evaluation.separation_provenance import separation_kind_of_runs
from src.evaluation.tuning_exam import (
    SELECTOR_SPLIT_MOLECULES,
    SELECTOR_SPLITS,
    TEST_LIKE_SPLIT,
    score_like_the_test,
)
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE
from src.pipeline.datamodels import DocumentationRerankBlock, PipelineProfile
from src.pipeline.repository.stored_profile_repository import StoredProfileRepository
from src.spectra.repository.competition_data_repository import TRAIN_FILE, CompetitionDataRepository

app = typer.Typer(add_completion=False, no_args_is_help=True)

SELECTOR_SPEC = "0052"
CONTROLS = ("cells-out-of-fold", "shuffled", "blind", "swap")

# j is the same fit with the seed `seed + j * BAG_SEED_STEP`: other draws of pools and another start of the reader.
BAG_SEED_STEP = 1000


@app.callback()
def selector() -> None:
    pass


class _Reading:
    """What a command reads: the profile the run ordered its pools by, and each named split's molecules."""

    def __init__(self, app_settings: AppSettings, profile: str | None, pickles: Path | None, workers: int):
        self.app_settings = app_settings
        self.profile_name = profile
        self.kept_pool_repository = KeptPoolRepository(app_settings.data_dir, pickles_dir=pickles)
        self.run_trace_repository = RunTraceRepository(app_settings.data_dir)
        self.workers = workers
        self.fitted_on: list[FittedPools] = []
        # Each read split's world and whether PubChem holds its true structures, as its kept pools say.
        self.split_worlds: dict[str, tuple[World, bool]] = {}

    def profile(self, run_id: str) -> PipelineProfile:
        chosen, _ = _profile(self.app_settings, run_id, self.profile_name)
        return chosen

    def run_fingerprint(self, run_id: str) -> str | None:
        """The run's fingerprint as its own stored profile holds it (review B5); None when it kept none. It names the
        run that made the pools, also when another profile orders them (`--profile`): `settings_fingerprint` beside
        it is then that profile's, and the two differ. Example: S45's selector was fitted with --profile on pools of
        a run of settings 190765003e, and its file names f724de4b0a alone."""
        return stored_run_fingerprint(self.app_settings.data_dir, run_id)

    def molecules(self, run_id: str, split: str) -> list[ReadMolecule]:
        try:
            kept = self.kept_pool_repository.load(run_id, split)
        except FileNotFoundError as error:
            raise typer.BadParameter(str(error)) from error
        keys = self.run_trace_repository.load_connectivity_keys(run_id, split)
        if keys is None or set(keys) != {molecule.molecule_id for molecule in kept.molecules}:
            started = time.perf_counter()
            keys = true_formula_keys(kept, self.workers)
            self.run_trace_repository.save_connectivity_keys(run_id, split, keys)
            typer.echo(
                f"  {run_id} {split}: the true formula's keys computed ({time.perf_counter() - started:.0f} s)"
            )
        try:
            world = read_world(split)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
        self.split_worlds[split] = (world, kept.pubchem_holds_solutions)
        profile = self.profile(run_id)
        self.fitted_on.append(
            FittedPools(
                run_id=run_id,
                split=split,
                run_fingerprint=self.run_fingerprint(run_id),
                settings_fingerprint=profile.settings_fingerprint,
            )
        )
        return read_molecules(kept, keys, world)


def refuse_existing_selector(repository: PoolSelectorRepository, name: str, replace: bool) -> None:
    """Refuse to fit a selector under a name that exists, unless the caller asks to replace it: a stored selector is
    read by a profile through its file's hash, and `save` writes over it without a word."""
    if repository.exists(name) and not replace:
        raise typer.BadParameter(
            f"a selector {name!r} exists in {repository.directory}: choose another name, or --replace if it is yours "
            "to write over"
        )


def stored_run_fingerprint(data_dir: Path, run_id: str) -> str | None:
    path = data_dir / "validation" / RUNS_DIRECTORY / run_id / RUN_PROFILE_FILE
    return StoredProfileRepository().load(path).run_fingerprint if path.is_file() else None


def _pool_names(text: str) -> list[tuple[str, str]]:
    names = []
    for item in (part.strip() for part in text.split(",") if part.strip()):
        if ":" not in item:
            raise typer.BadParameter(f"a pool is named RUN:SPLIT, not {item!r}")
        run_id, split = item.split(":", 1)
        names.append((run_id, split))
    return names


def _make_up(text: str) -> WorldPrior:
    try:
        return parse_make_up(text)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error


def _terms_order(
    profile: PipelineProfile,
    terms: tuple[str, ...] = (),
    towers_term: TowersTerm = TowersTerm.TOWERS,
    *,
    use_selector_settings: bool = False,
) -> TermsOrder:
    try:
        settings = profile.selector_orderer_settings if use_selector_settings else profile.orderer_settings
        return TermsOrder.of(profile.order, settings, terms, towers_term)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error


def _profile_strips_written(profile: PipelineProfile) -> bool:
    return profile.dual_arm_arbitrator is not None or (
        profile.selector_pool_groups is not None
        and PoolGroupName.WRITTEN not in {group.name for group in profile.selector_pool_groups}
    )


def _strip_written_read_molecules(
    molecules: Sequence[ReadMolecule],
) -> tuple[list[ReadMolecule], dict[tuple[str, str, str], np.ndarray]]:
    """Strip pure `WRITTEN`-only decoys (`PoolGroupName.WRITTEN` alone) and realign `label`, `masked`, and row idx."""
    pure_written = frozenset({PoolGroupName.WRITTEN})
    stripped: list[ReadMolecule] = []
    kept_positions: dict[tuple[str, str, str], np.ndarray] = {}
    for mol in molecules:
        idx = [i for i, cand in enumerate(mol.molecule.pool) if cand.groups != pure_written]
        if len(idx) == len(mol.molecule.pool):
            stripped.append(mol)
            continue
        kept_positions[(mol.run_id, mol.split, mol.molecule_id)] = np.asarray(idx, dtype=np.int64)
        new_pool = [mol.molecule.pool[i] for i in idx]
        new_km = mol.molecule.model_copy(update={"pool": new_pool})
        new_masked = (
            frozenset((c.structure_key, c.smiles) for c in new_pool if c.groups & MASKED_GROUPS)
            if mol.absent
            else frozenset()
        )
        t_key_absent = bool(mol.absent and mol.fold_name in mol.absent)
        new_label = next(
            (
                place
                for place, cand in enumerate(new_pool)
                if cand.smiles in mol.truth
                and not (t_key_absent and (cand.structure_key, cand.smiles) in new_masked)
            ),
            -1,
        )
        stripped.append(mol.model_copy(update={"molecule": new_km, "masked": new_masked, "label": new_label}))
    return stripped, kept_positions


def _strip_written_landed(
    landed: dict[tuple[str, str, str], list] | None,
    kept_positions: Mapping[tuple[str, str, str], np.ndarray],
) -> dict[tuple[str, str, str], list] | None:
    """Slice `kept_landed` rows to match stripped `ReadMolecule` pool positions when `strip_written=True`."""
    if landed is None or not kept_positions:
        return landed
    out: dict[tuple[str, str, str], list] = {}
    for key, rows in landed.items():
        idx = kept_positions.get(key)
        if idx is None:
            out[key] = rows
            continue
        out[key] = [
            row.model_copy(
                update={
                    "landed": np.asarray(row.landed)[idx],
                    "rest": np.asarray(row.rest)[idx],
                    "lost": np.asarray(row.lost)[idx],
                    "generated": np.asarray(row.generated)[idx],
                }
            )
            for row in rows
        ]
    return out


def _towers_term(text: str) -> TowersTerm:
    try:
        return TowersTerm(text)
    except ValueError as error:
        raise typer.BadParameter(
            f"--towers-term is one of {', '.join(term.value for term in TowersTerm)}"
        ) from error


def _analog_term(text: str) -> AnalogTerm:
    try:
        return AnalogTerm(text)
    except ValueError as error:
        raise typer.BadParameter(
            f"--analog-term is one of {', '.join(term.value for term in AnalogTerm)}"
        ) from error


def _read_analog_term(molecules: list[ReadMolecule], analog_term: AnalogTerm) -> list[ReadMolecule]:
    if analog_term == AnalogTerm.ANALOG:
        return molecules
    for run_id in dict.fromkeys(molecule.run_id for molecule in molecules):
        missing, total = candidates_without_reader(
            [molecule for molecule in molecules if molecule.run_id == run_id]
        )
        if total and missing == total:
            raise typer.BadParameter(f"{run_id}: no pool candidate has reader_analog_score (`analogs readers`)")
        typer.echo(
            f"the analog term read as the reader's analog evidence on {run_id}: {missing} of {total} pool candidates "
            "have none and read 0"
        )
    return analog_term_read_molecules(molecules, analog_term)


def _read_towers_term(
    reading: "_Reading", molecules: list[ReadMolecule], towers_term: TowersTerm
) -> list[ReadMolecule]:
    places_terms = {
        run_id: reading.profile(run_id).towers_term for run_id in dict.fromkeys(m.run_id for m in molecules)
    }
    for run_id, places_term in places_terms.items():
        of_run = [molecule for molecule in molecules if molecule.run_id == run_id]
        try:
            towers_term_read_molecules([], towers_term, places_term)
        except ValueError as error:
            raise typer.BadParameter(f"{run_id}: {error}") from error
        if towers_term == TowersTerm.ROUND_TRIP and places_term == TowersTerm.TOWERS:
            missing, total = candidates_without_round_trip(of_run)
            if total and missing == total:
                raise typer.BadParameter(
                    f"{run_id}: no pool candidate has round_trip_score: read pools that hold it (`round-trip-encoder "
                    "column`)"
                )
            typer.echo(
                f"the term towers read as the round-trip encoder's score times 0.05 on {run_id}: {missing} of {total} "
                "pool candidates have no round_trip_score and read 0"
            )
    return [
        read
        for molecule in molecules
        for read in towers_term_read_molecules([molecule], towers_term, places_terms[molecule.run_id])
    ]


class _Fit:
    """One fit's numbers, in a form: the weights, and for the form `linear` the standardization."""

    def __init__(
        self,
        form: SelectorForm,
        names: tuple[str, ...],
        weights,
        means=None,
        scales=None,
        reader=None,
        feature_set=None,
        fit_record=None,
    ):
        self.form = form
        self.reader = reader
        self.feature_set = feature_set
        # The form `network`'s seed, steps and whole-pool losses (review B5), as `FittedSelector` keeps them.
        self.fit_record = fit_record or {}
        self.names = names
        self.weights = tuple(weights)
        self.means = tuple(means) if means is not None else (0.0,) * len(self.weights)
        self.scales = tuple(scales) if scales is not None else (1.0,) * len(self.weights)


# The features of `pool-v1` that read no spectrum: the worlds, the groups, the decoder's answer from the formula.
BLIND_PREFIXES = ("world:", "flag:", "raw:formula", "miss:formula", "z:formula", "rr:formula", "rrw:formula")


def _fit(
    form: SelectorForm,
    terms_order: TermsOrder,
    pools: list[LabelledPool],
    l2: float,
    loss: str = "listwise",
    blind: bool = False,
    seed: int = 0,
    staged: bool = False,
    held_out: list[LabelledPool] | None = None,
    feature_set: str | None = None,
    until_converged: bool = False,
    losses: list[tuple[int, float]] | None = None,
    cut_by_form_c: bool = False,
) -> _Fit:
    """One fit. A standardized `feature_set` (`--standardize`) is stored with it; its form `network` starts from
    form C converged on the same pools, since the hand-set numbers are in the raw terms' units. The peak reader's
    fit (`fit_peak_reader`) runs until converged with `until_converged`, and appends its whole-pool losses to
    `losses` when given (review B5)."""
    if form == SelectorForm.NETWORK:
        start = tuple(10.0 * value for value in terms_order.hand_set)
        if feature_set in STANDARDIZED_FEATURE_SETS:
            start = fit_constants(pools, start, 0.0)
        if any(pool.network_inputs is not None for pool in pools):
            if until_converged:
                raise typer.BadParameter("--until-converged fits the peak reader; sel-n1 keeps its held-out rule")
            if staged:
                # Form C's numbers converged on the same pools, then kept: the network learns beside them.
                start = fit_constants(pools, start, 0.0)
            curve: list[tuple[int, float]] = []
            numbers, reader = fit_selector_network(pools, start, seed, None, held_out or (), staged, curve)
            if curve:
                best = min(curve, key=lambda point: point[1])
                typer.echo(
                    "    held-out loss "
                    + ", ".join(f"{step}:{value:.4f}" for step, value in curve)
                    + f"; kept step {best[0]}"
                )
            return _Fit(form, terms_order.feature_names, numbers, reader=reader, feature_set=NETWORK_FEATURE_SET)
        numbers, reader = fit_peak_reader(
            pools,
            start,
            seed,
            until_converged=until_converged,
            losses=losses,
            l2=l2,
            cut_by_form_c=cut_by_form_c,
        )
        record = {"seed": seed}
        if losses:
            record |= {"steps": losses[-1][0], "whole_pool_losses": tuple(losses)}
        return _Fit(
            form, terms_order.feature_names, numbers, reader=reader, feature_set=feature_set, fit_record=record
        )
    if form == SelectorForm.CONSTANTS:
        numbers = fit_constants(pools, tuple(10.0 * value for value in terms_order.hand_set), l2)
        return _Fit(form, terms_order.feature_names, numbers, feature_set=feature_set)
    if not blind:
        weights, means, scales = fit_linear(pools, l2, loss)
        return _Fit(form, POOL_FEATURE_NAMES, weights, means, scales)
    # The blind twin: the pools hold the blind columns alone; the others get no weight.
    blind_columns = [i for i, name in enumerate(POOL_FEATURE_NAMES) if name.startswith(BLIND_PREFIXES)]
    weights, means, scales = fit_linear(pools, l2, loss)
    full = [np.zeros(len(POOL_FEATURE_NAMES)), np.zeros(len(POOL_FEATURE_NAMES)), np.ones(len(POOL_FEATURE_NAMES))]
    for value, column in zip(zip(weights, means, scales, strict=True), blind_columns, strict=True):
        for array, number in zip(full, value, strict=True):
            array[column] = number
    return _Fit(form, POOL_FEATURE_NAMES, *full)


def _fitted(
    terms_order: TermsOrder,
    fit_result: _Fit,
    pools: list[LabelledPool],
    molecules: list[ReadMolecule],
    make_up: WorldPrior,
    guard_confidence: float | None,
    l2: float,
    fitted_on: tuple[FittedPools, ...],
    exposure: SelectorExposure,
    documentation_table: str | None = None,
    true_twins_left_out: bool | None = None,
    separation_kind: SeparationKind | None = None,
) -> FittedSelector:
    counts: dict[World, int] = {}
    for molecule in molecules:
        counts[molecule.world] = counts.get(molecule.world, 0) + 1
    constants = fit_result.form != SelectorForm.LINEAR
    feature_sets = {
        SelectorForm.CONSTANTS: TERMS_FEATURE_SET,
        SelectorForm.LINEAR: POOL_FEATURE_SET,
        SelectorForm.NETWORK: LANDED_FEATURE_SET,
    }
    return FittedSelector(
        form=fit_result.form,
        feature_set=fit_result.feature_set or feature_sets[fit_result.form],
        feature_names=fit_result.names,
        weights=fit_result.weights,
        means=fit_result.means,
        scales=fit_result.scales,
        guard_confidence=guard_confidence,
        fitted_prior=WorldPrior.normalized(fitted_shares(pools)),
        l2=l2,
        pools=pools_by_world(pools),
        molecules=counts,
        make_up=make_up,
        fitted_on=fitted_on,
        exposure=exposure,
        order_fingerprint=terms_order.fingerprint if constants else None,
        code=code_version(ROOT_DIR),
        true_twins_left_out=true_twins_left_out,
        reader_weights=fit_result.reader,
        documentation_table=documentation_table if DOCUMENTATION_TERM in terms_order.extra_terms else None,
        towers_term=terms_order.towers_term,
        separation_kind=separation_kind if FINGERPRINT_SEPARATION_TERM in terms_order.extra_terms else None,
        **fit_result.fit_record,
    )


def _landed(reading: "_Reading", form: SelectorForm, names: list[tuple[str, str]]) -> dict | None:
    """The kept landed shares of the named runs' splits, by run, split and molecule, for the form `network`: two runs
    of one split hold the same molecule ids (`--pools-out-of-fold`), each with its own pools."""
    if form != SelectorForm.NETWORK:
        return None
    landed: dict[tuple[str, str, str], list] = {}
    for run_id, split in names:
        try:
            rows = reading.kept_pool_repository.load_landed(run_id, split)
        except (FileNotFoundError, ValueError) as error:
            raise typer.BadParameter(str(error)) from error
        for row in rows:
            landed.setdefault((run_id, split, row.molecule_id), []).append(row)
    return landed


def _form(text: str) -> SelectorForm:
    try:
        return SelectorForm(text)
    except ValueError as error:
        raise typer.BadParameter(f"--form is one of {', '.join(form.value for form in SelectorForm)}") from error


def _standardized_feature_set(
    form: SelectorForm, standardize: str | None, reader: str = "sel-n0", extra_term: str | None = None
) -> str | None:
    """The feature set `--standardize` or `--extra-term` names for `form`: None for the raw terms of `terms-v1`."""
    if extra_term is not None:
        if extra_term not in EXTRA_TERM_SETS:
            raise typer.BadParameter(f"--extra-term is one of {', '.join(EXTRA_TERM_SETS)}")
        if standardize is not None:
            raise typer.BadParameter("--extra-term reads the raw terms: not with --standardize")
        if form == SelectorForm.LINEAR or (form == SelectorForm.NETWORK and reader != "sel-n0"):
            raise typer.BadParameter("--extra-term is a term of form C: the form constants, or network with sel-n0")
        return EXTRA_TERM_SETS[extra_term][0 if form == SelectorForm.CONSTANTS else 1]
    if standardize is None:
        return None
    if standardize not in STANDARDIZINGS:
        raise typer.BadParameter(f"--standardize is one of {', '.join(STANDARDIZINGS)}")
    if form == SelectorForm.LINEAR or (form == SelectorForm.NETWORK and reader != "sel-n0"):
        raise typer.BadParameter("--standardize is for form C's terms: the form constants, or network with sel-n0")
    return STANDARDIZINGS[standardize][0 if form == SelectorForm.CONSTANTS else 1]


def _echo_extra_terms(terms_order: TermsOrder, molecules: list[ReadMolecule]) -> None:
    """For each extra term, how many pool candidates have no score for it and read 0. Refuses pools with none."""
    computed = [term for term in terms_order.extra_terms if term in STANDING_ROW_TERMS]
    if computed:
        typer.echo(
            f"the terms {', '.join(computed)}: computed from each pool's own terms and kinds (the standing row)"
        )
    for term in terms_order.extra_terms:
        if term in STANDING_ROW_TERMS:
            continue
        field = " and ".join(extra_term_columns(term))
        values = [extra_term_value(c, term) for molecule in molecules for c in molecule.molecule.pool]
        missing = sum(value is None for value in values)
        if values and missing == len(values):
            raise typer.BadParameter(f"no pool candidate has the term {term} ({field}): read pools that hold it")
        typer.echo(f"the term {term}: {missing} of {len(values)} pool candidates have no {field} and read 0")


def _l2(form: SelectorForm, l2: float | None) -> float:
    """The penalty on the numbers' size: none for the seven numbers (as the designer's probes fitted them), 0.01 on
    the standardized weights of the form `linear`."""
    if l2 is not None:
        return l2
    return {SelectorForm.CONSTANTS: 0.0, SelectorForm.LINEAR: 0.01, SelectorForm.NETWORK: READER_L2}[form]


def _units_line(terms_order: TermsOrder, numbers: tuple[float, ...]) -> str:
    scale = numbers[0]
    return f"scale {scale:.2f}; " + ", ".join(
        f"{name} {value / scale:.3f} (by hand {hand:g})"
        for name, value, hand in zip(
            terms_order.feature_names[1:], numbers[1:], terms_order.hand_set[1:], strict=True
        )
    )


def _echo_reading(label: str, reading: PairedReading) -> None:
    cells = "; ".join(
        f"{cell.split} {cell.mrr:.4f} ({cell.difference:+.4f} ± {cell.standard_error:.4f})"
        for cell in reading.cells
    )
    test_like = "; ".join(
        f"test-like ({row.make_up}) {row.difference:+.4f} ± {row.standard_error:.4f}" for row in reading.test_like
    )
    typer.echo(f"  {label}: {cells}" + (f"; {test_like}" if test_like else ""))


def _echo_hits(reading: PairedReading) -> None:
    for cell in reading.cells:
        typer.echo(
            f"    {cell.split}: {cell.molecules} molecules, MRR@25 {cell.mrr:.4f} (parent {cell.parent_mrr:.4f}), "
            f"Hit@1 {cell.hit_1:.4f}, Hit@5 {cell.hit_5:.4f}, Hit@25 {cell.hit_25:.4f}; the parent's correct leaders "
            f"displaced {cell.displaced}, new {cell.gained}"
        )


def _leave_out(path: Path | None) -> set[tuple[str, str]]:
    if path is None:
        return set()
    with path.open() as handle:
        return {(row["cell"], row["molecule_id"]) for row in csv.DictReader(handle)}


@app.command()
def pools(
    ctx: typer.Context,
    run_id: Annotated[str, typer.Argument(help="A traced run of splits built in the PubChem world.")],
    splits: Annotated[str, typer.Option(help="Its splits to make the worlds of.")] = "s-public,s-timstof",
    tolerance_ppm: Annotated[
        float, typer.Option(help="The largest mass error of a scored answer added to the database world.")
    ] = 10.0,
    workers: Annotated[int, typer.Option(help="Forked processes that compute keys.")] = 6,
    held_out: Annotated[
        int,
        typer.Option(
            help="Also keep each world in two parts: this many molecules held out of every fit, by connectivity key "
            "(`<split>-held.<world>`), and the rest (`<split>-fit.<world>`). 0: none."
        ),
    ] = 0,
    worlds_filter: Annotated[
        str,
        typer.Option(
            "--worlds",
            help="Comma-separated worlds to derive from the PubChem trace (`database,pubchem,nowhere`).",
        ),
    ] = "database,pubchem,nowhere",
) -> None:
    """The three worlds of section 8 from a traced run: kept as the splits `<split>.database`, `<split>.pubchem` and
    `<split>.nowhere` of the same run; with `--held-out 250`, section 8's 250 held out of every fit apart too."""
    app_settings: AppSettings = ctx.obj
    try:
        selected_worlds = tuple(World(part.strip()) for part in worlds_filter.split(",") if part.strip())
    except ValueError as error:
        raise typer.BadParameter(f"Unknown world in --worlds: {error}") from error
    if not selected_worlds:
        selected_worlds = MADE_WORLDS
    kept_pool_repository = KeptPoolRepository(app_settings.data_dir)
    run_trace_repository = RunTraceRepository(app_settings.data_dir)
    maker = SelectorPools(tolerance_ppm)
    for split in (part.strip() for part in splits.split(",") if part.strip()):
        try:
            kept = kept_pool_repository.load(run_id, split)
        except FileNotFoundError as error:
            raise typer.BadParameter(str(error)) from error
        keys = run_trace_repository.load_connectivity_keys(run_id, split)
        if keys is None or set(keys) != {molecule.molecule_id for molecule in kept.molecules}:
            keys = true_formula_keys(kept, workers)
            run_trace_repository.save_connectivity_keys(run_id, split, keys)
        try:
            worlds = maker.worlds(kept, keys, selected_worlds=selected_worlds)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
        held_ids = frozenset()
        if held_out:
            full_cap = SELECTOR_SPLIT_MOLECULES.get(split)
            if (
                split in SELECTOR_SPLITS
                and full_cap is not None
                and len(kept.molecules) < full_cap
                and (app_settings.data_dir / TRAIN_FILE).is_file()
            ):
                repo = CompetitionDataRepository(app_settings.data_dir)
                keyer = ConnectivityKeyer()
                _, [full_split], _ = validation_splits(
                    repo,
                    repo.read_training_structures(),
                    None,
                    keyer,
                    split,
                    DEFAULT_HELD_OUT_SOURCE,
                    0,
                )
                canonical = canonical_held_out_ids(full_split.solution, keyer.key, held_out)
                present = frozenset(molecule.molecule_id for molecule in kept.molecules)
                held_ids = canonical & present
                typer.echo(
                    f"  {split}: canonical --held-out {held_out} over full split "
                    f"({len(canonical)}/{len(full_split.solution)}) "
                    f"-> {len(held_ids)} held / {len(present) - len(held_ids)} fit in partial {len(present)}-mol trace"
                )
            else:
                held_ids = held_out_ids(kept, keys, held_out)
        try:
            landed_rows = kept_pool_repository.load_landed(run_id, split)
        except FileNotFoundError:
            landed_rows = None
        for made, counts in worlds.values():
            parts = [made]
            if held_ids:
                parts += [
                    split_part(made, held_ids, HELD_SUFFIX, True),
                    split_part(made, held_ids, FIT_SUFFIX, False),
                ]
            for part in parts:
                kept_pool_repository.save(part)
                run_trace_repository.save_connectivity_keys(run_id, part.split, keys)
                if landed_rows is not None:
                    # The form network reads each world's landed shares: the run's, by SMILES (`world_landed`).
                    kept_pool_repository.save_landed(
                        run_id, part.split, world_landed(landed_rows, kept, part), source=f"world of {split}"
                    )
            held_note = ""
            if held_ids:
                held_note = f"; {len(parts[1].molecules)} held out ({parts[1].split}), the rest {parts[2].split}"
            typer.echo(
                f"{counts.split}: {counts.molecules} molecules, {counts.in_pool} with their true structure in the "
                f"pool, {counts.answers_added} answers added{held_note}"
            )


@app.command("o-new-worlds")
def o_new_worlds(
    ctx: typer.Context,
    run_id: Annotated[str, typer.Argument(help="A traced run of the cell o-new (retrieve validate --trace).")],
    splits: Annotated[
        str, typer.Option(help="Its kept splits of the cell: o-new, o-new-held, o-new-fit.")
    ] = "o-new",
    workers: Annotated[int, typer.Option(help="Forked processes that compute keys.")] = 6,
) -> None:
    app_settings: AppSettings = ctx.obj
    kept_pool_repository = KeptPoolRepository(app_settings.data_dir)
    run_trace_repository = RunTraceRepository(app_settings.data_dir)
    try:
        stored = OrganizerNewCellRepository(app_settings.data_dir).load()
    except (FileNotFoundError, ValueError) as error:
        raise typer.BadParameter(str(error)) from error
    part_of = dict(zip(stored.molecules[MOLECULE_ID], stored.molecules[PART], strict=True))
    for split in (part.strip() for part in splits.split(",") if part.strip()):
        try:
            kept = kept_pool_repository.load(run_id, split)
            worlds = worlds_from_sources(run_trace_repository.load_sources(run_id, split))
            parts = world_parts(kept, worlds, part_of)
        except (FileNotFoundError, ValueError) as error:
            raise typer.BadParameter(str(error)) from error
        keys = run_trace_repository.load_connectivity_keys(run_id, split)
        if keys is None or set(keys) != {molecule.molecule_id for molecule in kept.molecules}:
            keys = true_formula_keys(kept, workers)
            run_trace_repository.save_connectivity_keys(run_id, split, keys)
        try:
            landed_rows = kept_pool_repository.load_landed(run_id, split)
        except FileNotFoundError:
            landed_rows = None
        for part in parts:
            kept_pool_repository.save(part)
            run_trace_repository.save_connectivity_keys(
                run_id, part.split, {m.molecule_id: keys[m.molecule_id] for m in part.molecules}
            )
            if landed_rows is not None:
                kept_pool_repository.save_landed(
                    run_id, part.split, world_landed(landed_rows, kept, part), source=f"world of {split}"
                )
            in_pool = sum(
                any(candidate.smiles == molecule.true_smiles for candidate in molecule.pool)
                for molecule in part.molecules
            )
            typer.echo(
                f"{part.split}: {len(part.molecules)} molecules, {in_pool} with their true SMILES in the pool"
            )


@app.command()
def validate(
    ctx: typer.Context,
    read: Annotated[str, typer.Option(help="The run whose cells are read; its kept pools, its profile's order.")],
    form: Annotated[
        str, typer.Option(help="constants: today's sum, its numbers learned (form C); linear: pool-v1 (form A).")
    ] = "constants",
    splits: Annotated[str, typer.Option(help="The read run's splits.")] = ",".join(CELLS),
    pools: Annotated[str, typer.Option(help="Selector pools fitted to besides, RUN:SPLIT,... (section 8).")] = "",
    control: Annotated[
        str | None,
        typer.Option(
            help="cells-out-of-fold: every cell's pools of the other folds are fitted to; shuffled: the same, with a "
            "random candidate of each pool named true; blind: the same, on pool-v1's features that read no spectrum; "
            "swap: the same, each candidate given another candidate's landed shares (the form network)."
        ),
    ] = None,
    pools_out_of_fold: Annotated[
        bool,
        typer.Option(
            help="--pools may be another run's pools of the read molecules: each fold's selector is fitted to the --pools of the other folds alone, by connectivity key, and the read run's pools are only read. The pools' weights are counted over --pools. Not with --control."
        ),
    ] = False,
    make_up: Annotated[
        str, typer.Option(help="The make-up the fit weighs its pools by: 0047, s28 or R,D,P,N.")
    ] = "s28",
    move_to: Annotated[
        str | None,
        typer.Option(help="Move each fold's selector to this make-up by the world prior's shift, with no refit."),
    ] = None,
    stand_at: Annotated[
        str | None,
        typer.Option(
            help="Move each fold's selector to this world prior, R,D,P,N, by the world prior's shift: two fits to other pools are then read believing the same mix, so that they differ in what they learned to tell apart. Not with --move-to."
        ),
    ] = None,
    reader: Annotated[
        str,
        typer.Option(
            help="The form network's reader: sel-n0 (136 numbers), sel-n1 (section 16's network) or sel-n1-spectra "
            "(sel-n1 with no pool-v1 in its encoder)."
        ),
    ] = "sel-n0",
    staged: Annotated[
        bool, typer.Option(help="sel-n1: form C converged and kept, the network trained beside it from zero.")
    ] = False,
    fit_share: Annotated[
        float,
        typer.Option(help="Fit each fold's selector to this share of its training molecules (a learning curve)."),
    ] = 1.0,
    held_out_share: Annotated[
        float, typer.Option(help="sel-n1: the share of the training molecules set aside to stop on (0: none).")
    ] = 0.0,
    standardize: Annotated[
        str | None,
        typer.Option(
            help="Standardize form C's terms within each pool before the weights read them: pool (over every "
            "candidate, terms-z-v1) or best50 (over the profile's best 50, terms-z50-v1)."
        ),
    ] = None,
    extra_term: Annotated[
        str | None,
        typer.Option(
            help="One more term of form C, a column of the kept pools the profile has no weight for: graph (the graph leg's score, this model; feature sets terms-graph-v1 and landed-graph-v1), joint (the joint encoder's, terms-joint-v1 and landed-joint-v1), fingerprint (the fingerprint network's Tanimoto), generated-tower (the spectrum tower reading generated spectra), fingerprint+generated-tower, documentation (the candidate's documentation from --documentation-table, this model: a candidate the table lacks reads 0, and a class 3 split's or a nowhere world's true structure has none) or joint+documentation, fingerprint+documentation (the fingerprint network's column with it), fingerprint-separation (a network's separation score, this model), fingerprint-separation+documentation or fingerprint+fingerprint-separation+documentation; the neighbour sets of this model: neighbour-match+neighbour-likeness, neighbour-likeness, and either beside fingerprint-separation+documentation (also fingerprint-separation+documentation+neighbour-match); the reference evidence of this model (`reference-evidence column`): reference-evidence and fingerprint-separation+documentation+reference-evidence; the round-trip encoder's score of this model (`round-trip-encoder column`): round-trip, fingerprint-separation+documentation+round-trip and documentation+round-trip; its embedding form (`round-trip-encoder embedding-column`): fingerprint-separation+documentation+round-trip+round-trip-few-peaks, and +round-trip-embedding-k8 or -k16 in its place (the few-peak term with the projection's first 8 or 16 coordinates); the analog evidence's max forms of this model, brief 9 (`analogs max-columns`): fingerprint-separation+documentation+analog-max-all (the six columns), +analog-max-main (the three over every analog), or one column's term in its place (analog-max-product, analog-max-tanimoto, analog-best-tanimoto, analog-isomer-product, analog-np-max-product, analog-np-max-tanimoto); the standing row of this model, step 3, computed from the pool and read from no column: fingerprint-separation+documentation+standing-row (eight terms), or one part of it in its place (standing, outside, sizes)."
        ),
    ] = None,
    towers_term: Annotated[
        str,
        typer.Option(
            help="What the term towers reads: towers (tower_score, as the run's places filled it), round-trip (the round-trip encoder's whole score times 0.05: on pools of the towers' places the column round_trip_score of `round-trip-encoder column`), or none (the term dropped)."
        ),
    ] = TowersTerm.TOWERS.value,
    analog_term: Annotated[
        str,
        typer.Option(
            help="What the analog term reads: analog (analog_score, the run's own pick) or reader (reader_analog_score, an arm of `analogs readers`, in its place: replaced, not added), for the read and the fitted pools alike, after the run's own order is read."
        ),
    ] = AnalogTerm.ANALOG.value,
    seeds: Annotated[int, typer.Option(help="Seeds of the folds.")] = 3,
    swap_standing: Annotated[
        bool,
        typer.Option(
            "--swap-standing",
            help="The swap control of the standing row: each pool's standing terms are measured against another molecule's pool's levels, in the fit and in the reading alike. Every other term is the pool's own.",
        ),
    ] = False,
    stable_folds: Annotated[
        bool,
        typer.Option(
            "--stable-folds",
            help="Cut the folds by a hash of each structure's name and the seed alone, so that two readings fitted to other pools hold a shared structure in the same fold. By default the folds are dealt over every structure read, and one more pool moves them all.",
        ),
    ] = False,
    bag: Annotated[
        int,
        typer.Option(
            min=1,
            help="The form network with the reader sel-n0: each fold's selector is the bag of this many fits of its pools, the reading's own fit first, then the same fit under other seeds. Each member's own reading is printed beside the bag's. 1: one fit, as every reading before.",
        ),
    ] = 1,
    until_converged: Annotated[
        bool,
        typer.Option(
            "--until-converged",
            help="Form network: run each fold's reader fit until the whole-pool loss stops falling (`fit_peak_reader` "
            "convergence protocol, `EXP-b-ranking-overhaul`) instead of stopping at 300 steps.",
        ),
    ] = False,
    cut_by_form_c: Annotated[
        bool,
        typer.Option(
            "--cut-by-form-c",
            help="Form network: cut READER_FIRST=60 hard negatives using converged Form-C scores instead of stale hand_scores.",
        ),
    ] = False,
    members_out: Annotated[
        Path | None,
        typer.Option(
            help="--bag: write each read molecule's reciprocal rank by the bag and by each member alone, a row a "
            "seed and molecule, to this CSV."
        ),
    ] = None,
    read_joins_fit: Annotated[
        bool,
        typer.Option(
            help="The 250 join the fit (off by default): a read molecule of the 250's splits joins the fits of the "
            "other folds, by connectivity key, and the 250's splits may be named in --pools."
        ),
    ] = False,
    leaders: Annotated[
        Path | None,
        typer.Option(
            help="Write seed 0's first five candidates of each read molecule, hand order and selector, here."
        ),
    ] = None,
    l2: Annotated[
        float | None, typer.Option(help="The penalty on the numbers' size; by the form when not given.")
    ] = None,
    loss: Annotated[str, typer.Option(help="listwise, or triplet (the form linear).")] = "listwise",
    profile: Annotated[
        str | None, typer.Option(help="The profile the run ordered by; the run's own by default.")
    ] = None,
    pickles: Annotated[Path | None, typer.Option(help="A folder of scratch pickles of kept pools.")] = None,
    leave_out: Annotated[
        Path | None, typer.Option(help="A CSV of molecules (cell, molecule_id) also left out.")
    ] = None,
    workers: Annotated[int, typer.Option(help="Forked processes that rank.")] = 6,
    record: Annotated[
        str | None, typer.Option(help="Record seed 0's reading in the local metrics under this run id.")
    ] = None,
    verdict: Annotated[str, typer.Option(help="The recorded rows' verdict.")] = StudyVerdict.PENDING.value,
    comment: Annotated[str, typer.Option(help="The recorded rows' comment: what it was compared with.")] = "",
    record_each_seed: Annotated[
        bool, typer.Option(help="Also record seeds 1, 2, ... as RUN_ID-s1, RUN_ID-s2 (gate N1 reads every seed).")
    ] = False,
    documentation_rerank: Annotated[
        float | None,
        typer.Option(
            help="The documentation in rank form after the selector's order, at this weight; off when not given. The run's own order it is paired against stays as it is."
        ),
    ] = None,
    documentation_rank_weight: Annotated[
        float, typer.Option(help="--documentation-rerank: how much a place costs, times ln(rank).")
    ] = 1.5,
    documentation_depth: Annotated[
        int, typer.Option(help="--documentation-rerank: how many of the order's first ranks are ordered again.")
    ] = 25,
    documentation_table: Annotated[
        str,
        typer.Option(
            help="The table of documented structures of --documentation-rerank and of the term documentation, "
            "pubchem or pubchemlite."
        ),
    ] = PUBCHEM_TABLE,
    documentation_lock_first: Annotated[
        bool, typer.Option(help="--documentation-rerank: the first place never moves.")
    ] = False,
    pubchem_gate: Annotated[
        float | None,
        typer.Option(
            help="PubChem's leader first after the selector's order: the leader of PubChem's group by S = z(fit) + W x documentation goes first when S is over this threshold, its documentation at least --pubchem-gate-documentation-minimum and the best library score under --pubchem-gate-library-ceiling; off when not given. The same fitted selectors without it are printed beside, paired by molecule, and the gate's counts by split."
        ),
    ] = None,
    pubchem_gate_fit: Annotated[
        str, typer.Option(help="--pubchem-gate: the pool's column the fit is (fingerprint_separation_score, ...).")
    ] = LeaderFit.SEPARATION.value,
    pubchem_gate_documentation_weight: Annotated[
        float, typer.Option(help="--pubchem-gate: W, the documentation's weight in S.")
    ] = 0.15,
    pubchem_gate_documentation_minimum: Annotated[
        float, typer.Option(help="--pubchem-gate: the leader's documentation must be at least this.")
    ] = 5.0,
    pubchem_gate_library_ceiling: Annotated[
        float | None, typer.Option(help="--pubchem-gate: shut when a library score is this or more.")
    ] = 0.9,
    pubchem_gate_table: Annotated[
        Path | None,
        typer.Option(
            help="Write, for every seed and read molecule, the rank under the selector, with the gate's leader always "
            "first and with the fit's own leader always first, beside both leaders' numbers (a CSV): a gate's "
            "thresholds are then read without a run each. Takes the gate's fit and weight."
        ),
    ] = None,
    scores: Annotated[
        str | None,
        typer.Option(
            help="Keep seed 0's score of every pool candidate of each read molecule, by its fold's selector, as validation/selector-scores/NAME.parquet. Not with --documentation-rerank or --pubchem-gate, which reorder after the selector."
        ),
    ] = None,
    true_twins_as_wrong: Annotated[
        bool,
        typer.Option(
            "--true-twins-as-wrong",
            help="Keep the other rows of the true structure (a tautomer under another key, a masked copy) in the "
            "fit's pools as wrong candidates, as every selector fitted until 2026-11-26 was (review S2).",
        ),
    ] = False,
    world_counts_over_read: Annotated[
        bool,
        typer.Option(
            "--world-counts-over-read",
            help="Count a world's molecules for a fit's weights over every molecule read, as every reading until "
            "2026-11-26 did (review S1); by default over the fold's own fitted molecules, so that the fit is at "
            "the named make-up.",
        ),
    ] = False,
    strip_written: Annotated[
        bool | None,
        typer.Option(
            "--strip-written/--no-strip-written",
            help="Strip pure WRITTEN-only candidates when fitting/validating `PoolSelector_R` (auto-enabled when "
            "`dual_arm_arbitrator` or `selector_pool_groups` omits WRITTEN).",
        ),
    ] = None,
) -> None:
    """Section 10's reading of a form on the cells of `--read`, out of fold by connectivity key, paired against the
    run's own order. With `--documentation-rerank` each cell molecule's selector order is passed through the
    documentation in rank form before its rank is read (`src/evaluation/selector_documentation.py`)."""
    app_settings: AppSettings = ctx.obj
    chosen_form = _form(form)
    chosen_l2 = _l2(chosen_form, l2)
    feature_set = _standardized_feature_set(chosen_form, standardize, reader, extra_term)
    chosen_towers_term = _towers_term(towers_term)
    chosen_analog_term = _analog_term(analog_term)
    if chosen_towers_term != TowersTerm.TOWERS and chosen_form == SelectorForm.LINEAR:
        raise typer.BadParameter("--towers-term is the term of form C: the form constants, or network")
    if control == "blind" and chosen_form != SelectorForm.LINEAR:
        raise typer.BadParameter("the blind twin is the form linear's")
    if control == "swap" and chosen_form != SelectorForm.NETWORK:
        raise typer.BadParameter("the swap control is the form network's")
    if chosen_form == SelectorForm.NETWORK:
        # The reader's small tensors gain nothing from many threads, and the rankers fork.
        torch.set_num_threads(4)
    if loss != "listwise" and chosen_form != SelectorForm.LINEAR:
        raise typer.BadParameter("the seven numbers are fitted by the listwise loss")
    if bag > 1 and (chosen_form != SelectorForm.NETWORK or reader != "sel-n0"):
        raise typer.BadParameter("--bag averages fits that differ by their seed: the form network with sel-n0")
    if bag > 1 and (pubchem_gate is not None or documentation_rerank is not None):
        raise typer.BadParameter("--bag reads the selector's own order: not with a reorder after it")
    if control is not None and control not in CONTROLS:
        raise typer.BadParameter(f"--control is one of {', '.join(CONTROLS)}")
    extra_pools = _pool_names(pools)
    if control is None and not extra_pools:
        raise typer.BadParameter("with no selector pools (--pools), read the cells out of fold (--control)")
    if pools_out_of_fold and (control is not None or not extra_pools):
        raise typer.BadParameter("--pools-out-of-fold fits to --pools alone: name them, and no --control")
    rerank_settings = _documentation_rerank_settings(
        documentation_rerank,
        documentation_rank_weight,
        documentation_depth,
        documentation_table,
        documentation_lock_first,
    )
    gate_settings = _pubchem_gate_settings(
        pubchem_gate,
        pubchem_gate_table is not None,
        pubchem_gate_fit,
        pubchem_gate_documentation_weight,
        pubchem_gate_documentation_minimum,
        pubchem_gate_library_ceiling,
        documentation_table,
    )
    if scores is not None and (documentation_rerank is not None or pubchem_gate is not None):
        raise typer.BadParameter("--scores keeps the selector's own scores: not with a reorder after it")
    if scores is not None and SelectorScoreRepository(app_settings.data_dir).exists(scores):
        raise typer.BadParameter(f"selector scores {scores} exist: name the new ones anew")
    validation_pools = sorted({split for _, split in extra_pools if split in VALIDATION_SPLIT_WORLDS})
    if validation_pools and not read_joins_fit:
        raise typer.BadParameter(
            f"{', '.join(validation_pools)} are the 250's: fit to them only with --read-joins-fit"
        )
    chosen_make_up = _make_up(make_up)
    moved_make_up = _make_up(move_to) if move_to is not None else None
    if stand_at is not None and move_to is not None:
        raise typer.BadParameter("--stand-at names a world prior, --move-to a make-up: one of the two")
    # The world prior every fold's selector stands at, whatever its pools gave it (the same parser: four shares).
    stood_prior = _make_up(stand_at) if stand_at is not None else None

    def moved_prior_of(selector: FittedSelector) -> WorldPrior | None:
        if stood_prior is not None:
            return stood_prior
        return selector.moved_prior(moved_make_up) if moved_make_up is not None else None

    reading = _Reading(app_settings, profile, pickles, workers)
    run_profile = reading.profile(read)
    chosen_strip_written = _profile_strips_written(run_profile) if strip_written is None else strip_written
    terms_order = _terms_order(
        run_profile, extra_terms(feature_set), chosen_towers_term, use_selector_settings=True
    )
    if chosen_strip_written and PoolGroupName.WRITTEN in {g.name for g in terms_order.pool_groups}:
        raise typer.BadParameter(
            "--strip-written cannot be combined with a selector order that still includes WRITTEN in pool_groups; "
            "pass a profile with `selector_pool_groups` omitting WRITTEN"
        )
    guard = run_profile.library.confidence
    started = time.perf_counter()
    read_splits = splits.split(",")

    if _can_use_fast_validate(
        reading.kept_pool_repository,
        read,
        read_splits,
        extra_pools,
        pickles=pickles,
        reader=reader,
        swap_standing=swap_standing,
        leaders=leaders,
        rerank_settings=rerank_settings,
        gate_settings=gate_settings,
    ):
        _validate_fast(
            app_settings=app_settings,
            reading=reading,
            read=read,
            read_splits=read_splits,
            extra_pools=extra_pools,
            run_profile=run_profile,
            terms_order=terms_order,
            guard=guard,
            chosen_form=chosen_form,
            chosen_l2=chosen_l2,
            feature_set=feature_set,
            chosen_towers_term=chosen_towers_term,
            chosen_analog_term=chosen_analog_term,
            control=control,
            pools_out_of_fold=pools_out_of_fold,
            make_up=make_up,
            chosen_make_up=chosen_make_up,
            move_to=move_to,
            stand_at=stand_at,
            moved_prior_of=moved_prior_of,
            fit_share=fit_share,
            held_out_share=held_out_share,
            seeds=seeds,
            stable_folds=stable_folds,
            bag=bag,
            until_converged=until_converged,
            cut_by_form_c=cut_by_form_c,
            members_out=members_out,
            read_joins_fit=read_joins_fit,
            loss=loss,
            leave_out=leave_out,
            workers=workers,
            record=record,
            verdict=verdict,
            comment=comment,
            record_each_seed=record_each_seed,
            documentation_table=documentation_table,
            scores=scores,
            pools_text=pools,
            true_twins_as_wrong=true_twins_as_wrong,
            world_counts_over_read=world_counts_over_read,
            started=started,
            strip_written=chosen_strip_written,
        )
        return

    cells = [molecule for split in read_splits for molecule in reading.molecules(read, split)]
    extra = [molecule for run_id, split in extra_pools for molecule in reading.molecules(run_id, split)]
    kept_positions_map: dict[tuple[str, str, str], np.ndarray] = {}
    if chosen_strip_written:
        cells, cell_kept_pos = _strip_written_read_molecules(cells)
        extra, extra_kept_pos = _strip_written_read_molecules(extra)
        kept_positions_map = {**cell_kept_pos, **extra_kept_pos}
    cell_names = {molecule.fold_name for molecule in cells}
    clashing = [molecule.molecule_id for molecule in extra if molecule.fold_name in cell_names]
    if clashing and not pools_out_of_fold:
        raise typer.BadParameter(f"selector pools hold a cell's structure: {', '.join(clashing[:5])}")
    if DOCUMENTATION_TERM in terms_order.extra_terms:
        # The read molecules and the fitted ones by the same table and the same absent rule.
        documented = _with_documentation(app_settings, documentation_table, [*cells, *extra], reading.split_worlds)
        cells, extra = documented[: len(cells)], documented[len(cells) :]
    molecules = [*cells, *extra]
    _echo_extra_terms(terms_order, molecules)
    typer.echo(
        f"Run {read}, profile {run_profile.name} ({run_profile.settings_fingerprint}); {len(cells)} cell molecules, "
        f"{len(extra)} of selector pools; make-up {chosen_make_up.model_dump()}; form {chosen_form.value}, l2 "
        f"{chosen_l2}, loss {loss} ({time.perf_counter() - started:.0f} s)"
    )
    keyer = RememberingKeyer(reading.run_trace_repository.load_ranking_keys(read))
    ranker = SelectorRanker(keyer, run_profile.submitted_groups)
    rerank = (
        _documentation_reranker(app_settings, rerank_settings, cells, reading.split_worlds, keyer, run_profile)
        if rerank_settings is not None
        else None
    )
    gate_leaders, gate_fit_leaders = (
        _pubchem_gate_leaders(app_settings, gate_settings, cells, reading.split_worlds, keyer, run_profile)
        if gate_settings is not None
        else ([], [])
    )
    parent_orderer = pool_orderer(run_profile.order, **run_profile.orderer_settings)
    parent_ranks = ranker.ranks(cells, lambda _: parent_orderer, workers)
    parent = [reciprocal_rank(rank) for rank in parent_ranks]
    stored = [molecule.stored_reciprocal_rank for molecule in cells]
    disagree = sum(s is not None and abs(s - p) > 1e-9 for s, p in zip(stored, parent, strict=True))
    typer.echo(
        f"The run's own order through this code: {disagree} of {len(cells)} molecules differ from the run's ranks"
    )
    if chosen_towers_term != TowersTerm.TOWERS:
        cells, extra = (
            _read_towers_term(reading, cells, chosen_towers_term),
            _read_towers_term(reading, extra, chosen_towers_term),
        )
        molecules = [*cells, *extra]
    if chosen_analog_term != AnalogTerm.ANALOG:
        # After the run's own order is read, as the towers' term: the read and the fitted pools alike.
        cells, extra = _read_analog_term(cells, chosen_analog_term), _read_analog_term(extra, chosen_analog_term)
        molecules = [*cells, *extra]
    left_out = _leave_out(leave_out)
    keep = [(molecule.split, molecule.molecule_id) not in left_out for molecule in cells]
    weights = (
        # Only --pools are fitted to: their weights as a reading of those pools alone gives them.
        np.concatenate([np.zeros(len(cells)), pool_weights(extra, chosen_make_up)])
        if pools_out_of_fold
        else pool_weights(molecules, chosen_make_up)
    )
    landed = _strip_written_landed(
        _landed(reading, chosen_form, [(read, split) for split in splits.split(",")] + extra_pools),
        kept_positions_map,
    )
    pools_read = selector_pools(molecules, chosen_form, terms_order, guard, landed, reader, feature_set)
    if control == "swap":
        pools_read = swapped_tokens(pools_read, np.random.default_rng(0))
    if swap_standing:
        try:
            pools_read = swapped_standing(molecules, pools_read, terms_order, np.random.default_rng(0))
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error

    reads_standing = bool(set(terms_order.extra_terms) & set(STANDING_ROW_TERMS))

    def read_terms(i: int) -> ConstantTerms | None:
        """A pool's terms as its fold's selector was fitted to them, for an order with a standing term: the row's
        levels leave out a class 3 split's masked copies (`standing_present`), and under the swap control they are
        another molecule's. None otherwise: the selector computes the terms from the pool."""
        if not reads_standing:
            return None
        pool = pools_read[i]
        return ConstantTerms(terms=pool.features, groups=pool.groups, unpenalized=pool.unpenalized)

    blind_columns = (
        np.array([i for i, name in enumerate(POOL_FEATURE_NAMES) if name.startswith(BLIND_PREFIXES)])
        if control == "blind"
        else None
    )
    by_seed: list[PairedReading] = []
    ranks_by_seed: list[list[int | None]] = []
    # --bag: for each seed, each member's ranks of the read molecules by that member alone.
    member_ranks_by_seed: list[list[list[int | None]]] = []
    gate_rows: list[dict] = []
    # The read molecules that some fold's fit holds: t1's out of fold, the cells' under a control; never the 250's.
    joined: set[int] = set()
    for seed in range(seeds):
        folds = structure_folds(molecules, seed, stable=stable_folds)
        rng = np.random.default_rng(seed) if control == "shuffled" else None
        fitted_by_fold: dict[int, tuple[FittedSelector, WorldPrior | None]] = {}
        members_by_fold: dict[int, list[FittedSelector]] = {}
        fold_fit_cache: dict[tuple[int, ...], tuple[FittedSelector, WorldPrior | None, list[FittedSelector]]] = {}
        units = []
        for held in range(int(folds.max()) + 1):
            inside = fit_members(molecules, len(cells), folds, held, control, read_joins_fit, pools_out_of_fold)
            joined.update(i for i in inside if i < len(cells))
            cache_key = tuple(inside) if (fit_share == 1.0 and not held_out_share and rng is None) else None
            if cache_key is not None and cache_key in fold_fit_cache:
                fitted, moved_prior, members = fold_fit_cache[cache_key]
                if chosen_form != SelectorForm.LINEAR:
                    units.append(np.array(fitted.weights) / fitted.weights[0])
                fitted_by_fold[held] = (fitted, moved_prior)
                members_by_fold[held] = members
                continue
            if fit_share < 1.0:
                # The learning curve: a share of the training folds' molecules, by connectivity key, the same

                names = sorted({molecules[i].fold_name for i in inside})
                kept_names = set(
                    np.random.default_rng([seed, held, 7])
                    .choice(names, size=max(1, round(fit_share * len(names))), replace=False)
                    .tolist()
                )
                inside = [i for i in inside if molecules[i].fold_name in kept_names]
            held_pools, held_members = None, []
            if held_out_share:
                # A tenth of the training folds' molecules, by connectivity key, for stopping (section 16).
                names = sorted({molecules[i].fold_name for i in inside})
                chosen_names = set(
                    np.random.default_rng([seed, held])
                    .choice(names, size=max(1, int(held_out_share * len(names))), replace=False)
                    .tolist()
                )
                held_members = [i for i in inside if molecules[i].fold_name in chosen_names]
                inside = [i for i in inside if molecules[i].fold_name not in chosen_names]
                held_weights = (
                    weights
                    if world_counts_over_read
                    else pool_weights(molecules, chosen_make_up, [*inside, *held_members])
                )
                held_pools = labelled_pools(
                    molecules, pools_read, held_weights, held_members, true_twins_as_wrong=true_twins_as_wrong
                )
            if not world_counts_over_read:
                weights = pool_weights(molecules, chosen_make_up, [*inside, *held_members])
            fit_pools = labelled_pools(
                molecules, pools_read, weights, inside, rng, blind_columns, true_twins_as_wrong
            )
            # One fit, or a bag's members: the reading's own fit first, then the same fit under other seeds.
            members = [
                _fitted(
                    terms_order,
                    _fit(
                        chosen_form,
                        terms_order,
                        fit_pools,
                        chosen_l2,
                        loss,
                        control == "blind",
                        seed + member * BAG_SEED_STEP,
                        staged,
                        held_pools,
                        feature_set,
                        until_converged=until_converged,
                        cut_by_form_c=cut_by_form_c,
                    ),
                    fit_pools,
                    [molecules[i] for i in inside],
                    chosen_make_up,
                    guard,
                    chosen_l2,
                    (),
                    SelectorExposure.SELECTOR_POOLS,
                    documentation_table,
                    true_twins_left_out=not true_twins_as_wrong,
                )
                for member in range(bag)
            ]
            fitted = bagged_selector(members, code_version(ROOT_DIR)) if bag > 1 else members[0]
            moved_prior = moved_prior_of(fitted)
            if cache_key is not None:
                fold_fit_cache[cache_key] = (fitted, moved_prior, members)
            if chosen_form != SelectorForm.LINEAR:
                units.append(np.array(fitted.weights) / fitted.weights[0])
            fitted_by_fold[held] = (fitted, moved_prior)
            members_by_fold[held] = members

        def orderer_of(i: int, folds=folds, fitted_by_fold=fitted_by_fold) -> BasePoolOrderer:
            fitted, moved = fitted_by_fold[int(folds[i])]
            pool = pools_read[i]
            orderer = selector_orderer(
                fitted,
                run_profile.order,
                run_profile.selector_orderer_settings,
                moved,
                pool.peak_tokens,
                pool.network_inputs,
                read_terms(i),
            )
            return rerank(i, orderer) if rerank is not None else orderer

        if chosen_form == SelectorForm.NETWORK:
            # The reader runs here, before the rankers fork: torch is not used in a forked process.
            made = [orderer_of(i) for i in range(len(cells))]
            ranks = ranker.ranks(cells, lambda i, made=made: made[i], workers)
        else:
            ranks = ranker.ranks(cells, orderer_of, workers)
        if gate_settings is not None:
            selector_order = (lambda i, made=made: made[i]) if chosen_form == SelectorForm.NETWORK else orderer_of
            ranks, table_rows = _pubchem_gate_reading(
                seed, cells, ranker, selector_order, ranks, gate_leaders, gate_fit_leaders, pubchem_gate, workers
            )
            gate_rows.extend(table_rows)
        ranks_by_seed.append(ranks)
        if bag > 1:
            # Each member alone, on the same folds: what one fit of the recipe reads, beside what their bag reads.
            member_ranks = []
            for member in range(bag):
                made_alone = [
                    selector_orderer(
                        members_by_fold[int(folds[i])][member],
                        run_profile.order,
                        run_profile.selector_orderer_settings,
                        moved_prior_of(members_by_fold[int(folds[i])][member]),
                        pools_read[i].peak_tokens,
                        pools_read[i].network_inputs,
                        read_terms(i),
                    )
                    for i in range(len(cells))
                ]
                member_ranks.append(ranker.ranks(cells, lambda i, made_alone=made_alone: made_alone[i], workers))
            member_ranks_by_seed.append(member_ranks)
        if seed == 0 and scores is not None:
            score_rows: list[dict] = []
            for i, molecule in enumerate(cells):
                orderer = made[i] if chosen_form == SelectorForm.NETWORK else orderer_of(i)
                fitted = fitted_by_fold[int(folds[i])][0]
                score_rows += selector_score_rows(
                    molecule,
                    orderer.scores(list(molecule.molecule.pool)),
                    fitted.guard_confidence,
                    fitted.scale,
                    int(folds[i]),
                    ranks[i],
                )
            recipes = {fold_fit.recipe() for fold_fit, _ in fitted_by_fold.values()}
            saved = SelectorScoreRepository(app_settings.data_dir).save(
                SelectorScoresAbout(
                    name=scores,
                    read_run=read,
                    splits=tuple(splits.split(",")),
                    recipe=next(iter(recipes)),
                    method=f"selector validate, form {chosen_form.value}, {control or 'protocol'}, make-up {make_up}, "
                    f"pools {pools or 'none'}"
                    + (
                        f", {_extra_terms_described(terms_order, documentation_table)}"
                        if terms_order.extra_terms
                        else ""
                    ),
                    seed=seed,
                    molecules=len(cells),
                    candidates=len(score_rows),
                    code=code_version(ROOT_DIR),
                ),
                score_rows,
            )
            typer.echo(f"  seed 0's scores of {len(score_rows)} pool candidates: {saved}")
        if seed == 0 and leaders is not None:
            rows = []
            for i, molecule in enumerate(cells):
                selector_order = made[i] if chosen_form == SelectorForm.NETWORK else orderer_of(i)
                rows += leader_rows(molecule, "hand", parent_orderer.ordered(list(molecule.molecule.pool)))
                rows += leader_rows(molecule, "selector", selector_order.ordered(list(molecule.molecule.pool)))
            leaders.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(leaders, index=False)
            typer.echo(f"  seed 0's leaders: {leaders}")
        result = paired_reading(cells, ranks, parent)
        by_seed.append(result)
        typer.echo(f"seed {seed}:")
        if units:
            typer.echo("  the folds' numbers, mean " + _units_line(terms_order, tuple(np.mean(units, axis=0))))
            typer.echo("  the folds' spread: " + ", ".join(f"{s:.3f}" for s in np.std(units, axis=0)[1:]))
        _echo_reading(f"against {read}", result)
        if seed == 0:
            _echo_hits(result)
        if left_out:
            _echo_reading(f"without the {len(left_out)} left out", paired_reading(cells, ranks, parent, keep=keep))
    joined_250 = sum(cells[i].split in VALIDATION_SPLIT_WORLDS for i in joined)
    typer.echo(
        f"Read molecules that joined a fold's fit: {len(joined)} of {len(cells)}; of the 250's splits: {joined_250}"
    )
    typer.echo(f"The mean of {seeds} seeds:")
    for position, cell in enumerate(by_seed[0].cells):
        values = [reading.cells[position].mrr for reading in by_seed]
        differences = [reading.cells[position].difference for reading in by_seed]
        spread = np.std(values, ddof=1) if seeds > 1 else 0.0
        typer.echo(
            f"  {cell.split}: MRR@25 {np.mean(values):.4f} (seeds' spread {spread:.4f}), against {read} "
            f"{np.mean(differences):+.4f}"
        )
    for position, row in enumerate(by_seed[0].test_like):
        values = [reading.test_like[position].difference for reading in by_seed]
        typer.echo(
            f"  test-like ({row.make_up}) against {read}: {np.mean(values):+.4f} (seeds: "
            + ", ".join(f"{value:+.4f}" for value in values)
            + f"; seed 0's standard error {row.standard_error:.4f})"
        )
    if pubchem_gate_table is not None:
        pubchem_gate_table.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(gate_rows).to_csv(pubchem_gate_table, index=False)
        typer.echo(f"The gate's table: {pubchem_gate_table} ({len(gate_rows)} rows)")
    if bag > 1:
        _echo_bag(cells, ranks_by_seed, member_ranks_by_seed, members_out)
    reading.run_trace_repository.save_ranking_keys(read, keyer.known)
    seconds = time.perf_counter() - started
    typer.echo(f"({seconds:.0f} s)")
    if record:
        method = (
            f"pool selector, form {chosen_form.value}, out of fold on {read}'s kept pools ({control or 'protocol'}), "
            + (f"fitted to {pools} out of fold, " if pools_out_of_fold else "")
            + f"make-up {make_up}"
            + (f" moved to {move_to}" if move_to else "")
            + (f", standing at the world prior {stand_at}" if stand_at else "")
            + (f", each fold's selector a bag of {bag} fits" if bag > 1 else "")
            + (", the folds by structure name alone (--stable-folds)" if stable_folds else "")
            + (
                ", the standing row measured against another molecule's pool (--swap-standing)"
                if swap_standing
                else ""
            )
            + (f", reader {reader}" if chosen_form == SelectorForm.NETWORK else "")
            + (f", {_extra_terms_described(terms_order, documentation_table)}" if terms_order.extra_terms else "")
            + (f", towers term {chosen_towers_term.value}" if chosen_towers_term != TowersTerm.TOWERS else "")
            + (f", analog term {chosen_analog_term.value}" if chosen_analog_term != AnalogTerm.ANALOG else "")
            + (f", {rerank_settings.described()}" if rerank_settings is not None else "")
            + (f", {gate_settings.described()}" if gate_settings is not None and pubchem_gate is not None else "")
            + f", seed 0 of {seeds} (spec 0052)"
        )
        _record(
            app_settings,
            record,
            cells,
            ranks_by_seed[0],
            method,
            StudyVerdict(verdict),
            comment,
            run_profile,
            seconds,
        )
        if record_each_seed:
            for seed in range(1, seeds):
                _record(
                    app_settings,
                    f"{record}-s{seed}",
                    cells,
                    ranks_by_seed[seed],
                    method.replace("seed 0 of", f"seed {seed} of"),
                    StudyVerdict(verdict),
                    comment,
                    run_profile,
                    seconds,
                )


def _can_use_fast_validate(
    kept_repo: KeptPoolRepository,
    read: str,
    read_splits: list[str],
    extra_pools: list[tuple[str, str]],
    *,
    pickles: Path | None,
    reader: str,
    swap_standing: bool,
    leaders: Path | None,
    rerank_settings,
    gate_settings,
) -> bool:
    """Whether `validate` can run on the memory-lean columnar path (bit-exact with the legacy path)."""
    if (
        pickles is not None
        or reader != "sel-n0"
        or swap_standing
        or leaders is not None
        or rerank_settings is not None
        or gate_settings is not None
    ):
        return False
    all_pairs = [(read, split) for split in read_splits] + list(extra_pools)
    return all((kept_repo.split_dir(r, s) / MANIFEST_FILE).exists() for r, s in all_pairs)


def _validate_fast_target(
    *,
    app_settings: AppSettings,
    reading: "_Reading",
    read: str,
    read_splits: list[str],
    extra: list[CompactReadMolecule],
    extra_pools_read: list,
    extra_run_names: list[tuple[str, str]],
    extra_term_counts: tuple[dict[str, int], dict[str, int]],
    run_profile: PipelineProfile,
    terms_order: TermsOrder,
    guard: float | None,
    chosen_form: SelectorForm,
    chosen_l2: float,
    feature_set: str | None,
    chosen_towers_term: TowersTerm,
    chosen_analog_term: AnalogTerm,
    control: str | None,
    pools_out_of_fold: bool,
    make_up: str,
    chosen_make_up: WorldPrior,
    move_to: str | None,
    stand_at: str | None,
    moved_prior_of,
    fit_share: float,
    held_out_share: float,
    seeds: int,
    stable_folds: bool,
    bag: int,
    until_converged: bool,
    members_out: Path | None,
    read_joins_fit: bool,
    loss: str,
    leave_out: Path | None,
    workers: int,
    record: str | None,
    verdict: str,
    comment: str,
    record_each_seed: bool,
    documentation_table: str,
    scores: str | None,
    pools_text: str,
    true_twins_as_wrong: bool,
    world_counts_over_read: bool,
    started: float,
    documented_structures=None,
    shared_fit_cache: dict | None = None,
    cut_by_form_c: bool = False,
    strip_written: bool = False,
) -> None:
    """Execute one target of `selector validate` on the columnar fast path (optionally reusing loaded `extra` pools
    and `shared_fit_cache` across multiple targets in `validate-batch`)."""
    parent_terms_order = _terms_order(run_profile)
    if chosen_towers_term != TowersTerm.TOWERS:
        try:
            towers_term_read_molecules([], chosen_towers_term, run_profile.towers_term)
        except ValueError as error:
            raise typer.BadParameter(f"{read}: {error}") from error

    cell_names_pairs = [(read, s) for s in read_splits]
    doc_for_cells = documented_structures
    if doc_for_cells is None and DOCUMENTATION_TERM in terms_order.extra_terms:
        doc_keys = split_structure_keys(reading.kept_pool_repository, cell_names_pairs)
        doc_for_cells = _documented_structures(
            DocumentedStructureRepository(app_settings.data_dir),
            None if documentation_table == PUBCHEMLITE_TABLE else documentation_table,
            doc_keys,
        )

    string_cache: dict[str, str] = {}
    cells: list[CompactReadMolecule] = []
    cell_pools: list = []
    e_missing = dict(extra_term_counts[0])
    e_total = dict(extra_term_counts[1])
    rt_missing = rt_total = an_missing = an_total = 0

    for split in read_splits:
        try:
            loaded = load_compact_split(
                reading.kept_pool_repository,
                reading.run_trace_repository,
                read,
                split,
                form=chosen_form,
                terms_order=terms_order,
                parent_terms_order=parent_terms_order,
                guard_confidence=guard,
                feature_set=feature_set,
                towers_term=chosen_towers_term,
                places_term=run_profile.towers_term,
                analog_term=chosen_analog_term,
                submitted_groups=run_profile.submitted_groups,
                documented_structures=doc_for_cells,
                keep_ranking_data=True,
                load_tokens=chosen_form == SelectorForm.NETWORK,
                keep_unlabellable_tokens=True,
                string_cache=string_cache,
                strip_written=strip_written,
            )
        except (FileNotFoundError, ValueError) as error:
            raise typer.BadParameter(str(error)) from error
        cells.extend(loaded.molecules)
        cell_pools.extend(loaded.pools)
        for term, cnt in loaded.extra_missing.items():
            e_missing[term] = e_missing.get(term, 0) + cnt
            e_total[term] = e_total.get(term, 0) + loaded.extra_total[term]
        rt_missing += loaded.towers_missing
        rt_total += loaded.towers_total
        an_missing += loaded.analog_missing
        an_total += loaded.analog_total
    del string_cache
    if documented_structures is None:
        del doc_for_cells

    cell_fold_names = {m.fold_name for m in cells}
    clashing = [m.molecule_id for m in extra if m.fold_name in cell_fold_names]
    if clashing and not pools_out_of_fold:
        raise typer.BadParameter(f"selector pools hold a cell's structure: {', '.join(clashing[:5])}")

    if chosen_towers_term == TowersTerm.ROUND_TRIP and run_profile.towers_term == TowersTerm.TOWERS:
        if rt_total and rt_missing == rt_total:
            raise typer.BadParameter(
                f"{read}: no pool candidate has round_trip_score: read pools that hold it (`round-trip-encoder column`)"
            )
        typer.echo(
            f"the term towers read as the round-trip encoder's score times 0.05 on {read}: {rt_missing} of {rt_total} "
            "pool candidates have no round_trip_score and read 0"
        )
    if chosen_analog_term == AnalogTerm.READER:
        if an_total and an_missing == an_total:
            raise typer.BadParameter(f"{read}: no pool candidate has reader_analog_score (`analogs readers`)")
        typer.echo(
            f"the analog term read as the reader's analog evidence on {read}: {an_missing} of {an_total} pool "
            "candidates have none and read 0"
        )

    computed_standing = [term for term in terms_order.extra_terms if term in STANDING_ROW_TERMS]
    if computed_standing:
        typer.echo(
            f"the terms {', '.join(computed_standing)}: computed from each pool's own terms and kinds "
            "(the standing row)"
        )
    for term in terms_order.extra_terms:
        if term in STANDING_ROW_TERMS:
            continue
        field = " and ".join(extra_term_columns(term))
        total, missing = e_total.get(term, 0), e_missing.get(term, 0)
        if total and missing == total:
            raise typer.BadParameter(f"no pool candidate has the term {term} ({field}): read pools that hold it")
        typer.echo(f"the term {term}: {missing} of {total} pool candidates have no {field} and read 0")

    molecules = [*cells, *extra]
    pools_read = [*cell_pools, *extra_pools_read]
    typer.echo(
        f"Run {read}, profile {run_profile.name} ({run_profile.settings_fingerprint}); {len(cells)} cell molecules, "
        f"{len(extra)} of selector pools; make-up {chosen_make_up.model_dump()}; form {chosen_form.value}, l2 "
        f"{chosen_l2}, loss {loss} ({time.perf_counter() - started:.0f} s)"
    )

    keyer = RememberingKeyer(reading.run_trace_repository.load_ranking_keys(read))
    parent_ranks = rank_compact_molecules(cells, [m.parent_scores for m in cells], keyer, workers)
    parent = [reciprocal_rank(rank) for rank in parent_ranks]
    stored = [m.stored_reciprocal_rank for m in cells]
    disagree = sum(s is not None and abs(s - p) > 1e-9 for s, p in zip(stored, parent, strict=True))
    typer.echo(
        f"The run's own order through this code: {disagree} of {len(cells)} molecules differ from the run's ranks"
    )
    # Free parent_scores now that parent_ranks are computed.
    for m in cells:
        m.parent_scores = None

    left_out = _leave_out(leave_out)
    keep = [(m.split, m.molecule_id) not in left_out for m in cells]
    weights = (
        np.concatenate([np.zeros(len(cells)), pool_weights(extra, chosen_make_up)])
        if pools_out_of_fold
        else pool_weights(molecules, chosen_make_up)
    )
    if control == "swap":
        pools_read = swapped_tokens(pools_read, np.random.default_rng(0))

    blind_columns = (
        np.array([i for i, name in enumerate(POOL_FEATURE_NAMES) if name.startswith(BLIND_PREFIXES)])
        if control == "blind"
        else None
    )
    by_seed: list[PairedReading] = []
    ranks_by_seed: list[list[int | None]] = []
    member_ranks_by_seed: list[list[list[int | None]]] = []
    joined: set[int] = set()
    cell_count = len(cells)

    for seed in range(seeds):
        folds = structure_folds(molecules, seed, stable=stable_folds)
        rng = np.random.default_rng(seed) if control == "shuffled" else None
        fitted_by_fold: dict[int, tuple[FittedSelector, WorldPrior | None]] = {}
        members_by_fold: dict[int, list[FittedSelector]] = {}
        local_fit_cache: dict[tuple[int, ...], tuple[FittedSelector, WorldPrior | None, list[FittedSelector]]] = {}
        units = []

        for held in range(int(folds.max()) + 1):
            inside = fit_members(molecules, cell_count, folds, held, control, read_joins_fit, pools_out_of_fold)
            joined.update(i for i in inside if i < cell_count)
            can_cache = fit_share == 1.0 and not held_out_share and rng is None
            local_key = tuple(inside) if can_cache else None
            # Cross-target cache key when every training molecule comes from the shared `--pools`.
            extra_only = can_cache and not world_counts_over_read and all(i >= cell_count for i in inside)
            shared_key = (
                (seed, tuple(i - cell_count for i in inside))
                if (extra_only and shared_fit_cache is not None)
                else None
            )

            cached = None
            if shared_key is not None and shared_key in shared_fit_cache:
                cached = shared_fit_cache[shared_key]
            elif local_key is not None and local_key in local_fit_cache:
                cached = local_fit_cache[local_key]

            if cached is not None:
                fitted, moved_prior, members = cached
                if chosen_form != SelectorForm.LINEAR:
                    units.append(np.array(fitted.weights) / fitted.weights[0])
                fitted_by_fold[held] = (fitted, moved_prior)
                members_by_fold[held] = members
                continue

            if fit_share < 1.0:
                names = sorted({molecules[i].fold_name for i in inside})
                kept_names = set(
                    np.random.default_rng([seed, held, 7])
                    .choice(names, size=max(1, round(fit_share * len(names))), replace=False)
                    .tolist()
                )
                inside = [i for i in inside if molecules[i].fold_name in kept_names]
            held_pools, held_members = None, []
            if held_out_share:
                names = sorted({molecules[i].fold_name for i in inside})
                chosen_names = set(
                    np.random.default_rng([seed, held])
                    .choice(names, size=max(1, int(held_out_share * len(names))), replace=False)
                    .tolist()
                )
                held_members = [i for i in inside if molecules[i].fold_name in chosen_names]
                inside = [i for i in inside if molecules[i].fold_name not in chosen_names]
                held_weights = (
                    weights
                    if world_counts_over_read
                    else pool_weights(molecules, chosen_make_up, [*inside, *held_members])
                )
                held_pools = compact_labelled_pools(
                    molecules, pools_read, held_weights, held_members, true_twins_as_wrong=true_twins_as_wrong
                )
            if not world_counts_over_read:
                weights = pool_weights(molecules, chosen_make_up, [*inside, *held_members])
            fit_pools = compact_labelled_pools(
                molecules, pools_read, weights, inside, rng, blind_columns, true_twins_as_wrong
            )
            members = [
                _fitted(
                    terms_order,
                    _fit(
                        chosen_form,
                        terms_order,
                        fit_pools,
                        chosen_l2,
                        loss,
                        control == "blind",
                        seed + member * BAG_SEED_STEP,
                        False,
                        held_pools,
                        feature_set,
                        until_converged=until_converged,
                        cut_by_form_c=cut_by_form_c,
                    ),
                    fit_pools,
                    [molecules[i] for i in inside],
                    chosen_make_up,
                    guard,
                    chosen_l2,
                    (),
                    SelectorExposure.SELECTOR_POOLS,
                    documentation_table,
                    true_twins_left_out=not true_twins_as_wrong,
                )
                for member in range(bag)
            ]
            fitted = bagged_selector(members, code_version(ROOT_DIR)) if bag > 1 else members[0]
            moved_prior = moved_prior_of(fitted)
            if local_key is not None:
                local_fit_cache[local_key] = (fitted, moved_prior, members)
            if shared_key is not None and shared_fit_cache is not None:
                shared_fit_cache[shared_key] = (fitted, moved_prior, members)
            if chosen_form != SelectorForm.LINEAR:
                units.append(np.array(fitted.weights) / fitted.weights[0])
            fitted_by_fold[held] = (fitted, moved_prior)
            members_by_fold[held] = members

        # Build PeakReaderNetwork once per fold (instead of per molecule!).
        networks_by_fold: dict[int, PeakReaderNetwork | None] = {
            fold: (PeakReaderNetwork.of(f.reader_weights) if chosen_form == SelectorForm.NETWORK else None)
            for fold, (f, _) in fitted_by_fold.items()
        }
        scores_list = [
            score_compact_pool(
                cells[i],
                pools_read[i],
                fitted_by_fold[int(folds[i])][0],
                terms_order,
                fitted_by_fold[int(folds[i])][1],
                networks_by_fold[int(folds[i])],
            )
            for i in range(cell_count)
        ]
        ranks = rank_compact_molecules(cells, scores_list, keyer, workers)
        ranks_by_seed.append(ranks)

        if bag > 1:
            member_ranks = []
            for member in range(bag):
                m_nets = {
                    fold: PeakReaderNetwork.of(members_by_fold[fold][member].reader_weights)
                    for fold in members_by_fold
                }
                m_scores = [
                    score_compact_pool(
                        cells[i],
                        pools_read[i],
                        members_by_fold[int(folds[i])][member],
                        terms_order,
                        moved_prior_of(members_by_fold[int(folds[i])][member]),
                        m_nets[int(folds[i])],
                    )
                    for i in range(cell_count)
                ]
                member_ranks.append(rank_compact_molecules(cells, m_scores, keyer, workers))
            member_ranks_by_seed.append(member_ranks)

        if seed == 0 and scores is not None:
            scales_list = [fitted_by_fold[int(folds[i])][0].scale for i in range(cell_count)]
            folds_list = [int(folds[i]) for i in range(cell_count)]
            score_cols = compact_score_columns(cells, scores_list, guard, scales_list, folds_list, ranks)
            recipes = {fold_fit.recipe() for fold_fit, _ in fitted_by_fold.values()}
            n_cands = len(score_cols["score"])
            saved = SelectorScoreRepository(app_settings.data_dir).save_columns(
                SelectorScoresAbout(
                    name=scores,
                    read_run=read,
                    splits=tuple(read_splits),
                    recipe=next(iter(recipes)),
                    method=f"selector validate, form {chosen_form.value}, {control or 'protocol'}, make-up {make_up}, "
                    f"pools {pools_text or 'none'}"
                    + (
                        f", {_extra_terms_described(terms_order, documentation_table)}"
                        if terms_order.extra_terms
                        else ""
                    ),
                    seed=seed,
                    molecules=cell_count,
                    candidates=n_cands,
                    code=code_version(ROOT_DIR),
                ),
                score_cols,
            )
            del score_cols
            typer.echo(f"  seed 0's scores of {n_cands} pool candidates: {saved}")

        result = paired_reading(cells, ranks, parent)
        by_seed.append(result)
        typer.echo(f"seed {seed}:")
        if units:
            typer.echo("  the folds' numbers, mean " + _units_line(terms_order, tuple(np.mean(units, axis=0))))
            typer.echo("  the folds' spread: " + ", ".join(f"{s:.3f}" for s in np.std(units, axis=0)[1:]))
        _echo_reading(f"against {read}", result)
        if seed == 0:
            _echo_hits(result)
        if left_out:
            _echo_reading(f"without the {len(left_out)} left out", paired_reading(cells, ranks, parent, keep=keep))

    joined_250 = sum(cells[i].split in VALIDATION_SPLIT_WORLDS for i in joined)
    typer.echo(
        f"Read molecules that joined a fold's fit: {len(joined)} of {cell_count}; of the 250's splits: {joined_250}"
    )
    typer.echo(f"The mean of {seeds} seeds:")
    for position, cell in enumerate(by_seed[0].cells):
        values = [reading.cells[position].mrr for reading in by_seed]
        differences = [reading.cells[position].difference for reading in by_seed]
        spread = np.std(values, ddof=1) if seeds > 1 else 0.0
        typer.echo(
            f"  {cell.split}: MRR@25 {np.mean(values):.4f} (seeds' spread {spread:.4f}), against {read} "
            f"{np.mean(differences):+.4f}"
        )
    for position, row in enumerate(by_seed[0].test_like):
        values = [reading.test_like[position].difference for reading in by_seed]
        typer.echo(
            f"  test-like ({row.make_up}) against {read}: {np.mean(values):+.4f} (seeds: "
            + ", ".join(f"{value:+.4f}" for value in values)
            + f"; seed 0's standard error {row.standard_error:.4f})"
        )
    if bag > 1:
        _echo_bag(cells, ranks_by_seed, member_ranks_by_seed, members_out)
    reading.run_trace_repository.save_ranking_keys(read, keyer.known)
    seconds = time.perf_counter() - started
    typer.echo(f"({seconds:.0f} s)")
    if record:
        method = (
            f"pool selector, form {chosen_form.value}, out of fold on {read}'s kept pools ({control or 'protocol'}), "
            + (f"fitted to {pools_text} out of fold, " if pools_out_of_fold else "")
            + f"make-up {make_up}"
            + (f" moved to {move_to}" if move_to else "")
            + (f", standing at the world prior {stand_at}" if stand_at else "")
            + (f", each fold's selector a bag of {bag} fits" if bag > 1 else "")
            + (", the folds by structure name alone (--stable-folds)" if stable_folds else "")
            + (", reader sel-n0" if chosen_form == SelectorForm.NETWORK else "")
            + (f", {_extra_terms_described(terms_order, documentation_table)}" if terms_order.extra_terms else "")
            + (f", towers term {chosen_towers_term.value}" if chosen_towers_term != TowersTerm.TOWERS else "")
            + (f", analog term {chosen_analog_term.value}" if chosen_analog_term != AnalogTerm.ANALOG else "")
            + f", seed 0 of {seeds} (spec 0052)"
        )
        _record(
            app_settings,
            record,
            cells,
            ranks_by_seed[0],
            method,
            StudyVerdict(verdict),
            comment,
            run_profile,
            seconds,
        )
        if record_each_seed:
            for seed in range(1, seeds):
                _record(
                    app_settings,
                    f"{record}-s{seed}",
                    cells,
                    ranks_by_seed[seed],
                    method.replace("seed 0 of", f"seed {seed} of"),
                    StudyVerdict(verdict),
                    comment,
                    run_profile,
                    seconds,
                )


def _load_extra_pools_compact(
    app_settings: AppSettings,
    reading: "_Reading",
    extra_pools: list[tuple[str, str]],
    run_profile: PipelineProfile,
    terms_order: TermsOrder,
    guard: float | None,
    chosen_form: SelectorForm,
    feature_set: str | None,
    chosen_towers_term: TowersTerm,
    chosen_analog_term: AnalogTerm,
    documentation_table: str,
    keep_unlabellable_tokens: bool,
    strip_written: bool = False,
) -> tuple[list[CompactReadMolecule], list, dict[str, int], dict[str, int]]:
    """Load shared `--pools` once in compact columnar form (`keep_ranking_data=False`), freeing temp tables."""
    if not extra_pools:
        return [], [], {}, {}
    documented = None
    if DOCUMENTATION_TERM in terms_order.extra_terms:
        doc_keys = split_structure_keys(reading.kept_pool_repository, extra_pools)
        documented = _documented_structures(
            DocumentedStructureRepository(app_settings.data_dir),
            None if documentation_table == PUBCHEMLITE_TABLE else documentation_table,
            doc_keys,
        )
    extra: list[CompactReadMolecule] = []
    extra_p: list = []
    e_missing: dict[str, int] = {}
    e_total: dict[str, int] = {}
    rt_by_run: dict[str, list[int]] = {}
    an_by_run: dict[str, list[int]] = {}
    string_cache: dict[str, str] = {}
    for run_id, split in extra_pools:
        pool_profile = reading.profile(run_id)
        if chosen_towers_term != TowersTerm.TOWERS:
            try:
                towers_term_read_molecules([], chosen_towers_term, pool_profile.towers_term)
            except ValueError as error:
                raise typer.BadParameter(f"{run_id}: {error}") from error
        try:
            loaded = load_compact_split(
                reading.kept_pool_repository,
                reading.run_trace_repository,
                run_id,
                split,
                form=chosen_form,
                terms_order=terms_order,
                parent_terms_order=None,
                guard_confidence=guard,
                feature_set=feature_set,
                towers_term=chosen_towers_term,
                places_term=pool_profile.towers_term,
                analog_term=chosen_analog_term,
                submitted_groups=run_profile.submitted_groups,
                documented_structures=documented,
                keep_ranking_data=False,
                load_tokens=chosen_form == SelectorForm.NETWORK,
                keep_unlabellable_tokens=keep_unlabellable_tokens,
                string_cache=string_cache,
                strip_written=strip_written,
            )
        except (FileNotFoundError, ValueError) as error:
            raise typer.BadParameter(str(error)) from error
        extra.extend(loaded.molecules)
        extra_p.extend(loaded.pools)
        for term, cnt in loaded.extra_missing.items():
            e_missing[term] = e_missing.get(term, 0) + cnt
            e_total[term] = e_total.get(term, 0) + loaded.extra_total[term]
        if chosen_towers_term == TowersTerm.ROUND_TRIP and pool_profile.towers_term == TowersTerm.TOWERS:
            counts = rt_by_run.setdefault(run_id, [0, 0])
            counts[0] += loaded.towers_missing
            counts[1] += loaded.towers_total
        if chosen_analog_term == AnalogTerm.READER:
            counts = an_by_run.setdefault(run_id, [0, 0])
            counts[0] += loaded.analog_missing
            counts[1] += loaded.analog_total
    del documented, string_cache
    for run_id, (missing, total) in rt_by_run.items():
        if total and missing == total:
            raise typer.BadParameter(
                f"{run_id}: no pool candidate has round_trip_score: read pools that hold it "
                "(`round-trip-encoder column`)"
            )
        typer.echo(
            f"the term towers read as the round-trip encoder's score times 0.05 on {run_id}: {missing} of {total} "
            "pool candidates have no round_trip_score and read 0"
        )
    for run_id, (missing, total) in an_by_run.items():
        if total and missing == total:
            raise typer.BadParameter(f"{run_id}: no pool candidate has reader_analog_score (`analogs readers`)")
        typer.echo(
            f"the analog term read as the reader's analog evidence on {run_id}: {missing} of {total} pool candidates "
            "have none and read 0"
        )
    return extra, extra_p, e_missing, e_total


def _validate_fast(
    *,
    app_settings: AppSettings,
    reading: "_Reading",
    read: str,
    read_splits: list[str],
    extra_pools: list[tuple[str, str]],
    run_profile: PipelineProfile,
    terms_order: TermsOrder,
    guard: float | None,
    chosen_form: SelectorForm,
    chosen_l2: float,
    feature_set: str | None,
    chosen_towers_term: TowersTerm,
    chosen_analog_term: AnalogTerm,
    control: str | None,
    pools_out_of_fold: bool,
    make_up: str,
    chosen_make_up: WorldPrior,
    move_to: str | None,
    stand_at: str | None,
    moved_prior_of,
    fit_share: float,
    held_out_share: float,
    seeds: int,
    stable_folds: bool,
    bag: int,
    until_converged: bool,
    members_out: Path | None,
    read_joins_fit: bool,
    loss: str,
    leave_out: Path | None,
    workers: int,
    record: str | None,
    verdict: str,
    comment: str,
    record_each_seed: bool,
    documentation_table: str,
    scores: str | None,
    pools_text: str,
    true_twins_as_wrong: bool,
    world_counts_over_read: bool,
    started: float,
    cut_by_form_c: bool = False,
    strip_written: bool = False,
) -> None:
    extra, extra_p, e_missing, e_total = _load_extra_pools_compact(
        app_settings=app_settings,
        reading=reading,
        extra_pools=extra_pools,
        run_profile=run_profile,
        terms_order=terms_order,
        guard=guard,
        chosen_form=chosen_form,
        feature_set=feature_set,
        chosen_towers_term=chosen_towers_term,
        chosen_analog_term=chosen_analog_term,
        documentation_table=documentation_table,
        keep_unlabellable_tokens=control in ("shuffled", "swap"),
        strip_written=strip_written,
    )
    _validate_fast_target(
        app_settings=app_settings,
        reading=reading,
        read=read,
        read_splits=read_splits,
        extra=extra,
        extra_pools_read=extra_p,
        extra_run_names=extra_pools,
        extra_term_counts=(e_missing, e_total),
        run_profile=run_profile,
        terms_order=terms_order,
        guard=guard,
        chosen_form=chosen_form,
        chosen_l2=chosen_l2,
        feature_set=feature_set,
        chosen_towers_term=chosen_towers_term,
        chosen_analog_term=chosen_analog_term,
        control=control,
        pools_out_of_fold=pools_out_of_fold,
        make_up=make_up,
        chosen_make_up=chosen_make_up,
        move_to=move_to,
        stand_at=stand_at,
        moved_prior_of=moved_prior_of,
        fit_share=fit_share,
        held_out_share=held_out_share,
        seeds=seeds,
        stable_folds=stable_folds,
        bag=bag,
        until_converged=until_converged,
        cut_by_form_c=cut_by_form_c,
        members_out=members_out,
        read_joins_fit=read_joins_fit,
        loss=loss,
        leave_out=leave_out,
        workers=workers,
        record=record,
        verdict=verdict,
        comment=comment,
        record_each_seed=record_each_seed,
        documentation_table=documentation_table,
        scores=scores,
        pools_text=pools_text,
        true_twins_as_wrong=true_twins_as_wrong,
        world_counts_over_read=world_counts_over_read,
        started=started,
        strip_written=strip_written,
    )


def _echo_bag(
    cells: list[ReadMolecule],
    ranks_by_seed: list[list[int | None]],
    member_ranks_by_seed: list[list[list[int | None]]],
    members_out: Path | None,
) -> None:
    bag_scores = np.array([[reciprocal_rank(rank) for rank in ranks] for ranks in ranks_by_seed])
    member_scores = np.array(
        [[[reciprocal_rank(rank) for rank in ranks] for ranks in members] for members in member_ranks_by_seed]
    )
    seeds, members, _ = member_scores.shape
    typer.echo(f"The bag of {members} fits beside its members, {seeds} seeds of the folds:")
    for split in dict.fromkeys(molecule.split for molecule in cells):
        of_split = np.array([molecule.split == split for molecule in cells])
        alone = member_scores[:, :, of_split].mean(axis=2)
        gain = (bag_scores[:, of_split] - member_scores[:, :, of_split].mean(axis=1)).mean(axis=0)
        first = (bag_scores[:, of_split] - member_scores[:, 0, of_split]).mean(axis=0)
        typer.echo(
            f"  {split} ({int(of_split.sum())}): one fit alone {alone.mean():.4f} (from {alone.min():.4f} to "
            f"{alone.max():.4f}, spread {alone.std(ddof=1):.4f}); the bag {bag_scores[:, of_split].mean():.4f}; the "
            f"bag less the mean member {gain.mean():+.4f} ± {gain.std(ddof=1) / np.sqrt(len(gain)):.4f}, less its "
            f"first member {first.mean():+.4f} ± {first.std(ddof=1) / np.sqrt(len(first)):.4f}"
        )
    if members_out is not None:
        members_out.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "split": molecule.split,
                "molecule_id": molecule.molecule_id,
                "seed": seed,
                "bag": bag_scores[seed, i],
                **{f"member_{member}": member_scores[seed, member, i] for member in range(members)},
            }
            for seed in range(seeds)
            for i, molecule in enumerate(cells)
        ]
        pd.DataFrame(rows).to_csv(members_out, index=False)
        typer.echo(f"The members' table: {members_out} ({len(rows)} rows)")


def _documentation_rerank_settings(
    weight: float | None, rank_weight: float, depth: int, table: str, lock_first: bool
) -> DocumentationRerankSettings | None:
    """The documentation in rank form's numbers from `selector validate`'s options; None when it is off. Checked as
    the profile block `DocumentationRerankBlock` checks them."""
    if weight is None:
        return None
    try:
        block = DocumentationRerankBlock(
            table=None if table == PUBCHEMLITE_TABLE else table,
            weight=weight,
            rank_weight=rank_weight,
            depth=depth,
            lock_first=lock_first,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    return DocumentationRerankSettings(**block.model_dump())


def _pubchem_gate_settings(
    threshold: float | None,
    table_wanted: bool,
    fit: str,
    documentation_weight: float,
    documentation_minimum: float,
    library_ceiling: float | None,
    table: str,
) -> PubchemGateSettings | None:
    """The gate's numbers from `selector validate`'s options; None when neither the gate nor its table is asked
    for. The table alone reads the leaders at the given fit and weight, with no threshold (+inf: the gate never
    fires, so the recorded ranks are the selector's)."""
    if threshold is None and not table_wanted:
        return None
    try:
        return PubchemGateSettings(
            fit=LeaderFit(fit),
            documentation_weight=documentation_weight,
            threshold=threshold if threshold is not None else float("inf"),
            documentation_minimum=documentation_minimum,
            library_ceiling=library_ceiling,
            table=None if table == PUBCHEMLITE_TABLE else table,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error


def _pubchem_gate_leaders(
    app_settings: AppSettings,
    settings: PubchemGateSettings,
    cells: list[ReadMolecule],
    split_worlds: dict[str, tuple[World, bool]],
    keyer: RememberingKeyer,
    run_profile: PipelineProfile,
) -> tuple[list, list]:
    """Each cell molecule's PubChem leader under the gate, and under the gate without the documentation (the fit
    alone). The table is read once, only its rows of the cells' candidates; the documentation by the rule of the
    documentation in rank form."""
    started = time.perf_counter()
    documented = _documented_structures(
        DocumentedStructureRepository(app_settings.data_dir),
        settings.table,
        {candidate.structure_key for molecule in cells for candidate in molecule.molecule.pool},
    )
    undocumented = [split for split, world in split_worlds.items() if true_structures_undocumented(*world)]
    readers = split_documentation_readers(documented, cells, undocumented)
    groups = run_profile.submitted_groups
    leaders = read_molecule_leaders(cells, readers, keyer, groups, settings)
    fit_leaders = read_molecule_leaders(cells, readers, keyer, groups, settings.fit_alone())
    typer.echo(
        f"{settings.described()}: a leader for {sum(leader is not None for leader in leaders)} of {len(cells)} "
        f"molecules, the gate fires for {sum(leader is not None and leader.fires for leader in leaders)}; "
        f"true structures without documentation on {', '.join(undocumented) or 'no split'} "
        f"({time.perf_counter() - started:.0f} s)"
    )
    return leaders, fit_leaders


def _pubchem_gate_reading(
    seed: int,
    cells: list[ReadMolecule],
    ranker: SelectorRanker,
    selector_order,
    selector_ranks: list[int | None],
    leaders: list,
    fit_leaders: list,
    threshold: float | None,
    workers: int,
) -> tuple[list[int | None], list[dict]]:
    """One seed's ranks with the gate, from the same fitted selectors as `selector_ranks`, and the table's rows.

    The leader is ranked first for every molecule that has one (one pass), and a molecule's rank under the gate is
    that rank where the gate fires and the selector's where it does not. With the gate off (the table alone), the
    ranks returned are the selector's. The gate's counts and its reading against the selector are printed."""
    leader_first_ranks = ranker.ranks(
        cells,
        lambda i: PubchemGatedOrderer(selector_order(i), leaders[i].candidate if leaders[i] is not None else None),
        workers,
    )
    gated = [
        leader_first_ranks[i] if firing_candidate(leaders[i]) is not None else selector_ranks[i]
        for i in range(len(cells))
    ]
    fit_leader_first_ranks = ranker.ranks(
        cells,
        lambda i: PubchemGatedOrderer(
            selector_order(i), fit_leaders[i].candidate if fit_leaders[i] is not None else None
        ),
        workers,
    )
    rows = gate_table_rows(
        seed, cells, leaders, fit_leaders, selector_ranks, leader_first_ranks, fit_leader_first_ranks
    )
    if threshold is None:
        return selector_ranks, rows
    for count in gate_counts(cells, leaders, gated, selector_ranks):
        typer.echo(
            f"  the gate on {count.split}: a leader for {count.with_leader} of {count.molecules}, fires {count.fires}, "
            f"right {count.right} ({count.up} up, {count.down} down)"
        )
    _echo_reading(
        "the gate against the same selectors without it",
        paired_reading(cells, gated, [reciprocal_rank(rank) for rank in selector_ranks]),
    )
    return gated, rows


def _documentation_reranker(
    app_settings: AppSettings,
    settings: DocumentationRerankSettings,
    cells: list[ReadMolecule],
    split_worlds: dict[str, tuple[World, bool]],
    keyer: RememberingKeyer,
    run_profile: PipelineProfile,
):
    """A function that wraps the order of the cell molecule at position `i` with the documentation in rank form.
    The table is read once, only its rows of the cells' candidates; refused when it was never built."""
    started = time.perf_counter()
    documented = _documented_structures(
        DocumentedStructureRepository(app_settings.data_dir),
        settings.table,
        {candidate.structure_key for molecule in cells for candidate in molecule.molecule.pool},
    )
    undocumented = [split for split, world in split_worlds.items() if true_structures_undocumented(*world)]
    readers = split_documentation_readers(documented, cells, undocumented)
    typer.echo(
        f"The {settings.described()}: {len(documented)} of the cells' structures "
        f"documented; true structures without documentation on {', '.join(undocumented) or 'no split'} "
        f"({time.perf_counter() - started:.0f} s)"
    )

    def reranked(i: int, orderer: BasePoolOrderer) -> BasePoolOrderer:
        molecule = cells[i]
        return DocumentationRerankedOrderer(
            orderer, readers[molecule.split], keyer, molecule, run_profile.submitted_groups, settings
        )

    return reranked


def _documented_structures(
    repository: DocumentedStructureRepository, table: str | None, structure_keys: set[str]
) -> DocumentedStructures:
    """The table's rows of `structure_keys`. A table never built is refused with the command that builds it."""
    try:
        return repository.load(table, structure_keys)
    except FileNotFoundError as error:
        raise typer.BadParameter(str(error)) from error


def _with_documentation(
    app_settings: AppSettings,
    table: str,
    molecules: list[ReadMolecule],
    split_worlds: dict[str, tuple[World, bool]],
) -> list[ReadMolecule]:
    started = time.perf_counter()
    documented = _documented_structures(
        DocumentedStructureRepository(app_settings.data_dir),
        None if table == PUBCHEMLITE_TABLE else table,
        {candidate.structure_key for molecule in molecules for candidate in molecule.molecule.pool},
    )
    undocumented = [split for split, world in split_worlds.items() if true_structures_undocumented(*world)]
    read = documented_read_molecules(molecules, split_documentation_readers(documented, molecules, undocumented))
    typer.echo(
        f"The term documentation, table {table}: {len(documented)} of the pools' structures documented; true "
        f"structures without documentation on {', '.join(undocumented) or 'no split'} "
        f"({time.perf_counter() - started:.0f} s)"
    )
    return read


def _extra_terms_described(terms_order: TermsOrder, documentation_table: str | None) -> str:
    """The extra terms as a recorded run's method names them. Example: `extra terms joint and documentation (table
    pubchem)`."""
    terms = terms_order.extra_terms
    words = f"extra term {terms[0]}" if len(terms) == 1 else f"extra terms {', '.join(terms[:-1])} and {terms[-1]}"
    if DOCUMENTATION_TERM in terms:
        words += f" (table {documentation_table})"
    return words


def _record(
    app_settings: AppSettings,
    run_id: str,
    cells: list[ReadMolecule],
    ranks: list[int | None],
    method: str,
    verdict: StudyVerdict,
    comment: str,
    run_profile: PipelineProfile,
    seconds: float,
) -> None:
    rows, by_split = [], {}
    for split in dict.fromkeys(molecule.split for molecule in cells):
        scores = {
            molecule.molecule_id: reciprocal_rank(rank)
            for molecule, rank in zip(cells, ranks, strict=True)
            if molecule.split == split
        }
        values = np.array(list(scores.values()))
        by_split[split] = float(values.mean())
        split_dir = app_settings.data_dir / "validation" / RUNS_DIRECTORY / run_id / split
        split_dir.mkdir(parents=True, exist_ok=True)
        write_molecule_scores(scores, split_dir / MOLECULE_SCORES_FILE)
        rows.append(
            StudyRun(
                run_id=run_id,
                split=split,
                date=datetime.date.today(),
                spec=SELECTOR_SPEC,
                method=method,
                molecules=len(values),
                mrr_at_25=float(values.mean()),
                hit_at_1=float(np.mean(values == 1.0)),
                hit_at_5=float(np.mean(values >= 0.2)),
                hit_at_25=float(np.mean(values > 0.0)),
                seconds=seconds,
                code=code_version(ROOT_DIR),
                verdict=verdict,
                comment=comment,
                profile=run_profile.name,
                settings_fingerprint=run_profile.settings_fingerprint,
            )
        )
    test_like = score_like_the_test(by_split)
    if test_like is not None:
        rows.append(
            rows[0].model_copy(
                update={
                    "split": TEST_LIKE_SPLIT,
                    "molecules": len(cells),
                    "mrr_at_25": test_like,
                    "hit_at_1": None,
                    "hit_at_5": None,
                    "hit_at_25": None,
                }
            )
        )
    ValidationMetrics(app_settings.metrics_path).record(rows)
    typer.echo(f"Recorded {run_id}: {len(rows)} rows in {app_settings.metrics_path}")


@app.command()
def fit(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The selector's name: data/models/selector/NAME.json.")],
    pools: Annotated[str, typer.Option(help="The kept pools fitted to, RUN:SPLIT,...")],
    form: Annotated[
        str, typer.Option(help="constants: today's sum, its numbers learned (form C); linear: pool-v1 (form A).")
    ] = "constants",
    make_up: Annotated[
        str, typer.Option(help="The make-up the fit weighs its pools by: 0047, s28 or R,D,P,N.")
    ] = "s28",
    l2: Annotated[
        float | None, typer.Option(help="The penalty on the numbers' size; by the form when not given.")
    ] = None,
    everything: Annotated[
        bool, typer.Option(help="Fit to the cells' pools too: for Kaggle, refused by local scoring.")
    ] = False,
    profile: Annotated[
        str | None, typer.Option(help="The profile the runs ordered by; each run's own by default.")
    ] = None,
    pickles: Annotated[Path | None, typer.Option(help="A folder of scratch pickles of kept pools.")] = None,
    workers: Annotated[int, typer.Option(help="Forked processes that compute keys.")] = 6,
    standardize: Annotated[
        str | None,
        typer.Option(
            help="Standardize form C's terms within each pool before the weights read them: pool (over every "
            "candidate, terms-z-v1) or best50 (over the profile's best 50, terms-z50-v1)."
        ),
    ] = None,
    extra_term: Annotated[
        str | None,
        typer.Option(
            help="One more term of form C: graph, joint, fingerprint, generated-tower, fingerprint+generated-tower, documentation, joint+documentation, fingerprint+documentation, fingerprint-separation, fingerprint-separation+documentation or fingerprint+fingerprint-separation+documentation, or a neighbour set of this model (as validate's)."
        ),
    ] = None,
    documentation_table: Annotated[
        str, typer.Option(help="The term documentation's table of documented structures, pubchem or pubchemlite.")
    ] = PUBCHEM_TABLE,
    towers_term: Annotated[
        str,
        typer.Option(
            help="What the term towers reads: towers, round-trip (the encoder's whole score times 0.05) or none, as validate's. The selector keeps it, and a profile whose places put another score in tower_score is refused."
        ),
    ] = TowersTerm.TOWERS.value,
    seed: Annotated[
        int, typer.Option(min=0, help="The form network's draws of pools and candidates and its reader's start.")
    ] = 0,
    bag: Annotated[
        int,
        typer.Option(
            min=1,
            help="Form network: average this many fits into one bagged selector (`bagged_selector`, seeds "
            "`seed + j * 1000`, matching `selector validate --bag`). 1: single fit.",
        ),
    ] = 1,
    until_converged: Annotated[
        bool,
        typer.Option(
            "--until-converged",
            help="The form network's peak reader fitted until the loss over every whole pool, read every 100 steps, "
            "falls by under 0.1% (at most 5,000 steps), not for 300 steps (review B5).",
        ),
    ] = False,
    cut_by_form_c: Annotated[
        bool,
        typer.Option(
            "--cut-by-form-c",
            help="Form network: cut READER_FIRST=60 hard negatives using converged Form-C scores instead of stale hand_scores.",
        ),
    ] = False,
    true_twins_as_wrong: Annotated[
        bool,
        typer.Option(
            "--true-twins-as-wrong",
            help="Keep the other rows of the true structure (a tautomer under another key, a masked copy) in the "
            "fit's pools as wrong candidates, as every selector fitted until 2026-11-26 was (review S2).",
        ),
    ] = False,
    replace: Annotated[
        bool,
        typer.Option(
            "--replace",
            help="Write over a selector of this name. Without it an existing name is refused: a submission's profile "
            "names its selector's file and hashes it.",
        ),
    ] = False,
    strip_written: Annotated[
        bool | None,
        typer.Option(
            "--strip-written/--no-strip-written",
            help="Strip pure WRITTEN-only candidates and enforce DATABASE U PUBCHEM only (`PoolSelector_R`). "
            "Auto-enabled when `dual_arm_arbitrator` or `selector_pool_groups` omits WRITTEN.",
        ),
    ] = None,
) -> None:
    app_settings: AppSettings = ctx.obj
    refuse_existing_selector(PoolSelectorRepository(app_settings.data_dir), name, replace)
    code = code_version(ROOT_DIR)
    if code.endswith("-dirty"):
        typer.echo(f"WARNING: the code is {code}: a tracked file differs from its commit, and the selector says so")
    chosen_form = _form(form)
    if bag > 1 and chosen_form != SelectorForm.NETWORK:
        raise typer.BadParameter("--bag averages fits that differ by their seed: the form network")
    if chosen_form == SelectorForm.NETWORK:
        # The reader's small tensors gain nothing from many threads, and matches `validate` / `validate-batch`.
        torch.set_num_threads(4)
    chosen_l2 = _l2(chosen_form, l2)
    feature_set = _standardized_feature_set(chosen_form, standardize, extra_term=extra_term)
    chosen_towers_term = _towers_term(towers_term)
    if chosen_towers_term != TowersTerm.TOWERS and chosen_form == SelectorForm.LINEAR:
        raise typer.BadParameter("--towers-term is the term of form C: the form constants, or network")
    names = _pool_names(pools)
    if not names:
        raise typer.BadParameter("name the pools to fit to: --pools RUN:SPLIT,...")
    seen = sorted({split for _, split in names if fitted_only_for_kaggle(split)})
    if seen and not everything:
        raise typer.BadParameter(
            f"{', '.join(seen)} are read by a selector, not fitted to: fit to them only for Kaggle (--everything)"
        )
    chosen_make_up = _make_up(make_up)
    reading = _Reading(app_settings, profile, pickles, workers)
    profiles = {run_id: reading.profile(run_id) for run_id, _ in names}
    orders = {_terms_order(chosen, use_selector_settings=True).fingerprint for chosen in profiles.values()}
    if len(orders) > 1:
        raise typer.BadParameter("the runs' profiles order their pools differently: fit to one order at a time")
    run_profile = next(iter(profiles.values()))
    chosen_strip_written = _profile_strips_written(run_profile) if strip_written is None else strip_written
    terms_order = _terms_order(
        run_profile, extra_terms(feature_set), chosen_towers_term, use_selector_settings=True
    )
    if chosen_strip_written and PoolGroupName.WRITTEN in {g.name for g in terms_order.pool_groups}:
        raise typer.BadParameter(
            "--strip-written cannot be combined with a selector order that still includes WRITTEN in pool_groups; "
            "pass a profile with `selector_pool_groups` omitting WRITTEN"
        )
    guard = run_profile.library.confidence
    molecules = [molecule for run_id, split in names for molecule in reading.molecules(run_id, split)]
    kept_positions_map: dict[tuple[str, str, str], np.ndarray] = {}
    if chosen_strip_written:
        bad_worlds = sorted({m.world.value for m in molecules if m.world not in ALLOWED_ARM_R_WORLDS})
        if bad_worlds:
            raise typer.BadParameter(
                f"PoolSelector_R fitting (--strip-written) is DATABASE U PUBCHEM only; refused worlds: {bad_worlds}"
            )
        molecules, kept_positions_map = _strip_written_read_molecules(molecules)
    if DOCUMENTATION_TERM in terms_order.extra_terms:
        molecules = _with_documentation(app_settings, documentation_table, molecules, reading.split_worlds)
    if chosen_towers_term != TowersTerm.TOWERS:
        molecules = _read_towers_term(reading, molecules, chosen_towers_term)
    _echo_extra_terms(terms_order, molecules)
    weights = pool_weights(molecules, chosen_make_up)
    landed = _strip_written_landed(_landed(reading, chosen_form, names), kept_positions_map)
    fit_pools = labelled_pools(
        molecules,
        selector_pools(molecules, chosen_form, terms_order, guard, landed, feature_set=feature_set),
        weights,
        range(len(molecules)),
        true_twins_as_wrong=true_twins_as_wrong,
    )
    separation_kind = separation_kind_of_runs(
        reading.kept_pool_repository.runs_dir, (pools.run_id for pools in reading.fitted_on)
    )
    exposure = SelectorExposure.EVERYTHING if everything else SelectorExposure.SELECTOR_POOLS
    members = []
    for member in range(bag):
        member_seed = seed + member * BAG_SEED_STEP
        member_losses: list[tuple[int, float]] = []
        fit_result = _fit(
            chosen_form,
            terms_order,
            fit_pools,
            chosen_l2,
            seed=member_seed,
            feature_set=feature_set,
            until_converged=until_converged,
            losses=member_losses,
            cut_by_form_c=cut_by_form_c,
        )
        if member_losses:
            prefix = f"seed {member_seed}: " if bag > 1 else ""
            typer.echo(
                f"{prefix}the loss over every whole pool: "
                + ", ".join(f"step {step} {value:.4f}" for step, value in member_losses)
            )
        members.append(
            _fitted(
                terms_order,
                fit_result,
                fit_pools,
                molecules,
                chosen_make_up,
                guard,
                chosen_l2,
                tuple(reading.fitted_on),
                exposure,
                documentation_table,
                true_twins_left_out=not true_twins_as_wrong,
                separation_kind=separation_kind,
            )
        )
    fitted = bagged_selector(members, code) if bag > 1 else members[0]
    repository = PoolSelectorRepository(app_settings.data_dir)
    path = repository.save(name, fitted)
    if bag > 1:
        typer.echo(
            f"Fitted bag of {bag} (seeds {', '.join(str(s) for s in fitted.bag_seeds or ())}) to {len(fit_pools)} "
            f"labelled pools of {len(molecules)} molecules; saved {path}, sha256 {repository.content_hash(name)[:16]}"
        )
        typer.echo(
            "  the numbers, over the analog evidence's: "
            + ", ".join(f"{feature} {value:.3f}" for feature, value in selector_units(fitted).items())
        )
    else:
        typer.echo(f"Fitted to {len(fit_pools)} labelled pools of {len(molecules)} molecules; saved {path}")
    _echo_selector(fitted, terms_order)


def _echo_selector(fitted: FittedSelector, terms_order: TermsOrder | None) -> None:
    typer.echo(
        f"form {fitted.form.value}, {fitted.feature_set}, exposure {fitted.exposure.value}, guard "
        f"{fitted.guard_confidence}, l2 {fitted.l2}, code {fitted.code}"
        + (f", documentation table {fitted.documentation_table}" if fitted.documentation_table else "")
    )
    typer.echo(f"make-up {fitted.make_up.model_dump()}; the fit's world prior {fitted.fitted_prior.model_dump()}")
    if fitted.form == SelectorForm.CONSTANTS:
        hand = dict(zip(terms_order.feature_names, terms_order.hand_set, strict=True)) if terms_order else {}
        typer.echo(f"the scale (the analog evidence's weight): {fitted.scale:.3f}")
        for feature, value in selector_units(fitted).items():
            typer.echo(f"  {feature}: {value:.3f}" + (f" (by hand {hand[feature]:g})" if feature in hand else ""))
    for pools in fitted.fitted_on:
        typer.echo(f"  fitted on {pools.run_id}:{pools.split} (settings {pools.settings_fingerprint})")
    typer.echo(
        "  labelled pools: "
        + "; ".join(
            f"{world.value} {sum(by_candidate.values())} of {fitted.molecules.get(world, 0)}"
            for world, by_candidate in fitted.pools.items()
        )
    )


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
