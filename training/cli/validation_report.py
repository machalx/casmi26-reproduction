"""CASMI validation report."""

import datetime
import json
import resource
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import typer

from src.candidates.candidate_rule_set import CandidateRuleSet
from src.candidates.datamodels import AbsentStructures
from src.candidates.precursor_mass_rule import PrecursorMassRule
from src.candidates.structure_database import IN_EXTERNAL, IN_TRAINING
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.structure_admission import default_structure_admission
from src.common.code_version import code_version
from src.common.datamodels import FrozenModel
from src.common.paths import ROOT_DIR
from src.common.run_timer import NO_TIMER, RunTimer, time_table
from src.common.settings import AppSettings
from src.evaluation.datamodels import RankingScore, StudyRun, StudyVerdict
from src.evaluation.dev_score import DEV_SCORE_SPLITS, dev_score
from src.evaluation.metric import RankingScorer
from src.evaluation.repository import molecule_score_repository as molecule_scores
from src.evaluation.repository.validation_metrics import ValidationMetrics
from src.evaluation.rule_survival import true_structure_survival
from src.evaluation.run_trace import SplitTracer
from src.evaluation.submission import TOP_K, write_arm_rankings, write_rankings
from src.evaluation.tuning_exam import TEST_LIKE_SPLIT, TEST_MAKE_UP, score_like_the_test
from src.evaluation.validation_split import NoveltyProtocol, ValidationSplit
from src.pipeline.base import BasePipeline
from src.pipeline.datamodels import PipelineResult
from src.spectra.datamodels import Molecule
from src.spectra.repository.competition_data_repository import STRUCTURE_KEY, CompetitionDataRepository


DEV_SPLIT = "dev"

# These names are also imported by validation commands that write their own score files.
RUNS_DIRECTORY = molecule_scores.RUNS_DIRECTORY
MOLECULE_SCORES_FILE = molecule_scores.MOLECULE_SCORES_FILE
write_molecule_scores = molecule_scores.write_molecule_scores


class PoolReport(FrozenModel):
    """Where a split's true structures are, and how large its pools are."""

    # The share of true structures the candidate database holds at all, and by where the database has them from.
    in_database: float
    in_training_structures: float
    in_external_structures: float
    # The share of true structures in their molecule's pool.
    candidate_recall: float
    pool_size_median: float
    pool_size_95th_percentile: float

    random_order_mrr: float
    random_order_hit_at_1: float


class StudyRecord(FrozenModel):
    run_id: str
    spec: str
    method: str
    verdict: StudyVerdict
    comment: str

    profile: str | None = None
    settings_fingerprint: str | None = None
    run_fingerprint: str | None = None


def validation_molecules(
    repository: CompetitionDataRepository, molecule_rows: Mapping[str, tuple[int, ...]]
) -> list[Molecule]:
    rows = [row for molecule_spectra_rows in molecule_rows.values() for row in molecule_spectra_rows]
    spectra = iter(repository.read_training_spectra(rows))
    return [
        Molecule(molecule_id=molecule_id, spectra=tuple(next(spectra) for _ in molecule_spectra_rows))
        for molecule_id, molecule_spectra_rows in molecule_rows.items()
    ]


def echo_rule_survival(
    molecules: Sequence[Molecule],
    solution: Mapping[str, str],
    candidate_rule_set: CandidateRuleSet,
    mass_tolerance_ppm: float,
) -> None:
    rules = [PrecursorMassRule(mass_tolerance_ppm), *candidate_rule_set.rules]
    typer.echo("Hard rules, true structures that pass (spec 0006):")
    for survival in true_structure_survival(molecules, solution, rules, default_structure_admission()):
        rejected = ", ".join(survival.rejected_molecule_ids)
        broken = "" if survival.passed == survival.molecules else f"  BROKEN: {rejected}"
        typer.echo(f"  {survival.rule}: {survival.passed} of {survival.molecules}{broken}")


def rules_report(result: PipelineResult) -> str:
    """What the hard rules did in one run: candidates rejected by each, and rule H8's check."""
    rejected = ", ".join(f"{name}: {count}" for name, count in result.rejected_candidates.items())
    return (
        f"Candidates rejected by a hard rule: {rejected}; molecules whose spectra disagree on the mass (H8): "
        f"{result.inconsistent_mass_molecules}"
    )


def pool_report(split: ValidationSplit, result: PipelineResult) -> PoolReport:
    molecule_ids = list(split.solution)
    true_keys = [split.true_structure_keys[molecule_id] for molecule_id in molecule_ids]
    in_pool = [
        key in {candidate.structure_key for candidate in result.pools[molecule_id] if candidate.in_pool}
        for molecule_id, key in zip(molecule_ids, true_keys, strict=True)
    ]
    pool_sizes = [sum(candidate.in_pool for candidate in result.pools[molecule_id]) for molecule_id in molecule_ids]
    database = split.candidate_database
    # A true structure in a pool of n lands on each of the n ranks with the same chance, and scores 1 / rank down to
    # rank 25.
    random_reciprocal_ranks = [
        sum(1.0 / rank for rank in range(1, min(size, TOP_K) + 1)) / size if found else 0.0
        for found, size in zip(in_pool, pool_sizes, strict=True)
    ]
    random_first = [1.0 / size if found else 0.0 for found, size in zip(in_pool, pool_sizes, strict=True)]
    return PoolReport(
        in_database=float(np.mean([key in result.database_structure_keys for key in true_keys])),
        in_training_structures=_share_held(database, IN_TRAINING, true_keys),
        in_external_structures=_share_held(database, IN_EXTERNAL, true_keys),
        candidate_recall=float(np.mean(in_pool)),
        pool_size_median=float(np.median(pool_sizes)),
        pool_size_95th_percentile=float(np.percentile(pool_sizes, 95)),
        random_order_mrr=float(np.mean(random_reciprocal_ranks)),
        random_order_hit_at_1=float(np.mean(random_first)),
    )


def _share_held(database: pd.DataFrame, source: str, true_keys: Sequence[str]) -> float:
    held = set(database.loc[database[source].to_numpy(), STRUCTURE_KEY])
    return float(np.mean([key in held for key in true_keys]))


def without_references_report(without_references: Sequence[str], reciprocal_ranks: Mapping[str, float]) -> str:
    alone = [reciprocal_ranks[molecule_id] for molecule_id in without_references if molecule_id in reciprocal_ranks]
    rest = [score for molecule_id, score in reciprocal_ranks.items() if molecule_id not in set(without_references)]

    def mean(scores: list[float]) -> str:
        return f"{sum(scores) / len(scores):.4f}" if scores else "none"

    return (
        f"Of them {len(alone)} have no reference spectrum left: MRR@25 {mean(alone)}; "
        f"the other {len(rest)}: MRR@25 {mean(rest)}"
    )


class ValidationReport:
    def __init__(
        self,
        app_settings: AppSettings,
        protocol_weights: Mapping[NoveltyProtocol, float],
        output_dir: Path,
        study_record: StudyRecord | None,
    ):
        self.app_settings = app_settings
        self.protocol_weights = protocol_weights
        self.output_dir = output_dir
        self.study_record = study_record
        self._study_fields = (
            {
                **study_record.model_dump(),
                "date": datetime.datetime.now(tz=datetime.UTC).date(),
                "code": code_version(ROOT_DIR),
            }
            if study_record
            else None
        )
        self._mrr_by_split: dict[str, float] = {}
        self._molecules_by_split: dict[str, int] = {}
        self._study_runs: list[StudyRun] = []

    def add_split(
        self,
        split: ValidationSplit,
        result: PipelineResult,
        rankings: Mapping[str, Sequence[str]],
        score: RankingScore,
        seconds: float,
        reciprocal_ranks: Mapping[str, float] | None = None,
        *,
        also_latest: bool = True,
    ) -> None:
        """Report `split`: `score` of `rankings`, with the pools of `result`, the pipeline's run on the split. With
        `reciprocal_ranks` (each molecule's own score) they are written beside the rankings."""
        pools = pool_report(split, result)
        self._mrr_by_split[split.name] = score.mean_reciprocal_rank
        self._molecules_by_split[split.name] = len(split.solution)
        typer.echo(f"\n{split.description}")
        typer.echo(
            f"  MRR@25 {score.mean_reciprocal_rank:.4f}  Hit@1 {score.hit_at_1:.4f}  Hit@5 {score.hit_at_5:.4f}  "
            f"Hit@25 {score.hit_at_25:.4f}"
        )
        typer.echo(
            f"  A random order of these pools: MRR@25 {pools.random_order_mrr:.4f}  "
            f"Hit@1 {pools.random_order_hit_at_1:.4f}"
        )
        typer.echo(
            f"  True structure in the candidate database {pools.in_database:.4f} "
            f"(training structures {pools.in_training_structures:.4f}, "
            f"external structures {pools.in_external_structures:.4f}), "
            f"candidate recall {pools.candidate_recall:.4f}, pool size median {pools.pool_size_median:.0f} "
            f"(95th percentile {pools.pool_size_95th_percentile:.0f})"
        )
        typer.echo(
            f"  {result.database_structures} candidate structures, {result.library_spectra} library spectra read, "
            f"{result.skipped_spectra} spectra of unknown adducts left out, {seconds:.0f} s"
        )
        typer.echo("  " + rules_report(result))
        if split.without_references and reciprocal_ranks is not None:
            typer.echo("  " + without_references_report(split.without_references, reciprocal_ranks))
        directories = [self.output_dir / split.name] if also_latest or not self.study_record else []
        if self.study_record:
            directories.append(self.output_dir / RUNS_DIRECTORY / self.study_record.run_id / split.name)
        for split_dir in directories:
            split_dir.mkdir(parents=True, exist_ok=True)
            write_rankings(rankings, split_dir / "submission.csv")
            arms_path = split_dir / "arms.json"
            if result.arm_rankings:
                write_arm_rankings(result.arm_rankings, arms_path)
            else:
                arms_path.unlink(missing_ok=True)
            write_rankings(
                {molecule_id: [smiles] for molecule_id, smiles in split.solution.items()},
                split_dir / "solution.csv",
            )
            if reciprocal_ranks is not None:
                write_molecule_scores(reciprocal_ranks, split_dir / MOLECULE_SCORES_FILE)
        if self._study_fields:
            self._study_runs.append(
                StudyRun(
                    split=split.name,
                    molecules=len(split.solution),
                    mrr_at_25=score.mean_reciprocal_rank,
                    hit_at_1=score.hit_at_1,
                    hit_at_5=score.hit_at_5,
                    hit_at_25=score.hit_at_25,
                    candidate_recall=pools.candidate_recall,
                    pool_size_median=pools.pool_size_median,
                    seconds=seconds,
                    **self._study_fields,
                )
            )

    def finish(self) -> None:
        if all(split_name in self._mrr_by_split for split_name in DEV_SCORE_SPLITS.values()):
            mrr_by_protocol = {
                protocol: self._mrr_by_split[split_name] for protocol, split_name in DEV_SCORE_SPLITS.items()
            }
            weights_text = ", ".join(
                f"{DEV_SCORE_SPLITS[p]} {self.protocol_weights[p]:.3f}" for p in NoveltyProtocol
            )
            score_of_all = dev_score(mrr_by_protocol, self.protocol_weights)
            typer.echo(f"\nDev score ({weights_text}): {score_of_all:.4f}")
            if self._study_fields:
                self._study_runs.append(
                    StudyRun(
                        split=DEV_SPLIT,
                        molecules=self._molecules_by_split[DEV_SCORE_SPLITS[NoveltyProtocol.P2]],
                        mrr_at_25=score_of_all,
                        **self._study_fields,
                    )
                )
        score_like_test = score_like_the_test(self._mrr_by_split)
        if score_like_test is not None:
            weights_text = ", ".join(f"{split_name} {weight:.2f}" for split_name, weight in TEST_MAKE_UP.items())
            typer.echo(f"\nTest-like score ({weights_text}): {score_like_test:.4f}")
            if self._study_fields:
                self._study_runs.append(
                    StudyRun(
                        split=TEST_LIKE_SPLIT,
                        molecules=sum(self._molecules_by_split[split_name] for split_name in TEST_MAKE_UP),
                        mrr_at_25=score_like_test,
                        **self._study_fields,
                    )
                )
        typer.echo(f"Rankings and true structures: {self.output_dir}/<split>/")
        if self.study_record:
            ValidationMetrics(self.app_settings.metrics_path).record(self._study_runs)
            typer.echo(
                f"Recorded {len(self._study_runs)} rows as {self.study_record.run_id} in "
                f"{self.app_settings.metrics_path}"
            )


def absent_from_pubchem(split: ValidationSplit, connectivity_keyer: ConnectivityKeyer) -> AbsentStructures:
    connectivity_keys = {connectivity_keyer.key(smiles) for smiles in split.solution.values()} - {None}
    return AbsentStructures(
        structure_keys=frozenset(split.true_structure_keys.values()), connectivity_keys=frozenset(connectivity_keys)
    )


def _restricted_split(split: ValidationSplit, cohort: frozenset[str]) -> ValidationSplit:
    if not cohort or not cohort <= split.molecule_rows.keys():
        raise ValueError("the scoring cohort must be a nonempty subset of the complete split")
    return split.model_copy(
        update={
            "molecule_rows": {mid: rows for mid, rows in split.molecule_rows.items() if mid in cohort},
            "solution": {mid: value for mid, value in split.solution.items() if mid in cohort},
            "true_structure_keys": {mid: key for mid, key in split.true_structure_keys.items() if mid in cohort},
            "without_references": tuple(mid for mid in split.without_references if mid in cohort),
        }
    )


def run_validation(
    app_settings: AppSettings,
    competition_data_repository: CompetitionDataRepository,
    pipeline: BasePipeline,
    scorer: RankingScorer,
    training_structures: pd.DataFrame,
    splits: Sequence[ValidationSplit],
    protocol_weights: Mapping[NoveltyProtocol, float],
    output_dir: Path,
    mass_tolerance_ppm: float,
    study_record: StudyRecord | None,
    split_tracer: SplitTracer | None = None,
    run_timer: RunTimer = NO_TIMER,
    rank_molecules: frozenset[str] | Mapping[str, frozenset[str]] | None = None,
) -> None:
    """Run `pipeline` on each of `splits` and report it (`ValidationReport`)."""
    report = ValidationReport(app_settings, protocol_weights, output_dir, study_record)
    molecules: list[Molecule] = []
    read_for: dict[str, tuple[int, ...]] | None = None
    for split in splits:
        split_cohort = rank_molecules.get(split.name) if isinstance(rank_molecules, Mapping) else rank_molecules
        new_batch = split.molecule_rows != read_for
        if new_batch:
            molecules = validation_molecules(competition_data_repository, split.molecule_rows)
            read_for = split.molecule_rows
        measured = _restricted_split(split, split_cohort) if split_cohort is not None else split
        selected = molecules
        if split_cohort is not None:
            selected = [molecule for molecule in molecules if molecule.molecule_id in measured.molecule_rows]
            typer.echo(
                f"\n{len(selected)} molecules scored from the {len(molecules)}-molecule setup for {split.name}"
            )
            echo_rule_survival(selected, measured.solution, pipeline.candidate_rule_set, mass_tolerance_ppm)
        elif new_batch:
            typer.echo(f"\n{len(molecules)} molecules for {split.name}")
            echo_rule_survival(molecules, measured.solution, pipeline.candidate_rule_set, mass_tolerance_ppm)
        started = time.perf_counter()
        recorder = split_tracer.recorder(measured) if split_tracer is not None else None
        options = {"stage_recorder": recorder, "scored_beside": measured.solution} if recorder is not None else {}
        if split_cohort is not None:
            options["rank_molecules"] = split_cohort
        result = pipeline.run(
            molecules,
            training_structures,
            split.library_rows,
            split.candidate_database,
            None if split.pubchem_holds_solutions else absent_from_pubchem(split, scorer.connectivity_keyer),
            **options,
        )
        score = scorer.score(measured.solution, result.rankings)
        reciprocal_ranks = scorer.reciprocal_ranks(measured.solution, result.rankings)
        report.add_split(
            measured,
            result,
            result.rankings,
            score,
            time.perf_counter() - started,
            reciprocal_ranks,
            also_latest=split_cohort is None,
        )
        if split_tracer is not None and recorder is not None:
            split_tracer.save(measured, selected, result, reciprocal_ranks, recorder)
            typer.echo(f"  Kept the pools and the trace of {split.name}")
        if run_timer.keeps:
            if split_cohort is not None:
                run_timer.note("peak process RSS GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
                if torch.cuda.is_available():
                    run_timer.note("peak torch GPU allocated GB", torch.cuda.max_memory_allocated() / 1e9)
            times = run_timer.times()
            if split_cohort is not None and study_record is not None:
                target = output_dir / RUNS_DIRECTORY / study_record.run_id / measured.name / "timings.json"
                payload = {
                    "summary": times.model_dump(mode="json"),
                    "stages_by_molecule": run_timer.stages_by_molecule(),
                }
                target.write_text(json.dumps(payload, indent=2) + "\n")
            typer.echo(f"{split.name}: {time_table(times)}")
            run_timer.restart()
    report.finish()
