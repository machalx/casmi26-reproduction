"""CASMI retrieve."""

import json
import logging
import os
import re
import resource
import sys
import time
from collections.abc import Collection, Mapping, Sequence
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import typer
from pydantic import ValidationError
from rdkit import rdBase

from cli.organizer_new_splits import (
    organizer_new_splits,
    reads_only_the_cell,
    refuse_networks_trained_with_the_cell,
    with_query_spectra,
)
from cli.validation_report import StudyRecord, rules_report, run_validation
from src.candidates.analog_generator import PredictedAnalogIndex
from src.candidates.datamodels import (
    AnalogEvidenceForm,
    AnalogGeneratorConfig,
    DecoderShareConfig,
    EditGeneratorConfig,
    FormulaRuleConfig,
    PoolGroupName,
    PoolOrder,
    PrecursorOffsetConfig,
    PubchemGeneratorConfig,
    RelatedAdductsConfig,
    SpectralLibraryGeneratorConfig,
    WrittenGeneratorConfig,
)
from src.candidates.edit_parent_ranker import (
    EDIT_PARENT_RANKERS_DIRECTORY,
    edit_parent_ranker_trained_on_everything,
)
from src.candidates.factory import (
    DEFAULT_LIBRARY_CONFIDENCE,
    DEFAULT_TOWER_WEIGHT,
    FINGERPRINT_ORDERS,
    TOWER_ORDERS,
)
from src.candidates.mass_evidence import mass_evidence
from src.candidates.precursor_offset import PrecursorOffsetEstimator
from src.candidates.record_chooser import PUBCHEM_CHOOSER_DIRECTORY, pubchem_chooser_trained_on_everything
from src.candidates.repository.formula_count_repository import FormulaCountRepository
from src.candidates.repository.formula_ranker_repository import FormulaRankerRepository
from src.candidates.repository.pool_selector_repository import PoolSelectorRepository
from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.candidates.repository.public_structure_repository import (
    PublicStructureRepository,
)
from src.candidates.repository.reference_evidence_repository import ReferenceEvidenceRepository
from src.candidates.repository.selector_rank_correction_repository import SelectorRankCorrectionRepository
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.repository.table_ranker_repository import TableRankerRepository
from src.candidates.structure_database import combined_structures
from src.candidates.structure_table import EXACT_MASS, structure_table
from src.chem.adduct import RELATED_ADDUCTS
from src.chem.connectivity_key import CONNECTIVITY_KEY_VERSION, ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.morgan_workers import MorganWorkerPool
from src.common.code_version import code_version
from src.common.content_hash import content_fingerprint, file_sha256
from src.common.log import configure_logging
from src.common.machine_memory import MachineMemoryWatch
from src.common.paths import ROOT_DIR
from src.common.run_timer import NO_TIMER, RunTimer, joined_run_times, time_table, write_run_times
from src.common.runtime_versions import runtime_versions
from src.common.settings import ENV_PREFIX, AppSettings
from src.decoder.datamodels import DecoderPrecision, StructureWriterConfig
from src.decoder.repository.analog_bank_repository import AnalogBankRepository
from src.decoder.repository.structure_decoder_repository import StructureDecoderRepository
from src.encoder.datamodels import EmbeddingSpectrumIndexConfig
from src.evaluation.b_panel import DEVELOPMENT_FOLDS, panel_fold
from src.evaluation.datamodels import StudyVerdict, TuningExamConfig
from src.evaluation.dev_score import DEFAULT_WEIGHTS, parse_weights
from src.evaluation.external_references import split_with_external_references
from src.evaluation.label_conflicts import LabelScreen
from src.evaluation.landed_shares import LandedShares
from src.evaluation.massspecgym_audit import TRAINING_SOURCE
from src.evaluation.metric import RankingScorer
from src.evaluation.mirror_copies import MirrorCopyFinder
from src.evaluation.organizer_new_cell import ORGANIZER_NEW_SPLITS, is_organizer_new_split
from src.evaluation.public_references import PUBLIC_REFERENCE_FILES, licensed_supplement_rows
from src.evaluation.repository.kept_pool_repository import KeptPoolRepository
from src.evaluation.repository.label_conflict_repository import LabelConflictRepository
from src.evaluation.repository.run_trace_repository import PROFILE_FILE as RUN_PROFILE_FILE
from src.evaluation.repository.run_trace_repository import RunTraceRepository
from src.evaluation.run_trace import SplitTracer
from src.evaluation.selector_pools import canonical_held_out_ids
from src.evaluation.submission import (
    FILLER_SMILES,
    read_rankings,
    submission_problems,
    with_fillers,
    write_arm_rankings,
    write_rankings,
)
from src.evaluation.tuning_exam import (
    EXAM_SPLITS,
    SELECTOR_SPLITS,
    TEST_LIKE_SPLIT,
    TEST_MAKE_UP,
    TuningExamSplitter,
)
from src.evaluation.validation_split import (
    DEFAULT_HELD_OUT_SOURCE,
    ORACLE_POOL_SPLIT,
    TYPICAL_COVERAGE_SPLIT,
    NoveltyProtocol,
    NoveltySplitter,
    ValidationSplit,
    named_splits,
)
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.forward.forward_scorer import ForwardMatchScorer
from src.forward.repository.fragment_generator_repository import FragmentGeneratorRepository
from src.forward.repository.synthetic_record_repository import SyntheticRecordRepository
from src.pipeline.b_provenance import BRankCapture, read_b_provenance, write_b_provenance
from src.pipeline.builder import RetrievalPipelineBuilder, comparison_index, data_dir_pipeline_builder
from src.pipeline.datamodels import (
    AnalogsBlock,
    DatabasesBlock,
    EditsBlock,
    EncoderBlock,
    FingerprintBlock,
    JudgeBlock,
    LibraryBlock,
    PipelineProfile,
    ProfileFile,
    PubchemBlock,
    SpectraBlock,
    StoredProfile,
    TowersBlock,
    WrittenBlock,
)
from src.pipeline.factory import named_profile, profile_names
from src.pipeline.parts.datamodels import PartedRun, PartMachine
from src.pipeline.parts.parted_prediction import PartedPrediction
from src.pipeline.parts.subprocess_launcher import GPU_VARIABLE, SubprocessPartLauncher
from src.pipeline.profile_files import (
    HashSource,
    ProfileFiles,
    files_without_hash,
    public_source_files,
    run_fingerprint,
)
from src.pipeline.repository.part_repository import PartRepository
from src.pipeline.repository.stored_profile_repository import StoredProfileRepository
from src.pipeline.retrieval import RetrievalPipeline
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.spectra.datamodels import HitRescoringConfig, HitSimilarity, Molecule, PeakCleaningConfig
from src.spectra.repository.competition_data_repository import (
    SMILES,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)
from src.spectra.repository.lotus_references import LOTUS_ANALOG_DISCOUNT, LotusReferenceRepository
from src.spectra.repository.prediction_reference_repository import (
    MASSBANK_FILE,
    MASSSPECGYM_FILE,
    PredictionReferenceRepository,
    is_prediction_reference_export,
)
from src.towers.repository.two_tower_repository import TwoTowerRepository

logger = logging.getLogger(__name__)
app = typer.Typer(add_completion=False, no_args_is_help=True)

# True Class-3 (`absent_from_pubchem`) selector world splits directly runnable by
# `retrieve validate` without changing `EXAM_SPLITS`.
NO_DB_SELECTOR_WORLDS: dict[str, tuple[str, str | None]] = {
    "s-public.nowhere": ("s-public", None),
    "s-timstof.nowhere": ("s-timstof", None),
    "s-timstof-held.nowhere": ("s-timstof", "held"),
    "s-timstof-fit.nowhere": ("s-timstof", "fit"),
}
SELECTOR_HELD_COUNT = 250

RETRIEVAL_SPEC = "0005"
# With two indexes a structure's similarity is blended, so each index is asked for more of its hits: a structure
# high in one index should bring its similarity from the other, where it may stand lower.
BLENDED_HITS = 2000
# The encoder's share in the blend. On tuning structures 0.6 to 0.9 found the most similar analogs, and on the 250

# Results).
DEFAULT_ENCODER_WEIGHT = 0.3

DEFAULT_GENERATED_PENALTY = EditsBlock().penalty
DEFAULT_EDIT_PARENTS = EditGeneratorConfig().parents

DEFAULT_DECODER_SHARE = DecoderShareConfig()

# 0.005 at most at this value, and a molecule only PubChem holds gains 0.14 to 0.42; at 0.1 the 250 lose 0.011.
DEFAULT_PUBCHEM_PENALTY = PubchemBlock().penalty
DEFAULT_PUBCHEM_POOLED = PubchemGeneratorConfig().pooled
DEFAULT_WRITTEN_PENALTY = WrittenBlock.model_fields["penalty"].default
DEFAULT_WRITTEN_FORMULAS = WrittenGeneratorConfig().formulas
DEFAULT_WRITTEN_KEPT = WrittenGeneratorConfig().kept
DEFAULT_WRITTEN_TOWER_FORMULAS = FormulaRuleConfig().tower_formulas

DEFAULT_FORMULA_PUBCHEM_WEIGHT = 0.3
DEFAULT_WRITTEN_BEAM = StructureWriterConfig().beam_width
DEFAULT_RESCORED_HITS = HitRescoringConfig().searched
DEFAULT_ANALOGS = AnalogGeneratorConfig().analogs
DEFAULT_SPLITS = "p1-typical,p2,p3,p1"

OrderOption = Annotated[
    str,
    typer.Option(
        help="How the pool is ordered: library-first (a candidate whose own spectra match well, then the analog "
        "evidence), analog, library (the baseline's order), larger, rrf, mass (the mass error alone: a floor); and "
        "with --fingerprint-model: fingerprint, library-first-fingerprint, library-first-both, "
        "library-first-standardized; and with --two-towers: towers, library-first-towers (a library match, then the "
        "analog evidence plus a share of the towers' score)."
    ),
]
AnalogFormOption = Annotated[
    str, typer.Option(help="How a spectrum's analogs become a candidate's evidence: weighted or best-product.")
]
LibraryConfidenceOption = Annotated[
    float,
    typer.Option(help="With --order library-first: the library score from which a candidate's own spectra lead."),
]
RelatedAdductsOption = Annotated[
    float | None,
    typer.Option(
        min=0.0,
        max=1.0,
        help="A related adduct's reference spectra stand in when a candidate has none of the query's adduct: an [M+NH4]+ spectrum is compared with the candidate's [M+H]+ references, at this discount. One discount for every related adduct; a profile sets one for each.",
    ),
]
FingerprintModelOption = Annotated[
    str | None,
    typer.Option(help="A fingerprint network trained by `fingerprint train`: its score joins the pool."),
]
SpectrumEncoderOption = Annotated[
    str | None,
    typer.Option(
        help="A spectrum encoder trained by `encoder train`: analog search then finds a molecule's analogs by the encoder's embeddings, not by shared peaks."
    ),
]
EncoderWeightOption = Annotated[
    float,
    typer.Option(
        min=0.0,
        max=1.0,
        help="With --spectrum-encoder: the encoder's share of a library structure's similarity; the rest is the "
        "binned index's. 1 searches by the encoder alone.",
    ),
]
EncoderSameAdductOption = Annotated[
    bool,
    typer.Option(help="With --spectrum-encoder: search only library spectra of the query's adduct."),
]
AnalogHitsOption = Annotated[
    int | None,
    typer.Option(
        min=1,
        help="Library spectra taken from each spectrum index for one of the molecule's spectra (default: "
        f"{AnalogGeneratorConfig().hits}, or {BLENDED_HITS} when two indexes are blended).",
    ),
]
AnalogsOption = Annotated[
    int,
    typer.Option(
        min=1,
        help="The distinct library structures, the most similar first, kept as a spectrum's analogs.",
    ),
]
RescoreAnalogsOption = Annotated[
    str | None,
    typer.Option(
        help="Score the binned index's hits again peak by peak before the analogs are taken from them: modified-cosine (a peak may also pair with one shifted by the difference of the two precursors), or cosine (as they are)."
    ),
]
RescoredHitsOption = Annotated[
    int,
    typer.Option(
        min=1,
        help="With --rescore-analogs: the binned index's best hits a spectrum scored again; the analogs come from the "
        "best of them by the new score.",
    ),
]
TwoTowersOption = Annotated[
    str | None,
    typer.Option(
        help="Two towers trained by `towers train`: their score joins the pool, for the orders towers and library-first-towers. Several names separated by commas: the mean of their scores."
    ),
]
TowerWeightOption = Annotated[
    float,
    typer.Option(min=0.0, help="With --order library-first-towers: the towers' share beside the analog evidence."),
]
GenerateEditsOption = Annotated[
    bool,
    typer.Option(
        help="Also propose structures that are in no database: one-edit products of database structures. Needs --two-towers, which choose the structures to edit and score the products."
    ),
]
GeneratedPenaltyOption = Annotated[
    float,
    typer.Option(min=0.0, help="With --generate-edits: taken off a generated candidate's score before the order."),
]
EditParentsOption = Annotated[
    int, typer.Option(min=1, help="With --generate-edits: the database structures edited for a molecule.")
]
StructureDecoderOption = Annotated[
    str | None,
    typer.Option(
        help="A structure decoder trained by `decoder train`: it judges every candidate of the pool, and each candidate's share of the pool's probability is added to the order."
    ),
]
DecoderWeightOption = Annotated[
    float,
    typer.Option(
        min=0.0, help="With --structure-decoder: what a candidate's share of the pool's probability weighs."
    ),
]
DecoderTemperatureOption = Annotated[
    float,
    typer.Option(min=0.01, help="With --structure-decoder: the temperature of the softmax that makes the shares."),
]
DecoderFormulaShareOption = Annotated[
    float,
    typer.Option(
        min=0.0,
        help="With --structure-decoder: how much of a candidate's log-probability from its formula alone is taken "
        "off the one given the spectra.",
    ),
]
PubchemOption = Annotated[
    bool,
    typer.Option(
        help="Also propose the structures of the molecule's mass that only PubChem holds, from the table built by build-pubchem-database. Needs --two-towers, which choose among them."
    ),
]
PubchemPenaltyOption = Annotated[
    float,
    typer.Option(min=0.0, help="With --pubchem: taken off the score of a candidate only PubChem holds."),
]
PubchemPooledOption = Annotated[
    int, typer.Option(min=1, help="With --pubchem: PubChem's candidates that join a molecule's pool, at most.")
]
WrittenStructuresOption = Annotated[
    str | None,
    typer.Option(
        help="A structure decoder that also writes structures from the spectra: its most probable, for the towers' likeliest formulas, join the pool as a group of their own. Needs --two-towers and the decoder's table of connections (`decoder connections NAME`)."
    ),
]
WrittenPenaltyOption = Annotated[
    float, typer.Option(min=0.0, help="With --written-structures: taken off a written structure's score.")
]
WrittenFormulasOption = Annotated[
    int,
    typer.Option(min=1, help="With --written-structures: the formula hypotheses written for, the likeliest first."),
]
WrittenBeamOption = Annotated[
    int, typer.Option(min=1, help="With --written-structures: the beam search's width, for each formula.")
]
WrittenKeptOption = Annotated[
    int,
    typer.Option(min=1, help="With --written-structures: the decoder's most probable structures kept a molecule."),
]
WrittenFormulaRulesOption = Annotated[
    bool,
    typer.Option(
        help="With --written-structures: the formula selector by rules. The towers' first formulas lead; then the formulas of the molecule's mass that best explain its peaks."
    ),
]
WrittenTowerFormulasOption = Annotated[
    int,
    typer.Option(
        min=0, help="With --written-formula-rules: the towers' formulas kept first, before the rules' own."
    ),
]
WrittenFormulaPubchemOption = Annotated[
    bool,
    typer.Option(
        help="With --written-formula-rules: PubChem's structures of each formula as a prior beside the heteroatoms'; needs build-pubchem-database's table."
    ),
]
DecoderFloat32Option = Annotated[
    bool,
    typer.Option(
        help="With --structure-decoder or --written-structures: the decoder judges and writes in float32 on a GPU, not bfloat16. Another GPU, such as Kaggle's Tesla T4, then breaks fewer near-ties otherwise than ours; about a quarter slower here."
    ),
]
SubmittedGroupsOption = Annotated[
    str | None,
    typer.Option(
        help="The groups of the pool a ranking may hold, separated by commas: database, edits, pubchem, written. The pool is built and ordered as always. Default: all."
    ),
]
RankerOption = Annotated[
    str | None,
    typer.Option(help="A pool ranker saved by `ranker validate --save`: with it, --order is ranker."),
]
ExternalOption = Annotated[
    bool,
    typer.Option(help="Add the external structures built by build-structure-database to the candidates."),
]
DropIsotopeCopiesOption = Annotated[
    bool,
    typer.Option(
        help="Where two spectra are compared, the library score and the binned index: drop a peak 1.0034 or 2.0067 Da above a more intense one, its 13C copy. The networks read the peaks as they are."
    ),
]
IsotopeCopyBoundOption = Annotated[
    bool,
    typer.Option(
        help="With --drop-isotope-copies: keep a peak taller than a copy can be, m / 12 x 1.1% of the peak of m/z m "
        "under it. It is another fragment."
    ),
]
PrecursorMarginBelowOption = Annotated[
    float | None,
    typer.Option(
        min=0.0,
        metavar="DA",
        help="Where two spectra are compared, the library score and the binned index: drop every peak from this many Da under the precursor's m/z upwards. The networks read the peaks as they are.",
    ),
]


ProfileOption = Annotated[
    str | None,
    typer.Option(
        help="A named profile (`retrieve profile` lists them), or the path of a profile.json a submission stored. It is exactly what runs: no method option may stand beside it."
    ),
]
PublicReferencesOption = Annotated[
    list[str] | None,
    typer.Option(
        "--references",
        help="Add a public library's reference spectra and their structures, as `build_public_sources references` built them (enveda-zenodo, msnlib, mona, gnps; repeat for several; this model), beside a profile's block public_sources. In validation each split leaves out those its rules say, as with --massspecgym.",
    ),
]
StructureTablesOption = Annotated[
    list[str] | None,
    typer.Option(
        "--structure-table",
        help="Add a public structure table to the structure database's external structures (npatlas, chebi, "
        "lipidmaps, lotus-2026, public-new; repeat for several; built by `build_public_sources structures` and "
        "`new-structures`), beside a profile's block public_sources. A class 3 split leaves its true structures out "
        "of it as out of COCONUT.",
    ),
]
MassSpecGymOption = Annotated[
    bool,
    typer.Option(
        help="Add MassSpecGym's spectra that are not copies of training spectra as references, and their structures. In validation each split leaves out those its rules say: a class 2 or 3 split every one of its true structures or their tautomers, a class 1 split those of the query's own source."
    ),
]
HashFilesOption = Annotated[
    bool,
    typer.Option(
        "--hash-files",
        help="Compute the content hash of each file the profile reads that has none yet, and store it beside the "
        "file: seconds a gigabyte, once.",
    ),
]
# The options that say what the method is. `--profile` stands in place of all of them.
METHOD_OPTIONS = (
    "drop_isotope_copies",
    "isotope_copy_bound",
    "precursor_margin_below",
    "order",
    "analog_form",
    "library_confidence",
    "related_adducts",
    "fingerprint_model",
    "spectrum_encoder",
    "encoder_weight",
    "encoder_same_adduct",
    "analog_hits",
    "analogs",
    "rescore_analogs",
    "rescored_hits",
    "two_towers",
    "tower_weight",
    "generate_edits",
    "generated_penalty",
    "edit_parents",
    "structure_decoder",
    "decoder_weight",
    "decoder_temperature",
    "decoder_formula_share",
    "pubchem",
    "pubchem_penalty",
    "pubchem_pooled",
    "written_structures",
    "written_penalty",
    "written_formulas",
    "written_beam",
    "written_kept",
    "written_formula_rules",
    "written_tower_formulas",
    "written_formula_pubchem",
    "decoder_float32",
    "submitted_groups",
    "ranker",
    "external",
)


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def retrieval_pipeline_builder(
    app_settings: AppSettings,
    competition_data_repository: CompetitionDataRepository,
    connectivity_keyer: ConnectivityKeyer,
    run_timer: RunTimer = NO_TIMER,
    morgan_pool: MorganWorkerPool | None = None,
) -> RetrievalPipelineBuilder:
    """The builder of retrieval pipelines over the networks and tables of the data directory, its pipelines timed by
    `run_timer`, the Morgan bits of their large batches computed by `morgan_pool` (None: in this process). With
    `CASMI_TREE_FRAGMENTS` the fragment judge and the choosers cut fragment sets from one spanning tree, and the run's
    times say so."""
    if app_settings.tree_fragments:
        run_timer.note("fragment cut", "tree")
    return data_dir_pipeline_builder(
        competition_data_repository,
        app_settings.data_dir,
        connectivity_keyer,
        default_device(),
        run_timer,
        morgan_pool,
        tree_fragments=app_settings.tree_fragments,
    )


def run_timer_for(device: torch.device) -> RunTimer:
    return RunTimer(settle=torch.cuda.synchronize if device.type == "cuda" else None)


def run_morgan_pool(ctx: typer.Context, app_settings: AppSettings) -> MorganWorkerPool:
    """The Morgan workers of this command's run (`CASMI_MORGAN_WORKERS`), stopped when the command ends."""
    morgan_pool = MorganWorkerPool(app_settings.morgan_workers)
    ctx.call_on_close(morgan_pool.close)
    return morgan_pool


def note_the_machine(run_timer: RunTimer, morgan_pool: MorganWorkerPool | None = None) -> None:
    """The cores, the GPUs, the peak memory and the Morgan workers, for the head of the run's table."""
    run_timer.note("cores", len(os.sched_getaffinity(0)))
    if morgan_pool is not None:
        run_timer.note("Morgan workers", morgan_pool.workers)
        run_timer.note("Morgan batches in the workers", morgan_pool.batches)
        run_timer.note("Morgan batches the workers failed", morgan_pool.fallbacks)
    gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    run_timer.note("GPUs", f"{gpus} ({torch.cuda.get_device_name(0)})" if gpus else "0")
    if gpus:
        run_timer.note("GB of the first GPU used at most", torch.cuda.max_memory_allocated(0) / 1e9)
    # On Linux the peak resident memory of this process, in kilobytes.
    run_timer.note("peak memory GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)


def profile_files(app_settings: AppSettings) -> ProfileFiles:
    return ProfileFiles.at(app_settings.data_dir)


def _two_tower_names(two_towers: str | None) -> tuple[str, ...]:
    """The names in `--two-towers`: one, or several separated by commas."""
    return tuple(name.strip() for name in two_towers.split(",") if name.strip()) if two_towers else ()


def _problems(error: ValidationError) -> str:
    """What a profile refused, without pydantic's frame around it."""
    return "; ".join(problem["msg"].removeprefix("Value error, ") for problem in error.errors())


def _comparison_cleaning(
    drop_isotope_copies: bool, isotope_copy_bound: bool, precursor_margin_below: float | None
) -> PeakCleaningConfig | None:
    if isotope_copy_bound and not drop_isotope_copies:
        raise typer.BadParameter("--isotope-copy-bound needs --drop-isotope-copies")
    if not drop_isotope_copies and precursor_margin_below is None:
        return None
    return PeakCleaningConfig(
        isotope_copies=drop_isotope_copies,
        isotope_copy_bound=isotope_copy_bound,
        precursor_margin_below=precursor_margin_below,
    )


def profile_from_options(
    drop_isotope_copies: bool = False,
    isotope_copy_bound: bool = False,
    precursor_margin_below: float | None = None,
    order: str = PoolOrder.CONFIDENT_LIBRARY.value,
    analog_form: str = AnalogEvidenceForm.WEIGHTED.value,
    library_confidence: float = DEFAULT_LIBRARY_CONFIDENCE,
    related_adducts: float | None = None,
    fingerprint_model: str | None = None,
    spectrum_encoder: str | None = None,
    encoder_weight: float = DEFAULT_ENCODER_WEIGHT,
    encoder_same_adduct: bool = False,
    analog_hits: int | None = None,
    analogs: int = DEFAULT_ANALOGS,
    rescore_analogs: str | None = None,
    rescored_hits: int = DEFAULT_RESCORED_HITS,
    two_towers: str | None = None,
    tower_weight: float = DEFAULT_TOWER_WEIGHT,
    generate_edits: bool = False,
    generated_penalty: float = DEFAULT_GENERATED_PENALTY,
    edit_parents: int = DEFAULT_EDIT_PARENTS,
    structure_decoder: str | None = None,
    decoder_weight: float = DEFAULT_DECODER_SHARE.weight,
    decoder_temperature: float = DEFAULT_DECODER_SHARE.temperature,
    decoder_formula_share: float = DEFAULT_DECODER_SHARE.formula_share,
    pubchem: bool = False,
    pubchem_penalty: float = DEFAULT_PUBCHEM_PENALTY,
    pubchem_pooled: int = DEFAULT_PUBCHEM_POOLED,
    written_structures: str | None = None,
    written_penalty: float = DEFAULT_WRITTEN_PENALTY,
    written_formulas: int = DEFAULT_WRITTEN_FORMULAS,
    written_beam: int = DEFAULT_WRITTEN_BEAM,
    written_kept: int = DEFAULT_WRITTEN_KEPT,
    written_formula_rules: bool = False,
    written_tower_formulas: int = DEFAULT_WRITTEN_TOWER_FORMULAS,
    written_formula_pubchem: bool = False,
    decoder_float32: bool = False,
    submitted_groups: str | None = None,
    ranker: str | None = None,
    external: bool = True,
) -> PipelineProfile:
    towers = _two_tower_names(two_towers)
    if spectrum_encoder is not None and encoder_weight <= 0.0:
        raise typer.BadParameter("--encoder-weight 0 leaves the encoder out: drop --spectrum-encoder instead")
    if generate_edits and not towers:
        raise typer.BadParameter("--generate-edits needs --two-towers")
    if pubchem and not towers:
        raise typer.BadParameter("--pubchem needs --two-towers")
    if written_structures and not towers:
        raise typer.BadParameter("--written-structures needs --two-towers")
    if written_formula_rules and not written_structures:
        raise typer.BadParameter("--written-formula-rules needs --written-structures")
    blended = spectrum_encoder is not None and encoder_weight < 1.0
    comparison = _comparison_cleaning(drop_isotope_copies, isotope_copy_bound, precursor_margin_below)
    try:
        pool_order = PoolOrder.RANKER if ranker is not None else PoolOrder(order)
        if pool_order == PoolOrder.RANKER and ranker is None:
            raise typer.BadParameter("the order ranker needs --ranker NAME")
        if pool_order in FINGERPRINT_ORDERS and fingerprint_model is None:
            raise typer.BadParameter(f"the order {pool_order.value} needs --fingerprint-model")
        if pool_order in TOWER_ORDERS and not towers:
            raise typer.BadParameter(f"the order {pool_order.value} needs --two-towers")
        return PipelineProfile(
            spectra=SpectraBlock(comparison=comparison),
            databases=DatabasesBlock(external=external),
            library=LibraryBlock(
                generator=SpectralLibraryGeneratorConfig(
                    related_adducts=RelatedAdductsConfig.for_every_related_adduct(related_adducts)
                    if related_adducts is not None
                    else None
                ),
                confidence=library_confidence,
            ),
            analogs=AnalogsBlock(
                generator=AnalogGeneratorConfig(
                    form=AnalogEvidenceForm(analog_form),
                    hits=analog_hits or (BLENDED_HITS if blended else AnalogGeneratorConfig().hits),
                    analogs=analogs,
                    index_weights=(1.0 - encoder_weight, encoder_weight) if blended else (1.0,),
                ),
                encoder=EncoderBlock(
                    network=spectrum_encoder, index=EmbeddingSpectrumIndexConfig(same_adduct=encoder_same_adduct)
                )
                if spectrum_encoder
                else None,
                rescoring=HitRescoringConfig(similarity=HitSimilarity(rescore_analogs), searched=rescored_hits)
                if rescore_analogs
                else None,
            ),
            fingerprint=FingerprintBlock(network=fingerprint_model) if fingerprint_model else None,
            towers=TowersBlock(networks=towers, weight=tower_weight) if towers else None,
            edits=EditsBlock(generator=EditGeneratorConfig(parents=edit_parents), penalty=generated_penalty)
            if generate_edits
            else None,
            pubchem=PubchemBlock(generator=PubchemGeneratorConfig(pooled=pubchem_pooled), penalty=pubchem_penalty)
            if pubchem
            else None,
            written=WrittenBlock(
                network=written_structures,
                writer=StructureWriterConfig(beam_width=written_beam),
                generator=WrittenGeneratorConfig(
                    formulas=written_formulas,
                    kept=written_kept,
                    formula_rules=_formula_rules(
                        written_formula_rules, written_tower_formulas, written_formula_pubchem
                    ),
                ),
                penalty=written_penalty,
            )
            if written_structures
            else None,
            judge=JudgeBlock(
                network=structure_decoder,
                share=DecoderShareConfig(
                    weight=decoder_weight, temperature=decoder_temperature, formula_share=decoder_formula_share
                ),
            )
            if structure_decoder
            else None,
            order=pool_order,
            ranker=ranker,
            submitted_groups=_group_names(submitted_groups),
            decoder_precision=DecoderPrecision.FLOAT32 if decoder_float32 else None,
        )
    except ValidationError as error:
        raise typer.BadParameter(_problems(error)) from error
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error


def _formula_rules(chosen: bool, tower_formulas: int, pubchem: bool) -> FormulaRuleConfig | None:
    """The selector by rules' config when `chosen`; None keeps the towers' formulas alone."""
    if not chosen:
        if pubchem:
            raise typer.BadParameter("--written-formula-pubchem needs --written-formula-rules")
        return None
    return FormulaRuleConfig(
        tower_formulas=tower_formulas, pubchem_weight=DEFAULT_FORMULA_PUBCHEM_WEIGHT if pubchem else 0.0
    )


def _group_names(names: str | None) -> tuple[PoolGroupName, ...] | None:
    """`written,database` as the groups it names; None for none given. Refuses a name that is no group."""
    if names is None:
        return None
    try:
        return tuple(PoolGroupName(name.strip()) for name in names.split(",") if name.strip())
    except ValueError as error:
        known = ", ".join(name.value for name in PoolGroupName)
        raise typer.BadParameter(f"{error}: the groups are {known}") from error


def _named_or_stored(chosen: str) -> tuple[PipelineProfile, StoredProfile | None]:
    """The profile `chosen` names, or the one stored at that path with what was stored beside it."""
    if chosen in profile_names():
        return named_profile(chosen), None
    if not Path(chosen).is_file():
        raise typer.BadParameter(
            f"no profile {chosen!r}: the named profiles are {', '.join(profile_names())}, and no file is at that path"
        )
    try:
        stored_profile = StoredProfileRepository().load(Path(chosen))
    except ValueError as error:
        raise typer.BadParameter(_problems(error) if isinstance(error, ValidationError) else str(error)) from error
    return stored_profile.profile, stored_profile


def _chosen_profile(ctx: typer.Context) -> tuple[PipelineProfile, StoredProfile | None]:
    """The profile the command runs: the one `--profile` names, or the one its method options describe. A method
    option beside `--profile` is refused: a named profile is exactly what ran."""
    options = {name: ctx.params[name] for name in METHOD_OPTIONS if name in ctx.params}
    chosen = ctx.params.get("profile")
    if chosen is None:
        return profile_from_options(**options), None
    # Typer brings its own copy of click, so the source is read by its name: DEFAULT when the option wasn't given.
    given = [
        "--" + name.replace("_", "-")
        for name in options
        if getattr(ctx.get_parameter_source(name), "name", "DEFAULT") != "DEFAULT"
    ]
    if given:
        raise typer.BadParameter(f"--profile is exactly what runs: drop {', '.join(given)}, or derive a profile")
    return _named_or_stored(chosen)


def _profile_identity(
    app_settings: AppSettings,
    profile: PipelineProfile,
    stored_profile: StoredProfile | None = None,
    hash_source: HashSource = HashSource.STORED,
    *,
    massbank: bool = False,
    lotus: bool = False,
    massspecgym: bool = False,
    extra_files: Sequence[tuple[Path, str]] = (),
) -> tuple[list[ProfileFile], str | None]:
    """The files `profile` reads and the run's fingerprint, printed. Exits with a usage error for a network or a
    table the profile names and the data directory doesn't hold: before any data is read."""
    files = profile_files(app_settings).files(
        profile, hash_source, massbank=massbank, lotus=lotus, massspecgym=massspecgym, extra_files=extra_files
    )
    absent = [f"{file.label} ({file.hashed})" for file in files if file.required and not file.exists]
    if absent:
        raise typer.BadParameter(f"not in {app_settings.data_dir}: {', '.join(absent)}")
    fingerprint = run_fingerprint(profile, files)
    typer.echo(
        f"Profile: {profile.name or 'made from the options'}; settings' fingerprint {profile.settings_fingerprint}; "
        f"run's fingerprint {fingerprint or 'unknown: ' + _without_hash(files)}"
    )
    if (
        stored_profile
        and stored_profile.run_fingerprint
        and fingerprint not in (None, stored_profile.run_fingerprint)
    ):
        typer.echo(
            f"The stored profile ran as {stored_profile.run_fingerprint}: a file it reads has changed since it was "
            "written."
        )
    return files, fingerprint


def _echo_runtime_versions() -> None:
    versions = runtime_versions()
    typer.echo(versions.described)
    warning = versions.torch_warning()
    if warning:
        typer.echo(warning, err=True)


def _without_hash(files: Sequence[ProfileFile]) -> str:
    """Why a run has no fingerprint, and what gives it one."""
    names = ", ".join(f"{file.hashed} ({file.label})" for file in files_without_hash(files))
    return (
        f"no stored hash for {names}; --hash-files, on `retrieve validate` and `retrieve profile`, stores it once"
    )


def described_method(profile: PipelineProfile, with_external: bool) -> str:
    analog, encoder = profile.analogs.generator, profile.analogs.encoder
    order_text = profile.order.value
    if profile.order == PoolOrder.CONFIDENT_LIBRARY:
        order_text += f" at {profile.library.confidence}"
    method = (
        f"The spectral library and analog search, pool order {order_text}, analog evidence {analog.form.value}, "
        f"{'with' if with_external else 'without'} external structures"
    )
    if profile.library.generator.related_adducts is not None:
        method += f", {_related_adducts_described(profile.library.generator.related_adducts)}"
    if profile.spectra.comparison:
        method += f", {_cleaning_described(profile.spectra.comparison)}"
    if profile.fingerprint:
        method += f", fingerprint network {profile.fingerprint.network}"
    if encoder:
        method += (
            f", analogs found by spectrum encoder {encoder.network} "
            f"({'the same adduct' if encoder.index.same_adduct else 'any adduct'}"
            + (
                f"; blended {analog.index_weights[1]:g} with the binned index, {analog.hits} hits an index)"
                if len(analog.index_weights) == 2
                else ", alone)"
            )
        )
    if analog.analogs != DEFAULT_ANALOGS:
        method += f", {analog.analogs} analogs a spectrum"
    if profile.analogs.rescoring:
        rescoring = profile.analogs.rescoring
        method += (
            f", the binned index's {rescoring.searched} best hits a spectrum ordered again by the "
            f"{rescoring.similarity.value.replace('-', ' ')}"
        )
    if profile.towers:
        method += f", {_towers_described(profile.towers.networks)}" + (
            f" (weight {profile.towers.weight:g} beside the analog evidence)"
            if profile.order == PoolOrder.CONFIDENT_LIBRARY_THEN_ANALOG_AND_TOWERS
            else ""
        )
    if profile.edits:
        method += (
            f", structures generated by one edit of the {profile.edits.generator.parents} best database structures "
            f"(penalty {profile.edits.penalty:g})"
        )
    if profile.judge:
        share = profile.judge.share
        analog_mode = f", analog stream {profile.judge.analog_mode}" if profile.judge.analog_mode else ""
        method += (
            f", judged by {_decoders_described(profile.judge.networks)} (weight {share.weight:g}, temperature "
            f"{share.temperature:g}, less {share.formula_share:g} x its answer from the formula alone{analog_mode})"
        )
    if profile.pubchem:
        generator = profile.pubchem.generator
        if generator.round_trip_only:
            method += (
                f", up to {generator.group_size_at_most} distinct PubChem structures ranked by the round-trip encoder "
                f"(penalty {profile.pubchem.penalty:g})"
            )
        else:
            method += (
                f", the {generator.pooled} best structures only PubChem holds (penalty {profile.pubchem.penalty:g})"
            )
    if profile.chooser_records:
        records = profile.chooser_records
        parent_chooser = profile.edits.generator.parent_chooser if profile.edits else None
        pubchem_chooser = profile.pubchem.generator.chooser if profile.pubchem else None
        if parent_chooser:
            method += (
                f", the parents edited chosen of the towers' first {parent_chooser.recorded} by the towers + "
                f"{parent_chooser.weight:g} x the {'shifted ' if parent_chooser.shifted else ''}match of their records"
            )
        if pubchem_chooser:
            method += (
                f", PubChem's kept chosen of the towers' first {profile.pubchem.generator.proposed} by the towers + "
                f"{pubchem_chooser.weight:g} x the match of their records"
            )
        method += f" ({records.network} at the grid {records.grid}, store {records.records or 'none'})"
    if profile.generated_tower and profile.towers:
        method += (
            f", the generated tower's column ({profile.towers.networks[0]}'s spectrum tower reading each candidate's "
            f"generated spectra from the records of the block {profile.record_reader})"
        )
    if profile.documented:
        documented = profile.documented
        method += (
            f", the documented structures of the mass ({documented.table or 'PubChemLite'}'s table, penalty "
            f"{documented.penalty:g}) and {documented.weight:g} x each candidate's documentation in the order"
        )
    if profile.mass_error:
        method += f", {profile.mass_error.weight:g} off a score for each ppm of mass error (up to {profile.mass_error.cap:g})"
    if profile.fragment_judge:
        share = profile.fragment_judge.share
        whose = ", ".join(group.value for group in share.groups) or "every"
        judge_name = (
            f"fragment generator {profile.fragment_judge.network}'s match"
            if profile.fragment_judge.network
            else "fragment-explanation judge's"
        )
        method += (
            f", {share.weight:g} x the {judge_name} score for {whose} candidates"
            if share.term == "plain"
            else f", {share.weight:g} x the {judge_name} share for {whose} candidates "
            f"(temperature {share.temperature:g})"
        )
    if profile.likeness:
        likeness = profile.likeness
        whose = ", ".join(group.value for group in likeness.groups) or "every"
        method += f", {likeness.weight:g} x the natural product-likeness for {whose} candidates" + (
            ", which chooses PubChem's" if likeness.chooses_pubchem else ""
        )
    if profile.written and profile.written.silent:
        method += ", the written group in the order and silent (no structure written)"
    elif profile.written:
        written = profile.written
        rules = written.generator.formula_rules
        admission = (
            "first novel mass-matched structures" if written.generator.filter_before_limit else "most probable"
        )
        chooser = (
            "the towers' "
            if rules is None
            else f"the formula selector by rules' (the towers' first {rules.tower_formulas}"
            + (", PubChem's prior) " if rules.pubchem_weight > 0 else ") ")
        )
        method += (
            f", structures written by {_decoders_described(written.networks)} for {chooser}"
            f"{written.generator.formulas} likeliest formulas (a beam of {written.writer.beam_width}, its "
            f"{written.generator.kept} {admission}; penalty {written.penalty:g}"
            + (", the decoder's share apart)" if written.judged_apart else ")")
        )
    if profile.decoder_precision:
        method += f", the structure decoder in {profile.decoder_precision.value}"
    if profile.documentation_rerank:
        rerank = profile.documentation_rerank
        method += (
            f"; the first {rerank.depth} of the order re-ranked by -{rerank.rank_weight:g} ln(rank) + "
            f"{rerank.weight:g} x documentation (table {rerank.table or 'PubChemLite'}"
            + (", the first place locked)" if rerank.lock_first else ")")
        )
    if profile.lists:
        views = ", ".join(f"{view.name} ({'+'.join(view.groups)}, {view.depth})" for view in profile.lists.views)
        method += f"; the public arm's lists {views}, merged by place (spec 0067)"
        if profile.arm_fuser:
            method += f", and fused with our arm by {profile.arm_fuser.form}"
    if profile.final_stages:
        method += f"; then the stages {', '.join(stage.kind for stage in profile.final_stages)}"
    if profile.submitted_groups:
        method += (
            f"; the ranking holds the groups {', '.join(group.value for group in profile.submitted_groups)} only"
        )
    if profile.submitted_probe:
        probe = profile.submitted_probe
        method += (
            f"; a recall probe: {probe.filler} fillers, then the places {probe.first + 1} to {probe.depth} of the "
            f"order in a drawn order (a true structure among them scores {probe.expected_value:.4f} on average)"
        )
    return f"Profile {profile.name}. {method}" if profile.name else method


def _related_adducts_described(related_adducts: RelatedAdductsConfig) -> str:
    """`a related adduct's references standing in (discount 0.8 for each)`; with a discount an adduct when they
    differ, or cover fewer adducts: `(discount [M+K]+ 0.4, [M+NH4]+ 0.8, ...)`."""
    discounts = related_adducts.discounts
    values = set(discounts.values())
    if set(discounts) == set(RELATED_ADDUCTS) and len(values) == 1:
        return f"a related adduct's references standing in (discount {values.pop():g} for each)"
    listed = ", ".join(f"{adduct} {discount:g}" for adduct, discount in sorted(discounts.items()))
    return f"a related adduct's references standing in (discount {listed or 'for none'})"


def _cleaning_described(cleaning: PeakCleaningConfig) -> str:
    """`spectra compared without isotope copies (under the bound) and without the peaks from 1.6 Da under the
    precursor upwards`, or one of the two."""
    dropped = []
    if cleaning.isotope_copies:
        dropped.append("isotope copies" + (" (under the bound)" if cleaning.isotope_copy_bound else ""))
    if cleaning.precursor_margin_below is not None:
        dropped.append(f"the peaks from {cleaning.precursor_margin_below:g} Da under the precursor upwards")
    return "spectra compared without " + " and without ".join(dropped)


def _towers_described(names: Sequence[str]) -> str:
    """`two towers tw-b`, or `the mean of the two towers tw-b, tw-c and tw-d`."""
    if len(names) == 1:
        return f"two towers {names[0]}"
    return f"the mean of the two towers {', '.join(names[:-1])} and {names[-1]}"


def _decoders_described(names: Sequence[str]) -> str:
    """`structure decoder r4-50`, or `the ensemble of the structure decoders ws-a and ws-b` (`src.decoder.ensemble`)."""
    if len(names) == 1:
        return f"structure decoder {names[0]}"
    return f"the ensemble of the structure decoders {', '.join(names[:-1])} and {names[-1]}"


def _external_structures(app_settings: AppSettings, external: bool) -> pd.DataFrame | None:
    repository = StructureDatabaseRepository(app_settings.data_dir)
    if not external:
        return None
    if not repository.exists():
        typer.echo(f"No external structures at {repository.path}: only the training structures are candidates.")
        return None
    structures = repository.load()
    typer.echo(f"External structures: {len(structures)} from {repository.path}")
    return structures


def _public_names(
    profile: PipelineProfile, references: list[str] | None, tables: list[str] | None
) -> tuple[list[str], list[str]]:
    block = profile.public_sources
    chosen_references = list(block.references) if block else []
    chosen_tables = list(block.structure_tables) if block else []
    chosen_references += [name for name in references or () if name not in chosen_references]
    chosen_tables += [name for name in tables or () if name not in chosen_tables]
    return chosen_references, chosen_tables


def _public_files(references: list[str], tables: list[str]) -> list[tuple[Path, str]]:
    try:
        return public_source_files(references, tables)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error


def _licensed_rows(app_settings: AppSettings, supplements: Sequence[Path]) -> np.ndarray | None:
    rows = licensed_supplement_rows(app_settings.data_dir, supplements)
    if rows is not None:
        total = sum(pq.ParquetFile(app_settings.data_dir / path).metadata.num_rows for path in supplements)
        typer.echo(
            f"Public libraries: {total - len(rows)} spectra without an open licence or from a library named after NIST "
            "left out"
        )
    return rows


def _label_screen(
    app_settings: AppSettings,
    profile: PipelineProfile,
    repository: CompetitionDataRepository,
    supplements: Sequence[Path],
    *,
    prediction: bool = False,
) -> LabelScreen | None:
    name = profile.public_sources.label_conflicts if profile.public_sources else None
    if name is None:
        return None
    if not isinstance(repository, PredictionReferenceRepository):
        raise typer.BadParameter(f"label conflicts {name}: the run reads no public library")
    library_of = {path: library for library, path in PUBLIC_REFERENCE_FILES.items()}
    libraries = {
        library_of[Path(path)]: number for number, path in enumerate(supplements) if Path(path) in library_of
    }
    table = LabelConflictRepository(app_settings.data_dir)
    try:
        built_from = table.library_hashes(name) if table.path(name).is_file() else {}
        conflicts = table.load(name)
        prediction_only = table.prediction_only(name)
    except FileNotFoundError as error:
        raise typer.BadParameter(str(error)) from error
    if prediction_only and not prediction:
        raise typer.BadParameter(
            f"label conflicts {name} are for prediction; validation needs the conditional table"
        )
    for library in libraries:
        if built_from.get(library) != file_sha256(app_settings.data_dir / PUBLIC_REFERENCE_FILES[library]):
            raise typer.BadParameter(
                f"label conflicts {name} were not built from this run's {library} references: build a new table "
                "(`build_public_sources label-conflicts NEW-NAME`)"
            )
    try:
        return LabelScreen.for_run(conflicts, repository, libraries, prediction_only=prediction_only)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error


def _screened_splits(label_screen: LabelScreen, splits: list[ValidationSplit], name: str) -> list[ValidationSplit]:
    """Each split with the label screen applied to its own library: a public library spectrum leaves only where the
    training spectrum it conflicts with is in that split's library (a class 1 split hides its query's own source's)."""
    screened = []
    for split in splits:
        library_rows, left_out = label_screen.screened(split.library_rows)
        _echo_screened(name, split.name, left_out)
        screened.append(split.model_copy(update={"library_rows": library_rows}))
    return screened


def _echo_screened(name: str, where: str, left_out: dict[str, int]) -> None:
    """One line of what the label screen left out of a library, by public library."""
    by_library = ", ".join(f"{library} {count}" for library, count in left_out.items()) or "none"
    typer.echo(
        f"Label screen {name}, {where}: {sum(left_out.values())} public library spectra left out, whose exact peaks a "
        f"training spectrum holds under another structure ({by_library})"
    )


def _with_structure_tables(
    app_settings: AppSettings, external: pd.DataFrame | None, tables: list[str] | None
) -> pd.DataFrame | None:
    """`external` with the named public structure tables' structures added (key, SMILES, exact mass)."""
    for name in tables or ():
        table = PublicStructureRepository(app_settings.data_dir, name).load()[[STRUCTURE_KEY, SMILES, EXACT_MASS]]
        before = 0 if external is None else len(external)
        external = table if external is None else pd.concat([external, table]).drop_duplicates(STRUCTURE_KEY)
        typer.echo(f"Structure table {name}: {len(table)} structures, {len(external) - before} new to the database")
    return external


def _echo_pubchem(app_settings: AppSettings, profile: PipelineProfile) -> None:
    if profile.pubchem:
        repository = PubchemStructureRepository(app_settings.data_dir)
        typer.echo(f"PubChem structures: {repository.structure_count()} from {repository.path}")


def _built(builder: RetrievalPipelineBuilder, profile: PipelineProfile, *, allow_serving_only: bool = False):
    try:
        return builder.build(profile, allow_serving_only=allow_serving_only)
    except (FileNotFoundError, ValueError) as error:
        raise typer.BadParameter(str(error)) from error


@app.command()
def predict(
    ctx: typer.Context,
    output: Annotated[Path, typer.Option(help="Where to write the submission.", dir_okay=False)] = Path(
        "submission.csv"
    ),
    profile: ProfileOption = None,
    massbank: Annotated[
        bool, typer.Option(help="Add the locally built MassBank references and structures.")
    ] = False,
    lotus: Annotated[
        bool, typer.Option(help="Search the offline LOTUS/ISDB predicted analogs at half weight.")
    ] = False,
    massspecgym: MassSpecGymOption = False,
    public_references: PublicReferencesOption = None,
    structure_tables: StructureTablesOption = None,
    run_fingerprint_expected: Annotated[
        str | None,
        typer.Option(
            "--run-fingerprint",
            help="Rank only when the run's fingerprint is this one, computed from the bytes of the files the "
            "profile reads: a Kaggle notebook's check that the attached weights and tables are the ones validated.",
        ),
    ] = None,
    drop_isotope_copies: DropIsotopeCopiesOption = False,
    isotope_copy_bound: IsotopeCopyBoundOption = False,
    precursor_margin_below: PrecursorMarginBelowOption = None,
    order: OrderOption = PoolOrder.CONFIDENT_LIBRARY.value,
    analog_form: AnalogFormOption = AnalogEvidenceForm.WEIGHTED.value,
    library_confidence: LibraryConfidenceOption = DEFAULT_LIBRARY_CONFIDENCE,
    related_adducts: RelatedAdductsOption = None,
    fingerprint_model: FingerprintModelOption = None,
    spectrum_encoder: SpectrumEncoderOption = None,
    encoder_weight: EncoderWeightOption = DEFAULT_ENCODER_WEIGHT,
    encoder_same_adduct: EncoderSameAdductOption = False,
    analog_hits: AnalogHitsOption = None,
    analogs: AnalogsOption = DEFAULT_ANALOGS,
    rescore_analogs: RescoreAnalogsOption = None,
    rescored_hits: RescoredHitsOption = DEFAULT_RESCORED_HITS,
    two_towers: TwoTowersOption = None,
    tower_weight: TowerWeightOption = DEFAULT_TOWER_WEIGHT,
    generate_edits: GenerateEditsOption = False,
    generated_penalty: GeneratedPenaltyOption = DEFAULT_GENERATED_PENALTY,
    edit_parents: EditParentsOption = DEFAULT_EDIT_PARENTS,
    structure_decoder: StructureDecoderOption = None,
    decoder_weight: DecoderWeightOption = DEFAULT_DECODER_SHARE.weight,
    decoder_temperature: DecoderTemperatureOption = DEFAULT_DECODER_SHARE.temperature,
    decoder_formula_share: DecoderFormulaShareOption = DEFAULT_DECODER_SHARE.formula_share,
    pubchem: PubchemOption = False,
    pubchem_penalty: PubchemPenaltyOption = DEFAULT_PUBCHEM_PENALTY,
    pubchem_pooled: PubchemPooledOption = DEFAULT_PUBCHEM_POOLED,
    written_structures: WrittenStructuresOption = None,
    written_penalty: WrittenPenaltyOption = DEFAULT_WRITTEN_PENALTY,
    written_formulas: WrittenFormulasOption = DEFAULT_WRITTEN_FORMULAS,
    written_beam: WrittenBeamOption = DEFAULT_WRITTEN_BEAM,
    written_kept: WrittenKeptOption = DEFAULT_WRITTEN_KEPT,
    written_formula_rules: WrittenFormulaRulesOption = False,
    written_tower_formulas: WrittenTowerFormulasOption = DEFAULT_WRITTEN_TOWER_FORMULAS,
    written_formula_pubchem: WrittenFormulaPubchemOption = False,
    decoder_float32: DecoderFloat32Option = False,
    submitted_groups: SubmittedGroupsOption = None,
    ranker: RankerOption = None,
    external: ExternalOption = True,
    catalog_cache: Annotated[
        Path | None,
        typer.Option(
            help="The folder of catalog fingerprints a profile with catalog proposals reads: checked against the catalog and read when it exists, built and kept there when it doesn't. A Kaggle notebook attaches one, so it never builds the catalog on its few cores.",
            file_okay=False,
        ),
    ] = None,
    catalog_workers: Annotated[
        int, typer.Option(min=1, help="Processes that build the catalog fingerprints when no cache holds them.")
    ] = 1,
    times: Annotated[
        Path | None,
        typer.Option(
            help="Where to write the run's seconds stage by stage: by default beside the output, `submission.times.json` for `submission.csv`.",
            dir_okay=False,
        ),
    ] = None,
    arm_rankings: Annotated[
        Path | None,
        typer.Option(
            help="Keep the separate A and B rankings of a shared PubChem profile as JSON.", dir_okay=False
        ),
    ] = None,
    b_provenance: Annotated[
        Path | None,
        typer.Option(
            help="Write the sources and library score of each emitted B candidate to this JSONL file.",
            dir_okay=False,
        ),
    ] = None,
    parts: Annotated[
        int,
        typer.Option(
            min=1,
            help="Rank the molecules in this many processes at once, each on its own GPU and its share of the cores, and join their rankings into one file: the same rankings as one process. Not a method option: no fingerprint changes.",
        ),
    ] = 1,
    first_molecules: Annotated[
        int | None,
        typer.Option(
            "--molecules",
            min=1,
            help="Rank only the first N molecules of the test by sorted id (the notebook's quick run ranks the first "
            "24 so): for a check of the same rankings with --parts 1 and 2 on a few molecules.",
        ),
    ] = None,
    max_wall_hours: Annotated[
        float | None,
        typer.Option(
            "--max-wall-hours",
            min=0.0,
            help=(
                "Hard wall-clock circuit breaker in hours (degrades to fast Arm R near the limit "
                "and guarantees complete valid rankings)."
            ),
        ),
    ] = None,
    part_folder: Annotated[Path | None, typer.Option(hidden=True, file_okay=False)] = None,
    part_name: Annotated[str | None, typer.Option(hidden=True)] = None,
) -> None:
    """Rank structures for every molecule of test.parquet and write the submission."""
    app_settings: AppSettings = ctx.obj
    started = time.perf_counter()
    wall_started = time.monotonic()
    if (part_folder is None) != (part_name is None):
        raise typer.BadParameter("--part-folder and --part-name go together: they name a part of --parts")
    chosen_profile, stored_profile = _chosen_profile(ctx)
    if arm_rankings is not None and chosen_profile.shared_pubchem_arm is None:
        raise typer.BadParameter("--arm-rankings requires a shared PubChem profile")
    if (
        arm_rankings is not None
        and part_name is None
        and arm_rankings.resolve()
        in {
            output.resolve(),
            (times or output.with_suffix(".times.json")).resolve(),
        }
    ):
        raise typer.BadParameter("--arm-rankings needs a path distinct from the rankings CSV and run times")
    if b_provenance is not None and part_name is None:
        other_outputs = (output, times or output.with_suffix(".times.json"), arm_rankings)
        if any(other is not None and b_provenance.resolve() == other.resolve() for other in other_outputs):
            raise typer.BadParameter("--b-provenance needs its own output file")
    if part_name is None and (
        parts > 1
        or chosen_profile.b_crossover_sha256
        or chosen_profile.glmr_isomer_bundle_sha256
        or chosen_profile.fragment_vote is not None
    ):
        _echo_runtime_versions()
        if chosen_profile.b_crossover_sha256 is not None and b_provenance is None:
            b_provenance = output.with_suffix(".b-provenance.jsonl")
        wall_kwargs = {"max_wall_hours": max_wall_hours} if max_wall_hours is not None else {}
        _predict_in_parts(
            ctx,
            app_settings,
            output,
            times,
            parts,
            first_molecules,
            started,
            arm_rankings,
            b_provenance,
            **wall_kwargs,
        )
        if chosen_profile.b_crossover_sha256 is not None:
            from cli.b_crossover_predict import crossover_predictions

            crossover_predictions(
                chosen_profile,
                app_settings.data_dir,
                output,
                b_provenance,
                times or output.with_suffix(".times.json"),
            )
        if chosen_profile.glmr_isomer_bundle_sha256:
            from cli.glmr_isomer_predict import glmr_predictions

            glmr_predictions(
                chosen_profile,
                app_settings.data_dir,
                output,
                times or output.with_suffix(".times.json"),
                b_provenance,
            )
        if chosen_profile.fragment_vote is not None:
            from cli.fg_vote_predict import fragment_vote_predictions

            fragment_vote_predictions(
                chosen_profile,
                app_settings.data_dir,
                output,
                times or output.with_suffix(".times.json"),
                b_provenance,
            )
        return
    run_timer = run_timer_for(default_device())
    _echo_runtime_versions()
    public_references, structure_tables = _public_names(chosen_profile, public_references, structure_tables)
    public_files = _public_files(public_references, structure_tables)
    with run_timer.stage("setup/identity"):
        _, fingerprint = _profile_identity(
            app_settings,
            chosen_profile,
            stored_profile,
            HashSource.CONTENT if run_fingerprint_expected else HashSource.STORED,
            massbank=massbank,
            lotus=lotus,
            massspecgym=massspecgym,
            extra_files=public_files,
        )
    if run_fingerprint_expected and fingerprint != run_fingerprint_expected:
        typer.echo(
            f"Problem: this run is {fingerprint}, not {run_fingerprint_expected}: the settings or a file's content "
            "differ from what was validated. Nothing was ranked.",
            err=True,
        )
        raise typer.Exit(code=1)
    supplements = [path for chosen, path in ((massbank, MASSBANK_FILE), (massspecgym, MASSSPECGYM_FILE)) if chosen]
    supplements += [PUBLIC_REFERENCE_FILES[name] for name in public_references]
    repository = (
        PredictionReferenceRepository(
            app_settings.data_dir, *supplements, supplement_rows=_licensed_rows(app_settings, supplements)
        )
        if supplements
        else CompetitionDataRepository(app_settings.data_dir)
    )
    part_repository = PartRepository(part_folder) if part_folder is not None and part_name is not None else None
    with run_timer.stage("setup/tables"):
        molecules = _first_molecules(repository.read_test_molecules(), first_molecules)

        # section 4).
        precursor_offsets = PrecursorOffsetEstimator(PrecursorOffsetConfig()).offsets(
            [mass_evidence(molecule) for molecule in molecules]
        )
        if part_repository is not None and part_name is not None:
            molecules = _part_molecules(molecules, part_repository.read_molecules(part_name))
            output, times = part_repository.submission_path(part_name), part_repository.times_path(part_name)
        references = repository.read_training_structures()
        external = _with_structure_tables(
            app_settings, _external_structures(app_settings, chosen_profile.databases.external), structure_tables
        )
        if isinstance(repository, PredictionReferenceRepository):
            training_structures = references.iloc[: repository.competition_row_count]
            first = repository.competition_row_count
            for name, count in zip(repository.supplement_names, repository.kept_row_counts, strict=True):
                supplement_spectra = references.iloc[first : first + count]
                supplement_structures = structure_table(supplement_spectra)
                external = pd.concat([external, supplement_structures]).drop_duplicates(STRUCTURE_KEY)
                typer.echo(
                    f"{name}: {len(supplement_spectra)} reference spectra of {len(supplement_structures)} structures"
                )
                first += count
        else:
            training_structures = references
        logger.info("%d test molecules, %d training spectra", len(molecules), len(training_structures))
        library_rows = references.index.to_numpy()
        label_screen = _label_screen(app_settings, chosen_profile, repository, supplements, prediction=True)
        if label_screen is not None and chosen_profile.public_sources is not None:
            library_rows, left_out = label_screen.screened(library_rows)
            _echo_screened(str(chosen_profile.public_sources.label_conflicts), "the library", left_out)
        _echo_pubchem(app_settings, chosen_profile)
    morgan_pool = run_morgan_pool(ctx, app_settings)
    pipeline = _built(
        retrieval_pipeline_builder(app_settings, repository, ConnectivityKeyer(), run_timer, morgan_pool),
        chosen_profile,
        allow_serving_only=True,
    )
    predicted_analogs = None
    if lotus:
        with run_timer.stage("setup/index-lotus"):
            lotus_repository = LotusReferenceRepository(app_settings.data_dir)
            lotus_rows = lotus_repository.structure_rows()
            structures = lotus_rows.drop_duplicates(STRUCTURE_KEY)
            external = pd.concat([external, structures]).drop_duplicates(STRUCTURE_KEY)
            predicted_analogs = PredictedAnalogIndex(
                comparison_index(lotus_repository, chosen_profile, pipeline.config, pipeline.peak_cleaner),
                lotus_rows[STRUCTURE_KEY].to_numpy(),
                lotus_rows[SMILES].to_numpy(),
                discount=LOTUS_ANALOG_DISCOUNT,
            )
        typer.echo(
            f"LOTUS/ISDB: {len(lotus_rows)} predicted spectra of {len(structures)} structures; "
            f"analog weight {LOTUS_ANALOG_DISCOUNT}"
        )
    with run_timer.stage("setup/candidate-database"):
        candidate_database = combined_structures(structure_table(training_structures), external)
    write_part_ranking = (
        partial(part_repository.add_ranking, part_name)
        if part_repository is not None and part_name is not None
        else None
    )
    shared = chosen_profile.shared_pubchem_arm is not None
    capture = None
    if b_provenance is not None:
        checkpoint = (
            part_repository.b_provenance_path(part_name) if part_repository is not None and part_name else None
        )
        capture = BRankCapture(checkpoint)
    result = pipeline.run(
        molecules,
        references,
        library_rows,
        candidate_database,
        predicted_analogs=predicted_analogs,
        catalog_cache=catalog_cache,
        catalog_workers=catalog_workers,
        ranking_listener=write_part_ranking if not shared else None,
        arm_ranking_listener=write_part_ranking if shared else None,
        b_provenance_listener=capture.add if capture is not None else None,
        precursor_offsets=precursor_offsets,
        max_wall_seconds=(max_wall_hours * 3600.0) if max_wall_hours is not None else None,
        wall_started=wall_started,
        keep_pools=False,
    )
    with run_timer.stage("finish/write"):
        # A molecule without a candidate gets a filler, so that it alone doesn't fail the whole submission.
        rankings, filled = with_fillers(result.rankings)
        if filled:
            typer.echo(
                f"{len(filled)} molecules had no candidate and were given the filler {FILLER_SMILES}: {filled[:5]}"
            )
        problems = submission_problems(rankings, [molecule.molecule_id for molecule in molecules])
        for problem in problems:
            typer.echo(f"Problem: {problem}", err=True)
        if problems:
            raise typer.Exit(code=1)
        write_rankings(rankings, output)
        if arm_rankings is not None:
            write_arm_rankings(result.arm_rankings, arm_rankings)
        if b_provenance is not None and capture is not None and part_repository is None:
            b_orders = with_fillers(result.arm_rankings["B"])[0] if "B" in result.arm_rankings else rankings
            captured = write_b_provenance(b_provenance, b_orders, capture.rows)
            typer.echo(f"Wrote {b_provenance}: B source evidence for {captured} of {len(b_orders)} molecules")
    typer.echo(f"Wrote {output}: {len(rankings)} molecules; spectra of unknown adducts: {result.skipped_spectra}")
    typer.echo(rules_report(result))
    note_the_machine(run_timer, morgan_pool)
    run_times = run_timer.times()
    # A part's table has no projection: the parts' joined table projects the run.
    typer.echo(time_table(run_times, projection=part_name is None))
    times_path = times or output.with_suffix(".times.json")
    write_run_times(run_times, times_path)
    typer.echo(f"Wrote {times_path}")


# The options of `predict` its parts are not given: the parent's alone, or set for each part.
PARENT_ONLY_OPTIONS = frozenset(
    {"output", "times", "parts", "part_folder", "part_name", "arm_rankings", "b_provenance"}
)


def _first_molecules(molecules: Sequence[Molecule], first: int | None) -> list[Molecule]:
    """The molecules among the first `first` by sorted id, in the test's order; all of them for None."""
    if first is None:
        return list(molecules)
    kept = set(sorted(molecule.molecule_id for molecule in molecules)[:first])
    return [molecule for molecule in molecules if molecule.molecule_id in kept]


def _part_molecules(molecules: Sequence[Molecule], molecule_ids: Sequence[str]) -> list[Molecule]:
    """The molecules a part ranks, in the order it was given them."""
    by_id = {molecule.molecule_id: molecule for molecule in molecules}
    missing = [molecule_id for molecule_id in molecule_ids if molecule_id not in by_id]
    if missing:
        raise typer.BadParameter(f"{len(missing)} molecules of the part are not in the test, e.g. {missing[:3]}")
    return [by_id[molecule_id] for molecule_id in molecule_ids]


def part_arguments(ctx: typer.Context, dropped: Collection[str] = PARENT_ONLY_OPTIONS) -> list[str]:
    """The command line of this command's options that were given (not left at their defaults), but `dropped`:
    what each part of `predict --parts` is run with, so that it runs the parent's method.

    Example: `predict --profile b --massbank --parts 2 --output s.csv` gives `--profile b --massbank`."""
    arguments: list[str] = []
    for parameter in ctx.command.params:
        name = parameter.name
        source = ctx.get_parameter_source(name) if name else None
        if name is None or name in dropped or source is None or source.name in ("DEFAULT", "DEFAULT_MAP"):
            continue
        value = ctx.params[name]
        if getattr(parameter, "is_flag", False) and isinstance(value, bool):
            secondary = getattr(parameter, "secondary_opts", [])
            if value:
                arguments.append(parameter.opts[0])
            elif secondary:
                arguments.append(secondary[0])
            continue
        if value is None:
            continue
        arguments += [parameter.opts[0], str(value.value if isinstance(value, Enum) else value)]
    return arguments


def settings_environment(app_settings: AppSettings) -> dict[str, str]:
    """`app_settings` as the environment a child process builds the same settings from: `CASMI_DATA_DIR`, ..."""
    return {f"{ENV_PREFIX}{name.upper()}": str(value) for name, value in app_settings.model_dump().items()}


def visible_gpus() -> tuple[str, ...]:
    """The GPUs this process may hand to its parts, as values of `CUDA_VISIBLE_DEVICES`: its own list when one is
    set, else every card torch counts (without making a CUDA context)."""
    visible = os.environ.get(GPU_VARIABLE)
    if visible is not None:
        return tuple(device.strip() for device in visible.split(",") if device.strip())
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return tuple(str(device) for device in range(count))


def _command_with_wall_hours(command: Sequence[str], max_wall_hours: float) -> list[str]:
    """Return `command` with `--max-wall-hours` set to `max_wall_hours` (avoiding a fresh full clock on retry)."""
    out: list[str] = []
    skip_next = False
    for token in command:
        if skip_next:
            skip_next = False
            continue
        if token == "--max-wall-hours":
            skip_next = True
            continue
        if token.startswith("--max-wall-hours="):
            continue
        out.append(token)
    out.extend(["--max-wall-hours", f"{max_wall_hours:.4f}"])
    return out


def _predict_in_parts(
    ctx: typer.Context,
    app_settings: AppSettings,
    output: Path,
    times: Path | None,
    parts: int,
    first_molecules: int | None,
    started: float,
    arm_rankings: Path | None = None,
    b_provenance: Path | None = None,
    *,
    max_wall_hours: float | None = None,
) -> None:
    """`predict --parts N`: the parts run as processes of their own, then their rankings are joined, checked and
    written in the test's order, with one table of the run's wall seconds."""
    molecules = _first_molecules(
        CompetitionDataRepository(app_settings.data_dir).read_test_molecules(), first_molecules
    )
    molecule_ids = [molecule.molecule_id for molecule in molecules]
    part_folder = output.with_suffix(".parts")
    command = [
        sys.executable,
        "-m",
        "cli.retrieve",
        "predict",
        *part_arguments(ctx),
        *(("--b-provenance", str(b_provenance)) if b_provenance is not None else ()),
        "--part-folder",
        str(part_folder),
    ]
    part_env = {**os.environ, **settings_environment(app_settings)}
    launcher = SubprocessPartLauncher(command, part_env, typer.echo)
    machine = PartMachine(
        cores=tuple(sorted(os.sched_getaffinity(0))),
        devices=visible_gpus(),
        morgan_workers=app_settings.morgan_workers,
    )
    typer.echo(
        f"{len(molecule_ids)} molecules in {min(parts, len(molecule_ids))} parts; cores "
        f"{len(machine.cores)}; GPUs {', '.join(machine.devices) or 'none'}; part files in {part_folder}"
    )
    memory_watch = MachineMemoryWatch()
    memory_watch.start()
    memory_at_start = memory_watch.peak_gb
    part_repository = PartRepository(part_folder)
    parted_run = PartedPrediction(launcher, part_repository).run(
        molecule_ids,
        parts,
        machine,
        max_wall_seconds=(max_wall_hours * 3600.0) if max_wall_hours is not None else None,
        retry_launcher=(
            lambda remaining_seconds: SubprocessPartLauncher(
                _command_with_wall_hours(command, remaining_seconds / 3600.0), part_env, typer.echo
            )
        )
        if max_wall_hours is not None
        else None,
    )
    machine_peak = memory_watch.stop()
    if not parted_run.rankings:
        typer.echo(
            f"Problem: no part ranked a molecule ({_failures(parted_run)}); nothing was written.",
            err=True,
        )
        raise typer.Exit(code=1)
    rankings, filled = with_fillers(
        {molecule_id: parted_run.rankings.get(molecule_id, []) for molecule_id in molecule_ids}
    )
    unranked = set(parted_run.unranked)
    without_candidate = [molecule_id for molecule_id in filled if molecule_id not in unranked]
    if without_candidate:
        typer.echo(
            f"{len(without_candidate)} molecules had no candidate and were given the filler {FILLER_SMILES}: "
            f"{without_candidate[:5]}"
        )
    if parted_run.failed_parts:
        typer.echo(f"Problem: parts failed: {_failures(parted_run)}.", err=True)
    if unranked:
        typer.echo(
            f"Problem: {len(unranked)} molecules were ranked by no part and were given the filler {FILLER_SMILES}: "
            f"{list(parted_run.unranked)[:5]}",
            err=True,
        )
    problems = submission_problems(rankings, molecule_ids)
    for problem in problems:
        typer.echo(f"Problem: {problem}", err=True)
    if problems:
        raise typer.Exit(code=1)
    write_rankings(rankings, output)
    if arm_rankings is not None:
        write_arm_rankings(parted_run.arm_rankings, arm_rankings)
    if b_provenance is not None:
        paths = (
            part_repository.b_provenance_path(outcome.plan.name)
            for outcomes in parted_run.rounds
            for outcome in outcomes
        )
        b_orders = with_fillers(parted_run.arm_rankings["B"])[0] if "B" in parted_run.arm_rankings else rankings
        captured = write_b_provenance(b_provenance, b_orders, read_b_provenance(paths))
        typer.echo(f"Wrote {b_provenance}: B source evidence for {captured} of {len(b_orders)} molecules")
    typer.echo(
        f"Wrote {output}: {len(rankings)} molecules from {len(parted_run.rounds[0])} parts; ranked by no part: "
        f"{len(unranked)}"
    )
    notes: dict[str, str | int | float] = {"cores": len(machine.cores), "GPUs given out": len(machine.devices)}
    if machine_peak is not None and memory_at_start is not None:
        # The whole machine's: on Kaggle the run alone, on a shared machine everyone's.
        notes["machine's memory used at the start GB"] = memory_at_start
        notes["machine's memory used at most GB"] = machine_peak
    run_times = joined_run_times(
        [[outcome.times for outcome in outcomes if outcome.times is not None] for outcomes in parted_run.rounds],
        time.perf_counter() - started,
        notes,
    )
    typer.echo(time_table(run_times))
    times_path = times or output.with_suffix(".times.json")
    write_run_times(run_times, times_path)
    typer.echo(f"Wrote {times_path}")


def _failures(parted_run: PartedRun) -> str:
    failed = parted_run.failed_parts
    if not failed:
        return "none failed"
    return ", ".join(
        f"part {outcome.plan.label} exit code {outcome.exit_code}, {outcome.ranked} of "
        f"{len(outcome.plan.molecule_ids)} ranked"
        for outcome in failed
    )


def _refuse_references_of_held_structures(profile: PipelineProfile) -> None:
    stage = profile.reference_hit_stage
    if stage is not None and not stage.leave_out_held:
        raise typer.BadParameter(
            f"the profile's stage {stage.kind} reads every scan of {', '.join(stage.references)}, the validation and "
            "tuning structures' own among them: score a profile whose stage leaves them out (leave_out_held)"
        )


def _refuse_networks_trained_on_everything(
    app_settings: AppSettings,
    profile: PipelineProfile,
    selector_seen: bool = False,
    split_names: Sequence[str] = (),
) -> None:
    organizer_new_only = reads_only_the_cell(split_names)
    if profile.shared_pubchem_fingerprint:
        raise typer.BadParameter(
            "The fingerprint swap profile is for prediction. Use the audited fingerprint benchmark for scoring."
        )
    if profile.round_trip is not None and profile.round_trip.rich_admission is not None:
        raise typer.BadParameter(
            "The rich RTE admission release includes labeled organizer queries in its fit and is for prediction only."
        )
    if profile.table_ranker is not None:
        try:
            TableRankerRepository(app_settings.data_dir).load(
                profile.table_ranker.name, local_scoring=not organizer_new_only
            )
        except (FileNotFoundError, ValueError) as error:
            raise typer.BadParameter(str(error)) from error
    if organizer_new_only:
        typer.echo(
            "Every split is the cell o-new: a network, selector or table ranker trained on everything (the training "
            "file) never saw its molecules, and may be read (spec 0011)"
        )
        return
    if profile.towers is not None:
        repository = TwoTowerRepository(app_settings.data_dir)
        seen = [name for name in profile.towers.networks if repository.trained_on_everything(name)]
        if seen:
            raise typer.BadParameter(
                f"the towers {', '.join(seen)} were trained on every validation structure (towers train "
                "--everything): score them on Kaggle only"
            )
    decoders = StructureDecoderRepository(app_settings.data_dir)
    named = [name for block in (profile.judge, profile.written) if block is not None for name in block.networks]
    if (
        profile.regioisomers is not None
        and profile.regioisomers.score_decoder
        and profile.regioisomers.decoder_network is not None
    ):
        named.append(profile.regioisomers.decoder_network)
    pe_guard = profile.effective_pubchem_edit_augmenter_guard
    if pe_guard is not None and pe_guard.score_decoder and pe_guard.decoder_network is not None:
        named.append(pe_guard.decoder_network)
    if profile.dual_arm_arbitrator is not None and profile.dual_arm_arbitrator.extra_judge_networks:
        named.extend(profile.dual_arm_arbitrator.extra_judge_network_names)
    seen = sorted({name for name in named if decoders.trained_on_everything(name)})
    if seen:
        raise typer.BadParameter(
            f"the structure decoder {', '.join(seen)} was trained on every validation structure (decoder train "
            "--everything): score it on Kaggle only"
        )
    banks = AnalogBankRepository(app_settings.data_dir)
    bank_names = sorted(
        {bank for name in named if decoders.exists(name) and (bank := decoders.analog_bank(name)) is not None}
    )
    seen_banks = [bank for bank in bank_names if banks.trained_on_everything(bank)]
    if seen_banks:
        raise typer.BadParameter(
            f"the analog bank {', '.join(seen_banks)} holds every validation structure: score it on Kaggle only"
        )
    evidence_models = ReferenceEvidenceRepository(app_settings.data_dir)
    if profile.reference_evidence is not None and evidence_models.fitted_on_everything(
        profile.reference_evidence.model
    ):
        raise typer.BadParameter(
            f"the reference evidence {profile.reference_evidence.model} was fitted on every molecule, the 250 among "
            "them (reference-evidence fit --everything): score it on Kaggle only"
        )
    # The written group's combined keeper (arm WK) names its three networks; a profile's blocks read the same ones.
    combined = profile.written.generator.combined_keep if profile.written is not None else None
    fingerprints = FingerprintModelRepository(app_settings.data_dir)
    named = [block.network for block in (profile.fingerprint, profile.catalog_fingerprint) if block is not None]
    if profile.fingerprint_separation is not None:
        named.extend(profile.fingerprint_separation.member_networks)
    named += [combined.fingerprint] if combined else []
    if profile.pubchem_edit_augmenter is not None and profile.pubchem_edit_augmenter.generator.network is not None:
        named.append(profile.pubchem_edit_augmenter.generator.network)
    seen = sorted({name for name in named if fingerprints.trained_on_everything(name)})
    if seen:
        raise typer.BadParameter(
            f"the fingerprint network {', '.join(seen)} was trained on every validation structure (fingerprint train "
            "--everything): score it on Kaggle only"
        )
    encoders = RoundTripEncoderRepository(app_settings.data_dir)
    keeper = profile.written.generator.encoder_keep if profile.written is not None else None
    named = [
        *(profile.round_trip.networks if profile.round_trip is not None else ()),
        *([keeper.network] if keeper else []),
        *([combined.encoder] if combined else []),
        *(
            [profile.regioisomers.precut_network]
            if profile.regioisomers is not None and profile.regioisomers.precut_network is not None
            else []
        ),
        *([pe_guard.precut_network] if pe_guard is not None and pe_guard.precut_network is not None else []),
    ]
    for name in dict.fromkeys(named):
        if encoders.exists(name) and encoders.trained_on_everything(name):
            raise typer.BadParameter(
                f"the round-trip encoder {name} was trained on every validation structure: score it on Kaggle only"
            )
    mass_formulas = profile.written.generator.mass_formulas if profile.written is not None else None
    counts = FormulaCountRepository(app_settings.data_dir)
    if (
        mass_formulas is not None
        and counts.exists(mass_formulas.counts)
        and counts.counted_on_everything(mass_formulas.counts)
    ):
        raise typer.BadParameter(
            f"the formula counts {mass_formulas.counts} count every validation and tuning structure (decoder corpus "
            "--everything): score them on Kaggle only"
        )
    learned_formulas = profile.written.generator.learned_formulas if profile.written is not None else None
    if learned_formulas is not None:
        if counts.exists(learned_formulas.counts) and counts.counted_on_everything(learned_formulas.counts):
            raise typer.BadParameter(
                f"the formula counts {learned_formulas.counts} count every validation and tuning structure: score "
                "them on Kaggle only"
            )
        rankers = FormulaRankerRepository(app_settings.data_dir)
        if rankers.exists(learned_formulas.ranker):
            try:
                rankers.load(learned_formulas.ranker, local_scoring=True)
            except ValueError as refusal:
                raise typer.BadParameter(str(refusal)) from refusal
    judge = profile.fragment_judge
    generators = list(judge.member_networks) if judge is not None else []
    if judge is not None:
        generators.extend(judge.fallback_member_networks)
    generators += [combined.judge] if combined else []
    if profile.regioisomers is not None and profile.regioisomers.forward_network is not None:
        generators.append(profile.regioisomers.forward_network)
    if pe_guard is not None and pe_guard.forward_network is not None:
        generators.append(pe_guard.forward_network)
    if profile.catalog_analog_bridge is not None and profile.catalog_analog_bridge.graph_network is not None:
        generators.append(profile.catalog_analog_bridge.graph_network)
    for name in dict.fromkeys(generators):
        if FragmentGeneratorRepository(app_settings.data_dir).trained_on_everything(name):
            raise typer.BadParameter(
                f"the fragment generator {name} was trained on every validation structure (forward train "
                "--everything): score it on Kaggle only"
            )
    if judge is not None and judge.records:
        try:
            SyntheticRecordRepository(app_settings.data_dir).store(judge.records, local_scoring=True)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
    chooser = profile.chooser_records
    if chooser is not None:
        for name in chooser.member_networks:
            if FragmentGeneratorRepository(app_settings.data_dir).trained_on_everything(name):
                raise typer.BadParameter(
                    f"the fragment generator {name} of the choosers' records was trained on every validation "
                    "structure (forward train --everything): score it on Kaggle only"
                )
    if chooser is not None and chooser.records:
        try:
            SyntheticRecordRepository(app_settings.data_dir).store(chooser.records, local_scoring=True)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
    if profile.selector is not None:
        # lets a parity check of the selector in a run through: its ranks are compared, never quoted as a score.
        try:
            PoolSelectorRepository(app_settings.data_dir).load(
                profile.selector.name, local_scoring=not selector_seen
            )
        except (FileNotFoundError, ValueError) as error:
            raise typer.BadParameter(str(error)) from error
    if profile.pubchem_chooser_model is not None:
        chooser_path = app_settings.data_dir / PUBCHEM_CHOOSER_DIRECTORY / f"{profile.pubchem_chooser_model}.json"
        if chooser_path.is_file() and pubchem_chooser_trained_on_everything(chooser_path):
            raise typer.BadParameter(
                f"the PubChem chooser {profile.pubchem_chooser_model} was trained on every validation fold: "
                "score it on Kaggle only"
            )
    if profile.edit_parent_ranker_model is not None:
        ep_path = app_settings.data_dir / EDIT_PARENT_RANKERS_DIRECTORY / f"{profile.edit_parent_ranker_model}.json"
        if ep_path.is_file() and edit_parent_ranker_trained_on_everything(ep_path):
            raise typer.BadParameter(
                f"the edit-parent ranker {profile.edit_parent_ranker_model} was trained on every validation fold: "
                "score it on Kaggle only"
            )


def _check_spectral_calibration_holdout(data_dir, name, splits, roster, keyer, source_order=None):
    from src.common.content_hash import file_sha256
    from src.pipeline.spectral_order import CALIBRATION_DIRECTORY

    folder = data_dir / "validation/fragment-studies" / name
    if not (folder / "manifest.json").is_file():
        raise typer.BadParameter(f"Local validation of {name} needs its fit exposure receipt in {folder}")
    manifest = json.loads((folder / "manifest.json").read_text())
    for path in [folder / "fit-keys.json", data_dir / CALIBRATION_DIRECTORY / name / "calibration.json"]:
        if file_sha256(path) != manifest[path.name]:
            raise typer.BadParameter(f"Calibration validation receipt differs for {path.name}")
    seen = set(json.loads((folder / "fit-keys.json").read_text()))
    if source_order:
        from cli.b_s64_source_panel import source_fit_inventory

        _, source_seen = source_fit_inventory(data_dir / "validation/b-direct-fixed25-v1/fit")
        seen.update(source_seen)
    for cell in splits:
        if any(
            keyer.key(smiles) in seen for mid, smiles in cell.solution.items() if roster is None or mid in roster
        ):
            raise typer.BadParameter(
                f"The spectral calibration fit included structures of {cell.name}. Use its grouped folds."
            )


def _check_natural_fragnet_holdout(data_dir, version, splits, roster, keyer, structures):
    """Refuse fitted query or candidate identities under their measured and canonical keys."""
    from src.public_stack.natural_fragnet import BASE_FILES, NATURAL_DIR, NATURAL_FIT_DIR, load_fitted_release

    folder = data_dir / NATURAL_FIT_DIR
    try:
        receipt_path = folder / f"{version}.json"
        receipt = json.loads(receipt_path.read_text())
        if version != "natural-v1":
            release = load_fitted_release(data_dir, version)
            if file_sha256(receipt_path) != release.fit_receipt_sha256:
                raise ValueError(f"Fit receipt checksum differs for {receipt_path}")
            count = receipt["fitted_key_inventory"]
        else:
            for name in BASE_FILES:
                if file_sha256(data_dir / NATURAL_DIR / name) != receipt["files"][name]:
                    raise ValueError(f"Base release checksum differs for {name}")
            count = receipt["gallery_keys"]
        inventory = folder / f"{version}-fit-keys.json"
        if file_sha256(inventory) != receipt["fit_keys"]:
            raise ValueError(f"Fit key inventory checksum differs for {inventory}")
        keys = json.loads(inventory.read_text())
        if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys) or len(set(keys)) != count:
            raise ValueError(f"Invalid fit key inventory {inventory}")
        seen = frozenset(keys)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise typer.BadParameter(
            f"Local validation of {version} needs its verified fit receipt: {error}"
        ) from error
    for cell in splits:
        shared = []
        for mid, smiles in cell.solution.items():
            if roster is not None and mid not in roster:
                continue
            rows = structures.loc[list(cell.molecule_rows[mid]), [STRUCTURE_KEY, SMILES]]
            aliases = set(rows[STRUCTURE_KEY]) | {cell.true_structure_keys.get(mid)}
            aliases.update(keyer.key(value) for value in {smiles, *rows[SMILES]} if isinstance(value, str))
            if not aliases.isdisjoint(seen):
                shared.append(mid)
        if shared:
            raise typer.BadParameter(f"{version} was fitted on {len(shared)} query structures of {cell.name}.")


def _refuse_table_ranker_fitted_structures(
    app_settings: AppSettings,
    profile: PipelineProfile,
    splits: Sequence[ValidationSplit],
    connectivity_keyer: ConnectivityKeyer,
) -> None:
    if profile.table_ranker is None:
        return
    name = profile.table_ranker.name
    fitted = TableRankerRepository(app_settings.data_dir).load(name)
    seen = frozenset(fitted.fitted_structures)
    for split in splits:
        keys = {
            molecule: connectivity_keyer.key(smiles) or split.true_structure_keys.get(molecule, molecule)
            for molecule, smiles in split.solution.items()
        }
        shared = sorted(molecule for molecule, key in keys.items() if key in seen)
        if not shared:
            continue
        if split.name in SELECTOR_SPLITS or split.name in NO_DB_SELECTOR_WORLDS:
            typer.echo(
                f"Warning: the table ranker {name} was fitted on the true structures of {len(shared)} of the "
                f"{len(keys)} molecules of {split.name}: read only its part held out of the fit (selector pools RUN "
                "--held-out 250), never the split's own row"
            )
            continue
        raise typer.BadParameter(
            f"the table ranker {name} (exposure {fitted.exposure.value}) was fitted on the true structures of "
            f"{len(shared)} of the {len(keys)} molecules of {split.name} ({', '.join(shared[:3])}): read it out of "
            "fold with table-ranker validate"
        )


@app.command()
def validate(
    ctx: typer.Context,
    splits: Annotated[
        str,
        typer.Option(
            help="The splits to score, separated by commas: p1-typical (P1 with as many reference spectra as an ordinary structure has), p2 and p3 (the three give the dev score); p1 (every reference spectrum), p2-oracle (P2 with the true structure in every pool), p1-3-refs (P1 with 3 reference spectra for each validation structure; any number), p2-pubchem (P3 with the true structure left in PubChem); and the tuning exam's t1, t2-public, t2-timstof, t3-public and t3-timstof, on structures no network trained on: choose a model or a setting there, never on the others; beside them t2-public-pubchem and t2-timstof-pubchem. test-like is the four splits of the test-like score: t1, t2-coconut, t2-far-pubchem and t3-far. o-new is the organizer's spectra of structures the training file lacks, read as on Kaggle; o-new-held and o-new-fit its two parts. Build it first: python -m cli.dataset_audit o-new-build."
        ),
    ] = DEFAULT_SPLITS,
    weights: Annotated[
        str, typer.Option(help="The dev score's weights of P1, P2 and P3, summing to 1.")
    ] = DEFAULT_WEIGHTS,
    source: Annotated[str, typer.Option(help="The source held out as validation molecules.")] = (
        DEFAULT_HELD_OUT_SOURCE
    ),
    profile: ProfileOption = None,
    hash_files: HashFilesOption = False,
    massspecgym: MassSpecGymOption = False,
    public_references: PublicReferencesOption = None,
    structure_tables: StructureTablesOption = None,
    drop_isotope_copies: DropIsotopeCopiesOption = False,
    isotope_copy_bound: IsotopeCopyBoundOption = False,
    precursor_margin_below: PrecursorMarginBelowOption = None,
    order: OrderOption = PoolOrder.CONFIDENT_LIBRARY.value,
    analog_form: AnalogFormOption = AnalogEvidenceForm.WEIGHTED.value,
    library_confidence: LibraryConfidenceOption = DEFAULT_LIBRARY_CONFIDENCE,
    related_adducts: RelatedAdductsOption = None,
    fingerprint_model: FingerprintModelOption = None,
    spectrum_encoder: SpectrumEncoderOption = None,
    encoder_weight: EncoderWeightOption = DEFAULT_ENCODER_WEIGHT,
    encoder_same_adduct: EncoderSameAdductOption = False,
    analog_hits: AnalogHitsOption = None,
    analogs: AnalogsOption = DEFAULT_ANALOGS,
    rescore_analogs: RescoreAnalogsOption = None,
    rescored_hits: RescoredHitsOption = DEFAULT_RESCORED_HITS,
    two_towers: TwoTowersOption = None,
    tower_weight: TowerWeightOption = DEFAULT_TOWER_WEIGHT,
    generate_edits: GenerateEditsOption = False,
    generated_penalty: GeneratedPenaltyOption = DEFAULT_GENERATED_PENALTY,
    edit_parents: EditParentsOption = DEFAULT_EDIT_PARENTS,
    structure_decoder: StructureDecoderOption = None,
    decoder_weight: DecoderWeightOption = DEFAULT_DECODER_SHARE.weight,
    decoder_temperature: DecoderTemperatureOption = DEFAULT_DECODER_SHARE.temperature,
    decoder_formula_share: DecoderFormulaShareOption = DEFAULT_DECODER_SHARE.formula_share,
    pubchem: PubchemOption = False,
    pubchem_penalty: PubchemPenaltyOption = DEFAULT_PUBCHEM_PENALTY,
    pubchem_pooled: PubchemPooledOption = DEFAULT_PUBCHEM_POOLED,
    written_structures: WrittenStructuresOption = None,
    written_penalty: WrittenPenaltyOption = DEFAULT_WRITTEN_PENALTY,
    written_formulas: WrittenFormulasOption = DEFAULT_WRITTEN_FORMULAS,
    written_beam: WrittenBeamOption = DEFAULT_WRITTEN_BEAM,
    written_kept: WrittenKeptOption = DEFAULT_WRITTEN_KEPT,
    written_formula_rules: WrittenFormulaRulesOption = False,
    written_tower_formulas: WrittenTowerFormulasOption = DEFAULT_WRITTEN_TOWER_FORMULAS,
    written_formula_pubchem: WrittenFormulaPubchemOption = False,
    decoder_float32: DecoderFloat32Option = False,
    submitted_groups: SubmittedGroupsOption = None,
    external: ExternalOption = True,
    exam_molecules: Annotated[
        int, typer.Option(min=1, help="With a tuning exam split (t1, t2-public, ...): its molecules, at most.")
    ] = TuningExamConfig().molecules,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            help="Where to write each split's rankings and true structures (default: <data dir>/validation)."
        ),
    ] = None,
    record: Annotated[
        str | None,
        typer.Option(help="Record the scores in the local metrics under this run id, for example B1."),
    ] = None,
    method: Annotated[str | None, typer.Option(help="With --record: what was run, in a few words.")] = None,
    verdict: Annotated[
        str, typer.Option(help="With --record: reference, worked, no gain, worse, inconclusive or pending.")
    ] = StudyVerdict.PENDING.value,
    comment: Annotated[str, typer.Option(help="With --record: why the verdict.")] = "",
    trace: Annotated[
        bool,
        typer.Option(
            help="With --record: keep each split's pools, its true structures scored beside them and the trace of every stage of the pools' making, for `pool-funnel show`. Ranks as a run without it."
        ),
    ] = False,
    molecule_roster: Annotated[
        Path | None,
        typer.Option(
            help="JSON list of query IDs to rank after full split setup. "
            "An unrecorded roster defaults to validation/rosters/<roster hash>/."
        ),
    ] = None,
    dev_only: Annotated[
        bool,
        typer.Option(
            "--dev-only",
            help=(
                "Rank and trace only b-panel-v1 development folds (folds 0-2 by connectivity key, "
                "PANEL_SALT=20261206) after full split setup: ~40% GPU savings and physical confirmation seal "
                "(folds 3-4 are never run)."
            ),
        ),
    ] = False,
    keep_proposals: Annotated[
        int,
        typer.Option(min=0, help="With --trace: keep the first N rows of each ordered stage (the wider lists)."),
    ] = 0,
    selector_seen: Annotated[
        bool,
        typer.Option(
            help="Run a profile whose pool selector was fitted to these molecules: a parity check of the selector in a run, not a score. The recorded rows' verdict is `reference` and their comment says so."
        ),
    ] = False,
) -> None:
    """Score retrieval by the spectral library and analog search on SOURCE's molecules, in each of SPLITS."""
    if profile is None and order == PoolOrder.RANKER.value:
        raise typer.BadParameter("a ranker is scored out of fold: use `ranker validate`")
    app_settings: AppSettings = ctx.obj
    validation_dir = output_dir or app_settings.data_dir / "validation"
    if trace and not record:
        raise typer.BadParameter("--trace needs --record: a traced run is kept under its run id")
    if keep_proposals and not trace:
        raise typer.BadParameter("--keep-proposals needs --trace")
    if record:
        if Path(record).name != record or record in (".", ".."):
            raise typer.BadParameter("--record must be a run id without path components")
        saved = validation_dir / "runs" / record
        if (saved / "transfer-manifest.json").exists():
            raise typer.BadParameter(f"{saved} already exists; use a fresh run id to preserve its artifacts")
    chosen_profile, stored_profile = _chosen_profile(ctx)
    if chosen_profile.b_crossover_sha256 is not None:
        raise typer.BadParameter(
            "use the crossover's held B packet for validation; this profile runs the Everything serving weights"
        )
    if chosen_profile.glmr_isomer_bundle_sha256:
        raise typer.BadParameter(
            "use cli.glmr_isomer_panel score on the fixed B finalists to validate this final vote"
        )
    if chosen_profile.fragment_vote is not None:
        raise typer.BadParameter("use cli.fg_vote with the twins to read this vote; this profile runs the refits")
    requested_splits = split_names(splits)
    if dev_only and (molecule_roster is not None):
        raise typer.BadParameter("--dev-only cannot be combined with --molecule-roster")
    rank_molecules: frozenset[str] | dict[str, frozenset[str]] | None = None
    if molecule_roster is not None:
        if len(requested_splits) != 1:
            raise typer.BadParameter("--molecule-roster requires one validation split")
        try:
            roster = json.loads(molecule_roster.read_text())
        except (OSError, ValueError) as error:
            raise typer.BadParameter(f"bad validation roster: {error}") from error
        if not isinstance(roster, list) or not roster or any(not isinstance(mid, str) for mid in roster):
            raise typer.BadParameter("--molecule-roster must contain a nonempty JSON list of query IDs")
        rank_molecules = frozenset(roster)
        if len(rank_molecules) != len(roster):
            raise typer.BadParameter("--molecule-roster contains repeated query IDs")
        if record:
            prior_solution = validation_dir / "runs" / record / requested_splits[0] / "solution.csv"
            if prior_solution.is_file() and read_rankings(prior_solution).keys() != rank_molecules:
                raise typer.BadParameter(f"{prior_solution} contains another query roster; use a different run id")
        if output_dir is None and not record:
            validation_dir = validation_dir / "rosters" / content_fingerprint(sorted(rank_molecules))
    _refuse_networks_trained_on_everything(app_settings, chosen_profile, selector_seen, requested_splits)
    correction = None
    if chosen_profile.selector_rank_correction:
        try:
            correction = SelectorRankCorrectionRepository(app_settings.data_dir).load(
                chosen_profile.selector_rank_correction
            )
        except (FileNotFoundError, ValueError) as error:
            raise typer.BadParameter(str(error)) from error
    refuse_networks_trained_with_the_cell(app_settings.data_dir, chosen_profile, requested_splits)
    _refuse_references_of_held_structures(chosen_profile)
    if chosen_profile.order == PoolOrder.RANKER:
        raise typer.BadParameter("a ranker is scored out of fold: use `ranker validate`")
    if selector_seen:
        verdict = StudyVerdict.REFERENCE.value
        comment = (
            "A parity check of the pool selector in a run, not a score: the selector saw these molecules. "
            + comment
        )
    try:
        protocol_weights = parse_weights(weights)
        study_verdict = StudyVerdict(verdict)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    _echo_runtime_versions()
    run_timer = run_timer_for(default_device())
    if rank_molecules is not None:
        run_timer.note("cores", len(os.sched_getaffinity(0)))
        run_timer.note("torch CPU threads", torch.get_num_threads())
        run_timer.note("Morgan workers", app_settings.morgan_workers)
        run_timer.note("device", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")
    hash_source = HashSource.STORED_OR_COMPUTED if hash_files else HashSource.STORED
    public_references, structure_tables = _public_names(chosen_profile, public_references, structure_tables)
    with run_timer.stage("setup/identity"):
        files, fingerprint = _profile_identity(
            app_settings,
            chosen_profile,
            stored_profile,
            hash_source,
            massspecgym=massspecgym,
            extra_files=_public_files(public_references, structure_tables),
        )
    if record and fingerprint is None:
        raise typer.BadParameter(f"a recorded run needs its fingerprint: {_without_hash(files)}")

    repository = CompetitionDataRepository(app_settings.data_dir)
    training_structures = repository.read_training_structures()
    external_structures = _with_structure_tables(
        app_settings, _external_structures(app_settings, chosen_profile.databases.external), structure_tables
    )
    _echo_pubchem(app_settings, chosen_profile)
    connectivity_keyer = ConnectivityKeyer()
    names, chosen_splits, protocol_splits = validation_splits(
        repository, training_structures, external_structures, connectivity_keyer, splits, source, exam_molecules
    )
    if dev_only:
        rank_molecules = {}
        for split in chosen_splits:
            dev_ids = frozenset(
                mid
                for mid, smiles in split.solution.items()
                if panel_fold(connectivity_keyer.key(smiles) or split.true_structure_keys.get(mid, mid))
                in DEVELOPMENT_FOLDS
            )
            if not dev_ids:
                raise typer.BadParameter(f"--dev-only left 0 development-fold molecules in split {split.name}")
            rank_molecules[split.name] = dev_ids
            typer.echo(
                f"  --dev-only {split.name}: {len(dev_ids)} of {len(split.solution)} molecules "
                f"(b-panel-v1 folds 0-2; folds 3-4 sealed)"
            )
    if chosen_profile.spectral_order:
        _check_spectral_calibration_holdout(
            app_settings.data_dir,
            chosen_profile.spectral_order,
            chosen_splits,
            rank_molecules if isinstance(rank_molecules, frozenset) else None,
            connectivity_keyer,
            chosen_profile.spectral_source_order,
        )
    _refuse_table_ranker_fitted_structures(app_settings, chosen_profile, chosen_splits, connectivity_keyer)
    if correction is not None:
        seen = set(correction.training_keys)
        for cell in chosen_splits:
            if isinstance(rank_molecules, Mapping):
                active_ids = rank_molecules.get(cell.name, cell.solution.keys())
            elif rank_molecules is not None:
                active_ids = rank_molecules
            else:
                active_ids = cell.solution.keys()
            if any(
                connectivity_keyer.key(cell.solution[mid]) in seen for mid in active_ids if mid in cell.solution
            ):
                raise typer.BadParameter(
                    f"The rank correction was fitted on structures of {cell.name}. Use its grouped folds."
                )

    reference_files = ([MASSSPECGYM_FILE] if massspecgym else []) + [
        PUBLIC_REFERENCE_FILES[name] for name in public_references
    ]
    repository, references, chosen_splits = validation_references(
        app_settings,
        chosen_profile,
        connectivity_keyer,
        repository,
        training_structures,
        chosen_splits,
        protocol_splits[NoveltyProtocol.P2],
        reference_files,
    )
    if chosen_profile.pubchem_ion_vector is not None:
        from cli.b_pubchem_ion_holdout import check_head_holdout

        check_head_holdout(
            app_settings.data_dir,
            chosen_splits,
            rank_molecules if isinstance(rank_molecules, frozenset) else None,
            connectivity_keyer,
        )

    if isinstance(rank_molecules, frozenset) and not rank_molecules <= chosen_splits[0].molecule_rows.keys():
        raise typer.BadParameter("the validation roster contains IDs absent from the complete split")
    if chosen_profile.natural_fragnet:
        _check_natural_fragnet_holdout(
            app_settings.data_dir,
            chosen_profile.natural_fragnet,
            chosen_splits,
            rank_molecules if isinstance(rank_molecules, frozenset) else None,
            connectivity_keyer,
            references,
        )
    typer.echo(f"Validation source: {source}; splits: {', '.join(names)}")
    typer.echo(
        f"Pool order: {chosen_profile.order.value}; analog evidence: {chosen_profile.analogs.generator.form.value}"
    )

    pipeline = _built(
        retrieval_pipeline_builder(
            app_settings, repository, connectivity_keyer, run_timer, run_morgan_pool(ctx, app_settings)
        ),
        chosen_profile,
    )
    split_tracer = (
        _split_tracer(
            app_settings,
            validation_dir,
            connectivity_keyer,
            pipeline,
            references,
            external_structures,
            chosen_profile,
            record,
            keep_proposals,
            fingerprint,
        )
        if trace and record
        else None
    )
    run_validation(
        app_settings,
        repository,
        pipeline,
        RankingScorer(connectivity_keyer),
        references,
        chosen_splits,
        protocol_weights,
        validation_dir,
        chosen_profile.library.generator.mass_tolerance_ppm,
        StudyRecord(
            run_id=record,
            spec=RETRIEVAL_SPEC,
            method=(
                method
                or described_method(chosen_profile, external_structures is not None)
                + (", with MassSpecGym's reference spectra (spec 0021, section 9)" if massspecgym else "")
            )
            + (", development folds 0-2 only (b-panel-v1, --dev-only)" if dev_only else ""),
            verdict=study_verdict,
            comment=comment,
            profile=chosen_profile.name,
            settings_fingerprint=chosen_profile.settings_fingerprint,
            run_fingerprint=fingerprint,
        )
        if record
        else None,
        split_tracer,
        run_timer,
        rank_molecules,
    )


def _split_tracer(
    app_settings: AppSettings,
    validation_dir: Path,
    connectivity_keyer: ConnectivityKeyer,
    pipeline: RetrievalPipeline,
    reference_structures: pd.DataFrame,
    external_structures: pd.DataFrame | None,
    profile: PipelineProfile,
    run_id: str,
    keep_proposals: int,
    run_fingerprint: str | None,
) -> SplitTracer:
    runs_dir = validation_dir / "runs"
    stored = StoredProfile(
        profile=profile, settings_fingerprint=profile.settings_fingerprint, run_fingerprint=run_fingerprint
    )
    StoredProfileRepository().save(stored, runs_dir / run_id / RUN_PROFILE_FILE)
    return SplitTracer(
        KeptPoolRepository(app_settings.data_dir, runs_dir),
        RunTraceRepository(app_settings.data_dir, runs_dir),
        connectivity_keyer,
        pipeline.spectrum_preprocessor,
        reference_structures,
        frozenset(external_structures[STRUCTURE_KEY]) if external_structures is not None else frozenset(),
        PubchemStructureRepository(app_settings.data_dir) if profile.pubchem else None,
        pipeline.documented_structures,
        run_id,
        keep_proposals,
        {
            "profile": profile.name,
            "settings_fingerprint": profile.settings_fingerprint,
            "run_fingerprint": run_fingerprint,
            "code": code_version(ROOT_DIR),
            "rdkit": rdBase.rdkitVersion,
            "connectivity_key_version": CONNECTIVITY_KEY_VERSION,
        },
        landed_shares=LandedShares(pipeline.fragment_scorer)
        if isinstance(pipeline.fragment_scorer, ForwardMatchScorer)
        else None,
    )


def validation_splits(
    repository: CompetitionDataRepository,
    training_structures: pd.DataFrame,
    external_structures: pd.DataFrame | None,
    connectivity_keyer: ConnectivityKeyer,
    splits: str,
    source: str,
    exam_molecules: int,
) -> tuple[list[str], list[ValidationSplit], dict[NoveltyProtocol, ValidationSplit]]:
    """The splits `splits` names (commas between; `test-like` for its four), built as `retrieve validate` builds     them, with the protocols' splits they came from."""
    names = split_names(splits)
    tuning_base = [
        NO_DB_SELECTOR_WORLDS[name][0] if name in NO_DB_SELECTOR_WORLDS else name
        for name in names
        if name in EXAM_SPLITS or name in NO_DB_SELECTOR_WORLDS
    ]
    tuning_names = list(dict.fromkeys(tuning_base))
    organizer_names = [name for name in names if name in ORGANIZER_NEW_SPLITS]
    dev_names = [
        name
        for name in names
        if name not in EXAM_SPLITS and name not in NO_DB_SELECTOR_WORLDS and name not in ORGANIZER_NEW_SPLITS
    ]
    training_table = structure_table(training_structures)
    # The tuning exam needs P2's split only; P3's is the slow one with an external database.
    protocol_splits = NoveltySplitter(connectivity_keyer, source).split(
        training_structures,
        training_table,
        list(NoveltyProtocol) if dev_names else [NoveltyProtocol.P2],
        external_structures,
    )
    try:
        built = {split.name: split for split in named_splits(dev_names, protocol_splits, training_structures)}
        if tuning_names:
            exam_splitter = TuningExamSplitter(
                connectivity_keyer,
                TuningExamConfig(molecules=exam_molecules),
                structure_fingerprinter=StructureFingerprinter(),
                mirror_copy_finder=MirrorCopyFinder(repository),
            )
            exam_splits = exam_splitter.split(
                training_structures,
                repository.read_training_adducts(),
                training_table,
                protocol_splits[NoveltyProtocol.P2],
                tuning_names,
            )
            built.update({split.name: split for split in exam_splits})
            for req_name in names:
                if req_name not in NO_DB_SELECTOR_WORLDS:
                    continue
                base_name, part = NO_DB_SELECTOR_WORLDS[req_name]
                base_split = built[base_name]
                if part is None:
                    built[req_name] = base_split.model_copy(
                        update={
                            "name": req_name,
                            "description": f"{req_name}: absent-from-PubChem Class-3 view of {base_name}",
                            "pubchem_holds_solutions": False,
                        }
                    )
                else:
                    held_ids = canonical_held_out_ids(
                        base_split.solution, connectivity_keyer.key, SELECTOR_HELD_COUNT
                    )
                    selected_ids = (
                        held_ids
                        if part == "held"
                        else frozenset(mid for mid in base_split.solution if mid not in held_ids)
                    )
                    built[req_name] = base_split.model_copy(
                        update={
                            "name": req_name,
                            "description": (
                                f"{req_name}: absent-from-PubChem Class-3 {part} part of {base_name} "
                                f"({len(selected_ids)} mols)"
                            ),
                            "pubchem_holds_solutions": False,
                            "molecule_rows": {
                                mid: rows for mid, rows in base_split.molecule_rows.items() if mid in selected_ids
                            },
                            "solution": {
                                mid: val for mid, val in base_split.solution.items() if mid in selected_ids
                            },
                            "true_structure_keys": {
                                mid: key
                                for mid, key in base_split.true_structure_keys.items()
                                if mid in selected_ids
                            },
                            "without_references": tuple(
                                mid for mid in base_split.without_references if mid in selected_ids
                            ),
                        }
                    )
        if organizer_names:
            organizer_splits = organizer_new_splits(
                repository.data_dir,
                connectivity_keyer,
                organizer_names,
                training_structures,
                training_table,
                external_structures,
            )
            built.update({split.name: split for split in organizer_splits})
    except (FileNotFoundError, ValueError) as error:
        raise typer.BadParameter(str(error)) from error
    return names, [built[name] for name in names], protocol_splits


def validation_references(
    app_settings: AppSettings,
    profile: PipelineProfile,
    connectivity_keyer: ConnectivityKeyer,
    repository: CompetitionDataRepository,
    training_structures: pd.DataFrame,
    splits: list[ValidationSplit],
    without_validation: ValidationSplit,
    reference_files: Sequence[Path],
) -> tuple[CompetitionDataRepository, pd.DataFrame, list[ValidationSplit]]:
    """The repository, every spectrum's row and `splits` as `retrieve validate` reads them with the external reference
    files `reference_files` (MassSpecGym's, the profile's public libraries), each split's library screened by the
    profile's label conflicts; and the cell `o-new`'s spectra read as the last supplement. Without reference files and
    without `o-new`, the inputs as given. Used by `cli.b_guard_reach scans` too, to rebuild a kept run's library."""
    references = training_structures
    if reference_files:
        repository, references, splits = _with_massspecgym(
            app_settings, connectivity_keyer, splits, without_validation, reference_files
        )
        label_screen = _label_screen(app_settings, profile, repository, reference_files)
        if label_screen is not None and profile.public_sources is not None:
            splits = _screened_splits(label_screen, splits, str(profile.public_sources.label_conflicts))
    if any(split.query_file is not None for split in splits):
        # The cell o-new's spectra are the Zenodo release's: read as the run's last supplement, never a reference.
        repository, references, splits = with_query_spectra(
            app_settings.data_dir,
            reference_files,
            licensed_supplement_rows(app_settings.data_dir, reference_files) if reference_files else None,
            references,
            splits,
        )
    return repository, references, splits


def split_names(splits: str) -> list[str]:
    return [
        split_name
        for name in splits.split(",")
        for split_name in (TEST_MAKE_UP if name.strip() == TEST_LIKE_SPLIT else [name.strip()])
    ]


# count a structure's references, and `p2-oracle` mixes two splits' rules: neither is defined with an external file.
MASSSPECGYM_REFUSED = re.compile(rf"{TYPICAL_COVERAGE_SPLIT}|{ORACLE_POOL_SPLIT}|p1-\d+-refs?")


def _with_massspecgym(
    app_settings: AppSettings,
    connectivity_keyer: ConnectivityKeyer,
    splits: list[ValidationSplit],
    without_validation: ValidationSplit,
    reference_files: Sequence[Path] = (MASSSPECGYM_FILE,),
) -> tuple[PredictionReferenceRepository, pd.DataFrame, list[ValidationSplit]]:
    """The repository of the training file and the external references (MassSpecGym's, and the public libraries of
    `--references`, each with its best training match's source), every spectrum's row, and `splits` with the
    references their rules leave in (`split_with_external_references`)."""
    refused = [split.name for split in splits if MASSSPECGYM_REFUSED.fullmatch(split.name)]
    if refused:
        raise typer.BadParameter(f"external references have no rules for {', '.join(refused)}")
    for file in reference_files:
        path = app_settings.data_dir / file
        if not path.is_file():
            raise typer.BadParameter(f"no reference spectra at {path}: build them first")
        if is_prediction_reference_export(path):
            raise typer.BadParameter(f"{file} is for prediction; validation needs its original reference file")
    licensed = _licensed_rows(app_settings, reference_files)
    repository = PredictionReferenceRepository(app_settings.data_dir, *reference_files, supplement_rows=licensed)
    references = repository.read_training_structures()
    external_rows = np.arange(repository.competition_row_count, len(references))
    best_sources = np.concatenate(
        [
            pq.read_table(app_settings.data_dir / file, columns=[TRAINING_SOURCE])
            .column(0)
            .to_numpy(zero_copy_only=False)
            for file in reference_files
        ]
    )
    if licensed is not None:
        best_sources = best_sources[licensed]
    path = ", ".join(str(app_settings.data_dir / file) for file in reference_files)
    validation_structures = pd.DataFrame(
        {
            STRUCTURE_KEY: list(without_validation.true_structure_keys.values()),
            SMILES: [without_validation.solution[molecule] for molecule in without_validation.true_structure_keys],
        }
    )
    typer.echo(f"External references: {len(external_rows)} reference spectra from {path}")
    with_references = []
    for split in splits:
        # true structures' references leave, as a class 2 split's do.
        built_on_p2 = not is_organizer_new_split(split.name) and (
            split.name in EXAM_SPLITS or split.protocol != NoveltyProtocol.P1
        )
        split_with, counts = split_with_external_references(
            split,
            references,
            external_rows,
            best_sources,
            connectivity_keyer,
            validation_structures if built_on_p2 else None,
            class_1=split.protocol == NoveltyProtocol.P1,
        )
        typer.echo(f"  {split.name}: {', '.join(f'{reason} {count}' for reason, count in counts.items())}")
        with_references.append(split_with)
    return repository, references, with_references


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
