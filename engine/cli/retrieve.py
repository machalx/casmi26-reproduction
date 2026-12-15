import logging
import os
import resource
import sys
import time
from collections.abc import Collection, Sequence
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

from cli.validation_report import rules_report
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
from src.candidates.factory import DEFAULT_LIBRARY_CONFIDENCE, DEFAULT_TOWER_WEIGHT, FINGERPRINT_ORDERS, TOWER_ORDERS
from src.candidates.mass_evidence import mass_evidence
from src.candidates.precursor_offset import PrecursorOffsetEstimator
from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.candidates.repository.public_structure_repository import (
    PublicStructureRepository,
)
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.structure_database import combined_structures
from src.candidates.structure_table import EXACT_MASS, structure_table
from src.chem.adduct import RELATED_ADDUCTS
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.morgan_workers import MorganWorkerPool
from src.common.content_hash import file_sha256
from src.common.log import configure_logging
from src.common.machine_memory import MachineMemoryWatch
from src.common.run_timer import NO_TIMER, RunTimer, joined_run_times, time_table, write_run_times
from src.common.runtime_versions import runtime_versions
from src.common.settings import ENV_PREFIX, AppSettings
from src.decoder.datamodels import DecoderPrecision, StructureWriterConfig
from src.encoder.datamodels import EmbeddingSpectrumIndexConfig
from src.evaluation.label_conflicts import LabelScreen
from src.evaluation.public_references import PUBLIC_REFERENCE_FILES, licensed_supplement_rows
from src.evaluation.repository.label_conflict_repository import LabelConflictRepository
from src.evaluation.submission import (
    FILLER_SMILES,
    submission_problems,
    with_fillers,
    write_arm_rankings,
    write_rankings,
)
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
)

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
        help="A related adduct's reference spectra stand in when a candidate has none of the query's adduct (spec "
        "0028): an [M+NH4]+ spectrum is compared with the candidate's [M+H]+ references, at this discount. One "
        "discount for every related adduct; a profile sets one for each.",
    ),
]
FingerprintModelOption = Annotated[
    str | None,
    typer.Option(help="A fingerprint network trained by `fingerprint train` (spec 0008): its score joins the pool."),
]
SpectrumEncoderOption = Annotated[
    str | None,
    typer.Option(
        help="A spectrum encoder trained by `encoder train` (spec 0010): analog search then finds a molecule's "
        "analogs by the encoder's embeddings, not by shared peaks."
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
        help="The distinct library structures, the most similar first, kept as a spectrum's analogs (spec 0005).",
    ),
]
RescoreAnalogsOption = Annotated[
    str | None,
    typer.Option(
        help="Score the binned index's hits again peak by peak before the analogs are taken from them (spec 0030): "
        "modified-cosine (a peak may also pair with one shifted by the difference of the two precursors), or "
        "cosine (as they are)."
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
        help="Two towers trained by `towers train` (spec 0012): their score joins the pool, for the orders towers "
        "and library-first-towers. Several names separated by commas: the mean of their scores."
    ),
]
TowerWeightOption = Annotated[
    float,
    typer.Option(min=0.0, help="With --order library-first-towers: the towers' share beside the analog evidence."),
]
GenerateEditsOption = Annotated[
    bool,
    typer.Option(
        help="Also propose structures that are in no database: one-edit products of database structures (spec "
        "0013). Needs --two-towers, which choose the structures to edit and score the products."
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
        help="A structure decoder trained by `decoder train` (spec 0014): it judges every candidate of the pool, and "
        "each candidate's share of the pool's probability is added to the order."
    ),
]
DecoderWeightOption = Annotated[
    float,
    typer.Option(min=0.0, help="With --structure-decoder: what a candidate's share of the pool's probability weighs."),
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
        help="Also propose the structures of the molecule's mass that only PubChem holds (spec 0015), from the table "
        "built by build-pubchem-database. Needs --two-towers, which choose among them."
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
        help="A structure decoder that also writes structures from the spectra (spec 0025): its most probable, for "
        "the towers' likeliest formulas, join the pool as a group of their own. Needs --two-towers and the decoder's "
        "table of connections (`decoder connections NAME`)."
    ),
]
WrittenPenaltyOption = Annotated[
    float, typer.Option(min=0.0, help="With --written-structures: taken off a written structure's score.")
]
WrittenFormulasOption = Annotated[
    int, typer.Option(min=1, help="With --written-structures: the formula hypotheses written for, the likeliest first.")
]
WrittenBeamOption = Annotated[
    int, typer.Option(min=1, help="With --written-structures: the beam search's width, for each formula.")
]
WrittenKeptOption = Annotated[
    int, typer.Option(min=1, help="With --written-structures: the decoder's most probable structures kept a molecule.")
]
WrittenFormulaRulesOption = Annotated[
    bool,
    typer.Option(
        help="With --written-structures: the formula selector by rules (spec 0023, sections 2 and 3). The towers' "
        "first formulas lead; then the formulas of the molecule's mass that best explain its peaks."
    ),
]
WrittenTowerFormulasOption = Annotated[
    int,
    typer.Option(min=0, help="With --written-formula-rules: the towers' formulas kept first, before the rules' own."),
]
WrittenFormulaPubchemOption = Annotated[
    bool,
    typer.Option(
        help="With --written-formula-rules: PubChem's structures of each formula as a prior beside the heteroatoms' "
        "(spec 0023, section 2); needs build-pubchem-database's table."
    ),
]
DecoderFloat32Option = Annotated[
    bool,
    typer.Option(
        help="With --structure-decoder or --written-structures: the decoder judges and writes in float32 on a GPU, "
        "not bfloat16 (spec 0031). Another GPU, such as Kaggle's Tesla T4, then breaks fewer near-ties otherwise "
        "than ours; about a quarter slower here."
    ),
]
SubmittedGroupsOption = Annotated[
    str | None,
    typer.Option(
        help="The groups of the pool a ranking may hold, separated by commas: database, edits, pubchem, written "
        "(spec 0025). The pool is built and ordered as always. Default: all."
    ),
]
RankerOption = Annotated[
    str | None,
    typer.Option(help="A pool ranker saved by `ranker validate --save` (spec 0009): with it, --order is ranker."),
]
ExternalOption = Annotated[
    bool,
    typer.Option(help="Add the external structures built by build-structure-database to the candidates."),
]
DropIsotopeCopiesOption = Annotated[
    bool,
    typer.Option(
        help="Where two spectra are compared, the library score and the binned index (spec 0029): drop a peak "
        "1.0034 or 2.0067 Da above a more intense one, its 13C copy. The networks read the peaks as they are."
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
        help="Where two spectra are compared, the library score and the binned index (spec 0029): drop every peak "
        "from this many Da under the precursor's m/z upwards. The networks read the peaks as they are.",
    ),
]


ProfileOption = Annotated[
    str | None,
    typer.Option(
        help="A named profile (`retrieve profile` lists them), or the path of a profile.json a submission stored "
        "(spec 0024). It is exactly what runs: no method option may stand beside it."
    ),
]
PublicReferencesOption = Annotated[
    list[str] | None,
    typer.Option(
        "--references",
        help="Add a public library's reference spectra and their structures, as `build_public_sources references` "
        "built them (enveda-zenodo, msnlib, mona, gnps; repeat for several; spec 0021), beside a profile's block "
        "public_sources. In validation each split leaves out those its rules say, as with --massspecgym.",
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
        help="Add MassSpecGym's spectra that are not copies of training spectra as references, and their structures "
        "(spec 0021, section 9). In validation each split leaves out those its rules say: a class 2 or 3 split every "
        "one of its true structures or their tautomers, a class 1 split those of the query's own source."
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
    if stored_profile and stored_profile.run_fingerprint and fingerprint not in (None, stored_profile.run_fingerprint):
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
    return f"no stored hash for {names}; --hash-files, on `retrieve validate` and `retrieve profile`, stores it once"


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
        method += (
            f", {profile.mass_error.weight:g} off a score for each ppm of mass error (up to {profile.mass_error.cap:g})"
        )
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
        admission = "first novel mass-matched structures" if written.generator.filter_before_limit else "most probable"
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
        method += f"; the ranking holds the groups {', '.join(group.value for group in profile.submitted_groups)} only"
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
    libraries = {library_of[Path(path)]: number for number, path in enumerate(supplements) if Path(path) in library_of}
    table = LabelConflictRepository(app_settings.data_dir)
    try:
        built_from = table.library_hashes(name) if table.path(name).is_file() else {}
        conflicts = table.load(name)
        prediction_only = table.prediction_only(name)
    except FileNotFoundError as error:
        raise typer.BadParameter(str(error)) from error
    if prediction_only and not prediction:
        raise typer.BadParameter(f"label conflicts {name} are for prediction; validation needs the conditional table")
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
    massbank: Annotated[bool, typer.Option(help="Add the locally built MassBank references and structures.")] = False,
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
            help="The folder of catalog fingerprints a profile with catalog proposals reads (spec 0043): checked "
            "against the catalog and read when it exists, built and kept there when it doesn't. A Kaggle notebook "
            "attaches one, so it never builds the catalog on its few cores.",
            file_okay=False,
        ),
    ] = None,
    catalog_workers: Annotated[
        int, typer.Option(min=1, help="Processes that build the catalog fingerprints when no cache holds them.")
    ] = 1,
    times: Annotated[
        Path | None,
        typer.Option(
            help="Where to write the run's seconds stage by stage (spec 0056, section 3): by default beside the "
            "output, `submission.times.json` for `submission.csv`.",
            dir_okay=False,
        ),
    ] = None,
    arm_rankings: Annotated[
        Path | None,
        typer.Option(help="Keep the separate A and B rankings of a shared PubChem profile as JSON.", dir_okay=False),
    ] = None,
    b_provenance: Annotated[
        Path | None,
        typer.Option(
            help="Write the sources and library score of each emitted B candidate to this JSONL file.", dir_okay=False
        ),
    ] = None,
    parts: Annotated[
        int,
        typer.Option(
            min=1,
            help="Rank the molecules in this many processes at once (spec 0056, section 9), each on its own GPU and "
            "its share of the cores, and join their rankings into one file: the same rankings as one process. Not a "
            "method option: no fingerprint changes.",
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
                chosen_profile, app_settings.data_dir, output, b_provenance, times or output.with_suffix(".times.json")
            )
        if chosen_profile.glmr_isomer_bundle_sha256:
            from cli.glmr_isomer_predict import glmr_predictions

            glmr_predictions(
                chosen_profile, app_settings.data_dir, output, times or output.with_suffix(".times.json"), b_provenance
            )
        if chosen_profile.fragment_vote is not None:
            from cli.fg_vote_predict import fragment_vote_predictions

            fragment_vote_predictions(
                chosen_profile, app_settings.data_dir, output, times or output.with_suffix(".times.json"), b_provenance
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
        checkpoint = part_repository.b_provenance_path(part_name) if part_repository is not None and part_name else None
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


@app.callback()
def frozen() -> None:
    """Rank the test molecules with the selected release."""


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
