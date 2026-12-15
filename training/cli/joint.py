"""CASMI joint."""

import json
import shutil
import time
from enum import StrEnum
from typing import Annotated

import numpy as np
import torch
import typer

from cli.forward import _with_acquisition
from src.chem.fingerprint import StructureFingerprinter
from src.common.content_hash import file_sha256
from src.common.log import configure_logging
from src.common.progress_line import ProgressLine
from src.common.settings import AppSettings
from src.evaluation.repository.kept_pool_repository import KEPT_FILES, KeptMolecule, KeptPoolRepository
from src.evaluation.repository.kept_pool_repository import MANIFEST_FILE as KEPT_MANIFEST_FILE
from src.evaluation.separation_provenance import NATIVE_PREFIX, SEPARATION_FIELD, UNTRAINED_COLUMN_FILE
from src.fingerprint.masked.reading import MaskedCandidateScorer, MaskedFingerprintPredictor, MaskedScorePart
from src.fingerprint.masked.repository.masked_fingerprint_repository import MaskedFingerprintRepository
from src.fingerprint.predictor import NetworkFingerprintPredictor
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.forward.condition_grid import GRIDS
from src.forward.datamodels import MatchConfig
from src.forward.forward_scorer import ForwardMatchScorer
from src.forward.record_maker import FINGERPRINT_BITS, RecordMaker, StructurePreparer
from src.forward.record_predictor import RecordSpectrumPredictor, SyntheticRecordSource
from src.forward.repository.fragment_generator_repository import FragmentGeneratorRepository
from src.forward.repository.synthetic_record_repository import SyntheticRecordRepository
from src.joint.fingerprint_scorer import FingerprintSeparationScorer, FingerprintTanimotoScorer
from src.joint.joint_fingerprint import JointFingerprintPredictor
from src.joint.masked_fingerprint_scorer import MaskedFingerprintScorer
from src.joint.repository.joint_encoder_repository import JointEncoderRepository
from src.public_stack.native_fingerprint import WEIGHTS_FILE as NATIVE_WEIGHTS_FILE
from src.public_stack.native_fingerprint_bank import NativeFingerprintBank, native_fingerprint_directory
from src.public_stack.native_separation_scorer import NativeSeparationScorer
from src.spectra.datamodels import Spectrum
from src.spectra.repository.competition_data_repository import (
    COLLISION_ENERGIES,
    ENERGY_UNIT,
    INSTRUMENT,
    CompetitionDataRepository,
)
from src.towers.base import BaseStructureScorer
from src.towers.repository.two_tower_repository import TwoTowerRepository
from src.towers.scorer import TwoTowerScorer

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback()
def commands() -> None:
    """Training subcommands."""


# Spectra a batch of the towers' spectrum tower.


def _seconds(started: float) -> str:
    return f"{time.perf_counter() - started:.0f} s"


# The scores `rival-rates` reads, by the field of `PooledCandidate`.


def _derangement(count: int) -> np.ndarray:
    """Each molecule's donor of spectra: another molecule, by a fixed draw (a single molecule keeps its own)."""
    if count < 2:
        return np.arange(count)
    order = np.random.default_rng(0).permutation(count)
    donors = np.empty(count, dtype=np.int64)
    donors[order] = np.roll(order, 1)
    return donors


# profile's traced run (t3-far holds t2-far-pubchem's 237 structures) and the 250 organizer's molecules held out of
# every selector fit, in their PubChem world.
RECORD_STORE = "fg-s1-a__test-v1"


class ScoreKind(StrEnum):
    """A baseline score of section 6: the towers' cosine, a fingerprint network's Tanimoto, the generator's match."""

    TOWERS = "towers"
    FINGERPRINT = "fingerprint"
    MATCH = "match"


def _score_kind(score: str) -> tuple[ScoreKind, str]:
    kind, _, model = score.partition(":")
    try:
        return ScoreKind(kind), model
    except ValueError as error:
        raise typer.BadParameter(
            f"{score!r}: a score is KIND:MODEL, KIND one of {[k.value for k in ScoreKind]}"
        ) from error


def _baseline_scorer(app_settings: AppSettings, score: str, workers: int) -> BaseStructureScorer:
    kind, model = _score_kind(score)
    cpu = torch.device("cpu")
    fingerprinter = StructureFingerprinter(2, 4096, cache_size=0)
    if kind == ScoreKind.TOWERS:
        return TwoTowerScorer(fingerprinter, TwoTowerRepository(app_settings.data_dir).load(model, cpu), cpu)
    if kind == ScoreKind.FINGERPRINT:
        network_name, _, head = model.partition(":")
        masked_repository = MaskedFingerprintRepository(app_settings.data_dir)
        if masked_repository.is_masked(network_name):
            return _masked_scorer(masked_repository, score, network_name, head, fingerprinter)
        if head not in ("", SEPARATION_SCORE):
            raise typer.BadParameter(
                f"{score!r}: a fingerprint score is fingerprint:NAME or fingerprint:NAME:{SEPARATION_SCORE}"
            )
        network = FingerprintModelRepository(app_settings.data_dir).load(network_name, cpu)
        network_fingerprinter = StructureFingerprinter(
            network.config.fingerprint_radius, network.config.fingerprint_size, cache_size=0
        )
        predictor = NetworkFingerprintPredictor(network, cpu)
        if head == SEPARATION_SCORE:
            return FingerprintSeparationScorer(network_fingerprinter, predictor, network.config.adducts)
        return FingerprintTanimotoScorer(network_fingerprinter, predictor, network.config.adducts)
    store = SyntheticRecordRepository(app_settings.data_dir).store(RECORD_STORE, local_scoring=True)
    if store.manifest["generator"] != model:
        raise typer.BadParameter(
            f"the record store {RECORD_STORE} was made by {store.manifest['generator']}, not {model}"
        )
    generator = FragmentGeneratorRepository(app_settings.data_dir).load(model, cpu)
    preparer = StructurePreparer(
        StructureFingerprinter(2, FINGERPRINT_BITS, cache_size=0),
        GRIDS[store.grid_name],
        MatchConfig(),
        generator.config.max_bonds,
        channel_losses=generator.config.channel_losses,
    )
    source = SyntheticRecordSource(store, RecordMaker(generator, preparer, cpu, workers=workers))
    return ForwardMatchScorer(RecordSpectrumPredictor(source), MatchConfig())


def _masked_scorer(
    masked_repository: MaskedFingerprintRepository,
    score: str,
    network_name: str,
    head: str,
    fingerprinter: StructureFingerprinter,
) -> BaseStructureScorer:
    cpu = torch.device("cpu")
    parts = [part.value for part in MaskedScorePart]
    if head not in ("", *parts):
        raise typer.BadParameter(
            f"{score!r}: a masked network's score is fingerprint:NAME or fingerprint:NAME:PART, PART one of {parts}"
        )
    network = masked_repository.load(network_name, cpu)
    adducts = network.config.network.adducts
    if not head:
        return FingerprintTanimotoScorer(fingerprinter, MaskedFingerprintPredictor(network, cpu), adducts)
    return MaskedFingerprintScorer(
        fingerprinter, MaskedCandidateScorer(network, cpu), adducts, MaskedScorePart(head)
    )


# Spectra a batch through a frozen reader, structures a batch through the frozen structure tower.


# The records made now that `generated-tower-column --keep-records` keeps at most: 1,000 molecules' worth, about 0.6 GB.
# `joint fingerprint-column --fingerprint NAME:separation` and `joint measure --scores fingerprint:NAME:separation`:

SEPARATION_SCORE = "separation"


def _column_targets(
    run: str, new_run: str, swap: bool, swap_run: str | None, swap_base: str | None = None
) -> dict[str, tuple[bool, str]]:
    """The runs a column command writes, each with whether it holds the swap control and the run whose pools it is
    written on: NEW_RUN on RUN (the control with --swap), and with --swap-run the control too, in the same pass, on
    RUN or on `swap_base` (a run of the same pools that carries another column's control)."""
    if run in (new_run, swap_run):
        raise typer.BadParameter(
            "a new run must differ from RUN: the traced run's own pools are never written over"
        )
    if swap_run is not None and (swap or swap_run == new_run):
        raise typer.BadParameter("--swap-run names a second run for the control: not with --swap, not NEW_RUN")
    if swap_base is not None and swap_run is None:
        raise typer.BadParameter("--swap-base is the pools --swap-run's control is written on: give --swap-run")
    return {new_run: (swap, run)} | ({swap_run: (True, swap_base or run)} if swap_run else {})


def _same_pools(base: list[KeptMolecule], molecules: tuple[KeptMolecule, ...], name: str) -> None:
    """Refuse a base run whose split holds other molecules or other pools than RUN's."""
    for own, other in zip(molecules, base, strict=False):
        same = own.molecule_id == other.molecule_id and [c.smiles for c in own.pool] == [
            c.smiles for c in other.pool
        ]
        if not same or len(base) != len(molecules):
            raise typer.BadParameter(f"{name} does not hold RUN's molecules and pools ({own.molecule_id})")


def _refuse_written(kept_repository: KeptPoolRepository, targets: dict[str, tuple[bool, str]], splits: list[str]):
    """Refuse a target run that already holds one of `splits`: a column is written once, never over kept pools other
    runs may read. Checked before anything is computed."""
    for target in targets:
        written = sorted(set(splits) & set(kept_repository.kept_splits(target)))
        if written:
            raise typer.BadParameter(f"{target} already holds {', '.join(written)}: name a new run")


def _write_column(
    app_settings: AppSettings,
    run: str,
    targets: dict[str, tuple[bool, str]],
    splits: str | None,
    field: str,
    column_of,
    about: dict,
) -> None:
    """Write each target run as its base run's kept pools (RUN's, or another run of the same pools) with `field`
    filled for every candidate and answer, every other column equal (as `graph-column` does).
    `column_of(molecule, donor, controls)` gives, for each of `controls` (False: the molecule's own spectra, True:
    the swap control's donor's), one value a structure of the pool and then the answer (NaN for none). The donor
    is another molecule of the split, by `_derangement`."""

    def columns_of(
        molecule: KeptMolecule, donor: KeptMolecule, controls: list[bool]
    ) -> dict[bool, dict[str, list]]:
        found = column_of(molecule, donor, controls)
        return {
            control: {field: [None if np.isnan(value) else float(value) for value in found[control]]}
            for control in controls
        }

    _write_columns(app_settings, run, targets, splits, (field,), columns_of, about)


def _write_columns(
    app_settings: AppSettings,
    run: str,
    targets: dict[str, tuple[bool, str]],
    splits: str | None,
    fields: tuple[str, ...],
    columns_of,
    about: dict,
) -> None:
    """`_write_column` for several fields at once: `columns_of(molecule, donor, controls)` gives, for each of
    `controls`, each field's values, one a structure of the pool and then the answer (None for none; a tuple for a
    tuple field). A structure counts as without a score when its first field is None."""
    started = time.perf_counter()
    kept_repository = KeptPoolRepository(app_settings.data_dir)
    names = [s.strip() for s in splits.split(",")] if splits else kept_repository.kept_splits(run)
    _refuse_written(kept_repository, targets, names)
    controls = sorted({control for control, _ in targets.values()})
    for split in names:
        split_started = time.perf_counter()
        kept = kept_repository.load(run, split)
        molecules = kept.molecules
        bases = {base: kept if base == run else kept_repository.load(base, split) for _, base in targets.values()}
        for base, base_kept in bases.items():
            _same_pools(list(base_kept.molecules), molecules, base)
        donors = _derangement(len(molecules))
        progress = ProgressLine(f"{split}: molecules scored", len(molecules))
        columns: dict[bool, list[dict[str, list]]] = {control: [] for control in controls}
        missing = dict.fromkeys(controls, 0)
        total = 0
        for done, molecule in enumerate(molecules):
            progress.report(typer.echo, done)
            found = columns_of(molecule, molecules[int(donors[done])], controls)
            total += len(molecule.pool) + (molecule.answer is not None)
            for control in controls:
                missing[control] += sum(value is None for value in found[control][fields[0]])
                columns[control].append(found[control])
        source = kept_repository.split_dir(run, split)
        for target, (control, base) in targets.items():
            scored = []
            for molecule, column in zip(bases[base].molecules, columns[control], strict=True):
                pool = tuple(
                    candidate.model_copy(update={field: column[field][place] for field in fields})
                    for place, candidate in enumerate(molecule.pool)
                )
                answer = molecule.answer
                if answer is not None:
                    answer = answer.model_copy(update={field: column[field][-1] for field in fields})
                scored.append(molecule.model_copy(update={"pool": pool, "answer": answer}))
            folder = kept_repository.split_dir(target, split)
            folder.mkdir(parents=True, exist_ok=True)
            for path in source.iterdir():
                if path.is_file() and path.name not in (*KEPT_FILES, KEPT_MANIFEST_FILE):
                    shutil.copy2(path, folder / path.name)
            kept_repository.save(bases[base].model_copy(update={"run_id": target, "molecules": tuple(scored)}))
        seconds = time.perf_counter() - split_started
        typer.echo(
            f"{split}: {len(molecules)} molecules, {total} structures, "
            + ", ".join(f"{'swap' if c else 'own'} {missing[c]} without a score" for c in controls)
            + f"; {seconds:.0f} s, {1000 * seconds / max(total, 1):.2f} s a thousand structures ({_seconds(started)})"
        )
    _record_column_runs(kept_repository, run, targets, fields, about, names)


def _record_column_runs(
    kept_repository: KeptPoolRepository,
    run: str,
    targets: dict[str, tuple[bool, str]],
    fields: tuple[str, ...],
    about: dict,
    names: list[str],
) -> None:
    """Each target run's own files once its splits are written: RUN's run-level files, and `untrained_column.json`
    naming the column, its scorer and the column its base run was written with (`on`)."""
    for target, (control, base) in targets.items():
        for path in (kept_repository.runs_dir / run).iterdir():
            if path.is_file():
                shutil.copy2(path, kept_repository.runs_dir / target / path.name)
        named = {"field": fields[0]} if len(fields) == 1 else {"fields": list(fields)}
        written = {"run": run, "base": base, **named, **about, "swap": control, "splits": names}
        # The column the base run was itself written with, so that a run of several columns names each.
        base_column = kept_repository.runs_dir / base / UNTRAINED_COLUMN_FILE
        if base_column.is_file():
            written["on"] = json.loads(base_column.read_text())
        (kept_repository.runs_dir / target / UNTRAINED_COLUMN_FILE).write_text(json.dumps(written, indent=1) + "\n")


def _structures_of(molecule: KeptMolecule) -> list[str]:
    """The pool's SMILES, then the answer's when the molecule has one."""
    structures = [candidate.smiles for candidate in molecule.pool]
    if molecule.answer is not None:
        structures.append(molecule.answer.smiles)
    return structures


@app.command("fingerprint-column")
def fingerprint_column(
    ctx: typer.Context,
    run: Annotated[str, typer.Argument(help="A traced run with kept pools.")],
    new_run: Annotated[str, typer.Argument(help="The run name the pools with the column are kept under.")],
    fingerprint: Annotated[
        str,
        typer.Option(
            help="The score: NAME, a fingerprint network's Tanimoto; NAME:separation, the separation score of a "
            "network with the separation head; or joint:NAME, a joint encoder's head."
        ),
    ] = "bins-0.01",
    splits: Annotated[
        str | None, typer.Option(help="The splits, comma-separated; every kept split of RUN.")
    ] = None,
    swap: Annotated[
        bool, typer.Option(help="The control: each molecule scored with the spectra of another of its split.")
    ] = False,
    swap_run: Annotated[
        str | None, typer.Option(help="Also write the control, in the same pass, under this run name.")
    ] = None,
    threads: Annotated[int, typer.Option(min=1)] = 4,
) -> None:
    app_settings: AppSettings = ctx.obj
    torch.set_num_threads(threads)
    targets = _column_targets(run, new_run, swap, swap_run)
    acquisition = None
    field = "fingerprint_network_score"
    if fingerprint.startswith(NATIVE_PREFIX):
        _native_separation_column(app_settings, run, targets, splits, fingerprint.removeprefix(NATIVE_PREFIX))
        return
    if fingerprint.startswith("joint:"):
        encoders = JointEncoderRepository(app_settings.data_dir)
        encoder_name = fingerprint.removeprefix("joint:")
        network = encoders.load(encoder_name, torch.device("cpu"))
        scorer = FingerprintTanimotoScorer(
            StructureFingerprinter(2, network.config.heads.fingerprint_size, cache_size=0),
            JointFingerprintPredictor(network, torch.device("cpu")),
            network.config.towers.adducts,
        )
        weights_hash = encoders.weights_hash(encoder_name)
        acquisition = CompetitionDataRepository(app_settings.data_dir).read_training_acquisition(
            [COLLISION_ENERGIES, ENERGY_UNIT, INSTRUMENT]
        )
    else:
        models = FingerprintModelRepository(app_settings.data_dir)
        name, _, score = fingerprint.partition(":")
        if score not in ("", SEPARATION_SCORE):
            raise typer.BadParameter(f"{fingerprint!r}: a score is NAME or NAME:{SEPARATION_SCORE}")
        scorer = _baseline_scorer(app_settings, f"{ScoreKind.FINGERPRINT.value}:{name}", workers=0)
        if not isinstance(scorer, FingerprintTanimotoScorer):
            raise typer.BadParameter(f"{name!r} is not a fingerprint network")
        if score == SEPARATION_SCORE:
            if not scorer.fingerprint_predictor.has_separation_head:
                raise typer.BadParameter(f"{name!r} has no separation head")
            field = "fingerprint_separation_score"
            scorer = FingerprintSeparationScorer(
                scorer.structure_fingerprinter, scorer.fingerprint_predictor, sorted(scorer.adducts)
            )
        weights_hash = models.weights_hash(name) or models.store_weights_hash(name)
        if scorer.fingerprint_predictor.network.config.collision_energy:
            acquisition = CompetitionDataRepository(app_settings.data_dir).read_training_acquisition(
                [COLLISION_ENERGIES, ENERGY_UNIT, INSTRUMENT]
            )

    def column_of(molecule: KeptMolecule, donor: KeptMolecule, controls: list[bool]) -> dict[bool, np.ndarray]:
        structures = _structures_of(molecule)
        found = {}
        for control in controls:
            source = donor if control else molecule
            spectra = _with_acquisition(source, acquisition)
            readable = [spectrum for spectrum in spectra if spectrum.adduct in scorer.adducts]
            found[control] = (
                scorer.scores(readable, structures) if readable and structures else np.full(len(structures), np.nan)
            )
        return found

    _write_column(
        app_settings,
        run,
        targets,
        splits,
        field,
        column_of,
        {"fingerprint": fingerprint, "fingerprint_sha256": weights_hash},
    )


def _native_separation_column(
    app_settings: AppSettings, run: str, targets: dict[str, tuple[bool, str]], splits: str | None, release: str
) -> None:
    """`fingerprint-column --fingerprint native:RELEASE`: the release's fit in `fingerprint_separation_score`, read
    from each molecule's training-file rows (its spectra as measured), every other column as RUN keeps it. Written
    without building the pools (`KeptPoolRepository.copy_with_column`), so that a split of 1,000 molecules takes about
    2 GB. No swap control: a molecule whose rows are not its kept spectra (another adduct) is refused."""
    if any(control for control, _ in targets.values()):
        raise typer.BadParameter("native:NAME writes no swap control")
    kept_repository = KeptPoolRepository(app_settings.data_dir)
    names = [s.strip() for s in splits.split(",")] if splits else kept_repository.kept_splits(run)
    _refuse_written(kept_repository, targets, names)
    scorer = NativeSeparationScorer(
        NativeFingerprintBank.load(app_settings.data_dir, [release], torch.device("cpu"))
    )
    training = CompetitionDataRepository(app_settings.data_dir)
    started = time.perf_counter()
    # A molecule's weights and each of its structures' scores, kept across splits: the worlds of one split (`selector
    # pools`) hold the same molecules and mostly the same structures, scored once.
    weights_of: dict[tuple[str, tuple[int, ...]], np.ndarray | None] = {}
    known: dict[tuple[str, tuple[int, ...], str], float] = {}
    for split in names:
        pool = kept_repository.load_pool_columns(run, split, ["molecule_id", "in_pool", "smiles"])
        answers = kept_repository.load_answer_columns(run, split, ["molecule_id", "smiles"])
        kept_spectra = kept_repository.load_spectrum_adducts(run, split)
        rows_of = kept_spectra.groupby("molecule_id", sort=False).row.agg(tuple).to_dict()
        unread = kept_spectra[[(m, rows_of[m]) not in weights_of for m in kept_spectra.molecule_id]]
        measured = training.read_training_spectra(unread.row.to_numpy(), use_threads=False)
        if [spectrum.adduct for spectrum in measured] != unread.adduct.tolist():
            raise typer.BadParameter(f"{split}: a training row is not its kept spectrum")
        spectra_of: dict[str, list[Spectrum]] = {}
        for molecule_id, spectrum in zip(unread.molecule_id, measured, strict=True):
            spectra_of.setdefault(molecule_id, []).append(spectrum)
        for molecule_id, spectra in spectra_of.items():
            weights_of[molecule_id, rows_of[molecule_id]] = scorer.molecule_weights(spectra)

        def scores(molecule_id: str, structures: list[str], rows: tuple[int, ...]) -> list[float]:
            weights = weights_of.get((molecule_id, rows))
            new = [smiles for smiles in dict.fromkeys(structures) if (molecule_id, rows, smiles) not in known]
            for smiles, value in zip(new, scorer.scores_of(weights, new), strict=True):
                known[molecule_id, rows, smiles] = float(value)
            return [known[molecule_id, rows, smiles] for smiles in structures]

        in_pool = pool[pool.in_pool]
        pool_values = np.full(len(pool), np.nan)
        groups = in_pool.groupby("molecule_id", sort=False).indices
        progress = ProgressLine(f"{split}: molecules scored", len(groups))
        for done, (molecule_id, rows) in enumerate(groups.items()):
            progress.report(typer.echo, done)
            positions = in_pool.index[rows]
            pool_values[positions] = scores(
                molecule_id, pool.smiles.loc[positions].tolist(), rows_of.get(molecule_id, ())
            )
        answer_values = [
            scores(molecule_id, [smiles], rows_of.get(molecule_id, ()))[0]
            for molecule_id, smiles in zip(answers.molecule_id, answers.smiles, strict=True)
        ]

        def nullable(values) -> list[float | None]:
            return [None if np.isnan(value) else float(value) for value in values]

        for target in targets:
            kept_repository.copy_with_column(
                run,
                split,
                target,
                SEPARATION_FIELD,
                nullable(pool_values),
                nullable(answer_values),
            )
        missing = int(np.isnan(pool_values[pool.in_pool.to_numpy()]).sum())
        typer.echo(
            f"{split}: {len(groups)} molecules, {int(pool.in_pool.sum())} pool structures ({missing} without a score) "
            f"and {len(answers)} answers ({_seconds(started)})"
        )
    weights_file = native_fingerprint_directory(app_settings.data_dir, release) / NATIVE_WEIGHTS_FILE
    about = {
        "fingerprint": NATIVE_PREFIX + release,
        "fingerprint_sha256": file_sha256(weights_file),
        "scale": scorer.scale,
    }
    _record_column_runs(kept_repository, run, targets, (SEPARATION_FIELD,), about, names)


# The cosines `joint encoder-column` writes, each under its own run: the fused one under NEW_RUN.


def main() -> None:
    app_settings = AppSettings()
    configure_logging(app_settings.log_level)
    app(obj=app_settings)


if __name__ == "__main__":
    main()
