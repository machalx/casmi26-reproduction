"""CASMI fg sweep."""

import json
import logging
import os
import shutil
import signal
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pandas as pd
import torch
import typer

from cli.forward import (
    HELD_OUT_BATCH,
    HELD_OUT_SEED,
    UNLIMITED_FRAGMENTS,
    _allowed_rows,
    _everything_rows,
    tuning_twin_keys,
)
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.structure_fragments import CHARGE_CARRIER
from src.common.code_version import code_version

RESUME_EXIT_CODE = 75
from src.common.log import configure_logging
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.common.settings import AppSettings
from src.evaluation.public_references import supplement_path, trainable_supplement_rows
from src.evaluation.selector_reading import stable_fold
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE, ORGANIZER_SOURCES
from src.forward.datamodels import GENERATOR_ADDUCTS, ForwardTrainingConfig, FragmentGeneratorConfig, MatchConfig
from src.forward.network import FragmentGeneratorNetwork
from src.forward.repository.fragment_generator_repository import FragmentGeneratorRepository
from src.forward.sweep import (
    CONTENDERS,
    EVERYTHING,
    EXAMPLES,
    FIRST_RUNG,
    NATURAL,
    NATURAL_WIDE,
    OVERALL,
    RUNGS,
    SWEEP_STEPS,
    SWEEP_WARMUP,
    SWEEPS_DIR,
    WIDE_NATURAL,
    WIDE_SEED,
    Contender,
    ContenderResult,
    SweepReading,
)
from src.forward.trainer import FragmentGeneratorTrainer
from src.forward.training_data import joined_training_spectra, training_spectra, wrong_structure_table
from src.forward.training_examples import (
    ExampleBuilder,
    ExampleRow,
    ExampleStream,
    HeldOutBatches,
    TrainingSpectra,
    held_out_batches,
)
from src.graph.network import GraphEncoderNetwork
from src.spectra.acquisition import INSTRUMENT_KINDS, InstrumentKind
from src.spectra.chemistry_domain import structure_domains
from src.spectra.repository.competition_data_repository import SOURCE, STRUCTURE_KEY, CompetitionDataRepository
from src.spectra.repository.natural_product_keys_repository import NaturalProductKeysRepository

logger = logging.getLogger(__name__)
app = typer.Typer(add_completion=False, no_args_is_help=True)

ENTRY = "EXP-fg-retrain"
DEFAULT_SWEEP = "fg-retrain-s1"
CURVES_FILE, CONTENDERS_FILE = "curves.jsonl", "contenders.json"
# The contract's name for the 250's readout, and each rung's name there.
CONTRACT_EXAMPLES = "np-timstof-250"
ROUNDS = ((RUNGS[0], "1k"), (RUNGS[1], "5k"), (RUNGS[2], "25k"))
# The generator whose stored held-out structures every contender must be read on.
CONTROL_GENERATOR = "fg-s1-a"
ISOMER_TABLE = "iso-v1"

FOLD_SEED, FOLDS, DEVELOPMENT_FOLDS = 20261206, 5, (0, 1, 2)
OTHER_ADDUCTS = tuple(adduct for adduct in CHARGE_CARRIER if adduct not in GENERATOR_ADDUCTS)
EXAMPLES_OTHER = "np250-other"
MAX_FRAGMENTS = 768
TOF_KINDS = (InstrumentKind.TIMSTOF, InstrumentKind.QTOF)
# Rung 1 is read every 250 steps, rung 2 every 500, rung 3 every 2,500, a long run after that every 5,000.
READ_EVERY = ((RUNGS[0], 250), (RUNGS[1], 500), (RUNGS[2], 2_500), (10**9, 5_000))
LONG_ROUND = "long"
STOP_FILE = "STOP"
# The wide readout with the held natural products that share their scorer key with a trained structure kept in (the
# table reads `HELD_STRUCTURES` and leaves them out of the readout it ranks on).
# Which machine a contender ran on, written beside every reading: the main machine unless the job says otherwise

MACHINE = os.environ.get("CASMI_MACHINE", "main")
REPLAY_WORKERS = 4


def reading_steps(to_step: int) -> list[int]:
    """The steps a contender is read at up to `to_step`. Example: to 5,000 it is 250, 500, 750, 1,000, then every
    500."""
    steps, start = [], 0
    for end, every in READ_EVERY:
        steps += list(range(start + every, min(end, to_step) + 1, every))
        start = end
    return steps


class SweepData:
    """What every contender reads: the generator's spectra, who is trained on and who is held out, each structure's
    chemistry domain, and the 250's scans. Held in memory once for the whole sweep.

    With `everything` (a refit for Kaggle): every structure of the generator's adducts is trained on, the validation
    and tuning ones and their tautomers included; nothing is held out and there is nothing to read a contender on."""

    def __init__(self, app_settings: AppSettings, workers: int, everything: bool = False):
        self.data_dir = app_settings.data_dir
        self.workers = workers
        self.everything = everything
        self.repository = CompetitionDataRepository(app_settings.data_dir)
        self.training = self.repository.read_training_structures()
        self.file_adducts = self.repository.read_training_adducts()
        self._wrong = None
        self._other: dict[bool, tuple[TrainingSpectra, np.ndarray]] = {}
        self._domains_by_spectra: dict[int, np.ndarray] = {}
        if everything:
            rows, self.tuning, self.validation = _everything_rows(self.repository)
            self.spectra, report = training_spectra(self.repository, rows, self.tuning, self.validation)
            typer.echo("\n".join(report))
            self.held_out = self.wide_held_out = np.zeros(0, dtype=np.int64)
            self.trained = np.arange(len(self.spectra.structure_smiles))
            self.sources = self.training[SOURCE].to_numpy()[self.spectra.rows].astype(str)
            self.domains = structure_chemistry_domains(self.data_dir, self.training, self.spectra.structure_keys)
            typer.echo(
                f"--everything: {len(self.trained)} training structures, the validation and tuning ones included, "
                f"nothing held out; domains {pd.Series(self.domains).value_counts().to_dict()}"
            )
            return
        rows, self.tuning, self.validation = _allowed_rows(self.repository)
        self.spectra, report = training_spectra(self.repository, rows, self.tuning, self.validation)
        typer.echo("\n".join(report))
        order = np.random.default_rng(HELD_OUT_SEED).permutation(len(self.spectra.structure_smiles))
        held_count = ForwardTrainingConfig().held_out_structures
        self.held_out = np.sort(order[:held_count])
        stored = set(
            FragmentGeneratorRepository(self.data_dir).description(CONTROL_GENERATOR)["held_out_structures"]
        )
        if set(self.spectra.structure_keys[self.held_out].astype(str)) != stored:
            raise ValueError(f"the held-out structures are not {CONTROL_GENERATOR}'s")
        twins = tuning_twin_keys(self.repository, self.spectra, self.tuning, workers)
        keys = pd.Series(self.spectra.structure_keys.astype(str))
        trained = order[held_count:]
        self.trained = trained[~keys[trained].isin(twins).to_numpy()]
        self.sources = self.training[SOURCE].to_numpy()[self.spectra.rows].astype(str)
        self.domains = structure_chemistry_domains(self.data_dir, self.training, self.spectra.structure_keys)
        # The seed-17 draw holds 171 natural products: 1,000 more are set aside from every contender's training,

        natural = self.trained[self.domains[self.trained] == NATURAL]
        self.wide_held_out = np.sort(
            np.random.default_rng(WIDE_SEED).choice(natural, size=WIDE_NATURAL, replace=False)
        )
        self.trained = self.trained[~np.isin(self.trained, self.wide_held_out)]
        self.examples, self.example_structures = self._examples(GENERATOR_ADDUCTS)
        self.examples_other, self.example_other_structures = self._examples(OTHER_ADDUCTS)
        typer.echo(
            f"{len(self.trained)} training structures, {len(self.held_out)} held out and {len(self.wide_held_out)} "
            f"natural products more; domains of the training "
            f"structures {pd.Series(self.domains[self.trained]).value_counts().to_dict()}, of the held-out "
            f"{pd.Series(self.domains[self.held_out]).value_counts().to_dict()}; the 250's development folds: "
            f"{len(self.example_structures)} structures with a direct-ion scan, "
            f"{len(self.example_other_structures)} with a scan of another adduct"
        )

    def _examples(self, adducts: tuple[str, ...]) -> tuple[TrainingSpectra, np.ndarray]:
        """The 250's own scans of `adducts` with exact peaks, and the structures of the development folds."""
        rows = np.flatnonzero(
            (self.training[SOURCE].to_numpy() == DEFAULT_HELD_OUT_SOURCE)
            & np.isin(self.file_adducts, list(adducts))
        )
        spectra, _ = training_spectra(self.repository, rows, set(), set(), adducts=adducts)
        keyer = ConnectivityKeyer()
        folds = np.array(
            [stable_fold(keyer.key(str(smiles)), FOLD_SEED, FOLDS) for smiles in spectra.structure_smiles]
        )
        return spectra, np.flatnonzero(np.isin(folds, DEVELOPMENT_FOLDS))

    @property
    def wrong(self):
        if self._wrong is None:
            self._wrong = wrong_structure_table(self.data_dir, ISOMER_TABLE, self.spectra)
        return self._wrong

    def with_other_adducts(self, zenodo_known_only: bool = False) -> tuple[TrainingSpectra, np.ndarray]:
        if zenodo_known_only not in self._other:
            if False not in self._other:
                rows, _, _ = (
                    _everything_rows(self.repository, OTHER_ADDUCTS)
                    if self.everything
                    else _allowed_rows(self.repository, OTHER_ADDUCTS)
                )
                other, report = training_spectra(
                    self.repository, rows, self.tuning, self.validation, adducts=OTHER_ADDUCTS
                )
                typer.echo("\n".join(report))
                held_keys = (
                    set()
                    if self.everything
                    else set(self.spectra.structure_keys[self.held_out].astype(str))
                    | set(self.spectra.structure_keys[self.wide_held_out].astype(str))
                )
                joined = joined_training_spectra(self.spectra, other, 0, held_keys)
                if self.everything:
                    trained = np.arange(len(joined.structure_smiles))
                else:
                    known = set(self.spectra.structure_keys.astype(str))
                    new = np.flatnonzero(~pd.Series(joined.structure_keys.astype(str)).isin(known).to_numpy())
                    fresh = SimpleNamespace(
                        structure_smiles=joined.structure_smiles[new], structure_keys=joined.structure_keys[new]
                    )
                    twins = tuning_twin_keys(self.repository, fresh, self.tuning, self.workers)
                    allowed = set(self.spectra.structure_keys[self.trained].astype(str)) | (
                        set(joined.structure_keys[new].astype(str)) - twins
                    )
                    trained = np.flatnonzero(pd.Series(joined.structure_keys.astype(str)).isin(allowed).to_numpy())
                self._other[False] = (joined, trained)
            if zenodo_known_only:
                base_joined, base_trained = self._other[False]
                allowed_keys = set(base_joined.structure_keys[base_trained].astype(str))
                if self.everything:
                    excluded_keys: set[str] = set()
                else:
                    held_keys = set(self.spectra.structure_keys[self.held_out].astype(str)) | set(
                        self.spectra.structure_keys[self.wide_held_out].astype(str)
                    )
                    example_keys = set(self.examples.structure_keys.astype(str)) | set(
                        self.examples_other.structure_keys.astype(str)
                    )
                    excluded_keys = held_keys | self.tuning | self.validation | example_keys
                if allowed_keys & excluded_keys:
                    raise ValueError("allowed training structures overlap held-out, tuning, validation or 250 keys")
                joined_z, trained_z = append_known_only_supplement(
                    self.data_dir,
                    "enveda-zenodo",
                    base_joined,
                    allowed_keys,
                    excluded_keys,
                    len(self.training),
                    everything=self.everything,
                )
                self._other[True] = (joined_z, trained_z)
        return self._other[zenodo_known_only]


def append_known_only_supplement(
    data_dir: Path,
    supplement_name: str,
    base: TrainingSpectra,
    allowed_keys: set[str],
    excluded_keys: set[str],
    row_offset: int,
    everything: bool = False,
) -> tuple[TrainingSpectra, np.ndarray]:
    resolved_dir = data_dir.resolve()
    path = supplement_path(resolved_dir, supplement_name)
    trainable, left_out = trainable_supplement_rows(path, everything)
    supplement_repo = CompetitionDataRepository(resolved_dir, training_file=path)
    supplement_structures = supplement_repo.read_training_structures()
    keys = supplement_structures[STRUCTURE_KEY].to_numpy().astype(str)
    trainable_keys = keys[trainable]
    allowed_mask = pd.Series(trainable_keys).isin(allowed_keys).to_numpy()
    excluded_mask = pd.Series(trainable_keys).isin(excluded_keys).to_numpy()
    kept_rows = trainable[allowed_mask & ~excluded_mask]
    if len(kept_rows) == 0:
        trained = np.flatnonzero(pd.Series(base.structure_keys.astype(str)).isin(allowed_keys).to_numpy())
        return base, trained
    supplement_sp, report = training_spectra(
        supplement_repo, kept_rows, set(), set(), adducts=tuple(CHARGE_CARRIER)
    )
    added_keys = set(supplement_sp.structure_keys.astype(str))
    if added_keys & excluded_keys:
        raise ValueError(f"supplement {supplement_name} leaked {len(added_keys & excluded_keys)} excluded keys")
    if not added_keys.issubset(allowed_keys):
        raise ValueError(
            f"supplement {supplement_name} tried to add {len(added_keys - allowed_keys)} unseen structures"
        )
    joined = joined_training_spectra(base, supplement_sp, row_offset, excluded_keys)
    if set(joined.structure_keys.astype(str)) != set(base.structure_keys.astype(str)):
        raise ValueError(f"supplement {supplement_name} changed the structure roster")
    trained = np.flatnonzero(pd.Series(joined.structure_keys.astype(str)).isin(allowed_keys).to_numpy())
    typer.echo(
        f"Supplement {supplement_name} (known-only): {len(supplement_sp.rows)} spectra of "
        f"{len(supplement_sp.structure_keys)} allowed training structures added "
        f"(left out {left_out['left_out_held']} held, {int((~allowed_mask).sum())} unseen/non-allowed; "
        f"0 new structures added)"
    )
    typer.echo("\n".join(report))
    return joined, trained


def structure_chemistry_domains(data_dir: Path, training: pd.DataFrame, structure_keys: np.ndarray) -> np.ndarray:
    """The chemistry domain of each of `structure_keys` by the shared rule (`src/spectra/chemistry_domain.py`), read
    from every spectrum of the training file (`training`: one row a spectrum, its key and its source): a natural
    product when the key is in COCONUT or LOTUS, else the organizer's when the structure has an `enveda-180`
    spectrum of any adduct, else other public."""
    natural = NaturalProductKeysRepository(data_dir).load().keys()
    found = structure_domains(
        training[STRUCTURE_KEY].to_numpy(), training[SOURCE].to_numpy(), natural, ORGANIZER_SOURCES
    )
    return np.array([found[str(key)].value for key in structure_keys], dtype=object)


class ReadSet:
    """A held-out set as rows, each row's structure, and the readouts a structure counts in."""

    def __init__(self, batches: HeldOutBatches, readouts: dict[int, tuple[str, ...]]):
        self.batches = batches
        self.readouts = readouts


def scan_batches(builder: ExampleBuilder, structures: np.ndarray) -> HeldOutBatches:
    """Every scan of `structures` as a row of its own (the true structure alone), in batches of at most
    `HELD_OUT_BATCH` rows and that many times `MAX_FRAGMENTS` padded fragments, the small structures first."""
    rows: list[ExampleRow] = []
    rng = np.random.default_rng(0)
    for structure in (int(s) for s in structures):
        for spectrum in builder._spectra_of(structure):
            rows += builder.examples([structure], rng, {structure: int(spectrum)})
    rows.sort(key=lambda row: row.features.fragments.fragment_count)
    batches: list[list[ExampleRow]] = []
    for row in rows:
        count = row.features.fragments.fragment_count
        full = batches and (
            len(batches[-1]) == HELD_OUT_BATCH or (len(batches[-1]) + 1) * count > HELD_OUT_BATCH * MAX_FRAGMENTS
        )
        if not batches or full:
            batches.append([])
        batches[-1].append(row.model_copy(update={"group": len(batches[-1])}))
    return HeldOutBatches(batches)


class SweepRunner:
    """Trains contenders and reads them, one at a time on `device`."""

    def __init__(
        self,
        data: SweepData,
        folder: Path,
        device: torch.device,
        workers: int,
        code: str,
        schedule_steps: int = SWEEP_STEPS,
        warmup_steps: int = SWEEP_WARMUP,
        keep_steps: tuple[int, ...] = (),
    ):
        """`schedule_steps` and `warmup_steps` are the one schedule of every contender in `folder`: the sweep's 25,000
        and 200, or a long run's own (its readings are then the round `long`). At each of `keep_steps` (steps a
        contender is read at) its checkpoint stays as `checkpoint-<step>.pt` with its scores, where `checkpoint.pt`
        is written over at the next reading."""
        self.data = data
        self.folder = folder
        self.device = device
        self.workers = workers
        self.code = code
        self.schedule = {"steps": schedule_steps, "warmup_steps": warmup_steps}
        self.keep_steps = keep_steps
        self._read_sets: dict[tuple[str, ...], dict[str, ReadSet]] = {}
        self._stop = False
        self._written: set[tuple[str, int]] | None = None

    # ---- what a contender is read on --------------------------------------------------------------------------------

    def read_sets(self, config: FragmentGeneratorConfig) -> dict[str, ReadSet]:
        """The held-out sets under the contender's channels: the seed-17 structures on their one spectrum (overall
        and by domain), and the 250's scans of the development folds. Made once a vocabulary."""
        losses = config.channel_losses
        if losses not in self._read_sets:
            data = self.data
            held = held_out_batches(
                ExampleBuilder(data.spectra, config, MatchConfig(), MAX_FRAGMENTS),
                data.held_out,
                HELD_OUT_BATCH,
                HELD_OUT_SEED,
            )
            builder = ExampleBuilder(data.spectra, config, MatchConfig(), MAX_FRAGMENTS)
            wide = held_out_batches(builder, data.wide_held_out, HELD_OUT_BATCH, HELD_OUT_SEED)

            def readouts(structure: int) -> tuple[str, ...]:
                domain = str(data.domains[structure])
                return (OVERALL, domain, NATURAL_WIDE) if domain == NATURAL else (OVERALL, domain)

            sets = {
                "held-out": ReadSet(held, {int(s): readouts(int(s)) for s in data.held_out}),
                "held-out-wide": ReadSet(wide, {int(s): (NATURAL_WIDE,) for s in data.wide_held_out}),
            }
            for name, spectra, structures in (
                (EXAMPLES, data.examples, data.example_structures),
                (EXAMPLES_OTHER, data.examples_other, data.example_other_structures),
            ):
                builder = ExampleBuilder(spectra, config, MatchConfig(), UNLIMITED_FRAGMENTS)
                sets[name] = ReadSet(scan_batches(builder, structures), {int(s): (name,) for s in structures})
            self._read_sets[losses] = sets
        return self._read_sets[losses]

    def read(self, trainer: FragmentGeneratorTrainer, sets: dict[str, ReadSet]) -> tuple[dict, dict, dict, float]:
        """Each readout's mean match over its structures (a structure's scans averaged first), how many structures,
        each structure's score by set, and the milliseconds a candidate row."""
        match: dict[str, list[float]] = {}
        scores: dict[str, dict[int, float]] = {}
        seconds, rows = 0.0, 0
        for name, read_set in sets.items():
            by_structure: dict[int, list[float]] = {}
            for batch, structures in zip(read_set.batches, read_set.batches.group_structures, strict=True):
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                started = time.perf_counter()
                found = trainer.match_of(batch).float().cpu().numpy()
                seconds += time.perf_counter() - started
                rows += len(found)
                for structure, score in zip(structures.tolist(), found.tolist(), strict=True):
                    by_structure.setdefault(structure, []).append(score)
            scores[name] = {structure: float(np.mean(values)) for structure, values in by_structure.items()}
            for structure, score in scores[name].items():
                for readout in read_set.readouts[structure]:
                    match.setdefault(readout, []).append(score)
        return (
            {readout: float(np.mean(values)) for readout, values in match.items()},
            {readout: len(values) for readout, values in match.items()},
            scores,
            1000.0 * seconds / max(rows, 1),
        )

    # ---- a contender's batches --------------------------------------------------------------------------------------

    def stream(
        self, contender: Contender, config: FragmentGeneratorConfig
    ) -> tuple[ExampleBuilder, np.ndarray, dict]:
        """The contender's builder, the structures it draws from and the stream's options."""
        data, change = self.data, contender.stream
        spectra, trained, sources = data.spectra, data.trained, data.sources
        if change.other_adducts:
            spectra, trained = data.with_other_adducts(zenodo_known_only=change.zenodo_known_only)
            sources = None
        spectrum_weights = None
        if change.tof_weight != 1.0:
            kinds = spectra.conditions[:, : len(INSTRUMENT_KINDS)].argmax(axis=1)
            tof = np.isin(kinds, [INSTRUMENT_KINDS.index(kind) for kind in TOF_KINDS])
            spectrum_weights = np.where(tof, change.tof_weight, 1.0)
        ranked = contender.rank_weight is not None
        quota = contender.training_config().wrong_structures
        builder = ExampleBuilder(
            spectra,
            config,
            MatchConfig(),
            MAX_FRAGMENTS,
            data.wrong if ranked else None,
            (quota.library, quota.pubchem_drawn, quota.coconut, quota.edits) if ranked else (),
            spectrum_weights=spectrum_weights,
            with_peak_mzs=True,
        )
        return builder, trained, {"structure_shares": self.structure_shares(change, spectra, trained, sources)}

    def structure_shares(self, change, spectra: TrainingSpectra, trained: np.ndarray, sources) -> np.ndarray | None:
        """The share of the draw each training structure gets, None for the uniform draw."""
        if not (change.domain_shares or change.by_spectrum or change.dual_weight != 1.0):
            return None
        weights = np.ones(len(trained))
        if change.by_spectrum:
            weights *= np.bincount(spectra.structure_codes, minlength=len(spectra.structure_keys))[trained]
        if change.dual_weight != 1.0:
            organizer = np.zeros(len(spectra.structure_keys), dtype=bool)
            public = np.zeros(len(spectra.structure_keys), dtype=bool)
            organizer[spectra.structure_codes[np.isin(sources, ORGANIZER_SOURCES)]] = True
            public[spectra.structure_codes[~np.isin(sources, ORGANIZER_SOURCES)]] = True
            weights[(organizer & public)[trained]] *= change.dual_weight
        if change.domain_shares:
            if spectra is self.data.spectra:
                domains = self.data.domains[trained]
            else:
                key = id(spectra)
                if key not in self.data._domains_by_spectra:
                    self.data._domains_by_spectra[key] = structure_chemistry_domains(
                        self.data.data_dir, self.data.training, spectra.structure_keys
                    )
                domains = self.data._domains_by_spectra[key][trained]
            for domain, share in change.domain_shares.items():
                members = domains == domain
                weights[members] *= share / weights[members].sum()
        return weights / weights.sum()

    def live(
        self, builder: ExampleBuilder, trained: np.ndarray, contender: Contender, first_step: int, options: dict
    ):
        return iter(
            torch.utils.data.DataLoader(
                ExampleStream(builder, trained, contender.batch_size, contender.stream_seed, first_step, **options),
                batch_size=None,
                num_workers=self.workers,
                persistent_workers=True,
                prefetch_factor=2,
                pin_memory=self.device.type == "cuda",
            )
        )

    def replay_folder(self) -> Path:
        return self.folder / "batches" / "shared"

    def make_replay(self, steps: int) -> None:
        """Stream 17's first `steps` batches under the control's draw, made once and kept on disk for every
        network-only contender; batches already there are kept and the rest are made after them."""
        folder = self.replay_folder()
        folder.mkdir(parents=True, exist_ok=True)
        held = self.replayed_steps()
        if held < steps:
            control = next(c for c in CONTENDERS if c.stream_key == "shared")
            builder, trained, options = self.stream(control, control.generator_config())
            batches = self.live(builder, trained, control, held, options)
            started = time.perf_counter()
            for step in range(held + 1, steps + 1):
                temporary = folder / f"batch-{step:05d}.tmp"
                torch.save(next(batches), temporary)
                os.replace(temporary, folder / f"batch-{step:05d}.pt")
            del batches
            typer.echo(f"made the shared batches {held + 1} to {steps} in {time.perf_counter() - started:.0f} s")

    def replayed_steps(self) -> int:
        """How many of stream 17's first batches are on disk, counted from step 1 without a gap."""
        step = 0
        while (self.replay_folder() / f"batch-{step + 1:05d}.pt").exists():
            step += 1
        return step

    def batches(
        self, contender: Contender, config: FragmentGeneratorConfig, first_step: int, to_step: int
    ) -> Iterator:
        """The batches of the steps after `first_step` up to `to_step`: the shared ones replayed from disk as far as
        they are kept, the rest made by the loader."""
        # The kept batches are the control's draw without the held-out structures: never a refit on everything's.
        replayed = contender.stream_key == "shared" and not self.data.everything
        last = min(to_step, self.replayed_steps()) if replayed else first_step
        if first_step < last:
            paths = [self.replay_folder() / f"batch-{step:05d}.pt" for step in range(first_step + 1, last + 1)]
            yield from torch.utils.data.DataLoader(
                ReplayedBatches(paths), batch_size=None, num_workers=REPLAY_WORKERS, prefetch_factor=4
            )
            first_step = last
        if first_step < to_step:
            builder, trained, options = self.stream(contender, config)
            yield from self.live(builder, trained, contender, first_step, options)

    # ---- one contender ----------------------------------------------------------------------------------------------

    def run(self, contender: Contender, to_step: int) -> ContenderResult | None:
        """Train `contender` on from its checkpoint to `to_step`, reading it on the way; None when asked to stop
        before the end (the contender then starts again from its last checkpoint)."""
        folder = self.folder / contender.name
        folder.mkdir(parents=True, exist_ok=True)
        config, training = contender.generator_config(), contender.training_config(**self.schedule)
        torch.manual_seed(contender.seed)
        network = FragmentGeneratorNetwork(GraphEncoderNetwork(config.graph), config)
        trainer = FragmentGeneratorTrainer(
            TrainingCheckpointRepository(folder / "unused"), network, training, self.device
        )
        network.to(self.device)
        optimizer = torch.optim.AdamW(
            network.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay
        )
        first_step, readings, train_seconds, steps_timed = 0, [], 0.0, 0
        checkpoint_path = folder / "checkpoint.pt"
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if checkpoint.get("schedule", {"steps": SWEEP_STEPS, "warmup_steps": SWEEP_WARMUP}) != self.schedule:
                raise ValueError(f"{contender.name}'s checkpoint was trained under another schedule")
            if bool(checkpoint.get(EVERYTHING)) != self.data.everything:
                raise ValueError(f"{contender.name}'s checkpoint was trained on other structures (--everything)")
            network.load_state_dict(checkpoint["network_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            torch.set_rng_state(checkpoint["torch_rng"])
            if self.device.type == "cuda" and checkpoint.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
            first_step = int(checkpoint["step"])
            readings = [SweepReading.model_validate(r) for r in checkpoint["readings"]]
            train_seconds, steps_timed = float(checkpoint["train_seconds"]), int(checkpoint["steps_timed"])
        if first_step >= to_step:
            return ContenderResult.model_validate_json((folder / "result.json").read_text())
        # A refit on everything has nothing held out to be read on: its readings keep the training loss alone.
        sets = {} if self.data.everything else self.read_sets(config)
        # The rung's last step is always read, also when it is not one of the schedule's (a short trial run).
        read_at = {*reading_steps(to_step), to_step}
        parameters = sum(p.numel() for p in network.parameters())
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        spec_window, rank_window, prediction_ms, scores = [], [], 0.0, {}
        batches = self.batches(contender, config, first_step, to_step)
        for step in range(first_step + 1, to_step + 1):
            batch = next(batches)
            for group in optimizer.param_groups:
                group["lr"] = trainer.learning_rate(step)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            step_started = time.perf_counter()
            spec_loss, rank_loss = trainer.train_step(step, batch, optimizer)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            train_seconds += time.perf_counter() - step_started
            steps_timed += 1
            spec_window.append(spec_loss)
            if rank_loss is not None:
                rank_window.append(rank_loss)
            if step in read_at:
                match, structures, scores, prediction_ms = self.read(trainer, sets)
                readings.append(
                    SweepReading(
                        step=step,
                        training_loss=float(np.mean(spec_window)),
                        training_rank_loss=float(np.mean(rank_window)) if rank_window else None,
                        match=match,
                        structures=structures,
                        seconds=time.perf_counter() - started,
                    )
                )
                spec_window, rank_window = [], []
                if sets:
                    self.append_curve(contender, readings[-1], parameters, train_seconds / steps_timed)
                # Every reading is a place to go on from: a laptop suspends, a card is asked for.
                result = ContenderResult(
                    name=contender.name,
                    step=step,
                    parameters=parameters,
                    seconds_a_step=train_seconds / steps_timed,
                    peak_memory_gb=torch.cuda.max_memory_allocated() / 2**30 if self.device.type == "cuda" else 0.0,
                    prediction_ms=prediction_ms,
                    readings=tuple(readings),
                )
                self._kept(folder, contender, step, network, optimizer, result, train_seconds, steps_timed)
                if sets and (step == to_step or step in RUNGS or step in self.keep_steps):
                    np.savez(
                        folder / f"scores-{step:06d}.npz",
                        **{
                            f"{name}-{part}": np.array(
                                list(values.keys() if part == "structures" else values.values())
                            )
                            for name, values in scores.items()
                            for part in ("structures", "match")
                        },
                    )
            if step % 25 == 0 and step < to_step and self.stop_requested():
                del batches
                return None
        del batches
        return result

    def _kept(self, folder, contender, step, network, optimizer, result, train_seconds, steps_timed) -> None:
        """The contender's checkpoint and result at a reading, each written beside the old one and renamed."""
        temporary = folder / "checkpoint.tmp"
        torch.save(
            {
                "step": step,
                "contender": contender.model_dump(mode="json"),
                "schedule": self.schedule,
                EVERYTHING: self.data.everything,
                "code": self.code,
                "machine": MACHINE,
                "network_state": {k: v.detach().cpu() for k, v in network.state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
                "readings": [reading.model_dump(mode="json") for reading in result.readings],
                "train_seconds": train_seconds,
                "steps_timed": steps_timed,
            },
            temporary,
        )
        os.replace(temporary, folder / "checkpoint.pt")
        if step in self.keep_steps:
            shutil.copyfile(folder / "checkpoint.pt", temporary)
            os.replace(temporary, folder / kept_checkpoint(step))
        (folder / "result.json").write_text(result.model_dump_json(indent=1))

    def write_contenders(self) -> None:
        """`contenders.json`, once: every registered contender with its settings and its reason; written again only
        when contenders were registered since (the joins after a rung)."""
        path = self.folder / CONTENDERS_FILE
        if path.exists():
            listed = {row["contender"] for row in json.loads(path.read_text())["contenders"]}
            if listed >= {contender.name for contender in CONTENDERS}:
                return
        rows = [
            {
                "contender": contender.name,
                "family": contender.family,
                "label": contender.change,
                "reason": contender.reason,
                "is_control": contender.control,
                "seed": contender.seed,
                "stream_seed": contender.stream_seed,
                "batches": contender.stream_key,
                "network": contender.generator_config().model_dump(mode="json"),
                "training": contender.training_config().model_dump(mode="json"),
                "stream": contender.stream.model_dump(mode="json"),
            }
            for contender in CONTENDERS
        ]
        path.write_text(json.dumps({"sweep": self.folder.name, "entry": ENTRY, "contenders": rows}, indent=1))

    def append_curve(
        self, contender: Contender, reading: SweepReading, parameters: int, seconds_a_step: float
    ) -> None:
        """One line of `curves.jsonl` for a reading, flushed; a reading already written (a contender started again
        from its checkpoint) is not written twice."""
        path = self.folder / CURVES_FILE
        if self._written is None:
            self._written = set()
            if path.exists():
                for line in path.read_text().splitlines():
                    row = json.loads(line)
                    self._written.add((row["contender"], row["step"]))
        if (contender.name, reading.step) in self._written:
            return
        row = {
            "sweep": self.folder.name,
            "round": LONG_ROUND
            if self.schedule["steps"] != SWEEP_STEPS
            else next((name for end, name in ROUNDS if reading.step <= end), LONG_ROUND),
            "contender": contender.name,
            "family": contender.family,
            "label": contender.change,
            "seed": contender.seed,
            "is_control": contender.control,
            "step": reading.step,
            "training_loss": reading.training_loss,
            "held_out_match": reading.match[OVERALL],
            "held_out_match_by_domain": {
                **{domain: reading.match.get(domain) for domain in (NATURAL, "organizer", "other-public")},
                NATURAL_WIDE: reading.match.get(NATURAL_WIDE),
                CONTRACT_EXAMPLES: reading.match.get(EXAMPLES),
            },
            "seconds_per_step": seconds_a_step,
            "parameters": parameters,
            "machine": MACHINE,
        }
        with path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._written.add((contender.name, reading.step))

    def stop_requested(self) -> bool:
        return self._stop or (self.folder / STOP_FILE).exists()

    def on_sigterm(self, signum, frame) -> None:
        self._stop = True


def kept_checkpoint(step: int) -> str:
    """The file of a contender's checkpoint kept at `step` (`--keep-steps`)."""
    return f"checkpoint-{step:06d}.pt"


class ReplayedBatches(torch.utils.data.Dataset):
    """Batches kept on disk, read in order."""

    def __init__(self, paths: list[Path]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        return torch.load(self.paths[index], weights_only=False)


def _folder(app_settings: AppSettings, sweep: str) -> Path:
    return app_settings.data_dir / SWEEPS_DIR / sweep


SWEEP_HELP = "The sweep's name: its folder under data/forward/sweeps/."


def _chosen(only: str | None) -> list[Contender]:
    if only is None:
        return list(FIRST_RUNG)
    by_name = {contender.name: contender for contender in CONTENDERS}
    missing = [name for name in only.split(",") if name not in by_name]
    if missing:
        raise typer.BadParameter(f"no contender {', '.join(missing)}")
    return [by_name[name] for name in only.split(",")]


@app.command()
def run(
    ctx: typer.Context,
    to_step: Annotated[int, typer.Option(min=1, help="The step every chosen contender is trained to (a rung).")] = (
        RUNGS[0]
    ),
    only: Annotated[
        str | None, typer.Option(help="Contenders by name, comma-separated; every registered one by default.")
    ] = None,
    workers: Annotated[int, typer.Option(min=1, help="Loader processes that make the batches.")] = 10,
    sweep: Annotated[str, typer.Option(help=SWEEP_HELP)] = DEFAULT_SWEEP,
    replay_steps: Annotated[
        int,
        typer.Option(
            min=0,
            help="Stream 17's batches up to this step are kept on disk (about 15 MB each) and replayed to every "
            "network-only contender; later steps come from the loader.",
        ),
    ] = RUNGS[0],
    schedule_steps: Annotated[
        int, typer.Option(min=1, help="The cosine's length: the sweep's 25,000, or a long run's own.")
    ] = SWEEP_STEPS,
    warmup_steps: Annotated[int, typer.Option(min=0, help="Steps of rising learning rate.")] = SWEEP_WARMUP,
    seed: Annotated[
        int | None,
        typer.Option(
            help="Train the chosen contenders at this seed of weights and stream instead of their own, each under "
            "the name CONTENDER-sSEED (a long run's second seed)."
        ),
    ] = None,
    keep_steps: Annotated[
        str | None,
        typer.Option(
            help="Steps, comma-separated, at which a contender's checkpoint stays on disk as checkpoint-STEP.pt "
            "(`forward snapshot --from sweep:SWEEP/CONTENDER@STEP` stores one as a generator); each must be a step "
            "the contender is read at. Example: 25000,50000,100000 for a long run."
        ),
    ] = None,
    everything: Annotated[
        bool,
        typer.Option(
            help="Train the chosen contenders on every structure, the validation and tuning ones included, with "
            "nothing held out and nothing read, each under the name CONTENDER-everything: networks for Kaggle only. "
            "`forward snapshot` stores one as trained on everything, and every local score refuses it."
        ),
    ] = False,
    resume: Annotated[
        bool, typer.Option(help="Accepted for the queue's restart; the sweep always goes on.")
    ] = False,
) -> None:
    app_settings: AppSettings = ctx.obj
    kept = tuple(int(step) for step in keep_steps.split(",")) if keep_steps else ()
    if unread := sorted(set(kept) - set(reading_steps(to_step))):
        raise typer.BadParameter(f"--keep-steps {unread} are not steps a contender is read at up to {to_step}")
    folder = _folder(app_settings, sweep)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STOP_FILE).unlink(missing_ok=True)
    chosen = _chosen(only)
    if seed is not None:
        chosen = [
            found.model_copy(update={"name": f"{found.name}-s{seed}", "seed": seed, "stream_seed": seed})
            for found in chosen
        ]
    if everything:
        chosen = [found.model_copy(update={"name": f"{found.name}-{EVERYTHING}"}) for found in chosen]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    data = SweepData(app_settings, workers, everything)
    code = code_version(Path(__file__).resolve().parent.parent)
    runner = SweepRunner(data, folder, device, workers, code, schedule_steps, warmup_steps, kept)
    signal.signal(signal.SIGTERM, runner.on_sigterm)
    runner.write_contenders()
    typer.echo(f"data read in {time.perf_counter() - started:.0f} s; {len(chosen)} contenders to step {to_step}")
    if not everything and any(contender.stream_key == "shared" for contender in chosen):
        runner.make_replay(replay_steps)
    failed = []
    for position, contender in enumerate(chosen, start=1):
        contender_started = time.perf_counter()
        try:
            result = runner.run(contender, to_step)
        except Exception as error:  # One contender's fault (a card out of memory) must not end the sweep.
            logger.exception("contender %s failed", contender.name)
            (folder / contender.name / "failed.txt").write_text(f"to step {to_step}: {error!r}\n")
            failed.append(contender.name)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        if result is None:
            typer.echo(f"stopped in {contender.name}: the sweep goes on from there")
            raise typer.Exit(RESUME_EXIT_CODE)
        last = result.readings[-1]
        typer.echo(
            f"[{position}/{len(chosen)}] {contender.name} at step {result.step}: {result.parameters / 1e6:.1f}M "
            f"parameters, {result.seconds_a_step * 1000:.0f} ms a step, {result.peak_memory_gb:.1f} GiB, "
            f"{result.prediction_ms:.2f} ms a candidate, training loss {last.training_loss:.4f} "
            f"({time.perf_counter() - contender_started:.0f} s)"
        )
        if runner.stop_requested():
            typer.echo("stopped between contenders: the sweep goes on with the next")
            raise typer.Exit(RESUME_EXIT_CODE)
    typer.echo(f"Sweep to step {to_step} done in {time.perf_counter() - started:.0f} s: {folder}")
    if failed:
        typer.echo(f"Failed and left out: {', '.join(failed)}")
        raise typer.Exit(1)


@app.callback()
def fg_sweep(ctx: typer.Context) -> None:
    ctx.obj = AppSettings()


if __name__ == "__main__":
    configure_logging(AppSettings().log_level)
    app()
