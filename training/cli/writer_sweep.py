"""CASMI writer sweep."""

import gc
import hashlib
import json
import logging
import resource
import shutil
import signal
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import torch
import typer

from cli.b_panel import _fingerprint_roles
from cli.decoder import (
    HOLD_OUT_PROCESSES,
    default_device,
    described,
    phase_b_inputs,
    prior_writer_state,
    simulated_pairs,
)
from src.candidates.structure_table import structure_table
from src.chem.adduct import TEST_ADDUCTS
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.mass import exact_mass
from src.common.code_version import code_version
from src.common.datamodels import FrozenModel

RESUME_EXIT_CODE = 75
from src.common.log import configure_logging
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.common.settings import AppSettings
from src.decoder.conditioning import ConditioningReader, CosineCalibration, frozen_readers
from src.decoder.datamodels import DecoderMeasurement, DecoderTrainingConfig, StructureDecoderConfig
from src.decoder.held_curve import HeldRows, cell_readings, held_nats
from src.decoder.network import StructureDecoderNetwork
from src.decoder.reader_trainer import MEASURED_DOMAINS, GroupedDecoderTrainer, MeasuredPairs
from src.decoder.repository.structure_corpus_repository import GROUPS as CORPUS_GROUPS_KEY
from src.decoder.repository.structure_corpus_repository import StructureCorpusRepository
from src.decoder.repository.structure_decoder_repository import CONDITIONERS_KEY, StructureDecoderRepository
from src.decoder.structure_tokens import BUDGET_ELEMENTS, StructureVocabulary
from src.decoder.sweep import (
    ALL,
    CONDITIONING_NETWORKS,
    CONTENDERS,
    DROPPED,
    EXAMPLES,
    PRIOR,
    READ_EVERY,
    RECIPE_STEPS,
    RECIPE_WARMUP,
    RUNGS,
    STORE,
    SWEEP_STEPS,
    SWEEP_WARMUP,
    CellReading,
    Contender,
    ContenderResult,
    SweepReading,
)
from src.decoder.trainer import readable_structures
from src.evaluation.b_panel import Stage, panel_fold, panel_stage
from src.evaluation.decoder_panels import reading_rows
from src.evaluation.validation_split import DEFAULT_HELD_OUT_SOURCE, ORGANIZER_SOURCES, structures_keyed_as
from src.forward.repository.synthetic_record_repository import SyntheticRecordRepository
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.repository.training_rows_repository import TrainingRowsRepository
from src.round_trip_encoder.scorer import RoundTripScorer
from src.round_trip_encoder.training_overlap import ReadTrueStructure, met_structures
from src.spectra.acquisition import condition_matrix
from src.spectra.chemistry_domain import structure_domains
from src.spectra.peak_arrays import training_peak_arrays
from src.spectra.repository.competition_data_repository import (
    ACQUISITION_COLUMNS,
    COLLISION_ENERGIES,
    ENERGY_UNIT,
    INSTRUMENT,
    SMILES,
    SOURCE,
    STRUCTURE_KEY,
    CompetitionDataRepository,
)
from src.spectra.repository.natural_product_keys_repository import NaturalProductKeysRepository

logger = logging.getLogger(__name__)
app = typer.Typer(add_completion=False, no_args_is_help=True)

ENTRY = "EXP-writer-sweep"
SWEEPS_DIR = Path("decoder") / "sweeps"
DEFAULT_SWEEP = "writer-sweep-s1"
LONG_SUFFIX = "-long"
CURVES_FILE, CONTENDERS_FILE = "curves.jsonl", "contenders.json"
LEAKS_FILE, CALIBRATION_FILE, STOP_FILE = "leaks.json", "calibration.json", "STOP"
# `rte4-cal`'s two cosine distributions as arrays, which a refit on everything reuses (`twin_calibration`).
CALIBRATION_ARRAYS = "calibration.npz"
# A held tuning structure's spectra read, at most this many of each source (`reading_rows`).
PER_SOURCE = 2
# The measured training spectra whose in-sample cosine to their structure's z' calibrates `rte4-cal`.
CALIBRATION_SAMPLE, CALIBRATION_SEED = 20_000, 20261208
# The frozen networks a conditioning stream reads, and the one each started from (`initialized_from`).
PARENT = "pt-fp"
# A long run reads its curve every this many steps and keeps its weights at its last.
LONG_READ_EVERY = 5_000
# The prefix of a long run's stored decoder.
LONG_PREFIX = "ws-"

# on everything, with the conditioning networks' twins trained on everything, stored as `ws-NAME-everything` and never
# scored locally. The twins are those B serves: `rte-1b-all-everything` for the encoder and `pt-fp-sep-all` for the

EVERYTHING_SUFFIX = "-everything"
EVERYTHING_STORE = "fg-r1-np-everything__test-v1__wr1"
# `rtr-s1b-sim` has no refit on everything: the natural-product stream reads it in the twin and the refit alike, so on

EVERYTHING_TWINS = {"rte": "rte-1b-all-everything", "fp": "pt-fp-sep-all", "nat": "rtr-s1b-sim"}


def _folder(app_settings: AppSettings, sweep: str) -> Path:
    return app_settings.data_dir / SWEEPS_DIR / sweep


def memory_peak_gb() -> float:
    """The most memory this process's cgroup has held, in GB: the queue's scope with every worker in it, which is what
    a job's booking caps (`memory.peak`); the process's own largest resident set where the cgroup does not say."""
    try:
        group = Path("/proc/self/cgroup").read_text().strip().split(":", 2)[2]
        return int((Path("/sys/fs/cgroup") / group.lstrip("/") / "memory.peak").read_text()) / 1e9
    except (OSError, IndexError, ValueError):
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9


def _round(step: int, long: bool) -> str:
    if long:
        return "long"
    return next((f"{end // 1000}k" for end in RUNGS if step <= end), "beyond")


# ---- the data every contender reads -----------------------------------------------------------------------------


def base_config(decoders: StructureDecoderRepository) -> StructureDecoderConfig:
    """Phase B's decoder from the prior, as `decoder train` makes it for `r4-50`'s recipe: one spectrum a reading,
    its origin read, nothing else."""
    return decoders.network_config(PRIOR).model_copy(
        update={
            "spectra_per_reading": 1,
            "peak_condition_features": 0,
            "name_features": 0,
            "fingerprint_bits": 0,
            "cross_attention_gate": False,
            "reads_origin": True,
        }
    )


def chemistry_domain_codes(data_dir: Path, training: pd.DataFrame, keys: np.ndarray) -> np.ndarray:
    """Each of `keys`' chemistry domain as its place in `MEASURED_DOMAINS`, by the shared rule read from every spectrum
    of the training file."""
    natural = NaturalProductKeysRepository(data_dir).load().keys()
    found = structure_domains(
        training[STRUCTURE_KEY].to_numpy(), training[SOURCE].to_numpy(), natural, ORGANIZER_SOURCES
    )
    return np.array([MEASURED_DOMAINS.index(found[str(key)].value) for key in keys], dtype=np.int8)


def ions_of(masses: np.ndarray, adducts: Sequence[str]) -> np.ndarray:
    """The ion m/z of each formula's exact mass under its adduct (0 where the mass is unknown)."""
    masses = np.asarray(masses, dtype=np.float64)
    ions = np.zeros(len(masses), dtype=np.float64)
    adducts = np.asarray(adducts, dtype=object)
    for adduct in set(adducts.tolist()):
        rows = adducts == adduct
        ions[rows] = TEST_ADDUCTS[adduct].precursor_mz(masses[rows])
    return np.nan_to_num(ions, nan=0.0)


def masses_of(smiles: Sequence[str]) -> np.ndarray:
    """Each structure's exact mass (NaN where RDKit can't read it)."""
    return np.array([exact_mass(one) or np.nan for one in smiles], dtype=np.float64)


def _tokens(network_config: StructureDecoderConfig, smiles: list[str]) -> tuple[np.ndarray, ...]:
    """Each structure's tokens, heavy atoms and hydrogens in the decoder's vocabulary, as `decoder train` makes them,
    and whether it can be read."""
    descriptions = described(smiles)
    readable = readable_structures(descriptions, network_config.max_tokens, network_config.vocabulary)
    vocabulary = StructureVocabulary(network_config.vocabulary)
    tokens = np.zeros((len(smiles), network_config.max_tokens + 2), dtype=np.int16)
    heavy_atoms = np.zeros((len(smiles), len(BUDGET_ELEMENTS) + 1), dtype=np.int16)
    hydrogens = np.zeros(len(smiles), dtype=np.int16)
    for row in np.flatnonzero(readable):
        numbers = vocabulary.numbers(descriptions[row])
        tokens[row, : len(numbers)] = numbers
        heavy_atoms[row], hydrogens[row] = descriptions[row].heavy_atoms, descriptions[row].hydrogens
    return tokens, heavy_atoms, hydrogens, readable


class DataExtras(FrozenModel):
    """What batch B's contenders read beyond the control's data: each measured spectrum's acquisition numbers
    (`pcond`, `multi4`) and each structure's fingerprint bits for the reader's fingerprint head (`fph`)."""

    peak_conditions: bool = False
    fingerprint_bits: int = 0


def data_extras(contenders: Sequence[Contender]) -> DataExtras:
    """The extras the contenders of one run need, read once for all of them (a contender without them ignores them)."""
    return DataExtras(
        peak_conditions=any(found.network.get("peak_condition_features") for found in contenders),
        fingerprint_bits=max((found.network.get("fingerprint_bits", 0) for found in contenders), default=0),
    )


class SweepData:
    """What every contender of one reading width reads: phase B's inputs (the measured pairs, the corpus), the
    simulated records of each store, the held-out rows of the curve, and the arrays the sweep's settings read."""

    def __init__(
        self,
        app_settings: AppSettings,
        network_config: StructureDecoderConfig,
        exposed: set[str],
        stand_in: str | None = None,
        workers: int = HOLD_OUT_PROCESSES,
        everything: bool = False,
        extras: "DataExtras | None" = None,
    ):
        """`stand_in`: a dry run's store read in place of the control's before the control's exists; never in a run
        whose readings are quoted. `workers`: the processes that find a store's held-out records (a CPU job beside
        others' runs takes at most 4). `everything`: a refit's data, the tuning structures drawn too and the store of
        the generator trained on everything; it has no held-out curve. `extras`: what batch B's contenders read beyond
        the control's data (`data_extras`)."""
        started = time.perf_counter()
        self.extras = extras or DataExtras()
        self.workers = workers
        self.everything = everything
        self.app_settings = app_settings
        self.network_config = network_config
        data = app_settings.data_dir
        decoders = StructureDecoderRepository(data)
        self.corpus_name = decoders.prior(PRIOR)["corpus"]
        self.corpora = StructureCorpusRepository(data)
        self.records = SyntheticRecordRepository(data)
        self.stand_in = stand_in
        self.inputs = phase_b_inputs(
            app_settings,
            network_config,
            everything,
            DEFAULT_HELD_OUT_SOURCE,
            started,
            self.corpora,
            self.corpus_name,
            draw_empty_spectra=True,
            with_questions=False,
            peak_conditions=self.extras.peak_conditions,
            fingerprint_bits=self.extras.fingerprint_bits,
        )
        inputs = self.inputs
        self._simulated: dict = {}
        arrays = inputs.pairs.peak_arrays
        adducts = np.asarray(network_config.adducts, dtype=object)[arrays.adduct_codes]
        masses = masses_of(list(inputs.structure_smiles))
        self.pairs: MeasuredPairs = inputs.pairs.model_copy(
            update={
                "domains": chemistry_domain_codes(data, inputs.training_structures, inputs.structure_keys),
                "formula_ion_mzs": ions_of(masses[inputs.structure_codes], adducts.tolist()),
            }
        )
        self.held = None if everything else self._held_rows(exposed)
        typer.echo(
            f"The sweep's data for {network_config.preprocessing.max_peaks} peaks a spectrum, in "
            f"{time.perf_counter() - started:.0f} s: {len(self.pairs.drawable)} measured structures drawn "
            f"(by domain {np.bincount(self.pairs.domains[self.pairs.drawable], minlength=3).tolist()}); the curve "
            + (
                "is not read (on everything)"
                if self.held is None
                else f"reads {len(self.held.keys)} held structures on {len(self.held.structure_of_spectrum)} spectra"
            )
            + "; memory "
            f"peak so far {memory_peak_gb():.1f} GB"
        )

    def simulated(self, store: str):
        """The simulated records of `store`, read once (only one store is held at a time)."""
        if store == STORE and self.stand_in is not None:
            store = self.stand_in
        if self.everything:
            if store != STORE:
                raise ValueError(f"no store on everything stands for {store}")
            store = EVERYTHING_STORE
        if store not in self._simulated:
            # The store held before is let go first: two stores' arrays at once would cost about 3.4 GB more.
            self._simulated = {}
            gc.collect()
            inputs, corpora = self.inputs, self.corpora
            found, counts = simulated_pairs(
                self.records.store(store, local_scoring=not self.everything),
                "held",
                corpora.keys(self.corpus_name),
                inputs.corpus.groups,
                corpora.summary(self.corpus_name)[CORPUS_GROUPS_KEY],
                set(inputs.training_structures[STRUCTURE_KEY].astype(str))
                | {str(k) for k in inputs.structure_keys},
                inputs.held_out,
                self.network_config,
                processes=self.workers,
            )
            typer.echo(
                f"The simulated pairs of {store}: "
                + ", ".join(f"{r} {c}" for r, c in counts.items())
                + f"; memory peak so far {memory_peak_gb():.1f} GB"
            )
            self._simulated[store] = found
        return self._simulated[store]

    def _held_rows(self, exposed: set[str]) -> HeldRows:
        """The curve's rows: each held tuning structure the conditioning networks never saw, on at most `PER_SOURCE`
        spectra of each source, by its chemistry domain and in `ALL`; then the 250's development folds."""
        inputs, pairs, config = self.inputs, self.pairs, self.network_config
        tuning = sorted(set(inputs.tuning_keys) - exposed)
        rows = reading_rows(
            inputs.training_structures, inputs.adducts, inputs.library_rows, tuning, config.adducts, PER_SOURCE
        )
        place = pd.Series(np.arange(len(pairs.peak_arrays.rows)), index=pairs.peak_arrays.rows)
        rows = rows[np.isin(rows, pairs.peak_arrays.rows)]
        spectra = place.loc[rows].to_numpy()
        codes = inputs.structure_codes[spectra]
        readable = pairs.structures.tokens[codes, 0] != 0
        spectra, codes = spectra[readable], codes[readable]
        structures, structure_of_spectrum = np.unique(codes, return_inverse=True)
        arrays = pairs.peak_arrays
        tuning_rows = HeldRows(
            mzs=arrays.mzs[spectra],
            intensities=arrays.intensities[spectra],
            precursor_mzs=arrays.precursor_mzs[spectra],
            adduct_codes=arrays.adduct_codes[spectra],
            formula_ion_mzs=pairs.formula_ion_mzs[spectra],
            structure_of_spectrum=structure_of_spectrum,
            tokens=pairs.structures.tokens[structures],
            heavy_atoms=pairs.structures.heavy_atoms[structures],
            hydrogens=pairs.structures.hydrogens[structures],
            keys=np.asarray(inputs.structure_keys)[structures].astype(str),
            cells=tuple((MEASURED_DOMAINS[int(pairs.domains[s])], ALL) for s in structures),
            conditions=None if arrays.conditions is None else arrays.conditions[spectra],
        )
        return _joined(tuning_rows, self._examples(exposed))

    def _examples(self, exposed: set[str]) -> HeldRows:
        """The 250's spectra of the decoder's adducts, of the panel's development folds, as a reported cell."""
        inputs, config = self.inputs, self.network_config
        training = inputs.training_structures
        rows = np.flatnonzero(
            (training[SOURCE].to_numpy() == DEFAULT_HELD_OUT_SOURCE) & np.isin(inputs.adducts, list(config.adducts))
        )
        keyer = ConnectivityKeyer()
        smiles = training[SMILES].astype(str).to_numpy()
        keys = training[STRUCTURE_KEY].astype(str).to_numpy()
        connectivity = {key: keyer.key(smiles[row]) for row, key in zip(rows, keys[rows], strict=True)}
        development = [
            row
            for row in rows
            if connectivity[keys[row]]
            and panel_stage(panel_fold(connectivity[keys[row]])) == Stage.DEVELOPMENT
            and keys[row] not in exposed
        ]
        repository = CompetitionDataRepository(self.app_settings.data_dir)
        arrays = training_peak_arrays(
            repository.iter_training_peak_batches(), config.peak_reading, np.array(development)
        )
        structure_keys, structure_of_spectrum = np.unique(keys[arrays.rows], return_inverse=True)
        smiles_of = dict(zip(keys[arrays.rows], smiles[arrays.rows], strict=True))
        tokens, heavy, hydrogens, readable = _tokens(config, [smiles_of[key] for key in structure_keys])
        conditions = None
        if self.extras.peak_conditions:
            acquisition = repository.read_training_acquisition(ACQUISITION_COLUMNS).iloc[arrays.rows]
            conditions = condition_matrix(
                acquisition[COLLISION_ENERGIES].tolist(),
                acquisition[ENERGY_UNIT].tolist(),
                acquisition[INSTRUMENT].tolist(),
            )
        kept = readable[structure_of_spectrum]
        adducts = np.asarray(config.adducts, dtype=object)[arrays.adduct_codes]
        examples = HeldRows(
            mzs=arrays.mzs,
            intensities=arrays.intensities,
            precursor_mzs=arrays.precursor_mzs,
            adduct_codes=arrays.adduct_codes,
            formula_ion_mzs=ions_of(masses_of([smiles_of[key] for key in keys[arrays.rows]]), adducts.tolist()),
            structure_of_spectrum=structure_of_spectrum,
            tokens=tokens,
            heavy_atoms=heavy,
            hydrogens=hydrogens,
            keys=structure_keys.astype(str),
            cells=tuple((EXAMPLES,) for _ in structure_keys),
            conditions=conditions,
        )
        return examples.kept(np.flatnonzero(readable)) if not kept.all() else examples


def _joined(first: HeldRows, second: HeldRows) -> HeldRows:
    """Two sets of held rows as one, the second's structures numbered after the first's."""
    width = max(first.mzs.shape[1], second.mzs.shape[1])

    def padded(values: np.ndarray) -> np.ndarray:
        return np.pad(values, ((0, 0), (0, width - values.shape[1])))

    return HeldRows(
        mzs=np.concatenate([padded(first.mzs), padded(second.mzs)]),
        intensities=np.concatenate([padded(first.intensities), padded(second.intensities)]),
        precursor_mzs=np.concatenate([first.precursor_mzs, second.precursor_mzs]),
        adduct_codes=np.concatenate([first.adduct_codes, second.adduct_codes]),
        formula_ion_mzs=np.concatenate([first.formula_ion_mzs, second.formula_ion_mzs]),
        structure_of_spectrum=np.concatenate(
            [first.structure_of_spectrum, second.structure_of_spectrum + len(first.keys)]
        ),
        tokens=np.concatenate([first.tokens, second.tokens]),
        heavy_atoms=np.concatenate([first.heavy_atoms, second.heavy_atoms]),
        hydrogens=np.concatenate([first.hydrogens, second.hydrogens]),
        keys=np.concatenate([first.keys, second.keys]),
        cells=first.cells + second.cells,
        conditions=(
            None
            if first.conditions is None or second.conditions is None
            else np.concatenate([first.conditions, second.conditions])
        ),
    )


# ---- the frozen networks of the conditioning streams ------------------------------------------------------------


def conditioner_networks(everything: bool = False) -> dict[str, str]:
    """The frozen network each conditioning stream reads: the twins, or for a refit the twins trained on everything."""
    if everything:
        return dict(EVERYTHING_TWINS)
    return {stream: network for stream, (network, _) in CONDITIONING_NETWORKS.items()}


def conditioners(
    app_settings: AppSettings, device: torch.device, everything: bool = False
) -> dict[str, ConditioningReader]:
    """The frozen networks of the conditioning streams on `device`, each read as the trainer calls it (the same
    readers `decoder reach` and the judge load for a writer that reads them, `frozen_readers`)."""
    return frozen_readers(
        app_settings.data_dir, conditioner_networks(everything), device, local_scoring=not everything
    )


def structure_vectors(
    app_settings: AppSettings, smiles: Sequence[str], device: torch.device, encoder: str, local_scoring: bool = True
) -> np.ndarray:
    """The z' of each structure by the encoder `encoder`, the one whose z the stream reads (NaN where it can't be
    read)."""
    network = RoundTripEncoderRepository(app_settings.data_dir).load(encoder, device, local_scoring=local_scoring)
    network = network.eval()
    size = network.config.reader.fingerprint_size
    radius = network.config.reader.fingerprint_radius
    scorer = RoundTripScorer(StructureFingerprinter(radius=radius, size=size, cache_size=0), network, device)
    return np.concatenate(
        [
            scorer.structure_vectors(list(smiles[start : start + 50_000])).float().cpu().numpy()
            for start in range(0, len(smiles), 50_000)
        ]
    )


def _cosines(reader: ConditioningReader, arrays: tuple, truths: np.ndarray, device: torch.device) -> np.ndarray:
    mzs, intensities, precursors, adducts = (torch.as_tensor(values, device=device) for values in arrays)
    found = []
    for start in range(0, len(mzs), 1024):
        part = slice(start, start + 1024)
        z = reader.read(mzs[part], intensities[part], precursors[part], adducts[part]).float()
        truth = torch.as_tensor(truths[part], device=device).float()
        found.append(torch.nn.functional.cosine_similarity(z, truth, dim=1).cpu().numpy())
    values = np.concatenate(found)
    return np.sort(values[np.isfinite(values)])


def calibration(
    app_settings: AppSettings, data: SweepData, reader: ConditioningReader, device: torch.device, folder: Path
) -> tuple[CosineCalibration, np.ndarray]:
    """The cosines of `rte4-cal` (`src.decoder.conditioning`): z of a sample of measured training spectra, a tenth of
    their peaks dropped as training drops them, and z of the clean held spectra, each against its true structure's
    z'. Also every measured structure's z', which the training reads. The two distributions go to the record, their
    arrays to `calibration.npz`, which a refit on everything reuses (`twin_calibration`)."""
    pairs, inputs = data.pairs, data.inputs
    vectors = structure_vectors(app_settings, list(inputs.structure_smiles), device, conditioner_networks()["rte"])
    generator = np.random.default_rng(CALIBRATION_SEED)
    drawable = np.isin(inputs.structure_codes, pairs.drawable)
    sample = np.sort(generator.choice(np.flatnonzero(drawable), size=CALIBRATION_SAMPLE, replace=False))
    arrays = pairs.peak_arrays
    kept = generator.random(arrays.intensities[sample].shape) >= 0.1
    trained = _cosines(
        reader,
        (
            arrays.mzs[sample],
            arrays.intensities[sample] * kept,
            arrays.precursor_mzs[sample],
            arrays.adduct_codes[sample],
        ),
        vectors[inputs.structure_codes[sample]],
        device,
    )
    held = data.held
    tuning = np.array([ALL in cells for cells in held.cells])[held.structure_of_spectrum]
    held_vectors = dict(zip(np.asarray(inputs.structure_keys).astype(str), vectors, strict=True))
    truths = np.stack([held_vectors[str(key)] for key in held.keys[held.structure_of_spectrum[tuning]]])
    held_cosines = _cosines(
        reader,
        (held.mzs[tuning], held.intensities[tuning], held.precursor_mzs[tuning], held.adduct_codes[tuning]),
        truths,
        device,
    )
    found = CosineCalibration(trained=trained, held=held_cosines)
    np.savez(folder / CALIBRATION_ARRAYS, trained=found.trained, held=found.held)
    (folder / CALIBRATION_FILE).write_text(json.dumps(found.summary(), indent=1))
    typer.echo(f"The encoder's cosines to the true structure's z': {json.dumps(found.summary())}")
    return found, vectors


def twin_calibration(folder: Path) -> CosineCalibration:
    """A refit on everything's calibration of `rte4-cal`: the held-out twin's, measured by its long run     (`<sweep>-long/calibration.npz` beside the refit's `<sweep>-long-everything`)."""
    path = folder.with_name(folder.name.removesuffix(EVERYTHING_SUFFIX)) / CALIBRATION_ARRAYS
    if not path.exists():
        raise ValueError(f"no held-out twin's calibration at {path}: run the held-out long run first")
    with np.load(path) as arrays:
        return CosineCalibration(trained=arrays["trained"], held=arrays["held"])


def refit_calibration(
    app_settings: AppSettings, data: SweepData, device: torch.device, folder: Path
) -> tuple[CosineCalibration, np.ndarray]:
    """`calibration` for a refit on everything: the held-out twin's cosines (`twin_calibration`), and every measured
    structure's z' by the encoder trained on everything, whose z the stream reads. The summary goes to the record."""
    found = twin_calibration(folder)
    encoder = conditioner_networks(everything=True)["rte"]
    vectors = structure_vectors(
        app_settings, list(data.inputs.structure_smiles), device, encoder, local_scoring=False
    )
    (folder / CALIBRATION_FILE).write_text(json.dumps(found.summary(), indent=1))
    typer.echo(f"The held-out twin's cosines, reused on everything ({encoder}): {json.dumps(found.summary())}")
    return found, vectors


# ---- one contender ----------------------------------------------------------------------------------------------


class DrawDigest:
    """A running digest of every step's draws: the measured structures, the corpus rows and the simulated records."""

    def __init__(self, start: str = ""):
        self.value = start

    def __call__(self, step, structures, corpus_rows, simulated_rows) -> None:
        digest = hashlib.sha256(self.value.encode())
        digest.update(np.int64(step).tobytes())
        digest.update(structures.detach().cpu().numpy().astype(np.int64).tobytes())
        if corpus_rows is not None:
            digest.update(corpus_rows.detach().cpu().numpy().astype(np.int64).tobytes())
        if simulated_rows is not None:
            digest.update(np.asarray(simulated_rows, dtype=np.int64).tobytes())
        self.value = digest.hexdigest()


class SweepRunner:
    """Trains contenders and reads them, one at a time on `device`."""

    def __init__(
        self,
        app_settings: AppSettings,
        folder: Path,
        device: torch.device,
        long: bool = False,
        read_every: int | None = None,
        stand_in: str | None = None,
        workers: int = HOLD_OUT_PROCESSES,
        everything: bool = False,
        long_steps: int | None = None,
        extras: DataExtras | None = None,
    ):
        """`extras`: what the run's contenders read beyond the control's data (`data_extras`).
        `read_every`, `stand_in` and `long_steps` are a dry run's (a reading at its few steps, a store before the
        control's exists, a short long run); a quoted run takes the registered schedule and the control's store.
        `workers`: `SweepData`'s. `everything`: a long run's refit on everything (`SweepData`)."""
        self.everything = everything
        self.long_steps = long_steps
        self.extras = extras or DataExtras()
        self.app_settings = app_settings
        self.read_every = read_every
        self.stand_in = stand_in
        self.workers = workers
        self.folder = folder
        self.device = device
        self.long = long
        self.decoders = StructureDecoderRepository(app_settings.data_dir)
        self.prior = self.decoders.load(PRIOR, torch.device("cpu"))
        self.base = base_config(self.decoders)
        self.exposed = set(json.loads((folder / LEAKS_FILE).read_text())["left_out_of_the_curve"])
        self.code = code_version(Path(__file__).resolve().parent.parent)
        self._data: dict[int | None, SweepData] = {}
        self._conditioners: dict[str, ConditioningReader] | None = None
        self._vectors: np.ndarray | None = None
        self._stop = False

    def data(self, contender: Contender) -> SweepData:
        """The data of the contender's reading width, read once (only one width is held at a time)."""
        if contender.max_peaks not in self._data:
            # The width held before is let go first: the 128 and 256 peaks' data at once would hold two copies of
            # the measured spectra and the corpus.
            self._data = {}
            gc.collect()
            config = self.base
            if contender.max_peaks is not None:
                config = config.model_copy(
                    update={
                        "preprocessing": config.preprocessing.model_copy(update={"max_peaks": contender.max_peaks})
                    }
                )
            self._data[contender.max_peaks] = SweepData(
                self.app_settings, config, self.exposed, self.stand_in, self.workers, self.everything, self.extras
            )
        return self._data[contender.max_peaks]

    def conditioners(
        self, contender: Contender, data: SweepData
    ) -> tuple[dict[str, ConditioningReader], MeasuredPairs]:
        """The contender's frozen networks, and the measured pairs with the true structures' z' when a stream is
        calibrated."""
        if not contender.conditioning:
            return {}, data.pairs
        if self.everything and any(found.stream not in EVERYTHING_TWINS for found in contender.conditioning):
            raise ValueError(f"{contender.name}: no twin trained on everything is named for its stream")
        if self._conditioners is None:
            self._conditioners = conditioners(self.app_settings, self.device, self.everything)
        found, pairs = dict(self._conditioners), data.pairs
        if any(stream.measured == "calibrated" for stream in contender.conditioning):
            if self._vectors is None or "calibration" not in self.__dict__:
                if self.everything:
                    self.calibration, self._vectors = refit_calibration(
                        self.app_settings, data, self.device, self.folder
                    )
                else:
                    self.calibration, self._vectors = calibration(
                        self.app_settings, data, found["rte"], self.device, self.folder
                    )
            found["rte"] = found["rte"].model_copy(update={"calibration": self.calibration})
            pairs = pairs.model_copy(update={"structure_vectors": {"rte": self._vectors}})
        return found, pairs

    def schedule(self) -> dict:
        if self.long:
            steps = self.long_steps or RECIPE_STEPS
            found = {
                "steps": steps,
                "warmup_steps": min(RECIPE_WARMUP, steps // 2),
                "evaluate_every": LONG_READ_EVERY,
            }
        else:
            found = {"steps": SWEEP_STEPS, "warmup_steps": SWEEP_WARMUP, "evaluate_every": READ_EVERY}
        return found | ({"evaluate_every": self.read_every} if self.read_every else {})

    def run(self, contender: Contender, to_step: int) -> ContenderResult | None:
        """Train `contender` on from its checkpoint to `to_step`, reading it on the way; None when stopped before the
        end (it then goes on from its last checkpoint)."""
        folder = self.folder / contender.name
        folder.mkdir(parents=True, exist_ok=True)
        result_path = folder / "result.json"
        previous = ContenderResult.model_validate_json(result_path.read_text()) if result_path.exists() else None
        if previous is not None and previous.step >= to_step:
            return previous
        data = self.data(contender)
        network_config = contender.network_config(data.network_config)
        config = contender.training_config(**self.schedule())
        readers, pairs = self.conditioners(contender, data)
        # Read before the clock starts: a store's first read (minutes) is not a step's time.
        simulated = data.simulated(contender.store)
        torch.manual_seed(config.seed)
        network = StructureDecoderNetwork(network_config)
        network.load_state_dict(prior_writer_state(self.prior), strict=False)
        checkpoints = TrainingCheckpointRepository(folder / "checkpoints")
        identity = {
            "network": network_config.model_dump(mode="json"),
            "inputs": {"prior": PRIOR, "store": contender.store, "contender": contender.name, "sweep": ENTRY},
        }
        trainer = GroupedDecoderTrainer(config, self.device, checkpoints, identity)
        readings = list(previous.readings) if previous is not None else []
        digest = DrawDigest(readings[-1].draws if readings else "")
        parameters = sum(p.numel() for p in network.parameters())
        timing = {"started": time.perf_counter(), "reading": 0.0, "steps": 0}
        resumed_at = readings[-1].step if readings else 0

        def keep(current: StructureDecoderNetwork, measurements: list[DecoderMeasurement]) -> None:
            reading_started = time.perf_counter()
            step = measurements[-1].step
            cells = {}
            if data.held is not None:
                with_peaks, alone = held_nats(current, data.held, self.device, readers)
                cells = {
                    name: CellReading(**found)
                    for name, found in cell_readings(with_peaks, alone, data.held).items()
                }
            reading = SweepReading(
                step=step,
                training_loss=measurements[-1].training_loss,
                cells=cells,
                draws=digest.value,
                seconds=time.perf_counter() - timing["started"],
            )
            readings.append(reading)
            timing["reading"] += time.perf_counter() - reading_started
            steps = step - resumed_at
            seconds_a_step = (time.perf_counter() - timing["started"] - timing["reading"]) / max(steps, 1)
            if data.held is not None and (step in RUNGS or step == to_step or step == config.steps):
                np.savez(
                    folder / f"nats-{step:06d}.npz",
                    keys=data.held.keys,
                    cells=np.array([cells[0] for cells in data.held.cells]),
                    with_peaks=with_peaks,
                    alone=alone,
                )
            result = ContenderResult(
                name=contender.name,
                step=step,
                parameters=parameters,
                seconds_a_step=seconds_a_step,
                peak_memory_gb=torch.cuda.max_memory_allocated() / 2**30 if self.device.type == "cuda" else 0.0,
                readings=tuple(readings),
            )
            result_path.write_text(result.model_dump_json(indent=1))
            self.append_curve(contender, reading, parameters, seconds_a_step)
            if self.long and step == config.steps:
                self.store_long(contender, current, measurements, config)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        # SIGTERM stops the run between steps (exit 75) only while it trains. Never while the data is read: the data's
        # forked pools would inherit the handler, ignore the pool's own SIGTERM at its end and hang it (ws-dry8,

        before = signal.signal(signal.SIGTERM, self.on_sigterm)
        try:
            network, _ = trainer.train(
                network,
                pairs,
                data.inputs.corpus,
                keep=keep,
                simulated=simulated,
                resume=checkpoints.exists(),
                stop_at=None if self.long else to_step,
                conditioners=readers or None,
                observe_draws=digest,
            )
        finally:
            signal.signal(signal.SIGTERM, before)
        # Only the last checkpoint is kept: rung 1's 38 contenders would hold two each.
        for old in checkpoints.checkpoint_paths()[:-1]:
            old.unlink()
        if self._stop or checkpoints.stop_requested() or (self.folder / STOP_FILE).exists():
            return None
        final = ContenderResult.model_validate_json(result_path.read_text())
        return final if final.step >= to_step else None

    def store_long(self, contender: Contender, network, measurements, config) -> None:
        """A long run's last weights as the decoder `ws-<contender>`, never trained on everything."""
        schedule = DecoderTrainingConfig(
            steps=config.steps,
            batch_size=config.batch_size,
            structure_only_share=config.structure_share,
            hidden_share=config.hidden_share,
            peak_dropout=config.peak_dropout,
            learning_rate=config.learning_rate,
            warmup_steps=config.warmup_steps,
            evaluate_every=config.evaluate_every,
            seed=config.seed,
        )
        prior_info = self.decoders.prior(PRIOR) if self.decoders.exists(PRIOR) else None
        reader = {
            "prior": PRIOR,
            **({"corpus": prior_info["corpus"]} if prior_info and "corpus" in prior_info else {}),
            "config": config.model_dump(mode="json"),
            "sweep": {"entry": ENTRY, "contender": contender.model_dump(mode="json"), "code": self.code},
            "simulated": {"store": EVERYTHING_STORE if self.everything else contender.store, "table": "held"},
            # The frozen networks its streams read, which `StructureDecoderRepository.load` hands the writer.
            CONDITIONERS_KEY: {
                found.stream: conditioner_networks(self.everything)[found.stream]
                for found in contender.conditioning
            },
        }
        self.decoders.save(
            self.decoder_name(contender), network, schedule, measurements, self.everything, reader=reader
        )

    def decoder_name(self, contender: Contender) -> str:
        """A long run's decoder: `ws-NAME` (`ws-NAME-everything` for a refit) in the registered sweep; in any other
        sweep (a dry run's) the sweep's name follows the prefix, so a 2-step dry refit can never stand under the name
        of a refit that is served (`ws-writer-sweep-dry-c-s0-everything`, not `ws-c-s0-everything`)."""
        sweep = self.folder.name.removesuffix(EVERYTHING_SUFFIX).removesuffix(LONG_SUFFIX)
        prefix = LONG_PREFIX if sweep == DEFAULT_SWEEP else f"{LONG_PREFIX}{sweep}-"
        return f"{prefix}{contender.name}{EVERYTHING_SUFFIX if self.everything else ''}"

    def append_curve(
        self, contender: Contender, reading: SweepReading, parameters: int, seconds_a_step: float
    ) -> None:
        """One line of `curves.jsonl` for a reading, flushed."""
        row = {
            "sweep": self.folder.name,
            "round": _round(reading.step, self.long),
            "contender": contender.name,
            "family": contender.family,
            "label": contender.change,
            "seed": contender.seed,
            "is_control": contender.control,
            "step": reading.step,
            "training_loss": reading.training_loss,
            "nats_with_peaks": {cell: found.with_peaks for cell, found in reading.cells.items()},
            "worth": {cell: found.worth for cell, found in reading.cells.items()},
            "draws": reading.draws,
            "seconds_per_step": seconds_a_step,
            "parameters": parameters,
        }
        with (self.folder / CURVES_FILE).open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    def write_contenders(self) -> None:
        rows = [
            {
                "contender": found.name,
                "family": found.family,
                "label": found.change,
                "reason": found.reason,
                "kaggle": found.kaggle,
                "shape_changes": found.shape,
                "is_control": found.control,
                "batches": found.stream_key,
                "network": found.network,
                "training": found.training_config().model_dump(mode="json"),
                "conditioning": [stream.model_dump(mode="json") for stream in found.conditioning],
                "store": found.store,
            }
            for found in CONTENDERS
        ]
        path = self.folder / CONTENDERS_FILE
        found = {"sweep": self.folder.name, "entry": ENTRY, "contenders": rows, "dropped": DROPPED}

        if not path.exists() or json.loads(path.read_text()).get("dropped") != DROPPED:
            path.write_text(json.dumps(found, indent=1))

    def on_sigterm(self, signum, frame) -> None:
        self._stop = True


def _order(chosen: list[Contender]) -> list[Contender]:
    """The contenders by the data they read (one load a reading width), the controls first."""
    return sorted(chosen, key=lambda c: (c.max_peaks or 0, c.store != STORE, not c.control, CONTENDERS.index(c)))


def _chosen(only: str | None) -> list[Contender]:
    if only is None:
        return list(CONTENDERS)
    by_name = {found.name: found for found in CONTENDERS}
    missing = [name for name in only.split(",") if name not in by_name]
    if missing:
        raise typer.BadParameter(f"no contender {', '.join(missing)}")
    return [by_name[name] for name in only.split(",")]


SWEEP_HELP = "The sweep's name: its folder under data/decoder/sweeps/."


@app.command()
def leaks(
    ctx: typer.Context,
    sweep: Annotated[str, typer.Option(help=SWEEP_HELP)] = DEFAULT_SWEEP,
) -> None:
    """Count which held structures the conditioning streams' frozen networks (rte-1b-all, pt-fp-sep) and the network
    both started from (pt-fp) trained on, by structure key and by connectivity key (tautomer twins): the writer's
    tuning structures, the 250 and the panel's cells by stage. Writes leaks.json, whose held structures seen by any
    of them are left out of every contender's curve. CPU, about 10 GB."""
    app_settings: AppSettings = ctx.obj
    data = app_settings.data_dir
    folder = _folder(app_settings, sweep)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    repository = CompetitionDataRepository(data)
    training = repository.read_training_structures()
    table = structure_table(training)
    keyer = ConnectivityKeyer()
    decoders = StructureDecoderRepository(data)
    config = base_config(decoders)
    corpora = StructureCorpusRepository(data)
    inputs = phase_b_inputs(
        app_settings,
        config,
        False,
        DEFAULT_HELD_OUT_SOURCE,
        started,
        corpora,
        decoders.prior(PRIOR)["corpus"],
        with_questions=False,
    )
    smiles_of = dict(zip(training[STRUCTURE_KEY].astype(str), training[SMILES].astype(str), strict=False))
    examples = sorted(set(training.loc[training[SOURCE] == DEFAULT_HELD_OUT_SOURCE, STRUCTURE_KEY].astype(str)))
    roster = pd.read_parquet(data / "validation" / "b-panel-v1" / "roster.parquet")
    sets: dict[str, pd.DataFrame] = {
        "tuning": pd.DataFrame({"key": sorted(inputs.tuning_keys)}),
        "the-250": pd.DataFrame({"key": examples}),
    }
    for (cell, stage), group in roster.groupby(["cell", "stage"]):
        sets[f"panel {cell} {stage}"] = pd.DataFrame(
            {
                "key": group.answer_inchikey14.astype(str),
                "connectivity": group.answer_key.astype(str),
                "smiles": group.answer_smiles.astype(str),
            }
        ).drop_duplicates("key")
    for frame in sets.values():
        if "smiles" not in frame:
            frame["smiles"] = [smiles_of.get(key, "") for key in frame.key]
        if "connectivity" not in frame:
            frame["connectivity"] = [keyer.key(smiles) if smiles else "" for smiles in frame.smiles]
    typer.echo(
        f"Held sets read in {time.perf_counter() - started:.0f} s: "
        + ", ".join(f"{n} {len(f)}" for n, f in sets.items())
    )

    # Every training structure sharing a held structure's connectivity key, near its mass (tautomer twins).
    wanted = {key for frame in sets.values() for key in frame.connectivity if key}
    masses = sorted(
        {mass for frame in sets.values() for smiles in frame.smiles if smiles and (mass := exact_mass(smiles))}
    )
    twins = structures_keyed_as(keyer, table, wanted, masses)
    twin_connectivity = {key: keyer.key(smiles_of[key]) for key in twins if key in smiles_of}
    trained_by_network = {}
    for network in (PARENT, CONDITIONING_NETWORKS["fp"][0]):
        trained, _ = _fingerprint_roles(repository, training, network, data)
        trained_by_network[network] = set(trained)
    encoder = CONDITIONING_NETWORKS["rte"][0]
    catalogue = TrainingRowsRepository(data).load_catalogue(
        RoundTripEncoderRepository(data).description(encoder)["rows_name"]
    )
    counts: dict[str, dict[str, dict[str, int]]] = {}
    seen_tuning: set[str] = set()
    seen_examples: set[str] = set()
    for name, frame in sets.items():
        counts[name] = {"held": {"structures": len(frame)}}
        for network, trained in trained_by_network.items():
            by_key = frame.key.isin(trained)
            seen_connectivity = {twin_connectivity[key] for key in trained & set(twin_connectivity)}
            by_connectivity = frame.connectivity.isin(seen_connectivity) & (frame.connectivity != "")
            counts[name][network] = {
                "by_key": int(by_key.sum()),
                "by_connectivity_key": int(by_connectivity.sum()),
                "either": int((by_key | by_connectivity).sum()),
            }
            if name == "tuning":
                seen_tuning |= set(frame.key[by_key | by_connectivity])
            if name == "the-250":
                seen_examples |= set(frame.key[by_key | by_connectivity])
        truths = [
            ReadTrueStructure(molecule_id=str(i), inchikey14=key, connectivity_key=connectivity)
            for i, (key, connectivity) in enumerate(zip(frame.key, frame.connectivity, strict=True))
        ]
        met = [found for found in met_structures(catalogue, truths) if found.trained]
        met_keys = {found.inchikey14 for found in met}
        by_key = frame.key.isin({found.inchikey14 for found in met if found.inchikey14})
        counts[name][encoder] = {
            "by_key or by_connectivity_key": len(met_keys),
            "by_key": int(by_key.sum()),
        }
        if name == "tuning":
            seen_tuning |= met_keys
        if name == "the-250":
            seen_examples |= met_keys
    left_out = sorted(seen_tuning | seen_examples)
    report = {
        "entry": ENTRY,
        "networks": {
            encoder: f"initialized from {PARENT}",
            CONDITIONING_NETWORKS["fp"][0]: f"initialized from {PARENT}",
        },
        "counts": counts,
        "left_out_of_the_curve": left_out,
        "left_out": {"tuning": len(seen_tuning), "the-250": len(seen_examples)},
    }
    (folder / LEAKS_FILE).write_text(json.dumps(report, indent=1))
    typer.echo(
        json.dumps({key: value for key, value in report.items() if key != "left_out_of_the_curve"}, indent=1)
    )
    typer.echo(f"Wrote {folder / LEAKS_FILE} in {time.perf_counter() - started:.0f} s")


@app.command()
def run(
    ctx: typer.Context,
    to_step: Annotated[int, typer.Option(min=1, help="The step every chosen contender is trained to (a rung).")] = (
        RUNGS[0]
    ),
    only: Annotated[str | None, typer.Option(help="Contenders by name, comma-separated; all by default.")] = None,
    sweep: Annotated[str, typer.Option(help=SWEEP_HELP)] = DEFAULT_SWEEP,
    long: Annotated[
        bool,
        typer.Option(
            help="Train the chosen contenders under the recipe's schedule (2,000 warm-up steps, 40,000 steps, the "
            "last 2,000 without simulated pairs) in the folder SWEEP-long, and store each as the decoder ws-NAME."
        ),
    ] = False,
    device: Annotated[str | None, typer.Option(help="cuda or cpu; cuda when there is one.")] = None,
    read_every: Annotated[
        int | None, typer.Option(min=1, help="A dry run's reading interval; a quoted run reads every 500 steps.")
    ] = None,
    dry_store: Annotated[
        str | None,
        typer.Option(help="A dry run's store in place of the control's before it exists; never in a quoted run."),
    ] = None,
    resume: Annotated[
        bool, typer.Option(help="Accepted for the queue's restart; the sweep always goes on.")
    ] = False,
    workers: Annotated[
        int, typer.Option(min=1, help="Processes that find a store's held-out records; at most 4 in a CPU job.")
    ] = HOLD_OUT_PROCESSES,
    everything: Annotated[
        bool,
        typer.Option(
            help="With --long: the refit on everything (the tuning structures drawn, the store and conditioning "
            "twins trained on everything), stored as ws-NAME-everything and never scored locally."
        ),
    ] = False,
    long_steps: Annotated[
        int | None, typer.Option(min=2, help="A dry run's length of a long run; a quoted one is 120,000 steps.")
    ] = None,
    allow_failed: Annotated[
        bool,
        typer.Option(
            help="End with 0 when some contenders failed (each leaves failed.txt), so the queued job that reads the "
            "rung still runs; the rung's table names them."
        ),
    ] = False,
) -> None:
    app_settings: AppSettings = ctx.obj
    base = _folder(app_settings, sweep)
    registered = _folder(app_settings, DEFAULT_SWEEP) / LEAKS_FILE
    if not (base / LEAKS_FILE).exists() and registered.exists():
        # A dry run's or another sweep's curve leaves out what the registered sweep's leaves out.
        base.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(registered, base / LEAKS_FILE)
    if not (base / LEAKS_FILE).exists():
        raise typer.BadParameter(f"no {LEAKS_FILE} in {base}: run `writer_sweep leaks` first")
    if everything and not long:
        raise typer.BadParameter("--everything is a long run's refit: give --long too")
    if long_steps and sweep == DEFAULT_SWEEP:
        raise typer.BadParameter("--long-steps is a dry run's: give it a sweep of its own")
    folder = base.parent / (sweep + LONG_SUFFIX + (EVERYTHING_SUFFIX if everything else "")) if long else base
    folder.mkdir(parents=True, exist_ok=True)
    if long and not (folder / LEAKS_FILE).exists():
        shutil.copyfile(base / LEAKS_FILE, folder / LEAKS_FILE)
    (folder / STOP_FILE).unlink(missing_ok=True)
    chosen = _order(_chosen(only))
    if long:
        to_step = long_steps or RECIPE_STEPS
    started = time.perf_counter()
    if (read_every or dry_store) and sweep == DEFAULT_SWEEP:
        raise typer.BadParameter("--read-every and --dry-store are a dry run's: give it a sweep of its own")
    runner = SweepRunner(
        app_settings,
        folder,
        torch.device(device) if device else default_device(),
        long,
        read_every,
        dry_store,
        workers,
        everything,
        long_steps,
        data_extras(chosen),
    )
    runner.write_contenders()
    failed = []
    for position, contender in enumerate(chosen, start=1):
        contender_started = time.perf_counter()
        try:
            result = runner.run(contender, to_step)
        except Exception as error:  # One contender's fault (a card out of memory) must not end the sweep.
            logger.exception("contender %s failed", contender.name)
            (folder / contender.name).mkdir(parents=True, exist_ok=True)
            (folder / contender.name / "failed.txt").write_text(f"to step {to_step}: {error!r}\n")
            failed.append(contender.name)
            if runner.device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        if result is None:
            typer.echo(f"stopped in {contender.name}: the sweep goes on from there")
            raise typer.Exit(RESUME_EXIT_CODE)
        last = result.readings[-1]
        typer.echo(
            f"[{position}/{len(chosen)}] {contender.name} at step {result.step}: {result.parameters / 1e6:.1f}M "
            f"parameters, {result.seconds_a_step * 1000:.0f} ms a step, card {result.peak_memory_gb:.1f} GiB, memory "
            f"peak so far {memory_peak_gb():.1f} GB; nats with the "
            + ", ".join(f"{cell} {found.with_peaks:.3f}" for cell, found in last.cells.items())
            + f" ({time.perf_counter() - contender_started:.0f} s)"
        )
        if runner._stop or (folder / STOP_FILE).exists():
            typer.echo("stopped between contenders: the sweep goes on with the next")
            raise typer.Exit(RESUME_EXIT_CODE)
    typer.echo(f"Sweep to step {to_step} done in {time.perf_counter() - started:.0f} s: {folder}")
    if failed:
        typer.echo(f"Failed and left out: {', '.join(failed)}")
        if not allow_failed or len(failed) == len(chosen):
            raise typer.Exit(1)


# ---- the sweep going on by itself: the rung tables, the registered picks and the next jobs ------------------------


# record's suffix, whether the precursor is noised as the organizer would measure it, and whether the true formula is
# given in place of the formula ranker's three.
# The roster's flags of the panel's molecules the conditioning networks (or their parent) saw: flagged for a writer


# job of one contender, to that contender's `failed.txt`, which `advance` reads as a failed contender. Exit 75 (the
# queue's checkpoint requeue) and SIGTERM (a cancel, handed to the command) pass through. Arguments: the job's name,
# the contender's failure file or "", the sweep's failure list, then the command.


@app.callback()
def writer_sweep(ctx: typer.Context) -> None:
    configure_logging()
    ctx.obj = AppSettings()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
