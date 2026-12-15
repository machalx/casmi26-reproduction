"""CASMI decoder reading."""

import fcntl
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import typer

from src.common.datamodels import FrozenModel
from src.common.settings import AppSettings
from src.decoder.datamodels import StructureDecoderConfig
from src.decoder.isomer_measure import IsomerQuestionSpectra
from src.decoder.peak_groups import reading_slots
from src.decoder.reader_trainer import TrainingReaders
from src.fingerprint.base import BaseMeasurementReader
from src.fingerprint.masked.reading import MaskedStreamReader
from src.fingerprint.masked.repository.masked_fingerprint_repository import MaskedFingerprintRepository
from src.fingerprint.measurement_reader import FingerprintMeasurementReader
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.forward.repository.fold_table_repository import FoldTableRepository
from src.forward.structure_folds import FOLD
from src.forward.structure_folds import STRUCTURE_KEY as FOLD_KEY
from src.round_trip_encoder.fingerprint_reader import RteFingerprintReader
from src.round_trip_encoder.peak_reader import NAME as LOCAL_MODEL_NAME
from src.spectra.datamodels import Spectrum

# The exit code of a chunk that ended before the run's last step: a driver starts the next chunk on it.
CHUNK_ENDED = 75

# died of CUDA out of memory at its data copy, the last holder's 12.4 GB not yet let go). A job waits until the card
# holds under this many MB, asking this often, at most this long, then goes on whatever the card holds.

STREAM_SEPARATOR = ":"
STREAM_KIND = "stream"
RTE_READER = "rte"
RTE_FINGERPRINT_DIRECTORY = Path("models") / "rte_fingerprint"


class StreamTraining(FrozenModel):
    reader: str
    fold_readers: tuple[str, ...]
    simulated_stream: bool = True


class ChunkSettings(FrozenModel):
    """How one call of a training runs: from its last checkpoint or anew, where its chunk ends (a step, minutes of
    steps), and the lock it takes before it uses the card."""

    resume: bool = False
    stop_at: int | None = None
    minutes: float | None = None
    gpu_lock: Path | None = None


@contextmanager
def gpu_lock(path: Path | None) -> Iterator[None]:
    """Hold an exclusive `flock` on `path` (the machine's GPU lock) for the block; nothing without a path."""
    if path is None:
        yield
        return
    started = time.perf_counter()
    with path.open("a") as handle:
        typer.echo(f"Waiting for the GPU lock {path}")
        fcntl.flock(handle, fcntl.LOCK_EX)
        typer.echo(f"The GPU lock taken after {time.perf_counter() - started:.0f} s")
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def fold_reader_places(
    app_settings: AppSettings, fold_readers: Sequence[str], structure_keys: Sequence[str]
) -> tuple[np.ndarray, dict]:
    """For each of `structure_keys`, the place in `fold_readers` of the fold network that never trained on it (-1
    for a structure no fold table holds), and what a run records of the readers. Refused when a reader is not a fold
    network, two name the same fold, or they are of different fold tables."""
    networks = FingerprintModelRepository(app_settings.data_dir)
    folds = []
    for name in fold_readers:
        if not networks.exists(name):
            raise typer.BadParameter(f"no fingerprint network {name!r}")
        fold = networks.fold(name)
        if fold is None:
            raise typer.BadParameter(f"{name} trained on every fold: a measured pair is read out of fold")
        folds.append(fold)
    tables = {fold["table"] for fold in folds}
    if len(tables) != 1:
        raise typer.BadParameter(f"the fold readers are of {len(tables)} fold tables; one is needed")
    withouts = [fold["without"] for fold in folds]
    if len(set(withouts)) != len(withouts):
        raise typer.BadParameter("two fold readers leave out the same fold")
    (table_name,) = tables
    fold_tables = FoldTableRepository(app_settings.data_dir)
    table = fold_tables.load(table_name)
    fold_of_key = dict(zip(table[FOLD_KEY].astype(str), table[FOLD].astype(int), strict=True))
    place_of_fold = {without: place for place, without in enumerate(withouts)}
    places = np.array(
        [place_of_fold.get(fold_of_key.get(str(key), -1), -1) for key in structure_keys], dtype=np.int64
    )
    about = {
        "table": table_name,
        "table_sha256": fold_tables.sha256(table_name),
        "readers": {name: networks.weights_hash(name) for name in fold_readers},
        "without": dict(zip(fold_readers, withouts, strict=True)),
    }
    return places, about


def fingerprint_reader(
    app_settings: AppSettings, name: str, device: torch.device
) -> FingerprintMeasurementReader | MaskedStreamReader | RteFingerprintReader:
    """Load a standard reader, a masked `NETWORK:stream`, or a local `rte:NAME` Morgan head."""
    network_name, separator, kind = name.partition(STREAM_SEPARATOR)
    if network_name == RTE_READER and separator:
        if not LOCAL_MODEL_NAME.fullmatch(kind):
            raise typer.BadParameter("use rte:NAME with a local fingerprint head name")
        checkpoint = app_settings.data_dir / RTE_FINGERPRINT_DIRECTORY / kind / "head.pt"
        try:
            return RteFingerprintReader.load(app_settings.data_dir, checkpoint, device)
        except (OSError, ValueError, KeyError) as error:
            raise typer.BadParameter(f"{name}: {error}") from error
    if kind:
        masked = MaskedFingerprintRepository(app_settings.data_dir)
        if kind != STREAM_KIND or not masked.is_masked(network_name):
            raise typer.BadParameter(f"{name!r}: a stream is read of a masked network, as NETWORK:{STREAM_KIND}")
        return MaskedStreamReader(masked.load(network_name, device), device)
    networks = FingerprintModelRepository(app_settings.data_dir)
    if not networks.exists(name):
        raise typer.BadParameter(f"no fingerprint network {name!r}")
    return FingerprintMeasurementReader(networks.load(name, device), device)


def training_readers(
    app_settings: AppSettings, stream: StreamTraining, reader_of_structure: np.ndarray, device: torch.device
) -> TrainingReaders:
    """The readers of a stage 1 training, on `device`."""
    return TrainingReaders(
        measured=tuple(fingerprint_reader(app_settings, name, device) for name in stream.fold_readers),
        reader_of_structure=reader_of_structure,
        simulated=fingerprint_reader(app_settings, stream.reader, device) if stream.simulated_stream else None,
    )


def molecule_readings(
    reader: BaseMeasurementReader, spectra: Sequence[Spectrum], config: StructureDecoderConfig
) -> np.ndarray:
    """A molecule's readings as the decoder is shown them: one row a reading of `reading_slots`, each the reader's
    reading of the spectra that reading reads."""
    return np.stack([reader.read([spectra[place] for place in slots]) for slots in reading_slots(spectra, config)])


def read_questions(
    reader: BaseMeasurementReader, questions: Sequence[IsomerQuestionSpectra], config: StructureDecoderConfig
) -> list[IsomerQuestionSpectra]:
    """The isomer questions, each with the reader's readings of its spectra."""
    return [
        question.model_copy(update={"readings": molecule_readings(reader, question.spectra, config)})
        for question in questions
    ]


# 0.5 differs by more than this between measured and generated spectra, the simulated pairs hide the stream.
