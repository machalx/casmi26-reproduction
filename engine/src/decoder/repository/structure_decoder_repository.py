
import json
from collections.abc import Collection, Sequence
from pathlib import Path

import torch

from src.common.content_hash import WEIGHTS_HASH_KEY, describe_hash, described_hash, file_sha256
from src.common.training_provenance import TRAINED_FROM_KEY
from src.decoder.action_limiter import Connection
from src.decoder.conditioning import ENCODER_STREAMS, ConditioningReader, frozen_reader, frozen_readers
from src.decoder.datamodels import DecoderMeasurement, DecoderTrainingConfig, StructureDecoderConfig
from src.decoder.network import StructureDecoderNetwork

MODELS_DIRECTORY = Path("models") / "decoder"
WEIGHTS_FILE = "weights.pt"
DESCRIPTION_FILE = "model.json"
CONNECTIONS_FILE = "connections.json"
CHECKPOINTS_DIRECTORY = "checkpoints"

CONNECTIONS_HASH_KEY = "connections_sha256"

# section 8): judged on Kaggle only.
EVERYTHING_KEY = "trained_on_everything"

PRIOR_KEY = "prior"

READER_KEY = "reader_training"
# In a reader's training description: the frozen network (release) each conditioning stream reads, by stream name.
CONDITIONERS_KEY = "conditioners"
# Analog-RAG bank name in `reader_training`.
ANALOG_BANK_KEY = "analog_bank"


class StructureDecoderRepository:
    """Saves and loads structure decoders by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / MODELS_DIRECTORY
        # Share frozen conditioner networks (fp/rte/nat) and analog banks across ensemble writers and judges loaded
        # from this repository to avoid duplicate GPU memory and load time.
        self._conditioner_cache: dict[tuple[str, str, str, bool], ConditioningReader] = {}
        self._analog_bank_cache: dict[tuple[str, bool, bool], object] = {}
        self._analog_retriever_cache: dict[tuple, object] = {}

    def _shared_conditioner(
        self, stream: str, network_name: str, device: torch.device, local_scoring: bool
    ) -> ConditioningReader:
        kind_key = "encoder" if stream in ENCODER_STREAMS else stream
        key = (kind_key, network_name, str(device), local_scoring)
        cached = self._conditioner_cache.get(key)
        if cached is None:
            cached = frozen_reader(self.directory.parent.parent, stream, network_name, device, local_scoring)
            self._conditioner_cache[key] = cached
        return cached

    def exists(self, name: str) -> bool:
        return (self.directory / name / WEIGHTS_FILE).exists()

    def save(
        self,
        name: str,
        network: StructureDecoderNetwork,
        training_config: DecoderTrainingConfig,
        measurements: Sequence[DecoderMeasurement],
        trained_on_everything: bool = False,
        prior: dict | None = None,
        reader: dict | None = None,
        trained_from: dict | None = None,
    ) -> Path:
        """Write the decoder `name`, replacing one of that name."""
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(network.state_dict(), directory / WEIGHTS_FILE)
        self.connections_path(name).unlink(missing_ok=True)
        description = {
            "network": network.config.model_dump(mode="json"),
            "training": training_config.model_dump(mode="json"),
            "measurements": [measurement.model_dump(mode="json") for measurement in measurements],

            WEIGHTS_HASH_KEY: file_sha256(directory / WEIGHTS_FILE),
        }
        if trained_on_everything:
            description[EVERYTHING_KEY] = True
        if prior is not None:
            description[PRIOR_KEY] = prior
        if reader is not None:
            description[READER_KEY] = reader
        if trained_from is not None:
            description[TRAINED_FROM_KEY] = trained_from
        (directory / DESCRIPTION_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
        return directory

    def load(
        self,
        name: str,
        device: torch.device,
        *,
        load_analog_retriever: bool = True,
        include_analog_smiles: bool = True,
        include_analog_catalog: bool = True,
    ) -> StructureDecoderNetwork:
        """The decoder `name`, on `device`, ready to judge."""
        network = StructureDecoderNetwork(self.network_config(name))
        network.load_state_dict(torch.load(self.weights_path(name), map_location=device, weights_only=True))
        network = network.to(device).eval()
        local_scoring = not self._description(name).get(EVERYTHING_KEY, False)
        if network.config.streams:
            # A writer trained with conditioning streams reads them at run time too: the frozen networks its release
            # names are loaded beside it, and the writer and the judge hand their vectors to `read`. A decoder trained
            # on everything reads networks trained on everything (Kaggle only), which a local reading refuses.
            named = self.conditioners(name)
            missing: dict[str, str] = {}
            found: dict[str, ConditioningReader] = {}
            for stream, cond_name in named.items():
                kind_key = "encoder" if stream in ENCODER_STREAMS else stream
                key = (kind_key, cond_name, str(device), local_scoring)
                cached = self._conditioner_cache.get(key)
                if cached is not None:
                    found[stream] = cached
                else:
                    missing[stream] = cond_name
            if missing:
                loaded = frozen_readers(
                    self.directory.parent.parent,
                    missing,
                    device,
                    local_scoring=local_scoring,
                )
                for stream, reader in loaded.items():
                    kind_key = "encoder" if stream in ENCODER_STREAMS else stream
                    self._conditioner_cache[(kind_key, missing[stream], str(device), local_scoring)] = reader
                    found[stream] = reader
            network.conditioners = {stream: found[stream] for stream in named}
        if network.config.analog_stream is not None and load_analog_retriever:
            from src.decoder.analog_bank import BankAnalogRetriever
            from src.decoder.repository.analog_bank_repository import AnalogBankRepository

            bank_name = self.analog_bank(name)
            if bank_name is None:
                raise ValueError(f"the decoder {name!r} reads analog_stream but names no analog bank")
            data_dir = self.directory.parent.parent
            bank_key = (bank_name, include_analog_smiles, include_analog_catalog)
            bank = self._analog_bank_cache.get(bank_key)
            if bank is None:
                bank = AnalogBankRepository(data_dir).load(
                    bank_name,
                    include_smiles=include_analog_smiles,
                    include_catalog=include_analog_catalog,
                )
                self._analog_bank_cache[bank_key] = bank
            conditioners = getattr(network, "conditioners", {})
            bank_encoder = bank.manifest["encoder_network"]
            rte_name = self.conditioners(name).get("rte") if network.config.streams else None
            encoder = (
                conditioners["rte"]
                if rte_name == bank_encoder and "rte" in conditioners
                else self._shared_conditioner("rte", bank_encoder, device, local_scoring=local_scoring)
            )
            retriever_key = (
                bank_key,
                id(encoder),
                network.config.analog_stream,
                str(device),
                tuple(network.config.adducts),
            )
            retriever = self._analog_retriever_cache.get(retriever_key)
            if retriever is None:
                retriever = BankAnalogRetriever(
                    bank,
                    encoder,
                    network.config.analog_stream,
                    device,
                    network.config.adducts,
                    allow_missing_catalog=not include_analog_catalog,
                )
                self._analog_retriever_cache[retriever_key] = retriever
            network.analog_retriever = retriever
        return network

    def analog_bank(self, name: str) -> str | None:
        """The analog bank name stored for `name`, or None if none is configured."""
        return (self.reader_training(name) or {}).get(ANALOG_BANK_KEY)

    def conditioners(self, name: str) -> dict[str, str]:
        """The frozen network each conditioning stream of the decoder `name` reads, by stream; empty for a decoder
        without streams. Raises ValueError when a stream names none."""
        streams = [stream.name for stream in self.network_config(name).streams]
        named = (self.reader_training(name) or {}).get(CONDITIONERS_KEY, {})
        missing = [stream for stream in streams if stream not in named]
        if missing:
            raise ValueError(f"the decoder {name!r} reads the stream {missing[0]!r} but names no network for it")
        return {stream: named[stream] for stream in streams}

    def network_config(self, name: str) -> StructureDecoderConfig:
        """The shape of the decoder `name`, its vocabulary included, without its weights. Raises FileNotFoundError
        when it wasn't trained."""
        return StructureDecoderConfig.model_validate(self._description(name)["network"])

    def training_config(self, name: str) -> DecoderTrainingConfig:
        """How the decoder `name` was trained. Raises FileNotFoundError when it wasn't."""
        return DecoderTrainingConfig.model_validate(self._description(name)["training"])

    def _description(self, name: str) -> dict:
        if not self.exists(name):
            raise FileNotFoundError(f"no structure decoder {name!r} in {self.directory}: run decoder train first")
        return json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))

    def prior(self, name: str) -> dict | None:
        """How the prior `name` was trained on structures alone (its corpus, its shares); None for a decoder that is
        not a prior."""
        return self._description(name).get(PRIOR_KEY)

    def reader_training(self, name: str) -> dict | None:
        return self._description(name).get(READER_KEY)

    def corpus(self, name: str) -> str | None:
        description = self._description(name)
        trained = description.get(PRIOR_KEY) or description.get(READER_KEY)
        if trained is None:
            return None
        if "corpus" in trained:
            return trained["corpus"]
        prior_name = trained.get("prior")
        if prior_name and self.exists(prior_name):
            prior_info = self.prior(prior_name)
            return None if prior_info is None else prior_info.get("corpus")
        return None

    def trained_on_everything(self, name: str) -> bool:
        """Whether the decoder `name` was trained on every structure, the validation and tuning ones included
        (`decoder train --everything`, or a fine-tune of such a decoder): a local score of it means nothing. False
        for a description written before the marker existed, and for a decoder that doesn't exist."""
        description = self.directory / name / DESCRIPTION_FILE
        return description.is_file() and bool(json.loads(description.read_text(encoding="utf-8")).get(EVERYTHING_KEY))

    def weights_path(self, name: str) -> Path:
        return self.directory / name / WEIGHTS_FILE

    def checkpoint_directory(self, name: str) -> Path:
        return self.directory / name / CHECKPOINTS_DIRECTORY

    def weights_hash(self, name: str) -> str | None:
        return described_hash(self.directory / name / DESCRIPTION_FILE)

    def store_weights_hash(self, name: str) -> str:
        """Compute the hash of the weights of the decoder `name` and store it in its description. Returns it."""
        return describe_hash(self.directory / name / DESCRIPTION_FILE, self.weights_path(name))

    def measurements(self, name: str) -> list[DecoderMeasurement]:
        description = json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        return [DecoderMeasurement.model_validate(measurement) for measurement in description["measurements"]]

    def connections_path(self, name: str) -> Path:
        return self.directory / name / CONNECTIONS_FILE

    def save_connections(self, name: str, connections: Collection[Connection]) -> Path:
        if not self.exists(name):
            raise FileNotFoundError(f"no structure decoder {name!r} in {self.directory}: run decoder train first")
        path = self.connections_path(name)
        rows = sorted((list(connection) for connection in connections), key=str)
        path.write_text(json.dumps(rows) + "\n", encoding="utf-8")
        self.store_connections_hash(name)
        return path

    def connections(self, name: str) -> frozenset[Connection]:
        """The table of connections of the decoder `name`. Raises FileNotFoundError when it has none."""
        path = self.connections_path(name)
        if not path.exists():
            raise FileNotFoundError(
                f"no table of connections for the structure decoder {name!r} at {path}: run decoder connections {name}"
            )
        return frozenset(
            (first, second, order) for first, second, order in json.loads(path.read_text(encoding="utf-8"))
        )

    def connections_hash(self, name: str) -> str | None:
        """The SHA-256 of the table of connections of the decoder `name`, as stored when it was written; None when
        it has none."""
        return described_hash(self.directory / name / DESCRIPTION_FILE, CONNECTIONS_HASH_KEY)

    def store_connections_hash(self, name: str) -> str:
        """Compute the hash of the table of connections of the decoder `name` and store it in its description.
        Returns it."""
        return describe_hash(
            self.directory / name / DESCRIPTION_FILE, self.connections_path(name), CONNECTIONS_HASH_KEY
        )
