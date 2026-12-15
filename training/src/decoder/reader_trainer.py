
import copy
import logging
import math
import signal
import threading
import time
from collections.abc import Callable, Sequence

import numpy as np
import torch
from pydantic import ConfigDict
from torch.nn import functional

from src.common.datamodels import FrozenModel
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.common.standard_error import KeptStep, clustered_standard_error, kept_step
from src.decoder.base import BaseAnalogRetriever
from src.decoder.bit_corruption import likeliest_bits
from src.decoder.bit_trainer import identity_differences
from src.decoder.conditioning import ConditioningReader, CosineCalibration, calibrated_vectors
from src.decoder.datamodels import (
    DecoderMeasurement,
    DecoderTrainingConfig,
    PriorTrainingConfig,
    ReaderTrainingConfig,
    StructureArrays,
    StructureDecoderConfig,
)
from src.decoder.network import StructureDecoderNetwork, cortex_parameter, pretrained_writer_parameter
from src.decoder.peak_groups import merged_group_peaks, named_intensity_share
from src.decoder.peak_names import CompactNames, name_feature_tensor
from src.decoder.piece_first_rows import PieceFirstDrawer, PieceFirstRows
from src.decoder.structure_tokens import PADDING_TOKEN
from src.decoder.trainer import (
    GIVEN,
    TIMED_STEPS,
    StructureDecoderTrainer,
    StructurePriorTrainer,
    check_not_collapsed,
    step_with_scaler,
    targets_after_given,
    training_autocast_dtype,
)
from src.fingerprint.base import BaseMeasurementReader
from src.spectra.datamodels import PeakArrays

logger = logging.getLogger(__name__)
# What a loss reads of a step's structures.
STRUCTURE_FIELDS = ("tokens", "heavy_atoms", "hydrogens")
# The seed of the piece-first draws, past the trainer's (`seed`) and the simulated drawer's (`seed` + 1).
PIECE_FIRST_SEED_OFFSET = 2

# and noise), so that a step's pairs, structures and records are drawn as without them.
AUGMENT_SEED_OFFSET = 3
# The chemistry domains of `ReaderTrainingConfig.measured_domain_shares`, in its order (`ChemistryDomain`'s values).
MEASURED_DOMAINS = ("natural-product", "organizer", "other-public")
# A noise peak's height, between these shares of its spectrum's largest (square roots of intensities, as read).
NOISE_HEIGHTS = (0.02, 0.15)


class MeasuredPairs(FrozenModel):
    """The measured spectra phase B draws, with the structures they are of."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # The spectra, cleaned; with their condition features when the decoder reads them.
    peak_arrays: PeakArrays
    # Each spectrum's adduct group, numbered so that a structure's groups are consecutive (`adduct_group_codes`), and
    # each group's structure, as its row of `structures`.
    group_codes: np.ndarray
    group_structures: np.ndarray
    # One row a structure with spectra, in the decoder's vocabulary (a row of zeros for one it can't read).
    structures: StructureArrays
    # The rows of `structures` that are drawn: readable, and neither a tuning structure nor a tautomer of one.
    drawable: np.ndarray
    # Each structure's fingerprint bits, packed (`np.packbits`), for a decoder with a fingerprint head.
    fingerprints: np.ndarray | None = None
    # Each spectrum's peaks named under its true structure's formula, for a decoder that reads names (kept in CPU
    # memory; a step's rows are moved over).
    names: CompactNames | None = None

    # domain as its place in `MEASURED_DOMAINS`; each spectrum's ion of its true structure's formula under its adduct
    # (for `formula_ion_loss`); and each structure's vector by a conditioning stream's network (its z', for a stream
    # calibrated on measured pairs; NaN where unknown).
    domains: np.ndarray | None = None
    formula_ion_mzs: np.ndarray | None = None
    structure_vectors: dict[str, np.ndarray] | None = None

    # self and tautomer hits from retrieved analogs during training.
    connectivity_keys: tuple[str, ...] | None = None
    structure_keys: tuple[str, ...] | None = None


class SimulatedPairs(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Each record's structure, as its row of the corpus' arrays (`StructureCorpusRepository.arrays`).
    corpus_rows: np.ndarray
    # The kept ions of each record under each grid adduct, by increasing m/z, 0 after its last [records, adducts,
    # ions]; and the stored bytes `round(255 x sqrt(share))` of each ion under each energy setting [records,
    # adducts, ions, settings].
    mzs: np.ndarray
    roots: np.ndarray
    # Each record's precursor m/z under each grid adduct, from its exact mass [records, adducts].
    precursor_mzs: np.ndarray
    # Each grid adduct's place in the decoder's adducts, and each energy setting's condition features (the grid's
    # instrument and energies, as a measured spectrum's are computed) [settings, features].
    adduct_codes: np.ndarray
    setting_conditions: np.ndarray


class SimulatedMixSource(FrozenModel):
    """One synthetic record store inside a weighted multi-store simulated training mix."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    pairs: SimulatedPairs
    weight: float
    adduct_chances: tuple[float, ...] | None = None


class DualSimulatedPairs(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    sources: tuple[SimulatedMixSource, ...]


class TrainingReaders(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    measured: tuple[BaseMeasurementReader, ...]
    # Each row of `MeasuredPairs.structures`: the place in `measured` of its reader; -1: none, the stream hidden.
    reader_of_structure: np.ndarray
    simulated: BaseMeasurementReader | None = None


class TuningAnswers(FrozenModel):
    """What a measure on the tuning structures returns: the isomer rank, and the loss a token of the true structures
    with the peaks and from the formula alone (a diagnostic)."""

    isomer_rank: float
    tuning_loss: float | None = None
    tuning_loss_formula_alone: float | None = None
    # Review B3: each question's reciprocal rank, in the questions' order, and the standard error of their mean. With
    # them the trainer says how far the kept step led the runner-up on the same questions. None from a measure that
    # gives only the mean.
    question_ranks: tuple[float, ...] | None = None
    isomer_rank_standard_error: float | None = None


def adduct_group_codes(
    structure_of_spectrum: np.ndarray, sources: np.ndarray, adduct_codes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each spectrum's adduct group (its structure, its source and its adduct), numbered in the order of the
    structure first, and each group's structure.

    Example: structures (1, 0, 1, 1), sources (a, a, a, b), one adduct: the groups are (0, a), (1, a), (1, b), and the
    spectra's codes 1, 0, 1, 2."""
    _, source_codes = np.unique(np.asarray(sources).astype(str), return_inverse=True)
    triples = np.stack([np.asarray(structure_of_spectrum), source_codes, np.asarray(adduct_codes)], axis=1)
    groups, codes = np.unique(triples, axis=0, return_inverse=True)
    return codes.reshape(-1).astype(np.int64), groups[:, 0].astype(np.int64)


def measured_adduct_chances(pairs: MeasuredPairs, adduct_codes: np.ndarray) -> np.ndarray:
    """The chance that a drawn measured pair is of each of `adduct_codes` (the decoder's places of a grid's adducts),
    among them: a structure is drawn evenly and one of its groups evenly, so a group weighs one over its structure's
    groups. Example: one structure with an `[M+H]+` and an `[M-H]-` group and one with an `[M+H]+` group alone give
    0.75 and 0.25. Even chances when no drawn pair is of any of them."""
    group_adducts = np.zeros(len(pairs.group_structures), dtype=np.int64)
    group_adducts[pairs.group_codes] = pairs.peak_arrays.adduct_codes
    groups_of_structure = np.bincount(pairs.group_structures, minlength=len(pairs.structures.tokens))
    drawn = np.zeros(len(pairs.structures.tokens), dtype=bool)
    drawn[pairs.drawable] = True
    share_of_structure = 1.0 / np.maximum(groups_of_structure[pairs.group_structures], 1)
    weights = np.where(drawn[pairs.group_structures], share_of_structure, 0.0)
    chances = np.array([weights[group_adducts == code].sum() for code in adduct_codes], dtype=np.float64)
    if chances.sum() <= 0:
        return np.full(len(adduct_codes), 1.0 / len(adduct_codes))
    return chances / chances.sum()


class GroupedDecoderTrainer:

    def __init__(
        self,
        config: ReaderTrainingConfig,
        device: torch.device,
        checkpoint_repository: TrainingCheckpointRepository | None = None,
        identity: dict | None = None,
    ):
        if abs(sum(config.group_size_chances) - 1.0) > 1e-6:
            raise ValueError("the chances of a group's sizes add up to 1")
        self.config = config
        self.device = device
        self.checkpoint_repository = checkpoint_repository
        self.identity = {"settings": config.model_dump(mode="json"), **(identity or {})}
        self.stopped = False
        self.last_step = 0
        self._stop_signalled = False
        # After `train`: the kept step beside its runner-up (review B3), None without a measure; and each measured
        # step's reciprocal ranks by question, of this chunk's measurements.
        self.kept: KeptStep | None = None
        self._question_ranks: dict[int, tuple[float, ...]] = {}

        self._augment: torch.Generator | None = None
        self._conditioners: dict[str, ConditioningReader] = {}
        self._analog_retriever: BaseAnalogRetriever | None = None
        self._sim_analog_encoder: ConditioningReader | None = None
        self._analog_calibration: CosineCalibration | None = None
        self._pair_connectivity_keys: np.ndarray | None = None
        self._pair_structure_keys: np.ndarray | None = None
        self._corpus_connectivity_keys: np.ndarray | None = None
        self._corpus_structure_keys: np.ndarray | None = None

    def _augments(self, network_config: StructureDecoderConfig | None = None) -> bool:
        """Whether a setting of the writer's sweep or Basal-Cortex draws numbers of its own."""
        config = self.config
        return bool(
            config.intensity_jitter
            or config.simulated_noise_peaks
            or config.simulated_mass_jitter_ppm
            or config.analog_dropout
            or config.analog_slot_dropout
            or config.analog_calibrate
            or config.cortex_step_dropout
            or (network_config is not None and network_config.cortex is not None)
            or any(stream.dropout or stream.measured == "calibrated" for stream in config.conditioning or ())
        )

    def _check_sweep_inputs(
        self,
        network_config: StructureDecoderConfig,
        pairs: MeasuredPairs,
        conditioners: dict[str, ConditioningReader] | None,
        analog_retriever: BaseAnalogRetriever | None = None,
        sim_analog_encoder: ConditioningReader | None = None,
        analog_calibration: CosineCalibration | None = None,
    ) -> None:
        """Raise ValueError when a setting of the writer's sweep lacks what it reads."""
        config = self.config
        if config.measured_domain_shares is not None and pairs.domains is None:
            raise ValueError("measured pairs drawn by chemistry domain need each structure's domain")
        if config.measured_domain_shares is not None and config.measured_adduct_shares is not None:
            raise ValueError("cannot combine measured_domain_shares and measured_adduct_shares")
        if config.measured_adduct_shares is not None and len(config.measured_adduct_shares) != len(
            network_config.adducts
        ):
            raise ValueError(
                f"measured_adduct_shares length ({len(config.measured_adduct_shares)}) must match "
                f"network_config.adducts ({len(network_config.adducts)})"
            )
        if network_config.reads_formula_ion and pairs.formula_ion_mzs is None:
            raise ValueError("a decoder that reads the formula's ion trains with each spectrum's formula ion")
        if network_config.analog_stream is not None and analog_retriever is None:
            raise ValueError("a decoder with analog_stream needs an analog_retriever")
        if config.analog_calibrate:
            truths = pairs.structure_vectors or {}
            if analog_calibration is None or ("analog" not in truths and "rte" not in truths):
                raise ValueError(
                    "analog_calibrate requires analog_calibration and pairs.structure_vectors['rte'|'analog']"
                )
        if (
            sim_analog_encoder is not None
            and analog_retriever is not None
            and sim_analog_encoder.features != analog_retriever.encoder.features
        ):
            raise ValueError("sim_analog_encoder embedding width must match analog_retriever.encoder")
        streams = {stream.name: stream for stream in network_config.streams}
        for conditioning in config.conditioning or ():
            if conditioning.stream not in streams:
                raise ValueError(f"the conditioning stream {conditioning.stream!r} is not a stream of the decoder")
            reader = (conditioners or {}).get(conditioning.stream)
            if reader is None:
                raise ValueError(f"the conditioning stream {conditioning.stream!r} needs its frozen network")
            if reader.features != streams[conditioning.stream].features:
                wanted = streams[conditioning.stream].features
                raise ValueError(f"the stream {conditioning.stream!r} reads {wanted} numbers a token")
            if network_config.spectra_per_reading != 1:
                raise ValueError("a conditioning stream is built for a decoder that reads one spectrum at a time")
            if conditioning.measured == "calibrated" and (
                reader.calibration is None or conditioning.stream not in (pairs.structure_vectors or {})
            ):
                raise ValueError("a stream calibrated on measured pairs needs its cosines and the structures' vectors")

    def train(
        self,
        network: StructureDecoderNetwork,
        pairs: MeasuredPairs,
        corpus: StructureArrays,
        measure: Callable[[StructureDecoderNetwork], TuningAnswers] | None = None,
        keep: Callable[[StructureDecoderNetwork, list[DecoderMeasurement]], None] | None = None,
        snapshot: Callable[[StructureDecoderNetwork, int, list[DecoderMeasurement]], None] | None = None,
        simulated: SimulatedPairs | DualSimulatedPairs | None = None,
        readers: TrainingReaders | None = None,
        measure_stream_off: Callable[[StructureDecoderNetwork], TuningAnswers] | None = None,
        resume: bool = False,
        stop_at: int | None = None,
        stop_after_minutes: float | None = None,
        others_waiting: Callable[[], bool] | None = None,
        keep_step: int | None = None,
        piece_first: PieceFirstRows | None = None,
        conditioners: dict[str, ConditioningReader] | None = None,
        observe_draws: Callable[[int, torch.Tensor, torch.Tensor | None, np.ndarray | None], None] | None = None,
        analog_retriever: BaseAnalogRetriever | None = None,
        corpus_connectivity_keys: np.ndarray | None = None,
        corpus_structure_keys: np.ndarray | None = None,
        sim_analog_encoder: ConditioningReader | None = None,
        analog_calibration: CosineCalibration | None = None,
    ) -> tuple[StructureDecoderNetwork, list[DecoderMeasurement]]:
        """The decoder with the best isomer rank (`measure`), or the last one without a measure, and every         measurement on the way."""
        config = self.config
        network_config = network.config
        if (piece_first is None) != (config.piece_first_share is None):
            raise ValueError("piece-first rows are drawn at the config's `piece_first_share` from a table: give both")
        if piece_first is not None and network_config.fingerprint_bits:
            raise ValueError("piece-first rows for a decoder with a fingerprint head are not built")
        if not len(pairs.drawable):
            raise ValueError("no structure with spectra to train on")
        if network_config.name_features and pairs.names is None:
            raise ValueError("a decoder that reads the peaks' names trains with the spectra's names")
        if network_config.fingerprint_bits and pairs.fingerprints is None:
            raise ValueError("a decoder with a fingerprint head trains with the structures' fingerprints")
        if readers is not None and network_config.bit_stream is None:
            raise ValueError("readings are shown as stream G: the decoder has none")
        if (resume or stop_at is not None or stop_after_minutes is not None) and self.checkpoint_repository is None:
            raise ValueError("a run in chunks keeps checkpoints: give the trainer a checkpoint repository")
        self._check_sweep_inputs(
            network_config,
            pairs,
            conditioners,
            analog_retriever,
            sim_analog_encoder,
            analog_calibration,
        )
        self._conditioners = conditioners or {}
        self._analog_retriever = analog_retriever
        self._sim_analog_encoder = sim_analog_encoder
        self._analog_calibration = analog_calibration
        self._pair_connectivity_keys = pairs.connectivity_keys
        self._pair_structure_keys = pairs.structure_keys
        self._corpus_connectivity_keys = corpus_connectivity_keys
        self._corpus_structure_keys = corpus_structure_keys
        self.stopped = False
        torch.manual_seed(config.seed)
        generator = torch.Generator(device=self.device).manual_seed(config.seed)
        corpus_generator = torch.Generator().manual_seed(config.seed)
        self._augment = (
            torch.Generator(device=self.device).manual_seed(config.seed + AUGMENT_SEED_OFFSET)
            if self._augments(network_config)
            else None
        )
        structure_size = round(config.batch_size * config.structure_share) if len(corpus.tokens) else 0
        simulated_size = self._checked_simulated_size(network_config, corpus, simulated)
        pair_size = config.batch_size - structure_size - simulated_size
        if pair_size <= 0:
            raise ValueError("the structures alone and the simulated pairs leave no place for a measured pair")
        # From this step on the step drops its simulated pairs and reads the measured pairs and the structures alone

        measured_only_after = config.steps - config.measured_final_steps
        logger.info(
            "Phase B: a step of %d structures: %d measured pairs, %d structures alone, %d simulated pairs",
            config.batch_size,
            pair_size,
            structure_size,
            simulated_size,
        )
        draw = self._pair_drawer(
            pairs, network_config.spectra_per_reading, generator, pairs.domains, len(network_config.adducts)
        )
        draw_simulated = None
        if simulated_size:
            draw_simulated = self._simulated_drawer(network, simulated, corpus, pairs, readers)
        respell = None
        if piece_first is not None:
            if len(piece_first.measured_structures) != len(pairs.structures.tokens) or len(
                piece_first.corpus_structures
            ) != len(corpus.tokens):
                raise ValueError("the piece-first rows name a table structure for each measured and corpus structure")
            respell = PieceFirstDrawer(
                piece_first.table,
                config.piece_first_share,
                torch.Generator().manual_seed(config.seed + PIECE_FIRST_SEED_OFFSET),
                self.device,
            )
            held = (
                (piece_first.measured_structures[pairs.drawable] >= 0).sum(),
                (piece_first.corpus_structures >= 0).sum(),
            )
            logger.info(
                "Phase B: a row is spelled piece-first with the chance %.2f when the table holds its structure: %d "
                "of the %d drawn structures with spectra, %d of the corpus' %d",
                config.piece_first_share,
                int(held[0]),
                len(pairs.drawable),
                int(held[1]),
                len(corpus.tokens),
            )

        arrays = pairs.peak_arrays
        data = {
            "mzs": torch.as_tensor(arrays.mzs, device=self.device),
            "intensities": torch.as_tensor(arrays.intensities, device=self.device),
            "precursor_mzs": torch.as_tensor(arrays.precursor_mzs, device=self.device),
            "adduct_codes": torch.as_tensor(arrays.adduct_codes, device=self.device),
            "tokens": torch.as_tensor(pairs.structures.tokens, device=self.device),
            "heavy_atoms": torch.as_tensor(pairs.structures.heavy_atoms, device=self.device),
            "hydrogens": torch.as_tensor(pairs.structures.hydrogens, device=self.device),
        }
        if network_config.peak_condition_features:
            if arrays.conditions is None:
                raise ValueError("a decoder that tags peaks with their conditions trains with the spectra's conditions")
            data["conditions"] = torch.as_tensor(arrays.conditions, device=self.device)
        if network_config.fingerprint_bits:
            data["fingerprints"] = torch.as_tensor(pairs.fingerprints, device=self.device)
        if network_config.reads_formula_ion:
            data["formula_ion_mzs"] = torch.as_tensor(pairs.formula_ion_mzs, device=self.device)
        for stream, vectors in (pairs.structure_vectors or {}).items():
            data[f"vectors:{stream}"] = torch.as_tensor(vectors, device=self.device)
        if readers is not None:
            if len(readers.reader_of_structure) != len(pairs.structures.tokens):
                raise ValueError("the readers name one reader for each structure with spectra")
            data["reader_of_structure"] = torch.as_tensor(readers.reader_of_structure, device=self.device).long()
            logger.info(
                "Phase B: stream G from %d readers of the measured pairs (%d structures have none) and %s for the "
                "simulated pairs; hidden for %.0f%% of the readings",
                len(readers.measured),
                int((readers.reader_of_structure < 0).sum()),
                "a reader" if readers.simulated is not None else "none (hidden)",
                100 * config.stream_hidden_share,
            )

        prior_trainer = StructurePriorTrainer(
            network_config,
            PriorTrainingConfig(batch_size=max(structure_size, 1), group_shares=config.corpus_shares),
            self.device,
        )
        corpus_groups = torch.as_tensor(corpus.groups.astype(np.int64))
        members = [torch.nonzero(corpus_groups == code).flatten() for code in range(len(config.corpus_shares))]
        corpus_data = {
            "tokens": torch.as_tensor(corpus.tokens),
            "heavy_atoms": torch.as_tensor(corpus.heavy_atoms),
            "hydrogens": torch.as_tensor(corpus.hydrogens),
        }
        logger.info(
            "Phase B: %d structures with spectra drawn, %d groups, %d spectra; %d of a step's %d structures from the "
            "corpus of %d",
            len(pairs.drawable),
            len(pairs.group_structures),
            len(arrays.mzs),
            structure_size,
            config.batch_size,
            len(corpus.tokens),
        )

        network = network.to(self.device)
        if config.cross_attention_zero_start and not resume:
            network.zero_cross_attention_output()
        writer_rate = config.learning_rate if config.writer_learning_rate is None else config.writer_learning_rate
        cortex_rate = config.learning_rate if config.cortex_learning_rate is None else config.cortex_learning_rate
        named = list(network.named_parameters())
        has_cortex = network_config.cortex is not None
        has_differential_backbone = (
            config.backbone_learning_rate is not None
            or config.fp_stream_learning_rate is not None
            or config.frozen_backbone_steps is not None
            or config.unfreeze_warmup_steps is not None
        )
        if has_cortex and has_differential_backbone:
            raise ValueError("backbone_learning_rate / frozen_backbone_steps cannot be combined with cortex parameters")
        frozen_bb = config.frozen_backbone_steps or 0
        if has_cortex:
            writer_params = [p for n, p in named if pretrained_writer_parameter(n)]
            backbone_params = [p for n, p in named if not pretrained_writer_parameter(n) and not cortex_parameter(n)]
            cortex_params = [p for n, p in named if cortex_parameter(n)]
            parameter_groups = [
                {"params": writer_params, "lr": writer_rate, "role": "writer"},
                {"params": backbone_params, "lr": config.learning_rate, "role": "backbone"},
                {"params": cortex_params, "lr": cortex_rate, "role": "cortex"},
            ]
            logger.info(
                "Phase B (Cortex): writer %d tensors @ %.3g, backbone %d @ %.3g, cortex %d @ %.3g",
                len(writer_params),
                writer_rate,
                len(backbone_params),
                config.learning_rate,
                len(cortex_params),
                cortex_rate,
            )
        elif has_differential_backbone:
            backbone_rate = (
                config.learning_rate if config.backbone_learning_rate is None else config.backbone_learning_rate
            )
            fp_rate = backbone_rate if config.fp_stream_learning_rate is None else config.fp_stream_learning_rate
            frozen_writer = max(config.frozen_writer_steps or 0, frozen_bb)
            buckets: dict[str, list[torch.Tensor]] = {
                "writer": [],
                "fp_stream": [],
                "rte_stream": [],
                "backbone": [],
            }
            for param_name, param in named:
                if pretrained_writer_parameter(param_name):
                    buckets["writer"].append(param)
                elif param_name.startswith("streams.fp."):
                    buckets["fp_stream"].append(param)
                elif param_name.startswith("streams.rte."):
                    buckets["rte_stream"].append(param)
                else:
                    buckets["backbone"].append(param)
            parameter_groups = [
                {"params": buckets["writer"], "lr": writer_rate, "role": "writer"},
                {"params": buckets["fp_stream"], "lr": fp_rate, "role": "fp_stream"},
                {"params": buckets["rte_stream"], "lr": config.learning_rate, "role": "rte_stream"},
                {"params": buckets["backbone"], "lr": backbone_rate, "role": "backbone"},
            ]
            logger.info(
                "Phase B (Adapter Warm-Start): rte_stream %d @ %.3g, fp_stream %d @ %.3g (wait %d), "
                "backbone %d @ %.3g (wait %d), writer %d @ %.3g (wait %d), unfreeze_warmup=%s",
                len(buckets["rte_stream"]),
                config.learning_rate,
                len(buckets["fp_stream"]),
                fp_rate,
                frozen_bb,
                len(buckets["backbone"]),
                backbone_rate,
                frozen_bb,
                len(buckets["writer"]),
                writer_rate,
                frozen_writer,
                config.unfreeze_warmup_steps,
            )
        else:
            parameter_groups = [
                {"params": [p for n, p in named if pretrained_writer_parameter(n)], "lr": writer_rate},
                {"params": [p for n, p in named if not pretrained_writer_parameter(n)], "lr": config.learning_rate},
            ]
            logger.info(
                "Phase B: the pretrained writer's %d tensors at a learning rate of %.3g, the other %d at %.3g; the "
                "cross-attention's output %s",
                len(parameter_groups[0]["params"]),
                writer_rate,
                len(parameter_groups[1]["params"]),
                config.learning_rate,
                "starts at zero" if config.cross_attention_zero_start else "starts at its initial weights",
            )
        active_groups = [group for group in parameter_groups if group["params"]]
        optimizer = torch.optim.AdamW(
            [{"params": g["params"], "lr": g["lr"]} for g in active_groups],
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, config.adam_beta2),
            fused=self.device.type == "cuda",
        )
        schedule = StructureDecoderTrainer(
            network_config, DecoderTrainingConfig(steps=config.steps, warmup_steps=config.warmup_steps), self.device
        )
        factor = schedule._learning_rate_factor
        frozen_backbone = config.cortex_frozen_backbone_steps or 0
        if has_cortex and (config.frozen_writer_steps or frozen_backbone):
            frozen_writer = max(config.frozen_writer_steps or 0, frozen_backbone)

            def _role_factor(role: str) -> Callable[[int], float]:
                if role == "writer":
                    return lambda s: 0.0 if s < frozen_writer else factor(s)
                if role == "backbone":
                    return lambda s: 0.0 if s < frozen_backbone else factor(s)
                return factor

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [_role_factor(g["role"]) for g in active_groups])
            logger.info(
                "Phase B (Cortex): backbone frozen for first %d steps, writer frozen for first %d steps",
                frozen_backbone,
                frozen_writer,
            )
        elif has_differential_backbone:
            frozen_writer = max(config.frozen_writer_steps or 0, frozen_bb)
            ramp = config.unfreeze_warmup_steps or 0

            def _warm_role_factor(role: str) -> Callable[[int], float]:
                wait = frozen_writer if role == "writer" else (frozen_bb if role in ("fp_stream", "backbone") else 0)

                def _fn(step: int) -> float:
                    if wait and step < wait:
                        return 0.0
                    base = factor(step)
                    if wait and ramp > 0:
                        return base * min(1.0, (step - wait + 1) / ramp)
                    return base

                return _fn

            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, [_warm_role_factor(g["role"]) for g in active_groups]
            )
        elif config.frozen_writer_steps:
            # The pretrained writer's group (the first, when it has parameters) waits; the others follow the schedule.
            frozen = config.frozen_writer_steps

            def writer_factor(step: int) -> float:
                return 0.0 if step < frozen else factor(step)

            factors = [writer_factor if parameter_groups[0]["params"] else factor] + [factor] * (
                len(optimizer.param_groups) - 1
            )
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factors)
            logger.info("Phase B: the pretrained writer keeps its weights for the first %d steps", frozen)
        else:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        amp_dtype = training_autocast_dtype(self.device)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
        if scaler.is_enabled():
            logger.info("Phase B: mixed precision in float16 with GradScaler on CUDA compute capability < 8.0")
        run = {
            "step": 0,
            "measurements": [],
            "best_rank": -math.inf,
            "running_loss": 0.0,
            "running_steps": 0,
            # The window's largest gradient norm (before clipping) and largest step loss: where a divergence starts.

            "largest_gradient": 0.0,
            "largest_step_loss": 0.0,
            "timed_loss": None,
            "seconds": 0.0,
        }
        best_state = None
        if resume:
            run, best_state = self._resumed(
                network, optimizer, scheduler, generator, corpus_generator, draw_simulated, respell, scaler
            )
        elif self.checkpoint_repository is not None and self.checkpoint_repository.exists():
            raise ValueError(
                f"{self.checkpoint_repository.directory} already holds a checkpoint: resume it or train under another "
                "name"
            )
        measurements: list[DecoderMeasurement] = run["measurements"]
        chunk_started = time.perf_counter()
        extra_minutes = 0.0
        first_step = run["step"] + 1
        last_step = config.steps if config.stop_after is None else min(config.steps, config.stop_after)
        if keep_step is not None:
            # Review B2: the training ends at the named step, under the schedule of `steps`, and keeps its weights.
            if not 1 <= keep_step <= last_step:
                raise ValueError(f"the kept step is one of the training's {last_step} steps, not {keep_step}")
            last_step = keep_step
        last_checkpoint = time.perf_counter()
        on_gpu = self.device.type == "cuda"
        if on_gpu:
            torch.set_float32_matmul_precision("high")
        gpu_running_loss = torch.zeros((), device=self.device, dtype=torch.float64) if on_gpu else None
        gpu_largest_grad = torch.zeros((), device=self.device, dtype=torch.float32) if on_gpu else None
        gpu_largest_loss = torch.zeros((), device=self.device, dtype=torch.float64) if on_gpu else None
        gpu_pending = False

        def flush_gpu_stats() -> None:
            nonlocal gpu_pending
            if not gpu_pending:
                return
            run["running_loss"] += float(gpu_running_loss)
            run["largest_gradient"] = max(run["largest_gradient"], float(gpu_largest_grad))
            run["largest_step_loss"] = max(run["largest_step_loss"], float(gpu_largest_loss))
            gpu_running_loss.zero_()
            gpu_largest_grad.zero_()
            gpu_largest_loss.zero_()
            gpu_pending = False

        def save_checkpoint(step: int) -> None:
            flush_gpu_stats()
            run["step"] = step
            self.last_step = step
            run["seconds_now"] = run["seconds"] + time.perf_counter() - chunk_started
            self._save_checkpoint(
                network, optimizer, scheduler, generator, corpus_generator, draw_simulated, run, respell, scaler
            )

        previous_handler = signal.signal(signal.SIGTERM, self._on_sigterm) if _main_thread() else None
        try:
            for step in range(first_step, last_step + 1):
                if stop_at is not None and step > stop_at:
                    save_checkpoint(step - 1)
                    logger.info("the chunk ends at step %d: checkpoint written", step - 1)
                    self.stopped = True
                    return network.eval(), measurements
                network.train()
                if has_cortex and frozen_backbone > 0:
                    unfreeze_backbone = step > frozen_backbone
                    for param_name, param in named:
                        if not cortex_parameter(param_name):
                            param.requires_grad_(unfreeze_backbone)
                elif has_differential_backbone:
                    unfreeze_bb = step > frozen_bb
                    unfreeze_writer = step > frozen_writer
                    for param in buckets["writer"]:
                        param.requires_grad_(unfreeze_writer and writer_rate > 0.0)
                    for param in buckets["fp_stream"]:
                        param.requires_grad_(unfreeze_bb and fp_rate > 0.0)
                    for param in buckets["backbone"]:
                        param.requires_grad_(unfreeze_bb and backbone_rate > 0.0)
                    for param in buckets["rte_stream"]:
                        param.requires_grad_(config.learning_rate > 0.0)
                simulated_now = simulated_size if step <= measured_only_after else 0
                if simulated_size and step == measured_only_after + 1:
                    logger.info(
                        "step %d: from here on no simulated pair: %d measured pairs and %d structures alone a step",
                        step,
                        pair_size,
                        structure_size,
                    )
                structures, spectra, present = draw(pair_size)
                hidden = torch.rand(pair_size, device=self.device, generator=generator) < config.hidden_share
                reading = self._reading(network, data, spectra, present, generator, pairs.names, structures, readers)
                optimizer.zero_grad(set_to_none=True)
                # Without piece-first rows the pairs' structures are read from the whole table, as ever. With them
                # the step's rows are taken out, a share spelled piece-first, and read by their place.
                pair_data, pair_rows = data, structures
                if respell is not None:
                    pair_data = respell.respelled(
                        {name: data[name][structures] for name in STRUCTURE_FIELDS},
                        piece_first.measured_structures[structures.cpu().numpy()],
                    )
                    pair_rows = torch.arange(pair_size, device=self.device)
                if on_gpu:
                    token_count_t = self._token_count_tensor(pair_data, pair_rows)
                    corpus_batch, corpus_places = None, None
                    if structure_size:
                        rows = prior_trainer.draws(members, corpus_generator)
                        corpus_batch = {
                            name: values[rows].to(self.device, non_blocking=True)
                            for name, values in corpus_data.items()
                        }
                        if respell is not None:
                            corpus_batch = respell.respelled(corpus_batch, piece_first.corpus_structures[rows.numpy()])
                        corpus_places = torch.arange(len(rows), device=self.device)
                        token_count_t = token_count_t + self._token_count_tensor(corpus_batch, corpus_places)
                    simulated_batch, simulated_reading, simulated_places = None, None, None
                    if simulated_now:
                        simulated_batch, simulated_reading = draw_simulated(simulated_now)
                        if respell is not None:
                            simulated_batch = respell.respelled(
                                simulated_batch, piece_first.corpus_structures[draw_simulated.last_corpus_rows]
                            )
                        simulated_places = torch.arange(simulated_now, device=self.device)
                        token_count_t = token_count_t + self._token_count_tensor(simulated_batch, simulated_places)
                    if observe_draws is not None:
                        observe_draws(
                            step,
                            structures,
                            rows if structure_size else None,
                            draw_simulated.last_corpus_rows if simulated_now else None,
                        )
                    pair_groups, pair_max_t = self._cuda_length_groups(pair_data, pair_rows)
                    len_tensors = list(pair_max_t)
                    corpus_groups: list[torch.Tensor] = []
                    corpus_len_start = len(len_tensors)
                    if corpus_batch is not None:
                        corpus_groups, corpus_max_t = self._cuda_length_groups(corpus_batch, corpus_places)
                        len_tensors.extend(corpus_max_t)
                    sim_groups: list[torch.Tensor] = []
                    sim_len_start = len(len_tensors)
                    if simulated_batch is not None:
                        sim_groups, sim_max_t = self._cuda_length_groups(simulated_batch, simulated_places)
                        len_tensors.extend(sim_max_t)

                    all_max_lens = torch.stack(len_tensors).cpu().tolist()
                    pair_max_lens = all_max_lens[: len(pair_groups)]
                    fingerprint_count_t = (~hidden).sum() if network_config.fingerprint_bits else None
                    step_loss_t = self._pair_batch_backward_cuda(
                        network,
                        pair_data,
                        reading,
                        pair_rows,
                        hidden,
                        pair_groups,
                        pair_max_lens,
                        token_count_t,
                        fingerprint_count_t,
                        amp_dtype,
                        scaler,
                    )
                    if corpus_batch is not None:
                        step_loss_t = step_loss_t + self._corpus_batch_backward_cuda(
                            network,
                            corpus_batch,
                            corpus_places,
                            corpus_groups,
                            all_max_lens[corpus_len_start : corpus_len_start + len(corpus_groups)],
                            token_count_t,
                            config.label_smoothing,
                            amp_dtype,
                            scaler,
                        )
                    if simulated_batch is not None:
                        shown = torch.zeros(simulated_now, dtype=torch.bool, device=self.device)
                        step_loss_t = step_loss_t + self._pair_batch_backward_cuda(
                            network,
                            simulated_batch,
                            simulated_reading,
                            simulated_places,
                            shown,
                            sim_groups,
                            all_max_lens[sim_len_start:],
                            token_count_t,
                            None,
                            amp_dtype,
                            scaler,
                        )
                    grad_norm = step_with_scaler(network, optimizer, scheduler, scaler)
                    step_avg = step_loss_t.double() / token_count_t.double()
                    gpu_running_loss += step_avg
                    grad_val = grad_norm.detach().float()
                    gpu_largest_grad = torch.maximum(
                        gpu_largest_grad, torch.where(torch.isfinite(grad_val), grad_val, gpu_largest_grad)
                    )
                    gpu_largest_loss = torch.maximum(gpu_largest_loss, step_avg)
                    gpu_pending = True
                    run["running_steps"] += 1
                else:
                    token_count = StructureDecoderTrainer._token_count(pair_data, pair_rows)
                    corpus_batch, corpus_places = None, None
                    if structure_size:
                        rows = prior_trainer.draws(members, corpus_generator)
                        corpus_batch = {
                            name: values[rows].to(self.device, non_blocking=True)
                            for name, values in corpus_data.items()
                        }
                        if respell is not None:
                            corpus_batch = respell.respelled(corpus_batch, piece_first.corpus_structures[rows.numpy()])
                        corpus_places = torch.arange(len(rows), device=self.device)
                        token_count += StructureDecoderTrainer._token_count(corpus_batch, corpus_places)
                    simulated_batch, simulated_reading, simulated_places = None, None, None
                    if simulated_now:
                        simulated_batch, simulated_reading = draw_simulated(simulated_now)
                        if respell is not None:
                            simulated_batch = respell.respelled(
                                simulated_batch, piece_first.corpus_structures[draw_simulated.last_corpus_rows]
                            )
                        simulated_places = torch.arange(simulated_now, device=self.device)
                        token_count += StructureDecoderTrainer._token_count(simulated_batch, simulated_places)
                    if observe_draws is not None:
                        observe_draws(
                            step,
                            structures,
                            rows if structure_size else None,
                            draw_simulated.last_corpus_rows if simulated_now else None,
                        )
                    read_with_peaks = ~hidden
                    fingerprint_count = int(read_with_peaks.sum()) if network_config.fingerprint_bits else 0
                    step_loss = 0.0
                    if network_config.cortex is not None:
                        pair_groups = StructureDecoderTrainer._length_groups(pair_data, pair_rows)
                        pair_max_lens = [
                            int((pair_data["tokens"][pair_rows[g]] != PADDING_TOKEN).sum(dim=1).max())
                            for g in pair_groups
                        ]
                        token_count_t = torch.as_tensor(token_count, device=self.device, dtype=torch.float32)
                        fp_count_t = (
                            torch.as_tensor(fingerprint_count, device=self.device, dtype=torch.float32)
                            if fingerprint_count
                            else None
                        )
                        step_loss += float(
                            self._cortex_pair_batch_backward(
                                network,
                                pair_data,
                                reading,
                                pair_rows,
                                hidden,
                                pair_groups,
                                pair_max_lens,
                                token_count_t,
                                fp_count_t,
                                amp_dtype,
                                scaler,
                            )
                        )
                    else:
                        for group in StructureDecoderTrainer._length_groups(pair_data, pair_rows):
                            tokens_loss, fingerprint_loss = self._pair_loss(
                                network, pair_data, reading, pair_rows, hidden, group, amp_dtype
                            )
                            loss = tokens_loss / token_count
                            if fingerprint_count:
                                loss = loss + config.fingerprint_weight * fingerprint_loss / fingerprint_count
                            if loss.requires_grad:
                                scaler.scale(loss).backward()
                            step_loss += float(tokens_loss.detach())
                    if corpus_batch is not None:
                        for group in StructureDecoderTrainer._length_groups(corpus_batch, corpus_places):
                            tokens_loss = (
                                prior_trainer._loss_sum(network, corpus_batch, group, config.label_smoothing, amp_dtype)
                                if config.label_smoothing
                                else prior_trainer._loss_sum(network, corpus_batch, group, autocast_dtype=amp_dtype)
                            )
                            if tokens_loss.requires_grad:
                                scaler.scale(tokens_loss / token_count).backward()
                            step_loss += float(tokens_loss.detach())
                    if simulated_batch is not None:

                        shown = torch.zeros(simulated_now, dtype=torch.bool, device=self.device)
                        if network_config.cortex is not None:
                            sim_groups = StructureDecoderTrainer._length_groups(simulated_batch, simulated_places)
                            sim_max_lens = [
                                int((simulated_batch["tokens"][simulated_places[g]] != PADDING_TOKEN).sum(dim=1).max())
                                for g in sim_groups
                            ]
                            token_count_t = torch.as_tensor(token_count, device=self.device, dtype=torch.float32)
                            step_loss += float(
                                self._cortex_pair_batch_backward(
                                    network,
                                    simulated_batch,
                                    simulated_reading,
                                    simulated_places,
                                    shown,
                                    sim_groups,
                                    sim_max_lens,
                                    token_count_t,
                                    None,
                                    amp_dtype,
                                    scaler,
                                )
                            )
                        else:
                            for group in StructureDecoderTrainer._length_groups(simulated_batch, simulated_places):
                                tokens_loss, _ = self._pair_loss(
                                    network,
                                    simulated_batch,
                                    simulated_reading,
                                    simulated_places,
                                    shown,
                                    group,
                                    amp_dtype,
                                )
                                sim_loss = tokens_loss / token_count
                                if sim_loss.requires_grad:
                                    scaler.scale(sim_loss).backward()
                                step_loss += float(tokens_loss.detach())
                    gradient = float(step_with_scaler(network, optimizer, scheduler, scaler))
                    run["running_loss"] += step_loss / token_count
                    run["running_steps"] += 1
                    if math.isfinite(gradient):
                        run["largest_gradient"] = max(run["largest_gradient"], gradient)
                    run["largest_step_loss"] = max(run["largest_step_loss"], step_loss / token_count)
                chunk_steps = step - first_step + 1
                if step in TIMED_STEPS or chunk_steps in TIMED_STEPS:
                    flush_gpu_stats()
                    if step in TIMED_STEPS:
                        run["timed_loss"] = run["running_loss"] / run["running_steps"]
                    seconds = (time.perf_counter() - chunk_started) / chunk_steps
                    logger.info(
                        "step %d: %.0f ms a step, so %d steps take about %.0f minutes; training loss %.3f; %.1f GB on "
                        "the device at most",
                        step,
                        seconds * 1000,
                        config.steps,
                        seconds * config.steps / 60,
                        run["running_loss"] / run["running_steps"],
                        torch.cuda.max_memory_allocated() / 1e9 if self.device.type == "cuda" else 0.0,
                    )
                if step % config.evaluate_every == 0 or step == last_step:
                    flush_gpu_stats()
                    if respell is not None:
                        logger.info(
                            "step %d: %d of the last %d rows were spelled piece-first", step, *respell.counts_since()
                        )
                    best_state = self._measured(
                        network,
                        step,
                        run,
                        scheduler,
                        measure,
                        measure_stream_off,
                        keep,
                        draw_simulated,
                        simulated,
                        best_state,
                    )
                if snapshot is not None and step % config.snapshot_every == 0:
                    snapshot(network, step, measurements)
                if self.checkpoint_repository is not None:
                    stop = self._stop_signalled or self.checkpoint_repository.stop_requested()
                    out_of_time = (
                        stop_after_minutes is not None
                        and time.perf_counter() - chunk_started > 60 * (stop_after_minutes + extra_minutes)
                        and step < last_step
                    )
                    if out_of_time and not stop and others_waiting is not None and not others_waiting():
                        # Nobody waits for the card: another period of steps, after a checkpoint, rather than the
                        # minutes of a next chunk's data reading with the card idle.
                        extra_minutes += stop_after_minutes
                        save_checkpoint(step)
                        last_checkpoint = time.perf_counter()
                        logger.info("step %d: nobody waits for the card, another %g minutes", step, stop_after_minutes)
                        out_of_time = False
                    if stop or out_of_time:
                        save_checkpoint(step)
                        logger.info(
                            "the chunk ends at step %d (%s): checkpoint written", step, "asked" if stop else "time"
                        )
                        self.stopped = True
                        return network.eval(), measurements
                    if step % config.checkpoint_every == 0 or (
                        time.perf_counter() - last_checkpoint > 60 * config.checkpoint_minutes
                    ):
                        save_checkpoint(step)
                        last_checkpoint = time.perf_counter()
        finally:
            if (has_cortex and frozen_backbone > 0) or has_differential_backbone:
                for _, param in named:
                    param.requires_grad_(True)
            if previous_handler is not None:
                signal.signal(signal.SIGTERM, previous_handler)
        if self.checkpoint_repository is not None and first_step <= last_step:
            save_checkpoint(last_step)
        if network_config.cross_attention_gate:
            logger.info(
                "The cross-attention's gates at the last step: %s",
                [round(g, 4) for g in network.cross_attention_gates()],
            )
        self.kept = self._kept_step(measurements, keep_step)
        if self.kept is not None:
            logger.info("%s", self.kept.text("isomer rank"))
        if best_state is not None and keep_step is None:
            network.load_state_dict(best_state)
        return network.eval(), measurements

    def _kept_step(self, measurements: list[DecoderMeasurement], keep_step: int | None) -> KeptStep | None:
        """The kept step beside its runner-up by the isomer rank, with the standard error of its lead on the same
        questions where both were measured in this chunk; None when no step was ranked."""
        ranked = [measurement for measurement in measurements if measurement.isomer_rank is not None]
        if not ranked:
            return None
        steps = [measurement.step for measurement in ranked]
        figures = [measurement.isomer_rank for measurement in ranked]
        errors = [measurement.isomer_rank_standard_error for measurement in ranked]
        chosen = kept_step(steps, figures, errors, kept=keep_step if keep_step in steps else None)
        own = self._question_ranks.get(chosen.step)
        lead_errors = {
            step: clustered_standard_error(np.asarray(own) - np.asarray(self._question_ranks[step]))
            for step in steps
            if own is not None and step != chosen.step and step in self._question_ranks
        }
        return kept_step(steps, figures, errors, lead_errors, kept=chosen.step, fixed=keep_step is not None)

    def _measured(
        self,
        network: StructureDecoderNetwork,
        step: int,
        run: dict,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        measure: Callable[[StructureDecoderNetwork], TuningAnswers] | None,
        measure_stream_off: Callable[[StructureDecoderNetwork], TuningAnswers] | None,
        keep: Callable[[StructureDecoderNetwork, list[DecoderMeasurement]], None] | None,
        draw_simulated: "SimulatedDrawer | DualSimulatedDrawer | None",
        simulated: SimulatedPairs | DualSimulatedPairs | None,
        best_state: dict | None,
    ) -> dict | None:
        """A measurement at `step`: logged, appended to `run`'s, checked for a collapse; the best weights so far
        returned (kept with the checkpoints too)."""
        measurements = run["measurements"]
        logger.info(
            "step %d: largest gradient norm %.3g, largest step loss %.4f, learning rates %s",
            step,
            run["largest_gradient"],
            run["largest_step_loss"],
            ", ".join(f"{rate:.3g}" for rate in scheduler.get_last_lr()),
        )
        run["largest_gradient"], run["largest_step_loss"] = 0.0, 0.0
        answers = measure(network) if measure is not None else None
        off = measure_stream_off(network) if measure_stream_off is not None else None
        measurement = DecoderMeasurement(
            step=step,
            training_loss=run["running_loss"] / max(run["running_steps"], 1),
            tuning_loss=None if answers is None else answers.tuning_loss,
            tuning_loss_formula_alone=None if answers is None else answers.tuning_loss_formula_alone,
            isomer_rank=None if answers is None else answers.isomer_rank,
            isomer_rank_stream_off=None if off is None else off.isomer_rank,
            isomer_rank_standard_error=None if answers is None else answers.isomer_rank_standard_error,
        )
        measurements.append(measurement)
        if answers is not None and answers.question_ranks is not None:
            self._question_ranks[step] = answers.question_ranks
        logger.info(
            "step %d: training loss %.4f; isomer rank %s (the stream off %s); tuning loss a token %s with the peaks, "
            "%s without",
            step,
            measurement.training_loss,
            _shown(measurement.isomer_rank)
            + (
                ""
                if measurement.isomer_rank_standard_error is None
                else f" ± {measurement.isomer_rank_standard_error:.4f}"
            ),
            _shown(measurement.isomer_rank_stream_off),
            _shown(measurement.tuning_loss),
            _shown(measurement.tuning_loss_formula_alone),
        )
        run["running_loss"], run["running_steps"] = 0.0, 0
        if draw_simulated is not None:
            logger.info(
                "step %d: simulated records drawn at least once so far: %d of %d",
                step,
                draw_simulated.drawn_count(),
                draw_simulated.total_records(),
            )
        previous = measurements[-2] if len(measurements) > 1 else None
        check_not_collapsed(
            "training loss", previous.training_loss if previous else run["timed_loss"], measurement.training_loss
        )
        check_not_collapsed("tuning loss", previous.tuning_loss if previous else None, measurement.tuning_loss)
        if answers is None:
            if keep is not None:
                keep(network, measurements)
        elif answers.isomer_rank > run["best_rank"]:
            run["best_rank"] = answers.isomer_rank
            best_state = copy.deepcopy(network.state_dict())
            if self.checkpoint_repository is not None:
                self.checkpoint_repository.save_kept(
                    {
                        "state": {k: v.detach().cpu().clone() for k, v in best_state.items()},
                        "step": step,
                        "measure": answers.isomer_rank,
                    }
                )
            if keep is not None:
                keep(network, measurements)
        return best_state



    def _save_checkpoint(
        self,
        network: StructureDecoderNetwork,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        generator: torch.Generator,
        corpus_generator: torch.Generator,
        draw_simulated: "SimulatedDrawer | DualSimulatedDrawer | None",
        run: dict,
        respell: PieceFirstDrawer | None = None,
        scaler: torch.amp.GradScaler | None = None,
    ) -> None:
        self.checkpoint_repository.save(
            {
                "identity": self.identity,
                "piece_first": None if respell is None else respell.state(),
                "step": run["step"],
                "network_state": {k: v.detach().cpu().clone() for k, v in network.state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                **({"scaler_state": scaler.state_dict()} if scaler is not None and scaler.is_enabled() else {}),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "generator": generator.get_state(),
                "corpus_generator": corpus_generator.get_state(),
                "simulated": None if draw_simulated is None else draw_simulated.state(),
                **({} if self._augment is None else {"augment": self._augment.get_state()}),
                "measurements": [m.model_dump(mode="json") for m in run["measurements"]],
                "run": {
                    key: run[key]
                    for key in (
                        "best_rank",
                        "running_loss",
                        "running_steps",
                        "largest_gradient",
                        "largest_step_loss",
                        "timed_loss",
                    )
                },
                "seconds": run["seconds_now"],
            },
            run["step"],
        )

    def _resumed(
        self,
        network: StructureDecoderNetwork,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        generator: torch.Generator,
        corpus_generator: torch.Generator,
        draw_simulated: "SimulatedDrawer | DualSimulatedDrawer | None",
        respell: PieceFirstDrawer | None = None,
        scaler: torch.amp.GradScaler | None = None,
    ) -> tuple[dict, dict | None]:
        """The run's state from the last checkpoint, everything put back as it was; and the kept weights."""
        checkpoint = self.checkpoint_repository.latest()
        if checkpoint is None:
            raise ValueError(f"no checkpoint to resume in {self.checkpoint_repository.directory}")
        differences = identity_differences(checkpoint["identity"], self.identity)
        if differences:
            raise ValueError("the checkpoint was made with other settings or inputs: " + "; ".join(differences))
        self.checkpoint_repository.clear_stop()
        network.load_state_dict(checkpoint["network_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        if scaler is not None and scaler.is_enabled() and checkpoint.get("scaler_state") is not None:
            scaler.load_state_dict(checkpoint["scaler_state"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if torch.cuda.is_available() and checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        generator.set_state(checkpoint["generator"])
        corpus_generator.set_state(checkpoint["corpus_generator"])
        if draw_simulated is not None:
            draw_simulated.restore(checkpoint["simulated"])
        if self._augment is not None:
            self._augment.set_state(checkpoint["augment"])
        if respell is not None:
            respell.restore(checkpoint["piece_first"])
        kept = self.checkpoint_repository.kept()
        run = {
            "step": checkpoint["step"],
            "measurements": [DecoderMeasurement.model_validate(m) for m in checkpoint["measurements"]],
            "seconds": checkpoint["seconds"],
            **checkpoint["run"],
        }
        logger.info("resumed at step %d", checkpoint["step"])
        return run, None if kept is None else kept["state"]

    def _on_sigterm(self, signum, frame) -> None:
        self._stop_signalled = True

    def _pair_drawer(
        self,
        pairs: MeasuredPairs,
        most: int,
        generator: torch.Generator,
        domains: np.ndarray | None = None,
        adduct_count: int | None = None,
    ) -> Callable[[int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """A draw of measured pairs: each pair's structure (its row of `pairs.structures`), its `most` spectra slots
        (spectra of one adduct group) and which slots are read. A group's spectra are in an order shuffled once; k
        spectra are a run of k in that order, from a place drawn evenly, so that any of them can be read."""
        config = self.config
        if config.measured_domain_shares is not None and config.measured_adduct_shares is not None:
            raise ValueError("cannot combine measured_domain_shares and measured_adduct_shares")
        shuffle = np.random.default_rng(config.seed).random(len(pairs.group_codes))
        by_group = np.lexsort((shuffle, pairs.group_codes))
        spectra_of_group = np.bincount(pairs.group_codes, minlength=len(pairs.group_structures))
        group_starts = np.concatenate([[0], np.cumsum(spectra_of_group)[:-1]])
        structure_count = len(pairs.structures.tokens)
        groups_of_structure = np.bincount(pairs.group_structures, minlength=structure_count)
        first_group = np.searchsorted(pairs.group_structures, np.arange(structure_count))
        drawable = pairs.drawable[groups_of_structure[pairs.drawable] > 0]
        if not len(drawable):
            raise ValueError("no structure to draw has a spectrum")
        on_device = {
            name: torch.as_tensor(values, device=self.device)
            for name, values in {
                "by_group": by_group,
                "spectra_of_group": spectra_of_group,
                "group_starts": group_starts,
                "groups_of_structure": groups_of_structure,
                "first_group": first_group,
                "drawable": drawable,
            }.items()
        }
        chances = torch.as_tensor(config.group_size_chances, device=self.device, dtype=torch.float)
        slots = torch.arange(most, device=self.device)
        weights = None
        group_weights = None
        if config.measured_domain_shares is not None:

            of_drawn = np.asarray(domains)[drawable]
            counts = np.bincount(of_drawn, minlength=len(MEASURED_DOMAINS))
            shares = np.asarray(config.measured_domain_shares, dtype=np.float64)[of_drawn]
            weights = torch.as_tensor(shares / np.maximum(counts[of_drawn], 1), device=self.device, dtype=torch.float)
        elif config.measured_adduct_shares is not None:
            shares = np.asarray(config.measured_adduct_shares, dtype=np.float64)
            if adduct_count is not None and len(shares) != adduct_count:
                raise ValueError(
                    f"measured_adduct_shares length ({len(shares)}) must match network_config.adducts ({adduct_count})"
                )
            group_adducts = np.zeros(len(pairs.group_structures), dtype=np.int64)
            group_adducts[pairs.group_codes] = pairs.peak_arrays.adduct_codes
            is_drawable = np.zeros(structure_count, dtype=bool)
            is_drawable[drawable] = True
            drawable_groups = np.flatnonzero(is_drawable[pairs.group_structures] & (spectra_of_group > 0))
            if not len(drawable_groups):
                raise ValueError("no drawable measured group has a spectrum")
            drawn_adducts = group_adducts[drawable_groups]
            if drawn_adducts.min() < 0 or drawn_adducts.max() >= len(shares):
                raise ValueError(
                    f"measured adduct code out of range for measured_adduct_shares of length {len(shares)}"
                )
            counts = np.bincount(drawn_adducts, minlength=len(shares))
            group_weights_np = shares[drawn_adducts] / np.maximum(counts[drawn_adducts], 1)
            if group_weights_np.sum() <= 0.0:
                raise ValueError("no drawable measured group has positive weight under measured_adduct_shares")
            on_device["drawable_groups"] = torch.as_tensor(drawable_groups, device=self.device)
            on_device["group_structures"] = torch.as_tensor(pairs.group_structures, device=self.device)
            group_weights = torch.as_tensor(group_weights_np, device=self.device, dtype=torch.float)

        def draw(count: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if group_weights is not None:
                group_places = torch.multinomial(group_weights, count, replacement=True, generator=generator)
                groups = on_device["drawable_groups"][group_places]
                structures = on_device["group_structures"][groups]
            else:
                places = (
                    torch.randint(len(drawable), (count,), device=self.device, generator=generator)
                    if weights is None
                    else torch.multinomial(weights, count, replacement=True, generator=generator)
                )
                structures = on_device["drawable"][places]
                offsets = (
                    torch.rand(count, device=self.device, generator=generator)
                    * on_device["groups_of_structure"][structures]
                )
                groups = on_device["first_group"][structures] + offsets.long()
            available = on_device["spectra_of_group"][groups]
            if most > 1:
                sizes = torch.multinomial(chances, count, replacement=True, generator=generator) + 1
                sizes = torch.minimum(sizes.clamp_max(most), available)
            else:
                sizes = torch.ones_like(available)
            start = (torch.rand(count, device=self.device, generator=generator) * available).long()
            places = (start[:, None] + slots[None, :]) % available[:, None]
            spectra = on_device["by_group"][on_device["group_starts"][groups][:, None] + places]
            return structures, spectra, slots[None, :] < sizes[:, None]

        return draw

    def _reading(
        self,
        network: StructureDecoderNetwork,
        data: dict[str, torch.Tensor],
        spectra: torch.Tensor,
        present: torch.Tensor,
        generator: torch.Generator,
        names: CompactNames | None = None,
        structures: torch.Tensor | None = None,
        readers: "TrainingReaders | None" = None,
    ) -> dict[str, torch.Tensor | None]:
        """What the reader reads for each pair: its group's spectra (`spectra`, the slots `present`) merged, a share         of the peaks dropped; one spectrum for a decoder that reads one at a time."""
        config = network.config
        peak_names = None
        if config.name_features and names is not None:
            peak_names = self._names(names, spectra)
        first = spectra[:, 0]
        read_stream = None
        if readers is not None:

            def read_stream(mzs: torch.Tensor, intensities: torch.Tensor) -> dict[str, torch.Tensor]:
                reader_of = data["reader_of_structure"][structures]
                probabilities = torch.zeros((len(spectra), config.bit_stream.bits), device=self.device)
                for place, reader in enumerate(readers.measured):
                    rows = reader_of == place
                    if bool(rows.any()):
                        probabilities[rows] = reader.read_slots(
                            mzs[rows],
                            intensities[rows],
                            data["precursor_mzs"][spectra[rows]],
                            data["adduct_codes"][spectra[rows]],
                            present[rows],
                        ).to(self.device)
                return self._stream(network, probabilities, reader_of >= 0, generator)

        truths = {
            name.split(":", 1)[1]: values[structures]
            for name, values in data.items()
            if name.startswith("vectors:") and structures is not None
        }
        excluded_conns = (
            [self._pair_connectivity_keys[int(s)] for s in structures.tolist()]
            if self._pair_connectivity_keys is not None and structures is not None
            else None
        )
        excluded_structs = (
            [self._pair_structure_keys[int(s)] for s in structures.tolist()]
            if self._pair_structure_keys is not None and structures is not None
            else None
        )
        target_heavy_atoms = data["heavy_atoms"][structures] if structures is not None else None
        target_hydrogens = data["hydrogens"][structures] if structures is not None else None
        return self._assembled(
            network,
            data["mzs"][spectra],
            data["intensities"][spectra] * present[..., None],
            data["conditions"][spectra] if "conditions" in data else None,
            peak_names,
            data["precursor_mzs"][first],
            data["adduct_codes"][first],
            torch.zeros_like(first),
            generator,
            read_stream,
            data["formula_ion_mzs"][first] if "formula_ion_mzs" in data else None,
            truths,
            excluded_conns,
            excluded_structs,
            target_heavy_atoms,
            target_hydrogens,
            all_measured=True,
        )

    def _stream(
        self,
        network: StructureDecoderNetwork,
        probabilities: torch.Tensor,
        available: torch.Tensor,
        generator: torch.Generator,
    ) -> dict[str, torch.Tensor]:
        """Stream G of each pair from its reading (`probabilities`, pairs by bits): its likeliest bits with their
        probabilities, hidden where there is no reading (`available` False) and for `stream_hidden_share` of the
        rest."""
        indices, shown = likeliest_bits(probabilities, network.config.bit_stream.tokens)
        share = self.config.stream_hidden_share
        drawn = torch.rand(len(probabilities), device=self.device, generator=generator) < share
        return {"bit_indices": indices, "bit_probabilities": shown, "bits_hidden": drawn | ~available}

    def _assembled(
        self,
        network: StructureDecoderNetwork,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        conditions: torch.Tensor | None,
        peak_names: torch.Tensor | None,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        origins: torch.Tensor,
        generator: torch.Generator,
        read_stream: Callable[[torch.Tensor, torch.Tensor], dict[str, torch.Tensor]] | None = None,
        formula_ion_mzs: torch.Tensor | None = None,
        truths: dict[str, torch.Tensor] | None = None,
        excluded_connectivity_keys: Sequence[str | None] | None = None,
        excluded_structure_keys: Sequence[str | None] | None = None,
        target_heavy_atoms: torch.Tensor | None = None,
        target_hydrogens: torch.Tensor | None = None,
        all_measured: bool | None = None,
    ) -> dict[str, torch.Tensor | None]:
        config = network.config
        if self.config.peak_dropout > 0:
            kept = torch.rand(intensities.shape, device=self.device, generator=generator) >= self.config.peak_dropout
            intensities = intensities * kept
        if self.config.intensity_jitter:
            factors = torch.exp(
                self.config.intensity_jitter
                * torch.randn(intensities.shape, device=self.device, generator=self._augment)
            )
            intensities = _unit_length(intensities * factors)
        stream = read_stream(mzs, intensities) if read_stream is not None else {}
        if config.spectra_per_reading > 1:
            merged = merged_group_peaks(mzs, intensities, conditions, config.group_peaks, peak_names)
            mzs, intensities, peak_conditions = merged.mzs, merged.intensities, merged.peak_conditions
            peak_names = merged.peak_features
        else:
            mzs, intensities = mzs[:, 0], intensities[:, 0]
            peak_conditions = None if conditions is None else conditions[:, 0, None, :].expand(-1, mzs.shape[1], -1)
            peak_names = None if peak_names is None else peak_names[:, 0]
        sweep = {}
        if formula_ion_mzs is not None and config.reads_formula_ion:
            sweep["formula_ion_mzs"] = formula_ion_mzs
        raw_rte = None
        if self.config.conditioning:
            conditioning_args, raw_rte = self._conditioning_with_raw(
                network, mzs, intensities, precursor_mzs, adduct_codes, origins, truths, all_measured=all_measured
            )
            sweep.update(conditioning_args)
        if config.analog_stream is not None and self._analog_retriever is not None:
            query_vectors = self._analog_query_vectors(
                mzs, intensities, precursor_mzs, adduct_codes, origins, raw_rte, truths
            )
            analogs = self._analog_retriever.retrieve(
                mzs,
                intensities,
                precursor_mzs,
                adduct_codes,
                excluded_connectivity_keys=excluded_connectivity_keys,
                excluded_structure_keys=excluded_structure_keys,
                query_vectors=query_vectors,
                min_similarity=self.config.analog_min_similarity,
            )
            present_analogs = analogs.present
            if self.config.analog_slot_dropout:
                keep_slot = (
                    torch.rand(present_analogs.shape, device=self.device, generator=self._augment)
                    >= self.config.analog_slot_dropout
                )
                present_analogs = present_analogs & keep_slot
            analog_hidden = None
            if self.config.analog_dropout:
                analog_hidden = (
                    torch.rand(len(mzs), device=self.device, generator=self._augment) < self.config.analog_dropout
                )
            sweep.update(
                {
                    "analog_vectors": analogs.vectors,
                    "analog_similarities": analogs.similarities,
                    "analog_masses": analogs.masses,
                    "analog_mass_deltas": analogs.mass_deltas,
                    "analog_present": present_analogs,
                    "analog_hidden": analog_hidden,
                    "analog_heavy_atoms": analogs.heavy_atoms,
                    "analog_hydrogens": analogs.hydrogens,
                    "analog_sources": analogs.sources,
                    "target_heavy_atoms": (
                        target_heavy_atoms
                        if (config.analog_stream.formula_deltas or config.cortex is not None)
                        else None
                    ),
                    "target_hydrogens": (
                        target_hydrogens if (config.analog_stream.formula_deltas or config.cortex is not None) else None
                    ),
                }
            )
        elif config.cortex is not None and target_heavy_atoms is not None and target_hydrogens is not None:
            sweep["target_heavy_atoms"] = target_heavy_atoms
            sweep["target_hydrogens"] = target_hydrogens
        return {
            **sweep,
            "peak_names": peak_names,
            "named_shares": None if peak_names is None else named_intensity_share(peak_names, intensities),
            "mzs": mzs,
            "intensities": intensities,
            "precursor_mzs": precursor_mzs,
            "adduct_codes": adduct_codes,
            "peak_conditions": peak_conditions,
            "origins": origins if config.reads_origin else None,
            **stream,
        }

    def _analog_query_vectors(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        origins: torch.Tensor,
        raw_rte: torch.Tensor | None,
        truths: dict[str, torch.Tensor] | None,
    ) -> torch.Tensor | None:
        """Route simulated queries through `rtr-s1b-sim` and optionally calibrate measured queries to held SNR."""
        retriever = self._analog_retriever
        if retriever is None:
            return raw_rte
        shares_rte = raw_rte is not None and self._conditioners.get("rte") is retriever.encoder
        sim_mask = origins == 1
        meas_mask = origins == 0
        analog_truths = None if not truths else truths.get("analog", truths.get("rte"))
        calibrate_meas = (
            self.config.analog_calibrate and analog_truths is not None and self._analog_calibration is not None
        )
        use_sim_encoder = self._sim_analog_encoder is not None
        if not (use_sim_encoder and bool(sim_mask.any())) and not (calibrate_meas and bool(meas_mask.any())):
            return raw_rte if shares_rte else None
        out = torch.empty((len(mzs), retriever.encoder.features), device=mzs.device, dtype=torch.float32)
        with torch.no_grad():
            if bool(meas_mask.any()):
                meas_vec = (
                    raw_rte[meas_mask]
                    if shares_rte
                    else retriever.encoder.read(
                        mzs[meas_mask], intensities[meas_mask], precursor_mzs[meas_mask], adduct_codes[meas_mask]
                    ).float()
                )
                if calibrate_meas:
                    meas_vec = calibrated_vectors(
                        meas_vec, analog_truths[meas_mask], self._analog_calibration, self._augment
                    )
                out[meas_mask] = meas_vec
            if bool(sim_mask.any()):
                if not use_sim_encoder and shares_rte:
                    out[sim_mask] = raw_rte[sim_mask]
                else:
                    sim_enc = self._sim_analog_encoder or retriever.encoder
                    out[sim_mask] = sim_enc.read(
                        mzs[sim_mask], intensities[sim_mask], precursor_mzs[sim_mask], adduct_codes[sim_mask]
                    ).float()
        return out

    def _conditioning(
        self,
        network: StructureDecoderNetwork,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        origins: torch.Tensor,
        truths: dict[str, torch.Tensor] | None,
    ) -> dict[str, dict[str, torch.Tensor]]:
        conditioning_args, _ = self._conditioning_with_raw(
            network, mzs, intensities, precursor_mzs, adduct_codes, origins, truths
        )
        return conditioning_args

    def _conditioning_with_raw(
        self,
        network: StructureDecoderNetwork,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        origins: torch.Tensor,
        truths: dict[str, torch.Tensor] | None,
        all_measured: bool | None = None,
    ) -> tuple[dict[str, dict[str, torch.Tensor]], torch.Tensor | None]:
        """The conditioning streams of a reading (`streams` and `streams_hidden` of `StructureDecoderNetwork.read`):
        each stream's frozen network reads the spectrum read; the stream is hidden for its `dropout` share of the
        rows, on measured rows when it is `hidden` there, and moved by noise on measured rows when `calibrated`."""
        tokens = {stream.name: stream.tokens for stream in network.config.streams}
        streams, hidden = {}, {}
        raw_rte: torch.Tensor | None = None
        measured = None if all_measured is not None else (origins == 0)
        use_bf16 = training_autocast_dtype(self.device) == torch.bfloat16
        for conditioning in self.config.conditioning:
            reader = self._conditioners[conditioning.stream]
            read_fn = reader.read_bf16 if (use_bf16 and reader.read_bf16 is not None) else reader.read
            with torch.no_grad():
                vectors = read_fn(mzs, intensities, precursor_mzs, adduct_codes).float()
            if conditioning.stream == "rte":
                raw_rte = vectors
            off = torch.zeros(len(vectors), dtype=torch.bool, device=vectors.device)
            if conditioning.dropout:
                off = torch.rand(len(vectors), device=vectors.device, generator=self._augment) < conditioning.dropout
            if conditioning.measured == "hidden":
                if all_measured is True:
                    off = torch.ones_like(off)
                elif all_measured is None:
                    off = off | measured
            elif conditioning.measured == "calibrated" and truths:
                if all_measured is True:
                    vectors = calibrated_vectors(
                        vectors, truths[conditioning.stream], reader.calibration, self._augment
                    )
                elif all_measured is None and bool(measured.any()):
                    moved = calibrated_vectors(
                        vectors[measured], truths[conditioning.stream][measured], reader.calibration, self._augment
                    )
                    vectors = vectors.clone()
                    vectors[measured] = moved
            streams[conditioning.stream] = vectors[:, None, :].expand(-1, tokens[conditioning.stream], -1)
            hidden[conditioning.stream] = off
        return {"streams": streams, "streams_hidden": hidden}, raw_rte

    def _checked_simulated_size(
        self,
        network_config: StructureDecoderConfig,
        corpus: StructureArrays,
        simulated: SimulatedPairs | DualSimulatedPairs | None,
    ) -> int:
        """The simulated pairs of a step, after the checks that the decoder and the data can take them."""
        share = self.config.simulated_share
        if share <= 0:
            return 0
        if simulated is None:
            raise ValueError("a simulated share needs simulated pairs to draw")
        if isinstance(simulated, DualSimulatedPairs):
            if not simulated.sources:
                raise ValueError("DualSimulatedPairs must contain at least one source")
            if any(not np.isfinite(src.weight) or src.weight < 0.0 for src in simulated.sources) or (
                sum(src.weight for src in simulated.sources) <= 0.0
            ):
                raise ValueError("DualSimulatedPairs weights must be finite, non-negative, and sum > 0")
            if any(not len(src.pairs.corpus_rows) for src in simulated.sources):
                raise ValueError("every source in DualSimulatedPairs must have at least one simulated record")
        elif not len(simulated.corpus_rows):
            raise ValueError("a simulated share needs simulated pairs to draw")
        if not len(corpus.tokens):
            raise ValueError("simulated pairs are of corpus structures: phase B needs the corpus")
        if not network_config.reads_origin:
            raise ValueError("a decoder trained on simulated pairs reads their origin (`reads_origin`)")
        if network_config.name_features:
            raise ValueError("simulated pairs with the peaks' names are not built")
        return round(self.config.batch_size * share)

    def _simulated_drawer(
        self,
        network: StructureDecoderNetwork,
        simulated: SimulatedPairs | DualSimulatedPairs,
        corpus: StructureArrays,
        pairs: MeasuredPairs,
        readers: "TrainingReaders | None" = None,
    ) -> "SimulatedDrawer | DualSimulatedDrawer":
        def resolve_chances(sim_pairs: SimulatedPairs, explicit: tuple[float, ...] | None) -> np.ndarray:
            if explicit is None:
                return measured_adduct_chances(pairs, sim_pairs.adduct_codes)
            if len(explicit) != len(sim_pairs.adduct_codes):
                raise ValueError(
                    f"simulated_adduct_chances length ({len(explicit)}) must match "
                    f"simulated.adduct_codes ({len(sim_pairs.adduct_codes)})"
                )
            raw = np.asarray(explicit, dtype=np.float64)
            if not np.isfinite(raw).all() or (raw < 0).any() or raw.sum() <= 0:
                raise ValueError("simulated_adduct_chances must be finite, non-negative, and sum > 0")
            return raw / raw.sum()

        if isinstance(simulated, DualSimulatedPairs):
            drawers = tuple(
                SimulatedDrawer(
                    self,
                    network,
                    source.pairs,
                    corpus,
                    resolve_chances(source.pairs, source.adduct_chances),
                    np.random.default_rng(self.config.seed + 1 + idx),
                    torch.Generator(device=self.device).manual_seed(self.config.seed + 1 + idx),
                    readers,
                    force_categorical=source.adduct_chances is not None,
                )
                for idx, source in enumerate(simulated.sources)
            )
            dual = DualSimulatedDrawer(
                self,
                network,
                simulated.sources,
                drawers,
                torch.Generator(device=self.device).manual_seed(self.config.seed + 1),
                readers,
            )
            logger.info(
                "Phase B: dual simulated mix (%s) = %d total records, %d per step until step %d, weights=%s",
                ", ".join(f"{src.name}:{len(src.pairs.corpus_rows)}" for src in simulated.sources),
                dual.total_records(),
                round(self.config.batch_size * self.config.simulated_share),
                self.config.steps - self.config.measured_final_steps,
                ", ".join(f"{w:.3f}" for w in dual.weights),
            )
            return dual
        adduct_chances = resolve_chances(simulated, self.config.simulated_adduct_chances)
        drawer = SimulatedDrawer(
            self,
            network,
            simulated,
            corpus,
            adduct_chances,
            np.random.default_rng(self.config.seed + 1),
            torch.Generator(device=self.device).manual_seed(self.config.seed + 1),
            readers,
        )
        logger.info(
            "Phase B: %d simulated records, %s of a step's %d structures until step %d, then none; adducts "
            "drawn at %s (the measured pairs' shares); the corpus' groups at %s",
            len(simulated.corpus_rows),
            round(self.config.batch_size * self.config.simulated_share),
            self.config.batch_size,
            self.config.steps - self.config.measured_final_steps,
            ", ".join(f"{chance:.3f}" for chance in adduct_chances),
            ", ".join(f"{share:.3f}" for share in drawer.group_shares),
        )
        return drawer

    def _names(self, names: CompactNames, spectra: torch.Tensor) -> torch.Tensor:
        """The 30 numbers of each peak of `spectra` (pairs, slots), from the compact names in CPU memory."""
        rows = spectra.reshape(-1).cpu().numpy()
        moved = {
            field: torch.as_tensor(np.asarray(getattr(names, field)[rows]), device=self.device)
            for field in ("fitting", "parts", "errors_ppm", "twice_rings", "radical", "ions")
        }
        features = name_feature_tensor(**moved)
        return features.reshape(*spectra.shape, *features.shape[1:])

    @staticmethod
    def _token_count_tensor(data: dict[str, torch.Tensor], rows: torch.Tensor) -> torch.Tensor:
        """Non-syncing GPU/tensor equivalent of `StructureDecoderTrainer._token_count`."""
        count = (data["tokens"][rows] != PADDING_TOKEN).sum() - len(rows)
        if GIVEN in data:
            count = count - data[GIVEN][rows].sum()
        return count

    @staticmethod
    def _cuda_length_groups(
        data: dict[str, torch.Tensor], rows: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Length-sorted groups for CUDA (1 group for <=64 rows, 3 groups 50/40/10 for larger batches) and their max
        sequence lengths as 0-d device tensors so all group widths can be fetched in one transfer."""
        lengths = (data["tokens"][rows] != PADDING_TOKEN).sum(dim=1)
        order = lengths.argsort()
        if len(rows) <= 64:
            return [order], [lengths[order[-1]]]
        first = round(len(rows) * 0.5)
        second = round(len(rows) * 0.4)
        sizes = [first, second, len(rows) - first - second]
        groups = [g for g in order.split(sizes) if len(g)]
        return groups, [lengths[g[-1]] for g in groups]

    def _pair_batch_backward_cuda(
        self,
        network: StructureDecoderNetwork,
        data: dict[str, torch.Tensor],
        reading: dict[str, torch.Tensor | None],
        structures: torch.Tensor,
        hidden: torch.Tensor,
        groups: list[torch.Tensor],
        max_lens: list[int],
        token_count: torch.Tensor,
        fingerprint_count: torch.Tensor | None,
        autocast_dtype: torch.dtype | None = None,
        scaler: torch.amp.GradScaler | None = None,
    ) -> torch.Tensor:
        """Consolidated CUDA forward/backward for one pair batch: run `network.read` once for all rows, compute
        masked fingerprint loss without GPU->CPU syncs, run length-grouped `network.write`, and call `.backward()`
        once."""
        if network.config.cortex is not None:
            return self._cortex_pair_batch_backward(
                network,
                data,
                reading,
                structures,
                hidden,
                groups,
                max_lens,
                token_count,
                fingerprint_count,
                autocast_dtype,
                scaler,
            )
        smoothing = {"label_smoothing": self.config.label_smoothing} if self.config.label_smoothing else {}
        amp_dtype = training_autocast_dtype(self.device) if autocast_dtype is None else autocast_dtype
        with torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            memory, memory_padding = network.read(**reading, hidden=hidden)
        tokens_loss = memory.new_zeros((), dtype=torch.float32)
        for group, max_len in zip(groups, max_lens, strict=True):
            rows = structures[group]
            sequences = data["tokens"][rows, :max_len].long()
            inputs, targets = sequences[:, :-1], sequences[:, 1:]
            if GIVEN in data:
                targets = targets_after_given(targets, data[GIVEN][rows])
            with torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
                scores = network.write(
                    inputs, data["heavy_atoms"][rows], data["hydrogens"][rows], memory[group], memory_padding[group]
                )
            tokens_loss = tokens_loss + functional.cross_entropy(
                scores.float().reshape(-1, scores.shape[-1]),
                targets.reshape(-1),
                ignore_index=PADDING_TOKEN,
                reduction="sum",
                **smoothing,
            )
        loss = tokens_loss / token_count
        if fingerprint_count is not None and network.config.fingerprint_bits and "fingerprints" in data:
            with torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
                predicted = network.fingerprint_scores(memory).float().sigmoid()
            truth = unpacked_bits(data["fingerprints"][structures], network.config.fingerprint_bits)
            per_row = 1 - functional.cosine_similarity(predicted, truth, dim=1, eps=1e-6)
            fingerprint_loss = (per_row * (~hidden).float()).sum()
            loss = loss + self.config.fingerprint_weight * fingerprint_loss / fingerprint_count.clamp_min(1)
        if loss.requires_grad:
            (scaler.scale(loss) if scaler is not None else loss).backward()
        return tokens_loss.detach()

    def _corpus_batch_backward_cuda(
        self,
        network: StructureDecoderNetwork,
        batch: dict[str, torch.Tensor],
        places: torch.Tensor,
        groups: list[torch.Tensor],
        max_lens: list[int],
        token_count: torch.Tensor,
        label_smoothing: float | None,
        autocast_dtype: torch.dtype | None = None,
        scaler: torch.amp.GradScaler | None = None,
    ) -> torch.Tensor:
        """Consolidated CUDA forward/backward for the structures-alone corpus batch: length-grouped `write` with one
        `.backward()` call and no inner GPU->CPU syncs."""
        smoothing = {"label_smoothing": label_smoothing} if label_smoothing else {}
        amp_dtype = training_autocast_dtype(self.device) if autocast_dtype is None else autocast_dtype
        tokens_loss = token_count.new_zeros((), dtype=torch.float32)
        for group, max_len in zip(groups, max_lens, strict=True):
            rows = places[group]
            sequences = batch["tokens"][rows, :max_len].long()
            inputs, targets = sequences[:, :-1], sequences[:, 1:]
            if GIVEN in batch:
                targets = targets_after_given(targets, batch[GIVEN][rows])
            with torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
                memory, memory_padding = network.prior_memory(len(rows))
                scores = network.write(
                    inputs, batch["heavy_atoms"][rows], batch["hydrogens"][rows], memory, memory_padding
                )
            tokens_loss = tokens_loss + functional.cross_entropy(
                scores.float().reshape(-1, scores.shape[-1]),
                targets.reshape(-1),
                ignore_index=PADDING_TOKEN,
                reduction="sum",
                **smoothing,
            )
        corpus_loss = tokens_loss / token_count
        if corpus_loss.requires_grad:
            (scaler.scale(corpus_loss) if scaler is not None else corpus_loss).backward()
        return tokens_loss.detach()

    def _cortex_pair_batch_backward(
        self,
        network: StructureDecoderNetwork,
        data: dict[str, torch.Tensor],
        reading: dict[str, torch.Tensor | None],
        structures: torch.Tensor,
        hidden: torch.Tensor,
        groups: list[torch.Tensor],
        max_lens: list[int],
        token_count: torch.Tensor,
        fingerprint_count: torch.Tensor | None,
        autocast_dtype: torch.dtype | None = None,
        scaler: torch.amp.GradScaler | None = None,
    ) -> torch.Tensor:
        smoothing = {"label_smoothing": self.config.label_smoothing} if self.config.label_smoothing else {}
        amp_dtype = training_autocast_dtype(self.device) if autocast_dtype is None else autocast_dtype
        use_scaler = scaler is not None and scaler.is_enabled()
        aux_weight = 0.4 if self.config.cortex_aux_weight is None else self.config.cortex_aux_weight
        gate_weight = 0.05 if self.config.cortex_gate_weight is None else self.config.cortex_gate_weight
        step_dropout = self.config.cortex_step_dropout or 0.0

        with torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            _, memory_padding, traj = network.read_with_cortex(**reading, hidden=hidden)

        num_steps = len(traj.memories)
        batch_size = len(structures)
        row_idx = torch.arange(batch_size, device=self.device)
        mem_stack = torch.stack(traj.memories, dim=0)

        fin_idx = torch.full((batch_size,), num_steps - 1, dtype=torch.long, device=self.device)
        if num_steps > 1 and step_dropout > 0.0:
            drop_mask = torch.rand(batch_size, device=self.device, generator=self._augment) < step_dropout
            rand_depth = torch.randint(0, num_steps, (batch_size,), device=self.device, generator=self._augment)
            fin_idx = torch.where(drop_mask, rand_depth, fin_idx)
        mem_fin = mem_stack[fin_idx, row_idx]

        use_aux = num_steps > 1 and (aux_weight > 0.0 or gate_weight > 0.0)
        aux_idx = None
        mem_aux = None
        if use_aux:
            perm = torch.randperm(batch_size, device=self.device, generator=self._augment)
            aux_idx = perm % (num_steps - 1)
            mem_aux = mem_stack[aux_idx, row_idx]

        def write_leaf_backward(
            mem_tensor: torch.Tensor, weight: float
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            leaf = mem_tensor.detach().requires_grad_(True)
            tokens_loss = mem_tensor.new_zeros((), dtype=torch.float32)
            per_row_nll = mem_tensor.new_zeros((batch_size,), dtype=torch.float32)
            for group, max_len in zip(groups, max_lens, strict=True):
                rows = structures[group]
                sequences = data["tokens"][rows, :max_len].long()
                inputs, targets = sequences[:, :-1], sequences[:, 1:]
                if GIVEN in data:
                    targets = targets_after_given(targets, data[GIVEN][rows])
                with torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
                    scores = network.write(
                        inputs, data["heavy_atoms"][rows], data["hydrogens"][rows], leaf[group], memory_padding[group]
                    )
                per_tok = functional.cross_entropy(
                    scores.float().reshape(-1, scores.shape[-1]),
                    targets.reshape(-1),
                    ignore_index=PADDING_TOKEN,
                    reduction="none",
                    **smoothing,
                ).view(len(group), -1)
                per_row_nll[group] = per_tok.sum(dim=1).detach()
                tokens_loss = tokens_loss + per_tok.sum()
            if weight > 0.0:
                scaled = weight * tokens_loss / token_count
                (scaler.scale(scaled) if use_scaler else scaled).backward()
                leaf_grad = leaf.grad if leaf.grad is not None else torch.zeros_like(leaf)
            else:
                leaf_grad = torch.zeros_like(leaf)
            return tokens_loss.detach(), per_row_nll, leaf_grad

        fin_weight = (1.0 - aux_weight) if (num_steps > 1 and aux_weight > 0.0) else 1.0
        tokens_fin, nll_fin, grad_fin = write_leaf_backward(mem_fin, fin_weight)
        reported_tokens_loss = fin_weight * tokens_fin
        backward_tensors: list[torch.Tensor] = [mem_fin]
        backward_grads: list[torch.Tensor] = [grad_fin]

        nll_aux = None
        if use_aux and mem_aux is not None:
            tokens_aux, nll_aux, grad_aux = write_leaf_backward(mem_aux, aux_weight)
            if aux_weight > 0.0:
                reported_tokens_loss = reported_tokens_loss + aux_weight * tokens_aux
                backward_tensors.append(mem_aux)
                backward_grads.append(grad_aux)

        head_loss = memory_padding.new_zeros((), dtype=torch.float32)
        if fingerprint_count is not None and network.config.fingerprint_bits and "fingerprints" in data:
            truth = unpacked_bits(data["fingerprints"][structures], network.config.fingerprint_bits)
            weight_sum = num_steps * (num_steps + 1) / 2.0
            fp_loss = memory_padding.new_zeros((), dtype=torch.float32)
            for idx_t, mem_t in enumerate(traj.memories):
                w_t = (idx_t + 1) / weight_sum
                with torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
                    predicted = network.fingerprint_scores(mem_t).float().sigmoid()
                per_row = 1.0 - functional.cosine_similarity(predicted, truth, dim=1, eps=1e-6)
                fp_loss = fp_loss + w_t * (per_row * (~hidden).float()).sum()
            head_loss = head_loss + self.config.fingerprint_weight * fp_loss / fingerprint_count.clamp_min(1)

        if use_aux and gate_weight > 0.0 and nll_aux is not None and aux_idx is not None:
            valid = (~hidden) & (fin_idx == num_steps - 1)
            delta = (nll_aux - nll_fin).detach()
            target_cont = torch.sigmoid((delta - 0.05) / 0.15)
            logit_aux = traj.exit_logits[row_idx, aux_idx]
            bce = functional.binary_cross_entropy_with_logits(-logit_aux, target_cont, reduction="none")
            probs = traj.halting_probs.clamp_min(1e-7)
            entropy = -(probs * probs.log()).sum(dim=1)
            valid_f = valid.float()
            gate_loss = ((bce - 0.01 * entropy) * valid_f).sum() / valid_f.sum().clamp_min(1.0)
            head_loss = head_loss + gate_weight * gate_loss

        if head_loss.requires_grad:
            scaled_head = scaler.scale(head_loss) if use_scaler else head_loss
            backward_tensors.append(scaled_head)
            backward_grads.append(torch.ones_like(scaled_head))

        active_pairs = [(t, g) for t, g in zip(backward_tensors, backward_grads, strict=True) if t.requires_grad]
        if active_pairs:
            torch.autograd.backward([t for t, _ in active_pairs], [g for _, g in active_pairs])
        return reported_tokens_loss

    def _pair_loss(
        self,
        network: StructureDecoderNetwork,
        data: dict[str, torch.Tensor],
        reading: dict[str, torch.Tensor | None],
        structures: torch.Tensor,
        hidden: torch.Tensor,
        group: torch.Tensor,
        autocast_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Minus the log-probability of the true next token, summed over the tokens of the pairs at `group` (less
        each row's given tokens, when `data` has them: a piece-first row's piece); and the fingerprint head's loss
        (1 less the cosine of its bits and the true ones), summed over those read with peaks (0 without a head)."""
        rows = structures[group]
        sequences = data["tokens"][rows].long()
        sequences = sequences[:, : int((sequences != PADDING_TOKEN).sum(dim=1).max())]
        inputs, targets = sequences[:, :-1], sequences[:, 1:]
        if GIVEN in data:
            targets = targets_after_given(targets, data[GIVEN][rows])
        read = {name: _rows_of(values, group) for name, values in reading.items()}
        amp_dtype = training_autocast_dtype(self.device) if autocast_dtype is None else autocast_dtype
        with torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            memory, memory_padding = network.read(**read, hidden=hidden[group])
            scores = network.write(inputs, data["heavy_atoms"][rows], data["hydrogens"][rows], memory, memory_padding)
        smoothing = {"label_smoothing": self.config.label_smoothing} if self.config.label_smoothing else {}
        tokens_loss = functional.cross_entropy(
            scores.float().reshape(-1, scores.shape[-1]),
            targets.reshape(-1),
            ignore_index=PADDING_TOKEN,
            reduction="sum",
            **smoothing,
        )
        fingerprint_loss = tokens_loss.new_zeros(())
        with_peaks = ~hidden[group]
        # The fingerprint head's loss is the measured pairs' (`data` holds their structures' fingerprints); a

        if network.config.fingerprint_bits and "fingerprints" in data and bool(with_peaks.any()):
            with torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
                predicted = network.fingerprint_scores(memory[with_peaks]).float().sigmoid()
            truth = unpacked_bits(data["fingerprints"][rows[with_peaks]], network.config.fingerprint_bits)
            fingerprint_loss = (1 - functional.cosine_similarity(predicted, truth, dim=1, eps=1e-6)).sum()
        return tokens_loss, fingerprint_loss


class SimulatedDrawer:

    def __init__(
        self,
        trainer: GroupedDecoderTrainer,
        network: StructureDecoderNetwork,
        simulated: SimulatedPairs,
        corpus: StructureArrays,
        adduct_chances: np.ndarray,
        rng: np.random.Generator,
        generator: torch.Generator,
        readers: TrainingReaders | None = None,
        *,
        force_categorical: bool = False,
    ):
        self.trainer = trainer
        self.readers = readers
        self.network = network
        self.simulated = simulated
        self.rng = rng
        self.generator = generator
        self.adduct_chances = np.asarray(adduct_chances, dtype=np.float64)
        num_adducts = simulated.roots.shape[1]
        if self.adduct_chances.ndim != 1 or len(self.adduct_chances) != num_adducts:
            raise ValueError(
                f"adduct_chances length ({len(self.adduct_chances)}) must match simulated adducts ({num_adducts})"
            )
        if (
            not np.isfinite(self.adduct_chances).all()
            or (self.adduct_chances < 0).any()
            or self.adduct_chances.sum() <= 0
        ):
            raise ValueError("adduct_chances must be finite, non-negative, and sum > 0")
        self._legacy_binary_draw = (
            not force_categorical and num_adducts == 2 and trainer.config.simulated_adduct_chances is None
        )
        self.most = network.config.spectra_per_reading
        groups = corpus.groups[simulated.corpus_rows]
        shares = np.asarray(trainer.config.corpus_shares, dtype=np.float64)
        natural = trainer.config.simulated_natural_share
        if natural is not None:

            shares = shares.copy()
            shares[1], shares[2] = natural, 1.0 - natural
        present_groups = [code for code in range(len(shares)) if np.any(groups == code) and shares[code] > 0]
        chosen = shares[present_groups]
        self.group_shares = chosen / chosen.sum()
        self.has_adduct = simulated.roots.reshape(*simulated.roots.shape[:2], -1).max(axis=2) > 0
        if self._legacy_binary_draw:
            self.members = [np.flatnonzero(groups == code) for code in present_groups]
        else:
            drawable = (self.has_adduct & (self.adduct_chances > 0)[None, :]).any(axis=1)
            self.members = []
            for code in present_groups:
                group_members = np.flatnonzero((groups == code) & drawable)
                if not len(group_members):
                    raise ValueError(
                        f"corpus group {code} has zero drawable simulated records with a positive-chance valid adduct"
                    )
                self.members.append(group_members)
        self.drawn = np.zeros(len(simulated.corpus_rows), dtype=bool)
        self.corpus_data = {
            "tokens": torch.as_tensor(corpus.tokens),
            "heavy_atoms": torch.as_tensor(corpus.heavy_atoms),
            "hydrogens": torch.as_tensor(corpus.hydrogens),
        }
        self.settings_count = simulated.roots.shape[3]

        self.last_corpus_rows = np.zeros(0, dtype=np.int64)
        device = trainer.device
        self.adduct_codes = torch.as_tensor(simulated.adduct_codes, dtype=torch.long, device=device)
        self.setting_conditions = torch.as_tensor(simulated.setting_conditions, dtype=torch.float, device=device)
        self.margin = network.config.preprocessing.precursor_margin

    def total_records(self) -> int:
        return len(self.simulated.corpus_rows)

    def drawn_count(self) -> int:
        return int(self.drawn.sum())

    def state(self) -> dict:
        """What a checkpoint keeps of the drawer: its random states and the records drawn so far."""
        return {
            "rng": self.rng.bit_generator.state,
            "generator": self.generator.get_state(),
            "drawn": torch.from_numpy(self.drawn.copy()),
        }

    def restore(self, state: dict) -> None:
        self.rng.bit_generator.state = state["rng"]
        self.generator.set_state(state["generator"])
        self.drawn = state["drawn"].numpy().copy()

    def records(self, count: int) -> np.ndarray:
        """`count` records: each group's share of them (the last takes what rounding leaves), evenly within it."""
        sizes = [round(count * share) for share in self.group_shares[:-1]]
        sizes.append(count - sum(sizes))
        drawn = [
            members[self.rng.integers(len(members), size=size)]
            for members, size in zip(self.members, sizes, strict=True)
        ]
        return np.concatenate(drawn)

    def draw_raw(
        self, count: int
    ) -> tuple[
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        np.ndarray,
    ]:
        """Draw `count` simulated pairs before `_assembled` conditioning/stream encoding."""
        trainer, simulated, device = self.trainer, self.simulated, self.trainer.device
        records = self.records(count)
        self.drawn[records] = True
        if self._legacy_binary_draw:
            adducts = (self.rng.random(count) >= self.adduct_chances[0]).astype(np.int64)
            adducts = np.where(self.has_adduct[records, adducts], adducts, 1 - adducts)
        else:
            weights = self.has_adduct[records].astype(np.float64) * self.adduct_chances[None, :]
            weight_sums = weights.sum(axis=1, keepdims=True)
            zero_sum = (weight_sums <= 0).ravel()
            if np.any(zero_sum):
                fallback = self.has_adduct[records[zero_sum]].astype(np.float64)
                fb_sums = fallback.sum(axis=1, keepdims=True)
                still_zero = (fb_sums <= 0).ravel()
                if np.any(still_zero):
                    fallback[still_zero] = (self.adduct_chances > 0).astype(np.float64)
                    fb_sums = fallback.sum(axis=1, keepdims=True)
                weights[zero_sum] = fallback
                weight_sums[zero_sum] = fb_sums
            probs = weights / weight_sums
            cdf = np.cumsum(probs, axis=1)
            strictly_after = np.cumsum((probs > 0)[:, ::-1], axis=1)[:, ::-1] - (probs > 0)
            cdf = np.where(strictly_after == 0, 1.0, cdf)
            u = self.rng.random((count, 1))
            adducts = np.clip((u >= cdf).sum(axis=1), 0, len(self.adduct_chances) - 1).astype(np.int64)
        # k settings without repeat: the first k of a random order of the four.
        order = np.argsort(self.rng.random((count, self.settings_count)), axis=1)[:, : self.most]
        if self.most > 1:
            chances = np.asarray(trainer.config.group_size_chances, dtype=np.float64)
            sizes = np.minimum(self.rng.choice(len(chances), size=count, p=chances) + 1, self.most)
        else:
            sizes = np.ones(count, dtype=np.int64)
        present = np.arange(self.most)[None, :] < sizes[:, None]
        mzs = simulated.mzs[records, adducts]
        roots = np.take_along_axis(
            simulated.roots[records, adducts].transpose(0, 2, 1), order[:, :, None], axis=1
        )  # pairs, slots, ions
        precursor_mzs = torch.as_tensor(simulated.precursor_mzs[records, adducts], device=device)
        mzs_on_device = torch.as_tensor(mzs, device=device)[:, None, :].expand(-1, self.most, -1)
        intensities = torch.as_tensor(roots, device=device).float() / 255.0
        intensities = intensities * torch.as_tensor(present, device=device)[..., None]
        intensities = intensities * (mzs_on_device <= precursor_mzs[:, None, None] + self.margin) * (mzs_on_device > 0)
        norms = intensities.square().sum(dim=2, keepdim=True).sqrt()
        intensities = torch.where(norms > 0, intensities / norms.clamp_min(1e-12), torch.zeros_like(intensities))
        if trainer.config.simulated_noise_peaks or trainer.config.simulated_mass_jitter_ppm:
            mzs_on_device, intensities = self._noised(mzs_on_device, intensities, precursor_mzs)
        conditions = None
        if self.network.config.peak_condition_features:
            conditions = self.setting_conditions[torch.as_tensor(order, device=device)]
        adduct_codes = self.adduct_codes[torch.as_tensor(adducts, device=device)]
        self.last_corpus_rows = np.asarray(simulated.corpus_rows[records])
        rows = torch.as_tensor(self.last_corpus_rows)
        batch = {name: values[rows].to(device, non_blocking=True) for name, values in self.corpus_data.items()}
        return batch, mzs_on_device.contiguous(), intensities, conditions, precursor_mzs, adduct_codes, present

    def __call__(self, count: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor | None]]:
        """`count` simulated pairs: their structures (tokens, heavy atoms, hydrogens, on the device) and their
        reading."""
        batch, mzs_on_device, intensities, conditions, precursor_mzs, adduct_codes, present = self.draw_raw(count)
        return _assemble_simulated(
            self.trainer,
            self.network,
            batch,
            mzs_on_device,
            intensities,
            conditions,
            precursor_mzs,
            adduct_codes,
            present,
            self.last_corpus_rows,
            self.generator,
            self.readers,
        )

    def _noised(
        self, mzs: torch.Tensor, intensities: torch.Tensor, precursor_mzs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        config, generator = self.trainer.config, self.trainer._augment
        mzs = mzs.contiguous()
        if config.simulated_mass_jitter_ppm:
            draws = torch.randn(mzs.shape, device=mzs.device, generator=generator)
            moved = 1e-6 * config.simulated_mass_jitter_ppm * draws
            mzs = torch.where(mzs > 0, mzs * (1.0 + moved), mzs)
        if config.simulated_noise_peaks:
            pairs, slots, count = *intensities.shape[:2], config.simulated_noise_peaks
            low = precursor_mzs[:, None, None] / 3.0
            spread = torch.rand((pairs, slots, count), device=mzs.device, generator=generator)
            noise_mzs = low + spread * (precursor_mzs[:, None, None] - low)
            heights = NOISE_HEIGHTS[0] + (NOISE_HEIGHTS[1] - NOISE_HEIGHTS[0]) * torch.rand(
                (pairs, slots, count), device=mzs.device, generator=generator
            )
            largest = intensities.amax(dim=2, keepdim=True)
            mzs = torch.cat([mzs, noise_mzs.to(mzs.dtype)], dim=2)
            intensities = _unit_length(torch.cat([intensities, heights * largest], dim=2))
        return mzs, intensities


class DualSimulatedDrawer:
    """Draws a weighted batch across multiple `SimulatedDrawer` stores and runs `_assembled` once for the union."""

    def __init__(
        self,
        trainer: GroupedDecoderTrainer,
        network: StructureDecoderNetwork,
        sources: tuple[SimulatedMixSource, ...],
        drawers: tuple[SimulatedDrawer, ...],
        generator: torch.Generator,
        readers: TrainingReaders | None = None,
    ):
        self.trainer = trainer
        self.network = network
        self.drawers = drawers
        self.generator = generator
        self.readers = readers
        raw_weights = np.array([src.weight for src in sources], dtype=np.float64)
        self.weights = raw_weights / raw_weights.sum()
        self.last_corpus_rows = np.zeros(0, dtype=np.int64)

    def total_records(self) -> int:
        return sum(drawer.total_records() for drawer in self.drawers)

    def drawn_count(self) -> int:
        return sum(drawer.drawn_count() for drawer in self.drawers)

    def state(self) -> dict:
        return {
            "generator": self.generator.get_state(),
            "stores": [drawer.state() for drawer in self.drawers],
        }

    def restore(self, state: dict) -> None:
        self.generator.set_state(state["generator"])
        for drawer, sub_state in zip(self.drawers, state["stores"], strict=True):
            drawer.restore(sub_state)

    def __call__(self, count: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor | None]]:
        sizes = [round(count * share) for share in self.weights[:-1]]
        sizes.append(count - sum(sizes))
        parts = [drawer.draw_raw(size) for drawer, size in zip(self.drawers, sizes, strict=True) if size > 0]
        corpus_parts = [drawer.last_corpus_rows for drawer, size in zip(self.drawers, sizes, strict=True) if size > 0]
        if len(parts) == 1:
            batch, mzs, intensities, conditions, precursor_mzs, adduct_codes, present = parts[0]
            self.last_corpus_rows = corpus_parts[0]
        else:
            batch = {key: torch.cat([part[0][key] for part in parts], dim=0) for key in parts[0][0]}
            max_ions = max(part[1].shape[2] for part in parts)
            mzs = torch.cat([functional.pad(part[1], (0, max_ions - part[1].shape[2])) for part in parts], dim=0)
            intensities = torch.cat(
                [functional.pad(part[2], (0, max_ions - part[2].shape[2])) for part in parts], dim=0
            )
            conditions = None if parts[0][3] is None else torch.cat([part[3] for part in parts], dim=0)
            precursor_mzs = torch.cat([part[4] for part in parts], dim=0)
            adduct_codes = torch.cat([part[5] for part in parts], dim=0)
            present = np.concatenate([part[6] for part in parts], axis=0)
            self.last_corpus_rows = np.concatenate(corpus_parts, axis=0)
        return _assemble_simulated(
            self.trainer,
            self.network,
            batch,
            mzs,
            intensities,
            conditions,
            precursor_mzs,
            adduct_codes,
            present,
            self.last_corpus_rows,
            self.generator,
            self.readers,
        )


def _assemble_simulated(
    trainer: GroupedDecoderTrainer,
    network: StructureDecoderNetwork,
    batch: dict[str, torch.Tensor],
    mzs_on_device: torch.Tensor,
    intensities: torch.Tensor,
    conditions: torch.Tensor | None,
    precursor_mzs: torch.Tensor,
    adduct_codes: torch.Tensor,
    present: np.ndarray,
    corpus_rows: np.ndarray,
    generator: torch.Generator,
    readers: TrainingReaders | None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor | None]]:
    """Shared assembly step for single-store and multi-store simulated draws."""
    device, count = trainer.device, len(precursor_mzs)
    most = network.config.spectra_per_reading
    read_stream = None
    if readers is not None:
        present_on_device = torch.as_tensor(present, device=device)
        reader = readers.simulated

        def read_stream(slot_mzs: torch.Tensor, slot_intensities: torch.Tensor) -> dict[str, torch.Tensor]:
            bits = network.config.bit_stream.bits
            probabilities = torch.zeros((count, bits), device=device)
            if reader is not None:
                probabilities = reader.read_slots(
                    slot_mzs,
                    slot_intensities,
                    precursor_mzs[:, None].expand(-1, most),
                    adduct_codes[:, None].expand(-1, most),
                    present_on_device,
                ).to(device)
            available = torch.full((count,), reader is not None, device=device)
            return trainer._stream(network, probabilities, available, generator)

    excluded_conns = (
        [None if (k := trainer._corpus_connectivity_keys[int(r)]) is None else str(k) for r in corpus_rows]
        if trainer._corpus_connectivity_keys is not None
        else None
    )
    excluded_structs = (
        [None if (k := trainer._corpus_structure_keys[int(r)]) is None else str(k) for r in corpus_rows]
        if trainer._corpus_structure_keys is not None
        else None
    )
    reading = trainer._assembled(
        network,
        mzs_on_device,
        intensities,
        conditions,
        None,
        precursor_mzs,
        adduct_codes,
        torch.ones(count, dtype=torch.long, device=device),
        generator,
        read_stream,
        precursor_mzs if network.config.reads_formula_ion else None,
        None,
        excluded_conns,
        excluded_structs,
        batch["heavy_atoms"],
        batch["hydrogens"],
        all_measured=False,
    )
    return batch, reading


def _unit_length(intensities: torch.Tensor) -> torch.Tensor:
    """Each spectrum (the last axis) brought to length 1; an empty one stays empty."""
    norms = intensities.square().sum(dim=-1, keepdim=True).sqrt()
    return torch.where(norms > 0, intensities / norms.clamp_min(1e-12), torch.zeros_like(intensities))


def _rows_of(values, rows: torch.Tensor):
    """A reading's entry at `rows`: a tensor's rows, each tensor's of a dictionary (the conditioning streams)."""
    if values is None:
        return None
    if isinstance(values, dict):
        return {name: value[rows] for name, value in values.items()}
    return values[rows]


def _main_thread() -> bool:
    return threading.current_thread() is threading.main_thread()


def unpacked_bits(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Rows of `np.packbits` bytes as rows of `bits` floats, 0 or 1, the most significant bit of a byte first."""
    shifts = torch.arange(7, -1, -1, device=packed.device)
    return ((packed.long()[..., None] >> shifts) & 1).reshape(len(packed), -1)[:, :bits].float()


def _shown(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.4f}"
