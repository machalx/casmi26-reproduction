
import logging
import math
import signal
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from pydantic import ConfigDict
from torch.nn import functional

from src.common.datamodels import FrozenModel
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.decoder.bit_corruption import BitCorruption, corrupted_bits, cut_bits
from src.decoder.datamodels import BitStreamTrainingConfig, PriorTrainingConfig, StructureArrays
from src.decoder.formula_partners import FormulaPartners
from src.decoder.network import StructureDecoderNetwork
from src.decoder.structure_tokens import PADDING_TOKEN
from src.decoder.trainer import GRADIENT_NORM, StructureDecoderTrainer, StructurePriorTrainer, check_not_collapsed

logger = logging.getLogger(__name__)

# The settings each measurement reads, and the two whose mean keeps the weights (r = 0.5).
ALL_BITS = "all bits"
FOUND_HALF_RANDOM = "r 0.5 random"
FOUND_HALF_FORMULA = "r 0.5 formula"
FAMILY_LOW = "q 0.15 family"
STREAM_OFF = "off"
KEPT_BY = (FOUND_HALF_RANDOM, FOUND_HALF_FORMULA)
MEASURE_BATCH = 64
# A step's seed: the run's seed and the step, apart.
STEP_SEED_FACTOR = 1_000_003


class BitCorpus(FrozenModel):
    """The structures a bit-stream training draws: the corpus' arrays, each structure's bits (ascending, -1 after the
    last) and its formula's code (`CorpusBits`)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    arrays: StructureArrays
    bits: np.ndarray
    formula_codes: np.ndarray


class BitMeasureSet(FrozenModel):
    """What a measurement reads: the far tuning structures, the bits each setting shows them (fixed once, so that two
    measurements read the same bits), and the pair of the swap check (two structures of one formula, their bits)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    structures: StructureArrays
    # Setting name to (structures, places) bits; `STREAM_OFF` to the true bits, hidden.
    settings: dict[str, np.ndarray]
    swap_structures: StructureArrays
    swap_bits: np.ndarray


class SwapCheck(FrozenModel):

    score_change: float
    bit_gradient: float
    cross_attention_gradient: float
    output_gradient: float
    output_gradient_difference: float


class BitStreamMeasurement(FrozenModel):
    """The writer after some steps: the training loss a token over the window, each setting's mean log-probability
    of the far structures (nats a structure), the measure the weights are kept by, and the swap check."""

    step: int
    training_loss: float
    log_probabilities: dict[str, float]
    kept_measure: float | None
    swap: SwapCheck | None
    seconds: float


class BitStreamResult(FrozenModel):
    """The end of a run: the kept weights (None when it stopped before its end), their step, every measurement, and
    whether it was asked to stop."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    kept_state: dict[str, Any] | None
    kept_step: int | None
    measurements: tuple[BitStreamMeasurement, ...]
    stopped: bool


def measure_settings(
    true_bits: np.ndarray, partner_bits: np.ndarray, seed: int, fingerprint_bits: int = 4096
) -> dict[str, np.ndarray]:
    """The bits each measurement setting shows the structures of `true_bits` (structures, places), corrupted once on
    the CPU with `seed`: every bit, r = 0.5 by `random` and by `formula`, q = 0.15 by `family`, and the stream off."""
    true = torch.as_tensor(np.asarray(true_bits)).long()
    partners = torch.as_tensor(np.asarray(partner_bits)).long()
    count, places = true.shape
    settings = {ALL_BITS: true.numpy()}
    for name, kind, found, kept in (
        (FOUND_HALF_RANDOM, BitCorruption.RANDOM, 0.5, 1.0),
        (FOUND_HALF_FORMULA, BitCorruption.FORMULA, 0.5, 1.0),
        (FAMILY_LOW, BitCorruption.FAMILY, 1.0, 0.15),
    ):
        settings[name] = corrupted_bits(
            true,
            partners,
            torch.full((count,), int(kind)),
            torch.full((count,), found),
            torch.full((count,), kept),
            torch.Generator().manual_seed(seed),
            fingerprint_bits,
            places,
        ).numpy()
    settings[STREAM_OFF] = true.numpy()
    return settings


def swap_check(network: StructureDecoderNetwork, structures: dict[str, torch.Tensor], bits: torch.Tensor) -> SwapCheck:
    was_training = network.training
    network.eval()
    sequences = structures["tokens"].long()
    sequences = sequences[:, : int((sequences != PADDING_TOKEN).sum(dim=1).max())]
    heavy_atoms, hydrogens = structures["heavy_atoms"], structures["hydrogens"]

    def log_probabilities(shown: torch.Tensor) -> torch.Tensor:
        memory, padding = network.prior_memory(2, shown)
        return network.log_probabilities(sequences, heavy_atoms, hydrogens, memory, padding)

    blocks = [layer.multihead_attn for layer in network.decoder.layers]
    inputs = [block.in_proj_weight for block in blocks]
    outputs = [block.out_proj.weight for block in blocks]
    with torch.autocast(sequences.device.type, enabled=False):
        own = log_probabilities(bits)
        swapped = log_probabilities(bits.flip(0))
        gradients = torch.autograd.grad(-own.sum(), [network.bit_embedding.weight, *inputs, *outputs])
        swapped_outputs = torch.autograd.grad(-swapped.sum(), outputs)
    network.train(was_training)
    own_outputs = gradients[1 + len(inputs) :]
    return SwapCheck(
        score_change=float((own - swapped).detach().abs().mean()),
        bit_gradient=float(gradients[0].norm()),
        cross_attention_gradient=float(torch.stack([g.norm() for g in gradients[1 : 1 + len(inputs)]]).norm()),
        output_gradient=float(torch.stack([g.norm() for g in own_outputs]).norm()),
        output_gradient_difference=float(
            torch.stack([(a - b).norm() for a, b in zip(own_outputs, swapped_outputs, strict=True)]).norm()
        ),
    )


def learning_rate_share(step: int, config: BitStreamTrainingConfig) -> float:
    """The share of the peak rate at `step` (0 before the first): a rise over the warm-up, then a cosine down to
    `final_share`, where it stays past the planned end."""
    warmup = max(1, min(config.warmup_steps, config.steps // 2))
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, config.steps - warmup))
    return config.final_share + (1.0 - config.final_share) * 0.5 * (1.0 + math.cos(math.pi * progress))


class BitStreamPriorTrainer:

    def __init__(
        self,
        checkpoint_repository: TrainingCheckpointRepository,
        network: StructureDecoderNetwork,
        config: BitStreamTrainingConfig,
        device: torch.device,
        inputs: dict[str, str],
        code: str,
    ):
        if network.config.bit_stream is None:
            raise ValueError("the bit-stream training needs a decoder with a bit stream (stream G)")
        if abs(sum(config.group_shares) - 1.0) > 1e-6 or abs(sum(config.kind_shares) - 1.0) > 1e-6:
            raise ValueError("the groups' shares and the kinds' shares each add up to 1")
        self.checkpoint_repository = checkpoint_repository
        self.network = network.to(device)
        self.config = config
        self.device = device
        self.inputs = dict(inputs)
        self.code = code
        self.optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, config.adam_beta2),
        )
        self._stop_signalled = False
        # When this process's part of the run began, and its first step: the pace of a step is read from the two.
        self._chunk = (time.monotonic(), 0)

    def fit(
        self,
        corpus: BitCorpus,
        measure_set: BitMeasureSet | None,
        resume: bool = False,
        stop_at: int | None = None,
        keep: Callable[[StructureDecoderNetwork, list[BitStreamMeasurement]], None] | None = None,
    ) -> BitStreamResult:
        """Train to the configured steps, or to `stop_at` (a chunk's end: a checkpoint, then the run returns as
        stopped). Without `resume`, a folder that holds a checkpoint is refused; with it, the run goes on from the last
        checkpoint. `keep` is called with the network and the measurements whenever the kept weights change (at every
        measurement without a measure set)."""
        config, network = self.config, self.network
        places = network.config.bit_stream.tokens
        fingerprint_bits = network.config.bit_stream.bits
        if corpus.bits.shape[1] > places:
            raise ValueError(f"the corpus' bits have {corpus.bits.shape[1]} places; the stream holds {places}")
        state = self._start(resume)
        step, measurements, kept = state["step"], state["measurements"], state["kept"]
        window = state["window"]
        started = time.monotonic() - state["seconds"]
        last_checkpoint = time.monotonic()
        self._chunk = (time.monotonic(), step)

        prior = StructurePriorTrainer(
            network.config,
            PriorTrainingConfig(batch_size=config.batch_size, group_shares=config.group_shares),
            self.device,
        )
        groups = torch.as_tensor(np.asarray(corpus.arrays.groups).astype(np.int64))
        members = [torch.nonzero(groups == code).flatten() for code in range(len(config.group_shares))]
        partners = FormulaPartners(np.asarray(corpus.formula_codes))
        tokens = torch.as_tensor(np.asarray(corpus.arrays.tokens))
        heavy_atoms = torch.as_tensor(np.asarray(corpus.arrays.heavy_atoms))
        hydrogens = torch.as_tensor(np.asarray(corpus.arrays.hydrogens))
        bits = torch.as_tensor(np.array(corpus.bits))
        kind_chances = torch.as_tensor(config.kind_shares, dtype=torch.float)
        logger.info(
            "Bit stream: %d structures, groups %s, shares %s; %d places, cut to %d for %.0f%%, hidden for %.0f%%; "
            "%s far structures measured",
            len(tokens),
            [len(of_group) for of_group in members],
            config.group_shares,
            places,
            config.cut_tokens,
            100 * config.cut_share,
            100 * config.hidden_share,
            "no" if measure_set is None else len(measure_set.structures.tokens),
        )
        previous_handler = signal.signal(signal.SIGTERM, self._on_sigterm) if _main_thread() else None
        try:
            network.train()
            while step < config.steps:
                if stop_at is not None and step >= stop_at:
                    break
                seed = config.seed * STEP_SEED_FACTOR + step
                draws = torch.Generator().manual_seed(seed)
                rows = prior.draws(members, draws)
                count = len(rows)
                partner_rows = partners.of_rows(rows, config.partners, draws)
                partner_bits = torch.where(
                    partner_rows[..., None] >= 0, bits[partner_rows.clamp_min(0)].long(), torch.full((1,), -1)
                )
                kinds = torch.multinomial(kind_chances, count, replacement=True, generator=draws)
                low, high = config.found_range
                found = low + (high - low) * torch.rand(count, generator=draws)
                kept_shares = torch.rand(count, generator=draws)
                cut = torch.where(
                    torch.rand(count, generator=draws) < config.cut_share,
                    torch.full((count,), config.cut_tokens),
                    torch.full((count,), places),
                )
                hidden = torch.rand(count, generator=draws) < config.hidden_share
                shown = corrupted_bits(
                    bits[rows].long().to(self.device),
                    partner_bits.to(self.device),
                    kinds.to(self.device),
                    found.to(self.device),
                    kept_shares.to(self.device),
                    torch.Generator(device=self.device).manual_seed(seed),
                    fingerprint_bits,
                    places,
                )
                shown = cut_bits(shown, cut.to(self.device))
                batch = {
                    "tokens": tokens[rows].to(self.device, non_blocking=True),
                    "heavy_atoms": heavy_atoms[rows].to(self.device, non_blocking=True),
                    "hydrogens": hydrogens[rows].to(self.device, non_blocking=True),
                }
                hidden = hidden.to(self.device)
                for group in self.optimizer.param_groups:
                    group["lr"] = config.learning_rate * learning_rate_share(step, config)
                self.optimizer.zero_grad(set_to_none=True)
                places_t = torch.arange(count, device=self.device)
                token_count = StructureDecoderTrainer._token_count(batch, places_t)
                step_loss = 0.0
                for group in StructureDecoderTrainer._length_groups(batch, places_t):
                    loss = self._loss_sum(batch, group, shown[group], hidden[group])
                    (loss / token_count).backward()
                    step_loss += float(loss.detach())
                gradient = float(torch.nn.utils.clip_grad_norm_(network.parameters(), GRADIENT_NORM))
                self.optimizer.step()
                step += 1
                window["loss"] += step_loss / token_count
                window["steps"] += 1
                window["measured_loss"] += step_loss / token_count
                window["measured_steps"] += 1
                window["largest_gradient"] = max(window["largest_gradient"], gradient)
                if step % config.log_every == 0:
                    self._log_window(step, window, started)
                if step % config.evaluate_every == 0 or step == config.steps:
                    measurement = self._measure(step, window, measure_set, started)
                    measurements.append(measurement)
                    better = kept is None or (
                        measurement.kept_measure is not None
                        and (kept["measure"] is None or measurement.kept_measure > kept["measure"])
                    )
                    if measure_set is None or better:
                        kept = {
                            "state": {k: v.detach().cpu().clone() for k, v in network.state_dict().items()},
                            "step": step,
                            "measure": measurement.kept_measure,
                        }
                        self.checkpoint_repository.save_kept(kept)
                        if keep is not None:
                            keep(network, measurements)
                    network.train()
                if step % config.checkpoint_every == 0 or (
                    time.monotonic() - last_checkpoint > 60 * config.checkpoint_minutes
                ):
                    self._save(step, measurements, kept, window, time.monotonic() - started)
                    last_checkpoint = time.monotonic()
                if self._stop_signalled or self.checkpoint_repository.stop_requested():
                    self._save(step, measurements, kept, window, time.monotonic() - started)
                    logger.info("asked to stop: checkpoint written at step %d", step)
                    return BitStreamResult(
                        kept_state=None, kept_step=None, measurements=tuple(measurements), stopped=True
                    )
        finally:
            if previous_handler is not None:
                signal.signal(signal.SIGTERM, previous_handler)
        if step < config.steps:
            self._save(step, measurements, kept, window, time.monotonic() - started)
            logger.info("the chunk ends: checkpoint written at step %d", step)
            return BitStreamResult(kept_state=None, kept_step=None, measurements=tuple(measurements), stopped=True)
        self._save(step, measurements, kept, window, time.monotonic() - started)
        return BitStreamResult(
            kept_state=kept["state"] if kept else None,
            kept_step=kept["step"] if kept else None,
            measurements=tuple(measurements),
            stopped=False,
        )

    def _loss_sum(
        self, batch: dict[str, torch.Tensor], places: torch.Tensor, shown: torch.Tensor, hidden: torch.Tensor
    ) -> torch.Tensor:
        """Minus the log-probability of the true next token, summed over the tokens of the structures at `places`,
        each written from its formula and its bits `shown` (the stream off where `hidden`)."""
        sequences = batch["tokens"][places].long()
        sequences = sequences[:, : int((sequences != PADDING_TOKEN).sum(dim=1).max())]
        inputs, targets = sequences[:, :-1], sequences[:, 1:]
        width = max(int((shown >= 0).sum(dim=1).max()), 1)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            memory, memory_padding = self.network.prior_memory(len(places), shown[:, :width], None, hidden)
            scores = self.network.write(
                inputs, batch["heavy_atoms"][places], batch["hydrogens"][places], memory, memory_padding
            )
        return functional.cross_entropy(
            scores.float().reshape(-1, scores.shape[-1]),
            targets.reshape(-1),
            ignore_index=PADDING_TOKEN,
            reduction="sum",
        )

    def log_probabilities(self, measure_set: BitMeasureSet) -> dict[str, float]:
        """Each setting's mean log-probability of the measured structures (nats a structure), dropout off."""
        network = self.network
        network.eval()
        structures = measure_set.structures
        tokens = torch.as_tensor(np.asarray(structures.tokens), device=self.device).long()
        heavy_atoms = torch.as_tensor(np.asarray(structures.heavy_atoms), device=self.device)
        hydrogens = torch.as_tensor(np.asarray(structures.hydrogens), device=self.device)
        means = {}
        with (
            torch.no_grad(),
            torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"),
        ):
            for name, shown in measure_set.settings.items():
                shown_t = torch.as_tensor(np.asarray(shown), device=self.device).long()
                totals = []
                for batch in torch.arange(len(tokens), device=self.device).split(MEASURE_BATCH):
                    sequences = tokens[batch]
                    sequences = sequences[:, : int((sequences != PADDING_TOKEN).sum(dim=1).max())]
                    hide = torch.full((len(batch),), name == STREAM_OFF, device=self.device)
                    memory, padding = network.prior_memory(len(batch), shown_t[batch], None, hide)
                    totals.append(
                        network.log_probabilities(sequences, heavy_atoms[batch], hydrogens[batch], memory, padding)
                    )
                means[name] = float(torch.cat(totals).mean())
        return means

    def _measure(
        self, step: int, window: dict[str, float], measure_set: BitMeasureSet | None, started: float
    ) -> BitStreamMeasurement:
        training_loss = window["measured_loss"] / max(window["measured_steps"], 1)
        window["measured_loss"], window["measured_steps"] = 0.0, 0
        log_probabilities, kept_measure, swap = {}, None, None
        if measure_set is not None:
            log_probabilities = self.log_probabilities(measure_set)
            kept_measure = float(np.mean([log_probabilities[name] for name in KEPT_BY]))
            swap_structures = {
                "tokens": torch.as_tensor(np.asarray(measure_set.swap_structures.tokens), device=self.device),
                "heavy_atoms": torch.as_tensor(np.asarray(measure_set.swap_structures.heavy_atoms), device=self.device),
                "hydrogens": torch.as_tensor(np.asarray(measure_set.swap_structures.hydrogens), device=self.device),
            }
            swap = swap_check(
                self.network, swap_structures, torch.as_tensor(np.asarray(measure_set.swap_bits), device=self.device)
            )
        measurement = BitStreamMeasurement(
            step=step,
            training_loss=training_loss,
            log_probabilities=log_probabilities,
            kept_measure=kept_measure,
            swap=swap,
            seconds=time.monotonic() - started,
        )
        logger.info(
            "step %d: training loss %.4f; far structures, nats a structure: %s; kept by %s",
            step,
            training_loss,
            ", ".join(f"{name} {value:.3f}" for name, value in log_probabilities.items()) or "not measured",
            "not measured" if kept_measure is None else f"{kept_measure:.3f}",
        )
        if swap is not None:
            logger.info(
                "step %d: swap check: scores move %.4g nats; gradient at the bit vectors %.3g, the cross-attention's "
                "inputs %.3g, outputs %.3g (moved %.3g by the swap)",
                step,
                swap.score_change,
                swap.bit_gradient,
                swap.cross_attention_gradient,
                swap.output_gradient,
                swap.output_gradient_difference,
            )
        return measurement

    def _log_window(self, step: int, window: dict[str, float], started: float) -> None:
        loss = window["loss"] / max(window["steps"], 1)
        seconds = time.monotonic() - started
        logger.info(
            "step %d: training loss %.4f; largest gradient norm %.3g; learning rate %.3g; %.0f ms a step so far "
            "(%.0f s); %.1f GB on the device at most",
            step,
            loss,
            window["largest_gradient"],
            self.optimizer.param_groups[0]["lr"],
            1000 * (time.monotonic() - self._chunk[0]) / max(step - self._chunk[1], 1),
            seconds,
            torch.cuda.max_memory_allocated() / 1e9 if self.device.type == "cuda" else 0.0,
        )
        check_not_collapsed("training loss", window["previous_loss"] or None, loss)
        window["previous_loss"] = loss
        window["loss"], window["steps"], window["largest_gradient"] = 0.0, 0, 0.0

    # ---- checkpoints -----------------------------------------------------------------------------------------------

    def _identity(self) -> dict[str, Any]:
        """What a resumed run must share with the checkpoint: the settings, the network's shape and the inputs."""
        return {
            "settings": self.config.model_dump(mode="json"),
            "network": self.network.config.model_dump(mode="json"),
            "inputs": self.inputs,
        }

    def _start(self, resume: bool) -> dict[str, Any]:
        window = {
            "loss": 0.0,
            "steps": 0,
            "largest_gradient": 0.0,
            "previous_loss": 0.0,
            "measured_loss": 0.0,
            "measured_steps": 0,
        }
        if not resume:
            if self.checkpoint_repository.exists():
                raise ValueError(
                    f"{self.checkpoint_repository.directory} already holds a checkpoint: resume it (--resume) or "
                    "train under another name"
                )
            # Phase B's zero start: the writer begins exactly as the prior writes.
            self.network.zero_cross_attention_output()
            return {"step": 0, "measurements": [], "kept": None, "window": window, "seconds": 0.0}
        checkpoint = self.checkpoint_repository.latest()
        if checkpoint is None:
            raise ValueError(f"no checkpoint to resume in {self.checkpoint_repository.directory}")
        differences = identity_differences(checkpoint["identity"], self._identity())
        if differences:
            raise ValueError("the checkpoint was made with other settings or inputs: " + "; ".join(differences))
        self.checkpoint_repository.clear_stop()
        self.network.load_state_dict(checkpoint["network_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if torch.cuda.is_available() and checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        kept = None
        kept_file = self.checkpoint_repository.kept()
        if checkpoint["kept_step"] is not None and kept_file is not None:
            kept = {"state": kept_file["state"], "step": kept_file["step"], "measure": kept_file["measure"]}
        window.update(checkpoint["window"])
        logger.info("resumed at step %d", checkpoint["step"])
        return {
            "step": checkpoint["step"],
            "measurements": [BitStreamMeasurement.model_validate(m) for m in checkpoint["measurements"]],
            "kept": kept,
            "window": window,
            "seconds": checkpoint["seconds"],
        }

    def _save(
        self,
        step: int,
        measurements: list[BitStreamMeasurement],
        kept: dict[str, Any] | None,
        window: dict[str, float],
        seconds: float,
    ) -> None:
        self.checkpoint_repository.save(
            {
                "identity": self._identity(),
                "code": self.code,
                "step": step,
                "network_state": {k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()},
                "optimizer_state": self.optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "measurements": [m.model_dump(mode="json") for m in measurements],
                "kept_step": kept["step"] if kept else None,
                "window": dict(window),
                "seconds": seconds,
            },
            step,
        )

    def _on_sigterm(self, signum, frame) -> None:
        self._stop_signalled = True


def _main_thread() -> bool:
    return threading.current_thread() is threading.main_thread()


def identity_differences(stored: Any, current: Any, path: str = "") -> list[str]:
    """Where two identities differ, as `settings.steps: 20000 in the checkpoint, 10000 now`."""
    if isinstance(stored, dict) and isinstance(current, dict):
        found = []
        for key in sorted(set(stored) | set(current)):
            found += identity_differences(stored.get(key), current.get(key), f"{path}.{key}" if path else key)
        return found
    return [] if stored == current else [f"{path}: {stored} in the checkpoint, {current} now"]
