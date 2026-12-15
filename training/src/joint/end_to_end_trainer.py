
import logging
import signal
import threading
import time
from typing import Any

import numpy as np
import torch
from pydantic import ConfigDict, Field
from torch.nn import functional

from src.common.datamodels import FrozenModel
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.joint.end_to_end_data import (
    EndToEndBatch,
    EndToEndConfig,
    EndToEndTrainingData,
    EndToEndTuningData,
    GridReading,
    draw_batch,
)
from src.joint.end_to_end_passes import JointEncoderPasses
from src.joint.network import JointEncoderNetwork

logger = logging.getLogger(__name__)


class EndToEndMeasurement(FrozenModel):
    """The joint encoder on the tuning molecules after some steps: the training loss since the last measurement and
    its parts; the rival rate of each score over every molecule and by cell; the separating-bit rate; the window
    rank (reciprocal rank, 0 past 25, and the share in the first 300)."""

    step: int
    training_loss: float
    loss_parts: dict[str, float]
    rival_rate: float
    rival_rates: dict[str, float]
    rival_rates_by_cell: dict[str, dict[str, float]]
    separating_bit_rate: float
    separating_bit_rate_by_cell: dict[str, float]
    window_reciprocal_rank: float
    window_in_300: float
    window_molecules: int
    seconds: float


class EndToEndResult(FrozenModel):
    """The end of a training or of one stretch: the kept weights (None when stopped before the end), their step and
    rival rate, every measurement, whether it stopped to be resumed, and the step reached."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    kept_state: dict[str, Any] | None
    kept_step: int | None
    kept_rival_rate: float | None
    measurements: tuple[EndToEndMeasurement, ...]
    stopped: bool
    step: int = Field(ge=0)


def learning_rate_share(step: int, config: EndToEndConfig) -> float:
    """The share of the peak rate at `step`: rising over the warm-up, then a cosine down to `final_share`, where it
    stays past the planned end."""
    warmup = int(config.warmup_share * config.steps)
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, config.steps - warmup))
    return config.final_share + (1.0 - config.final_share) * 0.5 * (1.0 + float(np.cos(np.pi * progress)))


class EndToEndTrainer:
    """Trains a `JointEncoderNetwork` end to end and keeps its checkpoints in `checkpoint_repository`. `inputs` names
    each input with its hash (the data, the towers it started from, the record stores); a resumed run refuses other
    settings or inputs."""

    def __init__(
        self,
        checkpoint_repository: TrainingCheckpointRepository,
        network: JointEncoderNetwork,
        config: EndToEndConfig,
        grid: GridReading,
        device: torch.device,
        inputs: dict[str, str],
        code: str,
    ):
        self.checkpoint_repository = checkpoint_repository
        self.network = network.to(device)
        self.config = config
        self.grid = grid
        self.device = device
        self.inputs = dict(inputs)
        self.code = code
        self.passes = JointEncoderPasses(self.network, grid, device)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": network.tower_parameters(), "lr": config.tower_learning_rate, "peak": "tower"},
                {"params": network.new_parameters(), "lr": config.learning_rate, "peak": "new"},
            ],
            weight_decay=config.weight_decay,
        )
        self._stop_signalled = False

    # ---- the step --------------------------------------------------------------------------------------------------

    def loss(self, data: EndToEndTrainingData, batch: EndToEndBatch) -> tuple[torch.Tensor, dict[str, float]]:
        """The step's loss: the heads the arm uses, each weighing 1, and each part's value."""
        config, network = self.config, self.network
        measured = batch.measured_groups
        reading = self.passes.read_measured(data.spectra, batch.spectra, batch.adducts, batch.neutral_masses)
        if len(batch.query_slots):
            queries = self.passes.read(
                batch.query_spectra, batch.query_slots, batch.query_adducts, batch.query_neutral_masses, True
            )
            vector = torch.cat([reading.vector, queries.vector])
            bit_logits = torch.cat([reading.bit_logits, queries.bit_logits])
            bit_gains = torch.cat([reading.bit_gains, queries.bit_gains])
        else:
            vector, bit_logits, bit_gains = reading.vector, reading.bit_logits, reading.bit_gains
        size = len(batch.true_rows)
        fingerprint_size = network.config.heads.fingerprint_size
        used = [batch.true_rows, batch.wide_rows[batch.wide_rows >= 0], batch.narrow_rows[batch.narrow_rows >= 0]]
        unique = np.unique(np.concatenate(used))
        parts = self.passes.structure_parts(data.structures, unique)

        def index(rows: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(np.searchsorted(unique, np.maximum(rows, 0)), device=self.device)

        true_index = index(batch.true_rows)
        true_bits = torch.as_tensor(data.structures.dense_bits(batch.true_rows, fingerprint_size), device=self.device)
        found: dict[str, torch.Tensor] = {}
        found["fingerprint"] = functional.binary_cross_entropy_with_logits(bit_logits, true_bits)
        # The generated legs the step reads: each measured group's true structure and narrow rivals, with legs on.
        members = np.concatenate([batch.true_rows[:measured, None], batch.narrow_rows], axis=1)
        member_present = members >= 0
        with_legs = member_present & batch.legs_on[:, None]
        leg_rows = data.structures.record_rows[np.maximum(members, 0)]
        pair_keys = np.where(with_legs, leg_rows * 4 + batch.grid_adducts[:, None], -1)
        pairs = np.unique(pair_keys[pair_keys >= 0])
        legs = (
            self.passes.legs(data.records, pairs // 4, pairs % 4)
            if len(pairs)
            else torch.zeros((0, network.config.heads.width), device=self.device)
        )
        leg_index = torch.as_tensor(np.searchsorted(pairs, np.maximum(pair_keys, 0)), device=self.device)
        member_legs = (
            legs[leg_index.clamp(max=max(len(pairs) - 1, 0))]
            if len(pairs)
            else torch.zeros((*members.shape, network.config.heads.width), device=self.device)
        )
        with_legs_tensor = torch.as_tensor(with_legs, device=self.device)
        fused = network.fused_vectors(parts[index(members)], member_legs, with_legs_tensor)
        found["fingerprint_structures"] = functional.binary_cross_entropy_with_logits(
            network.heads.structure_bit_logits(fused[:, 0]), true_bits[:measured]
        )
        if config.uses_embedding_head:
            # The wide softmax, bits only.
            bits_vectors = network.bits_vectors(parts)
            target = torch.arange(size, device=self.device)
            wide_present = torch.as_tensor(batch.wide_rows >= 0, device=self.device)
            own = bits_vectors[index(batch.wide_rows)]
            cosines = torch.cat([vector @ bits_vectors[true_index].T, torch.einsum("gd,gkd->gk", vector, own)], dim=1)
            mask = torch.cat([torch.ones((size, size), dtype=torch.bool, device=self.device), wide_present], dim=1)
            found["bits"] = functional.cross_entropy(
                (cosines / config.temperature).masked_fill(~mask, float("-inf")), target
            )
            # The narrow softmax, fused; and generated only where the legs are on.
            present = torch.as_tensor(member_present, device=self.device)
            narrow = torch.einsum("gd,gkd->gk", vector[:measured], fused) / config.temperature
            zero = torch.zeros(measured, dtype=torch.long, device=self.device)
            found["fused"] = functional.cross_entropy(narrow.masked_fill(~present, float("-inf")), zero)
            on = torch.as_tensor(batch.legs_on, device=self.device)
            if bool(on.any()):
                generated = torch.einsum("gd,gkd->gk", vector[:measured][on], member_legs[on]) / config.temperature
                found["generated"] = functional.cross_entropy(
                    generated.masked_fill(~with_legs_tensor[on], float("-inf")), zero[on]
                )
            if config.uses_selector:
                weighted = bit_gains * bit_logits
                on_trues = network.heads.selector_scale * (weighted @ true_bits.T)
                bits, offsets = data.structures.bit_lists(np.maximum(batch.wide_rows, 0).reshape(-1))
                reading_of = torch.arange(size, device=self.device).repeat_interleave(batch.wide_rows.shape[1])
                on_own = network.heads.selector_scores(
                    weighted,
                    reading_of,
                    torch.as_tensor(bits, device=self.device),
                    torch.as_tensor(offsets).to(self.device),
                )
                selector = torch.cat([on_trues, on_own.view(size, -1)], dim=1).masked_fill(~mask, float("-inf"))
                found["selector"] = functional.cross_entropy(selector, target)
        total = sum(found.values())
        return total, {name: float(value.detach()) for name, value in found.items()}

    # ---- the measurement -------------------------------------------------------------------------------------------

    def measure(self, tuning: EndToEndTuningData) -> dict[str, Any]:
        """Section 6's measures on the tuning molecules (`JointEncoderPasses.measure`)."""
        return self.passes.measure(tuning)

    # ---- the loop --------------------------------------------------------------------------------------------------

    def fit(
        self,
        data: EndToEndTrainingData,
        tuning: EndToEndTuningData,
        resume: bool = False,
        stop_after_seconds: float | None = None,
        stop_at: int | None = None,
    ) -> EndToEndResult:
        """Train to the configured steps; stop early with a checkpoint after `stop_after_seconds` of this stretch, at
        `stop_at` steps (a test's stop), on a `STOP` file or on SIGTERM. Without `resume`, a folder that already holds
        a checkpoint is refused."""
        config = self.config
        state = self._start(resume)
        step, measurements, kept, losses = state["step"], state["measurements"], state["kept"], state["losses"]
        parts: dict[str, list[float]] = state["parts"]
        last_checkpoint = stretch_started = time.monotonic()
        started = time.monotonic() - state["seconds"]
        previous_handler = signal.signal(signal.SIGTERM, self._on_sigterm) if _main_thread() else None

        def save() -> None:
            self._save(step, measurements, kept, losses, parts, time.monotonic() - started)

        def stopped() -> EndToEndResult:
            save()
            logger.info("stopped at step %d with a checkpoint: --resume goes on", step)
            return EndToEndResult(
                kept_state=None,
                kept_step=None,
                kept_rival_rate=None,
                measurements=tuple(measurements),
                stopped=True,
                step=step,
            )

        try:
            self.network.train()
            while step < config.steps:
                if stop_at is not None and step >= stop_at:
                    return stopped()
                batch = draw_batch(data, config, self.grid, step)
                share = learning_rate_share(step, config)
                for group in self.optimizer.param_groups:
                    peak = config.tower_learning_rate if group["peak"] == "tower" else config.learning_rate
                    group["lr"] = peak * share
                loss, loss_parts = self.loss(data, batch)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), config.gradient_clip)
                self.optimizer.step()
                losses.append(float(loss.detach()))
                for name, value in loss_parts.items():
                    parts.setdefault(name, []).append(value)
                step += 1
                if step % 200 == 0:
                    logger.info(
                        "step %d: loss %.4f (%s), %.3f s a step",
                        step,
                        float(np.mean(losses[-200:])),
                        ", ".join(f"{k} {np.mean(v[-200:]):.4f}" for k, v in parts.items()),
                        (time.monotonic() - stretch_started) / max(1, step - state["step"]),
                    )
                if step % config.evaluate_every == 0 or step == config.steps:
                    measured_at = time.monotonic()
                    read = self.measure(tuning)
                    measurement = EndToEndMeasurement(
                        step=step,
                        training_loss=float(np.mean(losses)) if losses else float("nan"),
                        loss_parts={name: float(np.mean(values)) for name, values in parts.items()},
                        seconds=time.monotonic() - started,
                        **read,
                    )
                    losses, parts = [], {}
                    measurements.append(measurement)
                    logger.info(
                        "measured at step %d in %.0f s: %s",
                        step,
                        time.monotonic() - measured_at,
                        measurement.model_dump(),
                    )
                    if kept is None or measurement.rival_rate > kept["rival_rate"] + config.keep_margin:
                        kept = {
                            "state": {k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()},
                            "step": step,
                            "rival_rate": measurement.rival_rate,
                        }
                        self.checkpoint_repository.save_kept(kept)
                    save()
                    last_checkpoint = time.monotonic()
                elif time.monotonic() - last_checkpoint > 60 * config.checkpoint_minutes:
                    save()
                    last_checkpoint = time.monotonic()
                out_of_time = stop_after_seconds is not None and time.monotonic() - stretch_started > stop_after_seconds
                if step < config.steps and (
                    out_of_time or self._stop_signalled or self.checkpoint_repository.stop_requested()
                ):
                    return stopped()
        finally:
            if previous_handler is not None:
                signal.signal(signal.SIGTERM, previous_handler)
        save()
        return EndToEndResult(
            kept_state=kept["state"] if kept else None,
            kept_step=kept["step"] if kept else None,
            kept_rival_rate=kept["rival_rate"] if kept else None,
            measurements=tuple(measurements),
            stopped=False,
            step=step,
        )

    # ---- checkpoints -----------------------------------------------------------------------------------------------

    def _identity(self) -> dict[str, Any]:
        return {
            "settings": self.config.model_dump(mode="json"),
            "network": self.network.config.model_dump(mode="json"),
            "inputs": self.inputs,
        }

    def _start(self, resume: bool) -> dict[str, Any]:
        fresh = {"step": 0, "measurements": [], "kept": None, "losses": [], "parts": {}, "seconds": 0.0}
        if not resume:
            if self.checkpoint_repository.exists():
                raise ValueError(
                    f"{self.checkpoint_repository.directory} already holds a checkpoint: resume it (--resume) or "
                    "train under another name"
                )
            return fresh
        checkpoint = self.checkpoint_repository.latest()
        if checkpoint is None:
            raise ValueError(f"no checkpoint to resume in {self.checkpoint_repository.directory}")
        differences = _differences(checkpoint["identity"], self._identity())
        if differences:
            raise ValueError("the checkpoint was made with other settings or inputs: " + "; ".join(differences))
        self.checkpoint_repository.clear_stop()
        self.network.load_state_dict(checkpoint["network_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if torch.cuda.is_available() and checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        kept_file = self.checkpoint_repository.kept()
        kept = None
        if checkpoint["kept_step"] is not None and kept_file is not None:
            kept = {"state": kept_file["state"], "step": kept_file["step"], "rival_rate": kept_file["rival_rate"]}
        logger.info("resumed at step %d", checkpoint["step"])
        return {
            "step": checkpoint["step"],
            "measurements": [EndToEndMeasurement.model_validate(m) for m in checkpoint["measurements"]],
            "kept": kept,
            "losses": list(checkpoint["losses"]),
            "parts": {name: list(values) for name, values in checkpoint["parts"].items()},
            "seconds": checkpoint["seconds"],
        }

    def _save(self, step: int, measurements, kept, losses: list[float], parts, seconds: float) -> None:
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
                "losses": list(losses),
                "parts": {name: list(values) for name, values in parts.items()},
                "seconds": seconds,
            },
            step,
        )

    def _on_sigterm(self, signum, frame) -> None:
        self._stop_signalled = True


def _main_thread() -> bool:
    return threading.current_thread() is threading.main_thread()


def _differences(stored: dict[str, Any], current: dict[str, Any], path: str = "") -> list[str]:
    if isinstance(stored, dict) and isinstance(current, dict):
        found = []
        for key in sorted(set(stored) | set(current)):
            found += _differences(stored.get(key), current.get(key), f"{path}.{key}" if path else key)
        return found
    return [] if stored == current else [f"{path}: {stored} in the checkpoint, {current} now"]
