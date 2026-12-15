
import logging
import math
import signal
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from pydantic import ConfigDict, Field

from src.common.datamodels import FrozenModel
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.forward.datamodels import ForwardTrainingConfig, FragmentGeneratorConfig, SpectrumLoss
from src.forward.network import MATCH_EPSILON, FragmentGeneratorNetwork, GeneratorBatch, match_scores
from src.forward.training_examples import PUBCHEM_KIND, TRUE_KIND, HeldOutBatches, batch_to

logger = logging.getLogger(__name__)
# Training losses are averaged over this many steps before the guard reads them.
GUARD_WINDOW = 200

CHECKPOINT_SECONDS = 20 * 60


class LossGuardError(RuntimeError):
    """A measured loss was not finite, or rose too far: the training collapsed."""


class ForwardMeasurement(FrozenModel):
    """One measurement on the held-out structures."""

    step: int
    training_spec_loss: float
    training_rank_loss: float | None
    held_out_match: float = Field(description="The true structures' mean match score.")
    held_out_rank_loss: float | None
    held_out_pairwise: float | None = Field(description="How often the true structure beats a wrong one.")
    held_out_loss: float
    seconds: float
    # Review B1: the held-out match by the true structure's mass band, with each band's count; and the held-out
    # structures over the fragment limit (never in the held-out set above), scored with every fragment as prediction
    # scores them. None without the reading (a run before the review, or without bands given).
    held_out_match_by_band: dict[str, float] | None = None
    held_out_structures_by_band: dict[str, int] | None = None
    over_limit_match: float | None = None
    over_limit_match_by_band: dict[str, float] | None = None
    over_limit_structures_by_band: dict[str, int] | None = None


class LossGuard:
    """Stops a training whose measured loss is not finite or rises over `limit` times the last measurement."""

    def __init__(self, limit: float):
        self.limit = limit
        self.last: dict[str, float] = {}

    def check(self, name: str, value: float) -> None:
        if not math.isfinite(value):
            raise LossGuardError(f"{name} is {value}")
        previous = self.last.get(name)
        if previous is not None and value > self.limit * previous:
            raise LossGuardError(f"{name} rose from {previous:.4f} to {value:.4f}, over {self.limit} times")
        self.last[name] = value


def group_losses(
    scores: torch.Tensor, group_index: torch.Tensor, kind: torch.Tensor, temperature: float, margin: float
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """`L_spec` over the true rows, and `L_rank` with the pairwise rate over the groups with a wrong structure."""
    true_rows = kind == TRUE_KIND
    spec_loss = (1.0 - scores[true_rows]).mean()
    groups = int(group_index.max()) + 1
    sizes = torch.bincount(group_index, minlength=groups)
    ranked = sizes[group_index] > 1
    if not ranked.any():
        return spec_loss, None, None
    logits = scores / temperature
    group_max = torch.full((groups,), float("-inf"), device=scores.device, dtype=scores.dtype)
    group_max = group_max.scatter_reduce(0, group_index, logits, reduce="amax")
    exponentials = torch.exp(logits - group_max[group_index])
    totals = torch.zeros(groups, device=scores.device, dtype=scores.dtype).scatter_add(0, group_index, exponentials)
    true_share = (exponentials / totals[group_index])[true_rows & ranked]
    rank_loss = torch.relu(-torch.log(true_share + margin)).mean()
    true_score = torch.zeros(groups, device=scores.device, dtype=scores.dtype)
    true_score[group_index[true_rows]] = scores[true_rows].detach()
    wrong = ~true_rows
    rivals = scores.detach()[wrong]
    against = true_score[group_index[wrong]]
    pairwise = ((against > rivals).float() + 0.5 * (against == rivals).float()).mean()
    return spec_loss, rank_loss, pairwise


def selected_rows(batch: dict, keep: torch.Tensor) -> dict:
    """The batch's candidate rows where `keep`, the groups renumbered."""
    tensors = batch["batch"].tensors
    chosen = {name: tensor[keep] for name, tensor in tensors.items()}
    group_index = batch["group_index"][keep]
    _, renumbered = torch.unique(group_index, return_inverse=True)
    return {
        "batch": GeneratorBatch(**chosen),
        "assignment": batch["assignment"][keep],
        "peak_shares": batch["peak_shares"][keep],
        "group_index": renumbered,
        "kind": batch["kind"][keep],
        **({"peak_mzs": batch["peak_mzs"][keep]} if "peak_mzs" in batch else {}),
    }


# Under a logarithm a share of zero is replaced by this.
LOG_EPSILON = 1e-4


def spectrum_losses(
    kind: SpectrumLoss,
    log_shares: torch.Tensor,
    assignment: torch.Tensor,
    peak_shares: torch.Tensor,
    peak_mzs: torch.Tensor | None = None,
) -> torch.Tensor:
    if kind == SpectrumLoss.COSINE:
        return 1.0 - match_scores(log_shares, assignment, peak_shares)
    landed = torch.zeros_like(peak_shares).scatter_add_(1, assignment, log_shares.exp())
    if kind == SpectrumLoss.CROSS_ENTROPY:
        return -(peak_shares * torch.log(landed + LOG_EPSILON))[:, :-1].sum(dim=1)
    if kind == SpectrumLoss.ENTROPY:

        def entropy(shares: torch.Tensor) -> torch.Tensor:
            return -(shares * torch.log(shares.clamp(min=1e-12))).sum(dim=1)

        mean = 0.5 * (landed + peak_shares)
        return (2.0 * entropy(mean) - entropy(landed) - entropy(peak_shares)) / math.log(4.0)
    if peak_mzs is None:
        raise ValueError("the mass-weighted loss needs the peaks' m/z: a builder made with_peak_mzs")
    weights = peak_mzs / (peak_shares * peak_mzs).sum(dim=1, keepdim=True).clamp(min=1e-6)
    weights = torch.cat([weights[:, :-1], torch.ones_like(weights[:, -1:])], dim=1)
    measured = peak_shares * weights
    generated = landed * weights
    generated = generated / generated.sum(dim=1, keepdim=True).clamp(min=1e-6)
    root = torch.sqrt(measured) * generated / torch.sqrt(generated + MATCH_EPSILON)
    return 1.0 - root[:, :-1].sum(dim=1)


class ForwardFitResult(FrozenModel):
    """The end of a training or of one stretch of it: the kept weights (None when the run stopped before its end),
    every measurement so far, and whether it stopped to be resumed."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    best_state: dict[str, torch.Tensor] | None
    measurements: tuple[ForwardMeasurement, ...]
    stopped: bool
    step: int


class FragmentGeneratorTrainer:

    def __init__(
        self,
        checkpoint_repository: TrainingCheckpointRepository,
        network: FragmentGeneratorNetwork,
        config: ForwardTrainingConfig,
        device: torch.device,
        inputs: dict[str, str] | None = None,
        code: str = "",
        held_out_bands: Mapping[int, str] | None = None,
        over_limit: HeldOutBatches | None = None,
    ):
        """`held_out_bands` (a structure's position to its mass band) and `over_limit` (`over_limit_batches`) add the
        readings of review B1 to each measurement; they change no step and no kept weight, and are no part of what a
        resumed run must match."""
        self.checkpoint_repository = checkpoint_repository
        self.network = network
        self.config = config
        self.device = device
        self.inputs = dict(inputs or {})
        self.code = code
        self.held_out_bands = held_out_bands
        self.over_limit = over_limit
        self._stop_signalled = False

    def fit(
        self,
        stream: Callable[[int], Iterator[dict]],
        held_out: Sequence[dict],
        resume: bool = False,
        stop_after_seconds: float | None = None,
        stop_at: int | None = None,
        checkpoint_seconds: float = CHECKPOINT_SECONDS,
        keep_step: int | None = None,
    ) -> ForwardFitResult:
        """Train for `config.steps` steps; `stream(step)` gives the batches of the steps after `step`."""
        config = self.config
        if keep_step is not None and not 1 <= keep_step <= config.steps:
            raise ValueError(f"the kept step is one of the training's {config.steps} steps, not {keep_step}")
        last_step = config.steps if keep_step is None else keep_step
        if not resume and self.checkpoint_repository.exists():
            raise ValueError(
                f"{self.checkpoint_repository.directory} already holds a checkpoint: resume it (--resume) or train "
                "under another name"
            )
        torch.manual_seed(config.seed)
        self.network.to(self.device)
        optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        guard = LossGuard(config.loss_rise_limit)
        measurements: list[ForwardMeasurement] = []
        best_state, best_loss = None, float("inf")
        spec_window, rank_window = [], []
        first_step, seconds_before = 0, 0.0
        if resume:
            restored = self._restored(optimizer, guard)
            first_step, measurements, spec_window, rank_window, seconds_before = restored
            kept = self.checkpoint_repository.kept()
            if kept is not None and kept["step"] <= first_step:
                best_state, best_loss = kept["state"], kept["held_out_loss"]
        started = time.perf_counter() - seconds_before
        stretch_started = last_checkpoint = time.perf_counter()
        batches = stream(first_step)
        previous_handler = signal.signal(signal.SIGTERM, self._on_sigterm) if _main_thread() else None

        def checkpoint(step: int) -> None:
            self._save(step, optimizer, guard, measurements, spec_window, rank_window, time.perf_counter() - started)

        try:
            for step in range(first_step + 1, last_step + 1):
                if stop_at is not None and step > stop_at:
                    checkpoint(step - 1)
                    return ForwardFitResult(
                        best_state=None, measurements=tuple(measurements), stopped=True, step=step - 1
                    )
                for group in optimizer.param_groups:
                    group["lr"] = config.learning_rate * self._learning_rate_factor(step - 1)
                self._step(step, next(batches), optimizer, guard, spec_window, rank_window, started, not len(held_out))
                if len(held_out) and (step % config.evaluate_every == 0 or step == last_step):
                    ranking = config.wrong_structures is not None and step > config.rank_from_step
                    measurement = self._measured(held_out, step, spec_window, rank_window, ranking, started)
                    spec_window, rank_window = [], []
                    # The held-out loss gains L_rank's term when it joins: measured apart before and after, so that
                    # the join is not read as a collapse (fg-s2-join-b stopped at step 3000 on 0.45 against 0.68).
                    guard.check("held-out loss with L_rank" if ranking else "held-out loss", measurement.held_out_loss)
                    measurements.append(measurement)
                    logger.info("held out at step %d: %s", step, measurement.model_dump())
                    # Weights are compared at the same loss: before L_rank joins, and after it.
                    comparable = not (config.wrong_structures is not None and not ranking)
                    if comparable and measurement.held_out_loss < best_loss:
                        best_loss = measurement.held_out_loss
                        best_state = {
                            name: tensor.detach().cpu().clone() for name, tensor in self.network.state_dict().items()
                        }
                        self.checkpoint_repository.save_kept(
                            {"state": best_state, "step": step, "held_out_loss": best_loss}
                        )
                    checkpoint(step)
                    last_checkpoint = time.perf_counter()
                elif time.perf_counter() - last_checkpoint > checkpoint_seconds:
                    checkpoint(step)
                    last_checkpoint = time.perf_counter()
                out_of_time = (
                    stop_after_seconds is not None and time.perf_counter() - stretch_started > stop_after_seconds
                )
                if step < last_step and (
                    out_of_time or self._stop_signalled or self.checkpoint_repository.stop_requested()
                ):
                    checkpoint(step)
                    logger.info("stopped at step %d with a checkpoint: --resume goes on", step)
                    return ForwardFitResult(best_state=None, measurements=tuple(measurements), stopped=True, step=step)
        finally:
            if previous_handler is not None:
                signal.signal(signal.SIGTERM, previous_handler)
        checkpoint(last_step)
        if best_state is None or keep_step is not None:
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in self.network.state_dict().items()}
        return ForwardFitResult(best_state=best_state, measurements=tuple(measurements), stopped=False, step=last_step)

    def _step(
        self,
        step: int,
        batch: dict,
        optimizer: torch.optim.Optimizer,
        guard: LossGuard,
        spec_window: list,
        rank_window: list,
        started: float,
        clear_windows: bool,
    ) -> None:
        """One training step on `batch`. With `clear_windows` (nothing held out, `--everything`) the logged losses are
        cleared at each log line: nothing is measured to clear them, and the logged loss is then the last interval's."""
        spec_loss, rank_loss = self.train_step(step, batch, optimizer)
        spec_window.append(spec_loss)
        if rank_loss is not None:
            rank_window.append(rank_loss)
        if step % GUARD_WINDOW == 0:
            guard.check("training L_spec", float(np.mean(spec_window)))
            logger.info(
                "step %d: L_spec %.4f%s, %.2f s a step",
                step,
                np.mean(spec_window),
                f", L_rank {np.mean(rank_window):.4f}" if rank_window else "",
                (time.perf_counter() - started) / step,
            )
            if clear_windows:
                spec_window.clear()
                rank_window.clear()

    def train_step(self, step: int, batch: dict, optimizer: torch.optim.Optimizer) -> tuple[float, float | None]:
        """One optimizer step on `batch` (as the loader gives it): the spectrum loss of the true rows, `L_rank` once
        it has joined, the clip. Returns the spectrum loss and `L_rank` (None without groups)."""
        config = self.config
        batch = batch_to(batch, self.device)
        ranking = config.wrong_structures is not None and step > config.rank_from_step
        if config.wrong_structures is not None:
            batch = self._mined(batch, ranking)
        self.network.train()
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            log_shares = self.network(batch["batch"])
        scores = match_scores(log_shares, batch["assignment"], batch["peak_shares"])
        spec_loss, rank_loss, _ = group_losses(
            scores, batch["group_index"], batch["kind"], config.rank_temperature, config.rank_margin
        )
        if config.spectrum_loss != SpectrumLoss.COSINE:
            true_rows = batch["kind"] == TRUE_KIND
            spec_loss = spectrum_losses(
                config.spectrum_loss, log_shares, batch["assignment"], batch["peak_shares"], batch.get("peak_mzs")
            )[true_rows].mean()
        loss = spec_loss + (config.rank_weight * rank_loss if ranking and rank_loss is not None else 0.0)
        if not torch.isfinite(loss):
            raise LossGuardError(f"the training loss is {float(loss)} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), config.clip_norm)
        optimizer.step()
        return spec_loss.item(), None if rank_loss is None else rank_loss.item()

    def learning_rate(self, step: int) -> float:
        """The learning rate of step `step` (the first is 1): the warmup, then the cosine over the config's steps."""
        return self.config.learning_rate * self._learning_rate_factor(step - 1)

    @torch.no_grad()
    def match_of(self, batch: dict) -> torch.Tensor:
        """Each candidate row's match score on `batch` (as the loader gives it), without gradient."""
        return self._scores(batch_to(batch, self.device))



    def _identity(self) -> dict[str, Any]:
        return {
            "settings": self.config.model_dump(mode="json"),
            "network": self.network.config.model_dump(mode="json"),
            "inputs": self.inputs,
        }

    def _save(
        self,
        step: int,
        optimizer: torch.optim.Optimizer,
        guard: LossGuard,
        measurements: list[ForwardMeasurement],
        spec_window: list,
        rank_window: list,
        seconds: float,
    ) -> None:
        self.checkpoint_repository.save(
            {
                "identity": self._identity(),
                "code": self.code,
                "step": step,
                "network_state": {k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "guard": dict(guard.last),
                "measurements": [m.model_dump(mode="json") for m in measurements],
                "spec_window": list(spec_window),
                "rank_window": list(rank_window),
                "seconds": seconds,
            },
            step,
        )

    def _restored(
        self, optimizer: torch.optim.Optimizer, guard: LossGuard
    ) -> tuple[int, list[ForwardMeasurement], list, list, float]:
        """The last checkpoint's state put back into the network, the optimizer and the guard: its step, its
        measurements, the logged windows and the seconds trained. Refused under other settings or inputs."""
        checkpoint = self.checkpoint_repository.latest()
        if checkpoint is None:
            raise ValueError(f"no checkpoint to resume in {self.checkpoint_repository.directory}")
        differences = identity_differences(with_later_defaults(checkpoint["identity"]), self._identity())
        if differences:
            raise ValueError("the checkpoint was made with other settings or inputs: " + "; ".join(differences))
        self.checkpoint_repository.clear_stop()
        self.network.load_state_dict(checkpoint["network_state"])
        self.network.to(self.device)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if torch.cuda.is_available() and checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        guard.last = dict(checkpoint["guard"])
        logger.info("resumed at step %d", checkpoint["step"])
        return (
            int(checkpoint["step"]),
            [ForwardMeasurement.model_validate(m) for m in checkpoint["measurements"]],
            list(checkpoint["spec_window"]),
            list(checkpoint["rank_window"]),
            float(checkpoint["seconds"]),
        )

    def _on_sigterm(self, signum, frame) -> None:
        self._stop_signalled = True

    def _learning_rate_factor(self, step: int) -> float:
        warmup = self.config.warmup_steps
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, self.config.steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    @torch.no_grad()
    def _scores(self, batch: dict) -> torch.Tensor:
        self.network.eval()
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            log_shares = self.network(batch["batch"])
        return match_scores(log_shares, batch["assignment"], batch["peak_shares"])

    def _mined(self, batch: dict, ranking: bool) -> dict:
        """Of each group's PubChem rows, the `pubchem` the network scores highest; none before L_rank joins."""
        quota = self.config.wrong_structures
        pubchem = batch["kind"] == PUBCHEM_KIND
        if not ranking:
            return selected_rows(batch, batch["kind"] == TRUE_KIND)
        if not pubchem.any() or quota.pubchem_drawn <= quota.pubchem:
            return batch
        scores = self._scores(batch)
        keep = ~pubchem
        group_index = batch["group_index"]
        for group in torch.unique(group_index[pubchem]):
            rows = torch.nonzero(pubchem & (group_index == group)).squeeze(1)
            best = rows[torch.argsort(scores[rows], descending=True)[: quota.pubchem]]
            keep[best] = True
        return selected_rows(batch, keep)

    def _measured(
        self, held_out: list[dict], step: int, spec_window: list, rank_window: list, ranking: bool, started: float
    ) -> ForwardMeasurement:
        true_scores, rank_losses, pairwise = [], [], []
        for batch in held_out:
            batch = batch_to(batch, self.device)
            if self.config.wrong_structures is not None:
                batch = self._mined(batch, True)
            scores = self._scores(batch)
            _, rank_loss, rate = group_losses(
                scores.float(),
                batch["group_index"],
                batch["kind"],
                self.config.rank_temperature,
                self.config.rank_margin,
            )
            true_scores.append(scores[batch["kind"] == TRUE_KIND].float().cpu().numpy())
            if rank_loss is not None:
                rank_losses.append(float(rank_loss))
                pairwise.append(float(rate))
        match = float(np.concatenate(true_scores).mean())
        banded = {}
        if self.held_out_bands is not None and isinstance(held_out, HeldOutBatches):
            by_band, counts = _by_band(true_scores, held_out.group_structures, self.held_out_bands)
            banded = {"held_out_match_by_band": by_band, "held_out_structures_by_band": counts}
        if self.over_limit is not None and len(self.over_limit):
            over_scores = [
                self._scores(batch_to(batch, self.device)).float().cpu().numpy() for batch in self.over_limit
            ]
            banded["over_limit_match"] = float(np.concatenate(over_scores).mean())
            if self.held_out_bands is not None:
                by_band, counts = _by_band(over_scores, self.over_limit.group_structures, self.held_out_bands)
                banded |= {"over_limit_match_by_band": by_band, "over_limit_structures_by_band": counts}
        rank_loss = float(np.mean(rank_losses)) if rank_losses else None
        held_out_loss = (
            1.0 - match + (self.config.rank_weight * rank_loss if ranking and rank_loss is not None else 0.0)
        )
        return ForwardMeasurement(
            step=step,
            training_spec_loss=float(np.mean(spec_window)) if spec_window else float("nan"),
            training_rank_loss=float(np.mean(rank_window)) if rank_window else None,
            held_out_match=match,
            held_out_rank_loss=rank_loss,
            held_out_pairwise=float(np.mean(pairwise)) if pairwise else None,
            held_out_loss=held_out_loss,
            seconds=time.perf_counter() - started,
            **banded,
        )


def _by_band(
    scores: Sequence[np.ndarray], structures: Sequence[np.ndarray], bands: Mapping[int, str]
) -> tuple[dict[str, float], dict[str, int]]:
    """The mean of the true rows' scores by band, and each band's count: `scores[i]` are batch i's true rows' scores
    in the order of its structures `structures[i]`."""
    found: dict[str, list[float]] = {}
    for batch_scores, batch_structures in zip(scores, structures, strict=True):
        for score, structure in zip(batch_scores.tolist(), batch_structures.tolist(), strict=True):
            found.setdefault(bands.get(structure, "unknown"), []).append(score)
    return (
        {band: float(np.mean(values)) for band, values in sorted(found.items())},
        {band: len(values) for band, values in sorted(found.items())},
    )


def _main_thread() -> bool:
    return threading.current_thread() is threading.main_thread()


def with_later_defaults(stored: dict[str, Any]) -> dict[str, Any]:
    """A checkpoint's identity with the settings added to the configs since it was written, each at its default: a     field that did not exist then was at its default then, by construction."""
    defaults = {
        "settings": ForwardTrainingConfig().model_dump(mode="json"),
        "network": FragmentGeneratorConfig().model_dump(mode="json"),
    }
    return _filled(stored, defaults)


def _filled(stored: Any, defaults: Any) -> Any:
    if not isinstance(stored, dict) or not isinstance(defaults, dict):
        return stored
    filled = {key: _filled(value, defaults.get(key)) for key, value in stored.items()}
    return {**{key: value for key, value in defaults.items() if key not in stored}, **filled}


def identity_differences(stored: dict[str, Any], current: dict[str, Any], path: str = "") -> list[str]:
    """Where two identities of a training differ, as `settings.steps: 20000 in the checkpoint, 10000 now`."""
    if isinstance(stored, dict) and isinstance(current, dict):
        found = []
        for key in sorted(set(stored) | set(current)):
            found += identity_differences(stored.get(key), current.get(key), f"{path}.{key}" if path else key)
        return found
    return [] if stored == current else [f"{path}: {stored} in the checkpoint, {current} now"]
