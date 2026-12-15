
import copy
import logging
import math
import time
from collections.abc import Callable, Sequence

import numpy as np
import torch
from pydantic import ConfigDict
from torch.nn import functional

from src.common.datamodels import FrozenModel
from src.decoder.datamodels import (
    DecoderMeasurement,
    DecoderTrainingConfig,
    PriorTrainingConfig,
    StructureArrays,
    StructureDecoderConfig,
)
from src.decoder.network import StructureDecoderNetwork
from src.decoder.structure_tokens import (
    BUDGET_ELEMENTS,
    PADDING_TOKEN,
    StructureDescription,
    StructureVocabulary,
)
from src.spectra.datamodels import PeakArrays
from src.spectra.tuning_split import tuning_structures

logger = logging.getLogger(__name__)

# Tuning spectra measured, and how many at a time.
TUNING_SPECTRA = 2000
EVALUATION_BATCH = 500
# The largest norm a step's gradient keeps.
GRADIENT_NORM = 1.0
# The steps after which the time a step takes is logged, with what the whole training will take at that pace.
TIMED_STEPS = (100, 1000)
# A step's structures are sorted by their number of tokens and read in groups of these shares, the shortest first. A
# group is as wide as its longest structure: half the structures have at most 41 tokens and one in a hundred over 96,
# so read together, three quarters of the work would be on padding.
LENGTH_GROUPS = (0.5, 0.4, 0.1)
VALIDATION_ROLE = "validation"


COLLAPSE_FACTOR = 1.5



GIVEN = "given"


def training_autocast_dtype(device: torch.device) -> torch.dtype | None:
    """Autocast dtype for training on `device`: `bfloat16` on Ampere+ (`cc >= 8.0`), `float16` on older Tensor-Core
    CUDA GPUs (e.g. Turing T4 `cc 7.5` lacking hardware bf16 MMA), `None` on CPU."""
    if device.type != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def step_with_scaler(
    network: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    *,
    error_if_nonfinite: bool = False,
) -> torch.Tensor:
    """Clip gradients and advance optimizer/scheduler with optional fp16 GradScaler backoff."""
    if scaler.is_enabled():
        scaler.unscale_(optimizer)
    gradient = torch.nn.utils.clip_grad_norm_(
        network.parameters(),
        GRADIENT_NORM,
        error_if_nonfinite=error_if_nonfinite and not scaler.is_enabled(),
    )
    if scaler.is_enabled():
        prev_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= prev_scale:
            scheduler.step()
    else:
        optimizer.step()
        scheduler.step()
    return gradient


def targets_after_given(targets: torch.Tensor, given: torch.Tensor) -> torch.Tensor:
    places = torch.arange(targets.shape[1], device=targets.device)
    return targets.masked_fill(places[None, :] < given[:, None], PADDING_TOKEN)


class TrainingCollapsedError(RuntimeError):
    """A training's loss rose past `COLLAPSE_FACTOR` times its last measurement, or is not finite."""


def check_not_collapsed(name: str, previous: float | None, current: float | None) -> None:
    """Raise `TrainingCollapsedError` when `current` (a loss a token) is not finite, or more than `COLLAPSE_FACTOR`
    times `previous`. None (not measured) passes."""
    if current is None:
        return
    if not math.isfinite(current):
        raise TrainingCollapsedError(f"the {name} is not finite: {current}")
    if previous is not None and current > COLLAPSE_FACTOR * previous:
        raise TrainingCollapsedError(
            f"the {name} rose from {previous:.4f} to {current:.4f}, over {COLLAPSE_FACTOR} times: a collapse"
        )


class DecoderFineTune(FrozenModel):
    """Warm start and the explicit corpus role of every spectrum the trainer reads."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    parent: StructureDecoderNetwork
    spectrum_roles: np.ndarray
    draws_per_source: dict[str, int]


def readable_structures(
    descriptions: Sequence[StructureDescription | None], max_tokens: int, vocabulary: Sequence[str] = ()
) -> np.ndarray:
    """Whether each structure fits the decoder's sequence length and, when fixed, its vocabulary."""
    known_tokens = set(vocabulary)
    return np.array(
        [
            description is not None
            and len(description.tokens) <= max_tokens
            and (not known_tokens or known_tokens.issuperset(description.tokens))
            for description in descriptions
        ],
        dtype=bool,
    )


def trained_structures(
    structure_codes: np.ndarray,
    structure_rows: np.ndarray,
    readable: np.ndarray,
    structure_only_rows: np.ndarray | None,
    config: DecoderTrainingConfig,
    *,
    set_aside: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The structures a decoder trains on, and the ones it sets aside, as `StructureDecoderTrainer.train` reads     its arguments (`readable` is `readable_structures` of its descriptions):."""
    if set_aside is None:
        set_aside = tuning_structures(structure_codes, config.tuning_share, config.seed)
    is_tuning_code = np.zeros(len(structure_rows), dtype=bool)
    is_tuning_code[set_aside] = True
    spectra_of_code = np.bincount(structure_codes, minlength=len(structure_rows))
    drawable = np.flatnonzero(~is_tuning_code & readable[structure_rows] & (spectra_of_code > 0))
    only_rows = np.zeros(0, dtype=np.int64)
    if structure_only_rows is not None and config.structure_only_share > 0:
        only_rows = np.setdiff1d(structure_only_rows, structure_rows[set_aside])
        only_rows = only_rows[readable[only_rows]]
    return drawable, only_rows, set_aside


class StructureDecoderTrainer:
    """Fits a structure decoder to spectra of known structures, and to structures without spectra."""

    def __init__(
        self, network_config: StructureDecoderConfig, training_config: DecoderTrainingConfig, device: torch.device
    ):
        self.network_config = network_config
        self.training_config = training_config
        self.device = device

    def train(
        self,
        peak_arrays: PeakArrays,
        structure_codes: np.ndarray,
        structure_rows: np.ndarray,
        descriptions: Sequence[StructureDescription | None],
        structure_only_rows: np.ndarray | None = None,
        keep: Callable[[StructureDecoderNetwork, list[DecoderMeasurement]], None] | None = None,
        *,
        fine_tune: DecoderFineTune | None = None,
    ) -> tuple[StructureDecoderNetwork, list[DecoderMeasurement]]:
        """The decoder that did best on the tuning structures (the last one when there are none), and every         measurement taken on the way."""
        config = self.training_config
        torch.manual_seed(config.seed)
        randomness = np.random.default_rng(config.seed)
        max_tokens = self.network_config.max_tokens

        explicit_validation = None
        if fine_tune is not None:
            if fine_tune.parent.config != self.network_config or not self.network_config.vocabulary:
                raise ValueError("fine-tuning requires the parent configuration and vocabulary")
            draws_per_source = fine_tune.draws_per_source
            if (
                config.structure_only_share
                or sum(draws_per_source.values()) != config.batch_size
                or any(count < 1 for count in draws_per_source.values())
            ):
                raise ValueError("the fine-tune source draws must cover the entire batch")
            roles = fine_tune.spectrum_roles
            if roles.shape != structure_codes.shape or set(np.unique(roles)) != {
                VALIDATION_ROLE,
                *fine_tune.draws_per_source,
            }:
                raise ValueError("fine-tune spectrum roles differ from the declared inputs")
            explicit_validation = roles == VALIDATION_ROLE

        readable = readable_structures(descriptions, max_tokens, self.network_config.vocabulary if fine_tune else ())
        drawable, only_rows, set_aside = trained_structures(
            structure_codes,
            structure_rows,
            readable,
            structure_only_rows,
            config,
            set_aside=np.unique(structure_codes[explicit_validation]) if explicit_validation is not None else None,
        )
        is_tuning_code = np.zeros(len(structure_rows), dtype=bool)
        is_tuning_code[set_aside] = True
        tuning_rows = structure_rows[set_aside]
        if not len(drawable):
            raise ValueError("no structure to train on: none has both a spectrum and tokens the decoder reads")

        vocabulary = (
            StructureVocabulary(self.network_config.vocabulary)
            if self.network_config.vocabulary
            else StructureVocabulary.of(
                descriptions[row] for row in np.union1d(structure_rows[drawable], only_rows).tolist()
            )
        )
        network_config = self.network_config.model_copy(update={"vocabulary": vocabulary.tokens})
        tokens = np.zeros((len(descriptions), max_tokens + 2), dtype=np.int16)
        heavy_atoms = np.zeros((len(descriptions), len(BUDGET_ELEMENTS) + 1), dtype=np.int16)
        hydrogens = np.zeros(len(descriptions), dtype=np.int16)
        for row in np.union1d(np.union1d(structure_rows[drawable], only_rows), tuning_rows[readable[tuning_rows]]):
            description = descriptions[row]
            numbers = vocabulary.numbers(description)
            tokens[row, : len(numbers)] = numbers
            heavy_atoms[row], hydrogens[row] = description.heavy_atoms, description.hydrogens

        tuning_mask = is_tuning_code[structure_codes] & readable[structure_rows[structure_codes]]
        if explicit_validation is not None:
            tuning_mask &= explicit_validation
            if not tuning_mask.any():
                raise ValueError("fine-tuning requires readable validation spectra")
        tuning_spectra = np.flatnonzero(tuning_mask)
        if len(tuning_spectra) > TUNING_SPECTRA:
            tuning_spectra = np.sort(randomness.choice(tuning_spectra, size=TUNING_SPECTRA, replace=False))
        only_size = round(config.batch_size * config.structure_only_share) if len(only_rows) else 0
        spectra_size = config.batch_size - only_size
        logger.info(
            "%d structures with spectra and %d without to train on (%d of a step's %d); %d tuning spectra; %d tokens",
            len(drawable),
            len(only_rows),
            only_size,
            config.batch_size,
            len(tuning_spectra),
            len(vocabulary),
        )

        # Every source groups spectra by structure. A draw is uniform over structures first.
        draws = (
            [
                self._spectrum_drawer(structure_codes, np.flatnonzero(roles == source), drawable, count, source)
                for source, count in fine_tune.draws_per_source.items()
            ]
            if fine_tune is not None
            else [self._spectrum_drawer(structure_codes, np.arange(len(structure_codes)), drawable, spectra_size)]
        )
        data = {
            "mzs": torch.as_tensor(peak_arrays.mzs, device=self.device),
            "intensities": torch.as_tensor(peak_arrays.intensities, device=self.device),
            "precursor_mzs": torch.as_tensor(peak_arrays.precursor_mzs, device=self.device),
            "adduct_codes": torch.as_tensor(peak_arrays.adduct_codes, device=self.device),
            "tokens": torch.as_tensor(tokens, device=self.device),
            "heavy_atoms": torch.as_tensor(heavy_atoms, device=self.device),
            "hydrogens": torch.as_tensor(hydrogens, device=self.device),
        }
        rows_t = torch.as_tensor(structure_rows, device=self.device)
        codes_t = torch.as_tensor(structure_codes, device=self.device)
        only_rows_t = torch.as_tensor(only_rows, device=self.device)
        tuning_spectra_t = torch.as_tensor(tuning_spectra, device=self.device)

        network = (fine_tune.parent if fine_tune is not None else StructureDecoderNetwork(network_config)).to(
            self.device
        )
        optimizer = torch.optim.AdamW(network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self._learning_rate_factor)
        amp_dtype = training_autocast_dtype(self.device)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
        generator = torch.Generator(device=self.device).manual_seed(config.seed)

        measurements: list[DecoderMeasurement] = []
        best_state, best_loss, running_loss, running_steps = None, math.inf, 0.0, 0
        if fine_tune is not None:
            with_peaks, formula_alone = self._measure(network, data, tuning_spectra_t, rows_t[codes_t])
            if with_peaks is None or not math.isfinite(with_peaks) or not math.isfinite(formula_alone):
                raise ValueError("the parent checkpoint has a non-finite validation loss")
            measurements.append(
                DecoderMeasurement(
                    step=0, training_loss=0.0, tuning_loss=with_peaks, tuning_loss_formula_alone=formula_alone
                )
            )
            logger.info("step 0: tuning loss a token %.4f with the peaks, %.4f without", with_peaks, formula_alone)
        started = time.perf_counter()
        for step in range(1, config.steps + 1):
            network.train()
            sampled = [draw(generator) for draw in draws]
            spectra = sampled[0] if len(sampled) == 1 else torch.cat(sampled)
            rows = rows_t[codes_t[spectra]]
            hidden = torch.rand(spectra_size, device=self.device, generator=generator) < config.hidden_share
            if only_size:
                only = torch.randint(len(only_rows), (only_size,), device=self.device, generator=generator)
                rows = torch.cat([rows, only_rows_t[only]])
                # Any spectrum will do for a structure without one: its peaks are switched off.
                spectra = torch.cat([spectra, spectra.new_zeros(only_size)])
                hidden = torch.cat([hidden, hidden.new_ones(only_size)])
            optimizer.zero_grad(set_to_none=True)
            token_count = self._token_count(data, rows)
            step_loss = 0.0
            for group in self._length_groups(data, rows):
                loss = self._loss_sum(
                    network, data, spectra[group], rows[group], hidden[group], config.peak_dropout, generator
                )
                scaler.scale(loss / token_count).backward()
                step_loss += float(loss.detach())
            step_with_scaler(network, optimizer, scheduler, scaler, error_if_nonfinite=fine_tune is not None)
            running_loss += step_loss / token_count
            running_steps += 1
            if step in TIMED_STEPS:
                seconds = (time.perf_counter() - started) / step
                logger.info(
                    "step %d: %.0f ms a step, so %d steps take about %.0f minutes; training loss %.3f",
                    step,
                    seconds * 1000,
                    config.steps,
                    seconds * config.steps / 60,
                    running_loss / running_steps,
                )

            if step % config.evaluate_every == 0 or step == config.steps:
                with_peaks, formula_alone = self._measure(network, data, tuning_spectra_t, rows_t[codes_t])
                if fine_tune is not None and (
                    with_peaks is None or not math.isfinite(with_peaks) or not math.isfinite(formula_alone)
                ):
                    raise ValueError(f"non-finite fine-tune validation loss at step {step}")
                measurement = DecoderMeasurement(
                    step=step,
                    training_loss=running_loss / running_steps,
                    tuning_loss=with_peaks,
                    tuning_loss_formula_alone=formula_alone,
                )
                measurements.append(measurement)
                if with_peaks is None:
                    logger.info("step %d: training loss %.4f; no tuning structures", step, measurement.training_loss)
                else:
                    logger.info(
                        "step %d: training loss %.4f; tuning loss a token %.4f with the peaks, %.4f without",
                        step,
                        measurement.training_loss,
                        with_peaks,
                        formula_alone,
                    )
                running_loss, running_steps = 0.0, 0
                previous = measurements[-2] if len(measurements) > 1 and measurements[-2].step > 0 else None
                check_not_collapsed(
                    "training loss", previous.training_loss if previous else None, measurement.training_loss
                )
                check_not_collapsed("tuning loss", previous.tuning_loss if previous else None, measurement.tuning_loss)
                if not len(tuning_spectra):
                    # Nothing to choose by: the last weights are kept, and saved as they come.
                    if keep is not None:
                        keep(network, measurements)
                elif with_peaks < best_loss:
                    best_loss = with_peaks
                    best_state = copy.deepcopy(network.state_dict())
                    if keep is not None:
                        keep(network, measurements)
        if best_state is not None:
            network.load_state_dict(best_state)
        return network.eval(), measurements

    def _spectrum_drawer(
        self,
        codes: np.ndarray,
        spectra: np.ndarray,
        drawable: np.ndarray,
        count: int,
        source: str = "training",
    ) -> Callable[[torch.Generator], torch.Tensor]:
        counts = np.bincount(codes[spectra], minlength=int(drawable[-1]) + 1)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        eligible = drawable[counts[drawable] > 0]
        if not len(eligible):
            raise ValueError(f"no readable structures or draws for source {source!r}")
        by_structure = spectra[np.argsort(codes[spectra], kind="stable")]
        eligible_t, counts_t, starts_t, grouped_t = (
            torch.as_tensor(array, device=self.device) for array in (eligible, counts, starts, by_structure)
        )

        def draw(generator: torch.Generator) -> torch.Tensor:
            drawn = eligible_t[torch.randint(len(eligible), (count,), device=self.device, generator=generator)]
            offsets = (torch.rand(count, device=self.device, generator=generator) * counts_t[drawn]).long()
            return grouped_t[starts_t[drawn] + offsets]

        return draw

    @staticmethod
    def _token_count(data: dict[str, torch.Tensor], rows: torch.Tensor) -> int:
        count = int((data["tokens"][rows] != PADDING_TOKEN).sum()) - len(rows)
        return count - (int(data[GIVEN][rows].sum()) if GIVEN in data else 0)

    @staticmethod
    def _length_groups(data: dict[str, torch.Tensor], rows: torch.Tensor) -> list[torch.Tensor]:
        """The places of `rows` in groups of structures of similar length, the shortest first (`LENGTH_GROUPS`)."""
        order = (data["tokens"][rows] != PADDING_TOKEN).sum(dim=1).argsort()
        sizes = [round(len(rows) * share) for share in LENGTH_GROUPS[:-1]]
        sizes.append(len(rows) - sum(sizes))
        return [group for group in order.split(sizes) if len(group)]

    def _loss_sum(
        self,
        network: StructureDecoderNetwork,
        data: dict[str, torch.Tensor],
        spectra: torch.Tensor,
        rows: torch.Tensor,
        hidden: torch.Tensor,
        peak_dropout: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Minus the log-probability of the true next token, summed over the tokens of the structures at `rows`,
        each read beside the spectrum at the same place of `spectra`, its peaks switched off where `hidden`."""
        sequences = data["tokens"][rows].long()
        sequences = sequences[:, : int((sequences != PADDING_TOKEN).sum(dim=1).max())]
        inputs, targets = sequences[:, :-1], sequences[:, 1:]
        intensities = data["intensities"][spectra]
        if peak_dropout > 0:
            kept = torch.rand(intensities.shape, device=self.device, generator=generator) >= peak_dropout
            intensities = intensities * kept
        amp_dtype = training_autocast_dtype(self.device)
        with torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            memory, memory_padding = network.read(
                data["mzs"][spectra], intensities, data["precursor_mzs"][spectra], data["adduct_codes"][spectra], hidden
            )
            scores = network.write(inputs, data["heavy_atoms"][rows], data["hydrogens"][rows], memory, memory_padding)
        return functional.cross_entropy(
            scores.float().reshape(-1, scores.shape[-1]),
            targets.reshape(-1),
            ignore_index=PADDING_TOKEN,
            reduction="sum",
        )

    def _measure(
        self,
        network: StructureDecoderNetwork,
        data: dict[str, torch.Tensor],
        tuning_spectra: torch.Tensor,
        row_of_spectrum: torch.Tensor,
    ) -> tuple[float | None, float | None]:
        """The loss a token on the tuning spectra: with the peaks, and with the peaks switched off. None and None
        without tuning spectra."""
        if not len(tuning_spectra):
            return None, None
        network.eval()
        rows = row_of_spectrum[tuning_spectra]
        token_count = self._token_count(data, rows)
        # Sorted by length, so that a batch is no wider than it has to be.
        by_length = (data["tokens"][rows] != PADDING_TOKEN).sum(dim=1).argsort()
        losses = []
        with torch.no_grad():
            for hide in (False, True):
                total = sum(
                    float(
                        self._loss_sum(
                            network,
                            data,
                            tuning_spectra[batch],
                            rows[batch],
                            torch.full((len(batch),), hide, device=self.device),
                        )
                    )
                    for batch in by_length.split(EVALUATION_BATCH)
                )
                losses.append(total / token_count)
        return losses[0], losses[1]

    def _learning_rate_factor(self, step: int) -> float:
        """A linear rise over the warm-up, then half a cosine down to 0."""
        warmup_steps = max(1, min(self.training_config.warmup_steps, self.training_config.steps // 2))
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, self.training_config.steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


class StructurePriorTrainer:

    def __init__(self, network_config: StructureDecoderConfig, config: PriorTrainingConfig, device: torch.device):
        if not network_config.vocabulary:
            raise ValueError("a prior is trained with the corpus' vocabulary")
        self.network_config = network_config
        self.config = config
        self.device = device

    def draws(self, members: list[torch.Tensor], generator: torch.Generator) -> torch.Tensor:
        """The rows of one step: in each group (`members[code]`, its rows) its share of the step, drawn evenly within
        it; the last group takes what rounding leaves. A group without a structure gives its share to none."""
        sizes = [round(self.config.batch_size * share) for share in self.config.group_shares[:-1]]
        sizes.append(self.config.batch_size - sum(sizes))
        drawn = []
        for code, size in enumerate(sizes):
            of_group = members[code]
            if size and len(of_group):
                drawn.append(of_group[torch.randint(len(of_group), (size,), generator=generator)])
        return torch.cat(drawn)

    def train(
        self,
        corpus: StructureArrays,
        tuning: StructureArrays,
        keep: Callable[[StructureDecoderNetwork, list[DecoderMeasurement]], None] | None = None,
        *,
        keep_last: bool = False,
        initial_state: dict[str, torch.Tensor] | None = None,
    ) -> tuple[StructureDecoderNetwork, list[DecoderMeasurement]]:
        """The prior with the lowest loss a token on the `tuning` structures (from the formula alone, the prior's         own measure), and every measurement taken on the way."""
        config = self.config
        # Without tuning structures there is nothing to choose by.
        keep_last = keep_last or not len(tuning.tokens)
        if len(config.group_shares) > 0 and abs(sum(config.group_shares) - 1.0) > 1e-6:
            raise ValueError("the groups' shares of a step add up to 1")
        torch.manual_seed(config.seed)
        generator = torch.Generator().manual_seed(config.seed)
        groups = torch.as_tensor(corpus.groups.astype(np.int64))
        members = [torch.nonzero(groups == code).flatten() for code in range(len(config.group_shares))]
        tokens = torch.as_tensor(corpus.tokens)
        heavy_atoms = torch.as_tensor(corpus.heavy_atoms)
        hydrogens = torch.as_tensor(corpus.hydrogens)
        tuning_data = {
            "tokens": torch.as_tensor(tuning.tokens, device=self.device),
            "heavy_atoms": torch.as_tensor(tuning.heavy_atoms, device=self.device),
            "hydrogens": torch.as_tensor(tuning.hydrogens, device=self.device),
        }
        network = StructureDecoderNetwork(self.network_config)
        if initial_state is not None:
            network.load_state_dict(initial_state)
        network = network.to(self.device)
        bypassed = network.bypass_cross_attention()
        logger.info("The cross-attention bypassed: %d parameters not trained", len(bypassed))
        optimizer = torch.optim.AdamW(
            [parameter for parameter in network.parameters() if parameter.requires_grad],
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, config.adam_beta2),
        )
        schedule = DecoderTrainingConfig(steps=config.steps, warmup_steps=config.warmup_steps)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, StructureDecoderTrainer(self.network_config, schedule, self.device)._learning_rate_factor
        )
        amp_dtype = training_autocast_dtype(self.device)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
        logger.info(
            "Phase A: %d structures, groups %s, shares %s; %d tuning structures; %d tokens",
            len(tokens),
            [len(of_group) for of_group in members],
            config.group_shares,
            len(tuning.tokens),
            len(self.network_config.vocabulary),
        )
        measurements: list[DecoderMeasurement] = []
        best_state, best_loss, running_loss, running_steps = None, math.inf, 0.0, 0
        # The window's largest gradient norm (before clipping) and largest step loss: where a collapse starts.
        largest_gradient, largest_step_loss = 0.0, 0.0
        started = time.perf_counter()
        for step in range(1, config.steps + 1):
            network.train()
            rows = self.draws(members, generator)
            batch = {
                "tokens": tokens[rows].to(self.device, non_blocking=True),
                "heavy_atoms": heavy_atoms[rows].to(self.device, non_blocking=True),
                "hydrogens": hydrogens[rows].to(self.device, non_blocking=True),
            }
            places = torch.arange(len(rows), device=self.device)
            optimizer.zero_grad(set_to_none=True)
            token_count = StructureDecoderTrainer._token_count(batch, places)
            step_loss = 0.0
            for group in StructureDecoderTrainer._length_groups(batch, places):
                loss = self._loss_sum(network, batch, group, autocast_dtype=amp_dtype)
                scaler.scale(loss / token_count).backward()
                step_loss += float(loss.detach())
            gradient = float(step_with_scaler(network, optimizer, scheduler, scaler))
            running_loss += step_loss / token_count
            running_steps += 1
            if math.isfinite(gradient):
                largest_gradient = max(largest_gradient, gradient)
            largest_step_loss = max(largest_step_loss, step_loss / token_count)
            if step in TIMED_STEPS:
                seconds = (time.perf_counter() - started) / step
                logger.info(
                    "step %d: %.0f ms a step, so %d steps take about %.0f minutes; training loss %.3f",
                    step,
                    seconds * 1000,
                    config.steps,
                    seconds * config.steps / 60,
                    running_loss / running_steps,
                )
            if step % config.evaluate_every == 0 or step == config.steps:
                logger.info(
                    "step %d: largest gradient norm %.3g, largest step loss %.4f, learning rate %.3g, memory "
                    "token's norm %.3g",
                    step,
                    largest_gradient,
                    largest_step_loss,
                    scheduler.get_last_lr()[0],
                    float(network.no_spectrum.norm()),
                )
                largest_gradient, largest_step_loss = 0.0, 0.0
                tuning_loss = self.measure(network, tuning_data)
                measurement = DecoderMeasurement(
                    step=step,
                    training_loss=running_loss / running_steps,
                    tuning_loss=tuning_loss,
                    tuning_loss_formula_alone=tuning_loss,
                )
                measurements.append(measurement)
                logger.info(
                    "step %d: training loss %.4f; tuning loss a token %s from the formula alone",
                    step,
                    measurement.training_loss,
                    "not measured" if tuning_loss is None else f"{tuning_loss:.4f}",
                )
                running_loss, running_steps = 0.0, 0
                previous = measurements[-2] if len(measurements) > 1 else None
                check_not_collapsed(
                    "training loss", previous.training_loss if previous else None, measurement.training_loss
                )
                check_not_collapsed("tuning loss", previous.tuning_loss if previous else None, measurement.tuning_loss)
                if keep_last:
                    if keep is not None:
                        keep(network, measurements)
                elif tuning_loss < best_loss:
                    best_loss = tuning_loss
                    best_state = copy.deepcopy(network.state_dict())
                    if keep is not None:
                        keep(network, measurements)
        if best_state is not None:
            network.load_state_dict(best_state)
        return network.eval(), measurements

    def _loss_sum(
        self,
        network: StructureDecoderNetwork,
        batch: dict[str, torch.Tensor],
        places: torch.Tensor,
        label_smoothing: float | None = None,
        autocast_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        sequences = batch["tokens"][places].long()
        sequences = sequences[:, : int((sequences != PADDING_TOKEN).sum(dim=1).max())]
        inputs, targets = sequences[:, :-1], sequences[:, 1:]
        if GIVEN in batch:
            targets = targets_after_given(targets, batch[GIVEN][places])
        amp_dtype = training_autocast_dtype(self.device) if autocast_dtype is None else autocast_dtype
        with torch.autocast(self.device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            memory, memory_padding = network.prior_memory(len(places))
            scores = network.write(
                inputs, batch["heavy_atoms"][places], batch["hydrogens"][places], memory, memory_padding
            )
        smoothing = {"label_smoothing": label_smoothing} if label_smoothing else {}
        return functional.cross_entropy(
            scores.float().reshape(-1, scores.shape[-1]),
            targets.reshape(-1),
            ignore_index=PADDING_TOKEN,
            reduction="sum",
            **smoothing,
        )

    def measure(self, network: StructureDecoderNetwork, tuning_data: dict[str, torch.Tensor]) -> float | None:
        """The loss a token of the tuning structures from the formula alone; None without tuning structures."""
        network.eval()
        count = len(tuning_data["tokens"])
        if not count:
            return None
        places = torch.arange(count, device=self.device)
        token_count = StructureDecoderTrainer._token_count(tuning_data, places)
        by_length = (tuning_data["tokens"] != PADDING_TOKEN).sum(dim=1).argsort()
        with torch.no_grad():
            total = sum(
                float(self._loss_sum(network, tuning_data, batch)) for batch in by_length.split(EVALUATION_BATCH)
            )
        return total / token_count
