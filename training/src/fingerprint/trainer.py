
import copy
import logging
import math
import time
from collections.abc import Callable, Collection

import numpy as np
import torch
from torch.nn import functional

from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.fingerprint.datamodels import (
    FingerprintNetworkConfig,
    FingerprintTrainingConfig,
    InitialWeights,
    StructureIdentities,
    TrainingMeasurement,
    TrainingPeakNames,
)
from src.fingerprint.factory import AnyFingerprintNetwork, fingerprint_network
from src.fingerprint.near_isomers import NearIsomerRivals, kept_at_most
from src.fingerprint.network import PeakNameTensors
from src.fingerprint.separation import SameFormulaRivals, separation_loss
from src.fingerprint.synthetic_pairs import SyntheticExamples, SyntheticPairs, joined_inputs
from src.fingerprint.telling_weights import FormulaShareRows, weighted_mean
from src.spectra.datamodels import PeakArrays
from src.spectra.tuning_split import tuning_structures

logger = logging.getLogger(__name__)

# Tuning spectra measured at a time, and at most this many are measured.
EVALUATION_BATCH = 4096
EVALUATION_SPECTRA = 40_000
# A run in chunks writes a checkpoint this often, besides the one that ends a chunk.
CHECKPOINT_EVERY = 2_000
# Once a chunk's minutes are over, whether another job waits for the card is asked this often (in steps).
WAITERS_EVERY = 50
# The separation head's weights are named by this prefix (`FingerprintHeads`): the one part `initial_weights` may lack.
SEPARATION_HEAD = "separation_output"
# The figure the kept weights are chosen by, as a checkpoint records it: a checkpoint written before review B4 holds
# none, and its run goes on keeping by the Tanimoto.
KEPT_BY_TANIMOTO = "tanimoto"
KEPT_BY_RIVAL_RATE = "rival_rate"


def drawn_tuning_structures(
    structure_codes: np.ndarray, config: FingerprintTrainingConfig, supplement_from: int | None = None
) -> np.ndarray:
    """`config`'s tuning structures among `structure_codes`."""
    drawn = structure_codes if supplement_from is None else structure_codes[structure_codes < supplement_from]
    return tuning_structures(drawn, config.tuning_share, config.tuning_seed)


def spectra_of_roles(
    structure_codes: np.ndarray,
    config: FingerprintTrainingConfig,
    left_out_structures: np.ndarray | None = None,
    supplement_from: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The spectra a network trains on, the tuning spectra, and which spectra are left out (a mask): the tuning
    structures are `config`'s share of every code drawn by its tuning seed, whatever is left out, a supplement's codes
    (`supplement_from` and above) never among them; a left-out structure is neither trained on nor measured.

    Example: codes (0, 0, 1, 2), structure 1 set aside for tuning, structure 2 left out: spectra 0 and 1 train, 2 is a
    tuning spectrum, 3 is left out."""
    set_aside = drawn_tuning_structures(structure_codes, config, supplement_from)
    is_tuning = np.isin(structure_codes, set_aside)
    left_out = np.zeros(len(structure_codes), dtype=bool)
    if left_out_structures is not None:
        left_out = np.isin(structure_codes, np.asarray(left_out_structures)) & ~is_tuning
    return np.flatnonzero(~is_tuning & ~left_out), np.flatnonzero(is_tuning), left_out


def structures_of_roles(
    spectrum_keys: np.ndarray, config: FingerprintTrainingConfig, left_out_keys: Collection[str] = ()
) -> tuple[set[str], set[str]]:
    """The structure keys a network of `config` trained on, and its tuning structures' keys, from the key of each of
    its training spectra in the order `train` was given them (`fingerprint train`'s `_training_spectra`: the file's
    rows of P2's library, of the network's adducts). The codes are drawn as `train` draws them: one a distinct key,
    in sorted order. `left_out_keys`: a fold network's fold (`spectra_of_roles`).

    Example: keys (B, A, A, C), A set aside for tuning: B and C are trained on, A is a tuning structure."""
    structure_keys, structure_codes = np.unique(np.asarray(spectrum_keys), return_inverse=True)
    left_out = np.flatnonzero(np.isin(structure_keys, list(left_out_keys))) if left_out_keys else None
    codes = structure_codes.reshape(-1)
    training, tuning, _ = spectra_of_roles(codes, config, left_out)
    return set(structure_keys[codes[training]].tolist()), set(structure_keys[codes[tuning]].tolist())


def tuning_tautomers(
    structure_codes: np.ndarray,
    config: FingerprintTrainingConfig,
    structure_identities: StructureIdentities,
    supplement_from: int | None = None,
) -> np.ndarray:
    set_aside = set(drawn_tuning_structures(structure_codes, config, supplement_from).tolist())
    keys = structure_identities.connectivity_keys
    tuning_keys = {keys[code] for code in set_aside if keys[code] is not None}
    return np.array(
        [code for code, key in enumerate(keys) if key in tuning_keys and code not in set_aside], dtype=np.int64
    )


def learning_rate_factor(step: int, config: FingerprintTrainingConfig) -> float:
    """A linear rise over the warm-up, then half a cosine down to 0."""
    warmup_steps = max(1, round(config.steps * config.warmup_share))
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, config.steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def separation_text(measurement: TrainingMeasurement) -> str:
    """What a measurement says of the separation head and of the synthetic examples, for a log line; empty for a
    network without either."""
    if measurement.training_synthetic_loss is not None:
        return f", synthetic examples' loss {measurement.training_synthetic_loss:.4f}"
    if measurement.training_separation_loss is None:
        return ""
    text = f", separation loss {measurement.training_separation_loss:.4f}"
    if measurement.tuning_rival_rate is None:
        return text + ", no tuning spectrum with a training isomer"
    return (
        text + f", tuning rival rate {measurement.tuning_rival_rate:.4f} by the separation score, "
        f"{measurement.tuning_rival_rate_bits:.4f} by the bits head (first among its rivals "
        f"{measurement.tuning_rival_first:.4f}; {measurement.tuning_rival_spectra} tuning spectra with a training "
        "isomer)"
    )


def measured_text(value: float | None) -> str:
    """A tuning reading for a log line; "not measured" for a network with nothing set aside (review C3)."""
    return "not measured" if value is None else f"{value:.4f}"


def kept_figure(measurement: TrainingMeasurement, kept_by: str) -> float | None:
    """The figure a measurement's weights are compared by: the tuning rival rate by the separation score for a run
    kept by it (a network with the separation head, review B4) when the measurement has one, else the tuning
    Tanimoto."""
    if kept_by == KEPT_BY_RIVAL_RATE and measurement.tuning_rival_rate is not None:
        return measurement.tuning_rival_rate
    return measurement.tuning_tanimoto


def kept_measurement(measurements: list[TrainingMeasurement], kept_by: str) -> TrainingMeasurement:
    """The measurement whose weights a run kept: the first with the best `kept_figure`, as `train` keeps them.

    Example: a separation run measured at steps 1,000 (Tanimoto 0.284, rival rate 0.878) and 10,000 (0.287, 0.899)
    keeps step 10,000; at steps 1,000 (0.284, 0.890) and 10,000 (0.287, 0.880) it keeps step 1,000, where a run kept
    by the Tanimoto keeps step 10,000. With nothing measured (no tuning spectrum) the last weights are kept."""
    if kept_figure(measurements[0], kept_by) is None:
        return measurements[-1]
    best = measurements[0]
    for measurement in measurements[1:]:
        if kept_figure(measurement, kept_by) > kept_figure(best, kept_by):
            best = measurement
    return best


def _rival_rates(scores: torch.Tensor) -> torch.Tensor:
    """For each row of `scores` (column 0 the true structure's, the others its rivals'), the share of the rivals
    scored below the true structure, a tie a half."""
    true, others = scores[:, :1], scores[:, 1:]
    return ((true > others).float() + 0.5 * (true == others).float()).mean(dim=1)


def _with_defaults(identity: dict) -> dict:
    """A checkpoint's identity with the settings added since it was written at their defaults (a network or training
    setting that did not exist then had its default's effect)."""
    found = dict(identity)
    found["network"] = FingerprintNetworkConfig.model_validate(identity["network"]).model_dump(mode="json")
    found["training"] = FingerprintTrainingConfig.model_validate(identity["training"]).model_dump(mode="json")
    return found


class FingerprintTrainer:
    """Fits a fingerprint network to spectra of known structures."""

    def __init__(
        self,
        network_config: FingerprintNetworkConfig,
        training_config: FingerprintTrainingConfig,
        device: torch.device,
        checkpoint_repository: TrainingCheckpointRepository | None = None,
    ):
        """`checkpoint_repository`: where a run in chunks keeps its checkpoints; without it a run is never stopped
        and writes none."""
        self.network_config = network_config
        self.training_config = training_config
        self.device = device
        self.checkpoint_repository = checkpoint_repository
        # Whether the last `train` ended its chunk before the last step (its network is then the current one, not the
        # best), and the last step it took.
        self.stopped = False
        self.last_step = 0

        self.running_mean: AnyFingerprintNetwork | None = None
        self.running_mean_measurements: list[TrainingMeasurement] = []

    def train(
        self,
        peak_arrays: PeakArrays,
        structure_codes: np.ndarray,
        fingerprints: np.ndarray,
        left_out_structures: np.ndarray | None = None,
        structure_formulas: np.ndarray | None = None,
        peak_names: TrainingPeakNames | None = None,
        resume: bool = False,
        stop_after_minutes: float | None = None,
        others_waiting: Callable[[], bool] | None = None,
        structure_identities: StructureIdentities | None = None,
        initial_weights: InitialWeights | None = None,
        near_isomers: NearIsomerRivals | None = None,
        supplement_from: int | None = None,
        synthetic_pairs: SyntheticPairs | None = None,
        left_out_spectra: np.ndarray | None = None,
        keep_step: int | None = None,
        formula_shares: FormulaShareRows | None = None,
    ) -> tuple[AnyFingerprintNetwork, list[TrainingMeasurement]]:
        """The network that did best on the tuning structures, and every measurement taken on the way."""
        config = self.training_config
        if keep_step is not None and not 1 <= keep_step <= config.steps:
            raise ValueError(f"the kept step is one of the training's {config.steps} steps, not {keep_step}")
        last_step = config.steps if keep_step is None else keep_step
        self.stopped, self.last_step = False, 0
        self.running_mean, self.running_mean_measurements = None, []
        if (resume or stop_after_minutes is not None) and self.checkpoint_repository is None:
            raise ValueError("a run in chunks keeps checkpoints: give the trainer a checkpoint repository")
        identity = {
            "network": self.network_config.model_dump(mode="json"),
            "training": config.model_dump(mode="json"),
            "spectra": len(structure_codes),
            "structures": len(fingerprints),
        }
        if left_out_spectra is not None:
            identity["left_out_spectra"] = int(np.asarray(left_out_spectra).sum())
        if keep_step is not None:
            identity["keep_step"] = keep_step
        if supplement_from is not None:
            identity["supplement_from"] = supplement_from
        if initial_weights is not None:
            identity["initialized_from"] = {"name": initial_weights.name, "weights_hash": initial_weights.weights_hash}
        if config.near_rivals:
            if near_isomers is None or not self.network_config.separation_head:
                raise ValueError("near rivals are drawn for the separation head, from a near table: give near_isomers")
            identity["near_isomer_table"] = {"name": config.near_isomer_table, "sha256": near_isomers.content_hash}
        synthetic_count = round(config.synthetic_share * config.batch_size)
        if synthetic_count:
            plain = not (self.network_config.separation_head or self.network_config.formula_input)
            if synthetic_pairs is None or not plain or self.network_config.collision_energy:
                raise ValueError(
                    "synthetic pairs are drawn from a table given (synthetic_pairs), for a network of the bits head "
                    "alone that reads no formula and no collision energy"
                )
            identity["synthetic_pairs"] = {"name": config.synthetic_pairs, "sha256": synthetic_pairs.content_hash}
        elif self.network_config.synthetic_marker:
            raise ValueError("the synthetic marker is trained with synthetic pairs: give a synthetic share")
        measured_count = config.batch_size - synthetic_count
        tells = config.telling_weight > 0
        if tells:
            if formula_shares is None or len(formula_shares) != len(fingerprints):
                raise ValueError("a loss on the telling bits is weighted by each structure's formula bit shares")
            logger.info(
                "telling bits (%s, weight %g): %d of %d structures have their formula's shares, %d formulas in %.0f MB",
                config.formula_bit_shares,
                config.telling_weight,
                formula_shares.structures_with_shares,
                len(fingerprints),
                formula_shares.formulas,
                formula_shares.matrix_bytes / 1e6,
            )
        if config.leave_out_tuning_tautomers:
            if structure_identities is None:
                raise ValueError("the tuning structures' tautomers are found by each structure's connectivity key")
            twins = tuning_tautomers(structure_codes, config, structure_identities, supplement_from)
            logger.info("%d structures share a connectivity key with a tuning structure: left out", len(twins))
            known = np.asarray([] if left_out_structures is None else left_out_structures, dtype=np.int64)
            left_out_structures = np.union1d(known, twins)
        separates = self.network_config.separation_head
        if separates and (structure_identities is None or len(structure_identities.formulas) != len(fingerprints)):
            raise ValueError("a network with the separation head is trained with each structure's formula and key")
        reads_formula = self.network_config.formula_input
        if reads_formula and structure_formulas is None:
            raise ValueError("a network with a formula input is trained with each structure's formula")
        if self.network_config.peak_names and (peak_names is None or len(peak_names.named) != len(structure_codes)):
            raise ValueError("a network that names its peaks is trained with the names of each of its spectra")
        if self.network_config.collision_energy and peak_arrays.conditions is None:
            raise ValueError("a network that reads the collision energy is trained with each spectrum's conditions")
        torch.manual_seed(config.seed)
        randomness = np.random.default_rng(config.tuning_seed)

        structures = np.unique(structure_codes)
        training_spectra, tuning_spectra, left_out = spectra_of_roles(
            structure_codes, config, left_out_structures, supplement_from
        )
        if left_out_spectra is not None:
            off = np.asarray(left_out_spectra, dtype=bool)
            logger.info("%d training spectra left out by the caller's mask", int(off[training_spectra].sum()))
            training_spectra = training_spectra[~off[training_spectra]]
        tuning_structure_codes = np.unique(structure_codes[tuning_spectra])
        tuning_count = len(tuning_structure_codes)
        if len(tuning_spectra) > EVALUATION_SPECTRA:
            tuning_spectra = randomness.choice(tuning_spectra, size=EVALUATION_SPECTRA, replace=False)
        left_out_count = len(np.unique(structure_codes[left_out]))
        logger.info(
            "%d training spectra of %d structures; %d tuning structures; %d structures left out",
            len(training_spectra),
            len(structures) - tuning_count - left_out_count,
            tuning_count,
            left_out_count,
        )

        # The training spectra grouped by structure, to draw a structure and then one of its spectra.
        by_structure = training_spectra[np.argsort(structure_codes[training_spectra], kind="stable")]
        _, starts, counts = np.unique(structure_codes[by_structure], return_index=True, return_counts=True)
        data = self._on_device(
            peak_arrays,
            structure_codes,
            fingerprints,
            structure_formulas if reads_formula else None,
            peak_names if self.network_config.peak_names else None,
        )
        by_structure_t = torch.as_tensor(by_structure, device=self.device)
        starts_t = torch.as_tensor(starts, device=self.device)
        counts_t = torch.as_tensor(counts, device=self.device)
        tuning_t = torch.as_tensor(tuning_spectra, device=self.device)
        synthetic = None
        if synthetic_count:
            synthetic = SyntheticExamples(synthetic_pairs, self.network_config, self.device)
            logger.info(
                "synthetic pairs %s: %d structures, %d of the %d examples of a step",
                config.synthetic_pairs,
                len(synthetic_pairs),
                synthetic_count,
                config.batch_size,
            )
        rivals = None
        if separates:
            rivals = SameFormulaRivals(
                structure_identities.formulas,
                structure_identities.connectivity_keys,
                structure_codes[training_spectra],
                self.device,
            )
            logger.info(
                "training isomers: %d of %d training structures and %d of %d tuning structures have a training "
                "structure of their formula with another connectivity key",
                rivals.structures_with_rivals(structure_codes[training_spectra]),
                len(starts),
                rivals.structures_with_rivals(tuning_structure_codes),
                tuning_count,
            )
            if config.near_rivals:
                logger.info(
                    "near isomers: %d of %d training structures have at least two (%s); %d of %d rivals a spectrum "
                    "drawn from them",
                    near_isomers.structures_with_near(structure_codes[training_spectra]),
                    len(starts),
                    config.near_isomer_table,
                    config.near_rivals,
                    config.separation_rivals,
                )

        network = fingerprint_network(self.network_config).to(self.device)
        if initial_weights is not None:
            self._initialize(network, initial_weights)
        running_mean = None
        if config.ema_decay is not None:
            running_mean = copy.deepcopy(network)
            running_mean.requires_grad_(False)
        optimizer = torch.optim.AdamW(network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self._learning_rate_factor)
        generator = torch.Generator(device=self.device).manual_seed(config.seed)

        measurements: list[TrainingMeasurement] = []
        # `best_tanimoto` holds the best figure of `kept_by` (its checkpoint key is kept for the runs in flight).
        best_state, best_tanimoto, running_loss, running_steps = None, -1.0, 0.0, 0
        running_separation, running_synthetic = 0.0, 0.0
        kept_by = KEPT_BY_RIVAL_RATE if separates else KEPT_BY_TANIMOTO
        first_step = 1
        if resume:
            checkpoint = self._resumed(identity, network, optimizer, scheduler, generator)
            measurements = [TrainingMeasurement.model_validate(found) for found in checkpoint["measurements"]]
            best_state, best_tanimoto = checkpoint["best_state"], checkpoint["best_tanimoto"]
            if checkpoint.get("kept_by", KEPT_BY_TANIMOTO) != kept_by:
                kept_by = checkpoint.get("kept_by", KEPT_BY_TANIMOTO)
                logger.info(
                    "the checkpoint was written before review B4: its weights are still kept by the %s", kept_by
                )
            running_loss, running_steps = checkpoint["running_loss"], checkpoint["running_steps"]
            running_separation = checkpoint.get("running_separation", 0.0)
            running_synthetic = checkpoint.get("running_synthetic", 0.0)
            if running_mean is not None:
                running_mean.load_state_dict(checkpoint["running_mean_state"])
                self.running_mean_measurements = [
                    TrainingMeasurement.model_validate(found) for found in checkpoint["running_mean_measurements"]
                ]
            first_step = checkpoint["step"] + 1
            logger.info("resumed at step %d of %d", first_step, config.steps)
        elif self.checkpoint_repository is not None and self.checkpoint_repository.exists():
            raise ValueError(
                f"{self.checkpoint_repository.directory} already holds a checkpoint: resume it or train under another "
                "name"
            )
        chunk_started = time.perf_counter()

        def save_checkpoint(step: int) -> None:
            self.last_step = step
            self.checkpoint_repository.save(
                {
                    "identity": identity,
                    "step": step,
                    "network_state": {key: value.detach().cpu().clone() for key, value in network.state_dict().items()},
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "generator": generator.get_state(),
                    "measurements": [measurement.model_dump(mode="json") for measurement in measurements],
                    "best_state": None
                    if best_state is None
                    else {key: value.detach().cpu() for key, value in best_state.items()},
                    "best_tanimoto": best_tanimoto,
                    "kept_by": kept_by,
                    "running_loss": running_loss,
                    "running_steps": running_steps,
                    "running_separation": running_separation,
                    "running_synthetic": running_synthetic,
                    **(
                        {}
                        if running_mean is None
                        else {
                            "running_mean_state": {
                                key: value.detach().cpu().clone() for key, value in running_mean.state_dict().items()
                            },
                            "running_mean_measurements": [
                                measurement.model_dump(mode="json") for measurement in self.running_mean_measurements
                            ],
                        }
                    ),
                },
                step,
            )

        for step in range(first_step, last_step + 1):
            network.train()
            drawn = torch.randint(len(starts), (measured_count,), device=self.device, generator=generator)
            offsets = (torch.rand(measured_count, device=self.device, generator=generator) * counts_t[drawn]).long()
            spectra = by_structure_t[starts_t[drawn] + offsets]
            intensities = data["intensities"][spectra]
            if config.peak_dropout > 0:
                kept = torch.rand(intensities.shape, device=self.device, generator=generator) >= config.peak_dropout
                intensities = intensities * kept
            if config.height_jitter > 0:
                intensities = jittered(intensities, config.height_jitter, generator)
            formulas, formula_shown = None, None
            if reads_formula:
                formulas, formula_shown = data["formulas"][spectra]
                hidden = torch.rand(measured_count, device=self.device, generator=generator)
                formula_shown = formula_shown & (hidden >= config.formula_hidden_share)
            inputs = (
                data["mzs"][spectra],
                intensities,
                data["precursor_mzs"][spectra],
                data["adduct_codes"][spectra],
                formulas,
                formula_shown,
                data["names"][spectra] if "names" in data else None,
                data["conditions"][spectra] if "conditions" in data else None,
            )
            true_bits = data["bits"][spectra]
            marks = {}
            if synthetic is not None:
                drawn_synthetic = synthetic.draw(synthetic_count, generator)
                inputs = joined_inputs(inputs, drawn_synthetic)
                true_bits = torch.cat([true_bits, drawn_synthetic.bits])
                if self.network_config.synthetic_marker:
                    marks["synthetic"] = torch.arange(config.batch_size, device=self.device) >= measured_count
            if separates:
                logits, separation_logits = network.logits_and_separation(*inputs)
            else:
                logits = network(*inputs, **marks)
            if tells:

                elements = functional.binary_cross_entropy_with_logits(logits, true_bits, reduction="none")
                weights = torch.ones_like(elements)
                weights[:measured_count] = formula_shares.weights(
                    data["bits"].structure_codes[spectra], true_bits[:measured_count], config.telling_weight
                )
                total = weighted_mean(elements, weights)
                loss = elements.detach().mean()
            else:
                loss = functional.binary_cross_entropy_with_logits(logits, true_bits)
                total = loss
            if synthetic is not None:
                # The loss over the whole step trains; the measured part's is logged as the training loss.
                with torch.no_grad():
                    parts = functional.binary_cross_entropy_with_logits(logits, true_bits, reduction="none").mean(1)
                    running_synthetic += float(parts[measured_count:].mean())
                    loss = parts[:measured_count].mean()
            if separates:
                structures = data["bits"].structure_codes[spectra]
                rival_bits, rival_kept = self._drawn_rivals(
                    rivals, near_isomers, structures, data["bits"].bits_by_structure, generator
                )
                separation = separation_loss(
                    separation_logits, true_bits, rivals.keys_of(structures), rival_bits, rival_kept
                )
                total = total + config.separation_weight * separation
                running_separation += float(separation.detach())
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            scheduler.step()
            if running_mean is not None:
                _update_running_mean(running_mean, network, config.ema_decay)
            running_loss += float(loss.detach())
            running_steps += 1

            if step % config.evaluate_every == 0 or step == last_step:
                # With nothing set aside the readings are None, not measured, never 0.0 (review C3).
                tuning_loss, tuning_tanimoto = self._measure(network, data, tuning_t) if len(tuning_t) else (None, None)
                without_formula = self._measure(network, data, tuning_t, formula=False)[1] if reads_formula else None
                separated = {}
                if separates:
                    rate, rate_bits, first, rival_spectra = self._measure_rivals(network, data, tuning_t, rivals)
                    separated = {
                        "training_separation_loss": running_separation / running_steps,
                        "tuning_rival_rate": rate,
                        "tuning_rival_rate_bits": rate_bits,
                        "tuning_rival_first": first,
                        "tuning_rival_spectra": rival_spectra,
                    }
                if synthetic is not None:
                    separated["training_synthetic_loss"] = running_synthetic / running_steps
                measurement = TrainingMeasurement(
                    step=step,
                    training_loss=running_loss / running_steps,
                    tuning_loss=tuning_loss,
                    tuning_tanimoto=tuning_tanimoto,
                    tuning_tanimoto_without_formula=without_formula,
                    **separated,
                )
                measurements.append(measurement)
                if running_mean is not None:
                    mean_loss, mean_tanimoto = (
                        self._measure(running_mean, data, tuning_t) if len(tuning_t) else (None, None)
                    )
                    self.running_mean_measurements.append(
                        TrainingMeasurement(
                            step=step,
                            training_loss=running_loss / running_steps,
                            tuning_loss=mean_loss,
                            tuning_tanimoto=mean_tanimoto,
                        )
                    )
                    logger.info(
                        "step %d, the running mean of the weights: tuning loss %s, tuning Tanimoto %s",
                        step,
                        measured_text(mean_loss),
                        measured_text(mean_tanimoto),
                    )
                logger.info(
                    "step %d: training loss %.4f, tuning loss %s, tuning Tanimoto %s%s%s",
                    step,
                    running_loss / running_steps,
                    measured_text(tuning_loss),
                    measured_text(tuning_tanimoto),
                    "" if without_formula is None else f" ({without_formula:.4f} without the formula)",
                    separation_text(measurement),
                )
                running_loss, running_steps, running_separation, running_synthetic = 0.0, 0, 0.0, 0.0
                # Without tuning structures there is nothing to choose by, and the last weights are kept. With the
                # separation head the weights are kept by the tuning rival rate (review B4), the Tanimoto logged beside.
                figure = kept_figure(measurement, kept_by)
                if len(tuning_spectra) and figure > best_tanimoto:
                    best_tanimoto = figure
                    best_state = copy.deepcopy(network.state_dict())
                    if kept_by == KEPT_BY_RIVAL_RATE:
                        logger.info("step %d kept: the best tuning rival rate so far, %.4f", step, figure)
            if self.checkpoint_repository is None or step == last_step:
                continue
            if (
                stop_after_minutes is not None
                and time.perf_counter() - chunk_started > 60 * stop_after_minutes
                and step % WAITERS_EVERY == 0
                and (others_waiting is None or others_waiting())
            ):
                save_checkpoint(step)
                logger.info("the chunk ends at step %d: checkpoint written", step)
                self.stopped = True
                self.running_mean = None if running_mean is None else running_mean.eval()
                return network.eval(), measurements
            if step % CHECKPOINT_EVERY == 0:
                save_checkpoint(step)
        self.last_step = last_step
        self.running_mean = None if running_mean is None else running_mean.eval()
        if keep_step is not None:
            # The named step's weights are the network's own now: the loop ended there.
            logger.info("step %d kept (--keep-step): the training ends there", keep_step)
        elif best_state is not None:
            network.load_state_dict(best_state)
        return network.eval(), measurements

    def _drawn_rivals(
        self,
        rivals: SameFormulaRivals,
        near_isomers: NearIsomerRivals | None,
        structures: torch.Tensor,
        bits_by_structure: torch.Tensor,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The bits (rows, rivals, bits) of each spectrum's rivals and which are kept. Without near rivals: up to
        `separation_rivals` training isomers. With them, for a structure that has at least two near isomers: up to
        `near_rivals` of those, and up to the rest of the training isomers; a near isomer that is a training
        structure drawn among the training isomers too is kept once."""
        config = self.training_config
        codes, kept = rivals.draw(structures, config.separation_rivals, generator)
        if not config.near_rivals:
            return bits_by_structure[codes], kept
        has_near = near_isomers.has_near(structures)
        fewer = kept_at_most(kept, config.separation_rivals - config.near_rivals, generator)
        kept = torch.where(has_near[:, None], fewer, kept)
        near_bits, near_kept, near_codes = near_isomers.draw(structures, config.near_rivals, generator)
        drawn_twice = ((near_codes[:, :, None] == codes[:, None, :]) & kept[:, None, :]).any(dim=2)
        near_kept = near_kept & has_near[:, None] & ~drawn_twice
        rival_bits = torch.cat([bits_by_structure[codes], near_bits.to(bits_by_structure.dtype)], dim=1)
        return rival_bits, torch.cat([kept, near_kept], dim=1)

    def _resumed(
        self,
        identity: dict,
        network: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        generator: torch.Generator,
    ) -> dict:
        """The last checkpoint, with the network, the optimizer, the scheduler and the random states put back as they
        were; refused when it was made with another network, config or count of spectra or structures."""
        checkpoint = self.checkpoint_repository.latest()
        if checkpoint is None:
            raise ValueError(f"no checkpoint to resume in {self.checkpoint_repository.directory}")
        stored = _with_defaults(checkpoint["identity"])
        differences = sorted(key for key in identity.keys() | stored.keys() if stored.get(key) != identity.get(key))
        if differences:
            raise ValueError(f"the checkpoint was made with another {', '.join(differences)}: train under another name")
        self.checkpoint_repository.clear_stop()
        network.load_state_dict(checkpoint["network_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if checkpoint["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        generator.set_state(checkpoint["generator"])
        return checkpoint

    @staticmethod
    def _initialize(network: AnyFingerprintNetwork, initial_weights: InitialWeights) -> None:
        """`network` given `initial_weights`' weights; only the separation head (it starts fresh) and the parts that
        start at zero (`zero_started_parts`: the peak transformer's synthetic marker and formula input) may be missing
        from them. Refused when a weight has another shape or is not in `network`."""
        try:
            missing, unexpected = network.load_state_dict(initial_weights.state, strict=False)
        except RuntimeError as error:
            raise ValueError(f"{initial_weights.name}'s weights do not fit this network: {error}") from error
        lacking = [
            key
            for key in missing
            if not key.startswith(f"{SEPARATION_HEAD}.") and key.split(".")[0] not in network.zero_started_parts
        ]
        if lacking or unexpected:
            raise ValueError(
                f"{initial_weights.name}'s weights do not fit this network: it lacks {lacking or 'nothing'} and holds "
                f"{unexpected or 'nothing'} this network has not"
            )
        logger.info(
            "started from %s's weights%s",
            initial_weights.name,
            "; " + ", ".join(sorted({key.split(".")[0] for key in missing})) + " start fresh" if missing else "",
        )

    def _learning_rate_factor(self, step: int) -> float:
        return learning_rate_factor(step, self.training_config)

    def _on_device(
        self,
        peak_arrays: PeakArrays,
        structure_codes: np.ndarray,
        fingerprints: np.ndarray,
        structure_formulas: np.ndarray | None = None,
        peak_names: TrainingPeakNames | None = None,
    ) -> dict:
        bits_by_structure = torch.as_tensor(fingerprints, device=self.device)
        codes = torch.as_tensor(structure_codes, device=self.device)
        data = {
            "mzs": torch.as_tensor(peak_arrays.mzs, device=self.device),
            "intensities": torch.as_tensor(peak_arrays.intensities, device=self.device),
            "precursor_mzs": torch.as_tensor(peak_arrays.precursor_mzs, device=self.device),
            "adduct_codes": torch.as_tensor(peak_arrays.adduct_codes, device=self.device),
            "bits": SpectrumBits(bits_by_structure, codes),
        }
        if structure_formulas is not None:
            data["formulas"] = _SpectrumFormulas(torch.as_tensor(structure_formulas, device=self.device), codes)
        if peak_names is not None:
            data["names"] = _SpectrumNames(peak_names, self.device)
        if self.network_config.collision_energy:
            data["conditions"] = torch.as_tensor(peak_arrays.conditions, dtype=torch.float32, device=self.device)
        return data

    @staticmethod
    def _inputs(data: dict, spectra: torch.Tensor, formula: bool = True) -> tuple:
        """The network's inputs for `spectra`; a network with a formula input is given each one's true formula, or
        with `formula` False none."""
        formulas, formula_shown = data["formulas"][spectra] if "formulas" in data and formula else (None, None)
        return (
            data["mzs"][spectra],
            data["intensities"][spectra],
            data["precursor_mzs"][spectra],
            data["adduct_codes"][spectra],
            formulas,
            formula_shown,
            data["names"][spectra] if "names" in data and formula else None,
            data["conditions"][spectra] if "conditions" in data else None,
        )

    def _logits(
        self, network: AnyFingerprintNetwork, data: dict, spectra: torch.Tensor, formula: bool = True
    ) -> torch.Tensor:
        """The logits of `spectra` (`_inputs`)."""
        return network(*self._inputs(data, spectra, formula))

    def _measure_rivals(
        self, network: AnyFingerprintNetwork, data: dict, spectra: torch.Tensor, rivals: SameFormulaRivals
    ) -> tuple[float | None, float | None, float | None, int]:
        """Over the spectra of `spectra` whose structure has a training isomer: the rival rate by the separation score
        and by the bits head's Tanimoto (each spectrum's share of its structure's training isomers scored below its
        true structure, a tie a half, averaged), the share of them whose true structure the separation score puts above
        every training isomer, and how many they are. Nones and 0 without one."""
        bits_by_structure = data["bits"].bits_by_structure
        codes = data["bits"].structure_codes[spectra].cpu().numpy()
        rates, rates_bits, firsts = [], [], []
        network.eval()
        with torch.no_grad():
            for start in range(0, len(spectra), EVALUATION_BATCH):
                batch_codes = codes[start : start + EVALUATION_BATCH]
                logits, separation_logits = network.logits_and_separation(
                    *self._inputs(data, spectra[start : start + EVALUATION_BATCH])
                )
                probabilities = torch.sigmoid(logits)
                for structure in np.unique(batch_codes):
                    close = rivals.rivals_of(int(structure))
                    if not len(close):
                        continue
                    rows = torch.as_tensor(np.flatnonzero(batch_codes == structure), device=self.device)
                    candidates = torch.as_tensor(np.concatenate([[structure], close]), device=self.device)
                    candidate_bits = bits_by_structure[candidates].float()
                    scores = separation_logits[rows] @ candidate_bits.T
                    shared = probabilities[rows] @ candidate_bits.T
                    either = probabilities[rows].sum(dim=1, keepdim=True) + candidate_bits.sum(dim=1)[None, :] - shared
                    rates.append(_rival_rates(scores))
                    rates_bits.append(_rival_rates(shared / either.clamp_min(1e-9)))
                    firsts.append((scores[:, :1] > scores[:, 1:]).all(dim=1).float())
        if not rates:
            return None, None, None, 0
        return (
            float(torch.cat(rates).mean()),
            float(torch.cat(rates_bits).mean()),
            float(torch.cat(firsts).mean()),
            int(sum(len(found) for found in rates)),
        )

    def _measure(
        self, network: AnyFingerprintNetwork, data: dict, spectra: torch.Tensor, formula: bool = True
    ) -> tuple[float, float]:
        """The mean loss and the mean Tanimoto similarity of prediction to truth over `spectra`, the true formula given
        to a network that reads one (or, with `formula` False, hidden); zeros without any spectrum."""
        if len(spectra) == 0:
            return 0.0, 0.0
        network.eval()
        loss_sum, tanimoto_sum = 0.0, 0.0
        with torch.no_grad():
            for start in range(0, len(spectra), EVALUATION_BATCH):
                batch = spectra[start : start + EVALUATION_BATCH]
                logits = self._logits(network, data, batch, formula)
                bits = data["bits"][batch]
                loss_sum += (
                    float(functional.binary_cross_entropy_with_logits(logits, bits, reduction="sum")) / bits.shape[1]
                )
                probabilities = torch.sigmoid(logits)
                shared = (probabilities * bits).sum(dim=1)
                either = probabilities.sum(dim=1) + bits.sum(dim=1) - shared
                tanimoto_sum += float((shared / either.clamp_min(1e-9)).sum())
        return loss_sum / len(spectra), tanimoto_sum / len(spectra)


def jittered(intensities: torch.Tensor, height_jitter: float, generator: torch.Generator) -> torch.Tensor:
    """`intensities` (square roots of the relative intensities) with each peak's intensity multiplied by a factor
    drawn log-uniformly between 1 / (1 + `height_jitter`) and 1 + `height_jitter`: the stored square root is
    multiplied by the factor's square root. A peak of 0 stays 0.

    Example: with `height_jitter` 0.2 a peak of relative intensity 0.25 (stored 0.5) becomes one of 0.208 to 0.300."""
    spread = math.log1p(height_jitter)
    drawn = torch.rand(intensities.shape, device=intensities.device, generator=generator) * 2.0 - 1.0
    return intensities * torch.exp(0.5 * spread * drawn).to(intensities.dtype)


def _update_running_mean(running_mean: torch.nn.Module, network: torch.nn.Module, decay: float) -> None:
    """Each weight of `running_mean` becomes `decay` of itself and the rest `network`'s; its buffers are copied."""
    with torch.no_grad():
        for mean, weight in zip(running_mean.parameters(), network.parameters(), strict=True):
            mean.mul_(decay).add_(weight.detach(), alpha=1.0 - decay)
        for mean, value in zip(running_mean.buffers(), network.buffers(), strict=True):
            mean.copy_(value)


class SpectrumBits:
    """Each spectrum's true fingerprint bits, as floats, looked up through its structure: one row of bits a structure
    is kept, not one a spectrum."""

    def __init__(self, bits_by_structure: torch.Tensor, structure_codes: torch.Tensor):
        self.bits_by_structure = bits_by_structure
        self.structure_codes = structure_codes

    def __getitem__(self, spectra: torch.Tensor) -> torch.Tensor:
        return self.bits_by_structure[self.structure_codes[spectra]].float()


class _SpectrumFormulas:
    """Each spectrum's formula features, looked up through its structure, and whether the formula is known (a row of
    NaN is not: it is read as hidden)."""

    def __init__(self, formulas_by_structure: torch.Tensor, structure_codes: torch.Tensor):
        self.known_by_structure = ~torch.isnan(formulas_by_structure).any(dim=1)
        self.formulas_by_structure = torch.nan_to_num(formulas_by_structure.float())
        self.structure_codes = structure_codes

    def __getitem__(self, spectra: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        codes = self.structure_codes[spectra]
        return self.formulas_by_structure[codes], self.known_by_structure[codes]


class _SpectrumNames:
    """Each spectrum's named peaks on the device, as the network reads them (`PeakNameTensors`); a spectrum whose ion
    is unknown (-1 counts) has no named peak."""

    def __init__(self, peak_names: TrainingPeakNames, device: torch.device):
        self.named = _on_device_in_chunks(peak_names.named, device)
        self.parts = _on_device_in_chunks(peak_names.parts, device)
        self.ions = _on_device_in_chunks(peak_names.ions, device)

    def __getitem__(self, spectra: torch.Tensor) -> PeakNameTensors:
        ions = self.ions[spectra]
        known = (ions >= 0).all(dim=1)
        return PeakNameTensors(named=self.named[spectra] & known[:, None], parts=self.parts[spectra], ions=ions)


def _on_device_in_chunks(array: np.ndarray, device: torch.device, rows: int = 100_000) -> torch.Tensor:
    """`array` (often mapped from disk) on `device`, copied `rows` at a time: never whole in memory twice."""
    first = torch.from_numpy(np.array(array[:1]))
    found = torch.empty(tuple(array.shape), dtype=first.dtype, device=device)
    for start in range(0, len(array), rows):
        found[start : start + rows] = torch.from_numpy(np.array(array[start : start + rows]))
    return found
