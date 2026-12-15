
import copy
import logging

import numpy as np
import torch
from torch.nn import functional

from src.fingerprint.datamodels import EmbeddingFingerprintConfig, FingerprintTrainingConfig, TrainingMeasurement
from src.fingerprint.embedding_network import EmbeddingFingerprintNetwork
from src.fingerprint.trainer import (
    EVALUATION_BATCH,
    EVALUATION_SPECTRA,
    SpectrumBits,
    learning_rate_factor,
    spectra_of_roles,
)

logger = logging.getLogger(__name__)


class EmbeddingFingerprintTrainer:
    """Fits a fingerprint head to stored embeddings of spectra of known structures."""

    def __init__(
        self,
        network_config: EmbeddingFingerprintConfig,
        training_config: FingerprintTrainingConfig,
        device: torch.device,
    ):
        self.network_config = network_config
        self.training_config = training_config
        self.device = device

    def train(
        self,
        embeddings: np.ndarray,
        adduct_codes: np.ndarray,
        conditions: np.ndarray | None,
        structure_codes: np.ndarray,
        fingerprints: np.ndarray,
    ) -> tuple[EmbeddingFingerprintNetwork, list[TrainingMeasurement]]:
        """The head that did best on the tuning structures, and every measurement. Row i of `embeddings`,
        `adduct_codes`, `conditions` (needed with the collision energy) and `structure_codes` is one spectrum;
        `fingerprints` has one row of bits a structure code."""
        config = self.training_config
        if self.network_config.collision_energy and conditions is None:
            raise ValueError("a head that reads the collision energy is trained with each spectrum's conditions")
        torch.manual_seed(config.seed)
        randomness = np.random.default_rng(config.tuning_seed)
        training_spectra, tuning_spectra, _ = spectra_of_roles(structure_codes, config)
        if len(tuning_spectra) > EVALUATION_SPECTRA:
            tuning_spectra = randomness.choice(tuning_spectra, size=EVALUATION_SPECTRA, replace=False)
        logger.info("%d training spectra; %d tuning spectra measured", len(training_spectra), len(tuning_spectra))
        by_structure = training_spectra[np.argsort(structure_codes[training_spectra], kind="stable")]
        _, starts, counts = np.unique(structure_codes[by_structure], return_index=True, return_counts=True)
        data = {
            "embeddings": torch.as_tensor(np.asarray(embeddings), device=self.device),
            "adduct_codes": torch.as_tensor(adduct_codes, device=self.device),
            "bits": SpectrumBits(
                torch.as_tensor(fingerprints, device=self.device), torch.as_tensor(structure_codes, device=self.device)
            ),
        }
        if conditions is not None:
            data["conditions"] = torch.as_tensor(conditions, dtype=torch.float32, device=self.device)
        by_structure_t = torch.as_tensor(by_structure, device=self.device)
        starts_t = torch.as_tensor(starts, device=self.device)
        counts_t = torch.as_tensor(counts, device=self.device)
        tuning_t = torch.as_tensor(tuning_spectra, device=self.device)

        network = EmbeddingFingerprintNetwork(self.network_config).to(self.device)
        optimizer = torch.optim.AdamW(network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate_factor(step, config))
        generator = torch.Generator(device=self.device).manual_seed(config.seed)
        measurements: list[TrainingMeasurement] = []
        best_state, best_tanimoto, running_loss, running_steps = None, -1.0, 0.0, 0
        for step in range(1, config.steps + 1):
            network.train()
            drawn = torch.randint(len(starts), (config.batch_size,), device=self.device, generator=generator)
            offsets = (torch.rand(config.batch_size, device=self.device, generator=generator) * counts_t[drawn]).long()
            spectra = by_structure_t[starts_t[drawn] + offsets]
            loss = functional.binary_cross_entropy_with_logits(
                self._logits(network, data, spectra), data["bits"][spectra]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach())
            running_steps += 1
            if step % config.evaluate_every == 0 or step == config.steps:
                tuning_loss, tuning_tanimoto = self._measure(network, data, tuning_t)
                measurements.append(
                    TrainingMeasurement(
                        step=step,
                        training_loss=running_loss / running_steps,
                        tuning_loss=tuning_loss,
                        tuning_tanimoto=tuning_tanimoto,
                    )
                )
                logger.info(
                    "step %d: training loss %.4f, tuning loss %.4f, tuning Tanimoto %.4f",
                    step,
                    running_loss / running_steps,
                    tuning_loss,
                    tuning_tanimoto,
                )
                running_loss, running_steps = 0.0, 0
                if len(tuning_spectra) and tuning_tanimoto > best_tanimoto:
                    best_tanimoto = tuning_tanimoto
                    best_state = copy.deepcopy(network.state_dict())
        if best_state is not None:
            network.load_state_dict(best_state)
        return network.eval(), measurements

    @staticmethod
    def _logits(network: EmbeddingFingerprintNetwork, data: dict, spectra: torch.Tensor) -> torch.Tensor:
        return network(
            data["embeddings"][spectra].float(),
            data["adduct_codes"][spectra],
            data["conditions"][spectra] if "conditions" in data else None,
        )

    def _measure(self, network: EmbeddingFingerprintNetwork, data: dict, spectra: torch.Tensor) -> tuple[float, float]:
        """The mean loss and the mean Tanimoto of prediction to truth over `spectra`; zeros without any."""
        if len(spectra) == 0:
            return 0.0, 0.0
        network.eval()
        loss_sum, tanimoto_sum = 0.0, 0.0
        with torch.no_grad():
            for start in range(0, len(spectra), EVALUATION_BATCH):
                batch = spectra[start : start + EVALUATION_BATCH]
                logits = self._logits(network, data, batch)
                bits = data["bits"][batch]
                loss_sum += (
                    float(functional.binary_cross_entropy_with_logits(logits, bits, reduction="sum")) / bits.shape[1]
                )
                probabilities = torch.sigmoid(logits)
                shared = (probabilities * bits).sum(dim=1)
                either = probabilities.sum(dim=1) + bits.sum(dim=1) - shared
                tanimoto_sum += float((shared / either.clamp_min(1e-9)).sum())
        return loss_sum / len(spectra), tanimoto_sum / len(spectra)
