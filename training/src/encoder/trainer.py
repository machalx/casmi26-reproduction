
import copy
import logging
import math

import numpy as np
import torch

from src.encoder.datamodels import EncoderMeasurement, EncoderTrainingConfig, SpectrumEncoderConfig
from src.encoder.network import SpectrumEncoderNetwork
from src.spectra.datamodels import PeakArrays
from src.spectra.tuning_split import tuning_structures

logger = logging.getLogger(__name__)

# Spectra embedded at a time when measuring, and tuning spectra compared with every reference spectrum at a time.
EVALUATION_BATCH = 4096
SEARCH_BATCH = 1024
# Tuning spectra whose pairs give the tuning loss, tuning spectra whose analogs are measured, and the training spectra
# they are searched among.
TUNING_LOSS_SPECTRA = 4096
TUNING_QUERY_SPECTRA = 4096
REFERENCE_SPECTRA = 300_000
# The analogs of a tuning spectrum that are measured.
ANALOGS_MEASURED = 10
# Structures whose neighbours are found at a time: a product of this many rows with every training structure.
NEIGHBOUR_BATCH = 1024


def tanimoto_similarities(first_bits: torch.Tensor, second_bits: torch.Tensor) -> torch.Tensor:
    """The Tanimoto similarity of every row of `first_bits` to every row of `second_bits` (bits as floats): the bits
    two fingerprints share over the bits either has; 0 for two empty fingerprints.

    Example: bits 1100 and 0110 share one bit of three, so their similarity is 1/3.
    """
    shared = first_bits @ second_bits.T
    either = first_bits.sum(dim=1)[:, None] + second_bits.sum(dim=1)[None, :] - shared
    return shared / either.clamp_min(1.0)


def balanced_pair_loss(embeddings: torch.Tensor, similarities: torch.Tensor, ranges: int) -> torch.Tensor:
    """The squared error of the embeddings' cosines against `similarities` over every pair of different rows, each of
    `ranges` equal ranges of the similarity weighing the same.

    Example with 10 ranges: a batch with 1,000 pairs of similarity under 0.1 and 10 pairs above 0.9 gives the ten
    their full half of the loss, not 1%.
    """
    cosines = embeddings @ embeddings.T
    pair = ~torch.eye(len(embeddings), dtype=torch.bool, device=embeddings.device)
    errors = (cosines - similarities)[pair] ** 2
    range_of = (similarities[pair] * ranges).long().clamp(max=ranges - 1)
    counts = torch.bincount(range_of, minlength=ranges).float()
    sums = torch.zeros(ranges, device=embeddings.device).index_add_(0, range_of, errors)
    filled = counts > 0
    return (sums[filled] / counts[filled]).mean()


def ranking_loss(embeddings: torch.Tensor, similarities: torch.Tensor, temperature: float) -> torch.Tensor:
    """How far each spectrum's ranking of the batch's other spectra by cosine is from their ranking by `similarities`."""
    count = len(embeddings)
    pair = ~torch.eye(count, dtype=torch.bool, device=embeddings.device)
    cosines = (embeddings @ embeddings.T)[pair].view(count, count - 1) / temperature
    targets = similarities[pair].view(count, count - 1) / temperature
    target_shares = torch.softmax(targets, dim=1)
    divergence = target_shares * (torch.log_softmax(targets, dim=1) - torch.log_softmax(cosines, dim=1))
    return divergence.sum(dim=1).mean()


class SpectrumEncoderTrainer:
    """Fits a spectrum encoder to spectra of known structures."""

    def __init__(
        self, network_config: SpectrumEncoderConfig, training_config: EncoderTrainingConfig, device: torch.device
    ):
        if training_config.batch_size % 2:
            raise ValueError(f"a batch is drawn in pairs, so its size must be even, not {training_config.batch_size}")
        self.network_config = network_config
        self.training_config = training_config
        self.device = device

    def train(
        self,
        peak_arrays: PeakArrays,
        structure_codes: np.ndarray,
        fingerprints: np.ndarray,
        initial_state: dict[str, torch.Tensor] | None = None,
    ) -> tuple[SpectrumEncoderNetwork, list[EncoderMeasurement]]:
        """The encoder that did best on the tuning structures, and every measurement taken on the way.

        `structure_codes[i]` is the structure of spectrum i of `peak_arrays`, a row of `fingerprints` (one row of bits
        a structure). `initial_state` starts the bag-of-peaks layers from another network's weights (a fingerprint
        network trained on the same spectra, with the same tuning structures); weights it lacks start at random."""
        config = self.training_config
        torch.manual_seed(config.seed)
        randomness = np.random.default_rng(config.seed)

        set_aside = tuning_structures(structure_codes, config.tuning_share, config.seed)
        is_tuning = np.isin(structure_codes, set_aside)
        training_spectra = np.flatnonzero(~is_tuning)
        tuning_spectra = np.flatnonzero(is_tuning)
        logger.info(
            "%d training spectra of %d structures; %d tuning structures",
            len(training_spectra),
            len(np.unique(structure_codes[training_spectra])),
            len(set_aside),
        )

        # The training spectra grouped by structure, to draw a structure and then one of its spectra.
        by_structure = training_spectra[np.argsort(structure_codes[training_spectra], kind="stable")]
        drawn_structures, starts, counts = np.unique(
            structure_codes[by_structure], return_index=True, return_counts=True
        )
        data = self._on_device(peak_arrays, structure_codes, fingerprints)
        by_structure_t = torch.as_tensor(by_structure, device=self.device)
        starts_t = torch.as_tensor(starts, device=self.device)
        counts_t = torch.as_tensor(counts, device=self.device)
        # Each training structure's most similar training structures, as positions in `drawn_structures`.
        neighbours = self._neighbours(data["bits"][torch.as_tensor(drawn_structures, device=self.device)])

        tuning_loss_spectra = self._sample(tuning_spectra, TUNING_LOSS_SPECTRA, randomness)
        tuning_queries = self._sample(tuning_spectra, TUNING_QUERY_SPECTRA, randomness)
        references = self._sample(training_spectra, REFERENCE_SPECTRA, randomness)

        network = SpectrumEncoderNetwork(self.network_config).to(self.device)
        if initial_state is not None:
            own = network.state_dict()
            network.load_state_dict(
                {
                    name: weights
                    for name, weights in initial_state.items()
                    if name in own and own[name].shape == weights.shape
                },
                strict=False,
            )
        optimizer = torch.optim.AdamW(network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self._learning_rate_factor)
        generator = torch.Generator(device=self.device).manual_seed(config.seed)

        measurements: list[EncoderMeasurement] = []
        best_state, best_similarity, running_loss, running_steps = None, -1.0, 0.0, 0
        half = config.batch_size // 2
        for step in range(1, config.steps + 1):
            network.train()
            anchors = torch.randint(len(starts), (half,), device=self.device, generator=generator)
            same = torch.rand(half, device=self.device, generator=generator) < config.same_structure_share
            which = torch.randint(neighbours.shape[1], (half,), device=self.device, generator=generator)
            partners = torch.where(same, anchors, neighbours[anchors, which])
            drawn = torch.cat([anchors, partners])
            offsets = (torch.rand(len(drawn), device=self.device, generator=generator) * counts_t[drawn]).long()
            spectra = by_structure_t[starts_t[drawn] + offsets]
            intensities = data["intensities"][spectra]
            if config.peak_dropout > 0:
                kept = torch.rand(intensities.shape, device=self.device, generator=generator) >= config.peak_dropout
                intensities = intensities * kept
            embeddings = network(
                data["mzs"][spectra], intensities, data["precursor_mzs"][spectra], data["adduct_codes"][spectra]
            )
            bits = data["bits"][data["structure_codes"][spectra]].float()
            loss = self._loss(embeddings, tanimoto_similarities(bits, bits))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach())
            running_steps += 1

            if step % config.evaluate_every == 0 or step == config.steps:
                tuning_loss = self._pair_loss(network, data, tuning_loss_spectra)
                analog_similarity = self._analog_similarity(network, data, tuning_queries, references)
                measurements.append(
                    EncoderMeasurement(
                        step=step,
                        training_loss=running_loss / running_steps,
                        tuning_loss=tuning_loss,
                        tuning_analog_similarity=analog_similarity,
                    )
                )
                logger.info(
                    "step %d: training loss %.4f, tuning loss %.4f, tuning analog similarity %.4f",
                    step,
                    running_loss / running_steps,
                    tuning_loss,
                    analog_similarity,
                )
                running_loss, running_steps = 0.0, 0
                # Without tuning structures there is nothing to choose by, and the last weights are kept.
                if len(tuning_queries) and analog_similarity > best_similarity:
                    best_similarity = analog_similarity
                    best_state = copy.deepcopy(network.state_dict())
        if best_state is not None:
            network.load_state_dict(best_state)
        return network.eval(), measurements

    def _loss(self, embeddings: torch.Tensor, similarities: torch.Tensor) -> torch.Tensor:
        """The squared error with every range of the similarity weighing the same, plus the ranking loss when the
        training config gives it a weight."""
        config = self.training_config
        loss = balanced_pair_loss(embeddings, similarities, config.similarity_ranges)
        if config.ranking_weight > 0:
            loss = loss + config.ranking_weight * ranking_loss(embeddings, similarities, config.ranking_temperature)
        return loss

    def _learning_rate_factor(self, step: int) -> float:
        """A linear rise over the warm-up, then half a cosine down to 0."""
        warmup_steps = max(1, round(self.training_config.steps * self.training_config.warmup_share))
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, self.training_config.steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    def _on_device(
        self, peak_arrays: PeakArrays, structure_codes: np.ndarray, fingerprints: np.ndarray
    ) -> dict[str, torch.Tensor]:
        return {
            "mzs": torch.as_tensor(peak_arrays.mzs, device=self.device),
            "intensities": torch.as_tensor(peak_arrays.intensities, device=self.device),
            "precursor_mzs": torch.as_tensor(peak_arrays.precursor_mzs, device=self.device),
            "adduct_codes": torch.as_tensor(peak_arrays.adduct_codes, device=self.device),
            "structure_codes": torch.as_tensor(structure_codes, device=self.device),
            # One row of bits a structure, kept small; a batch's rows become floats when they are compared.
            "bits": torch.as_tensor(fingerprints, device=self.device),
        }

    def _sample(self, spectra: np.ndarray, count: int, randomness: np.random.Generator) -> torch.Tensor:
        """At most `count` of `spectra`, drawn at random, on the device."""
        chosen = spectra if len(spectra) <= count else randomness.choice(spectra, size=count, replace=False)
        return torch.as_tensor(np.sort(chosen), device=self.device)

    def _neighbours(self, bits: torch.Tensor) -> torch.Tensor:
        """For each row of `bits` (one structure's fingerprint), the positions of the rows most similar to it, itself
        left out: as many as the training config asks for, or every other row when there are fewer."""
        count = min(self.training_config.neighbours, len(bits) - 1)
        if count < 1:
            # One structure alone has no neighbour: it is its own partner.
            return torch.zeros((len(bits), 1), dtype=torch.long, device=self.device)
        floats = bits.float()
        found = []
        for start in range(0, len(bits), NEIGHBOUR_BATCH):
            similarities = tanimoto_similarities(floats[start : start + NEIGHBOUR_BATCH], floats)
            own = torch.arange(start, start + len(similarities), device=self.device)
            similarities[torch.arange(len(similarities), device=self.device), own] = -1.0
            found.append(similarities.topk(count, dim=1).indices)
        return torch.cat(found)

    def _embeddings(self, network: SpectrumEncoderNetwork, data: dict, spectra: torch.Tensor) -> torch.Tensor:
        network.eval()
        with torch.no_grad():
            return torch.cat(
                [
                    network(
                        data["mzs"][batch],
                        data["intensities"][batch],
                        data["precursor_mzs"][batch],
                        data["adduct_codes"][batch],
                    )
                    for batch in spectra.split(EVALUATION_BATCH)
                ]
            )

    def _pair_loss(self, network: SpectrumEncoderNetwork, data: dict, spectra: torch.Tensor) -> float:
        """The training loss over every pair of `spectra`; 0 with fewer than two."""
        if len(spectra) < 2:
            return 0.0
        embeddings = self._embeddings(network, data, spectra)
        bits = data["bits"][data["structure_codes"][spectra]].float()
        with torch.no_grad():
            return float(self._loss(embeddings, tanimoto_similarities(bits, bits)))

    def _analog_similarity(
        self, network: SpectrumEncoderNetwork, data: dict, queries: torch.Tensor, references: torch.Tensor
    ) -> float:
        """The mean, over `queries`, of the Tanimoto similarity of a query's structure to the structures of the
        `references` nearest to it by embedding; 0 without queries or references."""
        if len(queries) == 0 or len(references) == 0:
            return 0.0
        reference_embeddings = self._embeddings(network, data, references)
        query_embeddings = self._embeddings(network, data, queries)
        nearest_count = min(ANALOGS_MEASURED, len(references))
        total = 0.0
        with torch.no_grad():
            for start in range(0, len(queries), SEARCH_BATCH):
                batch = slice(start, start + SEARCH_BATCH)
                nearest = (query_embeddings[batch] @ reference_embeddings.T).topk(nearest_count, dim=1).indices
                query_bits = data["bits"][data["structure_codes"][queries[batch]]].float()
                analog_bits = data["bits"][data["structure_codes"][references[nearest]]].float()
                shared = (query_bits[:, None, :] * analog_bits).sum(dim=2)
                either = query_bits.sum(dim=1)[:, None] + analog_bits.sum(dim=2) - shared
                total += float((shared / either.clamp_min(1.0)).mean(dim=1).sum())
        return total / len(queries)
