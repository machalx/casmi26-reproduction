
import copy
import logging
import math
import time

import numpy as np
import torch
from torch.nn import functional

from src.common.standard_error import KeptStep, clustered_standard_error, kept_step
from src.spectra.datamodels import PeakArrays
from src.spectra.tuning_split import tuning_structures
from src.towers.added_negatives import AddedNegativeSampler
from src.towers.datamodels import TowerMeasurement, TowerTrainingConfig, TwoTowerConfig
from src.towers.formula_negatives import FormulaNegativePool
from src.towers.network import TwoTowerNetwork
from src.towers.scan_sampling import ScanSampler, ScanSampling

logger = logging.getLogger(__name__)


TOP_K = 25

# measures every one, review B3), structures of a spectrum's mass it is ranked among at most (the nearest in mass),
# and spectra and structures embedded at a time when measuring.
TUNING_SPECTRA = 2000
# What `kept.text` calls the figure the weights are chosen by.
CHOSEN_BY = "tuning reciprocal rank (the mean of the public and the organizer's when both are measured)"
POOL_LIMIT = 1024
EVALUATION_BATCH = 4096
STRUCTURE_BATCH = 16_384


class TwoTowerTrainer:
    """Fits the two towers to spectra of known structures and a database of structures to tell them from."""

    def __init__(self, network_config: TwoTowerConfig, training_config: TowerTrainingConfig, device: torch.device):
        self.network_config = network_config
        self.training_config = training_config
        self.device = device
        self.sampled_spectra: np.ndarray | None = None
        # After `train`: the kept step beside its runner-up (None with nothing measured), and how many drawn wrong
        # structures were the true structure's tautomer and were masked (None without `structure_identities`).
        self.kept: KeptStep | None = None
        self.masked_twin_draws: int | None = None
        self.wrong_structure_draws = 0

    def train(
        self,
        peak_arrays: PeakArrays,
        structure_codes: np.ndarray,
        database_rows: np.ndarray,
        structure_bits: np.ndarray,
        structure_masses: np.ndarray,
        initial_spectrum_state: dict[str, torch.Tensor] | None = None,
        is_public: np.ndarray | None = None,
        formula_candidates: tuple[list[str], np.ndarray] | None = None,
        scan_groups: tuple[np.ndarray, np.ndarray | None] | None = None,
        initial_network_state: dict[str, torch.Tensor] | None = None,
        added_rows: np.ndarray | None = None,
        trained_only: np.ndarray | None = None,
        left_out_spectra: np.ndarray | None = None,
        *,
        structure_identities: np.ndarray | None = None,
        hidden_rows: np.ndarray | None = None,
        keep_step: int | None = None,
        measured_spectra: int | None = TUNING_SPECTRA,
    ) -> tuple[TwoTowerNetwork, list[TowerMeasurement]]:
        """The towers that did best on the tuning structures, and every measurement taken on the way."""
        config = self.training_config
        self.sampled_spectra = None
        self.kept, self.masked_twin_draws, self.wrong_structure_draws = None, None, 0
        if keep_step is not None and not 1 <= keep_step <= config.steps:
            raise ValueError(f"the kept step is one of the training's {config.steps} steps, not {keep_step}")
        if config.scan_sampling != ScanSampling.UNIFORM and scan_groups is None:
            raise ValueError("balanced scan sampling requires acquisition groups")
        if config.formula_negatives and (
            formula_candidates is None
            or config.formula_negatives > config.isomers
            or config.mined_from > config.isomers
        ):
            raise ValueError("same-formula negatives require a candidate catalog and a quota within unmined mass slots")
        if config.added_negatives and (
            added_rows is None
            or not len(added_rows)
            or config.added_negatives + config.formula_negatives > config.isomers
        ):
            raise ValueError("added negatives require an added catalog and a quota within the mass slots")
        if initial_network_state is not None and initial_spectrum_state is not None:
            raise ValueError("start from towers or from a spectrum network, not both")
        torch.manual_seed(config.seed)
        tuning_seed = config.seed if config.tuning_seed is None else config.tuning_seed
        randomness = np.random.default_rng(tuning_seed)

        drawn_from = structure_codes if trained_only is None else structure_codes[~trained_only]
        set_aside = tuning_structures(drawn_from, config.tuning_share, tuning_seed)
        is_tuning = np.isin(structure_codes, set_aside)
        if trained_only is not None and is_tuning[trained_only].any():
            raise ValueError("an added pair is of a tuning structure: leave those out first")
        training_spectra = np.flatnonzero(~is_tuning)
        if left_out_spectra is not None:
            training_spectra = training_spectra[~np.asarray(left_out_spectra, dtype=bool)[training_spectra]]
        tuning_spectra = np.flatnonzero(is_tuning)
        if measured_spectra is not None and len(tuning_spectra) > measured_spectra:
            tuning_spectra = np.sort(randomness.choice(tuning_spectra, size=measured_spectra, replace=False))
        logger.info(
            "%d training spectra; %d tuning structures; %d database structures",
            len(training_spectra),
            len(set_aside),
            len(structure_masses),
        )

        # The training spectra grouped by structure, to draw a structure and then one of its spectra.
        by_structure = training_spectra[np.argsort(structure_codes[training_spectra], kind="stable")]
        drawn_codes, starts, counts = np.unique(structure_codes[by_structure], return_index=True, return_counts=True)
        sampler = ScanSampler(*scan_groups, by_structure, counts, self.device) if scan_groups is not None else None
        sampled_batches = []

        # The wrong structures a training spectrum may be shown: every database structure but the tuning ones, by mass.
        tuning_rows = database_rows[set_aside]
        shown = np.setdiff1d(np.arange(len(structure_masses)), tuning_rows)
        # The added catalog's structures are drawn only by their own quota.
        if added_rows is not None:
            shown = np.setdiff1d(shown, added_rows)
        # A tuning structure's tautomer under another key is the tuning structure for the scorer: never shown either.
        if hidden_rows is not None:
            shown = np.setdiff1d(shown, hidden_rows)
        shown = shown[np.argsort(structure_masses[shown], kind="stable")]
        shown_masses = structure_masses[shown]
        position_of_row = np.full(len(structure_masses), -1, dtype=np.int64)
        position_of_row[shown] = np.arange(len(shown))
        true_rows = database_rows[drawn_codes]
        margins = structure_masses[true_rows] * config.mass_tolerance_ppm * 1e-6
        first = np.searchsorted(shown_masses, structure_masses[true_rows] - margins, side="left")
        last = np.searchsorted(shown_masses, structure_masses[true_rows] + margins, side="right")

        formula_sampler = None
        if config.formula_negatives and formula_candidates is not None:
            smiles, eligible = formula_candidates
            pool = FormulaNegativePool(smiles, eligible, shown, true_rows, tuning_rows, first, last, tuning_seed)
            logger.info(
                "Same-formula candidates for %d of %d fit structures; %d have at least the quota of %d",
                np.count_nonzero(pool.counts),
                len(pool.counts),
                np.count_nonzero(pool.counts >= config.formula_negatives),
                config.formula_negatives,
            )
            formula_sampler = pool.sampler(self.device, config.formula_negatives)
        formula_slots = torch.zeros((), dtype=torch.long, device=self.device)
        added_sampler = None
        if config.added_negatives:
            added_sampler = AddedNegativeSampler(
                added_rows, structure_masses, true_rows, config.mass_tolerance_ppm, config.added_negatives, self.device
            )
            logger.info(
                "Added-catalog structures of their mass for %d of %d training structures (median %d)",
                np.count_nonzero(added_sampler.counts),
                len(added_sampler.counts),
                int(np.median(added_sampler.counts)),
            )
        added_slots = torch.zeros((), dtype=torch.long, device=self.device)

        data = {
            "mzs": torch.as_tensor(peak_arrays.mzs, device=self.device),
            "intensities": torch.as_tensor(peak_arrays.intensities, device=self.device),
            "precursor_mzs": torch.as_tensor(peak_arrays.precursor_mzs, device=self.device),
            "adduct_codes": torch.as_tensor(peak_arrays.adduct_codes, device=self.device),
            "conditions": None
            if peak_arrays.conditions is None
            else torch.as_tensor(peak_arrays.conditions, device=self.device),
            "bits": torch.as_tensor(structure_bits, device=self.device),
        }
        by_structure_t = torch.as_tensor(by_structure, device=self.device)
        starts_t = torch.as_tensor(starts, device=self.device)
        counts_t = torch.as_tensor(counts, device=self.device)
        true_rows_t = torch.as_tensor(true_rows, device=self.device)
        true_positions_t = torch.as_tensor(position_of_row[true_rows], device=self.device)
        first_t = torch.as_tensor(first, device=self.device)
        # How many other shown structures share the true structure's mass.
        isomer_counts_t = torch.as_tensor(last - first - 1, device=self.device)
        shown_t = torch.as_tensor(shown, device=self.device)
        identities_t = (
            None if structure_identities is None else torch.as_tensor(structure_identities, device=self.device)
        )
        masked_twins = torch.zeros((), dtype=torch.long, device=self.device)
        tuning_pools = self.tuning_pools(tuning_spectra, structure_codes, database_rows, structure_masses)
        tuning_is_public = None if is_public is None else is_public[structure_codes[tuning_spectra]]
        # A structure's spectra are ranked right or wrong together: the standard errors are taken over structures.
        self._tuning_clusters = structure_codes[tuning_spectra]
        self._readings: dict[int, np.ndarray] = {}
        # How often each training structure is drawn; None draws them evenly.
        draw_weights = None
        if is_public is not None and config.public_weight != 1.0:
            draw_weights = torch.as_tensor(
                np.where(is_public[drawn_codes], config.public_weight, 1.0), dtype=torch.float32, device=self.device
            )

        network = TwoTowerNetwork(self.network_config).to(self.device)
        if initial_spectrum_state is not None:
            own = network.spectrum_tower.state_dict()
            network.spectrum_tower.load_state_dict(
                {
                    name: weights
                    for name, weights in initial_spectrum_state.items()
                    if name in own and own[name].shape == weights.shape
                },
                strict=False,
            )
        if initial_network_state is not None:
            network.load_state_dict(initial_network_state)
        optimizer = torch.optim.AdamW(network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self._learning_rate_factor)
        generator = torch.Generator(device=self.device).manual_seed(config.seed)

        measurements: list[TowerMeasurement] = []
        best_state, best_rank, running_loss, running_steps = None, -1.0, 0.0, 0
        size, isomers = config.batch_size, config.isomers
        draws = max(config.mined_from, isomers)
        if initial_network_state is not None and tuning_pools:
            # The starting towers' own measure, on the same pools: a fine-tune that only loses keeps them.
            start = self._measurement(network, data, tuning_pools, tuning_is_public, 0, float("nan"))
            measurements.append(start)
            best_rank, best_state = self._chosen_by(start), copy.deepcopy(network.state_dict())
        last_step = config.steps if keep_step is None else keep_step
        for step in range(1, last_step + 1):
            network.train()
            if draw_weights is None:
                drawn = torch.randint(len(starts), (size,), device=self.device, generator=generator)
            else:
                drawn = torch.multinomial(draw_weights, size, replacement=True, generator=generator)
            scan_draws = torch.rand(size, device=self.device, generator=generator)
            if sampler is None:
                offsets = (scan_draws * counts_t[drawn]).long()
                spectra = by_structure_t[starts_t[drawn] + offsets]
            else:
                spectra = sampler.draw(drawn, scan_draws)
                sampled_batches.append(spectra)
            intensities = data["intensities"][spectra]
            if config.peak_dropout > 0:
                kept = torch.rand(intensities.shape, device=self.device, generator=generator) >= config.peak_dropout
                intensities = intensities * kept
            spectrum_embeddings = network.embed_spectra(
                data["mzs"][spectra],
                intensities,
                data["precursor_mzs"][spectra],
                data["adduct_codes"][spectra],
                _rows(data["conditions"], spectra),
            )

            # Each spectrum's wrong structures of its own mass: positions among the shown structures, its own left
            # out. A structure alone at its mass gets wrong structures of any mass instead.
            chance = torch.rand((size, draws), device=self.device, generator=generator)
            has_isomers = isomer_counts_t[drawn] > 0
            among_isomers = first_t[drawn][:, None] + (chance * isomer_counts_t[drawn].clamp_min(1)[:, None]).long()
            among_isomers = among_isomers + (among_isomers >= true_positions_t[drawn][:, None])
            anywhere = (chance * len(shown)).long()
            wrong_rows = shown_t[torch.where(has_isomers[:, None], among_isomers, anywhere).clamp_max(len(shown) - 1)]
            if draws > isomers:
                wrong_rows = self.hardest_wrong_structures(
                    network, data, spectrum_embeddings, wrong_rows, true_rows_t[drawn], isomers, identities_t
                )
            if formula_sampler is not None:
                wrong_rows, used = formula_sampler.mix(drawn, true_rows_t[drawn], wrong_rows, chance)
                formula_slots += used
            if added_sampler is not None:
                wrong_rows, used = added_sampler.mix(drawn, wrong_rows, generator)
                added_slots += used

            rows = torch.cat([true_rows_t[drawn], wrong_rows.reshape(-1)])
            structure_embeddings = network.embed_structures(data["bits"][rows].long())
            true_embeddings = structure_embeddings[:size]
            wrong_embeddings = structure_embeddings[size:].view(size, isomers, -1)
            loss = self._loss(
                spectrum_embeddings,
                true_embeddings,
                wrong_embeddings,
                drawn,
                true_rows_t[drawn],
                wrong_rows,
                identities_t,
            )
            if identities_t is not None:
                true_now = true_rows_t[drawn][:, None]
                masked_twins += ((identities_t[wrong_rows] == identities_t[true_now]) & (wrong_rows != true_now)).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach())
            running_steps += 1

            if step % config.evaluate_every == 0 or step == last_step:
                measurement = self._measurement(
                    network, data, tuning_pools, tuning_is_public, step, running_loss / running_steps
                )
                chosen_by = self._chosen_by(measurement)
                measurements.append(measurement)
                logger.info(
                    "step %d: training loss %.4f, tuning reciprocal rank %s (public %s, organizer %s), first %s; "
                    "measured on %d spectra in %.1f s",
                    step,
                    measurement.training_loss,
                    _shown(measurement.tuning_reciprocal_rank, measurement.tuning_standard_error),
                    _shown(measurement.tuning_reciprocal_rank_public, measurement.tuning_standard_error_public),
                    _shown(measurement.tuning_reciprocal_rank_organizer, measurement.tuning_standard_error_organizer),
                    _shown(measurement.tuning_first),
                    measurement.tuning_spectra or 0,
                    measurement.measured_in_seconds or 0.0,
                )
                running_loss, running_steps = 0.0, 0
                # Without tuning structures there is nothing to choose by, and the last weights are kept.
                if tuning_pools and chosen_by is not None and chosen_by > best_rank:
                    best_rank = chosen_by
                    best_state = copy.deepcopy(network.state_dict())
        self.kept = self._kept_step(measurements, tuning_is_public, keep_step)
        if self.kept is not None:
            logger.info("%s", self.kept.text(CHOSEN_BY))
        if keep_step is not None:
            # The named step's weights are the network's own now: the loop ended there.
            best_state = None
        if identities_t is not None:
            self.masked_twin_draws = int(masked_twins)
            self.wrong_structure_draws = size * isomers * last_step
            logger.info(
                "%d of %d wrong structures drawn were a tautomer of the true structure and were masked (%.2f a step)",
                self.masked_twin_draws,
                self.wrong_structure_draws,
                self.masked_twin_draws / last_step,
            )
        if best_state is not None:
            network.load_state_dict(best_state)
        if sampled_batches:
            self.sampled_spectra = torch.cat(sampled_batches).cpu().numpy()
        if formula_sampler is not None:
            logger.info(
                "Used %d same-formula reservations in %d total mass-negative slots",
                formula_slots,
                size * isomers * last_step,
            )
        if added_sampler is not None:
            logger.info(
                "Drew %d added-catalog wrong structures in %d mass slots", added_slots, size * isomers * last_step
            )
        return network.eval(), measurements

    def _measurement(
        self,
        network: TwoTowerNetwork,
        data: dict,
        tuning_pools: list[tuple[int, int, np.ndarray]],
        tuning_is_public: np.ndarray | None,
        step: int,
        training_loss: float,
    ) -> TowerMeasurement:
        """The towers on the tuning structures after `step` steps, by group when the groups are known, each
        reading with its standard error over structures. With nothing set aside the readings are None: not measured."""
        started = time.perf_counter()
        reciprocal = self._measure(network, data, tuning_pools)
        if not len(reciprocal):
            return TowerMeasurement(step=step, training_loss=training_loss)
        self._readings[step] = reciprocal
        clusters = self._tuning_clusters
        measurement = TowerMeasurement(
            step=step,
            training_loss=training_loss,
            tuning_reciprocal_rank=float(reciprocal.mean()),
            tuning_first=float((reciprocal == 1.0).mean()),
            tuning_spectra=len(reciprocal),
            tuning_standard_error=clustered_standard_error(reciprocal, clusters),
        )
        if tuning_is_public is not None and tuning_is_public.any() and not tuning_is_public.all():
            measurement = measurement.model_copy(
                update={
                    "tuning_reciprocal_rank_public": float(reciprocal[tuning_is_public].mean()),
                    "tuning_reciprocal_rank_organizer": float(reciprocal[~tuning_is_public].mean()),
                    "tuning_standard_error_public": clustered_standard_error(
                        reciprocal[tuning_is_public], clusters[tuning_is_public]
                    ),
                    "tuning_standard_error_organizer": clustered_standard_error(
                        reciprocal[~tuning_is_public], clusters[~tuning_is_public]
                    ),
                }
            )
        return measurement.model_copy(update={"measured_in_seconds": time.perf_counter() - started})

    @staticmethod
    def _chosen_by(measurement: TowerMeasurement) -> float | None:
        """What the kept weights are chosen by: the mean of the two groups when both are measured (they weigh the
        same, though the organizer's structures are twice as many), else the reciprocal rank of all; None when
        nothing was measured."""
        if measurement.tuning_reciprocal_rank_public is None or measurement.tuning_reciprocal_rank_organizer is None:
            return measurement.tuning_reciprocal_rank
        return (measurement.tuning_reciprocal_rank_public + measurement.tuning_reciprocal_rank_organizer) / 2

    @staticmethod
    def _chosen_by_error(values: np.ndarray, clusters: np.ndarray, is_public: np.ndarray | None) -> float | None:
        """The standard error of `_chosen_by` for one value a tuning spectrum (a reading, or the difference of two
        readings): half the root of the two groups' squared errors when both are measured, else the error of all."""
        if is_public is None or not is_public.any() or is_public.all():
            return clustered_standard_error(values, clusters)
        public = clustered_standard_error(values[is_public], clusters[is_public])
        organizer = clustered_standard_error(values[~is_public], clusters[~is_public])
        if public is None or organizer is None:
            return None
        return math.sqrt(public**2 + organizer**2) / 2

    def _kept_step(
        self, measurements: list[TowerMeasurement], tuning_is_public: np.ndarray | None, keep_step: int | None
    ) -> KeptStep | None:
        """The kept step beside its runner-up, with the standard error of its lead read on the same spectra; None
        when nothing was measured."""
        measured = [measurement for measurement in measurements if measurement.step in self._readings]
        if not measured:
            return None
        clusters = self._tuning_clusters
        figures = [self._chosen_by(measurement) for measurement in measured]
        errors = [self._chosen_by_error(self._readings[m.step], clusters, tuning_is_public) for m in measured]
        steps = [measurement.step for measurement in measured]
        chosen = kept_step(steps, figures, errors, kept=keep_step if keep_step in steps else None)
        lead_errors = {
            step: self._chosen_by_error(self._readings[chosen.step] - self._readings[step], clusters, tuning_is_public)
            for step in steps
            if step != chosen.step
        }
        return kept_step(steps, figures, errors, lead_errors, kept=chosen.step, fixed=keep_step is not None)

    def hardest_wrong_structures(
        self,
        network: TwoTowerNetwork,
        data: dict,
        spectrum_embeddings: torch.Tensor,
        wrong_rows: torch.Tensor,
        true_rows: torch.Tensor,
        count: int,
        identities: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Of each spectrum's drawn wrong structures (one row of `wrong_rows` a spectrum), the `count` distinct ones
        the towers currently score highest for it: the mistakes they are closest to making. With `identities` a
        tautomer of the true structure is never one of them: it would always score near the top."""
        size, draws = wrong_rows.shape
        sorted_rows, _ = wrong_rows.sort(dim=1)
        with torch.no_grad():
            embeddings = network.embed_structures(data["bits"][sorted_rows.reshape(-1)].long()).view(size, draws, -1)
            scores = torch.einsum("sd,skd->sk", spectrum_embeddings.detach(), embeddings)
            repeated = torch.zeros_like(sorted_rows, dtype=torch.bool)
            repeated[:, 1:] = sorted_rows[:, 1:] == sorted_rows[:, :-1]
            own = sorted_rows == true_rows[:, None]
            if identities is not None:
                own = own | (identities[sorted_rows] == identities[true_rows][:, None])
            scores = scores.masked_fill(repeated | own, float("-inf"))
            return sorted_rows.gather(1, scores.topk(count, dim=1).indices)

    def _loss(
        self,
        spectrum_embeddings: torch.Tensor,
        true_embeddings: torch.Tensor,
        wrong_embeddings: torch.Tensor,
        drawn: torch.Tensor,
        true_rows: torch.Tensor,
        wrong_rows: torch.Tensor,
        identities: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The mean over the spectra of minus the log of the chance of its true structure, among the batch's true
        structures and its own wrong ones. `identities` (one code a database row, equal for the rows that are one
        structure for the scorer): a wrong structure, or another spectrum's true structure, that is the true
        structure's tautomer is no wrong structure either (review B7)."""
        temperature = self.training_config.temperature
        size = len(drawn)
        in_batch = spectrum_embeddings @ true_embeddings.T / temperature
        # Another spectrum of the batch with the same structure is not a wrong structure.
        same = drawn[:, None] == drawn[None, :]
        own = wrong_rows == true_rows[:, None]
        if identities is not None:
            true_identities = identities[true_rows]
            same = same | (true_identities[:, None] == true_identities[None, :])
            own = own | (identities[wrong_rows] == true_identities[:, None])
        same = same & ~torch.eye(size, dtype=torch.bool, device=self.device)
        in_batch = in_batch.masked_fill(same, float("-inf"))
        of_its_mass = torch.einsum("sd,skd->sk", spectrum_embeddings, wrong_embeddings) / temperature
        # A wrong structure drawn from any mass can be the true one by chance.
        of_its_mass = of_its_mass.masked_fill(own, float("-inf"))
        logits = torch.cat([in_batch, of_its_mass], dim=1)
        return functional.cross_entropy(logits, torch.arange(size, device=self.device))

    def _learning_rate_factor(self, step: int) -> float:
        """A linear rise over the warm-up, then half a cosine down to 0."""
        warmup_steps = max(1, round(self.training_config.steps * self.training_config.warmup_share))
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, self.training_config.steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    def tuning_pools(
        self,
        tuning_spectra: np.ndarray,
        structure_codes: np.ndarray,
        database_rows: np.ndarray,
        structure_masses: np.ndarray,
    ) -> list[tuple[int, int, np.ndarray]]:
        """For each tuning spectrum measured: the spectrum, its true structure's database row, and the rows of the
        database structures of that mass (the true one among them, at most `POOL_LIMIT`, the nearest in mass)."""
        order = np.argsort(structure_masses, kind="stable")
        sorted_masses = structure_masses[order]
        pools = []
        for spectrum in tuning_spectra:
            true_row = int(database_rows[structure_codes[spectrum]])
            mass = structure_masses[true_row]
            margin = mass * self.training_config.mass_tolerance_ppm * 1e-6
            first, last = np.searchsorted(sorted_masses, [mass - margin, mass + margin])
            rows = order[first:last]
            if len(rows) > POOL_LIMIT:
                nearest = np.argsort(np.abs(structure_masses[rows] - mass), kind="stable")[:POOL_LIMIT]
                rows = rows[nearest]
            pools.append((int(spectrum), true_row, rows))
        return pools

    def _measure(
        self, network: TwoTowerNetwork, data: dict, tuning_pools: list[tuple[int, int, np.ndarray]]
    ) -> np.ndarray:
        """For each tuning spectrum, 1 / the rank of its true structure among the structures of its mass (0 beyond
        `TOP_K`); empty without tuning spectra."""
        if not tuning_pools:
            return np.zeros(0)
        network.eval()
        with torch.no_grad():
            spectra = torch.as_tensor([spectrum for spectrum, _, _ in tuning_pools], device=self.device)
            spectrum_embeddings = torch.cat(
                [
                    network.embed_spectra(
                        data["mzs"][batch],
                        data["intensities"][batch],
                        data["precursor_mzs"][batch],
                        data["adduct_codes"][batch],
                        _rows(data["conditions"], batch),
                    )
                    for batch in spectra.split(256 if network.config.pair_peaks else EVALUATION_BATCH)
                ]
            )
            rows = np.unique(np.concatenate([pool for _, _, pool in tuning_pools]))
            rows_t = torch.as_tensor(rows, device=self.device)
            structure_embeddings = torch.cat(
                [network.embed_structures(data["bits"][batch].long()) for batch in rows_t.split(STRUCTURE_BATCH)]
            )
            reciprocal = np.zeros(len(tuning_pools))
            for number, (_, true_row, pool) in enumerate(tuning_pools):
                cosines = (
                    structure_embeddings[torch.as_tensor(np.searchsorted(rows, pool), device=self.device)]
                    @ (spectrum_embeddings[number])
                )
                own = cosines[int(np.flatnonzero(pool == true_row)[0])]
                # Ties count against the true structure: a model that can't tell two candidates apart hasn't ranked.
                rank = int((cosines >= own).sum())
                reciprocal[number] = 1.0 / rank if rank <= TOP_K else 0.0
        return reciprocal


def _rows(values: torch.Tensor | None, rows: torch.Tensor) -> torch.Tensor | None:
    return None if values is None else values[rows]


def _shown(value: float | None, standard_error: float | None = None) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}" if standard_error is None else f"{value:.4f} ± {standard_error:.4f}"
