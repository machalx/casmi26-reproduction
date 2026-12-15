
import hashlib
import logging
import math
import signal
import time
from collections.abc import Callable

import numpy as np
import torch
from pydantic import ConfigDict
from torch.utils.checkpoint import checkpoint

from src.common.datamodels import FrozenModel
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.round_trip_encoder.catalogue import StructureCatalogue
from src.round_trip_encoder.datamodels import (
    RoundTripEncoderConfig,
    RoundTripTrainingConfig,
    StructureTrainingConfig,
    TrainingRows,
)
from src.round_trip_encoder.fragment_leg import FragmentCatalogue, FragmentLeg
from src.round_trip_encoder.losses import (
    critic_loss,
    cycle_loss,
    fingerprint_loss,
    formula_loss,
    identical_inputs,
    identity_loss,
)
from src.round_trip_encoder.network import STRUCTURE_PART_PREFIXES, RoundTripEncoderNetwork
from src.round_trip_encoder.peak_objective import PeakReconstructionHead, fragment_histogram, peak_reconstruction_loss
from src.round_trip_encoder.peak_pairs import checked_partner_indices
from src.round_trip_encoder.readings import masked_group_losses, masked_rival_rates, rival_rate, separating_bit_rate
from src.round_trip_encoder.simulated_examples import (
    SimulatedExamples,
    SimulatedSpectra,
    simulated_identity,
    with_simulated_true_structures,
)
from src.round_trip_encoder.wrong_structures import RowSampler, WrongStructureSampler
from src.spectra.datamodels import PeakArrays

logger = logging.getLogger(__name__)

# The steps over which the seconds a step and the card's peak memory are logged (section 9: measured before a chunk
# is queued), and how often.
TIMED_STEPS = 200
TIMED_EVERY = 50
# Once a chunk's minutes are over, whether another job waits for the card is asked this often (in steps).
WAITERS_EVERY = 50
# Spectra read at a time in a reading.
READING_BATCH = 1024
# The panel's spectra a structure, and the structures of E_c's formula check.
PANEL_SPECTRA = 4
FORMULA_CHECK_STRUCTURES = 256
# The tuning spectra whose separating-bit rate is read (a loop on the CPU).
SEPARATING_SPECTRA = 500
# A spectrum's seed of a step: (seed, step) as one number.
STEP_SEED_STRIDE = 1_000_003
# Spectra whose candidates the fragment leg reads at a time in a reading.
LEG_READING_BATCH = 256


class TrainingSpectra(FrozenModel):
    """The spectra a training reads, with each one's place in the catalogue (`structures`, -1 for none) and whether it
    is a public library's (`public`, for D_f's reading on public spectra only). `peak_partners` holds optional positions
    in `peak_arrays` for independent targets, with -1 using the source scan's own observed peaks."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")

    peak_arrays: PeakArrays
    structures: np.ndarray
    public: np.ndarray
    peak_partners: np.ndarray | None = None
    # Each spectrum's share of a step's examples (`training_mix.balanced_draw_shares`; 0 for a spectrum of no true
    # structure), for a training whose settings name a balance; None draws every true structure evenly.
    draw_shares: np.ndarray | None = None
    # Each spectrum's group (its structure's chemistry domain): the tuning readings are also given a group, in the
    # log. It changes no draw and no weight.
    reading_groups: np.ndarray | None = None
    # For spectra of public libraries appended after the training file's (`train --supplement`, arm D2z): each
    # spectrum's library, an empty text for the training file's own; None without a supplement.
    supplement_sources: np.ndarray | None = None

    # settings name a simulated share; None trains on measured spectra alone.
    simulated: SimulatedSpectra | None = None


def learning_rate_factor(step: int, config: RoundTripTrainingConfig | StructureTrainingConfig) -> float:
    """A linear rise over the warm-up, then a cosine down to `learning_rate_floor`, which it keeps past the planned
    end (section 9: a run resumed past it goes on at the floor)."""
    warmup = max(1, round(config.steps * config.warmup_share))
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, config.steps - warmup))
    floor = config.learning_rate_floor
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def input_signatures(rows: TrainingRows, with_fragments: bool) -> np.ndarray:
    """A 64-bit hash of what E_c (and the leg) reads of each catalogue structure: its formula, its set bits and, with
    `with_fragments`, its one-bond fragments (section 6.9's mask). Equal inputs, equal hash, within this process."""
    formulas = rows.catalogue["formula_id"].to_numpy()
    starts, indices = rows.bit_starts, rows.bit_indices
    fragment_starts, fragment_masses = rows.fragment_starts, rows.fragment_masses
    found = np.zeros(len(formulas), dtype=np.int64)
    for place in range(len(formulas)):
        parts = (int(formulas[place]), indices[starts[place] : starts[place + 1]].tobytes())
        if with_fragments and fragment_starts is not None:
            parts = (*parts, fragment_masses[fragment_starts[place] : fragment_starts[place + 1]].tobytes())
        found[place] = hash(parts)
    return found


def _drawn(places: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
    """`count` of `places` drawn at random, again allowed; none when either is empty."""
    if not len(places) or count <= 0:
        return torch.zeros(0, dtype=torch.long, device=places.device)
    return places[torch.randint(len(places), (count,), device=places.device, generator=generator)]


def step_generator(seed: int, step: int, device: torch.device) -> torch.Generator:
    """The generator of a step's draws: a function of (seed, step) alone."""
    return torch.Generator(device=device).manual_seed(seed * STEP_SEED_STRIDE + step)


def swapped_partners(adducts: np.ndarray, structures: np.ndarray, generator: np.random.Generator) -> np.ndarray:
    """For each spectrum, another spectrum of the same adduct and another structure (the swap control's and the blind
    twin's: section 1.5), -1 when there is none. Within an adduct the spectra are shuffled and each is paired with the
    one half the group further on; a pair of one structure is then moved on until it is not.

    Example: adducts (0, 0, 0, 1) of structures (A, A, B, C): the two spectra of A are both paired with B's, B's with
    one of A's, and C's has no partner."""
    partners = np.full(len(adducts), -1, dtype=np.int64)
    for adduct in np.unique(adducts):
        members = np.flatnonzero(adducts == adduct)
        members = members[generator.permutation(len(members))]
        for place, spectrum in enumerate(members):
            for step in range(max(1, len(members) // 2), max(1, len(members) // 2) + len(members)):
                other = members[(place + step) % len(members)]
                if structures[other] != structures[spectrum]:
                    partners[spectrum] = other
                    break
    return partners


def kept_figure(measurement: dict) -> float | None:
    """The figure the kept weights are chosen by: the mean of the cosine's tuning rival rate and its tuning
    same-formula rate (the rival rate alone without a panel)."""
    rates = [measurement.get("tuning_rival_rate"), measurement.get("tuning_same_formula_rate")]
    rates = [rate for rate in rates if rate is not None]
    return float(np.mean(rates)) if rates else None


class _StepData:
    """The training tensors, with optional CPU storage for the static peak arrays."""

    def __init__(
        self,
        rows: TrainingRows,
        spectra: TrainingSpectra,
        config: RoundTripEncoderConfig,
        training: RoundTripTrainingConfig,
        device: torch.device,
        *,
        peak_arrays_on_cpu: bool = False,
    ):
        self.device = device
        self.catalogue = StructureCatalogue(
            rows.bit_starts,
            rows.bit_indices,
            rows.catalogue["formula_id"].to_numpy(),
            rows.formula_counts,
            config.fingerprint_size,
            device,
        )
        arrays = spectra.peak_arrays
        self.peak_device = torch.device("cpu") if peak_arrays_on_cpu else device
        self.peak_arrays = tuple(
            torch.as_tensor(array, device=self.peak_device)
            for array in (arrays.mzs, arrays.intensities, arrays.precursor_mzs, arrays.adduct_codes)
        )
        self.peak_count = arrays.intensities.shape[1]
        if self.peak_device != device:
            peak_bytes = sum(array.numel() * array.element_size() for array in self.peak_arrays)
            logger.info(
                "static peak arrays on CPU (%.2f GiB); transferring gathered rows to %s", peak_bytes / 2**30, device
            )
        self.formula_candidates = torch.as_tensor(rows.formula_candidates, device=device)
        true_ids, near, same_formula, same_mass = rows.true_ids, rows.near_wrong, rows.formula_wrong, rows.mass_wrong
        # Simulated examples: their structures are true structures after the measured ones, with their own lists.
        self.simulated = None
        self.simulated_from = len(rows.true_ids)
        if (training.simulated_share > 0) != (spectra.simulated is not None):
            raise ValueError("a simulated share draws simulated spectra, and only it does")
        if spectra.simulated is not None:
            if int(np.asarray(spectra.simulated.structures).max()) >= len(rows.catalogue):
                raise ValueError("a simulated structure is a place in the catalogue")
            true_ids, near, same_formula, same_mass = with_simulated_true_structures(
                true_ids, near, same_formula, same_mass, spectra.simulated
            )
            self.simulated = SimulatedExamples(spectra.simulated, config.reader, device)
            logger.info(
                "%d simulated structures to draw %d of a step's %d examples from%s",
                len(spectra.simulated),
                training.simulated_examples,
                training.batch_size,
                ""
                if spectra.simulated.shuffled_from is None
                else ", their spectra shuffled between them (the control)",
            )
        self.true_ids = torch.as_tensor(true_ids, device=device)
        self.structure_only = torch.as_tensor(rows.structure_only_ids, device=device)
        # Each spectrum's true structure (its place among the true structures), -1 for another spectrum.
        true_place_of = np.full(len(rows.catalogue), -1, dtype=np.int64)
        true_place_of[rows.true_ids] = np.arange(len(rows.true_ids))
        structures = np.asarray(spectra.structures, dtype=np.int64)
        places = np.where(structures >= 0, true_place_of[np.maximum(structures, 0)], -1)
        trained = np.flatnonzero(places >= 0)
        by_structure = trained[np.argsort(places[trained], kind="stable")]
        drawn_places, starts, counts = np.unique(places[by_structure], return_index=True, return_counts=True)
        self.drawn_places = torch.as_tensor(drawn_places, device=device)
        self.by_structure = torch.as_tensor(by_structure, device=device)
        self.starts = torch.as_tensor(starts, device=device)
        self.counts = torch.as_tensor(counts, device=device)
        self.training_spectra = len(trained)
        self.draw_shares = None
        if training.balanced_draw != (spectra.draw_shares is not None):
            raise ValueError("a balanced draw reads the spectra's shares, and only a balanced draw does")
        if spectra.draw_shares is not None:
            shares = np.asarray(spectra.draw_shares, dtype=np.float64)
            if shares.shape != places.shape or not np.isfinite(shares).all() or (shares < 0).any():
                raise ValueError("the draw's shares are one finite number a spectrum, 0 or more")
            if shares[places < 0].any() or shares.sum() <= 0:
                raise ValueError("the draw's shares lie on the true structures' spectra alone, and some are over 0")
            self.draw_shares = torch.as_tensor(shares / shares.sum(), device=device)
            self.spectrum_places = torch.as_tensor(places, device=device)
            logger.info(
                "a balanced draw: %d spectra of %d true structures hold a share of a step's examples",
                int((shares > 0).sum()),
                len(np.unique(places[shares > 0])),
            )
        self.peak_partners = None
        if spectra.peak_partners is not None:
            if training.peak_reconstruction_weight == 0:
                raise ValueError("peak partners require an active peak reconstruction objective")
            sources, _ = checked_partner_indices(spectra.peak_partners, structures, arrays.adduct_codes, rows.true_ids)
            self.peak_partners = torch.as_tensor(spectra.peak_partners, dtype=torch.long, device=device)
            draws = np.bincount(places[trained])
            expected = (1.0 / draws[places[sources]]).sum() / len(drawn_places) if len(drawn_places) else 0
            logger.info(
                "%d training scans with an independent peak target (%.3f%% of expected draws); "
                "other scans use their observed peaks",
                len(sources),
                100 * expected,
            )
        self.fragments = None
        self.joint = config.fragment_input
        self.two_bonds = config.fragment_bonds == 2
        if config.fragment_leg or config.fragment_input:
            if rows.fragment_starts is None:
                raise ValueError(
                    "the fragment leg reads the catalogue's fragments: train on extended rows (rows-extend)"
                )
            if self.two_bonds and rows.two_bond_starts is None:
                raise ValueError(
                    "a two-bond leg reads the catalogue's two-bond fragments: train on rows-two-bonds' rows"
                )
            self.fragments = FragmentCatalogue(
                rows.fragment_starts,
                rows.fragment_masses,
                rows.catalogue["exact_mass"].to_numpy(),
                device,
                rows.two_bond_starts if self.two_bonds else None,
                rows.two_bond_masses if self.two_bonds else None,
            )
        real = WrongStructureSampler(
            torch.as_tensor(near, device=device),
            torch.as_tensor(same_formula, device=device),
            torch.as_tensor(same_mass, device=device),
            training.near_wrong,
            training.formula_wrong,
            training.mass_wrong,
        )
        self.sampler: WrongStructureSampler | RowSampler = real
        self.structure_only_rows = torch.zeros(0, dtype=torch.long, device=device)
        if training.with_rows:
            if not rows.with_rows:
                raise ValueError("part 2 draws the derivative rows: train on rows with them (rows-derivatives)")

            def on_device(array: np.ndarray) -> torch.Tensor:
                return torch.as_tensor(np.asarray(array, dtype=np.int64), device=device)

            self.sampler = RowSampler(
                real,
                on_device(rows.near_bands),
                on_device(rows.formula_bands),
                on_device(rows.mass_bands),
                on_device(rows.formula_rows),
                on_device(rows.formula_row_bands),
                on_device(rows.mass_rows),
                on_device(rows.mass_row_bands),
                training.row_formula_wrong,
                training.row_mass_wrong,
            )
            self.structure_only_rows = on_device(rows.structure_only_rows)
        self.signatures = None
        if training.mask_identical_inputs:
            with_fragments = config.fragment_leg or config.fragment_input
            self.signatures = torch.as_tensor(input_signatures(rows, with_fragments), device=device)

    def spectrum_inputs(self, spectra: torch.Tensor) -> tuple[torch.Tensor, ...]:
        indices = spectra.to(self.peak_device)
        return tuple(array[indices].to(self.device) for array in self.peak_arrays)

    def leg_shares(
        self,
        leg: FragmentLeg,
        peaks: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        adduct_codes: torch.Tensor,
        candidates: torch.Tensor,
        slots: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """e1 and e2 (spectra, candidates) of each spectrum's candidates (catalogue places; `slots`: which are filled).
        `peaks`: the reader's peak m/z, heights, vectors and padding. A one-bond leg reads fragments padded to the most
        a candidate holds (part 1b's way, unchanged); a two-bond leg reads flat lists."""
        peak_mzs, peak_heights, peak_vectors, padding = peaks
        if not self.two_bonds:
            masses, fragment_kept, candidate_masses = self.fragments.padded(candidates, slots)
            return leg(
                peak_mzs, peak_heights, peak_vectors, padding, adduct_codes, masses, fragment_kept, candidate_masses
            )
        rows, masses, bonds, row_masses = self.fragments.flat(candidates, slots)
        spectra, count = candidates.shape
        row_spectra = torch.arange(spectra, device=self.device).repeat_interleave(count)
        explained, found = leg.forward_flat(
            peak_mzs, peak_heights, peak_vectors, padding, adduct_codes, row_spectra, row_masses, rows, masses, bonds
        )
        return explained.reshape(spectra, count), found.reshape(spectra, count)

    def structure_inputs(self, structures: torch.Tensor, formula_from: torch.Tensor | None = None) -> tuple:
        """What E_c reads of `structures` (catalogue places, flat): their bits, their formulas' counts (those of
        `formula_from`'s structures when given: E_c's formula check) and, for a joint embedding, their fragments."""
        counts = self.catalogue.counts_of(structures if formula_from is None else formula_from)
        inputs = (*self.catalogue.bag_inputs(structures), counts)
        return (*inputs, self.fragments.padded(structures)) if self.joint else inputs


class RoundTripEncoderTrainer:
    """Fits a round-trip encoder to the training rows and spectra."""

    def __init__(
        self,
        network_config: RoundTripEncoderConfig,
        training_config: RoundTripTrainingConfig,
        device: torch.device,
        checkpoint_repository: TrainingCheckpointRepository | None = None,
        loss_log_every: int = 0,
        tuning_sample_seed: int | None = None,
        *,
        peak_arrays_on_cpu: bool = False,
        checkpoint_reader_activations: bool = False,
    ):
        """`loss_log_every`: keep and log each loss's mean over every this many steps (`loss_curve`); 0 keeps none.
        `tuning_sample_seed`: the seed the readings' tuning spectra are drawn by (None: the run's own seed)."""
        if loss_log_every < 0:
            raise ValueError("the loss curve's interval is 0 (none) or a number of steps")
        if tuning_sample_seed is not None and training_config.keep == "best":
            raise ValueError("the kept step follows the tuning spectra: another draw of them needs --keep last")
        self.network_config = network_config
        self.training_config = training_config
        self.device = device
        self.checkpoint_repository = checkpoint_repository
        self.loss_log_every = loss_log_every
        self.tuning_sample_seed = tuning_sample_seed
        self.peak_arrays_on_cpu = peak_arrays_on_cpu
        self.checkpoint_reader_activations = checkpoint_reader_activations
        # Each loss's mean over every `loss_log_every` steps: {"step": the last of them, a loss's name: its mean}.
        self.loss_curve: list[dict] = []
        self.stopped = False
        self.chunk_ended = False
        self.last_step = 0
        self.kept_step: int | None = None
        self.batch_redrawn_equal: bool | None = None
        # What the mask of identical inputs left out since the last reading: wrong structures, pairs in a step.
        self.identical_counts = [0, 0]
        self.peak_decoder: PeakReconstructionHead | None = None

    # ---- the draw -------------------------------------------------------------------------------------------------

    def draw(self, data: _StepData, step: int) -> dict[str, torch.Tensor]:
        """Step `step`'s batch: the spectra, their true structures (places and catalogue places), the wrong
        structures and which are kept, and the structure-only examples. A function of (seed, step) alone."""
        config = self.training_config
        generator = step_generator(config.seed, step, self.device)
        simulated = config.simulated_examples if data.simulated is not None else 0
        measured = config.batch_size - simulated
        if data.draw_shares is None:
            picked = torch.randint(len(data.drawn_places), (measured,), device=self.device, generator=generator)
            offsets = (torch.rand(measured, device=self.device, generator=generator) * data.counts[picked]).long()
            spectra = data.by_structure[data.starts[picked] + offsets]
            true_places = data.drawn_places[picked]
        else:

            spectra = torch.multinomial(data.draw_shares, measured, replacement=True, generator=generator)
            true_places = data.spectrum_places[spectra]
        drawn_simulated: dict[str, torch.Tensor] = {}
        if simulated:

            # measured structures'.
            drawn_simulated = data.simulated.draw(simulated, generator)
            true_places = torch.cat([true_places, data.simulated_from + drawn_simulated["simulated_rows"]])
        wrong, kept = data.sampler.draw(true_places, generator)
        from_rows = (
            round(config.structure_only * config.structure_only_row_share) if len(data.structure_only_rows) else 0
        )
        structure_only = torch.cat(
            [
                _drawn(data.structure_only, config.structure_only - from_rows, generator),
                _drawn(data.structure_only_rows, from_rows, generator),
            ]
        )
        jitter = None
        if config.height_jitter > 0:
            jitter = torch.rand((*spectra.shape, data.peak_count), device=self.device, generator=generator)
        return {
            "spectra": spectra,
            "true_places": true_places,
            "true": data.true_ids[true_places],
            "wrong": wrong,
            "wrong_kept": kept,
            "structure_only": structure_only,
            "jitter": jitter,
            **drawn_simulated,
        }

    # ---- one step -------------------------------------------------------------------------------------------------

    def losses(
        self, network: RoundTripEncoderNetwork, data: _StepData, batch: dict, shares=None
    ) -> dict[str, torch.Tensor]:
        """Every loss of a step (section 2), each a scalar, and `total`, their weighted sum."""
        config, shape = self.training_config, self.network_config
        mzs, intensities, precursor_mzs, adducts = data.spectrum_inputs(batch["spectra"])
        if batch["jitter"] is not None:
            spread = math.log1p(config.height_jitter)
            intensities = intensities * torch.exp(0.5 * spread * (batch["jitter"] * 2.0 - 1.0))
        measured = len(batch["spectra"])
        if "simulated_rows" in batch:
            mzs = torch.cat([mzs, batch["simulated_mzs"].to(mzs.dtype)])
            intensities = torch.cat([intensities, batch["simulated_intensities"].to(intensities.dtype)])
            precursor_mzs = torch.cat([precursor_mzs, batch["simulated_precursor_mzs"].to(precursor_mzs.dtype)])
            adducts = torch.cat([adducts, batch["simulated_adducts"].to(adducts.dtype)])
        leg = network.fragment_leg
        reader = network.spectrum_side if leg is None else network.spectrum_side.forward_with_peaks
        inputs = (mzs, intensities, precursor_mzs, adducts)
        read = (
            checkpoint(reader, *inputs, use_reentrant=False, preserve_rng_state=True)
            if self.checkpoint_reader_activations
            else reader(*inputs)
        )
        if leg is not None:
            z, peak_vectors, peak_mzs, peak_heights, peak_padding = read
        else:
            z = read
        true, wrong, kept = batch["true"], batch["wrong"], batch["wrong_kept"]
        kept_wrong = wrong[kept]
        with_round_trip = config.round_trip_weight > 0
        parts = [true, kept_wrong, batch["structure_only"]] if with_round_trip else [true, kept_wrong]
        structures = torch.cat(parts)
        z_prime = network.structure_side(*data.structure_inputs(structures))
        rows = len(true)
        true_vectors = z_prime[:rows]
        wrong_vectors = torch.zeros((*wrong.shape, z_prime.shape[1]), device=self.device, dtype=z_prime.dtype)
        wrong_vectors[kept] = z_prime[rows : rows + len(kept_wrong)]
        temperature = shape.identity_temperature
        leg_terms = None
        if leg is not None:
            candidates = torch.cat([true[:, None], wrong], dim=1)
            slots = torch.cat([torch.ones_like(kept[:, :1]), kept], dim=1)
            # The leg reads the measured examples alone. A simulated spectrum is made of its own structure's fragments,
            # so the leg would explain it fully: its logits are the cosine's.
            explained, found_share = data.leg_shares(
                leg,
                (peak_mzs[:measured], peak_heights[:measured], peak_vectors[:measured], peak_padding[:measured]),
                adducts[:measured],
                candidates[:measured],
                slots[:measured],
            )
            leg_terms = leg.term(explained, found_share)
            if measured < len(true):
                leg_terms = torch.cat([leg_terms, leg_terms.new_zeros((len(true) - measured, leg_terms.shape[1]))])
        true_signatures = wrong_signatures = None
        if data.signatures is not None:
            true_signatures, wrong_signatures = data.signatures[true], data.signatures[wrong]
            self.identical_counts = [
                total + count
                for total, count in zip(
                    self.identical_counts, identical_inputs(kept, true, true_signatures, wrong_signatures), strict=True
                )
            ]
        found = {
            "identity": identity_loss(
                z, true_vectors, wrong_vectors, kept, true, temperature, leg_terms, true_signatures, wrong_signatures
            )
        }
        if self.peak_decoder is not None:
            source = batch["spectra"]
            target = source
            if data.peak_partners is not None:
                partner = data.peak_partners[source]
                has_partner = partner >= 0
                target = torch.where(has_partner, partner, source)
                found["peak_paired_share"] = has_partner.float().mean()
            target_mzs, target_heights, target_precursor, _ = data.spectrum_inputs(target)
            roots = fragment_histogram(target_mzs, target_heights, target_precursor)
            found["peak_reconstruction"] = peak_reconstruction_loss(
                self.peak_decoder(z), roots, config.peak_reconstruction_loss
            )

        true_bits = data.catalogue.dense_bits(true)
        bit_logits = network.fingerprint_head(z)
        true_shares = None if shares is None else shares(data.catalogue.formula_ids[true])
        found["fingerprint"] = fingerprint_loss(bit_logits, true_bits, true_shares, config.telling_weight)

        candidates = data.formula_candidates[data.catalogue.formula_ids[true]]
        candidates_kept = candidates >= 0
        candidate_counts = data.catalogue.formula_counts[candidates.clamp_min(0)]
        formula_vectors = network.structure_side.formula_leg(candidate_counts)
        found["formula"] = formula_loss(network.formula_head(z, formula_vectors), candidates_kept)

        if with_round_trip:
            # The structure round trip: the bits of every structure of the step; the formula of the true structures,
            # the structure-only examples and one kept wrong structure of each true structure.
            every_bits = data.catalogue.dense_bits(structures)
            round_trip = fingerprint_loss(network.fingerprint_head(z_prime), every_bits)
            first_kept = torch.where(kept.any(dim=1), kept.float().argmax(dim=1), -1)
            with_wrong = torch.nonzero(first_kept >= 0).flatten()
            place_in_kept = kept.long().cumsum(dim=1) - 1
            wrong_rows = rows + place_in_kept[with_wrong, first_kept[with_wrong]]
            only_rows = torch.arange(rows + len(kept_wrong), len(structures), device=self.device)
            formula_rows = torch.cat([torch.arange(rows, device=self.device), wrong_rows, only_rows])
            own = data.formula_candidates[data.catalogue.formula_ids[structures[formula_rows]]]
            own_vectors = network.structure_side.formula_leg(data.catalogue.formula_counts[own.clamp_min(0)])
            round_trip = round_trip + formula_loss(network.formula_head(z_prime[formula_rows], own_vectors), own >= 0)
            found["round_trip"] = round_trip

        if config.cycle_weight > 0:
            fixed = network.structure_side.fixed()
            fixed_vectors = fixed.formula_vectors(candidate_counts)
            fixed_logits = network.formula_head(z, fixed_vectors).masked_fill(~candidates_kept, float("-inf"))
            soft_formula = torch.einsum("rc,rcw->rw", torch.softmax(fixed_logits, dim=1), fixed_vectors)
            z_tilde = fixed.encode_soft(torch.sigmoid(bit_logits), soft_formula)
            found["cycle"] = cycle_loss(z_tilde, true_vectors, wrong_vectors, kept, true, temperature)

        others = min(config.critic_others, max(rows - 1, 0))
        shifts = torch.arange(1, others + 1, device=self.device)
        other_rows = (torch.arange(rows, device=self.device)[:, None] + shifts[None, :]) % max(rows, 1)
        in_step = torch.cat([torch.arange(rows, device=self.device)[:, None], other_rows], dim=1)
        z_fixed, true_fixed, wrong_fixed = z.detach(), true_vectors.detach(), wrong_vectors.detach()
        in_step_logits = network.critic(z_fixed[:, None, :], true_fixed[in_step])
        wrong_logits = network.critic(z_fixed[:, None, :], wrong_fixed)
        others_kept = true[other_rows] != true[:, None]
        found["critic"] = critic_loss(in_step_logits, wrong_logits, kept, others_kept)

        weights = {
            "identity": config.identity_weight,
            "fingerprint": config.fingerprint_weight,
            "formula": config.formula_weight,
            "round_trip": config.round_trip_weight,
            "cycle": config.cycle_weight,
            "critic": config.critic_weight,
            "peak_reconstruction": config.peak_reconstruction_weight,
        }
        found["total"] = sum(weight * found[name] for name, weight in weights.items() if name in found)
        return found

    # ---- the training ----------------------------------------------------------------------------------------------

    def train(
        self,
        rows: TrainingRows,
        spectra: TrainingSpectra,
        identity: dict,
        reader_state: dict[str, torch.Tensor] | None = None,
        formula_shares: Callable[[torch.Tensor], torch.Tensor] | None = None,
        structure_state: dict[str, torch.Tensor] | None = None,
        resume: bool = False,
        stop_after_minutes: float | None = None,
        others_waiting: Callable[[], bool] | None = None,
        stop_at: int | None = None,
        initial_state: dict[str, torch.Tensor] | None = None,
    ) -> tuple[RoundTripEncoderNetwork, list[dict]]:
        config = self.training_config
        self.stopped, self.chunk_ended, self.last_step, self.kept_step = False, False, 0, None
        self.loss_curve = []
        if (resume or stop_after_minutes is not None or stop_at is not None) and self.checkpoint_repository is None:
            raise ValueError("a run in chunks keeps checkpoints: give the trainer a checkpoint repository")
        if config.telling_weight > 0 and formula_shares is None:
            raise ValueError("a telling weight needs the formula bit shares")
        if config.cycle_weight > 0 and self.network_config.fragment_input:
            raise ValueError("a joint embedding trains without the cycle (--cycle-weight 0)")
        if config.fixed_structure_side != (structure_state is not None):
            raise ValueError("a fixed structure side needs the structure side's weights, and only it takes them")
        identity = {
            **identity,
            "network": self.network_config.model_dump(mode="json"),
            "training": config.model_dump(mode="json"),
            "spectra": len(spectra.structures),
        }
        if spectra.peak_partners is not None:
            partners = np.ascontiguousarray(spectra.peak_partners, dtype="<i8")
            identity["peak_partner_rows_sha256"] = hashlib.sha256(partners).hexdigest()
        if spectra.draw_shares is not None:
            shares = np.ascontiguousarray(spectra.draw_shares, dtype="<f8")
            identity["draw_shares_sha256"] = hashlib.sha256(shares).hexdigest()
        if spectra.simulated is not None:
            identity["simulated_sha256"] = simulated_identity(spectra.simulated)
        data = _StepData(
            rows, spectra, self.network_config, config, self.device, peak_arrays_on_cpu=self.peak_arrays_on_cpu
        )
        if not len(data.drawn_places):
            raise ValueError("no spectrum of a true structure to train on")
        sample_seed = config.seed if self.tuning_sample_seed is None else self.tuning_sample_seed
        readings = _Readings(rows, spectra, data, config, self.device, sample_seed)
        logger.info(
            "%d training spectra of %d true structures; %d tuning spectra read for the rival rate, %d panel "
            "structures for the same-formula rate; %d structure-only examples to draw from",
            data.training_spectra,
            len(data.drawn_places),
            readings.rival_spectra_count,
            readings.panel_count,
            len(data.structure_only),
        )
        torch.manual_seed(config.seed)
        network = RoundTripEncoderNetwork(self.network_config).to(self.device)
        self.prepare(network, reader_state, structure_state, initial_state)
        self.peak_decoder = None
        if config.peak_reconstruction_weight > 0:
            with torch.random.fork_rng(devices=[]):
                self.peak_decoder = PeakReconstructionHead(self.network_config.embedding_size).to(self.device)
        optimizer = self.optimizer(network)
        clipped = tuple(network.parameters())
        if self.peak_decoder is not None:
            clipped += tuple(self.peak_decoder.parameters())
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate_factor(step, config))
        measurements: list[dict] = []
        best_state, best_figure, best_step = None, None, None
        first_step = 1
        if resume:
            checkpoint = self._resumed(identity, network, optimizer, scheduler)
            measurements = checkpoint["measurements"]
            best_state, best_figure, best_step = (
                checkpoint["best_state"],
                checkpoint["best_figure"],
                checkpoint["best_step"],
            )
            first_step = checkpoint["step"] + 1
            self.loss_curve = list(checkpoint.get("loss_curve", []))
            logger.info("resumed at step %d of %d", first_step, config.steps)
        elif self.checkpoint_repository is not None and self.checkpoint_repository.exists():
            raise ValueError(
                f"{self.checkpoint_repository.directory} already holds a checkpoint: resume it or train under "
                "another name"
            )
        # (a2): a batch drawn again from (seed, step) is the same batch.
        once, again = self.draw(data, first_step), self.draw(data, first_step)
        self.batch_redrawn_equal = all(
            (once[key] is None and again[key] is None) or bool(torch.equal(once[key], again[key])) for key in once
        )
        logger.info("a batch drawn again from (seed, step) is the same batch: %s", self.batch_redrawn_equal)

        def measure(step: int) -> None:
            nonlocal best_state, best_figure, best_step
            measurement = {"step": step, **readings.measure(network), "batch_redrawn_equal": self.batch_redrawn_equal}
            if data.signatures is not None:
                measurement["identical_wrong"], measurement["identical_in_step"] = self.identical_counts
                self.identical_counts = [0, 0]
            measurements.append(measurement)
            figure = kept_figure(measurement)
            logger.info("step %d: %s", step, _measurement_text(measurement))
            if figure is not None and (best_figure is None or figure > best_figure + config.kept_margin):
                best_figure, best_step = figure, step
                best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
                logger.info("step %d kept: the mean of the cosine's tuning rates %.4f", step, figure)
                if self.checkpoint_repository is not None:
                    self.checkpoint_repository.save_kept({"state": best_state, "step": step, "figure": figure})

        def save_checkpoint(step: int) -> None:
            self.last_step = step
            auxiliary = {}
            if self.peak_decoder is not None:
                auxiliary["peak_decoder_state"] = {
                    key: value.detach().cpu().clone() for key, value in self.peak_decoder.state_dict().items()
                }
            self.checkpoint_repository.save(
                {
                    "identity": identity,
                    "step": step,
                    "network_state": {key: value.detach().cpu().clone() for key, value in network.state_dict().items()},
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "measurements": measurements,
                    "best_state": best_state,
                    "best_figure": best_figure,
                    "best_step": best_step,
                    "loss_curve": self.loss_curve,
                    **auxiliary,
                },
                step,
            )

        if first_step == 1:
            measure(0)
        terminated = {"flag": False}
        previous_handler = None
        if self.checkpoint_repository is not None:
            previous_handler = signal.signal(signal.SIGTERM, lambda *_: terminated.update(flag=True))
        chunk_started = last_saved = time.perf_counter()
        timed_from, totals = time.perf_counter(), {}
        # The losses summed since the loss curve's last point (a resumed run starts its window at its first step).
        window: dict[str, float] = {}
        try:
            step = first_step - 1
            last_step = config.steps if stop_at is None else min(stop_at, config.steps)
            for step in range(first_step, last_step + 1):
                network.train()
                torch.manual_seed(config.seed * STEP_SEED_STRIDE + step)
                batch = self.draw(data, step)
                found = self.losses(network, data, batch, formula_shares)
                optimizer.zero_grad(set_to_none=True)
                found["total"].backward()
                torch.nn.utils.clip_grad_norm_(clipped, config.gradient_clip)
                optimizer.step()
                scheduler.step()
                for key, value in found.items():
                    loss = float(value.detach())
                    totals[key] = totals.get(key, 0.0) + loss
                    window[key] = window.get(key, 0.0) + loss
                totals["steps"] = totals.get("steps", 0) + 1
                window["steps"] = window.get("steps", 0) + 1
                if self.loss_log_every and step % self.loss_log_every == 0:
                    point = {key: value / window["steps"] for key, value in window.items() if key != "steps"}
                    self.loss_curve.append({"step": step, **point})
                    logger.info(
                        "step %d: losses over the last %d steps: %s",
                        step,
                        window["steps"],
                        ", ".join(f"{key} {value:.4f}" for key, value in point.items()),
                    )
                    window = {}
                if step - first_step + 1 <= TIMED_STEPS and (step - first_step + 1) % TIMED_EVERY == 0:
                    peak = torch.cuda.max_memory_allocated() / 2**30 if self.device.type == "cuda" else 0.0
                    logger.info(
                        "step %d: %.3f s a step over the last %d, the card's peak memory %.2f GB",
                        step,
                        (time.perf_counter() - timed_from) / TIMED_EVERY,
                        TIMED_EVERY,
                        peak,
                    )
                    timed_from = time.perf_counter()
                if step % config.evaluate_every == 0 or step == config.steps:
                    logger.info(
                        "step %d: training losses %s",
                        step,
                        ", ".join(
                            f"{key} {value / totals['steps']:.4f}" for key, value in totals.items() if key != "steps"
                        ),
                    )
                    totals = {}
                    measure(step)
                if self.checkpoint_repository is None:
                    continue
                if step == config.steps:
                    # The last step's weights are the run's network: kept in a checkpoint too (section 12.3).
                    if config.keep == "last":
                        save_checkpoint(step)
                    continue
                asked = terminated["flag"] or self.checkpoint_repository.stop_requested()
                if asked or step == stop_at:
                    save_checkpoint(step)
                    logger.info("stopped at step %d (%s): checkpoint written", step, "asked" if asked else "--stop-at")
                    self.stopped = True
                    return network.eval(), measurements
                if (
                    stop_after_minutes is not None
                    and time.perf_counter() - chunk_started > 60 * stop_after_minutes
                    and step % WAITERS_EVERY == 0
                    and (others_waiting is None or others_waiting())
                ):
                    save_checkpoint(step)
                    logger.info("the chunk ends at step %d: checkpoint written", step)
                    self.stopped = self.chunk_ended = True
                    return network.eval(), measurements
                if (
                    step % config.checkpoint_every == 0
                    or time.perf_counter() - last_saved > 60 * config.checkpoint_minutes
                ):
                    save_checkpoint(step)
                    last_saved = time.perf_counter()
            self.last_step = step
        finally:
            if previous_handler is not None:
                signal.signal(signal.SIGTERM, previous_handler)
        if config.keep == "best" and best_state is not None:
            network.load_state_dict(best_state)
            self.kept_step = best_step
        else:
            self.kept_step = self.last_step
        return network.eval(), measurements

    def prepare(
        self,
        network: RoundTripEncoderNetwork,
        reader_state: dict[str, torch.Tensor] | None = None,
        structure_state: dict[str, torch.Tensor] | None = None,
        initial_state: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """The network's starting weights and which of them learn: every weight from `initial_state` (a fine-tune);
        E_s's reader from `reader_state`; E_c, D_fp and D_f from `structure_state`, then fixed; the reader fixed at a
        learning rate of 0 (section 12.4); the fragment leg fixed with `fixed_fragment_leg`."""
        if initial_state is not None:
            network.load_state_dict(initial_state)
        if self.training_config.fixed_fragment_leg:
            if network.fragment_leg is None:
                raise ValueError("a fixed fragment leg needs a network with the leg")
            for weight in network.fragment_leg.parameters():
                weight.requires_grad_(False)
        if reader_state is not None:
            network.spectrum_side.load_reader(reader_state)
        if structure_state is not None:
            load_structure_part(network, structure_state)
            for weight in network.structure_part_parameters():
                weight.requires_grad_(False)
        if self.training_config.learning_rate_reader == 0:
            for weight in network.reader_parameters():
                weight.requires_grad_(False)

    def optimizer(self, network: RoundTripEncoderNetwork) -> torch.optim.AdamW:
        """AdamW over the weights that learn: the reader's at its rate (left out when fixed), every other at the new
        weights' rate (a fixed structure side left out)."""
        config = self.training_config
        groups = []
        reader_weights = [weight for weight in network.reader_parameters() if weight.requires_grad]
        if reader_weights:
            groups.append({"params": reader_weights, "lr": config.learning_rate_reader})
        new_weights = [weight for weight in network.new_parameters() if weight.requires_grad]
        if self.peak_decoder is not None:
            new_weights.extend(self.peak_decoder.parameters())
        groups.append({"params": new_weights, "lr": config.learning_rate_new})
        return torch.optim.AdamW(groups, weight_decay=config.weight_decay)

    def _resumed(self, identity: dict, network, optimizer, scheduler) -> dict:
        checkpoint = self.checkpoint_repository.latest()
        if checkpoint is None:
            raise ValueError(f"no checkpoint to resume in {self.checkpoint_repository.directory}")
        stored = checkpoint["identity"]
        differences = sorted(key for key in identity.keys() | stored.keys() if stored.get(key) != identity.get(key))
        if differences:
            raise ValueError(f"the checkpoint was made with another {', '.join(differences)}: train under another name")
        self.checkpoint_repository.clear_stop()
        network.load_state_dict(checkpoint["network_state"])
        if self.peak_decoder is not None:
            if "peak_decoder_state" not in checkpoint:
                raise ValueError("peak reconstruction checkpoint is missing its training decoder")
            self.peak_decoder.load_state_dict(checkpoint["peak_decoder_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        return checkpoint


def load_structure_part(network: RoundTripEncoderNetwork, state: dict[str, torch.Tensor]) -> None:
    """E_c's, D_fp's and D_f's weights from another network's state (`STRUCTURE_PART_PREFIXES`): every one of them
    must be there and fit. Refused otherwise."""
    part = {key: value for key, value in state.items() if key.startswith(STRUCTURE_PART_PREFIXES)}
    own = {key for key in network.state_dict() if key.startswith(STRUCTURE_PART_PREFIXES)}
    if set(part) != own:
        raise ValueError(
            f"the structure side's weights do not fit: lacking {sorted(own - set(part))}, left over "
            f"{sorted(set(part) - own)}"
        )
    network.load_state_dict({**network.state_dict(), **part})


def _measurement_text(measurement: dict) -> str:
    return ", ".join(
        f"{key} {value:.4f}" if isinstance(value, float) else f"{key} {value}"
        for key, value in measurement.items()
        if key != "step"
    )


class _Readings:
    """The tuning readings of a training (section 9), on structures it never trains on. With extended rows also the
    tuning rival rate without spectra (section 12.3), and for a network with the fragment leg each rate of the whole
    score too (`..._whole`) and the leg's weights b1 and b2."""

    def __init__(
        self,
        rows: TrainingRows,
        spectra: TrainingSpectra,
        data: _StepData,
        config,
        device,
        sample_seed: int | None = None,
    ):
        """`sample_seed`: the seed the tuning spectra are drawn by; the run's own when None."""
        self.data = data
        self.device = device
        self.temperature: float | None = None
        sample_seed = config.seed if sample_seed is None else sample_seed
        structures = np.asarray(spectra.structures, dtype=np.int64)
        tuning_place_of = np.full(len(rows.catalogue), -1, dtype=np.int64)
        tuning_place_of[rows.tuning_ids] = np.arange(len(rows.tuning_ids))
        places = np.where(structures >= 0, tuning_place_of[np.maximum(structures, 0)], -1)
        generator = np.random.default_rng(sample_seed)
        has_rival = (rows.tuning_rivals >= 0).any(axis=1) if len(rows.tuning_rivals) else np.zeros(0, dtype=bool)
        with_rivals = np.flatnonzero(_of_tuning_structure(has_rival, places))
        if len(with_rivals) > config.tuning_rival_spectra:
            with_rivals = np.sort(generator.choice(with_rivals, config.tuning_rival_spectra, replace=False))
        self.rival_spectra = with_rivals
        self.rival_spectra_count = len(with_rivals)
        # Each read spectrum's group, for the readings by group (None: none is given).
        groups = None if spectra.reading_groups is None else np.asarray(spectra.reading_groups, dtype=object)
        self.rival_groups = None if groups is None else groups[with_rivals]
        self.plain_groups = None
        self.rival_structures = rows.tuning_ids[places[with_rivals]]
        self.rivals = rows.tuning_rivals[places[with_rivals]]
        # The swap control and the blind twin: each spectrum's z replaced by another molecule's of the same adduct
        # (`swapped_partners`); a spectrum with no such partner is left out of them.
        adducts = np.asarray(spectra.peak_arrays.adduct_codes)[with_rivals]
        self.swap = swapped_partners(adducts, self.rival_structures, generator)
        self.swapped = self.swap >= 0
        self.public = np.asarray(spectra.public, dtype=bool)[with_rivals]
        # The rivals without spectra: catalogue structures of the tuning structure's formula that are no true
        # structure. Their spectra are drawn by a generator of their own, so the readings above stay part 1's.
        self.plain_spectra = np.zeros(0, dtype=np.int64)
        if rows.tuning_rivals_without_spectra is not None:
            plain = rows.tuning_rivals_without_spectra
            has_plain = (plain >= 0).any(axis=1) if len(plain) else np.zeros(0, dtype=bool)
            chosen = np.flatnonzero(_of_tuning_structure(has_plain, places))
            if len(chosen) > config.tuning_rival_spectra:
                chosen = np.sort(
                    np.random.default_rng(sample_seed + 1).choice(chosen, config.tuning_rival_spectra, replace=False)
                )
            self.plain_spectra = chosen
            self.plain_structures = rows.tuning_ids[places[chosen]]
            self.plain_rivals = plain[places[chosen]]
            self.plain_groups = None if groups is None else groups[chosen]
        # The panel: up to PANEL_SPECTRA spectra of each panel structure.
        self.panel_spectra, self.panel_owner = [], []
        spectra_of: dict[int, list[int]] = {}
        for spectrum, structure in enumerate(structures):
            if structure >= 0:
                spectra_of.setdefault(int(structure), []).append(spectrum)
        self.panel = []
        for place, structure in enumerate(rows.panel_ids):
            found = spectra_of.get(int(structure), [])[:PANEL_SPECTRA]
            products = rows.panel_products[rows.panel_starts[place] : rows.panel_starts[place + 1]]
            if found and len(products):
                self.panel.append((int(structure), found, products))
        self.panel_count = len(self.panel)

    def _z(self, network: RoundTripEncoderNetwork, spectra: np.ndarray) -> torch.Tensor:
        found = []
        for start in range(0, len(spectra), READING_BATCH):
            chosen = torch.as_tensor(spectra[start : start + READING_BATCH], device=self.device)
            found.append(network.spectrum_side(*self.data.spectrum_inputs(chosen)))
        return torch.cat(found) if found else torch.zeros((0, network.config.embedding_size), device=self.device)

    def _z_prime(self, network: RoundTripEncoderNetwork, structures: np.ndarray) -> torch.Tensor:
        found = []
        for start in range(0, len(structures), 8 * READING_BATCH):
            chosen = torch.as_tensor(structures[start : start + 8 * READING_BATCH], device=self.device)
            found.append(network.structure_side(*self.data.structure_inputs(chosen)))
        return torch.cat(found) if found else torch.zeros((0, network.config.embedding_size), device=self.device)

    @torch.no_grad()
    def measure(self, network: RoundTripEncoderNetwork) -> dict:
        network.eval()
        self.temperature = network.config.identity_temperature
        found: dict = {}
        by_group: dict[str, dict] = {}
        if self.rival_spectra_count:
            found.update(self._rival_readings(network))
            _, whole, loss, rates = self._candidate_rates(
                network, self.rival_spectra, self.rival_structures, self.rivals
            )
            if whole is not None:
                found["tuning_rival_rate_whole"] = whole
            found["tuning_identity_loss"] = loss
            _add_group_rates(by_group, "rival_rate", rates, self.rival_groups)
        if len(self.plain_spectra):
            cosine, whole, loss, rates = self._candidate_rates(
                network, self.plain_spectra, self.plain_structures, self.plain_rivals
            )
            found["tuning_rival_rate_without_spectra"] = cosine
            if whole is not None:
                found["tuning_rival_rate_without_spectra_whole"] = whole
            found["tuning_identity_loss_without_spectra"] = loss
            _add_group_rates(by_group, "rival_rate_without_spectra", rates, self.plain_groups)
        if by_group:
            # The two tuning rates by the spectrum's group (its chemistry domain), by the network's own score: the
            # whole score with the fragment leg, the cosine without.
            found["tuning_by_group"] = by_group
        if network.fragment_leg is not None:
            found["leg_explained_weight"] = float(network.fragment_leg.explained_weight)
            found["leg_found_weight"] = float(network.fragment_leg.found_weight)
            if network.fragment_leg.two_bond_ion_weight is not None:
                found["leg_two_bond_bias"] = float(network.fragment_leg.two_bond_ion_weight.bias.mean())
        if self.panel_count:
            rates = []
            for structure, spectra, products in self.panel:
                z = self._z(network, np.asarray(spectra)).mean(dim=0)
                vectors = self._z_prime(network, np.concatenate([[structure], products]))
                rates.append(rival_rate((vectors @ z).cpu().numpy()))
            found["tuning_same_formula_rate"] = float(np.mean(rates))
        network.train()
        return found

    def _candidate_rates(
        self, network: RoundTripEncoderNetwork, spectra: np.ndarray, true_structures: np.ndarray, rivals: np.ndarray
    ) -> tuple[float | None, float | None, float | None, np.ndarray]:
        candidates = np.concatenate([true_structures[:, None], rivals], axis=1)
        distinct, inverse = np.unique(np.maximum(candidates, 0), return_inverse=True)
        vectors = self._z_prime(network, distinct)
        inverse = inverse.reshape(candidates.shape)
        leg = network.fragment_leg
        cosine_rates, whole_rates, losses = [], [], []
        for start in range(0, len(spectra), LEG_READING_BATCH):
            chosen = slice(start, start + LEG_READING_BATCH)
            inputs = self.data.spectrum_inputs(torch.as_tensor(spectra[chosen], device=self.device))
            kept = torch.as_tensor(rivals[chosen] >= 0, device=self.device)
            if leg is None:
                z = network.spectrum_side(*inputs)
            else:
                z, peak_vectors, peak_mzs, peak_heights, padding = network.spectrum_side.forward_with_peaks(*inputs)
            cosine = torch.einsum("rd,rcd->rc", z, vectors[torch.as_tensor(inverse[chosen], device=self.device)])
            cosine_rates.append(masked_rival_rates(cosine, kept))
            if leg is not None:
                slots = torch.cat([torch.ones_like(kept[:, :1]), kept], dim=1)
                places = torch.as_tensor(np.maximum(candidates[chosen], 0), device=self.device)
                explained, found = self.data.leg_shares(
                    leg, (peak_mzs, peak_heights, peak_vectors, padding), inputs[3], places, slots
                )
                whole = cosine / self.temperature + leg.term(explained, found)
                whole_rates.append(masked_rival_rates(whole, kept))
                losses.append(masked_group_losses(whole, kept))
            else:
                losses.append(masked_group_losses(cosine / self.temperature, kept))
        cosine_rate = _nan_mean(torch.cat(cosine_rates)) if cosine_rates else None
        whole_rate = _nan_mean(torch.cat(whole_rates)) if whole_rates else None
        own = whole_rates or cosine_rates
        rates = torch.cat(own).double().cpu().numpy() if own else np.zeros(0)
        return cosine_rate, whole_rate, (_nan_mean(torch.cat(losses)) if losses else None), rates

    def _rival_readings(self, network: RoundTripEncoderNetwork) -> dict:
        catalogue = self.data.catalogue
        z = self._z(network, self.rival_spectra)
        swapped = z[torch.as_tensor(np.maximum(self.swap, 0), device=self.device)]
        candidates = np.concatenate([self.rival_structures[:, None], self.rivals], axis=1)
        kept = torch.as_tensor(self.rivals >= 0, device=self.device)
        distinct, inverse = np.unique(np.maximum(candidates, 0), return_inverse=True)
        vectors = self._z_prime(network, distinct)[
            torch.as_tensor(inverse.reshape(candidates.shape), device=self.device)
        ]
        rates = {}
        for name, query in (("cosine", z), ("swap", swapped)):
            rates[name] = masked_rival_rates(torch.einsum("rd,rcd->rc", query, vectors), kept)
        for name, query in (("critic", z), ("blind", swapped)):
            logits = torch.cat(
                [
                    network.critic(query[start : start + 256, None, :], vectors[start : start + 256])
                    for start in range(0, len(query), 256)
                ]
            )
            rates[name] = masked_rival_rates(logits, kept)
        # A spectrum without another molecule's partner has no control.
        unswapped = torch.as_tensor(~self.swapped, device=self.device)
        for name in ("swap", "blind"):
            rates[name] = rates[name].masked_fill(unswapped, float("nan"))
        probabilities = torch.sigmoid(network.fingerprint_head(z))
        true = torch.as_tensor(self.rival_structures, device=self.device)
        true_bits = catalogue.dense_bits(true)
        shared = (probabilities * true_bits).sum(dim=1)
        tanimotos = shared / (probabilities.sum(dim=1) + true_bits.sum(dim=1) - shared).clamp_min(1e-9)
        separating = []
        for row in range(min(len(self.rival_spectra), SEPARATING_SPECTRA)):
            rival_ids = self.rivals[row][self.rivals[row] >= 0]
            rival_bits = catalogue.dense_bits(torch.as_tensor(rival_ids, device=self.device)).bool().cpu().numpy()
            rate = separating_bit_rate(
                probabilities[row].cpu().numpy(), true_bits[row].bool().cpu().numpy(), rival_bits
            )
            if rate is not None:
                separating.append(rate)
        formulas = self.data.formula_candidates[catalogue.formula_ids[true]]
        formula_vectors = network.structure_side.formula_leg(catalogue.formula_counts[formulas.clamp_min(0)])
        logits = network.formula_head(z, formula_vectors).masked_fill(formulas < 0, float("-inf"))
        first = (logits.argmax(dim=1) == 0).cpu().numpy()
        # E_c reads the formula: each structure's bits under another structure's formula.
        chosen = true[:FORMULA_CHECK_STRUCTURES]
        own = network.structure_side(*self.data.structure_inputs(chosen))
        other = network.structure_side(*self.data.structure_inputs(chosen, formula_from=chosen.roll(1)))
        differs = catalogue.formula_ids[chosen] != catalogue.formula_ids[chosen.roll(1)]
        cosines = (own * other).sum(dim=1)[differs].cpu().numpy()
        return {
            "tuning_rival_rate": _nan_mean(rates["cosine"]),
            "tuning_rival_rate_critic": _nan_mean(rates["critic"]),
            "swap_control": _nan_mean(rates["swap"]),
            "blind_twin": _nan_mean(rates["blind"]),
            "tuning_tanimoto": float(tanimotos.mean()),
            "separating_bit_rate": float(np.mean(separating)) if separating else None,
            "first_formula_public": float(first[self.public].mean()) if self.public.any() else None,
            "formula_check_cosine": float(cosines.mean()) if len(cosines) else None,
            "formula_check_under_0_99": float((cosines < 0.99).mean()) if len(cosines) else None,
        }


def _add_group_rates(by_group: dict[str, dict], name: str, rates: np.ndarray, groups: np.ndarray | None) -> None:
    """Each group's mean of `rates` (one a read spectrum, NaN left out) under `name`, with the spectra it is over
    (`name_spectra`), added to `by_group`; nothing without groups.

    Example: rates (1.0, 0.5, nan) of groups (a, a, b) give a: {name: 0.75, name_spectra: 2} and no entry for b."""
    if groups is None:
        return
    for group in sorted(set(groups.tolist())):
        own = rates[(groups == group) & ~np.isnan(rates)]
        if len(own):
            by_group.setdefault(str(group), {}).update({name: float(own.mean()), f"{name}_spectra": len(own)})


def _of_tuning_structure(flags: np.ndarray, places: np.ndarray) -> np.ndarray:
    """Which spectra are of a tuning structure (`places`: its place among the tuning structures, -1 for another
    spectrum) whose flag is set. Rows without tuning structures (`rows --everything`) flag none."""
    found = np.zeros(len(places), dtype=bool)
    own = places >= 0
    found[own] = flags[places[own]]
    return found


def _nan_mean(values: torch.Tensor) -> float | None:
    found = values[~torch.isnan(values)]
    return float(found.mean()) if len(found) else None
