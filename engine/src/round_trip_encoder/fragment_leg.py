
import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from src.chem.adduct import HYDROGEN
from src.chem.formula import smiles_formula
from src.chem.structure_fragments import CHARGE_CARRIER, structure_fragments, two_bond_structure_fragments
from src.round_trip_encoder.datamodels import RoundTripEncoderConfig
from src.round_trip_encoder.formula_counts import formula_counts, formula_exact_mass, neutral_formula
from src.spectra.peak_transformer import fourier_features, fourier_wavelengths

# Daltons a stored fragment mass unit is (`rows-extend` keeps them as `src.candidates.derivative_fragments` does).
FRAGMENT_MASS_UNIT = 1e-5
# Structures whose fragments the scorer keeps cut.
FRAGMENT_CACHE = 200_000
# Fragments whose ion weights a training computes at a time, each part computed again in the backward pass instead of
# keeping its hidden layers (a step of 512 spectra holds about 1.8 million fragments by one or two bonds).
ION_WEIGHTS_AT_A_TIME = 262_144


class FragmentLeg(nn.Module):
    """The leg's weights: the peaks' logit, the ions' weight, the adducts' vectors, b1 and b2."""

    def __init__(self, config: RoundTripEncoderConfig):
        super().__init__()
        reader = config.reader
        transformer = reader.peak_transformer
        self.tolerance_ppm = config.fragment_tolerance_ppm
        self.tolerance_floor = config.fragment_tolerance_floor
        self.peak_logit = nn.Linear(transformer.width, 1)
        nn.init.zeros_(self.peak_logit.weight)
        nn.init.zeros_(self.peak_logit.bias)
        self.adduct_vectors = nn.Embedding(len(reader.adducts), config.fragment_adduct_width)
        features = 2 * transformer.frequencies + 1 + config.fragment_adduct_width
        width = config.fragment_ion_width
        self.ion_weight = nn.Sequential(
            nn.Linear(features, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 2 * config.fragment_hydrogens + 1),
        )
        nn.init.zeros_(self.ion_weight[-1].weight)
        nn.init.constant_(self.ion_weight[-1].bias, config.fragment_ion_bias)
        self.explained_weight = nn.Parameter(torch.tensor(float(config.fragment_explained_weight)))
        self.found_weight = nn.Parameter(torch.tensor(float(config.fragment_found_weight)))
        carriers = [CHARGE_CARRIER.get(adduct, float("nan")) for adduct in reader.adducts]
        self.register_buffer("wavelengths", fourier_wavelengths(transformer), persistent=False)
        self.register_buffer("carriers", torch.tensor(carriers, dtype=torch.float64), persistent=False)
        shifts = torch.arange(-config.fragment_hydrogens, config.fragment_hydrogens + 1, dtype=torch.float64)
        self.register_buffer("hydrogen_shifts", shifts * HYDROGEN, persistent=False)
        # The two-bond fragments' ion weights: a head of their own on the ion weight's hidden layers (zero weights, a
        # low bias). Made without drawing from the generator, so that every other weight starts as the one-bond leg's
        # of the same seed; a one-bond leg has none, and its weights are part 1b's.
        self.two_bond_ion_weight: nn.Linear | None = None
        if config.fragment_bonds == 2:
            with torch.random.fork_rng(devices=[]):
                head = nn.Linear(width, 2 * config.fragment_hydrogens + 1)
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, config.fragment_two_bond_bias)
            self.two_bond_ion_weight = head

    def term(self, explained: torch.Tensor, found: torch.Tensor) -> torch.Tensor:
        """b1 e1 + b2 e2: what the leg adds to a candidate's logit."""
        return self.explained_weight * explained + self.found_weight * found

    def peak_weights(self, peak_heights: torch.Tensor, peak_vectors: torch.Tensor, is_padding: torch.Tensor):
        """a_p (spectra, peaks): r_p exp(w . u_p) over its sum; 0 for padding."""
        logits = self.peak_logit(peak_vectors).squeeze(-1).clamp(max=30.0)
        weights = peak_heights.float().masked_fill(is_padding, 0.0) * torch.exp(logits)
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)

    def ion_weights(
        self,
        adduct_codes: torch.Tensor,
        fragment_masses: torch.Tensor,
        fragment_kept: torch.Tensor,
        candidate_masses: torch.Tensor,
    ) -> torch.Tensor:
        """g (spectra, candidates, fragments, hydrogens), 0 where no fragment is kept: the network runs once a kept
        fragment and gives one logit for each hydrogen move."""
        where = fragment_kept.nonzero(as_tuple=True)
        masses = fragment_masses[where]
        whole = candidate_masses[where[0], where[1]]
        inputs = torch.cat(
            [
                fourier_features(whole - masses, self.wavelengths),
                (masses / whole).float()[:, None],
                self.adduct_vectors(adduct_codes[where[0]]),
            ],
            dim=-1,
        )
        weights = torch.sigmoid(self.ion_weight(inputs))
        shape = (*fragment_masses.shape, len(self.hydrogen_shifts))
        return torch.zeros(shape, dtype=weights.dtype, device=weights.device).index_put(where, weights)

    def forward(
        self,
        peak_mzs: torch.Tensor,
        peak_heights: torch.Tensor,
        peak_vectors: torch.Tensor,
        is_padding: torch.Tensor,
        adduct_codes: torch.Tensor,
        fragment_masses: torch.Tensor,
        fragment_kept: torch.Tensor,
        candidate_masses: torch.Tensor,
        with_fragments: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """e1 and e2 (spectra, candidates) of each spectrum's candidates."""
        spectra, candidates, fragments = fragment_masses.shape
        device = peak_mzs.device
        if fragments == 0 or spectra == 0 or candidates == 0:
            zeros = torch.zeros((spectra, candidates), device=device)
            if with_fragments:
                empty = torch.zeros((spectra, candidates, fragments), device=device)
                return zeros, zeros, empty, empty
            return zeros, zeros
        hydrogens = len(self.hydrogen_shifts)
        weights = self.peak_weights(peak_heights, peak_vectors, is_padding)
        ion_weight = self.ion_weights(adduct_codes, fragment_masses, fragment_kept, candidate_masses)
        carrier = self.carriers[adduct_codes]
        has_carrier = ~torch.isnan(carrier)
        ions = fragment_masses[..., None] + torch.nan_to_num(carrier)[:, None, None, None] + self.hydrogen_shifts
        ions = ions.masked_fill(~fragment_kept[..., None], torch.inf).reshape(spectra, candidates, -1)
        flat_weight = ion_weight.reshape(spectra, candidates, -1)
        mzs = peak_mzs.double().masked_fill(is_padding, torch.inf)
        # A padding peak sits at infinity and matches nothing: its tolerance is below 0.
        tolerance = torch.clamp(peak_mzs.double() * self.tolerance_ppm * 1e-6, min=self.tolerance_floor)
        tolerance = tolerance.masked_fill(is_padding, -1.0)

        # e1: for each peak, the larger weight of the two ions beside it, when within the tolerance.
        sorted_ions, order = ions.sort(dim=-1)
        sorted_weight = flat_weight.gather(-1, order)
        queries = mzs[:, None, :].expand(spectra, candidates, -1).contiguous()
        best = _best_neighbour(sorted_ions, sorted_weight, queries, tolerance[:, None, :])
        explained = (best * weights[:, None, :]).sum(dim=-1)

        # e2: for each ion, whether a peak lies beside it within that peak's tolerance.
        peaks = mzs[:, None, :].expand(spectra, candidates, -1).contiguous()
        peak_tolerance = tolerance[:, None, :].expand(spectra, candidates, -1)
        ion_found = _matched(peaks, peak_tolerance, ions).reshape(spectra, candidates, fragments, hydrogens)
        fragment_weight = ion_weight.max(dim=-1).values
        found_fragment = ion_found.any(dim=-1).to(fragment_weight.dtype)
        found = (fragment_weight * found_fragment).sum(dim=-1) / fragment_weight.sum(dim=-1).clamp_min(1e-12)
        keep = has_carrier[:, None].to(explained.dtype)
        if with_fragments:
            return explained * keep, found * keep, found_fragment * keep[..., None], fragment_weight
        return explained * keep, found * keep

    def forward_shared_candidates(
        self,
        peak_mzs: torch.Tensor,
        peak_weights_list: Sequence[torch.Tensor],
        is_padding: torch.Tensor,
        adduct_codes: torch.Tensor,
        fragment_masses: torch.Tensor,
        fragment_kept: torch.Tensor,
        candidate_masses: torch.Tensor,
        with_fragments: bool = False,
    ) -> tuple[list[torch.Tensor], ...]:
        """Bit-exact equivalent of `forward` when every spectrum scores the same `(candidates, fragments)` batch:
        computes `fourier_features` once across spectra, sorts candidate ions once per unique adduct, reuses the
        contiguous peak matrix across `e1` and `e2`, and accepts multiple `peak_weights` tensors so two-path encoders
        sharing `ion_weight` compute fragment matching once."""
        spectra = len(peak_mzs)
        candidates, fragments = fragment_masses.shape
        device = peak_mzs.device
        if fragments == 0 or spectra == 0 or candidates == 0:
            zeros = torch.zeros((spectra, candidates), device=device)
            explained_list = [zeros for _ in peak_weights_list]
            if with_fragments:
                empty = torch.zeros((spectra, candidates, fragments), device=device)
                return explained_list, zeros, empty, empty
            return explained_list, zeros
        hydrogens = len(self.hydrogen_shifts)
        where_c = fragment_kept.nonzero(as_tuple=True)
        kept_count = len(where_c[0])
        if kept_count == 0:
            ion_weight = torch.zeros((spectra, candidates, fragments, hydrogens), dtype=torch.float32, device=device)
        else:
            masses_c = fragment_masses[where_c]
            whole_c = candidate_masses[where_c[0]]
            fourier_c = fourier_features(whole_c - masses_c, self.wavelengths)
            ratio_c = (masses_c / whole_c).float()[:, None]
            adduct_emb = self.adduct_vectors(adduct_codes)
            if spectra == 1:
                inputs = torch.cat([fourier_c, ratio_c, adduct_emb.expand(kept_count, -1)], dim=-1)
            else:
                inputs = torch.cat(
                    [
                        fourier_c.repeat(spectra, 1),
                        ratio_c.repeat(spectra, 1),
                        adduct_emb.repeat_interleave(kept_count, dim=0),
                    ],
                    dim=-1,
                )
            weights_flat = torch.sigmoid(self.ion_weight(inputs))
            ion_weight = torch.zeros(
                (spectra, candidates, fragments, hydrogens), dtype=weights_flat.dtype, device=device
            )
            ion_weight[:, where_c[0], where_c[1], :] = weights_flat.view(spectra, kept_count, hydrogens)

        unique_adducts, inverse = torch.unique(adduct_codes, return_inverse=True)
        u_carriers = self.carriers[unique_adducts]
        has_carrier = ~torch.isnan(self.carriers[adduct_codes])
        ions_u = (
            fragment_masses[None, :, :, None] + torch.nan_to_num(u_carriers)[:, None, None, None] + self.hydrogen_shifts
        )
        ions_u = ions_u.masked_fill(~fragment_kept[None, :, :, None], torch.inf).reshape(
            len(unique_adducts), candidates, -1
        )
        sorted_ions_u, order_u = ions_u.sort(dim=-1)
        if len(unique_adducts) == 1 and spectra == 1:
            ions = ions_u
            sorted_ions = sorted_ions_u
            order = order_u
        else:
            ions = ions_u[inverse]
            sorted_ions = sorted_ions_u[inverse]
            order = order_u[inverse]
        sorted_weight = ion_weight.reshape(spectra, candidates, -1).gather(-1, order)

        mzs = peak_mzs.double().masked_fill(is_padding, torch.inf)
        tolerance = torch.clamp(peak_mzs.double() * self.tolerance_ppm * 1e-6, min=self.tolerance_floor)
        tolerance = tolerance.masked_fill(is_padding, -1.0)
        queries = mzs[:, None, :].expand(spectra, candidates, -1).contiguous()
        best = _best_neighbour(sorted_ions, sorted_weight, queries, tolerance[:, None, :])
        keep = has_carrier[:, None].to(best.dtype)
        explained_list = [(best * weights[:, None, :]).sum(dim=-1) * keep for weights in peak_weights_list]

        peak_tolerance = tolerance[:, None, :].expand(spectra, candidates, -1)
        ion_found = _matched(queries, peak_tolerance, ions).reshape(spectra, candidates, fragments, hydrogens)
        fragment_weight = ion_weight.max(dim=-1).values
        found_fragment = ion_found.any(dim=-1).to(fragment_weight.dtype)
        found = ((fragment_weight * found_fragment).sum(dim=-1) / fragment_weight.sum(dim=-1).clamp_min(1e-12)) * keep
        if with_fragments:
            return explained_list, found, found_fragment * keep[..., None], fragment_weight
        return explained_list, found

    def flat_ion_weights(
        self,
        adduct_codes: torch.Tensor,
        fragment_masses: torch.Tensor,
        candidate_masses: torch.Tensor,
        fragment_bonds: torch.Tensor,
    ) -> torch.Tensor:
        """g (fragments, hydrogens) of flat fragments, each with its spectrum's adduct code, its candidate's mass and
        its bonds: a one-bond fragment's by `ion_weight`, a two-bond fragment's by the two-bond head on the same hidden
        layers. With gradients on, the parts are computed again in the backward pass instead of being kept."""
        two_bonds = fragment_bonds == 2
        found = []
        for start in range(0, len(fragment_masses), ION_WEIGHTS_AT_A_TIME):
            part = slice(start, start + ION_WEIGHTS_AT_A_TIME)
            arguments = (adduct_codes[part], fragment_masses[part], candidate_masses[part], two_bonds[part])
            if torch.is_grad_enabled():
                found.append(checkpoint(self._ion_weight_part, *arguments, use_reentrant=False))
            else:
                found.append(self._ion_weight_part(*arguments))
        if not found:
            return torch.zeros((0, len(self.hydrogen_shifts)), device=fragment_masses.device)
        return torch.cat(found)

    def _ion_weight_part(
        self, adduct_codes: torch.Tensor, masses: torch.Tensor, whole: torch.Tensor, two_bonds: torch.Tensor
    ) -> torch.Tensor:
        inputs = torch.cat(
            [
                fourier_features(whole - masses, self.wavelengths),
                (masses / whole).float()[:, None],
                self.adduct_vectors(adduct_codes),
            ],
            dim=-1,
        )
        hidden = self.ion_weight[:-1](inputs)
        logits = self.ion_weight[-1](hidden)
        if self.two_bond_ion_weight is not None:
            logits = torch.where(two_bonds[:, None], self.two_bond_ion_weight(hidden), logits)
        return torch.sigmoid(logits)

    def forward_flat(
        self,
        peak_mzs: torch.Tensor,
        peak_heights: torch.Tensor,
        peak_vectors: torch.Tensor,
        is_padding: torch.Tensor,
        adduct_codes: torch.Tensor,
        row_spectra: torch.Tensor,
        row_masses: torch.Tensor,
        fragment_rows: torch.Tensor,
        fragment_masses: torch.Tensor,
        fragment_bonds: torch.Tensor,
        ion_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """e1 and e2 (rows) of flat lists: what `forward` gives, without padding a candidate's fragments to the most         any candidate holds (the two-bond leg's way: a step's fragments number 1.8 million)."""
        rows = len(row_spectra)
        device = peak_mzs.device
        if rows == 0 or len(fragment_masses) == 0:
            zeros = torch.zeros(rows, device=device)
            return zeros, zeros
        hydrogens = len(self.hydrogen_shifts)
        weights = self.peak_weights(peak_heights, peak_vectors, is_padding)
        fragment_spectra = row_spectra[fragment_rows]
        if ion_weight is None:
            ion_weight = self.flat_ion_weights(
                adduct_codes[fragment_spectra], fragment_masses, row_masses[fragment_rows], fragment_bonds
            )
        carrier = self.carriers[adduct_codes]
        has_carrier = ~torch.isnan(carrier)
        ions = fragment_masses[:, None] + torch.nan_to_num(carrier)[fragment_spectra][:, None] + self.hydrogen_shifts
        tolerance = torch.clamp(peak_mzs.double() * self.tolerance_ppm * 1e-6, min=self.tolerance_floor)
        # A padding peak matches nothing: its tolerance is below 0.
        tolerance = tolerance.masked_fill(is_padding, -1.0)
        mzs = peak_mzs.double().masked_fill(is_padding, 0.0)
        span = 2.0 ** math.ceil(math.log2(max(float(ions.max()), float(mzs.max()), 0.0) + 2.0))

        # e1: for each row's peak, the larger weight of the two ions of its row beside it, when within the tolerance.
        ion_rows = fragment_rows[:, None].expand(-1, hydrogens).reshape(-1)
        flat_ions = ions.reshape(-1)
        ion_keys, order = (flat_ions + ion_rows.double() * span).sort()
        own_rows = torch.arange(rows, device=device)[:, None]
        row_mzs = mzs[row_spectra]
        best = _best_flat_neighbour(
            ion_keys,
            flat_ions[order],
            ion_rows[order],
            ion_weight.reshape(-1)[order],
            row_mzs + own_rows.double() * span,
            row_mzs,
            own_rows,
            tolerance[row_spectra],
        )
        explained = (best * weights[row_spectra]).sum(dim=-1)

        # e2: for each ion, whether a peak of its spectrum lies beside it within that peak's tolerance.
        spectra, peaks = mzs.shape
        peak_spectra = torch.arange(spectra, device=device)[:, None].expand(-1, peaks)
        # Padding goes last within its spectrum: above every mass, below the next spectrum's.
        peak_keys, peak_order = (
            (torch.where(is_padding, span - 1.0, mzs) + peak_spectra.double() * span).reshape(-1).sort()
        )
        ion_spectra = fragment_spectra[:, None].expand(-1, hydrogens)
        ion_found = _found_flat(
            peak_keys,
            mzs.reshape(-1)[peak_order],
            peak_spectra.reshape(-1)[peak_order],
            tolerance.reshape(-1)[peak_order],
            ions + ion_spectra.double() * span,
            ions,
            ion_spectra,
        )
        fragment_weight = ion_weight.max(dim=-1).values
        found_fragment = ion_found.any(dim=-1).to(fragment_weight.dtype)
        empty = torch.zeros(rows, dtype=fragment_weight.dtype, device=device)
        numerator = empty.index_add(0, fragment_rows, fragment_weight * found_fragment)
        found = numerator / empty.index_add(0, fragment_rows, fragment_weight).clamp_min(1e-12)
        keep = has_carrier[row_spectra].to(explained.dtype)
        return explained * keep, found * keep


def _best_flat_neighbour(
    sorted_keys: torch.Tensor,
    sorted_values: torch.Tensor,
    sorted_rows: torch.Tensor,
    sorted_weight: torch.Tensor,
    query_keys: torch.Tensor,
    query_values: torch.Tensor,
    query_rows: torch.Tensor,
    tolerance: torch.Tensor,
) -> torch.Tensor:
    """For each query (any shape): the larger weight of its two neighbours in the flat sorted list that are of its row
    and lie within `tolerance` of it, 0 without one (`_best_neighbour` on one list for every row)."""
    count = len(sorted_keys)
    position = torch.searchsorted(sorted_keys, query_keys)
    right = position.clamp(max=count - 1)
    left = (position - 1).clamp(min=0)
    right_match = (sorted_rows[right] == query_rows) & ((sorted_values[right] - query_values).abs() <= tolerance)
    left_match = (
        (sorted_rows[left] == query_rows) & ((query_values - sorted_values[left]).abs() <= tolerance) & (position > 0)
    )
    zero = torch.zeros((), dtype=sorted_weight.dtype, device=sorted_weight.device)
    return torch.maximum(
        torch.where(right_match, sorted_weight[right], zero), torch.where(left_match, sorted_weight[left], zero)
    )


def _found_flat(
    peak_keys: torch.Tensor,
    sorted_peaks: torch.Tensor,
    peak_spectra: torch.Tensor,
    peak_tolerance: torch.Tensor,
    ion_keys: torch.Tensor,
    ions: torch.Tensor,
    ion_spectra: torch.Tensor,
) -> torch.Tensor:
    """For each ion (any shape): whether one of its two neighbours in the flat sorted peaks is of its spectrum and lies
    within that peak's tolerance of it (`_matched` on one list for every spectrum)."""
    count = len(peak_keys)
    position = torch.searchsorted(peak_keys, ion_keys)
    right = position.clamp(max=count - 1)
    left = (position - 1).clamp(min=0)
    right_match = (peak_spectra[right] == ion_spectra) & ((sorted_peaks[right] - ions).abs() <= peak_tolerance[right])
    left_match = (
        (peak_spectra[left] == ion_spectra)
        & ((ions - sorted_peaks[left]).abs() <= peak_tolerance[left])
        & (position > 0)
    )
    return right_match | left_match


def _best_neighbour(
    sorted_ions: torch.Tensor, sorted_weight: torch.Tensor, queries: torch.Tensor, tolerance: torch.Tensor
) -> torch.Tensor:
    """For each query (…, queries): the larger weight of its two neighbours in `sorted_ions` (…, ions) that lie within
    `tolerance` of it, 0 without one."""
    count = sorted_ions.shape[-1]
    position = torch.searchsorted(sorted_ions, queries)
    right = position.clamp(max=count - 1)
    left = (position - 1).clamp(min=0)
    right_match = (sorted_ions.gather(-1, right) - queries).abs() <= tolerance
    left_match = ((queries - sorted_ions.gather(-1, left)).abs() <= tolerance) & (position > 0)
    zero = torch.zeros((), dtype=sorted_weight.dtype, device=sorted_weight.device)
    return torch.maximum(
        torch.where(right_match, sorted_weight.gather(-1, right), zero),
        torch.where(left_match, sorted_weight.gather(-1, left), zero),
    )


def _matched(sorted_peaks: torch.Tensor, peak_tolerance: torch.Tensor, ions: torch.Tensor) -> torch.Tensor:
    """For each ion (…, ions): whether one of its two neighbours in `sorted_peaks` (…, peaks; padding at infinity)
    lies within that peak's tolerance of it."""
    count = sorted_peaks.shape[-1]
    position = torch.searchsorted(sorted_peaks, ions)
    right = position.clamp(max=count - 1)
    left = (position - 1).clamp(min=0)
    right_match = (sorted_peaks.gather(-1, right) - ions).abs() <= peak_tolerance.gather(-1, right)
    left_match = ((ions - sorted_peaks.gather(-1, left)).abs() <= peak_tolerance.gather(-1, left)) & (position > 0)
    return (right_match | left_match) & torch.isfinite(ions)


def _stored_masses(fragment_masses: np.ndarray) -> np.ndarray:
    masses = np.asarray(fragment_masses)
    if len(masses) and int(masses.max()) >= 2**31:
        raise ValueError("a fragment mass over 21,474 Da does not fit the leg's store")
    return masses.astype(np.int32)


class FragmentCatalogue:
    """The catalogue's one-bond fragments on `device` (from `rows-extend`), and each structure's mass; for a two-bond
    leg also its two-bond fragments (from `rows-two-bonds`)."""

    def __init__(
        self,
        fragment_starts: np.ndarray,
        fragment_masses: np.ndarray,
        exact_masses: np.ndarray,
        device: torch.device,
        two_bond_starts: np.ndarray | None = None,
        two_bond_masses: np.ndarray | None = None,
    ):
        self.device = device
        self.starts = torch.as_tensor(np.asarray(fragment_starts, dtype=np.int64), device=device)
        self.masses = torch.as_tensor(_stored_masses(fragment_masses), device=device)
        self.exact_masses = torch.as_tensor(np.array(exact_masses, dtype=np.float64), device=device)
        self.two_bond: tuple[torch.Tensor, torch.Tensor] | None = None
        if two_bond_starts is not None and two_bond_masses is not None:
            if len(two_bond_starts) != len(fragment_starts):
                raise ValueError("the two-bond fragments are not the catalogue's: another count of structures")
            self.two_bond = (
                torch.as_tensor(np.asarray(two_bond_starts, dtype=np.int64), device=device),
                torch.as_tensor(_stored_masses(two_bond_masses), device=device),
            )

    def flat(self, structures: torch.Tensor, kept: torch.Tensor | None = None):
        """For `structures` (catalogue places, any shape), each one a row in their flat order: each fragment's row, its
        mass (Da, float64) and its bonds (int8: 1, or 2 for the two-bond masses), every one-bond fragment first; and
        each row's structure mass. A slot not `kept` holds none.

        Example: structures [[5, 9]] with 3 and 2 one-bond masses and 4 and 0 two-bond ones give rows 0, 0, 0, 1, 1,
        0, 0, 0, 0 with bonds 1, 1, 1, 1, 1, 2, 2, 2, 2."""
        places = structures.reshape(-1)
        keep = None if kept is None else kept.reshape(-1)
        parts = [(1, self.starts, self.masses)]
        if self.two_bond is not None:
            parts.append((2, *self.two_bond))
        rows, masses, bonds = [], [], []
        every_row = torch.arange(len(places), device=self.device)
        for bond_count, starts, stored in parts:
            first = starts[places]
            counts = starts[places + 1] - first
            if keep is not None:
                counts = counts * keep
            row = torch.repeat_interleave(every_row, counts)
            within = torch.arange(len(row), device=self.device) - (torch.cumsum(counts, 0) - counts)[row]
            rows.append(row)
            if len(stored):
                masses.append(stored[first[row] + within].double() * FRAGMENT_MASS_UNIT)
            else:
                masses.append(torch.zeros(len(row), dtype=torch.float64, device=self.device))
            bonds.append(torch.full((len(row),), bond_count, dtype=torch.int8, device=self.device))
        return torch.cat(rows), torch.cat(masses), torch.cat(bonds), self.exact_masses[places]

    def padded(self, structures: torch.Tensor, kept: torch.Tensor | None = None):
        """For `structures` (catalogue places, any shape): their fragment masses (*shape, fragments; Da, float64)
        padded to the most fragments among them, which are kept (a slot not `kept` keeps none), and each one's mass."""
        starts = self.starts[structures]
        counts = self.starts[structures + 1] - starts
        if kept is not None:
            counts = counts * kept
        width = int(counts.max()) if counts.numel() else 0
        within = torch.arange(width, device=self.device)
        fragment_kept = within < counts[..., None]
        places = (starts[..., None] + within).clamp(max=max(len(self.masses) - 1, 0))
        if len(self.masses):
            masses = self.masses[places].double() * FRAGMENT_MASS_UNIT
        else:
            masses = torch.zeros(places.shape, dtype=torch.float64, device=self.device)
        return masses.masked_fill(~fragment_kept, 0.0), fragment_kept, self.exact_masses[structures]


@lru_cache(maxsize=65_536)
def formula_mass(formula: str) -> float:
    """Exact mass of a neutral formula text, matching `candidate_mass` bit-for-bit without re-parsing SMILES."""
    text = neutral_formula(formula)
    counts = formula_counts(text) if text else None
    return float(formula_exact_mass(counts, text)) if counts is not None else float("nan")


@lru_cache(maxsize=FRAGMENT_CACHE)
def candidate_mass(smiles: str) -> float:
    """A structure's neutral formula's exact mass, as the training rows hold it (the leg's M); NaN for a structure
    RDKit cannot read."""
    return formula_mass(smiles_formula(smiles) or "")


@lru_cache(maxsize=FRAGMENT_CACHE)
def one_bond_fragments(smiles: str) -> tuple[np.ndarray, float]:
    """A structure's one-bond fragment masses (Da, increasing, the whole structure left out) and its neutral formula's
    exact mass, as the training rows hold them; no fragment and NaN for a structure RDKit cannot read."""
    mass = candidate_mass(smiles)
    found = structure_fragments(smiles, 1)
    if found is None or not np.isfinite(mass):
        return np.zeros(0), float("nan")
    masses, costs = found
    kept = np.rint(masses[costs > 0] / FRAGMENT_MASS_UNIT) * FRAGMENT_MASS_UNIT
    return kept, float(mass)


@lru_cache(maxsize=FRAGMENT_CACHE)
def two_bond_fragments(smiles: str) -> tuple[np.ndarray, float, np.ndarray]:
    """A structure's fragment masses by one or two broken bonds (Da, the whole structure left out), its neutral     formula's exact mass, and each fragment's bonds (int8, 1 or 2: the fewest that cut it out)."""
    mass = candidate_mass(smiles)
    found = two_bond_structure_fragments(smiles)
    if found is None or not np.isfinite(mass):
        return np.zeros(0), float("nan"), np.zeros(0, dtype=np.int8)
    masses, costs = found
    kept = costs > 0
    return np.rint(masses[kept] / FRAGMENT_MASS_UNIT) * FRAGMENT_MASS_UNIT, float(mass), costs[kept].astype(np.int8)


def stored_two_bond_fragments(
    smiles: str, stored_masses: np.ndarray, stored_costs: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray]:
    """`two_bond_fragments` from a store's masses by one or two bonds (uint32 in `FRAGMENT_MASS_UNIT`, the whole
    structure left out, with their costs: `union-b2`) in place of cutting them again."""
    mass = candidate_mass(smiles)
    if not np.isfinite(mass):
        return np.zeros(0), float("nan"), np.zeros(0, dtype=np.int8)
    return (
        np.asarray(stored_masses, dtype=np.float64) * FRAGMENT_MASS_UNIT,
        mass,
        np.asarray(stored_costs, dtype=np.int8),
    )


def stored_one_bond_fragments(
    smiles: str, stored_masses: np.ndarray, *, mass: float | None = None
) -> tuple[np.ndarray, float]:
    """`one_bond_fragments` from a store's one-bond masses (uint32 in `FRAGMENT_MASS_UNIT`, the whole structure left
    out: `vt0-b1`, `pubchem-b1`) in place of cutting them again. When `mass` is supplied (from `formula_mass` of an
    already-parsed formula), avoids re-parsing `smiles` with RDKit."""
    resolved = candidate_mass(smiles) if mass is None else mass
    if not np.isfinite(resolved):
        return np.zeros(0), float("nan")
    return np.asarray(stored_masses, dtype=np.float64) * FRAGMENT_MASS_UNIT, resolved


def padded_fragments(
    structures: Sequence[str], device: torch.device, fragment_sets: Sequence[tuple[np.ndarray, float]] | None = None
):
    """`FragmentCatalogue.padded` for structures given as SMILES: masses (structures, fragments), kept, masses.
    `fragment_sets`: each structure's one-bond masses (Da) and its mass, read from a store; cut here when None."""
    found = list(fragment_sets) if fragment_sets is not None else [one_bond_fragments(s) for s in structures]
    width = max((len(masses) for masses, _ in found), default=0)
    masses = np.zeros((len(found), width))
    kept = np.zeros((len(found), width), dtype=bool)
    for row, (fragment_masses, _) in enumerate(found):
        masses[row, : len(fragment_masses)] = fragment_masses
        kept[row, : len(fragment_masses)] = True
    whole = np.array([mass if np.isfinite(mass) else 0.0 for _, mass in found])
    return (
        torch.as_tensor(masses, dtype=torch.float64, device=device),
        torch.as_tensor(kept, device=device),
        torch.as_tensor(whole, dtype=torch.float64, device=device),
    )


def flat_fragments(
    structures: Sequence[str],
    device: torch.device,
    fragment_sets: Sequence[tuple[np.ndarray, float, np.ndarray]] | None = None,
):
    """For structures given as SMILES, a two-bond leg's flat input: each fragment's structure (its place in
    `structures`), its mass (Da) and its bonds, and each structure's mass (0 for one RDKit cannot read).
    `fragment_sets`: each structure's masses, mass and bonds from a store (`stored_two_bond_fragments`); cut here by
    one and two bonds when None."""
    found = list(fragment_sets) if fragment_sets is not None else [two_bond_fragments(s) for s in structures]
    if any(len(entry) != 3 for entry in found):
        raise ValueError("a two-bond leg reads each fragment's bonds: give (masses, mass, bonds) a structure")
    counts = [len(masses) for masses, _, _ in found]
    owners = np.repeat(np.arange(len(found)), counts)
    masses = np.concatenate([masses for masses, _, _ in found]) if found else np.zeros(0)
    bonds = np.concatenate([bonds for _, _, bonds in found]) if found else np.zeros(0, dtype=np.int8)
    whole = np.array([mass if np.isfinite(mass) else 0.0 for _, mass, _ in found])
    return (
        torch.as_tensor(owners, dtype=torch.long, device=device),
        torch.as_tensor(masses, dtype=torch.float64, device=device),
        torch.as_tensor(bonds.astype(np.int8), device=device),
        torch.as_tensor(whole, dtype=torch.float64, device=device),
    )
