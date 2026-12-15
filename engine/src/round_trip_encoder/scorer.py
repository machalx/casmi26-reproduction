
from collections.abc import Iterator, Sequence

import numpy as np
import torch

from src.chem.fingerprint import StructureFingerprinter
from src.chem.formula import smiles_formula
from src.round_trip_encoder.datamodels import SpectrumAggregation, SpectrumParts
from src.round_trip_encoder.formula_counts import FORMULA_COLUMNS, formula_counts
from src.round_trip_encoder.fragment_leg import flat_fragments, padded_fragments
from src.round_trip_encoder.network import RoundTripEncoderNetwork
from src.round_trip_encoder.spectra_aggregation import merged_peaks
from src.spectra.datamodels import Spectrum
from src.spectra.fragment_peaks import FULL_WEIGHT_PEAKS, fragment_peak_count, peak_weights
from src.spectra.peak_arrays import spectrum_peak_arrays
from src.towers.base import BaseStructureScorer

# Structures read through E_c at a time, and candidates whose fragments the leg matches at a time.
STRUCTURES_AT_A_TIME = 8192
LEG_CANDIDATES_AT_A_TIME = 256
# The ways a scorer itself reads a molecule's spectra together; every other way is a reading of `spectrum_parts`.
SCORER_AGGREGATIONS = (SpectrumAggregation.MEAN, SpectrumAggregation.PEAK_WEIGHTED)


def _over_spectra(values: torch.Tensor, weights: np.ndarray | None) -> np.ndarray:
    """`values` (spectra, candidates) made one number a candidate: the plain mean over the spectra, in float32 as the
    score has always been computed, or with `weights` (one a spectrum, summing to 1) the weighted mean in float64."""
    if weights is None:
        return values.mean(dim=0).double().cpu().numpy()
    return weights @ values.double().cpu().numpy()


def _same_module_state(first: torch.nn.Module, second: torch.nn.Module) -> bool:
    """True when two modules have identical parameter and buffer keys and bit-exact tensors."""
    first_params = dict(first.named_parameters())
    second_params = dict(second.named_parameters())
    if first_params.keys() != second_params.keys():
        return False
    if not all(torch.equal(first_params[k], second_params[k]) for k in first_params):
        return False
    first_buffers = dict(first.named_buffers())
    second_buffers = dict(second.named_buffers())
    if first_buffers.keys() != second_buffers.keys():
        return False
    return all(torch.equal(first_buffers[k], second_buffers[k]) for k in first_buffers)


def same_structure_side(first: object, second: object) -> bool:
    """True when two `RoundTripScorer` instances share bit-exact `E_c` (`structure_side`) weights and input config."""
    if not (isinstance(first, RoundTripScorer) and isinstance(second, RoundTripScorer)):
        return False
    if first.device != second.device:
        return False
    c1, c2 = first.network.config, second.network.config
    if (
        c1.embedding_size != c2.embedding_size
        or c1.fingerprint_size != c2.fingerprint_size
        or c1.reader.fingerprint_radius != c2.reader.fingerprint_radius
        or c1.fragment_input != c2.fragment_input
        or c1.structure_side != c2.structure_side
    ):
        return False
    return _same_module_state(first.network.structure_side, second.network.structure_side)


def same_fragment_leg(first: object, second: object) -> bool:
    """True when two `RoundTripScorer` instances share bit-exact one-bond fragment matching (same peak selection,
    adduct codes, tolerances, ion-weight network, carriers and hydrogen shifts) so `forward_shared_candidates` can
    compute ion weights and peak matching once for both."""
    if not (isinstance(first, RoundTripScorer) and isinstance(second, RoundTripScorer)):
        return False
    if not (first.has_leg and second.has_leg and first.fragment_bonds == 1 and second.fragment_bonds == 1):
        return False
    if first.device != second.device:
        return False
    r1, r2 = first.network.config.reader, second.network.config.reader
    if r1.adducts != r2.adducts or r1.preprocessing != r2.preprocessing or r1.peak_transformer != r2.peak_transformer:
        return False
    leg1, leg2 = first.network.fragment_leg, second.network.fragment_leg
    if leg1 is None or leg2 is None:
        return False
    if leg1.tolerance_ppm != leg2.tolerance_ppm or leg1.tolerance_floor != leg2.tolerance_floor:
        return False
    return (
        _same_module_state(leg1.adduct_vectors, leg2.adduct_vectors)
        and _same_module_state(leg1.ion_weight, leg2.ion_weight)
        and torch.equal(leg1.wavelengths, leg2.wavelengths)
        and torch.equal(leg1.carriers, leg2.carriers)
        and torch.equal(leg1.hydrogen_shifts, leg2.hydrogen_shifts)
    )


class RoundTripScorer(BaseStructureScorer):
    """The cosine of a spectrum's z and a structure's z', averaged over the molecule's spectra."""

    def __init__(
        self,
        structure_fingerprinter: StructureFingerprinter,
        network: RoundTripEncoderNetwork,
        device: torch.device,
        with_leg: bool = True,
        aggregation: SpectrumAggregation = SpectrumAggregation.MEAN,
    ):
        """`with_leg`: False reads a network with the fragment leg by its cosine alone (the rows' reading "without the
        leg", section 12.7). `aggregation`: how `scores` reads a molecule's spectra together, the plain mean or the
        peak weight (`SCORER_AGGREGATIONS`)."""
        if aggregation not in SCORER_AGGREGATIONS:
            raise ValueError(
                f"a round-trip scorer reads a molecule's spectra by {[way.value for way in SCORER_AGGREGATIONS]}, not "
                f"by {aggregation.value!r}: the other ways are read from spectrum_parts"
            )
        size = network.config.fingerprint_size
        if (
            structure_fingerprinter.size != size
            or structure_fingerprinter.radius != network.config.reader.fingerprint_radius
        ):
            raise ValueError(f"the round-trip encoder reads Morgan bits of radius 2 and {size} bits")
        self.structure_fingerprinter = structure_fingerprinter
        self.network = network.to(device).eval()
        self.device = device
        self.adducts = frozenset(network.config.reader.adducts)
        self.with_leg = with_leg
        self.aggregation = aggregation

    @property
    def has_leg(self) -> bool:
        return self.with_leg and self.network.fragment_leg is not None

    @property
    def fragment_bonds(self) -> int:
        """The bonds broken that the leg's fragments are cut by: 1 (part 1b) or 2. A store's fragment sets for a
        two-bond leg carry each fragment's bonds: (masses, mass, bonds)."""
        return self.network.config.fragment_bonds

    def spectrum_weights(self, spectra: Sequence[Spectrum]) -> np.ndarray | None:
        if self.aggregation == SpectrumAggregation.MEAN:
            return None
        counts = [fragment_peak_count(s.precursor_mz, s.mzs) for s in spectra if s.adduct in self.adducts]
        weights = peak_weights(counts, FULL_WEIGHT_PEAKS)
        return weights if len(weights) and np.ptp(weights) > 0 else None

    def _spectrum_inputs(self, spectra: Sequence[Spectrum]) -> tuple[torch.Tensor, ...] | None:
        readable = [spectrum for spectrum in spectra if spectrum.adduct in self.adducts]
        if not readable:
            return None
        arrays = spectrum_peak_arrays(readable, self.network.config.reader)
        return (
            torch.as_tensor(arrays.mzs, device=self.device),
            torch.as_tensor(arrays.intensities, device=self.device),
            torch.as_tensor(arrays.precursor_mzs, device=self.device),
            torch.as_tensor(arrays.adduct_codes, device=self.device),
        )

    def spectrum_vectors(self, spectra: Sequence[Spectrum]) -> torch.Tensor | None:
        """z of each spectrum of the reader's adducts; None without one."""
        inputs = self._spectrum_inputs(spectra)
        if inputs is None:
            return None
        with torch.no_grad():
            return self.network.spectrum_side(*inputs)

    def spectrum_peaks(self, spectra: Sequence[Spectrum]) -> tuple[torch.Tensor, ...] | None:
        """For each spectrum of the reader's adducts: z, the reader's peak vectors, m/z, heights and padding, and the
        adduct codes (`SpectrumSide.forward_with_peaks`); None without one."""
        inputs = self._spectrum_inputs(spectra)
        if inputs is None:
            return None
        with torch.no_grad():
            return (*self.network.spectrum_side.forward_with_peaks(*inputs), inputs[3])

    def leg_terms(
        self,
        peaks: tuple[torch.Tensor, ...],
        structures: Sequence[str],
        fragment_sets: Sequence[tuple[np.ndarray, float]] | None = None,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """The fragment leg's term b1 e1 + b2 e2 of each structure, the mean over the spectra of `peaks`
        (`spectrum_peaks`), or with `weights` (one a spectrum, `spectrum_weights`) their weighted mean.
        `fragment_sets`: each structure's one-bond masses (Da) and mass from a store (`stored_one_bond_fragments`; for
        a two-bond leg its masses, mass and bonds, `stored_two_bond_fragments`); cut from the SMILES when None."""
        leg = self.network.fragment_leg
        found = [
            _over_spectra(leg.term(explained, share), weights)
            for explained, share in self._leg_shares(peaks, structures, fragment_sets)
        ]
        return np.concatenate(found) if found else np.zeros(0)

    def _leg_shares(
        self,
        peaks: tuple[torch.Tensor, ...],
        structures: Sequence[str],
        fragment_sets: Sequence[tuple] | None,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """e1 and e2 (spectra, candidates) of each spectrum of `peaks` alone, a part of `LEG_CANDIDATES_AT_A_TIME`
        candidates at a time."""
        if self.fragment_bonds == 2:
            yield from self._two_bond_leg_shares(peaks, structures, fragment_sets)
            return
        _, vectors, mzs, heights, padding, adducts = peaks
        leg = self.network.fragment_leg
        with torch.no_grad():
            peak_weights = leg.peak_weights(heights, vectors, padding)
            for start in range(0, len(structures), LEG_CANDIDATES_AT_A_TIME):
                chosen = structures[start : start + LEG_CANDIDATES_AT_A_TIME]
                stored = None if fragment_sets is None else fragment_sets[start : start + LEG_CANDIDATES_AT_A_TIME]
                masses, kept, whole = padded_fragments(chosen, self.device, stored)
                explained_list, found = leg.forward_shared_candidates(
                    mzs, (peak_weights,), padding, adducts, masses, kept, whole
                )
                yield explained_list[0], found

    def leg_terms_shared_pair(
        self,
        peaks: tuple[torch.Tensor, ...],
        other: "RoundTripScorer",
        other_peaks: tuple[torch.Tensor, ...],
        structures: Sequence[str],
        fragment_sets: Sequence[tuple[np.ndarray, float]] | None = None,
        weights: np.ndarray | None = None,
        other_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute `leg_terms` for `self` and `other` in one fragment-matching pass when
        `same_fragment_leg(self, other)` is True, bit-exact to calling `leg_terms` on each scorer separately."""
        _, vectors1, mzs, heights, padding, adducts = peaks
        _, vectors2, _, heights2, padding2, _ = other_peaks
        leg1, leg2 = self.network.fragment_leg, other.network.fragment_leg
        found1: list[np.ndarray] = []
        found2: list[np.ndarray] = []
        with torch.no_grad():
            pw1 = leg1.peak_weights(heights, vectors1, padding)
            pw2 = leg2.peak_weights(heights2, vectors2, padding2)
            for start in range(0, len(structures), LEG_CANDIDATES_AT_A_TIME):
                chosen = structures[start : start + LEG_CANDIDATES_AT_A_TIME]
                stored = None if fragment_sets is None else fragment_sets[start : start + LEG_CANDIDATES_AT_A_TIME]
                masses, kept, whole = padded_fragments(chosen, self.device, stored)
                (explained1, explained2), share = leg1.forward_shared_candidates(
                    mzs, (pw1, pw2), padding, adducts, masses, kept, whole
                )
                found1.append(_over_spectra(leg1.term(explained1, share), weights))
                found2.append(_over_spectra(leg2.term(explained2, share), other_weights))
        if not found1:
            empty = np.zeros(0)
            return empty, empty.copy()
        return np.concatenate(found1), np.concatenate(found2)

    def _one_bond_shares_with_union(
        self,
        peaks: tuple[torch.Tensor, ...],
        structures: Sequence[str],
        fragment_sets: Sequence[tuple] | None,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """`_leg_shares` of a one-bond leg, and beside e1 and e2 each spectrum's e2 over the fragments found in any
        spectrum of `peaks` (each spectrum's ions with its own adduct's carrier), weighted by this spectrum's G_f."""
        _, vectors, mzs, heights, padding, adducts = peaks
        leg = self.network.fragment_leg
        spectra = len(mzs)
        has_carrier = (~torch.isnan(leg.carriers[adducts]))[:, None]
        with torch.no_grad():
            peak_weights = leg.peak_weights(heights, vectors, padding)
            for start in range(0, len(structures), LEG_CANDIDATES_AT_A_TIME):
                chosen = structures[start : start + LEG_CANDIDATES_AT_A_TIME]
                stored = None if fragment_sets is None else fragment_sets[start : start + LEG_CANDIDATES_AT_A_TIME]
                masses, kept, whole = padded_fragments(chosen, self.device, stored)
                explained_list, share, marks, weights = leg.forward_shared_candidates(
                    mzs, (peak_weights,), padding, adducts, masses, kept, whole, with_fragments=True
                )
                found_anywhere = marks.amax(dim=0, keepdim=True) if spectra else marks
                union = (weights * found_anywhere).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1e-12)
                yield explained_list[0], share, union * has_carrier.to(union.dtype)

    def _two_bond_leg_shares(
        self,
        peaks: tuple[torch.Tensor, ...],
        structures: Sequence[str],
        fragment_sets: Sequence[tuple[np.ndarray, float, np.ndarray]] | None,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """`_leg_shares` of a two-bond leg, on flat lists: row s x C + c is spectrum s and candidate c of a part of C.
        The ion weights read a fragment and the adduct alone, so they are computed once for the spectra of one
        adduct."""
        _, vectors, mzs, heights, padding, adducts = peaks
        leg = self.network.fragment_leg
        spectra = len(mzs)
        with torch.no_grad():
            for start in range(0, len(structures), LEG_CANDIDATES_AT_A_TIME):
                chosen = structures[start : start + LEG_CANDIDATES_AT_A_TIME]
                stored = None if fragment_sets is None else fragment_sets[start : start + LEG_CANDIDATES_AT_A_TIME]
                owners, masses, bonds, whole = flat_fragments(chosen, self.device, stored)
                count = len(chosen)
                weights = torch.zeros((spectra, len(masses), len(leg.hydrogen_shifts)), device=self.device)
                for adduct in adducts.unique():
                    weights[adducts == adduct] = leg.flat_ion_weights(
                        adduct.expand(len(masses)), masses, whole[owners], bonds
                    )
                shifts = torch.arange(spectra, device=self.device)[:, None] * count
                explained, share = leg.forward_flat(
                    mzs,
                    heights,
                    vectors,
                    padding,
                    adducts,
                    torch.arange(spectra, device=self.device).repeat_interleave(count),
                    whole.repeat(spectra),
                    (owners[None, :] + shifts).reshape(-1),
                    masses.repeat(spectra),
                    bonds.repeat(spectra),
                    weights.reshape(-1, len(leg.hydrogen_shifts)),
                )
                yield explained.reshape(spectra, count), share.reshape(spectra, count)

    def spectrum_parts(
        self,
        spectra: Sequence[Spectrum],
        structures: Sequence[str],
        fragment_sets: Sequence[tuple] | None = None,
    ) -> SpectrumParts | None:
        """The structures scored under each readable spectrum alone, and for a network with the leg also on the
        merged peaks of each adduct's spectra (`merged_peaks`) and, for a one-bond leg, each spectrum's e2 over the
        fragments found in any of the molecule's spectra: what every `SpectrumAggregation` is computed from
        (`aggregated_scores`; `MEAN` is `scores`). None without a readable spectrum. `fragment_sets` as for
        `leg_terms`."""
        readable = [spectrum for spectrum in spectra if spectrum.adduct in self.adducts]
        if not readable:
            return None
        peaks = self.spectrum_peaks(readable) if self.has_leg else None
        z = peaks[0] if peaks is not None else self.spectrum_vectors(readable)
        count = len(structures)
        cosines = self.structure_vectors(structures, fragment_sets) @ z.T if count else z.new_zeros((0, len(z)))
        found = {
            "cosines": cosines,
            "temperature": self.network.config.identity_temperature,
            "mean_vector_length": 1.0 if len(z) == 1 else float(z.mean(dim=0).norm()),
            "fragment_peaks": tuple(fragment_peak_count(s.precursor_mz, s.mzs) for s in readable),
        }
        if peaks is None:
            return SpectrumParts(**found)
        merged, groups = merged_peaks(peaks)
        leg = self.network.fragment_leg
        one_bond = self.fragment_bonds == 1
        for prefix, source in (("", peaks), ("merged_", merged)):
            with_union = one_bond and not prefix
            shares = list(
                self._one_bond_shares_with_union(source, structures, fragment_sets)
                if with_union
                else self._leg_shares(source, structures, fragment_sets)
            )
            empty = z.new_zeros((len(source[2]), 0))
            found[f"{prefix}explained"] = torch.cat([part[0] for part in shares], dim=1) if shares else empty
            found[f"{prefix}found"] = torch.cat([part[1] for part in shares], dim=1) if shares else empty
            if with_union:
                found["union_found_all"] = torch.cat([part[2] for part in shares], dim=1) if shares else empty
        return SpectrumParts(
            **found,
            adduct_groups=tuple(groups.tolist()),
            explained_weight=leg.explained_weight.detach(),
            found_weight=leg.found_weight.detach(),
        )

    def score_parts(
        self,
        spectra: Sequence[Spectrum],
        structures: Sequence[str],
        fragment_sets: Sequence[tuple[np.ndarray, float]] | None = None,
        formulas: Sequence[str | None] | None = None,
        *,
        candidate_vectors: torch.Tensor | None = None,
        precomputed_on_bits: Sequence[np.ndarray | None] | None = None,
    ) -> dict[str, np.ndarray]:
        """The mean cosine (`cosine`) and, for a network with the leg, the leg's mean term (`leg`) and the whole         score (`whole`: the cosine over the identity temperature plus the leg)."""
        if self.has_leg:
            peaks = self.spectrum_peaks(spectra)
            z = None if peaks is None else peaks[0]
        else:
            peaks, z = None, self.spectrum_vectors(spectra)
        if z is None:
            empty = np.full(len(structures), np.nan)
            return {"cosine": empty, **({"leg": empty, "whole": empty} if self.has_leg else {})}
        if not structures:
            return {"cosine": np.zeros(0), **({"leg": np.zeros(0), "whole": np.zeros(0)} if self.has_leg else {})}
        weights = self.spectrum_weights(spectra)
        vectors = (
            self.structure_vectors(structures, fragment_sets, formulas, precomputed_on_bits=precomputed_on_bits)
            if candidate_vectors is None
            else candidate_vectors
        )
        cosines = vectors @ z.T
        if weights is None:
            cosine = cosines.mean(dim=1).double().cpu().numpy()
        else:
            cosine = cosines.double().cpu().numpy() @ weights
        if not self.has_leg:
            return {"cosine": cosine}
        leg = self.leg_terms(peaks, structures, fragment_sets, weights)
        return {"cosine": cosine, "leg": leg, "whole": cosine / self.network.config.identity_temperature + leg}

    def structure_vectors(
        self,
        structures: Sequence[str],
        fragment_sets: Sequence[tuple[np.ndarray, float]] | None = None,
        formulas: Sequence[str | None] | None = None,
        *,
        precomputed_on_bits: Sequence[np.ndarray | None] | None = None,
    ) -> torch.Tensor:
        """z' of each structure; a structure RDKit can't read or whose formula has no counts gets a vector of NaN."""
        if precomputed_on_bits is not None:
            on_bits = list(precomputed_on_bits)
            written = [smiles_formula(smiles) for smiles in structures] if formulas is None else list(formulas)
        elif formulas is None:
            on_bits, written = self.structure_fingerprinter.on_bits_and_formulas(list(structures))
        else:
            on_bits = self.structure_fingerprinter.on_bits(list(structures))
            written = list(formulas)
        counts = [formula_counts(formula or "") for formula in written]
        vectors = torch.full((len(structures), self.network.config.embedding_size), float("nan"), device=self.device)
        readable = [
            i
            for i, (bits, found) in enumerate(zip(on_bits, counts, strict=True))
            if bits is not None and found is not None
        ]
        with torch.no_grad():
            for start in range(0, len(readable), STRUCTURES_AT_A_TIME):
                chosen = readable[start : start + STRUCTURES_AT_A_TIME]
                lengths = torch.as_tensor([len(on_bits[i]) for i in chosen], device=self.device)
                flat = torch.as_tensor(
                    np.concatenate([on_bits[i] for i in chosen]).astype(np.int64), device=self.device
                )
                offsets = torch.zeros_like(lengths)
                offsets[1:] = lengths.cumsum(0)[:-1]
                formula = torch.as_tensor(
                    np.stack([counts[i] for i in chosen]).reshape(-1, FORMULA_COLUMNS), device=self.device
                )
                fragments = None
                if self.network.config.fragment_input:
                    stored = None if fragment_sets is None else [fragment_sets[i] for i in chosen]
                    fragments = padded_fragments([structures[i] for i in chosen], self.device, stored)
                vectors[torch.as_tensor(chosen, device=self.device)] = self.network.structure_side(
                    flat, offsets, lengths, formula, fragments
                )
        return vectors

    def scores(
        self,
        spectra: Sequence[Spectrum],
        structures: Sequence[str],
        fragment_sets: Sequence[tuple[np.ndarray, float]] | None = None,
        formulas: Sequence[str | None] | None = None,
    ) -> np.ndarray:
        """The network's whole score: the mean cosine, or for a network with the leg the cosine over the identity
        temperature plus the leg (an order equal to the cosine's for a network without one). `formulas`: each
        structure's formula read in place of its own."""
        parts = self.score_parts(spectra, structures, fragment_sets, formulas)
        return parts["whole"] if self.has_leg else parts["cosine"]


class RoundTripCriticScorer(BaseStructureScorer):
    """The cosine's first `critic_depth` candidates ordered again by the critic (section 1.5, use 1)."""

    def __init__(self, cosine_scorer: RoundTripScorer, critic_depth: int = 1024):
        self.cosine_scorer = cosine_scorer
        self.critic_depth = critic_depth

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        z = self.cosine_scorer.spectrum_vectors(spectra)
        if z is None:
            return np.full(len(structures), np.nan)
        if not structures:
            return np.zeros(0)
        vectors = self.cosine_scorer.structure_vectors(structures)
        cosines = (vectors @ z.T).mean(dim=1).double().cpu().numpy()
        filled = np.where(np.isnan(cosines), -np.inf, cosines)
        first = np.argsort(-filled, kind="stable")[: self.critic_depth]
        network = self.cosine_scorer.network
        with torch.no_grad():
            chosen = vectors[torch.as_tensor(first, device=vectors.device)]
            critic = network.critic(z[None, :, :], chosen[:, None, :]).mean(dim=1).double().cpu().numpy()
        # The critic's candidates above every other: their critic logit plus the gap that lifts them over the rest.
        scores = np.where(np.isnan(cosines), np.nan, cosines - 1e6)
        scores[first] = np.where(np.isnan(cosines[first]), np.nan, critic)
        return scores


class MeanRoundTripScorer(BaseStructureScorer):
    """Equal-weight ensemble over compatible `RoundTripScorer` members (averaging scalar similarities/logits)."""

    def __init__(self, members: Sequence[RoundTripScorer]):
        if len(members) < 2:
            raise ValueError("MeanRoundTripScorer requires at least two members")
        first = members[0]
        for member in members[1:]:
            if member.has_leg != first.has_leg:
                raise ValueError("ensemble members must match has_leg")
            if member.has_leg and member.fragment_bonds != first.fragment_bonds:
                raise ValueError("ensemble members must match fragment_bonds")
            if member.aggregation != first.aggregation:
                raise ValueError("ensemble members must match spectrum aggregation")
            if (
                member.structure_fingerprinter.radius != first.structure_fingerprinter.radius
                or member.structure_fingerprinter.size != first.structure_fingerprinter.size
            ):
                raise ValueError("ensemble members must share Morgan fingerprint shape")
        self.members = tuple(members)
        self.primary = first
        self.structure_fingerprinter = first.structure_fingerprinter
        self.adducts = frozenset().union(*(m.adducts for m in self.members))
        self.has_leg = first.has_leg
        self.fragment_bonds = first.fragment_bonds
        self.aggregation = first.aggregation
        self.device = first.device

    @staticmethod
    def _mean_finite(arrays: Sequence[np.ndarray]) -> np.ndarray:
        stacked = np.stack(arrays, axis=0)
        finite = np.isfinite(stacked)
        counts = finite.sum(axis=0)
        out = np.full(stacked.shape[1], np.nan, dtype=np.float64)
        np.divide(np.where(finite, stacked, 0.0).sum(axis=0), counts, out=out, where=counts > 0)
        return out

    def score_parts(
        self,
        spectra: Sequence[Spectrum],
        structures: Sequence[str],
        fragment_sets: Sequence[tuple[np.ndarray, float]] | None = None,
        formulas: Sequence[str | None] | None = None,
        *,
        precomputed_on_bits: Sequence[np.ndarray | None] | None = None,
    ) -> dict[str, np.ndarray]:
        """Average `cosine`, `leg`, and `whole` elementwise across ensemble members, sharing Morgan bits."""
        on_bits = precomputed_on_bits
        resolved_formulas = formulas
        if on_bits is None and structures:
            if resolved_formulas is None:
                on_bits, resolved_formulas = self.structure_fingerprinter.on_bits_and_formulas(list(structures))
            else:
                on_bits = self.structure_fingerprinter.on_bits(list(structures))
        parts_list = [
            member.score_parts(spectra, structures, fragment_sets, resolved_formulas, precomputed_on_bits=on_bits)
            for member in self.members
        ]
        keys = ("cosine", "leg", "whole") if self.has_leg else ("cosine",)
        return {key: self._mean_finite([parts[key] for parts in parts_list]) for key in keys}

    def scores(
        self,
        spectra: Sequence[Spectrum],
        structures: Sequence[str],
        fragment_sets: Sequence[tuple[np.ndarray, float]] | None = None,
        formulas: Sequence[str | None] | None = None,
    ) -> np.ndarray:
        """Mean finite whole score (or cosine when `has_leg` is False) across ensemble members."""
        parts = self.score_parts(spectra, structures, fragment_sets, formulas)
        return parts["whole"] if self.has_leg else parts["cosine"]

    def cosine_scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray | None:
        """Mean finite cosine similarity across ensemble members, computing Morgan bits once."""
        if any(m.network.config.fragment_input for m in self.members):
            return None
        if not structures:
            return np.zeros(0, dtype=np.float64)
        on_bits, formulas = self.structure_fingerprinter.on_bits_and_formulas(list(structures))
        per_member = []
        for member in self.members:
            z = member.spectrum_vectors(spectra)
            if z is None:
                per_member.append(np.full(len(structures), np.nan, dtype=np.float64))
                continue
            vectors = member.structure_vectors(structures, formulas=formulas, precomputed_on_bits=on_bits)
            weights = member.spectrum_weights(spectra)
            cosines = vectors @ z.T
            arr = (
                cosines.mean(dim=1).double().cpu().numpy()
                if weights is None
                else cosines.double().cpu().numpy() @ weights
            )
            per_member.append(np.asarray(arr, dtype=np.float64))
        return self._mean_finite(per_member)
