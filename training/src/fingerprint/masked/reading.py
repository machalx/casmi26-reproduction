
from collections.abc import Sequence
from enum import StrEnum

import numpy as np
import torch

from src.fingerprint.base import BaseFingerprintPredictor, BaseMeasurementReader
from src.fingerprint.masked.network import MaskedFingerprintNetwork, PeakMemory
from src.fingerprint.masked.shown_bits import fixed_orders, half_shown, shown_mask
from src.spectra.datamodels import Spectrum
from src.spectra.peak_arrays import spectrum_peak_arrays

# Reading 2's halves: how many, and the seed of their orders.
READING_HALVES = 4
READING_SEED = 0
# Reading 3: the bits of the stream, filled in over this many rounds.
STREAM_PLACES = 128
STREAM_ROUNDS = 4
# Rows the network reads at a time in reading 2.
ROWS_AT_A_TIME = 4096
# A probability is kept within this of 0 and 1 before its logarithm is taken.
SMALLEST_PROBABILITY = 1e-6


def spectrum_memory(network: MaskedFingerprintNetwork, spectra: Sequence[Spectrum], device: torch.device) -> PeakMemory:
    """The memory of `spectra` (one row each), read once by the peak transformer."""
    config = network.config.network
    arrays = spectrum_peak_arrays(spectra, config)
    return network.peak_memory(
        torch.as_tensor(arrays.mzs, device=device),
        torch.as_tensor(arrays.intensities, device=device),
        torch.as_tensor(arrays.precursor_mzs, device=device),
        torch.as_tensor(arrays.adduct_codes, device=device),
        torch.as_tensor(arrays.conditions, dtype=torch.float32, device=device) if config.collision_energy else None,
    )


def log_likelihoods(probabilities: torch.Tensor, bits: torch.Tensor, counted: torch.Tensor) -> torch.Tensor:
    """Each row's log-likelihood of `bits` under `probabilities` over the positions `counted` (rows,), in float64."""
    kept = probabilities.double().clamp(SMALLEST_PROBABILITY, 1.0 - SMALLEST_PROBABILITY)
    terms = torch.where(bits, kept.log(), (1.0 - kept).log())
    return (terms * counted).sum(dim=1)


class MaskedFingerprintPredictor(BaseFingerprintPredictor):
    """Reading 1: the masked network's probabilities with no bit shown, one row a spectrum."""

    def __init__(self, network: MaskedFingerprintNetwork, device: torch.device):
        self.network = network.to(device).eval()
        self.device = device
        self.fingerprint_radius = network.config.network.fingerprint_radius
        self.fingerprint_size = network.config.network.fingerprint_size

    def predict(self, spectra: Sequence[Spectrum], formula: np.ndarray | None = None) -> np.ndarray:
        if not spectra:
            return np.zeros((0, self.fingerprint_size))
        with torch.no_grad():
            memory = spectrum_memory(self.network, spectra, self.device)
            nothing = torch.full((len(memory), 0), -1, dtype=torch.long, device=self.device)
            logits = self.network.logits(memory, nothing)
        return torch.sigmoid(logits).double().cpu().numpy()


class MaskedCandidateScorer:
    """Reading 2: each candidate's score with the spectrum and without it (the no-spectrum token)."""

    def __init__(
        self,
        network: MaskedFingerprintNetwork,
        device: torch.device,
        halves: int = READING_HALVES,
        seed: int = READING_SEED,
    ):
        self.network = network.to(device).eval()
        self.device = device
        self.fingerprint_size = network.config.network.fingerprint_size
        self.places = torch.as_tensor(fixed_orders(halves, self.fingerprint_size, seed), device=device)
        # The last parts, kept with the very spectra and bits they were read of: a molecule is read under several
        # names and modes.
        self._last: tuple[list[Spectrum], bytes, tuple[np.ndarray, np.ndarray]] | None = None

    def parts(self, spectra: Sequence[Spectrum], candidate_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each row of `candidate_bits` (candidates, bits; bool), the mean over the halves of the log-likelihood
        of its bits not shown, with `spectra` (the mean of their probabilities) and with the no-spectrum token. With
        no spectrum the first is NaN."""
        candidate_bits = np.asarray(candidate_bits, dtype=bool)
        bits_key = np.packbits(candidate_bits).tobytes() + str(candidate_bits.shape).encode("ascii")
        if self._last is not None:
            last_spectra, last_key, last_parts = self._last
            same = len(last_spectra) == len(spectra) and all(a is b for a, b in zip(last_spectra, spectra, strict=True))
            if same and last_key == bits_key:
                return last_parts
        found = self._parts(list(spectra), candidate_bits)
        self._last = (list(spectra), bits_key, found)
        return found

    def _parts(self, spectra: list[Spectrum], candidate_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        count, halves = len(candidate_bits), len(self.places)
        if count == 0:
            return np.zeros(0), np.zeros(0)
        bits = torch.as_tensor(np.asarray(candidate_bits, dtype=bool), device=self.device)
        shown = [half_shown(bits, self.places[half]) for half in range(halves)]
        width = max(positions.shape[1] for positions in shown)
        shown_positions = torch.cat(
            [torch.nn.functional.pad(positions, (0, width - positions.shape[1]), value=-1) for positions in shown]
        )
        targets = bits.repeat(halves, 1)
        counted = ~shown_mask(shown_positions, self.fingerprint_size)
        with torch.no_grad():
            without_ll = self._log_likelihoods(None, shown_positions, targets, counted)
            if not spectra:
                with_ll = torch.full_like(without_ll, float("nan"))
            else:
                with_ll = self._log_likelihoods(
                    spectrum_memory(self.network, spectra, self.device), shown_positions, targets, counted
                )
        return (
            with_ll.view(halves, count).mean(dim=0).cpu().numpy(),
            without_ll.view(halves, count).mean(dim=0).cpu().numpy(),
        )

    def _log_likelihoods(
        self,
        memory: PeakMemory | None,
        shown_positions: torch.Tensor,
        targets: torch.Tensor,
        counted: torch.Tensor,
    ) -> torch.Tensor:
        """Each row's log-likelihood under the mean probabilities over `memory`'s spectra (the no-spectrum token when
        None), shown its row of `shown_positions`."""
        rows = len(shown_positions)
        spectra = 1 if memory is None else len(memory)
        summed = torch.zeros((rows, self.fingerprint_size), dtype=torch.float32, device=self.device)

        for start in range(0, spectra * rows, ROWS_AT_A_TIME):
            pairs = torch.arange(start, min(start + ROWS_AT_A_TIME, spectra * rows), device=self.device)
            spectrum_of, row_of = pairs // rows, pairs % rows
            chunk_memory = self.network.no_spectrum_memory(len(pairs)) if memory is None else memory.take(spectrum_of)
            probabilities = torch.sigmoid(self.network.logits(chunk_memory, shown_positions[row_of]))
            summed.index_add_(0, row_of, probabilities)
        return log_likelihoods(summed / spectra, targets, counted)


class MaskedScorePart(StrEnum):
    """Which part of reading 2 a score is; a reading names it after the network's name and a colon
    (`pt-fp-mask:masked`)."""

    # With the spectrum less without it: what the peaks add.
    SCORE = "masked"
    # With the spectrum alone.
    SPECTRUM = "masked-spectrum"
    # With the no-spectrum token alone: what any structure of that kind scores.
    PRIOR = "masked-prior"


def part_scores(part: MaskedScorePart, with_spectrum: np.ndarray, without_spectrum: np.ndarray) -> np.ndarray:
    """`part` of reading 2 from its two halves (`MaskedCandidateScorer.parts`)."""
    if part == MaskedScorePart.SPECTRUM:
        return with_spectrum
    if part == MaskedScorePart.PRIOR:
        return without_spectrum
    return with_spectrum - without_spectrum


class MaskedScoreReader:
    """Candidates scored by reading 2, read as `SeparationReader` reads the separation score: of the molecule's spectra
    of the network's adducts, no formula (the network reads none). It makes no reading of the molecule alone, so it
    has no spectrum control."""

    def __init__(self, candidate_scorer: MaskedCandidateScorer, adducts: Sequence[str], part: MaskedScorePart):
        self.candidate_scorer = candidate_scorer
        self.adducts = frozenset(adducts)
        self.part = part

    def reading(self, spectra: Sequence[Spectrum], formula: np.ndarray | None) -> None:
        """None: a score of each candidate, read with the candidate's own bits, has no reading of the molecule."""
        return None

    def scores(self, spectra: Sequence[Spectrum], bits: np.ndarray, formula: np.ndarray | None) -> np.ndarray:
        """Each row of `bits`' score; NaN when no spectrum is of the network's adducts."""
        readable = [spectrum for spectrum in spectra if spectrum.adduct in self.adducts]
        if not readable:
            return np.full(len(bits), np.nan)
        return part_scores(self.part, *self.candidate_scorer.parts(readable, bits))

    def own_scores(
        self, spectra: Sequence[Spectrum], bits: np.ndarray, formulas: Sequence[np.ndarray | None]
    ) -> np.ndarray:
        """`scores`: the network reads no formula."""
        return self.scores(spectra, bits, None)


class MaskedStreamReader(BaseMeasurementReader):

    def __init__(
        self,
        network: MaskedFingerprintNetwork,
        device: torch.device,
        places: int = STREAM_PLACES,
        rounds: int = STREAM_ROUNDS,
    ):
        self.network = network.to(device).eval()
        self.device = device
        self.places = places
        self.rounds = rounds
        self.fingerprint_radius = network.config.network.fingerprint_radius
        self.fingerprint_size = network.config.network.fingerprint_size

    def read(self, spectra: Sequence[Spectrum]) -> np.ndarray:
        if not spectra:
            return np.zeros(self.fingerprint_size, dtype=np.float32)
        with torch.no_grad():
            return self._stream(spectrum_memory(self.network, spectra, self.device)).cpu().numpy()

    def read_slots(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        present: torch.Tensor,
    ) -> torch.Tensor:
        """The streams of many measurements, one at a time; a network that reads the collision energy reads them by
        `read` only (the slots carry no conditions)."""
        if self.network.config.network.collision_energy:
            raise ValueError("a network that reads the collision energy reads a measurement's spectra by read")
        found = torch.zeros((len(mzs), self.fingerprint_size), dtype=torch.float32, device=mzs.device)
        with torch.no_grad():
            for measurement in range(len(mzs)):
                slots = present[measurement]
                if not bool(slots.any()):
                    continue
                memory = self.network.peak_memory(
                    mzs[measurement][slots].float(),
                    intensities[measurement][slots].float(),
                    precursor_mzs[measurement][slots].float(),
                    adduct_codes[measurement][slots].long(),
                )
                found[measurement] = self._stream(memory).to(mzs.device)
        return found

    def _stream(self, memory: PeakMemory) -> torch.Tensor:
        """The stream of one measurement whose spectra are `memory`'s rows."""
        self.network.eval()
        stream = torch.zeros(self.fingerprint_size, dtype=torch.float32, device=self.device)
        chosen = torch.zeros(0, dtype=torch.long, device=self.device)
        each = self.places // self.rounds
        for round_number in range(self.rounds):
            count = each if round_number < self.rounds - 1 else self.places - each * (self.rounds - 1)
            shown = chosen[None, :].expand(len(memory), -1)
            probabilities = torch.sigmoid(self.network.logits(memory, shown)).mean(dim=0)
            open_probabilities = probabilities.clone()
            open_probabilities[chosen] = -1.0
            taken = open_probabilities.argsort(descending=True, stable=True)[:count]
            stream[taken] = probabilities[taken].clamp_min(SMALLEST_PROBABILITY)
            chosen = torch.cat([chosen, taken])
        return stream
