
import math
from collections.abc import Collection, Sequence

import numpy as np
import torch

from src.chem.fragment_formula import FragmentExplainer
from src.common.run_timer import NO_TIMER, RunTimer
from src.decoder.action_limiter import ActionLimiter, Connection, atom_kinds_of, is_ring_token
from src.decoder.base import BaseStructureWriter
from src.decoder.datamodels import (
    CatalogAnalogOverride,
    DecoderPrecision,
    FormulaHypothesis,
    StructureWriterConfig,
    WrittenSequence,
    WrittenStructure,
)
from src.decoder.network import BeamMemory, StructureDecoderNetwork
from src.decoder.peak_groups import (
    BaseReaderInputs,
    base_reader_inputs,
    reader_inputs,
    reader_inputs_for_formula,
    reading_stream,
    reads_under_formula,
)
from src.decoder.peak_names import PeakNamer
from src.decoder.structure_tokens import END_TOKEN, START_TOKEN, structure_description
from src.spectra.datamodels import Spectrum

# The length limit: tokens a heavy atom, and tokens more. A structure's tokens are about 2.2 a heavy atom.
TOKENS_A_HEAVY_ATOM = 4
SPARE_TOKENS = 8
# The tokens that join atoms, offered at every step beside the ring digits and the atoms the budget still has.
JOINING_TOKENS = ("=", "#", "-", "(", ")")


class ForbiddenPathError(ValueError):
    """A structure the writer can't be forced to write: a token the action limiter refuses, one outside the
    vocabulary, or a length past the limit."""


class DecoderStructureWriter(BaseStructureWriter):

    def __init__(
        self,
        network: StructureDecoderNetwork,
        connections: Collection[Connection],
        device: torch.device,
        config: StructureWriterConfig,
        precision: DecoderPrecision = DecoderPrecision.BFLOAT16,
        run_timer: RunTimer = NO_TIMER,
        *,
        peak_weight_readings: bool = False,
    ):
        self.network = network.to(device).eval()
        self.connections = frozenset(connections)
        self.device = device
        self.config = config
        self.precision = precision
        self._cached_precision: tuple[DecoderPrecision, torch.device] | None = None
        self._cached_autocast_dtype: torch.dtype | None = None
        self.peak_weight_readings = peak_weight_readings

        # steps' passes) and `:limiter` (the tokens allowed), each once a step of the beam, never once a place.
        self.run_timer = run_timer
        self.vocabulary = network.config.vocabulary
        self.peak_namer = PeakNamer(FragmentExplainer()) if network.config.name_features else None
        # The frozen networks of a writer trained with conditioning streams, loaded beside it by its release
        # (`StructureDecoderRepository.load`); None for every other writer.
        self.conditioners = getattr(network, "conditioners", None)
        self.analog_retriever = getattr(network, "analog_retriever", None)
        self.atom_kinds = atom_kinds_of(self.vocabulary)
        number_of = {token: number for number, token in enumerate(self.vocabulary)}
        self._number_of = number_of
        self._joining_numbers = [number_of[token] for token in JOINING_TOKENS if token in number_of]
        self._ring_numbers = [number for number, token in enumerate(self.vocabulary) if is_ring_token(token)]
        self._ring_number_of = {token: number for number, token in enumerate(self.vocabulary) if is_ring_token(token)}
        self._atom_numbers_of_element: dict[str, list[int]] = {}
        self._atom_entries_of_element: dict[str, list[tuple[int, object]]] = {}
        for token, atom_kind in self.atom_kinds.items():
            number = number_of[token]
            self._atom_numbers_of_element.setdefault(atom_kind.symbol, []).append(number)
            self._atom_entries_of_element.setdefault(atom_kind.symbol, []).append((number, atom_kind))

    def written(self, spectra: Sequence[Spectrum], formula: FormulaHypothesis) -> list[WrittenStructure]:
        return self.written_for_hypotheses(spectra, [formula])[0]

    def written_for_hypotheses(
        self,
        spectra: Sequence[Spectrum],
        hypotheses: Sequence[FormulaHypothesis],
        readings: np.ndarray | None = None,
        *,
        catalog_override: CatalogAnalogOverride | None = None,
        beam_widths: Sequence[int] | None = None,
    ) -> list[list[WrittenStructure]]:
        if beam_widths is not None:
            if len(beam_widths) != len(hypotheses):
                raise ValueError("beam_widths must match hypotheses in length")
            if any(width < 1 for width in beam_widths):
                raise ValueError("every beam width must be at least 1")
        if not spectra or not hypotheses:
            return [[] for _ in hypotheses]
        if reads_under_formula(self.network.config):

            # formula: compute formula-independent streams (`fp`, `rte`, `nat`) and analog retrieval once across all
            # hypotheses, then encode each hypothesis's memory.
            base = self._base_inputs(spectra, catalog_override=catalog_override)
            results: list[list[WrittenStructure]] = []
            for place, formula in enumerate(hypotheses):
                kwargs: dict = {}
                if beam_widths is not None:
                    kwargs["beam_width"] = beam_widths[place]
                if base.reading_weights is not None:
                    kwargs["reading_weights"] = base.reading_weights
                results.append(self._written(*self._memory(spectra, formula, readings, base=base), formula, **kwargs))
            return results
        memory, memory_padding, reading_weights = self._memory_with_weights(
            spectra, None, readings, catalog_override=catalog_override
        )
        results = []
        for place, formula in enumerate(hypotheses):
            kwargs = {}
            if beam_widths is not None:
                kwargs["beam_width"] = beam_widths[place]
            if reading_weights is not None:
                kwargs["reading_weights"] = reading_weights
            results.append(self._written(memory, memory_padding, formula, **kwargs))
        return results

    def written_for_memory(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        hypotheses: Sequence[FormulaHypothesis],
        *,
        beam_widths: Sequence[int] | None = None,
        reading_weights: torch.Tensor | None = None,
    ) -> list[list[WrittenStructure]]:
        if beam_widths is not None:
            if len(beam_widths) != len(hypotheses):
                raise ValueError("beam_widths must match hypotheses in length")
            if any(width < 1 for width in beam_widths):
                raise ValueError("every beam width must be at least 1")
        return [
            self._written(
                memory,
                memory_padding,
                formula,
                beam_width=None if beam_widths is None else beam_widths[place],
                reading_weights=reading_weights,
            )
            for place, formula in enumerate(hypotheses)
        ]

    def written_from(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        formula: FormulaHypothesis,
        start: Sequence[str],
        *,
        reading_weights: torch.Tensor | None = None,
    ) -> list[WrittenStructure]:
        return self._written(
            memory, memory_padding, formula, self._token_numbers(start), reading_weights=reading_weights
        )

    def written_sequences_from(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        formula: FormulaHypothesis,
        start: Sequence[str],
        *,
        reading_weights: torch.Tensor | None = None,
    ) -> list[WrittenSequence]:
        """Like written_from, with the actual emitted tokens of the best spellings."""
        return [
            WrittenSequence(
                smiles=smiles, log_probability=probability, tokens=tuple(self.vocabulary[t] for t in tokens)
            )
            for smiles, probability, tokens in self._ranked_finished(
                memory, memory_padding, formula, self._token_numbers(start), reading_weights=reading_weights
            )
        ]

    def _token_numbers(self, tokens: Sequence[str]) -> list[int]:
        try:
            return [self._number_of[token] for token in tokens]
        except KeyError as error:
            raise ForbiddenPathError(f"the token {error.args[0]!r} is not in the decoder's vocabulary") from error

    def memory(
        self,
        spectra: Sequence[Spectrum],
        formula: FormulaHypothesis | None = None,
        readings: np.ndarray | None = None,
        *,
        catalog_override: CatalogAnalogOverride | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The memory the writer reads `spectra` into (with `readings` as stream G), and which of its places are
        padding: what it writes the structures of `formula` beside."""
        return self._memory(spectra, formula, readings, catalog_override=catalog_override)

    def memory_with_weights(
        self,
        spectra: Sequence[Spectrum],
        formula: FormulaHypothesis | None = None,
        readings: np.ndarray | None = None,
        *,
        catalog_override: CatalogAnalogOverride | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Like `memory`, also returning the per-reading fragment-peak weights when `peak_weight_readings=True`."""
        return self._memory_with_weights(spectra, formula, readings, catalog_override=catalog_override)

    def forced_log_probability(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        smiles: str,
        formula: FormulaHypothesis,
        *,
        spectrum_scale: float | None = None,
        reading_weights: torch.Tensor | None = None,
    ) -> float:
        description = structure_description(smiles)
        if description is None:
            raise ForbiddenPathError(f"RDKit can't describe {smiles}")
        return self.forced_sequence_log_probability(
            memory,
            memory_padding,
            description.tokens,
            formula,
            spectrum_scale=spectrum_scale,
            reading_weights=reading_weights,
        )

    def forced_sequence_log_probability(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        tokens: Sequence[str],
        formula: FormulaHypothesis,
        given: int = 0,
        *,
        spectrum_scale: float | None = None,
        reading_weights: torch.Tensor | None = None,
    ) -> float:
        """Score the spelling with EOS, excluding the given prefix. Guidance uses the same readings as
        `forced_log_probability`."""
        if not 0 <= given <= len(tokens):
            raise ValueError("the given prefix must fit the spelling")
        if spectrum_scale is not None and (
            memory.shape[0] < 2 or not math.isfinite(spectrum_scale) or spectrum_scale < 0
        ):
            raise ValueError(
                "spectrum_scale needs a finite nonnegative value, measured readings and a formula-only row"
            )
        numbers = [*self._token_numbers(tokens), END_TOKEN]
        if len(numbers) > self._length_limit(formula):
            raise ForbiddenPathError(
                f"{len(numbers)} tokens, over the writer's length limit of {self._length_limit(formula)}"
            )
        return self._forced(
            memory,
            memory_padding,
            numbers,
            formula,
            given=given,
            spectrum_scale=spectrum_scale,
            reading_weights=reading_weights,
        )[0]

    def _length_limit(self, formula: FormulaHypothesis) -> int:
        return min(self.network.config.max_tokens, TOKENS_A_HEAVY_ATOM * sum(formula.heavy_atoms) + SPARE_TOKENS)

    def _forced(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        numbers: Sequence[int],
        formula: FormulaHypothesis,
        *,
        given: int = 0,
        spectrum_scale: float | None = None,
        reading_weights: torch.Tensor | None = None,
    ) -> tuple[float, ActionLimiter]:
        """The log-probability of writing the tokens `numbers` first (the end may close them), as the beam scores
        them, and the limiter after them. Raises `ForbiddenPathError` naming the first token the limiter refuses."""
        limiter = ActionLimiter(formula, self.atom_kinds, self.connections)
        text, masks = "", []
        for place, number in enumerate(numbers):
            allowed = self._allowed_mask_from_text(limiter, text, formula)
            if not allowed[number]:
                token = "the end" if number == END_TOKEN else repr(self.vocabulary[number])
                raise ForbiddenPathError(f"the action limiter refuses {token} at place {place} after {text!r}")
            masks.append(allowed)
            if number != END_TOKEN:
                limiter.write(self.vocabulary[number])
                text += self.vocabulary[number]
        count = memory.shape[0]
        inputs = torch.as_tensor([START_TOKEN, *numbers[:-1]], device=self.device)[None].expand(count, -1)
        with torch.no_grad(), self._autocast():
            scores = self.network.write(
                inputs,
                torch.as_tensor(formula.heavy_atoms, device=self.device)[None].expand(count, -1),
                torch.as_tensor([formula.hydrogens], device=self.device).expand(count),
                memory,
                memory_padding,
            ).float()
        readings = scores.log_softmax(dim=-1)
        if reading_weights is None:
            if spectrum_scale is None:
                averaged = readings.mean(dim=0)
            else:
                measured = readings[:-1].mean(dim=0)
                averaged = measured + (spectrum_scale - 1) * (measured - readings[-1])
        else:
            measured_rows = count - 1 if spectrum_scale is not None else count
            if len(reading_weights) != measured_rows:
                raise ValueError(
                    f"reading_weights has length {len(reading_weights)}, expected {measured_rows} measured readings"
                )
            w = reading_weights.to(device=readings.device, dtype=readings.dtype)
            active = w > 0
            if not active.any():
                active = torch.ones_like(active)
                w = torch.ones_like(w)
            w_active = w[active] / w[active].sum()
            measured = (readings[:measured_rows][active] * w_active[:, None, None]).sum(dim=0)
            averaged = (
                measured if spectrum_scale is None else measured + (spectrum_scale - 1) * (measured - readings[-1])
            )
        allowed = torch.as_tensor(np.stack(masks), device=self.device)
        normalised = averaged.masked_fill(~allowed, float("-inf")).log_softmax(dim=-1)
        targets = torch.as_tensor(list(numbers), device=self.device)
        return float(normalised[torch.arange(len(targets), device=self.device), targets][given:].sum()), limiter

    def _base_inputs(
        self,
        spectra: Sequence[Spectrum],
        *,
        catalog_override: CatalogAnalogOverride | None = None,
    ) -> BaseReaderInputs:
        with self.run_timer.stage(":read", on_gpu=True):
            return base_reader_inputs(
                spectra,
                self.network.config,
                self.device,
                self.conditioners,
                self.analog_retriever,
                pool_conditioning=bool(self.config.pool_conditioning),
                fp_temperature=self.config.fp_temperature,
                catalog_override=catalog_override,
                peak_weight_readings=self.peak_weight_readings,
            )

    def _memory(
        self,
        spectra: Sequence[Spectrum],
        formula: FormulaHypothesis | None = None,
        readings: np.ndarray | None = None,
        *,
        base: BaseReaderInputs | None = None,
        catalog_override: CatalogAnalogOverride | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        memory, memory_padding, _ = self._memory_with_weights(
            spectra, formula, readings, base=base, catalog_override=catalog_override
        )
        return memory, memory_padding

    def _memory_with_weights(
        self,
        spectra: Sequence[Spectrum],
        formula: FormulaHypothesis | None = None,
        readings: np.ndarray | None = None,
        *,
        base: BaseReaderInputs | None = None,
        catalog_override: CatalogAnalogOverride | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        with self.run_timer.stage(":read", on_gpu=True):
            if base is None:
                inputs = reader_inputs(
                    spectra,
                    self.network.config,
                    self.device,
                    formula,
                    self.peak_namer,
                    self.conditioners,
                    self.analog_retriever,
                    pool_conditioning=bool(self.config.pool_conditioning),
                    fp_temperature=self.config.fp_temperature,
                    catalog_override=catalog_override,
                    peak_weight_readings=self.peak_weight_readings,
                )
            else:
                inputs = reader_inputs_for_formula(
                    base, spectra, self.network.config, self.device, formula, self.peak_namer
                )
            with torch.no_grad(), self._autocast():
                memory, memory_padding = self.network.read(
                    **inputs.read_arguments(),
                    **reading_stream(self.network.config, readings, len(inputs.mzs), self.device),
                )
            return memory, memory_padding, inputs.reading_weights

    def _autocast(self) -> torch.autocast:
        if self._cached_precision != (self.precision, self.device):
            self._cached_autocast_dtype = self.precision.autocast_dtype(self.device)
            self._cached_precision = (self.precision, self.device)
        dtype = self._cached_autocast_dtype
        return torch.autocast(self.device.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None)

    @property
    def _in_bfloat16(self) -> bool:
        return self.precision.autocast_on(self.device.type)

    def _written(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        formula: FormulaHypothesis,
        start: Sequence[int] = (),
        *,
        beam_width: int | None = None,
        reading_weights: torch.Tensor | None = None,
    ) -> list[WrittenStructure]:
        """The structures of `formula` the search finished, one a canonical SMILES (the best log-probability kept),
        the most probable first; with `start`, only spellings that begin with those tokens. A finished sequence that
        `structure_description` doesn't read with the formula's heavy atoms and hydrogens is left out."""
        return [
            WrittenStructure(smiles=smiles, log_probability=probability)
            for smiles, probability, _ in self._ranked_finished(
                memory, memory_padding, formula, start, beam_width=beam_width, reading_weights=reading_weights
            )
        ]

    def _ranked_finished(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        formula: FormulaHypothesis,
        start: Sequence[int],
        *,
        beam_width: int | None = None,
        reading_weights: torch.Tensor | None = None,
    ) -> list[tuple[str, float, list[int]]]:
        heavy_atoms = formula.heavy_atoms
        best: dict[str, tuple[float, list[int]]] = {}
        for tokens, log_probability in self._beam_search(
            memory, memory_padding, formula, start, beam_width=beam_width, reading_weights=reading_weights
        ):
            description = structure_description("".join(self.vocabulary[token] for token in tokens))
            if (
                description is None
                or description.heavy_atoms != heavy_atoms
                or description.hydrogens != formula.hydrogens
            ):
                continue
            if description.smiles not in best or log_probability > best[description.smiles][0]:
                best[description.smiles] = (log_probability, tokens)
        # Sorted stably: of two structures written with the same log-probability, the one finished first leads.
        ranked = sorted(best.items(), key=lambda item: -item[1][0])
        return [(smiles, probability, tokens) for smiles, (probability, tokens) in ranked]

    def _beam_search(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        formula: FormulaHypothesis,
        start: Sequence[int] = (),
        *,
        beam_width: int | None = None,
        reading_weights: torch.Tensor | None = None,
    ) -> list[tuple[list[int], float]]:
        """The finished token sequences (without the start token and the end) with their log-probabilities, in the
        order they finished. With `start` the search begins after those tokens, at their forced log-probability: one
        beam, so the whole width goes to what follows them."""
        active_weights: torch.Tensor | None = None
        if reading_weights is not None:
            if len(reading_weights) != memory.shape[0]:
                raise ValueError(f"reading_weights has length {len(reading_weights)}, expected {memory.shape[0]}")
            w = reading_weights.to(device=self.device, dtype=torch.float32)
            active = w > 0
            if active.any() and not active.all():
                memory = memory[active]
                memory_padding = memory_padding[active]
                w = w[active]
            elif not active.any():
                w = torch.ones_like(w)
            active_weights = w / w.sum()
        spectrum_count = memory.shape[0]
        vocabulary_size = len(self.vocabulary)
        width = self.config.beam_width if beam_width is None else beam_width
        heavy_atoms = torch.as_tensor(formula.heavy_atoms, device=self.device)[None]
        hydrogens = torch.as_tensor([formula.hydrogens], device=self.device)
        length_limit = self._length_limit(formula) - len(start)
        if start:
            if length_limit <= 0:
                raise ForbiddenPathError(f"a start of {len(start)} tokens leaves nothing under the length limit")
            log_probability, limiter = self._forced(
                memory, memory_padding, start, formula, reading_weights=active_weights
            )
            beams: list[tuple[list[int], float, ActionLimiter]] = [([START_TOKEN, *start], log_probability, limiter)]
        else:
            beams = [([START_TOKEN], 0.0, ActionLimiter(formula, self.atom_kinds, self.connections))]
        finished: list[tuple[list[int], float]] = []
        state = None
        # Without the state cache: the memory's rows and their cross-attention keys and values, made once a count of
        # partial structures (exact, `BeamMemory`).
        beam_memory = BeamMemory(self.network, memory, memory_padding)
        if self.config.state_cache:
            with (
                self.run_timer.stage(":network", on_gpu=True),
                torch.no_grad(),
                self._autocast(),
            ):
                state = self.network.start_writing(heavy_atoms, hydrogens, memory, memory_padding)
                # The cache reads the start a token at a time; the last one is fed by the first step below.
                for token in beams[0][0][:-1]:
                    _, state = self.network.write_step(torch.as_tensor([token], device=self.device), state)
        for _ in range(length_limit):
            if not beams:
                break
            count = len(beams)
            # The step's passes are queued, and on a card they run while the limiter answers on the CPU; the card is
            # waited for after (`:network` counts the queueing and the wait, `:limiter` the CPU's answers). The same
            # operations in the same order: only the host waits less.
            with (
                self.run_timer.stage(":network"),
                torch.no_grad(),
                self._autocast(),
            ):
                if state is not None:
                    last = torch.as_tensor([sequence[-1] for sequence, _, _ in beams], device=self.device)
                    scores, state = self.network.write_step(last, state)
                    scores = scores.float()
                else:
                    inputs = torch.as_tensor([sequence for sequence, _, _ in beams], device=self.device)
                    memory_rows, padding_rows, memory_states = beam_memory.rows(count)
                    # Row i is beam i // spectrum_count read beside spectrum i % spectrum_count.
                    scores = self.network.write(
                        inputs.repeat_interleave(spectrum_count, dim=0),
                        heavy_atoms.expand(count * spectrum_count, -1),
                        hydrogens.expand(count * spectrum_count),
                        memory_rows,
                        padding_rows,
                        memory_states,
                    )[:, -1].float()
            step_log_probs = scores.log_softmax(dim=-1).view(count, spectrum_count, -1)
            if active_weights is None:
                log_probabilities = step_log_probs.mean(dim=1)
            else:
                log_probabilities = (step_log_probs * active_weights[None, :, None]).sum(dim=1)
            with self.run_timer.stage(":limiter"):
                allowed_np = np.zeros((count, vocabulary_size), dtype=bool)
                for row, (sequence, _, limiter) in enumerate(beams):
                    self._fill_allowed_mask(limiter, sequence, formula, allowed_np[row])
            with self.run_timer.stage(":network"):
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
            allowed = torch.as_tensor(allowed_np, device=self.device)
            log_probabilities = log_probabilities.masked_fill(~allowed, float("-inf")).log_softmax(dim=-1)
            totals = torch.as_tensor([score for _, score, _ in beams], device=self.device)[:, None] + log_probabilities
            # A partial structure with no token allowed has none but minus infinity (and NaN from the softmax).
            totals = totals.nan_to_num(nan=float("-inf"), neginf=float("-inf"))
            usable = int(torch.isfinite(totals).sum())
            if not usable:
                break
            best = totals.view(-1).topk(min(width, usable))
            following, parents = [], []
            for value, position in zip(best.values.tolist(), best.indices.tolist(), strict=True):
                beam, token = divmod(position, vocabulary_size)
                sequence, _, parent_limiter = beams[beam]
                if token == END_TOKEN:
                    finished.append((sequence[1:], value))
                else:
                    child_limiter = parent_limiter.copy()
                    child_limiter.write(self.vocabulary[token])
                    following.append(([*sequence, token], value, child_limiter))
                    parents.append(beam)
            beams = following
            if state is not None and beams:
                # Each kept partial structure takes its parent's states along.
                state = state.reordered(torch.as_tensor(parents, device=self.device))
            if len(finished) >= self.config.finished_per_beam_place * width:
                break
        return finished

    def _fill_allowed_mask(
        self,
        limiter: ActionLimiter,
        sequence: Sequence[int] | None,
        formula: FormulaHypothesis,
        out: np.ndarray,
        *,
        text: str | None = None,
    ) -> None:
        """Fill boolean mask `out` with legal next tokens under `limiter` without cloning `ActionLimiter`."""
        vocab = self.vocabulary
        allows = limiter.allows
        if limiter.pending_bond is None:
            for number in self._joining_numbers:
                if allows(vocab[number]):
                    out[number] = True
        ring_candidates = limiter.ring_candidates()
        if ring_candidates is None:
            for number in self._ring_numbers:
                if allows(vocab[number]):
                    out[number] = True
        elif ring_candidates:
            ring_map = self._ring_number_of
            for ring_token in ring_candidates:
                number = ring_map.get(ring_token)
                if number is not None and allows(ring_token):
                    out[number] = True
        if limiter.atoms_left > 0:
            allows_atom = limiter.allows_atom
            entries_by_element = self._atom_entries_of_element
            for symbol, count in limiter.budget.items():
                if count > 0:
                    for number, atom_kind in entries_by_element.get(symbol, ()):
                        if allows_atom(atom_kind):
                            out[number] = True
        if limiter.end_refusal() is None:
            smiles = text if text is not None else "".join(vocab[token] for token in sequence[1:])
            if _reads_as(smiles, formula):
                out[END_TOKEN] = True

    def _allowed_mask_from_text(self, limiter: ActionLimiter, text: str, formula: FormulaHypothesis) -> np.ndarray:
        """Boolean mask of tokens permitted after `text` under `limiter`, without cloning `ActionLimiter`."""
        allowed = np.zeros(len(self.vocabulary), dtype=bool)
        self._fill_allowed_mask(limiter, None, formula, allowed, text=text)
        return allowed

    def _allowed(
        self, limiter: ActionLimiter, text: str, formula: FormulaHypothesis
    ) -> tuple[np.ndarray, dict[int, ActionLimiter]]:
        """Which tokens may follow `text`, written under `limiter`, and the limiter after each."""
        allowed = np.zeros(len(self.vocabulary), dtype=bool)
        following: dict[int, ActionLimiter] = {}
        numbers = list(self._joining_numbers)
        ring_candidates = limiter.ring_candidates()
        if ring_candidates is None:
            numbers.extend(self._ring_numbers)
        elif ring_candidates:
            ring_map = self._ring_number_of
            ring_ids = [ring_map[token] for token in ring_candidates if token in ring_map]
            if len(ring_ids) > 1:
                ring_ids.sort()
            numbers.extend(ring_ids)
        for symbol, count in limiter.budget.items():
            if count > 0:
                numbers += self._atom_numbers_of_element.get(symbol, [])
        for number in numbers:
            after = limiter.after(self.vocabulary[number])
            if after is not None:
                allowed[number] = True
                following[number] = after
        if limiter.end_refusal() is None and _reads_as(text, formula):
            allowed[END_TOKEN] = True
        return allowed, following


def _reads_as(smiles: str, formula: FormulaHypothesis) -> bool:
    """Whether RDKit reads `smiles` as one structure with the heavy atoms and hydrogens of `formula`."""
    written = FormulaHypothesis.of_structure(smiles)
    return written is not None and written.elements == formula.elements and written.hydrogens == formula.hydrogens
