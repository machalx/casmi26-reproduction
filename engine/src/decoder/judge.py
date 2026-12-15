
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import torch

from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fragment_formula import FragmentExplainer
from src.decoder.base import BaseStructureJudge
from src.decoder.datamodels import (
    AnalogBatch,
    AnalogJudgeMode,
    DecoderPrecision,
    FormulaHypothesis,
    StructureLogProbabilities,
)
from src.decoder.network import StructureDecoderNetwork
from src.decoder.peak_groups import (
    BaseReaderInputs,
    ReaderInputs,
    adduct_groups,
    base_reader_inputs,
    reader_inputs,
    reader_inputs_for_formula,
    reading_stream,
    reads_under_formula,
)
from src.decoder.peak_names import PeakNamer
from src.decoder.structure_tokens import UNKNOWN_TOKEN, StructureVocabulary, structure_description
from src.spectra.datamodels import Spectrum

# Pairs of a spectrum and a candidate scored at a time.
PAIRS_AT_A_TIME = 768
# Structures whose tokens are remembered: a candidate is asked about once for each run of its molecule.
REMEMBERED_STRUCTURES = 200_000


class DecoderStructureJudge(BaseStructureJudge):

    def __init__(
        self,
        network: StructureDecoderNetwork,
        device: torch.device,
        precision: DecoderPrecision = DecoderPrecision.BFLOAT16,
        *,
        analog_mode: AnalogJudgeMode | str | None = None,
        connectivity_keyer: ConnectivityKeyer | None = None,
    ):
        self.network = network.to(device).eval()
        self.device = device
        self.precision = precision
        self._cached_precision: tuple[DecoderPrecision, torch.device] | None = None
        self._cached_autocast_dtype: torch.dtype | None = None
        self.analog_mode = AnalogJudgeMode.DEFAULT if analog_mode is None else AnalogJudgeMode(analog_mode)
        self._connectivity_keyer = connectivity_keyer
        self.vocabulary = StructureVocabulary(network.config.vocabulary)
        self._description = lru_cache(maxsize=REMEMBERED_STRUCTURES)(structure_description)
        self._formula = lru_cache(maxsize=REMEMBERED_STRUCTURES)(FormulaHypothesis.of_structure)
        self.peak_namer = PeakNamer(FragmentExplainer()) if network.config.name_features else None
        # A writer trained with conditioning streams judges with its frozen networks, loaded beside it
        # (`StructureDecoderRepository.load`). Never mutate `network` or its retriever: callers may share them with a
        # writer.
        self.conditioners = getattr(network, "conditioners", None)
        self.analog_retriever = getattr(network, "analog_retriever", None)

    def log_probabilities(
        self, spectra: Sequence[Spectrum], structures: Sequence[str], readings: np.ndarray | None = None
    ) -> StructureLogProbabilities:
        given_spectra: list[float | None] = [None] * len(structures)
        given_formula: list[float | None] = [None] * len(structures)
        sequences = [self._sequence(smiles) for smiles in structures]
        asked = [position for position, sequence in enumerate(sequences) if sequence is not None]
        if spectra and asked:
            totals = self._answers(
                spectra,
                [structures[position] for position in asked],
                [sequences[position] for position in asked],
                readings,
            )
            for position, with_spectra, formula_alone in zip(asked, totals[:-1].mean(axis=0), totals[-1], strict=True):
                given_spectra[position], given_formula[position] = float(with_spectra), float(formula_alone)
        return StructureLogProbabilities(given_spectra=tuple(given_spectra), given_formula=tuple(given_formula))

    def spectrum_log_probabilities(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        """Row i: the log-probability of each of `structures` given spectrum i of `spectra` (preprocessed); the last         row, given its formula alone."""
        answers = np.full((len(spectra) + 1, len(structures)), np.nan)
        sequences = [self._sequence(smiles) for smiles in structures]
        asked = [position for position, sequence in enumerate(sequences) if sequence is not None]
        if spectra and asked:
            totals = self._answers(
                spectra, [structures[position] for position in asked], [sequences[position] for position in asked]
            )
            reading_of = np.arange(len(spectra) + 1)
            if self.network.config.spectra_per_reading > 1:
                group_of_adduct = {
                    spectra[group[0]].adduct: row
                    for row, group in enumerate(adduct_groups(spectra, self.network.config.spectra_per_reading))
                }
                reading_of = np.array([*(group_of_adduct[spectrum.adduct] for spectrum in spectra), len(totals) - 1])
            answers[:, asked] = totals[reading_of]
        return answers

    def _autocast(self) -> torch.autocast:
        if self._cached_precision != (self.precision, self.device):
            self._cached_autocast_dtype = self.precision.autocast_dtype(self.device)
            self._cached_precision = (self.precision, self.device)
        dtype = self._cached_autocast_dtype
        return torch.autocast(self.device.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None)

    def _keyer(self) -> ConnectivityKeyer:
        if self._connectivity_keyer is None:
            self._connectivity_keyer = ConnectivityKeyer()
        return self._connectivity_keyer

    def _analog_flags(self) -> tuple[bool, bool]:
        has_analog = self.network.config.analog_stream is not None
        include_analogs = not (has_analog and self.analog_mode == AnalogJudgeMode.OFF)
        include_analog_keys = has_analog and self.analog_mode == AnalogJudgeMode.SELF_MASK
        return include_analogs, include_analog_keys

    def _candidate_analog_masks(
        self, structures: Sequence[str], analogs: AnalogBatch | None
    ) -> list[tuple[tuple[bool, ...], ...] | None] | None:
        """Per-candidate keep masks `(readings, analog_slots)` masking only active analog slots whose connectivity
        key matches the candidate being scored. Returns None when no candidate hits any active analog slot."""
        if analogs is None:
            return None
        if analogs.connectivity_keys is None:
            raise ValueError("self-mask judging requires AnalogBatch.connectivity_keys from the analog retriever")
        present_rows = analogs.present.bool().tolist()
        active_keys = {
            key
            for row_keys, row_present in zip(analogs.connectivity_keys, present_rows, strict=True)
            for key, ok in zip(row_keys, row_present, strict=True)
            if ok and key
        }
        if not active_keys:
            return None
        keep_by_key = {
            active: tuple(
                tuple(not (ok and key == active) for key, ok in zip(row_keys, row_present, strict=True))
                for row_keys, row_present in zip(analogs.connectivity_keys, present_rows, strict=True)
            )
            for active in active_keys
        }
        keyer = self._keyer()
        masks = [keep_by_key.get(ckey) if (ckey := keyer.key(smiles)) else None for smiles in structures]
        return masks if any(mask is not None for mask in masks) else None

    def _answers(
        self,
        spectra: Sequence[Spectrum],
        structures: Sequence[str],
        sequences: Sequence[tuple[list[int], tuple[int, ...], int]],
        readings: np.ndarray | None = None,
    ) -> np.ndarray:
        """`_totals` of `structures`, each one the decoder can be asked about, with their `sequences`."""
        include_analogs, include_analog_keys = self._analog_flags()
        base = base_reader_inputs(
            spectra,
            self.network.config,
            self.device,
            self.conditioners,
            self.analog_retriever,
            include_analogs=include_analogs,
            include_analog_keys=include_analog_keys,
        )
        analog_masks = self._candidate_analog_masks(structures, base.analogs) if include_analog_keys else None
        if not reads_under_formula(self.network.config, include_analogs=include_analogs):
            return self._totals(spectra, sequences, None, readings, base=base, analog_masks=analog_masks)
        by_formula: dict[FormulaHypothesis | None, list[int]] = {}
        for place, smiles in enumerate(structures):
            by_formula.setdefault(self._formula(smiles), []).append(place)
        answers = None
        for formula, places in by_formula.items():
            group_masks = None if analog_masks is None else [analog_masks[place] for place in places]
            totals = self._totals(
                spectra,
                [sequences[place] for place in places],
                formula,
                readings,
                base=base,
                analog_masks=group_masks,
            )
            if answers is None:
                answers = np.full((len(totals), len(structures)), np.nan)
            answers[:, places] = totals
        return answers

    def written_tokens(self, smiles: str) -> int | None:
        """The tokens the decoder writes for `smiles`: its own and the end. None for a structure it can't be asked
        about. Example: ethanol, `CCO`, is 4."""
        sequence = self._sequence(smiles)
        return len(sequence[0]) - 1 if sequence is not None else None

    def _sequence(self, smiles: str) -> tuple[list[int], tuple[int, ...], int] | None:
        """The structure's token numbers, heavy atoms and hydrogens; None for one the decoder can't be asked about:
        RDKit can't read it, it is too long, or it has a token the decoder never saw."""
        description = self._description(smiles)
        if description is None or len(description.tokens) > self.network.config.max_tokens:
            return None
        numbers = self.vocabulary.numbers(description)
        if UNKNOWN_TOKEN in numbers:
            return None
        return numbers, description.heavy_atoms, description.hydrogens

    def _masked_analog_memories(
        self,
        raw_inputs: ReaderInputs,
        readings: np.ndarray | None,
        count: int,
        analog_masks: Sequence[tuple[tuple[bool, ...], ...] | None] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Run one batched `network.read` for all unique `(reading_idx, keep_row)` self-analog masks in this formula
        group and return `(hit_memory, hit_padding, row_map)`, or None if no candidate hits any active analog slot."""
        if analog_masks is None or raw_inputs.analogs is None:
            return None
        extra_specs: list[tuple[int, tuple[bool, ...]]] = []
        extra_row_of: dict[tuple[int, tuple[bool, ...]], int] = {}
        row_map = torch.arange(count + 1, device=self.device)[:, None].expand(count + 1, len(analog_masks)).clone()
        for cand_idx, mask in enumerate(analog_masks):
            if mask is None:
                continue
            for reading_idx, keep_row in enumerate(mask):
                if all(keep_row):
                    continue
                spec = (reading_idx, keep_row)
                mapped = extra_row_of.get(spec)
                if mapped is None:
                    mapped = count + 1 + len(extra_specs)
                    extra_row_of[spec] = mapped
                    extra_specs.append(spec)
                row_map[reading_idx, cand_idx] = mapped
        if not extra_specs:
            return None
        hit_rows = [reading_idx for reading_idx, _ in extra_specs]
        hit_indices = torch.as_tensor(hit_rows, dtype=torch.long, device=self.device)
        hit_keep = torch.as_tensor([keep_row for _, keep_row in extra_specs], dtype=torch.bool, device=self.device)
        hit_inputs = raw_inputs.slice_rows(hit_indices)
        assert hit_inputs.analogs is not None
        hit_inputs = hit_inputs.model_copy(update={"analogs": hit_inputs.analogs.masked(hit_keep)})
        hit_hidden = torch.zeros(len(extra_specs), dtype=torch.bool, device=self.device)
        hit_stream: dict = {}
        if readings is not None:
            hit_stream = reading_stream(
                self.network.config, np.asarray(readings)[hit_rows], len(extra_specs), self.device
            )
            hit_stream["bits_hidden"] = hit_hidden
        if hit_inputs.streams:
            hit_stream["streams_hidden"] = dict.fromkeys(hit_inputs.streams, hit_hidden)
        hit_stream["analog_hidden"] = hit_hidden
        hit_memory, hit_padding = self.network.read(**hit_inputs.read_arguments(), hidden=hit_hidden, **hit_stream)
        return hit_memory, hit_padding, row_map

    def _totals(
        self,
        spectra: Sequence[Spectrum],
        sequences: Sequence[tuple[list[int], tuple[int, ...], int]],
        formula: FormulaHypothesis | None = None,
        readings: np.ndarray | None = None,
        *,
        base: BaseReaderInputs | None = None,
        analog_masks: Sequence[tuple[tuple[bool, ...], ...] | None] | None = None,
    ) -> np.ndarray:
        width = max(len(numbers) for numbers, _, _ in sequences)
        tokens = torch.zeros((len(sequences), width), dtype=torch.long, device=self.device)
        for row, (numbers, _, _) in enumerate(sequences):
            tokens[row, : len(numbers)] = torch.as_tensor(numbers, device=self.device)
        heavy_atoms = torch.as_tensor([heavy for _, heavy, _ in sequences], device=self.device)
        hydrogens = torch.as_tensor([hydrogen_count for _, _, hydrogen_count in sequences], device=self.device)
        # One more memory row: the first reading with its peaks switched off.
        if base is None:
            include_analogs, include_analog_keys = self._analog_flags()
            raw_inputs = reader_inputs(
                spectra,
                self.network.config,
                self.device,
                formula,
                self.peak_namer,
                self.conditioners,
                self.analog_retriever,
                include_analogs=include_analogs,
                include_analog_keys=include_analog_keys,
            )
        else:
            raw_inputs = reader_inputs_for_formula(
                base, spectra, self.network.config, self.device, formula, self.peak_namer
            )
        inputs = raw_inputs.with_first_repeated()
        count = len(inputs.mzs) - 1
        hidden = torch.zeros(count + 1, dtype=torch.bool, device=self.device)
        hidden[-1] = True
        stream = {}
        if readings is not None:
            shown = np.concatenate([np.asarray(readings), np.asarray(readings)[:1]])
            stream = reading_stream(self.network.config, shown, count + 1, self.device)
            stream["bits_hidden"] = hidden
        if inputs.streams:
            # The conditioning streams are switched off with the peaks on the formula-alone row.
            stream["streams_hidden"] = dict.fromkeys(inputs.streams, hidden)
        if inputs.analogs is not None:
            stream["analog_hidden"] = hidden
        with torch.no_grad(), self._autocast():
            memory, memory_padding = self.network.read(**inputs.read_arguments(), hidden=hidden, **stream)
            masked = self._masked_analog_memories(raw_inputs, readings, count, analog_masks)
            memory_row_of: torch.Tensor | None = None
            if masked is not None:
                hit_memory, hit_padding, memory_row_of = masked
                memory = torch.cat([memory, hit_memory], dim=0)
                memory_padding = torch.cat([memory_padding, hit_padding], dim=0)
            pairs = torch.cartesian_prod(
                torch.arange(count + 1, device=self.device), torch.arange(len(sequences), device=self.device)
            )
            totals = []
            for pair in pairs.split(PAIRS_AT_A_TIME):
                mem_rows = pair[:, 0] if memory_row_of is None else memory_row_of[pair[:, 0], pair[:, 1]]
                totals.append(
                    self.network.log_probabilities(
                        tokens[pair[:, 1]],
                        heavy_atoms[pair[:, 1]],
                        hydrogens[pair[:, 1]],
                        memory[mem_rows],
                        memory_padding[mem_rows],
                    )
                )
        return torch.cat(totals).view(count + 1, len(sequences)).double().cpu().numpy()
