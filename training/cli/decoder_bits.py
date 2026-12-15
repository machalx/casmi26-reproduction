"""CASMI decoder bits."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from src.decoder.bit_trainer import BitMeasureSet, measure_settings
from src.decoder.datamodels import BitStreamConfig, CorpusBits, StructureArrays, StructureDecoderConfig
from src.decoder.formula_partners import FormulaPartners
from src.decoder.network import StructureDecoderNetwork
from src.decoder.structure_bits import structure_bits
from src.decoder.structure_tokens import BUDGET_ELEMENTS, StructureVocabulary, structure_descriptions
from src.decoder.trainer import readable_structures

BIT_PLACES = 128
# The far structures a bit-stream training is measured on, kept in its checkpoint folder at its first start.
MEASURED_FILE = "measured_structures.json"
# The parameters a writer with stream G has beyond its prior's.
BIT_STREAM_PARAMETERS = frozenset({"bit_embedding.weight", "bit_probability.weight", "bit_probability.bias"})
# Same-formula structures drawn for a structure's corruption.
PARTNERS = 2
# The kinds `decoder reach --kind` names.


def bit_stream_network(prior: StructureDecoderNetwork, about: dict) -> StructureDecoderNetwork:
    """The prior's network with stream G of the corpus bits' fingerprint and places added: every weight the prior's,
    the bit vectors and the probability's layer new. Raises ValueError when the prior holds other weights."""
    config = prior.config.model_copy(
        update={"bit_stream": BitStreamConfig(tokens=about["places"], bits=about["size"], radius=about["radius"])}
    )
    network = StructureDecoderNetwork(config)
    missing, unexpected = network.load_state_dict(prior.state_dict(), strict=False)
    if unexpected or set(missing) != BIT_STREAM_PARAMETERS:
        raise ValueError(f"the prior's weights don't fit a writer with a bit stream: {missing}, {unexpected}")
    return network


def structure_arrays(
    network_config: StructureDecoderConfig, smiles: Sequence[str]
) -> tuple[StructureArrays, list[int]]:
    """The structures of `smiles` the network can read, as arrays in its vocabulary, and their places in `smiles`."""
    descriptions = structure_descriptions(list(smiles))
    readable = readable_structures(descriptions, network_config.max_tokens, network_config.vocabulary)
    kept = [place for place, ok in enumerate(readable) if ok]
    vocabulary = StructureVocabulary(network_config.vocabulary)
    tokens = np.zeros((len(kept), network_config.max_tokens + 2), dtype=np.int16)
    for row, place in enumerate(kept):
        numbers = vocabulary.numbers(descriptions[place])
        tokens[row, : len(numbers)] = numbers
    arrays = StructureArrays(
        tokens=tokens,
        heavy_atoms=np.array([descriptions[place].heavy_atoms for place in kept], dtype=np.int16).reshape(
            len(kept), len(BUDGET_ELEMENTS) + 1
        ),
        hydrogens=np.array([descriptions[place].hydrogens for place in kept], dtype=np.int16),
        groups=np.zeros(len(kept), dtype=np.int8),
    )
    return arrays, kept


def partner_bits_of_formulas(
    bits: CorpusBits, partners: FormulaPartners, formulas: Sequence[str], generator: torch.Generator
) -> np.ndarray:
    """For structures outside the corpus of the formulas `formulas`: `PARTNERS` corpus structures of each formula,
    drawn with `generator`, as their bits (structures, partners, places); -1 rows where the corpus holds none."""
    code_of = {formula: code for code, formula in enumerate(bits.formulas)}
    codes = torch.as_tensor([code_of.get(formula, -1) for formula in formulas], dtype=torch.long)
    rows = partners.of_codes(codes, torch.full_like(codes, -1), PARTNERS, generator)
    corpus = np.asarray(bits.bits)
    found = corpus[rows.clamp_min(0).numpy()].astype(np.int64)
    found[rows.numpy() < 0] = -1
    return found


def read_measured(directory: Path) -> list[str] | None:
    """The SMILES of the far structures a run is measured on, as its first start kept them; None before."""
    path = directory / MEASURED_FILE
    return json.loads(path.read_text(encoding="utf-8"))["smiles"] if path.exists() else None


def write_measured(directory: Path, molecules: Sequence[str], smiles: Sequence[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MEASURED_FILE).write_text(
        json.dumps({"molecules": list(molecules), "smiles": list(smiles)}, indent=1) + "\n", encoding="utf-8"
    )


def bit_measure_set(
    network_config: StructureDecoderConfig,
    smiles: Sequence[str],
    bits: CorpusBits,
    arrays: StructureArrays,
    seed: int,
) -> BitMeasureSet | None:
    """What a bit-stream training measures (`BitMeasureSet`): the readable structures of `smiles`, their true bits,
    each setting's bits drawn once with `seed` from partners of their formulas in the corpus, and a swap pair of two
    measured corpus structures of one formula with different bits. None when no structure is readable."""
    readable, places = structure_arrays(network_config, smiles)
    if not places:
        return None
    kept_smiles = [smiles[place] for place in places]
    stream_places = network_config.bit_stream.tokens
    true_bits, _, formulas = structure_bits(kept_smiles, stream_places, network_config.bit_stream.radius)
    partners = FormulaPartners(np.asarray(bits.formula_codes))
    partner_bits = partner_bits_of_formulas(bits, partners, formulas, torch.Generator().manual_seed(seed))
    swap_rows = _swap_rows(bits, partners, arrays, seed)
    corpus_bits = np.asarray(bits.bits)
    return BitMeasureSet(
        structures=readable,
        settings=measure_settings(true_bits, partner_bits, seed, network_config.bit_stream.bits),
        swap_structures=StructureArrays(
            tokens=np.asarray(arrays.tokens)[swap_rows],
            heavy_atoms=np.asarray(arrays.heavy_atoms)[swap_rows],
            hydrogens=np.asarray(arrays.hydrogens)[swap_rows],
            groups=np.asarray(arrays.groups)[swap_rows],
        ),
        swap_bits=corpus_bits[swap_rows].astype(np.int64),
    )


def _swap_rows(bits: CorpusBits, partners: FormulaPartners, arrays: StructureArrays, seed: int) -> np.ndarray:
    """Two corpus structures of one formula whose bits differ, drawn with `seed`, the measured group's first."""
    groups = np.asarray(arrays.groups)
    candidates = np.flatnonzero(groups == 0)
    if not len(candidates):
        candidates = np.arange(len(groups))
    order = np.random.default_rng(seed).permutation(candidates)
    corpus_bits = np.asarray(bits.bits)
    generator = torch.Generator().manual_seed(seed)
    for row in order[:5000]:
        partner = int(partners.of_rows(torch.as_tensor([int(row)]), 1, generator)[0, 0])
        if partner >= 0 and not np.array_equal(corpus_bits[row], corpus_bits[partner]):
            return np.array([row, partner])
    raise ValueError("no two corpus structures of one formula with different bits for the swap check")
