
import hashlib

import numpy as np
import torch
from pydantic import ConfigDict, model_validator

from src.common.datamodels import FrozenModel
from src.fingerprint.datamodels import FingerprintNetworkConfig
from src.fingerprint.synthetic_pairs import SyntheticPairs, generated_peaks


class SimulatedSpectra(FrozenModel):
    """Structures' generated spectra (`pairs`, one row a structure) with each row's place in the catalogue
    (`structures`) and its wrong structures' lists (`formula_wrong`, `mass_wrong`: catalogue places, -1 past the last).
    `shuffled_from`: for the shuffled control, the row whose spectrum each row is given; None gives each its own."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")

    pairs: SyntheticPairs
    structures: np.ndarray
    formula_wrong: np.ndarray
    mass_wrong: np.ndarray
    shuffled_from: np.ndarray | None = None

    @model_validator(mode="after")
    def _one_row_a_structure(self) -> "SimulatedSpectra":
        rows = len(self.pairs)
        if not rows:
            raise ValueError("simulated spectra hold at least one structure")
        lengths = {len(self.structures), len(self.formula_wrong), len(self.mass_wrong)}
        if self.shuffled_from is not None:
            lengths.add(len(self.shuffled_from))
        if lengths != {rows}:
            raise ValueError("simulated spectra hold one place and one list of each kind a structure")
        if np.asarray(self.structures).min() < 0 or len(np.unique(self.structures)) != rows:
            raise ValueError("each simulated structure is one catalogue place, none twice")
        if self.shuffled_from is not None and (np.asarray(self.shuffled_from) == np.arange(rows)).any():
            raise ValueError("a shuffled row is given another row's spectrum, never its own")
        return self

    def __len__(self) -> int:
        return len(self.pairs)


def simulated_identity(simulated: SimulatedSpectra) -> str:
    """A SHA-256 of what a training reads of `simulated`: the pairs' content hash, the structures' places, their
    lists and the shuffle. A resumed run must find it unchanged."""
    digest = hashlib.sha256(simulated.pairs.content_hash.encode())
    shuffled = np.zeros(0) if simulated.shuffled_from is None else simulated.shuffled_from
    for array in (simulated.structures, simulated.formula_wrong, simulated.mass_wrong, shuffled):
        digest.update(np.ascontiguousarray(array, dtype="<i8").tobytes())
    return digest.hexdigest()


def shuffled_rows(count: int, seed: int) -> np.ndarray:
    """For each of `count` rows, another row whose spectrum it is given (the shuffled control): the rows in a random
    order, each given the next one's, so that none keeps its own and each spectrum is given once.

    Example: three rows in the drawn order (2, 0, 1) give row 2 row 0's spectrum, row 0 row 1's and row 1 row 2's."""
    if count < 2:
        raise ValueError("a shuffle needs two rows or more")
    order = np.random.default_rng(seed).permutation(count)
    found = np.empty(count, dtype=np.int64)
    found[order] = np.roll(order, -1)
    return found


def with_simulated_true_structures(
    true_ids: np.ndarray, near: np.ndarray, same_formula: np.ndarray, same_mass: np.ndarray, simulated: SimulatedSpectra
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if np.isin(simulated.structures, true_ids).any():
        raise ValueError("a simulated structure has measured training spectra: simulate structures without one")
    rows = len(simulated)
    return (
        np.concatenate([np.asarray(true_ids, dtype=np.int64), np.asarray(simulated.structures, dtype=np.int64)]),
        np.concatenate([near, np.full((rows, near.shape[1]), -1, dtype=near.dtype)]),
        np.concatenate([same_formula, _padded(simulated.formula_wrong, same_formula)]),
        np.concatenate([same_mass, _padded(simulated.mass_wrong, same_mass)]),
    )


def _padded(lists: np.ndarray, like: np.ndarray) -> np.ndarray:
    """`lists` (rows, places) with -1 added up to the width of `like`, in its type."""
    spare = like.shape[1] - lists.shape[1]
    if spare < 0:
        raise ValueError(f"a simulated structure's list holds {lists.shape[1]} places, over the rows' {like.shape[1]}")
    return np.pad(np.asarray(lists, dtype=like.dtype), ((0, 0), (0, spare)), constant_values=-1)


class SimulatedExamples:
    """Simulated spectra on the device, drawn a step at a time."""

    def __init__(self, simulated: SimulatedSpectra, reader: FingerprintNetworkConfig, device: torch.device):
        pairs = simulated.pairs
        codes = {adduct: code for code, adduct in enumerate(reader.adducts)}
        unknown = [adduct for adduct in pairs.adducts if adduct not in codes]
        if unknown:
            raise ValueError(f"the simulated spectra's adducts {unknown} are not the reader's")
        weights = np.asarray(pairs.condition_weights, dtype=np.float64)
        if weights.shape != pairs.roots.shape[1:2] + pairs.roots.shape[3:4] or weights.sum() <= 0:
            raise ValueError("the simulated spectra's condition weights are one a grid adduct and energy setting")
        self.device = device
        self.count = len(pairs)
        self.max_peaks = reader.preprocessing.max_peaks
        self.precursor_margin = reader.preprocessing.precursor_margin
        self.settings = pairs.roots.shape[3]
        self.adduct_codes = torch.as_tensor([codes[adduct] for adduct in pairs.adducts], device=device)
        self.weights = torch.as_tensor(weights.reshape(-1) / weights.sum(), dtype=torch.float32, device=device)
        self.mzs = torch.as_tensor(pairs.mzs, device=device)
        self.roots = torch.as_tensor(pairs.roots, device=device)
        self.precursor_mzs = torch.as_tensor(pairs.precursor_mzs, device=device)
        self.shuffled_from = (
            None if simulated.shuffled_from is None else torch.as_tensor(simulated.shuffled_from, device=device)
        )

    def draw(self, count: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
        """`count` examples, each a structure drawn evenly and a condition drawn by the weights: the structures' rows
        (`simulated_rows`) and their spectra as the reader reads them (`simulated_mzs`, `simulated_intensities`,
        `simulated_precursor_mzs`, `simulated_adducts`). A shuffled control reads another row's spectrum."""
        rows = torch.randint(self.count, (count,), device=self.device, generator=generator)
        conditions = torch.multinomial(self.weights, count, replacement=True, generator=generator)
        adducts, settings = conditions // self.settings, conditions % self.settings
        source = rows if self.shuffled_from is None else self.shuffled_from[rows]
        roots = self.roots[source, adducts]
        roots = roots.gather(2, settings[:, None, None].expand(-1, roots.shape[1], 1)).squeeze(2)
        precursors = self.precursor_mzs[source, adducts]
        mzs, intensities = generated_peaks(
            self.mzs[source, adducts], roots, precursors, self.precursor_margin, self.max_peaks
        )
        return {
            "simulated_rows": rows,
            "simulated_mzs": mzs,
            "simulated_intensities": intensities,
            "simulated_precursor_mzs": precursors,
            "simulated_adducts": self.adduct_codes[adducts],
        }
