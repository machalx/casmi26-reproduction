
import zlib
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from itertools import pairwise

import numpy as np
import torch
from pydantic import ConfigDict
from torch.utils.data import IterableDataset, get_worker_info

from src.common.datamodels import FrozenModel
from src.forward.candidate_features import CandidateFeatures, candidate_features, fragment_element_counts
from src.forward.datamodels import FragmentGeneratorConfig, MatchConfig
from src.forward.fragment_channels import LOSS_ELEMENTS, channel_grid
from src.forward.match_score import peak_assignment
from src.forward.network import GeneratorBatch, generator_batch
from src.spectra.acquisition import CONDITION_FEATURES, INSTRUMENT_KINDS
from src.spectra.datamodels import PeakCleaningConfig
from src.spectra.peak_cleaning import PeakCleaner

# The measured peaks a spectrum keeps (the preprocessor's 128 tallest), and one more slot where unmatched channels land.
MAX_PEAKS = 128

HIDDEN_ENERGY_SHARE = 0.1
# Candidates whose features a loader worker keeps. Each holds about 50 KB; with wrong structures nearly every

FEATURE_CACHE = 2_000

TRUE_KIND, LIBRARY_KIND, PUBCHEM_KIND, COCONUT_KIND, EDIT_KIND = range(5)
# The wrong structures' kinds as the isomer table names them, in the order of their codes above.
WRONG_KINDS = ("library", "pubchem", "coconut", "edits")


class TrainingSpectra(FrozenModel):
    """The spectra the generator learns from, as arrays: peaks from `SpectrumPreprocessor`'s path (square roots, by
    falling intensity, zeros after the last), precursors, adducts and conditions, and each spectrum's structure."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    rows: np.ndarray
    mzs: np.ndarray
    intensities: np.ndarray
    precursor_mzs: np.ndarray
    adducts: np.ndarray  # each spectrum's adduct, as text
    conditions: np.ndarray  # [n, CONDITION_FEATURES]
    structure_codes: np.ndarray  # each spectrum's structure, a position in `structure_smiles`
    structure_smiles: np.ndarray
    structure_keys: np.ndarray


class WrongStructures(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    smiles_bytes: np.ndarray  # uint8, every wrong structure's SMILES one after the other
    smiles_offsets: np.ndarray  # int64 [rows + 1]: row i is smiles_bytes[offsets[i] : offsets[i + 1]]
    # int64 [len(WRONG_KINDS), structures + 1]: kind k's rows of structure s are bounds[k, s] : bounds[k, s + 1].
    bounds: np.ndarray

    @classmethod
    def from_rows(
        cls, structures: np.ndarray, kinds: np.ndarray, smiles: Sequence[str], count: int
    ) -> "WrongStructures":
        """From one row a wrong structure: its true structure's position (below `count`), its kind's position in
        `WRONG_KINDS` and its SMILES."""
        structures, kinds = np.asarray(structures, dtype=np.int64), np.asarray(kinds, dtype=np.int64)
        order = np.lexsort((structures, kinds))
        encoded = [smiles[i].encode() for i in order]
        lengths = np.fromiter(map(len, encoded), dtype=np.int64, count=len(encoded))
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        flat = kinds[order] * (count + 1) + structures[order]
        starts = np.arange(len(WRONG_KINDS))[:, None] * (count + 1) + np.arange(count + 1)[None, :]
        return cls(
            smiles_bytes=np.frombuffer(b"".join(encoded), dtype=np.uint8),
            smiles_offsets=offsets,
            bounds=np.searchsorted(flat, starts).astype(np.int64),
        )

    def of(self, kind: int, structure: int) -> list[str]:
        """The SMILES of `structure`'s wrong structures of kind `kind` (a position in `WRONG_KINDS`)."""
        start, stop = self.bounds[kind, structure], self.bounds[kind, structure + 1]
        offsets = self.smiles_offsets[start : stop + 1]
        buffer = self.smiles_bytes[offsets[0] : offsets[-1]].tobytes()
        base = int(offsets[0])
        return [buffer[a - base : b - base].decode() for a, b in pairwise(offsets.tolist())]

    def structures_with(self, kind: int) -> int:
        """How many structures have a wrong structure of kind `kind`."""
        return int((np.diff(self.bounds[kind]) > 0).sum())


class ExampleRow(FrozenModel):
    """One candidate row of a batch before padding: its features, its valid channels [F, 10], the measured peak each
    channel lands on (`MAX_PEAKS` for none), the spectrum's peak shares and condition, its group and its kind."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    features: CandidateFeatures
    channel_valid: np.ndarray
    landing: np.ndarray
    peak_shares: np.ndarray
    condition: np.ndarray
    group: int
    kind: int
    # The training structure the row's group is of (a position in `TrainingSpectra.structure_smiles`); -1 unknown.
    structure: int = -1
    # The measured peaks' m/z beside `peak_shares`, 0 after the last: only a builder made `with_peak_mzs` fills it

    peak_mzs: np.ndarray | None = None


def collated(rows: Sequence[ExampleRow]) -> dict:
    """Rows padded into one batch. The landing peaks are kept as int16 until `batch_to` moves them."""
    batch = generator_batch(
        [r.features for r in rows], [r.channel_valid for r in rows], np.stack([r.condition for r in rows])
    )
    channels = batch.channel_valid.shape[1]
    assignment = np.full((len(rows), channels), MAX_PEAKS, dtype=np.int16)
    for position, row in enumerate(rows):
        assignment[position, : len(row.landing)] = row.landing
    found = {
        "batch": batch,
        "assignment": torch.from_numpy(assignment),
        "peak_shares": torch.from_numpy(np.stack([r.peak_shares for r in rows])),
        "group_index": torch.tensor([r.group for r in rows], dtype=torch.int64),
        "kind": torch.tensor([r.kind for r in rows], dtype=torch.int64),
    }
    if rows[0].peak_mzs is not None:
        found["peak_mzs"] = torch.from_numpy(np.stack([r.peak_mzs for r in rows]))
    return found


class ExampleBuilder:
    """Makes batches of examples from training spectra."""

    def __init__(
        self,
        spectra: TrainingSpectra,
        generator_config: FragmentGeneratorConfig,
        match_config: MatchConfig,
        max_fragments: int,
        wrong: WrongStructures | None = None,
        quota: Sequence[int] = (),
        hidden_energy_share: float = HIDDEN_ENERGY_SHARE,
        spectrum_weights: np.ndarray | None = None,
        with_peak_mzs: bool = False,
    ):
        self.spectra = spectra
        self.generator_config = generator_config
        self.match_config = match_config
        self.max_fragments = max_fragments
        self.wrong = wrong
        # library, PubChem drawn, COCONUT, edits: how many of each a group takes.
        self.quota = tuple(quota)
        self.hidden_energy_share = hidden_energy_share
        self.spectrum_weights = spectrum_weights
        self.with_peak_mzs = with_peak_mzs
        self.cleaner = PeakCleaner(
            PeakCleaningConfig(
                isotope_copies=match_config.isotope_copies_out,
                isotope_copy_bound=match_config.isotope_copies_out,
                precursor_margin_below=match_config.precursor_margin_below,
            )
        )
        self._cache: OrderedDict[str, CandidateFeatures | None] = OrderedDict()
        self.adduct_codes = {adduct: code for code, adduct in enumerate(generator_config.adducts)}

    def features(self, smiles: str) -> CandidateFeatures | None:
        if smiles in self._cache:
            self._cache.move_to_end(smiles)
            return self._cache[smiles]
        # For two-bond generators, `two_bond_fragment_set` produces bit-identical fragment sets ~17x faster.
        found = candidate_features(
            smiles, self.generator_config.max_bonds, tree_fragments=self.generator_config.max_bonds == 2
        )
        if found is not None and found.fragments.fragment_count > self.max_fragments:
            found = None
        self._cache[smiles] = found
        if len(self._cache) > FEATURE_CACHE:
            self._cache.popitem(last=False)
        return found

    def measured(self, spectrum: int) -> tuple[np.ndarray, np.ndarray]:
        """The spectrum's peaks as the match score reads them: m/z sorted and shares, cleaned."""
        mzs = self.spectra.mzs[spectrum].astype(np.float64)
        intensities = self.spectra.intensities[spectrum].astype(np.float64) ** 2
        present = intensities > 0
        mzs, intensities = mzs[present], intensities[present]
        kept = self.cleaner.kept_peaks(
            np.zeros(len(mzs), dtype=np.int64), mzs, intensities, np.array([self.spectra.precursor_mzs[spectrum]])
        )
        mzs, intensities = mzs[kept], intensities[kept]
        order = np.argsort(mzs)
        total = intensities.sum()
        return mzs[order], intensities[order] / total if total > 0 else intensities[order]

    def condition(self, spectrum: int, rng: np.random.Generator | None) -> np.ndarray:
        row = np.zeros(len(self.generator_config.adducts) + CONDITION_FEATURES, dtype=np.float32)
        row[self.adduct_codes[str(self.spectra.adducts[spectrum])]] = 1.0
        features = self.spectra.conditions[spectrum].copy()
        if rng is not None and rng.random() < self.hidden_energy_share:
            features[len(INSTRUMENT_KINDS) :] = 0.0
            features[-1] = 1.0
        row[len(self.generator_config.adducts) :] = features
        return row

    def group(self, structure: int, rng: np.random.Generator) -> list[tuple[str, int]]:
        """The true structure's SMILES (kind 0), then its wrong structures with their kind (`KINDS`): each kind's
        quota drawn, a shortfall filled from the next kind."""
        group = [(str(self.spectra.structure_smiles[structure]), TRUE_KIND)]
        if self.wrong is None:
            return group
        carry = 0
        seen = {group[0][0]}
        for code, quota in enumerate(self.quota, start=1):
            available = [smiles for smiles in self.wrong.of(code - 1, structure) if smiles not in seen]
            take = min(len(available), quota + carry)
            carry = quota + carry - take
            chosen = [available[i] for i in rng.choice(len(available), size=take, replace=False)] if take else []
            group += [(smiles, code) for smiles in chosen]
            seen.update(chosen)
        return group

    def batch(self, structures: Sequence[int], rng: np.random.Generator, spectrum_of=None) -> dict | None:
        """A batch: for each structure, one of its spectra (or `spectrum_of[structure]`), and its group."""
        rows = self.examples(structures, rng, spectrum_of)
        return collated(rows) if rows else None

    def examples(self, structures: Sequence[int], rng: np.random.Generator, spectrum_of=None) -> list[ExampleRow]:
        """A batch's candidate rows, not yet padded: for each structure, one of its spectra (or
        `spectrum_of[structure]`), and its group, the true structure first."""
        found: list[ExampleRow] = []
        groups = 0
        for structure in structures:
            spectrum = self._drawn_spectrum(structure, rng) if spectrum_of is None else int(spectrum_of[structure])
            peak_mzs, peak_shares = self.measured(spectrum)
            if not len(peak_mzs):
                continue
            adduct = str(self.spectra.adducts[spectrum])
            condition = self.condition(spectrum, rng if spectrum_of is None else None)
            row_shares = np.zeros(MAX_PEAKS + 1, dtype=np.float32)
            row_shares[: len(peak_shares)] = peak_shares
            row_mzs = None
            if self.with_peak_mzs:
                row_mzs = np.zeros(MAX_PEAKS + 1, dtype=np.float32)
                row_mzs[: len(peak_mzs)] = peak_mzs
            losses = self.generator_config.channel_losses
            rows: list[ExampleRow] = []
            for position, (smiles, kind) in enumerate(self.group(structure, rng)):
                features = self.features(smiles)
                if features is None:
                    if position == 0:
                        break
                    continue
                grid = channel_grid(
                    features.fragments,
                    adduct,
                    self.match_config.precursor_margin_below,
                    losses,
                    fragment_element_counts(features, LOSS_ELEMENTS) if losses else None,
                )
                if grid is None or not grid.valid.any():
                    if position == 0:
                        break
                    continue
                landing = peak_assignment(grid.mzs.ravel(), peak_mzs, self.match_config)
                landing[(landing < 0) | ~grid.valid.ravel()] = MAX_PEAKS
                rows.append(
                    ExampleRow(
                        features=features,
                        channel_valid=grid.valid,
                        landing=landing.astype(np.int16),
                        peak_shares=row_shares,
                        condition=condition,
                        group=groups,
                        kind=kind,
                        structure=int(structure),
                        peak_mzs=row_mzs,
                    )
                )
            if not rows or rows[0].kind != TRUE_KIND:
                continue
            found += rows
            groups += 1
        return found

    def _drawn_spectrum(self, structure: int, rng: np.random.Generator) -> int:
        """One of the structure's spectra: uniformly, or by `spectrum_weights`."""
        rows = self._spectra_of(structure)
        if self.spectrum_weights is None:
            return int(rng.choice(rows))
        weights = self.spectrum_weights[rows]
        return int(rng.choice(rows, p=weights / weights.sum()))

    def _spectra_of(self, structure: int) -> np.ndarray:
        if not hasattr(self, "_by_structure"):
            order = np.argsort(self.spectra.structure_codes, kind="stable")
            bounds = np.searchsorted(
                self.spectra.structure_codes[order], np.arange(len(self.spectra.structure_smiles) + 1)
            )
            self._by_structure = (order, bounds)
        order, bounds = self._by_structure
        return order[bounds[structure] : bounds[structure + 1]]


def step_batch(
    builder: ExampleBuilder,
    structures: np.ndarray,
    batch_size: int,
    seed: int,
    step: int,
    structure_shares: np.ndarray | None = None,
) -> dict:
    """The batch of training step `step`: structures drawn at random from `structures` by a generator seeded with
    the seed and the step alone, drawn again (a third number counting the tries) when none of them gives a row.
    `structure_shares` (one a structure, summing to 1) weigh the draw; None is the uniform draw, by the same call as
    before the option existed."""
    for attempt in range(1_000):
        rng = np.random.default_rng([seed, step, attempt])
        drawn = (
            rng.choice(structures, size=batch_size)
            if structure_shares is None
            else rng.choice(structures, size=batch_size, p=structure_shares)
        )
        found = builder.batch(drawn, rng)
        if found is not None:
            return found
    raise ValueError(f"no training row in 1,000 draws for step {step}")


class ExampleStream(IterableDataset):

    def __init__(
        self,
        builder: ExampleBuilder,
        structures: np.ndarray,
        batch_size: int,
        seed: int,
        first_step: int = 0,
        structure_shares: np.ndarray | None = None,
    ):
        self.builder = builder
        self.structures = structures
        self.batch_size = batch_size
        self.seed = seed
        self.first_step = first_step
        self.structure_shares = structure_shares

    def __iter__(self) -> Iterator[dict]:
        worker = get_worker_info()
        index, count = (0, 1) if worker is None else (worker.id, worker.num_workers)
        step = self.first_step + 1 + index
        while True:
            yield step_batch(self.builder, self.structures, self.batch_size, self.seed, step, self.structure_shares)
            step += count


class HeldOutBatches:

    def __init__(self, batches: list[list[ExampleRow]]):
        self.batches = batches

    @property
    def row_count(self) -> int:
        return sum(len(rows) for rows in self.batches)

    def __len__(self) -> int:
        return len(self.batches)

    def __iter__(self) -> Iterator[dict]:
        return (collated(rows) for rows in self.batches)

    @property
    def group_structures(self) -> list[np.ndarray]:
        """Each batch's structures, one a group in the order of its groups (the order of its true rows)."""
        return [
            np.array([row.structure for row in rows if row.kind == TRUE_KIND], dtype=np.int64) for rows in self.batches
        ]


def held_out_spectra(builder: ExampleBuilder, structures: np.ndarray, seed: int) -> dict[int, int]:
    """The one spectrum each held-out structure is measured on, drawn by `seed` in the order of `structures`."""
    rng = np.random.default_rng(seed)
    return {int(s): int(rng.choice(builder._spectra_of(int(s)))) for s in structures}


def held_out_batches(builder: ExampleBuilder, structures: np.ndarray, batch_size: int, seed: int) -> HeldOutBatches:
    """The held-out structures' batches, each structure with one fixed spectrum and one fixed group."""
    spectrum_of = held_out_spectra(builder, structures, seed)
    found = []
    for start in range(0, len(structures), batch_size):
        chunk = [int(s) for s in structures[start : start + batch_size]]
        rows = builder.examples(chunk, np.random.default_rng([seed, zlib.crc32(str(chunk[0]).encode())]), spectrum_of)
        if rows:
            found.append(rows)
    return HeldOutBatches(found)


# The held-out reading's mass bands (review B1), in Da: under 300, 300 to 500, 500 to 700, over 700.
MASS_BAND_EDGES = (300.0, 500.0, 700.0)


def mass_band(mass: float | None) -> str:
    """The mass band of a structure of `mass` Da. Example: 512.2 Da is `500-700`; 300.0 is `300-500`; an unknown mass
    is `unknown`."""
    if mass is None or not np.isfinite(mass):
        return "unknown"
    edges = MASS_BAND_EDGES
    if mass < edges[0]:
        return f"<{edges[0]:.0f}"
    for low, high in pairwise(edges):
        if mass < high:
            return f"{low:.0f}-{high:.0f}"
    return f">{edges[-1]:.0f}"


def over_limit_batches(
    limited: ExampleBuilder,
    unlimited: ExampleBuilder,
    structures: np.ndarray,
    seed: int,
    fragment_budget: int,
) -> HeldOutBatches:
    spectrum_of = held_out_spectra(limited, structures, seed)
    batches: list[list[ExampleRow]] = []
    current: list[ExampleRow] = []
    fragments = 0
    for structure in (int(s) for s in structures):
        smiles = str(limited.spectra.structure_smiles[structure])
        if limited.features(smiles) is not None or unlimited.features(smiles) is None:
            continue
        rows = unlimited.examples([structure], np.random.default_rng([seed, structure]), spectrum_of)
        if not rows:
            continue
        size = sum(row.features.fragments.fragment_count for row in rows)
        if current and fragments + size > fragment_budget:
            batches.append(current)
            current, fragments = [], 0
        group = len({row.group for row in current})
        current += [row.model_copy(update={"group": group}) for row in rows]
        fragments += size
    if current:
        batches.append(current)
    return HeldOutBatches(batches)


def batch_to(batch: dict, device: torch.device) -> dict:
    """The batch on `device`, its compact integer tensors widened to int64 there."""
    moved = {}
    for name, value in batch.items():
        if isinstance(value, GeneratorBatch):
            value = value.to(device)
        elif isinstance(value, torch.Tensor):
            value = value.to(device)
            value = value.long() if _compact_integer(value) else value
        moved[name] = value
    return moved


def _compact_integer(tensor: torch.Tensor) -> bool:
    return not tensor.is_floating_point() and tensor.dtype not in (torch.bool, torch.int64)
