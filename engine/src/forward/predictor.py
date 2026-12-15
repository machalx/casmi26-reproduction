
import multiprocessing
import weakref
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from src.forward.base import BaseSpectrumPredictor
from src.forward.candidate_features import CandidateFeatures, candidate_features, fragment_element_counts
from src.forward.condition_grid import condition_row
from src.forward.datamodels import (
    GENERATOR_ADDUCTS,
    GeneratedSpectrum,
    MatchConfig,
    RecordState,
    SpectrumCondition,
)
from src.forward.forward_scorer import ForwardMatchScorer
from src.forward.fragment_channels import LOSS_ELEMENTS, ChannelGrid, channel_grid
from src.forward.match_score import merged_channels
from src.forward.network import EncodedFragments, FragmentGeneratorNetwork, generator_batch
from src.forward.repository.fragment_generator_repository import FragmentGeneratorRepository

# Candidates a pass on the GPU, and the fragment slots a pass holds at most (candidates x the largest fragment set):
# a pool's largest structures have thousands of fragments, and 64 of them padded took 7 GB of the GPU.
PREDICTION_BATCH = 64
# The fragment generator's features a pipeline run keeps: about 10 pools, 250 MB.
GENERATOR_FEATURES = 5_000
# Shared feature cache cap across RecordMaker, FragmentGeneratorPredictor members, and CatalogAnalogBridge.
SHARED_FEATURE_CACHE_LIMIT = 6_000
# Minimum uncached unique SMILES before spawning a lazy worker pool inside `FragmentFeatureCache.prepare_missing`.
PARALLEL_PREPARE_MIN = 16
# Generated (smiles, condition) spectra cached across stages of a molecule (e.g. written/combined-kept ->
# pool/fragment-judge -> scored_beside): ~2-4 KB each, <16 MB max.
GENERATED_CACHE = 4_096
FRAGMENT_SLOTS = 64 * 512


def _compute_candidate_features_args(args: tuple[str, int, bool]) -> CandidateFeatures | None:
    smiles, max_bonds, tree_fragments = args
    return candidate_features(smiles, max_bonds, tree_fragments=tree_fragments)


def _shutdown_executor(executor: ProcessPoolExecutor) -> None:
    executor.shutdown(wait=False, cancel_futures=True)


class FragmentFeatureCache:
    """Shared bounded LRU cache of `CandidateFeatures` across `RecordMaker`, `FragmentGeneratorPredictor`
    ensemble members, and `CatalogAnalogBridge`.

    Optional `executor` (external `concurrent.futures.Executor`) or `workers >= 2` (lazily-spawned
    `ProcessPoolExecutor`) parallelizes `prepare_missing()` over uncached SMILES without duplicating RDKit work.
    """

    def __init__(
        self,
        limit: int | None = SHARED_FEATURE_CACHE_LIMIT,
        *,
        max_bonds: int = 2,
        tree_fragments: bool = False,
        workers: int = 0,
        executor: Executor | None = None,
    ):
        if tree_fragments and max_bonds != 2:
            raise ValueError(f"the tree cut gives the fragments of two bonds, not of {max_bonds}")
        self.limit = limit
        self.max_bonds = max_bonds
        self.tree_fragments = tree_fragments
        self.workers = max(int(workers), 0)
        self._executor = executor
        self._owned_executor: ProcessPoolExecutor | None = None
        self._finalizer: weakref.finalize | None = None
        self._entries: OrderedDict[str, CandidateFeatures | None] = OrderedDict()

    def __contains__(self, smiles: object) -> bool:
        return smiles in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def get_if_present(self, smiles: str) -> tuple[bool, CandidateFeatures | None]:
        """Return `(True, features)` on a cache hit (updating LRU order), or `(False, None)` on a miss."""
        if smiles in self._entries:
            self._entries.move_to_end(smiles)
            return True, self._entries[smiles]
        return False, None

    def remember(self, smiles: str, value: CandidateFeatures | None) -> None:
        self._entries[smiles] = value
        self._entries.move_to_end(smiles)
        if self.limit is not None:
            while len(self._entries) > self.limit:
                self._entries.popitem(last=False)

    def add(self, features: Mapping[str, CandidateFeatures | None]) -> None:
        for smiles, value in features.items():
            self.remember(smiles, value)

    def known(self, structures: Iterable[str]) -> dict[str, CandidateFeatures | None]:
        return {smiles: self._entries[smiles] for smiles in structures if smiles in self._entries}

    def remember_prepared(self, prepared: Sequence) -> None:
        """Reuse `CandidateFeatures` already computed by `StructurePreparer` (e.g. during `pubchem/chosen`)."""
        for structure in prepared:
            if structure.state == RecordState.OK:
                self.remember(structure.smiles, structure.features)
            elif structure.state in (RecordState.UNREADABLE, RecordState.TOO_LARGE):
                self.remember(structure.smiles, None)

    def clear(self) -> None:
        self._entries.clear()

    def features(self, smiles: str) -> CandidateFeatures | None:
        hit, value = self.get_if_present(smiles)
        if hit:
            return value
        found = candidate_features(smiles, self.max_bonds, tree_fragments=self.tree_fragments)
        self.remember(smiles, found)
        return found

    def _ensure_owned_executor(self, workers: int) -> ProcessPoolExecutor:
        if self._owned_executor is None:
            self._owned_executor = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
            )
            self._finalizer = weakref.finalize(self, _shutdown_executor, self._owned_executor)
        return self._owned_executor

    def prepare_missing(
        self,
        structures: Sequence[str],
        *,
        workers: int | None = None,
        executor: Executor | None = None,
    ) -> list[CandidateFeatures | None]:
        """Populate any uncached SMILES in `structures` (in parallel when an executor or `workers >= 2` is active)
        and return their `CandidateFeatures | None` in input order."""
        if not structures:
            return []
        missing: list[str] = []
        seen_missing: set[str] = set()
        for smiles in structures:
            if smiles not in self._entries and smiles not in seen_missing:
                seen_missing.add(smiles)
                missing.append(smiles)
        if missing:
            active_executor = executor if executor is not None else self._executor
            active_workers = self.workers if workers is None else max(int(workers), 0)
            if active_executor is not None and len(missing) >= 2:
                tasks = [(smiles, self.max_bonds, self.tree_fragments) for smiles in missing]
                found = list(active_executor.map(_compute_candidate_features_args, tasks))
                for smiles, value in zip(missing, found, strict=True):
                    self.remember(smiles, value)
            elif active_executor is None and active_workers >= 2 and len(missing) >= PARALLEL_PREPARE_MIN:
                pool = self._ensure_owned_executor(active_workers)
                tasks = [(smiles, self.max_bonds, self.tree_fragments) for smiles in missing]
                chunk = max(1, min(16, len(missing) // (active_workers * 2)))
                found = list(pool.map(_compute_candidate_features_args, tasks, chunksize=chunk))
                for smiles, value in zip(missing, found, strict=True):
                    self.remember(smiles, value)
            else:
                for smiles in missing:
                    self.remember(
                        smiles, candidate_features(smiles, self.max_bonds, tree_fragments=self.tree_fragments)
                    )
        result: list[CandidateFeatures | None] = []
        for smiles in structures:
            hit, value = self.get_if_present(smiles)
            if hit:
                result.append(value)
            else:
                result.append(self.features(smiles))
        return result

    def close(self) -> None:
        if self._owned_executor is not None:
            if self._finalizer is not None:
                self._finalizer.detach()
                self._finalizer = None
            self._owned_executor.shutdown(wait=False, cancel_futures=True)
            self._owned_executor = None


class FragmentGeneratorPredictor(BaseSpectrumPredictor):

    def __init__(
        self,
        network: FragmentGeneratorNetwork,
        config: MatchConfig,
        device: torch.device,
        adducts: Sequence[str] = GENERATOR_ADDUCTS,
        feature_limit: int | None = None,
        tree_fragments: bool = False,
        generated_limit: int | None = GENERATED_CACHE,
        feature_cache: FragmentFeatureCache | None = None,
    ):
        """`tree_fragments` cuts each candidate's fragment set from one spanning tree (`candidate_features`): the same
        features, so the same spectra, at a fraction of the CPU; for a generator of two bonds only."""
        if tree_fragments and network.config.max_bonds != 2:
            raise ValueError(f"the tree cut gives the fragments of two bonds, not of {network.config.max_bonds}")
        if feature_cache is not None and feature_cache.max_bonds != network.config.max_bonds:
            raise ValueError(
                f"shared feature_cache has max_bonds={feature_cache.max_bonds}, expected {network.config.max_bonds}"
            )
        self.tree_fragments = feature_cache.tree_fragments if feature_cache is not None else tree_fragments
        self.network = network.eval()
        self.config = config
        self.device = device
        self.adducts = tuple(adducts)
        self._feature_cache = (
            feature_cache
            if feature_cache is not None
            else FragmentFeatureCache(
                limit=feature_limit,
                max_bonds=network.config.max_bonds,
                tree_fragments=tree_fragments,
            )
        )
        self._features: OrderedDict[str, CandidateFeatures | None] = self._feature_cache._entries
        # The features kept at most (about 30-50 KB a candidate), evicted least-recently-used. None keeps all:
        # a pipeline run over thousands of molecules' pools sets a limit.
        self.feature_limit = self._feature_cache.limit
        self._generated: OrderedDict[tuple[str, SpectrumCondition], GeneratedSpectrum | None] = OrderedDict()
        self.generated_limit = generated_limit

    def supports(self, condition: SpectrumCondition) -> bool:
        return condition.adduct in self.adducts

    def prepare(self, structures: Iterable[str], workers: int) -> None:
        """Make the features of `structures` ahead, on `workers` processes."""
        needed = sorted(set(structures) - set(self._features), key=len, reverse=True)
        if not needed:
            return
        featuring = partial(candidate_features, tree_fragments=True) if self.tree_fragments else candidate_features
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            found = pool.map(featuring, needed, chunksize=16)
        self.add_features(dict(zip(needed, found, strict=True)))

    def known_features(self, structures: Iterable[str]) -> dict[str, CandidateFeatures | None]:
        """The features made so far of `structures`."""
        return self._feature_cache.known(structures)

    def add_features(self, features: Mapping[str, CandidateFeatures | None]) -> None:
        """Features made ahead (`FragmentSetRepository`, `RecordMaker`, or a sibling ensemble member)."""
        self._feature_cache.add(features)

    def remember_prepared(self, prepared: Sequence) -> None:
        """Reuse `CandidateFeatures` already computed by `StructurePreparer` (e.g. during `pubchem/chosen`).

        Caches `OK` structures' features and `UNREADABLE`/`TOO_LARGE` as `None` (identical to `candidate_features`);
        leaves `NO_CHANNEL`/`FAILED` uncached so `candidate_features` resolves them directly if needed.
        """
        self._feature_cache.remember_prepared(prepared)

    def clear_features(self) -> None:
        """Forget the features and cached generated spectra made so far."""
        self._feature_cache.clear()
        self._generated.clear()

    def clear_generated(self) -> None:
        """Forget cached generated spectra."""
        self._generated.clear()

    def _remember_generated(self, key: tuple[str, SpectrumCondition], value: GeneratedSpectrum | None) -> None:
        if self.generated_limit is not None and self.generated_limit <= 0:
            return
        self._generated[key] = value
        self._generated.move_to_end(key)
        if self.generated_limit is not None:
            while len(self._generated) > self.generated_limit:
                self._generated.popitem(last=False)

    def _remember(self, smiles: str, value: CandidateFeatures | None) -> None:
        self._feature_cache.remember(smiles, value)

    def features(self, smiles: str) -> CandidateFeatures | None:
        return self._feature_cache.features(smiles)

    def condition_row(self, condition: SpectrumCondition) -> np.ndarray:
        return condition_row(self.network.config.adducts, condition)

    @torch.no_grad()
    def generated(
        self, structures: Sequence[str], conditions: Sequence[SpectrumCondition]
    ) -> list[list[GeneratedSpectrum | None]]:
        found: list[list[GeneratedSpectrum | None]] = [[None] * len(conditions) for _ in structures]
        supported: list[tuple[int, SpectrumCondition]] = [
            (column, condition) for column, condition in enumerate(conditions) if self.supports(condition)
        ]
        if not supported or not structures:
            return found

        # Serve cached (smiles, condition) spectra directly (e.g. written/combined-kept -> pool/fragment-judge).
        missing_positions_by_col: dict[int, list[int]] = {}
        missing_any: set[int] = set()
        use_cache = self.generated_limit is None or self.generated_limit > 0
        for column, condition in supported:
            col_missing: list[int] = []
            for position, smiles in enumerate(structures):
                key = (smiles, condition)
                if use_cache and key in self._generated:
                    self._generated.move_to_end(key)
                    found[position][column] = self._generated[key]
                else:
                    col_missing.append(position)
            if col_missing:
                missing_positions_by_col[column] = col_missing
                missing_any.update(col_missing)
        if not missing_any:
            return found

        # Deduplicate repeated SMILES among missing positions while preserving first-seen order.
        unique_smiles: list[str] = []
        positions_of_unique: list[list[int]] = []
        unique_index: dict[str, int] = {}
        for position in sorted(missing_any):
            smiles = structures[position]
            uid = unique_index.get(smiles)
            if uid is None:
                uid = len(unique_smiles)
                unique_index[smiles] = uid
                unique_smiles.append(smiles)
                positions_of_unique.append([position])
            else:
                positions_of_unique[uid].append(position)

        by_adduct: dict[str, list[tuple[int, SpectrumCondition, set[int]]]] = {}
        for column, condition in supported:
            if column not in missing_positions_by_col:
                continue
            needed_uids = {unique_index[structures[pos]] for pos in missing_positions_by_col[column]}
            by_adduct.setdefault(condition.adduct, []).append((column, condition, needed_uids))

        losses = self.network.config.channel_losses
        features_by_uid: list[CandidateFeatures | None] = self._feature_cache.prepare_missing(unique_smiles)
        element_counts_by_uid: list[np.ndarray | None] = [
            fragment_element_counts(features, LOSS_ELEMENTS) if (losses and features is not None) else None
            for features in features_by_uid
        ]

        # Build each adduct's valid-channel grids once (shared across all collision energies of that adduct) and
        # group adducts that keep the exact same sorted candidate positions so `network.encode` runs once per chunk.
        grids_by_adduct: dict[str, dict[int, ChannelGrid]] = {}
        work_by_adduct: dict[str, list[tuple[int, CandidateFeatures]]] = {}
        adduct_groups: dict[tuple[int, ...], list[str]] = {}
        for adduct, entries in by_adduct.items():
            adduct_needed_uids: set[int] = set().union(*(uids for _, _, uids in entries))
            adduct_grids: dict[int, ChannelGrid] = {}
            work: list[tuple[int, CandidateFeatures]] = []
            for uid in sorted(adduct_needed_uids):
                features = features_by_uid[uid]
                if features is None:
                    if use_cache:
                        for _, condition, needed_uids in entries:
                            if uid in needed_uids:
                                self._remember_generated((unique_smiles[uid], condition), None)
                    continue
                grid = channel_grid(
                    features.fragments,
                    adduct,
                    self.config.precursor_margin_below,
                    losses,
                    element_counts_by_uid[uid],
                )
                if grid is not None and grid.valid.any():
                    adduct_grids[uid] = grid
                    work.append((uid, features))
                elif use_cache:
                    for _, condition, needed_uids in entries:
                        if uid in needed_uids:
                            self._remember_generated((unique_smiles[uid], condition), None)
            work.sort(key=lambda item: item[1].fragments.fragment_count)
            grids_by_adduct[adduct] = adduct_grids
            work_by_adduct[adduct] = work
            if work:
                signature = tuple(uid for uid, _ in work)
                adduct_groups.setdefault(signature, []).append(adduct)

        for group_adducts in adduct_groups.values():
            primary_adduct = group_adducts[0]
            canonical_work = work_by_adduct[primary_adduct]
            primary_grids_map = grids_by_adduct[primary_adduct]
            condition_width = len(self.condition_row(by_adduct[primary_adduct][0][1]))
            for chunk in passes(canonical_work):
                primary_grids = [primary_grids_map[uid] for uid, _ in chunk]
                batch = generator_batch(
                    [features for _, features in chunk],
                    [grid.valid for grid in primary_grids],
                    np.zeros((len(chunk), condition_width), dtype=np.float32),
                ).to(self.device)
                encoded = self.network.encode(batch)
                max_fragments = max(features.fragments.fragment_count for _, features in chunk)
                for adduct in group_adducts:
                    adduct_grids = (
                        primary_grids
                        if adduct == primary_adduct
                        else [grids_by_adduct[adduct][uid] for uid, _ in chunk]
                    )
                    if adduct == primary_adduct or all(
                        np.array_equal(a.valid, b.valid) for a, b in zip(adduct_grids, primary_grids, strict=True)
                    ):
                        adduct_encoded = encoded
                    else:
                        adduct_valid = _padded_channel_valid(adduct_grids, max_fragments).to(self.device)
                        adduct_encoded = EncodedFragments(
                            encoded.fragments,
                            encoded.cut,
                            adduct_valid,
                            encoded.graph_vector,
                            encoded.fragment_mask,
                            encoded.depth,
                        )
                    for column, condition, needed_uids in by_adduct[adduct]:
                        row = self.condition_row(condition)
                        cond_tensor = torch.from_numpy(np.stack([row] * len(chunk))).to(self.device)
                        shares = self.network.shares(adduct_encoded, cond_tensor).exp().cpu().numpy()
                        for (uid, _), grid, candidate_shares in zip(chunk, adduct_grids, shares, strict=True):
                            if uid not in needed_uids:
                                continue
                            spectrum = merged_channels(grid.mzs.ravel(), candidate_shares[: grid.mzs.size])
                            if use_cache:
                                self._remember_generated((unique_smiles[uid], condition), spectrum)
                            for position in positions_of_unique[uid]:
                                found[position][column] = spectrum
        return found


def _padded_channel_valid(grids: Sequence[ChannelGrid], max_fragments: int) -> torch.Tensor:
    """Padded `channel_valid` [C, max_fragments * channels_per_fragment] matching `generator_batch`."""
    count = len(grids)
    width = grids[0].valid.shape[1]
    valid = np.zeros((count, max_fragments, width), dtype=bool)
    for row, grid in enumerate(grids):
        valid[row, : grid.valid.shape[0]] = grid.valid
    return torch.from_numpy(valid.reshape(count, -1))


def passes(work: list) -> Iterable[list]:
    """`work` (sorted by fragment count) cut into passes of at most `PREDICTION_BATCH` candidates and
    `FRAGMENT_SLOTS` padded fragments; a candidate larger than that alone."""
    chunk: list = []
    for item in work:
        count = item[1].fragments.fragment_count
        if chunk and (len(chunk) == PREDICTION_BATCH or (len(chunk) + 1) * count > FRAGMENT_SLOTS):
            yield chunk
            chunk = []
        chunk.append(item)
    if chunk:
        yield chunk


def generator_scorer(
    data_dir: Path, name: str, local_scoring: bool = True, *, device: torch.device | None = None
) -> ForwardMatchScorer:
    """Load the forward scorer on the requested device, using the GPU by default when one is available.

    With `local_scoring` the scorer refuses a generator fitted on everything. A Kaggle run passes False.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repository = FragmentGeneratorRepository(data_dir)
    network = repository.load(name, device, local_scoring=local_scoring)
    adducts = repository.supported_adducts(name) if repository.exists(name) else GENERATOR_ADDUCTS
    return ForwardMatchScorer(FragmentGeneratorPredictor(network, MatchConfig(), device, adducts), MatchConfig())
