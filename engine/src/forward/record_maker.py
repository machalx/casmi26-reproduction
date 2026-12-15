
import math
import multiprocessing
import time
from collections.abc import Callable, Sequence
from multiprocessing.pool import Pool

import numpy as np
import torch
from pydantic import ConfigDict
from rdkit import Chem, rdBase
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src.chem.fingerprint import StructureFingerprinter
from src.chem.structure_fragments import fragment_set_of, two_bond_fragment_set
from src.common.datamodels import FrozenModel
from src.forward.candidate_features import MAX_ATOMS, CandidateFeatures, features_of, fragment_element_counts
from src.forward.condition_grid import ConditionGrid, condition_row
from src.forward.datamodels import Exposure, MatchConfig, RecordState, SyntheticRecord
from src.forward.ensemble_predictor import supporting_member_indices
from src.forward.fragment_channels import HYDROGEN_SHIFTS, LOSS_ELEMENTS, channel_grid, channel_slots
from src.forward.network import FragmentGeneratorNetwork, generator_batch
from src.forward.predictor import FragmentFeatureCache, passes

# The ions an adduct keeps.
KEPT_IONS = 32

RECORDS_AT_ONCE = 1_500
# Structures a worker process reads at a time, when the maker has workers.
PREPARED_AT_ONCE = 32
# The fingerprint bits a record keeps: Morgan, radius 2, as the towers and the fingerprint network read them.
FINGERPRINT_BITS = 4096
# A share is stored as round(SHARE_SCALE x sqrt(share)) in one byte.
SHARE_SCALE = 255.0
MZ_DECIMALS = 5


class AdductIons(FrozenModel):
    """A structure's ions under one adduct: the distinct m/z of its valid channels (to five decimals, increasing),
    and for each channel (fragment after fragment, 10 a fragment) the ion it lands on, `len(mzs)` for an invalid
    one."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mzs: np.ndarray
    ion_of_channel: np.ndarray


class PreparedStructure(FrozenModel):
    """A structure read on the CPU: what its record keeps of it, and the generator's input when it has one."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    structure_key: str
    smiles: str
    exact_mass: float
    formula: str
    state: RecordState
    exposure: Exposure
    atom_count: int = 0
    bits: np.ndarray = np.zeros(0, dtype=np.uint16)
    features: CandidateFeatures | None = None
    # The valid channels [F, 10] (the same under every adduct) and each grid adduct's ions; set when OK.
    channel_valid: np.ndarray | None = None
    ions: tuple[AdductIons, ...] = ()

    @property
    def fragment_count(self) -> int:
        return 0 if self.features is None else self.features.fragments.fragment_count


class StructurePreparer:
    """Reads structures for records: the fingerprint, the generator's features, the ions of each grid adduct, and
    the exposure.

    The exposure is the plan's word on the structure (`trained`: 2 among the generator's training rows, 1 among its
    held-out structures, 0 neither) with one more rule: a structure whose fragment set is larger than
    `max_trained_fragments` was left out of training, so it is unseen."""

    def __init__(
        self,
        fingerprinter: StructureFingerprinter,
        grid: ConditionGrid,
        match_config: MatchConfig,
        max_bonds: int = 2,
        max_trained_fragments: int = 768,
        max_atoms: int = MAX_ATOMS,
        channel_losses: tuple[str, ...] = (),
        tree_fragments: bool = False,
        with_bits: bool = True,
    ):
        """`channel_losses` are the generator's (`FragmentGeneratorConfig.channel_losses`): a record's channels are
        the ones the network scores, and `RecordMaker` refuses a preparer that reads others. `tree_fragments` cuts
        the fragment set from one spanning tree (`two_bond_fragment_set`), the same arrays as every pair of bonds
        gives at about a hundredth of the cost; two bonds only. `with_bits=False` skips Morgan fingerprint extraction
        when records are consumed only at run time (never persisted to a store)."""
        if tree_fragments and max_bonds != 2:
            raise ValueError(f"the tree cut gives the fragments of two bonds, not of {max_bonds}")
        self.tree_fragments = tree_fragments
        self.with_bits = with_bits
        self.channel_losses = tuple(channel_losses)
        self.fingerprinter = fingerprinter
        self.grid = grid
        self.match_config = match_config
        self.max_bonds = max_bonds
        self.max_trained_fragments = max_trained_fragments
        self.max_atoms = max_atoms

    def prepare(self, structure_key: str, smiles: str, trained: int = 0) -> PreparedStructure:
        """Never raises: an error is the structure's state `FAILED`."""
        try:
            return self._prepared(structure_key, smiles, trained)
        except Exception:  # one structure never stops a shard; the state counts it
            return PreparedStructure(
                structure_key=structure_key,
                smiles=smiles,
                exact_mass=math.nan,
                formula="",
                state=RecordState.FAILED,
                exposure=Exposure.UNSEEN,
            )

    def _prepared(self, structure_key: str, smiles: str, trained: int) -> PreparedStructure:
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            return PreparedStructure(
                structure_key=structure_key,
                smiles=smiles,
                exact_mass=math.nan,
                formula="",
                state=RecordState.UNREADABLE,
                exposure=Exposure.UNSEEN,
            )
        bits = (
            np.array(sorted(self.fingerprinter.molecule_fingerprint(molecule).GetOnBits()), dtype=np.uint16)
            if self.with_bits
            else np.zeros(0, dtype=np.uint16)
        )
        common = {
            "structure_key": structure_key,
            "smiles": smiles,
            "exact_mass": ExactMolWt(molecule),
            "formula": CalcMolFormula(molecule),
            "atom_count": molecule.GetNumAtoms(),
            "bits": bits,
        }
        if molecule.GetNumAtoms() > self.max_atoms:
            return PreparedStructure(**common, state=RecordState.TOO_LARGE, exposure=self._exposure(trained, None))
        if self.tree_fragments:
            fragments = two_bond_fragment_set(molecule, self.max_atoms)
        else:
            fragments = fragment_set_of(molecule, self.max_bonds, self.max_atoms)
        if fragments is None or fragments.fragment_count == 0:
            return PreparedStructure(**common, state=RecordState.NO_CHANNEL, exposure=self._exposure(trained, None))
        exposure = self._exposure(trained, fragments.fragment_count)
        features = features_of(molecule, fragments)
        counts = fragment_element_counts(features, LOSS_ELEMENTS) if self.channel_losses else None
        grids = [
            channel_grid(fragments, adduct, self.match_config.precursor_margin_below, self.channel_losses, counts)
            for adduct in self.grid.adducts
        ]
        if any(grid is None for grid in grids) or not grids[0].valid.any():
            return PreparedStructure(**common, state=RecordState.NO_CHANNEL, exposure=exposure)
        # The valid channels do not depend on the adduct: a carrier moves an ion and the precursor's limit alike.
        valid = grids[0].valid
        ions = []
        for grid in grids:
            flat_valid = valid.ravel()
            rounded = np.round(grid.mzs.ravel()[flat_valid], MZ_DECIMALS)
            distinct, positions = np.unique(rounded, return_inverse=True)
            ion_of_channel = np.full(flat_valid.size, len(distinct), dtype=np.int32)
            ion_of_channel[flat_valid] = positions
            ions.append(AdductIons(mzs=distinct, ion_of_channel=ion_of_channel))
        return PreparedStructure(
            **common,
            state=RecordState.OK,
            exposure=exposure,
            features=features,
            channel_valid=valid,
            ions=tuple(ions),
        )

    def _exposure(self, trained: int, fragment_count: int | None) -> Exposure:
        if trained == Exposure.TRAINED:
            # A fragment set over the training's limit was left out of training; one never made was too large.
            fits = fragment_count is not None and fragment_count <= self.max_trained_fragments
            return Exposure.TRAINED if fits else Exposure.UNSEEN
        return Exposure(trained)


class RecordTiming:
    """Seconds spent by `RecordMaker`: reading structures (wall seconds, in this process or its workers), in the
    network (on its device) and making records from its shares (CPU)."""

    def __init__(self):
        self.preparing = 0.0
        self.network = 0.0
        self.records = 0.0


_worker_preparer: StructurePreparer | None = None


def _start_preparing_worker(
    fingerprint_shape: tuple[int, int],
    grid: ConditionGrid,
    match_config: MatchConfig,
    limits: tuple[int, int, int],
    channel_losses: tuple[str, ...] = (),
    tree_fragments: bool = False,
    with_bits: bool = True,
) -> None:
    """A worker process's preparer, made in the worker: an RDKit fingerprint generator does not cross a process."""
    global _worker_preparer
    torch.set_num_threads(1)
    max_bonds, max_trained_fragments, max_atoms = limits
    _worker_preparer = StructurePreparer(
        StructureFingerprinter(*fingerprint_shape, cache_size=0),
        grid,
        match_config,
        max_bonds,
        max_trained_fragments,
        max_atoms,
        channel_losses,
        tree_fragments,
        with_bits,
    )


def _prepared_part(rows: Sequence[tuple[str, str]]) -> list[PreparedStructure]:
    return [_worker_preparer.prepare(key, smiles) for key, smiles in rows]


class RecordMaker:
    """Makes the synthetic records of structures with a trained fragment generator under the preparer's grid.

    With `workers` over 1, the structures are read (`StructurePreparer`, RDKit, the larger part of a record's cost)
    by that many worker processes, started the first time they are needed. They are spawned, not forked: the run that
    asks may hold the GPU. A record is the same whoever read its structure."""

    def __init__(
        self,
        network: FragmentGeneratorNetwork,
        preparer: StructurePreparer,
        device: torch.device,
        *,
        kept_ions: int = KEPT_IONS,
        workers: int = 0,
        extra_networks: Sequence[FragmentGeneratorNetwork] = (),
        member_adducts: Sequence[Sequence[str]] | None = None,
        on_prepared: Callable[[Sequence[PreparedStructure]], None] | None = None,
        feature_cache: FragmentFeatureCache | None = None,
    ):
        all_networks = (network, *extra_networks)
        for member in all_networks:
            if tuple(preparer.channel_losses) != tuple(member.config.channel_losses):
                raise ValueError(
                    f"the preparer reads the channels of losses {preparer.channel_losses} and the generator scores "
                    f"{member.config.channel_losses}: a record must hold the channels its network scores"
                )
            if member.config.max_bonds != network.config.max_bonds:
                raise ValueError("ensemble networks break a different number of bonds: they cannot share features")
        if member_adducts is not None:
            if len(member_adducts) != len(all_networks):
                raise ValueError(
                    f"member_adducts length ({len(member_adducts)}) must match ensemble size ({len(all_networks)})"
                )
            resolved_adducts = tuple(tuple(adducts) for adducts in member_adducts)
            for member, adducts in zip(all_networks, resolved_adducts, strict=True):
                unknown = [adduct for adduct in adducts if adduct not in member.config.adducts]
                if unknown:
                    raise ValueError(
                        f"member_adducts {unknown!r} are not in member.config.adducts {member.config.adducts!r}"
                    )
        else:
            resolved_adducts = tuple(tuple(member.config.adducts) for member in all_networks)
        adduct_members: list[tuple[int, ...]] = []
        for adduct in preparer.grid.adducts:
            supported = supporting_member_indices(resolved_adducts, adduct)
            if not supported:
                all_supported = sorted({a for adducts in resolved_adducts for a in adducts})
                raise ValueError(
                    f"no ensemble network supports grid adduct {adduct!r}: supported adducts are {all_supported}"
                )
            adduct_members.append(supported)
        self.network = network.eval()
        self.networks = tuple(member.eval() for member in all_networks)
        self.preparer = preparer
        self.grid = preparer.grid
        self.device = device
        self.kept_ions = kept_ions
        self.workers = workers
        self.on_prepared = on_prepared
        self.feature_cache = (
            feature_cache
            if (
                feature_cache is not None
                and preparer.max_bonds == feature_cache.max_bonds
                and preparer.max_atoms == MAX_ATOMS
            )
            else None
        )
        self.timing = RecordTiming()
        self._member_adducts = resolved_adducts
        self._adduct_members = tuple(adduct_members)
        self._active_members = frozenset(m for members in self._adduct_members for m in members)
        settings = len(self.grid.settings)
        member_condition_rows: list[dict[int, torch.Tensor]] = []
        for m_idx, member in enumerate(self.networks):
            rows_by_adduct: dict[int, torch.Tensor] = {}
            for adduct_idx, active in enumerate(self._adduct_members):
                if m_idx in active:
                    rows = np.stack(
                        [
                            condition_row(
                                member.config.adducts, self.grid.conditions[self.grid.column(adduct_idx, setting)]
                            )
                            for setting in range(settings)
                        ]
                    )
                    rows_by_adduct[adduct_idx] = torch.from_numpy(rows)
            member_condition_rows.append(rows_by_adduct)
        self._member_condition_rows = tuple(member_condition_rows)
        self._pool: Pool | None = None

    def records(self, structures: Sequence[tuple[str, str]]) -> list[SyntheticRecord]:
        """The records of `structures` (structure key, SMILES), in their order; exposure 0 (unseen) for all. Made
        `RECORDS_AT_ONCE` at a time: the features of a whole list are never held (one PubChem window of 44,240
        structures passed 22 GB). With worker processes and multiple slices, prefetches slice k+1 on CPU workers while
        the network scores slice k (identical slice boundaries and order: bit-exact)."""
        slices = [structures[start : start + RECORDS_AT_ONCE] for start in range(0, len(structures), RECORDS_AT_ONCE)]
        if not slices:
            return []
        found: list[SyntheticRecord] = []
        if self.workers <= 1 or len(slices) == 1:
            for chunk in slices:
                prepared = self._prepared(chunk)
                if self.feature_cache is not None:
                    self.feature_cache.remember_prepared(prepared)
                if self.on_prepared is not None:
                    self.on_prepared(prepared)
                found += self.made(prepared)
            return found

        pending = self._submit_prepared(slices[0])
        for index in range(len(slices)):
            if pending is not None:
                started = time.perf_counter()
                prepared = [structure for part in pending.get() for structure in part]
                self.timing.preparing += time.perf_counter() - started
            else:
                prepared = self._prepared(slices[index])
            pending = self._submit_prepared(slices[index + 1]) if index + 1 < len(slices) else None
            if self.feature_cache is not None:
                self.feature_cache.remember_prepared(prepared)
            if self.on_prepared is not None:
                self.on_prepared(prepared)
            found += self.made(prepared)
        return found

    def close(self) -> None:
        """Stop the worker processes, if any were started."""
        if self._pool is not None:
            self._pool.terminate()
            self._pool = None

    def _ensure_pool(self) -> Pool:
        if self._pool is None:
            preparer = self.preparer
            fingerprinter = preparer.fingerprinter
            self._pool = multiprocessing.get_context("spawn").Pool(
                self.workers,
                initializer=_start_preparing_worker,
                initargs=(
                    (fingerprinter.radius, fingerprinter.size),
                    preparer.grid,
                    preparer.match_config,
                    (preparer.max_bonds, preparer.max_trained_fragments, preparer.max_atoms),
                    preparer.channel_losses,
                    preparer.tree_fragments,
                    preparer.with_bits,
                ),
            )
        return self._pool

    def _submit_prepared(self, structures: Sequence[tuple[str, str]]):
        if self.workers <= 1 or len(structures) < 2 * PREPARED_AT_ONCE:
            return None
        pool = self._ensure_pool()
        parts = [
            list(structures[start : start + PREPARED_AT_ONCE]) for start in range(0, len(structures), PREPARED_AT_ONCE)
        ]
        return pool.map_async(_prepared_part, parts)

    def _prepared(self, structures: Sequence[tuple[str, str]]) -> list[PreparedStructure]:
        if self.workers <= 1 or len(structures) < 2 * PREPARED_AT_ONCE:
            started = time.perf_counter()
            prepared = [self.preparer.prepare(key, smiles) for key, smiles in structures]
            self.timing.preparing += time.perf_counter() - started
            return prepared
        pool = self._ensure_pool()
        started = time.perf_counter()
        parts = [
            list(structures[start : start + PREPARED_AT_ONCE]) for start in range(0, len(structures), PREPARED_AT_ONCE)
        ]
        prepared = [structure for part in pool.imap(_prepared_part, parts) for structure in part]
        self.timing.preparing += time.perf_counter() - started
        return prepared

    @torch.no_grad()
    def made(self, prepared: Sequence[PreparedStructure]) -> list[SyntheticRecord]:
        """The records of structures read by `StructurePreparer.prepare`, in their order."""
        started = time.perf_counter()
        work = [(position, s.features, s) for position, s in enumerate(prepared) if s.state == RecordState.OK]
        work.sort(key=lambda item: item[1].fragments.fragment_count)
        member_rows = tuple(
            {adduct_idx: rows.to(self.device) for adduct_idx, rows in rows_by_adduct.items()}
            for rows_by_adduct in self._member_condition_rows
        )
        ions: dict[int, list] = {}
        cpu_seconds = time.perf_counter() - started
        for chunk in passes(work):
            network_started = time.perf_counter()
            batch = generator_batch(
                [features for _, features, _ in chunk],
                [structure.channel_valid for *_, structure in chunk],
                np.zeros((len(chunk), 1), dtype=np.float32),
            ).to(self.device)
            encoded_list = [
                member.encode(batch) if m_idx in self._active_members else None
                for m_idx, member in enumerate(self.networks)
            ]
            kept = [
                self._kept(encoded_list, member_rows, adduct, [s for *_, s in chunk])
                for adduct in range(len(self.grid.adducts))
            ]
            records_started = time.perf_counter()
            self.timing.network += records_started - network_started
            for row, (position, features, structure) in enumerate(chunk):
                ions[position] = [
                    self._ions(features, structure.ions[adduct], *(values[row] for values in kept[adduct]))
                    for adduct in range(len(self.grid.adducts))
                ]
            cpu_seconds += time.perf_counter() - records_started
        records_started = time.perf_counter()
        found = [self._record(structure, ions.get(position)) for position, structure in enumerate(prepared)]
        self.timing.records += cpu_seconds + time.perf_counter() - records_started
        return found

    def _kept(
        self,
        encoded_list: Sequence,
        member_rows: Sequence[dict[int, torch.Tensor]],
        adduct: int,
        structures: list[PreparedStructure],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each candidate of the pass, under one adduct: the places of its kept ions [C, K], their shares under
        each setting [C, K, settings] and each one's tallest channel [C, K]. The channels of one ion add their shares
        on the device; the ions with the largest share at any setting are kept."""
        settings = len(self.grid.settings)
        count = len(structures)
        active = self._adduct_members[adduct]
        channels = encoded_list[active[0]].channel_valid.shape[1]
        largest = max(len(s.ions[adduct].mzs) for s in structures)
        ion_of_channel = np.full((count, channels), largest, dtype=np.int64)
        for row, structure in enumerate(structures):
            own = structure.ions[adduct].ion_of_channel
            ion_of_channel[row, : len(own)] = np.where(own == len(structure.ions[adduct].mzs), largest, own)
        index = torch.from_numpy(ion_of_channel).to(self.device)
        if len(active) == 1:
            m_idx = active[0]
            rows = member_rows[m_idx][adduct]
            shares = torch.stack(
                [
                    self.networks[m_idx].shares(encoded_list[m_idx], rows[setting].expand(count, -1)).exp()
                    for setting in range(settings)
                ],
                dim=1,
            )  # [C, settings, J]
        else:
            member_shares = [
                torch.stack(
                    [
                        self.networks[m_idx]
                        .shares(encoded_list[m_idx], member_rows[m_idx][adduct][setting].expand(count, -1))
                        .exp()
                        for setting in range(settings)
                    ],
                    dim=1,
                )
                for m_idx in active
            ]
            shares = torch.stack(member_shares, dim=0).mean(dim=0)
        summed = torch.zeros((count, settings, largest + 1), device=self.device, dtype=shares.dtype)
        summed.scatter_add_(2, index[:, None, :].expand(-1, settings, -1), shares)
        tallest = summed.max(dim=1).values
        tallest[:, largest] = -1.0
        _, places = tallest.topk(min(self.kept_ions, largest), dim=1)
        kept_shares = torch.gather(summed, 2, places[:, None, :].expand(-1, settings, -1)).transpose(1, 2)
        # Each ion's tallest channel: of the channels that reach their ion's largest share, the last.
        by_channel = shares.max(dim=1).values
        reaches = by_channel >= torch.gather(tallest, 1, index)
        candidates = torch.where(reaches, torch.arange(channels, device=self.device).expand(count, -1), -1)
        tallest_channel = torch.full((count, largest + 1), -1, device=self.device, dtype=torch.int64)
        tallest_channel.scatter_reduce_(1, index, candidates, reduce="amax")
        kept_channels = torch.gather(tallest_channel, 1, places)
        return places.cpu().numpy(), kept_shares.cpu().numpy(), kept_channels.cpu().numpy()

    def _ions(
        self,
        features: CandidateFeatures,
        adduct_ions: AdductIons,
        places: np.ndarray,
        shares: np.ndarray,
        channels: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One record's ions under one adduct from what `_kept` gave: m/z (float32, increasing), stored shares
        [ions, settings] (uint8) and the codes of their tallest channels (uint8)."""
        stored = np.round(np.sqrt(np.clip(shares.astype(np.float64), 0.0, None)) * SHARE_SCALE).astype(np.uint8)
        keep = (places < len(adduct_ions.mzs)) & (stored.max(axis=1) > 0)
        order = np.argsort(places[keep], kind="stable")
        places, stored, channels = places[keep][order], stored[keep][order], channels[keep][order]
        # A channel's code: (bonds broken - 1) x 5 + the place of its hydrogens moved among -2..+2; a channel of a

        # were for a generator without losses.
        slots = channel_slots(self.preparer.channel_losses)
        per_fragment = len(HYDROGEN_SHIFTS) * slots
        bonds = features.fragments.bonds_broken[channels // per_fragment]
        within = channels % per_fragment
        codes = (within % slots) * 2 * len(HYDROGEN_SHIFTS) + (bonds - 1) * len(HYDROGEN_SHIFTS) + within // slots
        return adduct_ions.mzs[places].astype(np.float32), np.ascontiguousarray(stored), codes.astype(np.uint8)

    def _record(self, structure: PreparedStructure, ions: list | None) -> SyntheticRecord:
        made = ions if structure.state == RecordState.OK and ions is not None else []
        return SyntheticRecord(
            structure_key=structure.structure_key,
            smiles=structure.smiles,
            exact_mass=structure.exact_mass,
            formula=structure.formula,
            state=structure.state,
            exposure=structure.exposure,
            atom_count=structure.atom_count,
            fragment_count=structure.fragment_count,
            bits=structure.bits,
            mzs=tuple(mzs for mzs, _, _ in made),
            shares=tuple(shares for _, shares, _ in made),
            channels=tuple(codes for _, _, codes in made),
        )
