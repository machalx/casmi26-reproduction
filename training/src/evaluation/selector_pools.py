
import hashlib
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from src.candidates.datamodels import PooledCandidate, World
from src.candidates.selector_features import OUTSIDE_SOURCE_GROUPS
from src.common.datamodels import FrozenModel
from src.evaluation.repository.kept_pool_repository import KeptMolecule, KeptPools
from src.forward.datamodels import LandedSpectrum

# The worlds made from a PubChem-world run, in the order they are kept.
MADE_WORLDS = (World.DATABASE, World.PUBCHEM, World.NOWHERE)


class WorldCounts(FrozenModel):
    """What one world made of a split: its molecules, those with their true structure in the pool, and the answers
    added (the `database` world's)."""

    split: str
    molecules: int
    in_pool: int
    answers_added: int


def world_split(split: str, world: World) -> str:
    """The kept split of a world made from `split`: `s-public.nowhere`."""
    return f"{split}.{world.value}"


class SelectorPools:

    def __init__(self, mass_tolerance_ppm: float = 10.0):
        # The largest mass error of a scored answer added to the `database` world: the pipeline's own tolerance.
        self.mass_tolerance_ppm = mass_tolerance_ppm

    def worlds(
        self,
        kept: KeptPools,
        keys: Mapping[str, Mapping[str, str | None]],
        *,
        selected_worlds: Sequence[World] = MADE_WORLDS,
    ) -> dict[World, tuple[KeptPools, WorldCounts]]:
        """The three worlds of `kept`, a split built in the PubChem world, with what each made. `keys` holds each
        molecule's connectivity keys of its true formula's candidates. Raises ValueError for a split whose true
        structures PubChem does not hold."""
        if not kept.pubchem_holds_solutions:
            raise ValueError(
                f"{kept.split} masks its true structures' PubChem copies: the worlds are made from a split "
                "built in the PubChem world"
            )
        made: dict[World, tuple[KeptPools, WorldCounts]] = {}
        for world in selected_worlds:
            molecules, in_pool, added = [], 0, 0
            for molecule in kept.molecules:
                truth = _truth(molecule, keys[molecule.molecule_id])
                pool, answer_added = self._pool(molecule, truth, world)
                molecules.append(molecule.model_copy(update={"pool": tuple(pool), "stored_reciprocal_rank": None}))
                in_pool += any(candidate.smiles in truth for candidate in pool)
                added += answer_added
            split = world_split(kept.split, world)
            made[world] = (
                KeptPools(run_id=kept.run_id, split=split, pubchem_holds_solutions=True, molecules=tuple(molecules)),
                WorldCounts(split=split, molecules=len(molecules), in_pool=in_pool, answers_added=added),
            )
        return made

    def _pool(self, molecule: KeptMolecule, truth: frozenset[str], world: World) -> tuple[list[PooledCandidate], bool]:
        if world == World.PUBCHEM:
            return list(molecule.pool), False
        pool = []
        for candidate in molecule.pool:
            if candidate.smiles not in truth:
                pool.append(candidate)
            elif world == World.DATABASE:
                pool.append(candidate.model_copy(update={"groups": frozenset()}))
            elif candidate.groups - OUTSIDE_SOURCE_GROUPS:
                pool.append(candidate.model_copy(update={"groups": candidate.groups - OUTSIDE_SOURCE_GROUPS}))
        answer = molecule.answer
        if (
            world == World.DATABASE
            and not any(candidate.smiles in truth for candidate in pool)
            and answer is not None
            and abs(answer.mass_error_ppm) <= self.mass_tolerance_ppm
        ):
            pool.append(answer.model_copy(update={"groups": frozenset()}))
            return pool, True
        return pool, False


def _truth(molecule: KeptMolecule, keys: Mapping[str, str | None]) -> frozenset[str]:
    true_key = keys.get(molecule.true_smiles)
    if true_key is None:
        return frozenset({molecule.true_smiles})
    return frozenset(smiles for smiles, key in keys.items() if key == true_key) | {molecule.true_smiles}


# The suffixes of a split's two parts when some of its molecules are held out of every fit: `s-timstof-held.nowhere`.
HELD_SUFFIX, FIT_SUFFIX = "-held", "-fit"


def _sha256_prefix_ids(by_key: Mapping[str, Sequence[str]], count: int) -> frozenset[str]:
    held: list[str] = []
    for key in sorted(by_key, key=lambda text: hashlib.sha256(text.encode()).hexdigest()):
        if len(held) >= count:
            break
        held.extend(by_key[key])
    return frozenset(held)


def canonical_held_out_ids(
    solution: Mapping[str, str], key_of: Callable[[str], str | None], count: int
) -> frozenset[str]:
    """Deterministic `count` held-out molecule IDs grouped by connectivity key SHA-256 over a full split roster."""
    by_key: dict[str, list[str]] = {}
    for molecule_id, smiles in solution.items():
        key = key_of(smiles) or smiles
        by_key.setdefault(key, []).append(molecule_id)
    return _sha256_prefix_ids(by_key, count)


def held_out_ids(kept: KeptPools, keys: Mapping[str, Mapping[str, str | None]], count: int) -> frozenset[str]:
    """The molecules of `kept` held out of every fit: the first connectivity keys of their true structures by the
    SHA-256 of the key, until `count` molecules are held (a key's molecules all together, so a few more may be).
    A true structure without a key stands for itself."""
    by_key: dict[str, list[str]] = {}
    for molecule in kept.molecules:
        key = keys[molecule.molecule_id].get(molecule.true_smiles) or molecule.true_smiles
        by_key.setdefault(key, []).append(molecule.molecule_id)
    return _sha256_prefix_ids(by_key, count)


def split_part(kept: KeptPools, molecule_ids: frozenset[str], suffix: str, inside: bool) -> KeptPools:
    """The molecules of a world's split `<split>.<world>` in (`inside`) or out of `molecule_ids`, as the split
    `<split><suffix>.<world>`."""
    split, _, world = kept.split.rpartition(".")
    return kept.model_copy(
        update={
            "split": f"{split}{suffix}.{world}",
            "molecules": tuple(m for m in kept.molecules if (m.molecule_id in molecule_ids) == inside),
        }
    )


def world_landed(rows: Sequence[LandedSpectrum], source: KeptPools, made: KeptPools) -> list[LandedSpectrum]:
    """The landed shares of a world made from `source` (or a part of one), from `source`'s kept landed shares: each
    of a made pool's candidates takes its row by SMILES. A candidate `source`'s pool does not hold (the `database`
    world's added answer) has no generated spectrum: nothing lands, and the peak reader leaves it at form C's score.
    A molecule of `source` not in `made` is dropped."""
    pools = {molecule.molecule_id: molecule.pool for molecule in source.molecules}
    made_pools = {molecule.molecule_id: molecule.pool for molecule in made.molecules}
    derived = []
    for row in rows:
        if row.molecule_id not in made_pools:
            continue
        at = {candidate.smiles: position for position, candidate in enumerate(pools[row.molecule_id])}
        index = np.array([at.get(candidate.smiles, -1) for candidate in made_pools[row.molecule_id]], dtype=np.int64)
        held = index >= 0
        safe = np.where(held, index, 0)

        def picked(values: np.ndarray, held=held, safe=safe) -> np.ndarray:
            chosen = np.asarray(values)[safe]
            return np.where(held.reshape((-1,) + (1,) * (chosen.ndim - 1)), chosen, np.zeros_like(chosen))

        derived.append(
            row.model_copy(
                update={
                    "landed": picked(row.landed),
                    "rest": picked(row.rest),
                    "lost": picked(row.lost),
                    "generated": picked(row.generated).astype(bool) & held,
                }
            )
        )
    return derived
