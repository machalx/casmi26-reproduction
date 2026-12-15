
import hashlib
import math
import multiprocessing
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Protocol

import numpy as np
from pydantic import ConfigDict

from src.candidates.base import BasePoolOrderer
from src.candidates.datamodels import Candidate, PooledCandidate, PoolGroupName, SelectorForm, World, WorldPrior
from src.candidates.peak_reader import CompactPeakTokens, PeakTokensLike, peak_tokens
from src.candidates.selector_features import (
    STANDING_ROW_TERMS,
    TermsOrder,
    candidate_world,
    constant_terms,
    judge_columns,
    pool_features,
    pool_kinds,
    pool_levels,
    standardized_terms,
)
from src.candidates.selector_fit import LabelledPool
from src.candidates.selector_network import NetworkInputs, network_inputs
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.datamodels import FrozenModel
from src.evaluation.pool_funnel import MASKED_GROUPS, PoolFunnel, absent_connectivity_keys
from src.evaluation.repository.kept_pool_repository import KeptMolecule, KeptPools
from src.evaluation.submission import TOP_K
from src.evaluation.tuning_exam import (
    CLASS_1_OWN_SPLIT,
    CLASS_1_SPLIT,
    CLASS_2_COCONUT_SPLIT,
    CLASS_2_PUBLIC_SPLIT,
    CLASS_2_TIMSTOF_SPLIT,
    CLASS_3_PUBLIC_SPLIT,
    CLASS_3_TIMSTOF_SPLIT,
    FAR_CLASS_3_SPLIT,
    FAR_PUBCHEM_ONLY_SPLIT,
    PUBCHEM_ONLY_PUBLIC_SPLIT,
    PUBCHEM_ONLY_TIMSTOF_SPLIT,
    TEST_MAKE_UP,
)
from src.evaluation.validation_split import PUBCHEM_ONLY_SPLIT, TYPICAL_COVERAGE_SPLIT, NoveltyProtocol
from src.forward.datamodels import LandedSpectrum


CELLS = (CLASS_1_SPLIT, CLASS_2_COCONUT_SPLIT, FAR_PUBCHEM_ONLY_SPLIT, FAR_CLASS_3_SPLIT)

# `t1` without the mirror copies of each molecule's query spectra.
CELL_TWINS = {CLASS_1_OWN_SPLIT: CLASS_1_SPLIT}
SPLIT_WORLDS = {
    CLASS_1_SPLIT: World.REFERENCES,
    CLASS_1_OWN_SPLIT: World.REFERENCES,
    CLASS_2_COCONUT_SPLIT: World.DATABASE,
    CLASS_2_PUBLIC_SPLIT: World.DATABASE,
    CLASS_2_TIMSTOF_SPLIT: World.DATABASE,
    FAR_PUBCHEM_ONLY_SPLIT: World.PUBCHEM,
    PUBCHEM_ONLY_PUBLIC_SPLIT: World.PUBCHEM,
    PUBCHEM_ONLY_TIMSTOF_SPLIT: World.PUBCHEM,
    FAR_CLASS_3_SPLIT: World.NOWHERE,
    CLASS_3_PUBLIC_SPLIT: World.NOWHERE,
    CLASS_3_TIMSTOF_SPLIT: World.NOWHERE,
}

# reading is given at.
SPEC_0047_MAKE_UP = WorldPrior(**{SPLIT_WORLDS[split].value: share for split, share in TEST_MAKE_UP.items()})
S28_MAKE_UP = WorldPrior(references=0.20, database=0.17, pubchem=0.17, nowhere=0.46)
NAMED_MAKE_UPS = {"0047": SPEC_0047_MAKE_UP, "s28": S28_MAKE_UP}


VALIDATION_SPLIT_WORLDS = {
    TYPICAL_COVERAGE_SPLIT: World.REFERENCES,
    NoveltyProtocol.P2.value: World.DATABASE,
    PUBCHEM_ONLY_SPLIT: World.PUBCHEM,
    NoveltyProtocol.P3.value: World.NOWHERE,
}
FOLDS = 5


def split_world(split: str) -> World:
    """The world of a split's molecules: a selector pool's split names it after a dot (`s-public.nowhere`), a cell or
    an exam split by what it is. Raises ValueError for a split of no world (one of the 250's)."""
    if "." in split:
        return World(split.rsplit(".", 1)[1])
    if split not in SPLIT_WORLDS:
        raise ValueError(f"the split {split} is of no world a selector knows: {sorted(SPLIT_WORLDS)}")
    return SPLIT_WORLDS[split]


def read_world(split: str) -> World:
    if split in VALIDATION_SPLIT_WORLDS:
        return VALIDATION_SPLIT_WORLDS[split]
    return split_world(split)


class ReadMolecule(FrozenModel):
    """One molecule of a split, ready to be ranked and fitted to."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    split: str
    world: World
    molecule: KeptMolecule
    # The kept run the pool is read from: two runs of one split hold the same molecule ids (`--pools-out-of-fold`,

    run_id: str = ""
    # The SMILES that are the true structure, by connectivity key, and the masked copies of a class 3 split.
    truth: frozenset[str]
    masked: frozenset[tuple[str, str]]
    absent: frozenset[str]
    # The first candidate of the pool that is the true structure and alive (not a masked copy); -1 when none is.
    label: int
    # What the folds are cut by: the true structure's connectivity key, or its structure key when it has none.
    fold_name: str
    # The run's own reciprocal rank, when kept.
    stored_reciprocal_rank: float | None

    @property
    def molecule_id(self) -> str:
        return self.molecule.molecule_id


def fitted_only_for_kaggle(split: str) -> bool:
    """Whether a split is read by a selector and fitted to only for Kaggle (`selector fit --everything`, the split
    named in `--pools`): the cells and the 250's splits (`p1-typical`, `p1-3-refs`, `p2`, ...)."""
    return (
        split in CELLS
        or split in CELL_TWINS
        or split in VALIDATION_SPLIT_WORLDS
        or ("." not in split and split.startswith("p"))
    )


def fit_members(
    molecules: Sequence[ReadMolecule],
    cell_count: int,
    folds: np.ndarray,
    held: int,
    control: str | None,
    read_joins_fit: bool = False,
    pools_out_of_fold: bool = False,
) -> list[int]:

    def fitted(i: int, molecule: ReadMolecule) -> bool:
        if pools_out_of_fold:
            out_of_fold = i >= cell_count and folds[i] != held
            return out_of_fold and (read_joins_fit or molecule.split not in VALIDATION_SPLIT_WORLDS)
        if molecule.split in VALIDATION_SPLIT_WORLDS:
            return read_joins_fit and (i >= cell_count or folds[i] != held)
        return i >= cell_count or (folds[i] != held and (control is not None or molecule.world == World.REFERENCES))

    return [i for i, molecule in enumerate(molecules) if fitted(i, molecule)]


def parse_make_up(text: str) -> WorldPrior:
    """`0047`, `s28`, or four shares `R,D,P,N` (references, database, pubchem, nowhere), normalized to sum to 1."""
    if text in NAMED_MAKE_UPS:
        return NAMED_MAKE_UPS[text]
    values = [float(value) for value in text.split(",")]
    if len(values) != len(World):
        raise ValueError(f"a make-up is four shares R,D,P,N, not {text!r}")
    return WorldPrior.normalized(dict(zip(World, values, strict=True)))


class RememberingKeyer(ConnectivityKeyer):
    """A connectivity keyer that keeps every key it computed in a dict it can hand on: forked readers send theirs
    back, so that each key is computed once in a reading."""

    def __init__(self, known: Mapping[str, str | None] | None = None):
        super().__init__(cache_size=0)
        self.known: dict[str, str | None] = dict(known or {})
        self.new: dict[str, str | None] = {}
        self.key = self._remembered

    def _remembered(self, smiles: str) -> str | None:
        if smiles not in self.known:
            self.known[smiles] = self.new[smiles] = self._key(smiles)
        return self.known[smiles]

    def learn(self, smiles: Iterable[str], workers: int = 0) -> int:
        """Keys each of `smiles` it does not know yet, on `workers` forked processes (0, or a few to key: here), and         remembers them; returns how many it keyed."""
        missing = [text for text in dict.fromkeys(smiles) if text not in self.known]
        if workers == 0 or len(missing) < LEARNED_IN_PROCESS:
            for text in missing:
                self.key(text)
            return len(missing)
        chunks = [missing[start : start + LEARN_CHUNK] for start in range(0, len(missing), LEARN_CHUNK)]
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            for chunk, keys in zip(chunks, pool.imap(_keys_of, chunks), strict=True):
                found = dict(zip(chunk, keys, strict=True))
                self.known.update(found)
                self.new.update(found)
        return len(missing)


# `RememberingKeyer.learn` keys fewer than this many structures in its own process, and the rest in chunks this
# large.
LEARNED_IN_PROCESS, LEARN_CHUNK = 2_000, 2_000


def _keys_of(smiles: Sequence[str]) -> list[str | None]:
    """The connectivity key of each of `smiles`, in a forked process of `RememberingKeyer.learn`."""
    keyer = ConnectivityKeyer(cache_size=0)
    return [keyer.key(text) for text in smiles]


def read_molecules(kept: KeptPools, keys: Mapping[str, Mapping[str, str | None]], world: World) -> list[ReadMolecule]:
    """Each molecule of `kept` with its truth and label, as `PoolFunnel.molecule` reads them; `keys` holds each
    molecule's connectivity keys of its true formula's candidates (`true_formula_keys`)."""
    true_keys = [keys[molecule.molecule_id].get(molecule.true_smiles) for molecule in kept.molecules]
    absent = absent_connectivity_keys(true_keys, kept.pubchem_holds_solutions)
    molecules = []
    for molecule, true_key in zip(kept.molecules, true_keys, strict=True):
        molecule_keys = keys[molecule.molecule_id]
        truth = frozenset(s for s, key in molecule_keys.items() if key == true_key) if true_key else frozenset()
        masked = (
            frozenset((c.structure_key, c.smiles) for c in molecule.pool if c.groups & MASKED_GROUPS)
            if absent
            else frozenset()
        )
        label = next(
            (
                place
                for place, candidate in enumerate(molecule.pool)
                if candidate.smiles in truth
                and not (absent and (candidate.structure_key, candidate.smiles) in masked and true_key in absent)
            ),
            -1,
        )
        molecules.append(
            ReadMolecule(
                split=kept.split,
                run_id=kept.run_id,
                world=world,
                molecule=molecule,
                truth=truth,
                masked=masked,
                absent=absent,
                label=label,
                fold_name=true_key or molecule.true_structure_key or molecule.molecule_id,
                stored_reciprocal_rank=molecule.stored_reciprocal_rank,
            )
        )
    return molecules


def structure_folds(
    molecules: Sequence[ReadMolecule], seed: int, folds: int = FOLDS, stable: bool = False
) -> np.ndarray:
    """Each molecule's fold: the distinct fold names, sorted, permuted by `seed`, dealt into `folds`."""
    if stable:
        return np.array([stable_fold(molecule.fold_name, seed, folds) for molecule in molecules], dtype=np.int64)
    distinct = sorted({molecule.fold_name for molecule in molecules})
    fold_of = dict(zip(distinct, np.random.default_rng(seed).permutation(len(distinct)) % folds, strict=True))
    return np.array([fold_of[molecule.fold_name] for molecule in molecules], dtype=np.int64)


def stable_fold(fold_name: str, seed: int, folds: int = FOLDS) -> int:
    """The fold of one structure by its name and the seed alone: the first eight bytes of the SHA-256 of
    `seed:fold_name`, modulo `folds`. The same on every machine and in every reading, whatever else is read."""
    digest = hashlib.sha256(f"{seed}:{fold_name}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % folds


def pool_weights(
    molecules: Sequence[ReadMolecule], make_up: WorldPrior, members: Sequence[int] | None = None
) -> np.ndarray:
    """A pool's weight in a fit: its world's share of the make-up over that world's molecules, those without their     true structure in the pool counted too."""
    chosen = range(len(molecules)) if members is None else members
    counts = Counter(molecules[position].world for position in chosen)
    weights = np.zeros(len(molecules))
    for position in chosen:
        world = molecules[position].world
        weights[position] = make_up.share(world) / counts[world]
    return weights


def guard_leads(molecule: KeptMolecule, guard_confidence: float | None) -> np.ndarray:
    """Which candidates of the pool the guard leads."""
    if guard_confidence is None:
        return np.zeros(len(molecule.pool), dtype=bool)
    return np.array([(c.library_score or 0.0) >= guard_confidence for c in molecule.pool], dtype=bool)


class SelectorPool(FrozenModel):
    """A molecule's pool as a selector reads it, with the rows the guard leaves to the selector."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # [candidates, features]: `terms-v1`'s terms or `pool-v1`'s row, computed on the whole pool.
    features: np.ndarray
    # The form `constants`: the penalized groups of each candidate, and whether an unpenalized group frees it.
    groups: np.ndarray
    unpenalized: np.ndarray
    # The candidates the guard does not lead.
    rows: np.ndarray
    # The form `network`: the pool's peak tokens, and each candidate's score by the hand-set numbers.
    peak_tokens: PeakTokensLike | None = None
    hand_scores: np.ndarray | None = None
    # `sel-n1`: the pool's network inputs.
    network_inputs: NetworkInputs | None = None


def selector_pools(
    molecules: Sequence[ReadMolecule],
    form: SelectorForm,
    terms_order: TermsOrder,
    guard_confidence: float | None,
    landed: Mapping[tuple[str, str, str], Sequence[LandedSpectrum]] | None = None,
    reader: str = "sel-n0",
    feature_set: str | None = None,
) -> list[SelectorPool]:
    """Each molecule's pool in the form's features, computed on its whole pool (the decoder's share and the pool's
    spreads are taken over it). The form `network` reads each molecule's kept landed shares, by run, split and molecule;
    a molecule without them has no token. A standardized `feature_set` (`terms-z-v1`, `landed-z-v1` and their `z50`
    twins) standardizes the terms within each pool; the hand-set order that cuts a pool in training stays the raw
    terms'."""
    pools = []
    for molecule in molecules:
        pool = molecule.molecule.pool
        rows = np.flatnonzero(~guard_leads(molecule.molecule, guard_confidence))
        if form in (SelectorForm.CONSTANTS, SelectorForm.NETWORK):
            terms = constant_terms(pool, terms_order, standing_present=standing_present(molecule, terms_order))
            read_terms = standardized_terms(terms, feature_set, terms_order) if feature_set else terms
            network = form == SelectorForm.NETWORK
            rows_landed = (landed or {}).get((molecule.run_id, molecule.split, molecule.molecule_id), ())
            pools.append(
                SelectorPool(
                    features=read_terms.terms,
                    groups=terms.groups,
                    unpenalized=terms.unpenalized,
                    rows=rows,
                    peak_tokens=peak_tokens(rows_landed, len(pool)) if network and reader == "sel-n0" else None,
                    network_inputs=network_inputs(pool, rows_landed, with_features=reader == "sel-n1")
                    if network and reader in ("sel-n1", "sel-n1-spectra")
                    else None,
                    hand_scores=terms.scores(terms_order.hand_set) if network else None,
                )
            )
        else:
            pools.append(
                SelectorPool(
                    features=pool_features(pool),
                    groups=np.zeros((len(pool), 0), dtype=bool),
                    unpenalized=np.zeros(len(pool), dtype=bool),
                    rows=rows,
                )
            )
    return pools


def swapped_tokens(pools: Sequence[SelectorPool], rng: np.random.Generator) -> list[SelectorPool]:
    swapped = []
    for pool in pools:
        tokens = pool.peak_tokens
        inputs = pool.network_inputs
        if inputs is not None:
            own = np.flatnonzero(inputs.generated)
            order = np.arange(len(inputs.generated))
            order[own] = rng.permutation(own)
            moved = inputs.rows(order)
            # The landed shares move; the candidate's own features stay.
            swapped.append(
                pool.model_copy(update={"network_inputs": moved.model_copy(update={"features": inputs.features})})
            )
            continue
        if tokens is None:
            swapped.append(pool)
            continue
        if isinstance(tokens, CompactPeakTokens):
            own = np.flatnonzero(tokens.has_tokens_mask())
            order = np.arange(tokens.num_candidates)
        else:
            own = np.flatnonzero(tokens.weights.sum(axis=1) > 0)
            order = np.arange(len(tokens.tokens))
        order[own] = rng.permutation(own)
        swapped.append(pool.model_copy(update={"peak_tokens": tokens.rows(order)}))
    return swapped


def standing_present(molecule: ReadMolecule, terms_order: TermsOrder) -> np.ndarray | None:
    if not molecule.absent or not set(terms_order.extra_terms) & set(STANDING_ROW_TERMS):
        return None
    dropped = dropped_copies(molecule)
    return ~dropped if dropped.any() else None


def standing_donors(names: Sequence[str], rng: np.random.Generator) -> list[int]:
    """For each molecule, the molecule whose pool its standing row is measured against under the swap control: the
    molecules in a drawn order, each given the next one of another fold name (another structure: a molecule's three
    worlds share its name and nearly its pool). A molecule keeps itself only when every molecule has its name.

    Example: the names (a, a, b) drawn in the order (2, 0, 1) give the third molecule the first, and the first and
    the second (one name) the third."""
    order = rng.permutation(len(names)).tolist()
    donors = list(range(len(names)))
    for place, molecule in enumerate(order):
        for step in range(1, len(order)):
            other = order[(place + step) % len(order)]
            if names[other] != names[molecule]:
                donors[molecule] = other
                break
    return donors


def swapped_standing(
    molecules: Sequence[ReadMolecule],
    pools: Sequence[SelectorPool],
    terms_order: TermsOrder,
    rng: np.random.Generator,
) -> list[SelectorPool]:
    if not set(terms_order.extra_terms) & set(STANDING_ROW_TERMS):
        raise ValueError("the swap control of the standing row needs a standing term among the extra terms")
    levels = [
        pool_levels(
            judge_columns(molecule.molecule.pool, terms_order),
            pool_kinds(molecule.molecule.pool),
            standing_present(molecule, terms_order),
        )
        for molecule in molecules
    ]
    donors = standing_donors([molecule.fold_name for molecule in molecules], rng)
    return [
        pool.model_copy(
            update={"features": constant_terms(molecule.molecule.pool, terms_order, levels[donors[position]]).terms}
        )
        for position, (molecule, pool) in enumerate(zip(molecules, pools, strict=True))
    ]


def labelled_pools(
    molecules: Sequence[ReadMolecule],
    pools: Sequence[SelectorPool],
    weights: np.ndarray,
    positions: Sequence[int],
    rng: np.random.Generator | None = None,
    columns: np.ndarray | None = None,
    true_twins_as_wrong: bool = False,
) -> list[LabelledPool]:
    """The labelled pools of the molecules at `positions`: a pool holding its true structure alive, which the guard     does not lead, and something to tell it from."""
    labelled = []
    for position in positions:
        molecule, pool = molecules[position], pools[position]
        rows = pool.rows
        if not true_twins_as_wrong and molecule.label >= 0:
            candidates = molecule.molecule.pool
            twins = np.array(
                [row != molecule.label and candidates[row].smiles in molecule.truth for row in rows.tolist()]
            )
            rows = rows[~twins] if len(twins) else rows
        if molecule.label < 0 or len(rows) < 2 or molecule.label not in set(rows.tolist()):
            continue
        label = int(np.flatnonzero(rows == molecule.label)[0]) if rng is None else int(rng.integers(len(rows)))
        features = pool.features[rows]
        labelled.append(
            LabelledPool(
                features=features if columns is None else features[:, columns],
                groups=pool.groups[rows],
                unpenalized=pool.unpenalized[rows],
                label=label,
                weight=float(weights[position]),
                molecule_world=molecule.world,
                true_world=candidate_world(molecule.molecule.pool[rows[label]]),
                peak_tokens=pool.peak_tokens.rows(rows) if pool.peak_tokens is not None else None,
                network_inputs=pool.network_inputs.rows(rows) if pool.network_inputs is not None else None,
                hand_scores=pool.hand_scores[rows] if pool.hand_scores is not None else None,
            )
        )
    return labelled


def fitted_shares(pools: Sequence[LabelledPool]) -> dict[World, float]:
    """Each world's share of the fit's weight, by the true candidate's world."""
    shares = dict.fromkeys(World, 0.0)
    for pool in pools:
        shares[pool.true_world] += pool.weight
    return shares


def pools_by_world(pools: Sequence[LabelledPool]) -> dict[World, dict[World, int]]:
    counts: dict[World, dict[World, int]] = {}
    for pool in pools:
        by_candidate = counts.setdefault(pool.molecule_world, {})
        by_candidate[pool.true_world] = by_candidate.get(pool.true_world, 0) + 1
    return counts


# ---- ranking, as the run builds it ---------------------------------------------------------------------------------


class SelectorRanker:
    """Each molecule's rank under an order, as the run builds its ranking: the pool ordered, the padding after it, a
    class 3 split's masked copies dropped, `submitted_groups` applied, one candidate a connectivity key."""

    def __init__(self, connectivity_keyer: RememberingKeyer, submitted_groups: Sequence[PoolGroupName] | None):
        self.connectivity_keyer = connectivity_keyer
        self.funnel = PoolFunnel(connectivity_keyer, [], submitted_groups)

    def rank(self, molecule: ReadMolecule, orderer: BasePoolOrderer) -> int | None:
        if not molecule.truth:
            return None
        ordered = orderer.ordered(list(molecule.molecule.pool))
        return self.funnel.true_rank(molecule.molecule, ordered, molecule.truth, set(molecule.masked), molecule.absent)

    def ranks(
        self,
        molecules: Sequence[ReadMolecule],
        orderer_of: Callable[[int], BasePoolOrderer],
        workers: int = 0,
    ) -> list[int | None]:
        """Every molecule's rank, the molecule at position `i` ordered by `orderer_of(i)`, on `workers` forked
        processes (0: in this one). The keys the workers compute come back to this keyer."""
        if workers == 0:
            return [self.rank(molecule, orderer_of(i)) for i, molecule in enumerate(molecules)]
        chunks = [list(range(start, len(molecules), workers * 4)) for start in range(workers * 4)]
        _WORK.update(ranker=self, molecules=molecules, orderer_of=orderer_of)
        try:
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                done = pool.map(_rank_chunk, chunks)
        finally:
            _WORK.clear()
        ranks: list[int | None] = [None] * len(molecules)
        for positions, (values, new) in zip(chunks, done, strict=True):
            for position, value in zip(positions, values, strict=True):
                ranks[position] = value
            self.connectivity_keyer.known.update(new)
        return ranks


_WORK: dict = {}


def _rank_chunk(positions: list[int]) -> tuple[list[int | None], dict[str, str | None]]:
    ranker: SelectorRanker = _WORK["ranker"]
    ranker.connectivity_keyer.new = {}
    molecules, orderer_of = _WORK["molecules"], _WORK["orderer_of"]
    values = [ranker.rank(molecules[position], orderer_of(position)) for position in positions]
    return values, ranker.connectivity_keyer.new


LEADER_COUNT = 5
LEADER_TERMS = ("library_score", "analog_score", "tower_score", "decoder_score", "fragment_explanation")


def candidate_groups(candidate: PooledCandidate) -> str:
    """A candidate's groups as one word: `database` for a candidate of no group, else the groups joined by `+`."""
    return "+".join(sorted(group.value for group in candidate.groups)) or "database"


def leader_rows(molecule: ReadMolecule, order: str, ordered: Sequence[Candidate | PooledCandidate]) -> list[dict]:
    """A reading aid (`selector validate --leaders`): the first `LEADER_COUNT` candidates of an order, each with its
    groups, whether it is the true structure and the terms' values; beside each, where the order puts the first live
    true candidate (by SMILES of the truth, masked copies skipped; the place in the order, not the submitted rank) and
    the groups of the true structure's row in the pool. An orderer gives `Candidate`s: each is read from the pool's
    row of its structure key, with the order's score beside it."""
    masked = set(molecule.masked)
    rows_by_key = {candidate.structure_key: candidate for candidate in molecule.molecule.pool}

    def true(candidate: Candidate | PooledCandidate) -> bool:
        return candidate.smiles in molecule.truth and (candidate.structure_key, candidate.smiles) not in masked

    true_place = next((place for place, candidate in enumerate(ordered, start=1) if true(candidate)), None)
    true_groups = candidate_groups(molecule.molecule.pool[molecule.label]) if molecule.label >= 0 else "not in pool"
    rows = []
    for place, candidate in enumerate(ordered[:LEADER_COUNT], start=1):
        row = rows_by_key.get(candidate.structure_key)
        rows.append(
            {
                "split": molecule.split,
                "molecule_id": molecule.molecule_id,
                "order": order,
                "place": place,
                "smiles": candidate.smiles,
                "score": getattr(candidate, "score", None),
                "groups": candidate_groups(row) if row is not None else "padding",
                "is_true": true(candidate),
                **{term: getattr(row, term, None) for term in LEADER_TERMS},
                "true_place": true_place,
                "true_groups": true_groups,
            }
        )
    return rows


def dropped_copies(molecule: ReadMolecule) -> np.ndarray:
    """Which pool candidates the ranking leaves out on a class 3 split: the masked copies of a structure the split
    treats as absent. Its own true structure's copies by SMILES; another molecule's by structure key, read as its
    connectivity key (the two agree but for a tautomer's canonical form)."""
    if not molecule.absent:
        return np.zeros(len(molecule.molecule.pool), dtype=bool)
    return np.array(
        [
            (candidate.structure_key, candidate.smiles) in molecule.masked
            and (candidate.smiles in molecule.truth or candidate.structure_key in molecule.absent)
            for candidate in molecule.molecule.pool
        ],
        dtype=bool,
    )


def selector_score_rows(
    molecule: ReadMolecule,
    scores: Sequence[float],
    guard_confidence: float | None,
    scale: float,
    fold: int,
    rank: int | None,
) -> list[dict]:
    dropped = dropped_copies(molecule)
    leads = guard_leads(molecule.molecule, guard_confidence)
    return [
        {
            "run_id": molecule.run_id,
            "split": molecule.split,
            "world": molecule.world.value,
            "molecule_id": molecule.molecule_id,
            "place": place,
            "structure_key": candidate.structure_key,
            "smiles": candidate.smiles,
            "score": float(score),
            "guard_led": bool(leads[place]),
            "library_score": candidate.library_score,
            "is_true": bool(candidate.smiles in molecule.truth and not dropped[place]),
            "dropped": bool(dropped[place]),
            "scale": float(scale),
            "fold": int(fold),
            "rank": -1 if rank is None else int(rank),
        }
        for place, (candidate, score) in enumerate(zip(molecule.molecule.pool, scores, strict=True))
    ]


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank is not None and rank <= TOP_K else 0.0


# ---- the comparison ------------------------------------------------------------------------------------------------


class CellReading(FrozenModel):
    """One cell's MRR@25 under a reading, paired against the parent's order on the same molecules."""

    split: str
    molecules: int
    mrr: float
    hit_1: float
    hit_5: float
    hit_25: float
    parent_mrr: float
    difference: float
    standard_error: float
    # The parent's correct leaders this reading displaced, and the leaders it gained.
    displaced: int
    gained: int


class LikeTheTestReading(FrozenModel):
    make_up: str
    difference: float
    standard_error: float


class PairedReading(FrozenModel):
    cells: tuple[CellReading, ...]
    test_like: tuple[LikeTheTestReading, ...]


class SplitMolecule(Protocol):
    """A molecule as a paired reading reads it: its split and its id (a `ReadMolecule`, or a replay's molecule)."""

    @property
    def split(self) -> str: ...

    @property
    def molecule_id(self) -> str: ...


def paired_reading(
    molecules: Sequence[SplitMolecule],
    ranks: Sequence[int | None],
    parent: Sequence[float],
    make_ups: Mapping[str, WorldPrior] = NAMED_MAKE_UPS,
    keep: Sequence[bool] | None = None,
) -> PairedReading:
    keep = keep if keep is not None else [True] * len(molecules)
    cells, differences = [], {}
    for split in dict.fromkeys(molecule.split for molecule in molecules):
        positions = [i for i, molecule in enumerate(molecules) if molecule.split == split and keep[i]]
        values = np.array([reciprocal_rank(ranks[i]) for i in positions], dtype=np.float64)
        before = np.array([parent[i] for i in positions], dtype=np.float64)
        difference = values - before
        differences[split] = {molecules[i].molecule_id: d for i, d in zip(positions, difference, strict=True)}
        count = len(positions)
        cells.append(
            CellReading(
                split=split,
                molecules=count,
                mrr=float(values.mean()) if count else 0.0,
                hit_1=float(np.mean(values == 1.0)) if count else 0.0,
                hit_5=float(np.mean(values >= 0.2)) if count else 0.0,
                hit_25=float(np.mean(values > 0.0)) if count else 0.0,
                parent_mrr=float(before.mean()) if count else 0.0,
                difference=float(difference.mean()) if count else 0.0,
                standard_error=float(difference.std(ddof=1) / math.sqrt(count)) if count > 1 else 0.0,
                displaced=int(((before == 1.0) & (values < 1.0)).sum()),
                gained=int(((before < 1.0) & (values == 1.0)).sum()),
            )
        )
    test_like = []
    # A cell's twin (`t1-own`) stands in for the cell when the cell itself is not read.
    for twin, cell in CELL_TWINS.items():
        if twin in differences and cell not in differences:
            differences[cell] = differences.pop(twin)
    if all(split in differences for split in CELLS):
        for name, make_up in make_ups.items():
            test_like.append(LikeTheTestReading(make_up=name, **difference_like_the_test(differences, make_up)))
    return PairedReading(cells=tuple(cells), test_like=tuple(test_like))


def difference_like_the_test(differences: Mapping[str, Mapping[str, float]], make_up: WorldPrior) -> dict[str, float]:
    """The make-up's weighted sum of the cells' mean differences, and its standard error: the cells' variances, and
    the covariance of `t2-far-pubchem` and `t3-far` over the molecules they share."""
    total = variance = 0.0
    for split in CELLS:
        values = np.array(list(differences[split].values()), dtype=np.float64)
        weight = make_up.share(SPLIT_WORLDS[split])
        if len(values):
            total += weight * values.mean()
        if len(values) > 1:
            variance += weight**2 * values.var(ddof=1) / len(values)
    far, pubchem = differences[FAR_CLASS_3_SPLIT], differences[FAR_PUBCHEM_ONLY_SPLIT]
    shared = sorted(set(far) & set(pubchem))
    if len(shared) > 1:
        covariance = np.cov([pubchem[m] for m in shared], [far[m] for m in shared])[0, 1]
        variance += (
            2
            * make_up.share(World.PUBCHEM)
            * make_up.share(World.NOWHERE)
            * covariance
            * len(shared)
            / (len(pubchem) * len(far))
        )
    return {"difference": float(total), "standard_error": float(math.sqrt(max(variance, 0.0)))}
