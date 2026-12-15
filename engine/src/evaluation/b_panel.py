
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from functools import lru_cache

import numpy as np
import pandas as pd
from pydantic import Field
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src.common.datamodels import FrozenModel
from src.evaluation.paired_comparison import clustered_weighted_difference
from src.evaluation.selector_reading import stable_fold

PANEL_NAME = "b-panel-v1"

PANEL_SALT = 20261206
FOLDS = 5
DEVELOPMENT_FOLDS = frozenset({0, 1, 2})


class Stage(StrEnum):
    DEVELOPMENT = "development"
    CONFIRMATION = "confirmation"


class Role(StrEnum):
    """What a cell does on the panel."""

    DECIDES = "decides"
    # Decides at development; its confirmation folds are never read (`s-public.nowhere`, already read for E2).
    DECIDES_DEVELOPMENT_ONLY = "decides-development-only"
    # Decides for a change none of whose compared models saw its molecules (`t1-tims`: every B network did).
    DECIDES_NETWORK_FREE = "decides-network-free"
    GUARDS = "guards"
    # Read once, for a final contender.
    GUARDS_FINAL_ONLY = "guards-final-only"


def panel_fold(answer_key: str) -> int:
    """The panel's fold of a molecule whose answer has the connectivity key `answer_key`."""
    return stable_fold(answer_key, PANEL_SALT, FOLDS)


def panel_stage(fold: int) -> Stage:
    return Stage.DEVELOPMENT if fold in DEVELOPMENT_FOLDS else Stage.CONFIRMATION


class ClassMix(FrozenModel):
    """The shares of the test's three classes, in class order."""

    name: str
    shares: tuple[float, float, float]

    def share(self, panel_class: int) -> float:
        return self.shares[panel_class - 1]


CLASS_MIXES = (

    ClassMix(name="two-teams", shares=(0.28, 0.20, 0.52)),

    ClassMix(name="probes-fit", shares=(0.17, 0.34, 0.49)),
    ClassMix(name="equal", shares=(1 / 3, 1 / 3, 1 / 3)),
)


class PanelCell(FrozenModel):
    """One cell of the panel and the kept artefacts that make it. `run` and `split` hold its molecules' kept spectra
    (and pools); `scores` is the kept selector scores of its base order; `table` is its correction table's split."""

    name: str
    panel_class: int
    role: Role
    run: str | None = None
    split: str | None = None
    scores: str | None = None
    table: str | None = None
    # The instrument kind of every query when its rows are not the training file's (`o-new`'s are the organizer's

    instrument: str | None = None


# The run whose kept molecules make `t1-tims` (built by `cli.b_panel t1-tims-build`, not by a pipeline run).
T1_TIMS = "t1-tims"
CELLS = (
    PanelCell(
        name="t1-own",
        panel_class=1,
        role=Role.DECIDES,
        run="GC3-TWIN-T1OWN-sep",
        split="t1-own",
        scores="gc3-production-t1own",
        table="t1-own",
    ),
    PanelCell(name=T1_TIMS, panel_class=1, role=Role.DECIDES_NETWORK_FREE),
    PanelCell(
        name="t2-coconut",
        panel_class=2,
        role=Role.DECIDES,
        run="EP-TWIN-NEAR-sep",
        split="t2-coconut",
        scores="gc2-production-near",
        table="t2-coconut",
    ),
    # S64's own lists are `AB-S64-ONEW-HELD`'s; it kept no pools, so the molecules and pools are S70's run's.
    PanelCell(
        name="o-new-held",
        panel_class=2,
        role=Role.DECIDES,
        run="BRT-S70-ONEW",
        split="o-new-held",
        instrument="timstof",
    ),
    *(
        PanelCell(
            name=f"s-timstof-held.{world}",
            panel_class=panel_class,
            role=Role.GUARDS,
            run="EP-TWIN-ORG",
            split=f"s-timstof-held.{world}",
            scores="s61-production-org",
            table=f"s-timstof-held.{world}",
        )
        for world, panel_class in (("database", 2), ("pubchem", 2), ("nowhere", 3))
    ),
    PanelCell(
        name="t3-far",
        panel_class=3,
        role=Role.DECIDES,
        run="EP-TWIN-FAR-sep",
        split="t3-far",
        scores="gc2-production-far",
        table="t3-far",
    ),
    PanelCell(
        name="s-public.nowhere",
        panel_class=3,
        role=Role.DECIDES_DEVELOPMENT_ONLY,
        run="GC-TWIN-SPUB-sep",
        split="s-public.nowhere",
        scores="s61-production-near-nowhere",
        table="s-public.nowhere",
    ),
    PanelCell(name="p1-typical", panel_class=1, role=Role.GUARDS_FINAL_ONLY, run="FS-PCH-twin-250", split="p1-typical"),
    PanelCell(name="p3", panel_class=3, role=Role.GUARDS_FINAL_ONLY, run="FS-PCH-twin-250", split="p3"),
)
CELLS_BY_NAME = {cell.name: cell for cell in CELLS}
DECIDING_ROLES = frozenset({Role.DECIDES, Role.DECIDES_DEVELOPMENT_ONLY, Role.DECIDES_NETWORK_FREE})


def deciding_cells(network_free: bool = False) -> tuple[PanelCell, ...]:
    """The cells that decide a change; `t1-tims` only for a change no compared model of which saw its molecules."""
    roles = DECIDING_ROLES if network_free else DECIDING_ROLES - {Role.DECIDES_NETWORK_FREE}
    return tuple(cell for cell in CELLS if cell.role in roles)


def documentation_band(count: float | int | None) -> str:
    """The answer's documentation stratum: PubChemLite's articles plus patents at 0, 1 to 9, or 10 and more."""
    count = 0 if count is None or (isinstance(count, float) and np.isnan(count)) else count
    return "0" if count <= 0 else "1-9" if count < 10 else "10+"


def molecule_instrument(kinds: Iterable[str]) -> str:
    """A molecule's instrument: its query spectra's one kind, or `mixed` when they differ."""
    distinct = sorted(set(kinds))
    if not distinct:
        return "unknown"
    return distinct[0] if len(distinct) == 1 else "mixed"


class CellReading(FrozenModel):
    """A cell's paired reading. The roster keys and differences are needed when combining cells."""

    cell: str
    delta: float
    se: float
    molecules: int
    by_answer: dict[str, float] | None = Field(default=None, exclude=True, repr=False)


class MixReading(FrozenModel):
    """A paired difference at a class mix, and the cells it read in each class."""

    mix: str
    delta: float
    se: float
    cells: tuple[tuple[int, tuple[str, ...]], ...]

    @property
    def reads_as_gain(self) -> bool:
        """The project's bar for iteration: a positive change of at least one paired standard error."""
        return self.delta > 0 and self.delta >= self.se


def mixed_reading(readings: Sequence[CellReading], mix: ClassMix) -> MixReading:
    """Mix paired cell readings by scorer answer key. A lone cell keeps its reported paired error."""
    if len(readings) == 1:
        reading = readings[0]
        panel_class = CELLS_BY_NAME[reading.cell].panel_class
        if reading.molecules <= 0 or mix.share(panel_class) <= 0:
            raise ValueError(f"{reading.cell} has no paired molecules or positive weight in {mix.name}")
        return MixReading(mix=mix.name, delta=reading.delta, se=reading.se, cells=((panel_class, (reading.cell,)),))
    differences = {}
    means_by_class: dict[int, list[float]] = {}
    for reading in readings:
        if reading.cell in differences:
            raise ValueError(f"{reading.cell} was given twice in one mixture")
        if not reading.by_answer or len(reading.by_answer) != reading.molecules:
            raise ValueError(f"{reading.cell} needs a paired difference for every scorer answer key to mix cells")
        differences[reading.cell] = reading.by_answer
        means_by_class.setdefault(CELLS_BY_NAME[reading.cell].panel_class, []).append(reading.delta)
    clustered = clustered_mixed_reading(differences, mix)
    # Keep the original grouping and floating-point summation of the already reported per-cell means.
    total = sum(mix.share(panel_class) for panel_class in means_by_class)
    delta = sum(mix.share(panel_class) / total * float(np.mean(means)) for panel_class, means in means_by_class.items())
    return clustered.model_copy(update={"delta": delta})


def mix_weights(cells: Iterable[str], mix: ClassMix) -> dict[str, float]:
    """Each deciding cell's weight at `mix`, as `mixed_reading` weighs it: its class's share over the classes that
    have a cell, split alike among the class's cells. Raises ValueError for no cell.

    Example: `t1-own`, `t2-coconut` and `o-new-held` at 0.28/0.20/0.52 weigh 0.583, 0.208 and 0.208."""
    by_class: dict[int, list[str]] = {}
    for cell in cells:
        by_class.setdefault(CELLS_BY_NAME[cell].panel_class, []).append(cell)
    if not by_class:
        raise ValueError("no cell to read")
    total = sum(mix.share(panel_class) for panel_class in by_class)
    if total <= 0:
        raise ValueError(f"{mix.name} gives no weight to the available classes")
    return {
        cell: mix.share(panel_class) / total / len(members)
        for panel_class, members in by_class.items()
        for cell in members
    }


def clustered_mixed_reading(differences: Mapping[str, Mapping[str, float]], mix: ClassMix) -> MixReading:
    """Mix cell differences keyed by scorer answer. A class's share is split equally among its available cells.

    Shared answers contribute jointly to the error. With disjoint cells it is the independent-cell error.
    """
    weights = mix_weights(differences, mix)
    delta, se = clustered_weighted_difference(differences, weights)
    by_class: dict[int, list[str]] = {}
    for cell in differences:
        by_class.setdefault(CELLS_BY_NAME[cell].panel_class, []).append(cell)
    cells = tuple((panel_class, tuple(by_class[panel_class])) for panel_class in sorted(by_class))
    return MixReading(mix=mix.name, delta=delta, se=se, cells=cells)


def paired_reading(
    cell: str, ours: np.ndarray, theirs: np.ndarray, *, answer_keys: Sequence[str] | None = None
) -> CellReading:
    """Paired ranks in molecule order. Supply the panel's scorer answer keys to reuse this cell in a mixture."""
    left, right = np.asarray(ours, dtype=np.float64), np.asarray(theirs, dtype=np.float64)
    if left.ndim != 1 or left.shape != right.shape or not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise ValueError(f"{cell} needs aligned, finite reciprocal ranks for both runs")
    differences = left - right
    n = len(differences)
    by_answer = None
    if answer_keys is not None:
        if len(answer_keys) != n or any(not isinstance(key, str) or not key.strip() for key in answer_keys):
            raise ValueError(f"{cell} needs a scorer answer key for every paired molecule")
        by_answer = dict(zip(answer_keys, differences.tolist(), strict=True))
        if len(by_answer) != n:
            raise ValueError(f"{cell} has a repeated scorer answer key within the cell")
    se = float(differences.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return CellReading(
        cell=cell, delta=float(differences.mean()) if n else 0.0, se=se, molecules=n, by_answer=by_answer
    )


def chance_reciprocal_rank(listed: int) -> float:
    """The expected reciprocal rank of an answer placed uniformly among `listed` structures: H_n / n (0 for none).

    Example: among 4, (1 + 1/2 + 1/3 + 1/4) / 4 = 0.521."""
    if listed <= 0:
        return 0.0
    return float(np.sum(1.0 / np.arange(1, listed + 1)) / listed)


class LedgerCategory(StrEnum):
    """Where an answer stands in B's list (the recall and loss ledger)."""

    NOT_IN_POOL = "not in the pool"
    IN_POOL_NOT_IN_25 = "in the pool, not in the 25"
    BELOW_SAME_FORMULA = "in the 25 under a structure of its formula"
    BELOW_OTHER_FORMULA = "in the 25 under a structure of another formula"
    FIRST = "first"


def ledger_category(
    in_pool: bool, place: int, leader_formula: str | None, answer_formula: str | None
) -> LedgerCategory:
    """The answer's category from whether the pool holds it, its place in the 25 (0: not listed) and the formulas of
    the list's first structure and of the answer. A listed answer counts as in the pool, whatever the pool says."""
    if place == 1:
        return LedgerCategory.FIRST
    if place > 1:
        same = leader_formula is not None and leader_formula == answer_formula
        return LedgerCategory.BELOW_SAME_FORMULA if same else LedgerCategory.BELOW_OTHER_FORMULA
    return LedgerCategory.IN_POOL_NOT_IN_25 if in_pool else LedgerCategory.NOT_IN_POOL


@lru_cache(maxsize=1_000_000)
def formula_of(smiles: str) -> str | None:
    """RDKit's molecular formula of `smiles`, None when RDKit can't read it."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(molecule) if molecule is not None else None


def ledger_loss(categories: Sequence[str], reciprocal_ranks: Sequence[float]) -> dict[str, float]:
    """The MRR a cell loses in each ledger category: the mean over all its molecules of 1 less the reciprocal rank,
    summed within the category. The categories' losses add up to 1 less the cell's MRR.

    Example: two molecules, one first and one fourth below its formula's isomer: MRR 0.625; the category below the
    same formula loses (1 - 0.25) / 2 = 0.375."""
    frame = pd.DataFrame({"category": list(categories), "loss": 1.0 - np.asarray(reciprocal_ranks, dtype=np.float64)})
    return (frame.groupby("category").loss.sum() / len(frame)).to_dict() if len(frame) else {}


def lift_over_chance(reciprocal_ranks: Sequence[float], listed: Sequence[int], answer_listed: Sequence[bool]) -> float:
    """The mean reciprocal rank over chance's, on the molecules whose list holds the answer; 0 for none."""
    ranks = np.asarray(reciprocal_ranks, dtype=np.float64)
    held = np.asarray(answer_listed, dtype=bool)
    if not held.any():
        return 0.0
    chance = np.array([chance_reciprocal_rank(n) for n in np.asarray(listed)[held]])
    return float(ranks[held].mean() - chance.mean())


def spectrum_free_verdict(baseline_lift: float, b_lift: float, share: float = 0.25) -> bool:
    """Whether a cell stays deciding: the spectrum-free rule's lift over chance is under `share` of B's own."""
    return baseline_lift < share * b_lift if b_lift > 0 else baseline_lift <= 0


def development_mask(folds: Iterable[int]) -> np.ndarray:
    return np.array([fold in DEVELOPMENT_FOLDS for fold in folds], dtype=bool)


def corrected_lists(rows: pd.DataFrame, correction: np.ndarray) -> pd.DataFrame:
    """Each list of `rows` (a correction table's candidates, `place` 1 to 25; a row of place 0 marks an empty list and
    is dropped) reordered by the selector's place plus its `correction`, `-ln(place) + correction`, ties to the
    earlier place: the rows with their new `place` and their selector's `base_place`.

    Example: places 1, 2, 3 with corrections 0, 1, 0 score 0, 0.31, -1.10, so the second leads."""
    data = rows[rows.place > 0].assign(
        corrected=-rows.log_place[rows.place > 0] + correction[(rows.place > 0).to_numpy()]
    )
    data = data.sort_values(
        ["split", "molecule_id", "corrected", "place"], ascending=[True, True, False, True], kind="stable"
    )
    data = data.rename(columns={"place": "base_place"})
    data["place"] = data.groupby(["split", "molecule_id"]).cumcount() + 1
    return data.reset_index(drop=True)
