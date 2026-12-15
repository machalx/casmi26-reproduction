
import logging
import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from time import perf_counter
from typing import Self

import numpy as np
from pydantic import Field, field_validator

from src.candidates.datamodels import MassEvidence, PooledCandidate, PoolGroupName
from src.candidates.fragment_explanation import FragmentExplanationScorer
from src.candidates.mass_evidence import mass_errors_ppm
from src.chem.connectivity_key import CONNECTIVITY_KEY_LENGTH, ConnectivityKeyer
from src.chem.mass import exact_mass
from src.chem.regioisomers import (
    ACTIVE_SHIFT_NAMES,
    DEFAULT_MAX_HEAVY_ATOMS,
    RegioisomerEnumerator,
    RegioisomerProduct,
)
from src.common.datamodels import FrozenModel
from src.common.run_timer import NO_TIMER, RunTimer
from src.decoder.base import BaseStructureJudge
from src.forward.forward_scorer import ForwardMatchScorer
from src.towers.base import BaseStructureScorer

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 25
DEFAULT_UNDOCUMENTED_CONSENSUS_MIN_DELTA_DECODER = 1.0
CATALOG_GROUPS = frozenset({PoolGroupName.PUBCHEM, PoolGroupName.DOCUMENTED, PoolGroupName.CATALOG_FINGERPRINT})


class RegioisomerConfig(FrozenModel):

    seed_top_k: int = Field(default=5, ge=1, le=25)
    max_products_per_seed: int = Field(default=60, ge=1, le=500)
    max_heavy_atoms: int = Field(default=DEFAULT_MAX_HEAVY_ATOMS, ge=1)
    precut_top_k: int = Field(default=50, ge=1, le=300)
    decoder_top_k: int = Field(default=15, ge=1, le=300)
    shifts: tuple[str, ...] = ACTIVE_SHIFT_NAMES

    # Class-1 / Class-2 guard parameters (low-DOF, interpretable; verified on b-panel-v1 dev folds 0-2).
    library_skip_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    seat_library_protect_threshold: float = Field(default=0.10, ge=0.0, le=1.0)
    protected_top_k: int = Field(default=3, ge=0, le=25)
    protected_catalog_top_k: int = Field(default=25, ge=0, le=25)
    min_delta_fg: float = -0.03
    min_delta_rte: float = -0.03
    catalog_fg_margin: float = Field(default=0.05, ge=0.0)
    catalog_rte_margin: float = Field(default=0.03, ge=0.0)
    max_inserted: int = Field(default=5, ge=1, le=25)
    score_decoder: bool = True


    protect_documented_catalog: bool | None = None
    min_delta_decoder: float | None = None
    allow_generated_top_k_consensus: bool | None = None
    consensus_min_delta_fg: float | None = Field(default=None, ge=0.0)
    consensus_min_delta_rte: float | None = Field(default=None, ge=0.0)
    consensus_min_delta_decoder: float | None = None
    # Opt-in prior-deconfounded decoder net-PMI `(dec - dec_f) - (p_dec - p_dec_f)` gates (both None by default and
    # unset in `v2()` to preserve S102-S107 settings fingerprints and raw-calibrated `-5.0` behavior).
    min_delta_decoder_net: float | None = None
    consensus_use_decoder_net: bool | None = None
    # Opt-in consensus promotion over undocumented (`doc <= 0`/None), zero-library (`lib < threshold`) catalog seats
    # in `apply_two_pass_seat_pinning` (default None preserves all S1-S109 fingerprints bit-exact).
    allow_undocumented_catalog_consensus: bool | None = None


    precut_network: str | None = None
    forward_network: str | None = None
    decoder_network: str | None = None

    @field_validator("shifts")
    @classmethod
    def _known_unique_shifts(cls, shifts: tuple[str, ...]) -> tuple[str, ...]:
        if not shifts:
            raise ValueError("regioisomer config requires at least one shift operator")
        unknown = [name for name in shifts if name not in ACTIVE_SHIFT_NAMES]
        if unknown:
            raise ValueError(f"unknown regioisomer shifts {unknown}; known: {', '.join(ACTIVE_SHIFT_NAMES)}")
        if len(set(shifts)) != len(shifts):
            raise ValueError(f"duplicate regioisomer shift in {shifts}")
        return shifts

    @classmethod
    def v2(cls) -> Self:
        return cls(
            protected_catalog_top_k=15,
            protect_documented_catalog=True,
            min_delta_decoder=-5.0,
            allow_generated_top_k_consensus=True,
            consensus_min_delta_fg=0.0,
            consensus_min_delta_rte=0.0,
            consensus_min_delta_decoder=0.0,
        )


class ScoredRegioisomer(FrozenModel):
    """One pre-cut 0-Da regioisomer with active judge scores and parent-relative deltas."""

    structure_key: str
    connectivity_key: str
    smiles: str
    shift_name: str
    parent_index: int
    parent_key: str
    parent_smiles: str
    rte_score: float
    parent_rte_score: float
    delta_rte: float
    fg_score: float | None = None
    parent_fg_score: float | None = None
    delta_fg: float | None = None
    decoder_score: float | None = None
    decoder_formula_score: float | None = None
    parent_decoder_score: float | None = None
    delta_decoder: float | None = None
    parent_decoder_formula_score: float | None = None
    delta_decoder_net: float | None = None
    rank_score: float = 0.0
    qualified: bool = False


class RegioisomerAugmentation(FrozenModel):
    """Result of running guarded regioisomer augmentation on one molecule's finalists."""

    triggered: bool
    skip_reason: str | None = None
    enumerated_count: int = 0
    precut_count: int = 0
    qualified_count: int = 0
    inserted_count: int = 0
    ranking: list[str]
    inserted: list[PooledCandidate] = Field(default_factory=list)
    scored: list[ScoredRegioisomer] = Field(default_factory=list)


def is_catalog_candidate(candidate: PooledCandidate) -> bool:
    """True for documented/catalog candidates (database, PubChem, documented); False for generated-only."""
    if not candidate.groups:
        return True
    return bool(candidate.groups & CATALOG_GROUPS)


def _softmax_share(values: np.ndarray, temperature: float) -> np.ndarray:
    out = np.zeros(len(values), dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.any():
        return out
    scaled = (values[finite] - float(np.max(values[finite]))) / temperature
    exp = np.exp(scaled)
    denom = float(exp.sum())
    if denom > 0.0:
        out[finite] = exp / denom
    return out


def score_regioisomers_rank(
    rte: np.ndarray,
    fg: np.ndarray | None,
    dec: np.ndarray | None,
) -> np.ndarray:
    """Fixed, untuned S70-scale internal ranking score over pre-cut regioisomers."""
    total = np.nan_to_num(rte, nan=0.0).astype(np.float64, copy=True)
    if fg is not None:
        total = total + 0.3 * _softmax_share(fg, 0.05)
    if dec is not None:
        total = total + 0.1 * _softmax_share(dec, 1.0)
    return total


def _is_seat_protected(original_seat: int, incumbent: PooledCandidate, config: RegioisomerConfig) -> bool:
    if incumbent.library_score is not None and incumbent.library_score >= config.seat_library_protect_threshold:
        return True
    catalog = is_catalog_candidate(incumbent)
    if original_seat < config.protected_top_k:
        return catalog or not config.allow_generated_top_k_consensus
    if catalog:
        if original_seat < config.protected_catalog_top_k:
            return True
        if config.protect_documented_catalog and incumbent.documentation is not None and incumbent.documentation > 0.0:
            return True
    return False


def _has_three_judge_consensus(
    candidate: ScoredRegioisomer,
    incumbent: PooledCandidate,
    config: RegioisomerConfig,
) -> bool:
    """True when all 3 judges (FG, RTE, decoder) agree the regioisomer beats both its seed and a non-catalog seat."""
    if is_catalog_candidate(incumbent):
        return False
    min_fg = 0.0 if config.consensus_min_delta_fg is None else config.consensus_min_delta_fg
    min_rte = 0.0 if config.consensus_min_delta_rte is None else config.consensus_min_delta_rte
    min_dec = 0.0 if config.consensus_min_delta_decoder is None else config.consensus_min_delta_decoder
    if candidate.delta_fg is None or candidate.delta_fg < min_fg:
        return False
    if candidate.delta_rte < min_rte:
        return False
    if config.consensus_use_decoder_net:
        if candidate.delta_decoder_net is None or candidate.delta_decoder_net < min_dec:
            return False
    elif candidate.delta_decoder is None or candidate.delta_decoder < min_dec:
        return False
    inc_fg = incumbent.fragment_explanation
    inc_rte = incumbent.tower_score
    inc_dec = incumbent.decoder_score
    if candidate.fg_score is None or inc_fg is None or candidate.fg_score < inc_fg + min_fg:
        return False
    if inc_rte is None or candidate.rte_score < inc_rte + min_rte:
        return False
    if config.consensus_use_decoder_net:
        inc_dec_f = incumbent.decoder_formula_score
        if (
            candidate.decoder_score is None
            or candidate.decoder_formula_score is None
            or inc_dec is None
            or inc_dec_f is None
        ):
            return False
        return (candidate.decoder_score - candidate.decoder_formula_score) >= (inc_dec - inc_dec_f) + min_dec
    return candidate.decoder_score is not None and inc_dec is not None and candidate.decoder_score >= inc_dec + min_dec


def _beats_incumbent(candidate: ScoredRegioisomer, incumbent: PooledCandidate, config: RegioisomerConfig) -> bool:
    catalog = is_catalog_candidate(incumbent)
    fg_margin = config.catalog_fg_margin if catalog else 0.0
    rte_margin = config.catalog_rte_margin if catalog else config.min_delta_rte
    inc_fg = incumbent.fragment_explanation
    inc_rte = incumbent.tower_score

    if candidate.fg_score is not None and inc_fg is not None:
        if candidate.fg_score < inc_fg + fg_margin:
            return False
        return inc_rte is None or candidate.rte_score >= inc_rte + rte_margin

    if inc_rte is not None:
        fallback_margin = config.catalog_rte_margin if catalog else 0.0
        return candidate.rte_score >= inc_rte + fallback_margin
    return False


def pooled_from_scored_regioisomer(
    item: ScoredRegioisomer,
    group: PoolGroupName = PoolGroupName.REGIOISOMERS,
    *,
    mass_error_ppm: float = 0.0,
) -> PooledCandidate:
    """Convert a `ScoredRegioisomer` into a `PooledCandidate` carrying its 3-judge scores and group tag."""
    return PooledCandidate(
        structure_key=item.structure_key,
        smiles=item.smiles,
        mass_error_ppm=float(mass_error_ppm),
        tower_score=item.rte_score,
        groups=frozenset({group}),
        decoder_score=item.decoder_score,
        decoder_formula_score=item.decoder_formula_score,
        fragment_explanation=item.fg_score,
    )


def insert_guarded_regioisomers(
    finalists: Sequence[PooledCandidate],
    scored_regioisomers: Sequence[ScoredRegioisomer],
    config: RegioisomerConfig,
    *,
    mass_errors: Sequence[float] | None = None,
    top_k: int = DEFAULT_TOP_K,
    group: PoolGroupName = PoolGroupName.REGIOISOMERS,
) -> tuple[list[str], list[PooledCandidate]]:
    """Insert qualifying regioisomers into ``finalists`` with strict seat-pinning for protected Class-1/2 seats."""
    base = list(finalists[:top_k])
    qualifying = [item for item in scored_regioisomers if item.qualified][: config.max_inserted]
    if not qualifying:
        return [candidate.smiles for candidate in base], []

    error_by_key = (
        dict(zip((item.structure_key for item in scored_regioisomers), mass_errors, strict=True))
        if mass_errors is not None
        else {}
    )

    pinned: dict[int, PooledCandidate] = {}
    unpinned_positions: list[int] = []
    unpinned_incumbents: list[PooledCandidate] = []
    for seat, candidate in enumerate(base):
        if _is_seat_protected(seat, candidate, config):
            pinned[seat] = candidate
        else:
            unpinned_positions.append(seat)
            unpinned_incumbents.append(candidate)

    # Also allow filling empty tail positions when len(base) < top_k.
    for extra_seat in range(len(base), top_k):
        unpinned_positions.append(extra_seat)

    if not unpinned_positions:
        return [candidate.smiles for candidate in base], []

    unpinned_slots: list[tuple[bool, PooledCandidate]] = [(True, cand) for cand in unpinned_incumbents]
    capacity = len(unpinned_positions)
    inserted_candidates: list[PooledCandidate] = []

    for item in qualifying:
        pooled = pooled_from_scored_regioisomer(
            item, group=group, mass_error_ppm=float(error_by_key.get(item.structure_key, 0.0))
        )
        insert_at: int | None = None
        for pos, (is_incumbent, incumbent) in enumerate(unpinned_slots):
            if not is_incumbent:
                continue
            target_seat = unpinned_positions[pos]
            if target_seat < config.protected_top_k:
                if config.allow_generated_top_k_consensus and _has_three_judge_consensus(item, incumbent, config):
                    insert_at = pos
                    break
                continue
            if _beats_incumbent(item, incumbent, config):
                insert_at = pos
                break
        if insert_at is not None:
            unpinned_slots.insert(insert_at, (False, pooled))
            if len(unpinned_slots) > capacity:
                unpinned_slots = unpinned_slots[:capacity]
            inserted_candidates.append(pooled)
        elif len(unpinned_slots) < capacity:
            unpinned_slots.append((False, pooled))
            inserted_candidates.append(pooled)

    # Reconstruct the full ranking with every pinned incumbent at its exact original seat.
    result_by_seat: dict[int, PooledCandidate] = dict(pinned)
    for seat, (_, candidate) in zip(unpinned_positions, unpinned_slots, strict=False):
        result_by_seat[seat] = candidate

    ordered = [result_by_seat[seat] for seat in sorted(result_by_seat)][:top_k]
    final_keys = {candidate.structure_key for candidate in ordered}
    surviving_inserted = [candidate for candidate in inserted_candidates if candidate.structure_key in final_keys]
    return [candidate.smiles for candidate in ordered], surviving_inserted


def _candidate_connectivity_key(candidate: PooledCandidate, connectivity_keyer: ConnectivityKeyer) -> str:
    return connectivity_keyer.key(candidate.smiles) or candidate.structure_key[:CONNECTIVITY_KEY_LENGTH]


def _is_immovable_seat(incumbent: PooledCandidate, config: RegioisomerConfig) -> bool:
    """True for library hits or documented catalog candidates that consensus unpinning must never displace."""
    if incumbent.library_score is not None and incumbent.library_score >= config.seat_library_protect_threshold:
        return True
    return is_catalog_candidate(incumbent) and incumbent.documentation is not None and incumbent.documentation > 0.0


def _beats_undocumented_catalog_by_consensus(
    candidate: PooledCandidate,
    incumbent: PooledCandidate,
    config: RegioisomerConfig,
) -> bool:
    """True when `candidate` beats an undocumented, zero-library catalog `incumbent` on FG, decoder, and selector."""
    if not is_catalog_candidate(incumbent) or _is_immovable_seat(incumbent, config):
        return False
    fg_c, fg_i = candidate.fragment_explanation, incumbent.fragment_explanation
    dec_c, dec_i = candidate.decoder_score, incumbent.decoder_score
    sel_c, sel_i = candidate.selector_score, incumbent.selector_score
    vals = (fg_c, fg_i, dec_c, dec_i, sel_c, sel_i)
    if any(val is None or not math.isfinite(val) for val in vals):
        return False
    assert fg_c is not None and fg_i is not None
    assert dec_c is not None and dec_i is not None
    assert sel_c is not None and sel_i is not None
    return (
        (fg_c - fg_i) >= config.catalog_fg_margin
        and (dec_c - dec_i) >= DEFAULT_UNDOCUMENTED_CONSENSUS_MIN_DELTA_DECODER
        and sel_c >= sel_i
    )


def _promote_undocumented_catalog_consensus(
    ordered: list[PooledCandidate],
    queue: Sequence[PooledCandidate],
    generated_by_smiles: Mapping[str, PooledCandidate],
    config: RegioisomerConfig,
    connectivity_keyer: ConnectivityKeyer,
) -> list[PooledCandidate]:
    """Promote Pass-2 generated candidates ahead of undocumented, zero-library pinned catalog seats when all
    three signals agree (`Δfg >= catalog_fg_margin`, `Δdec >= 1.0`, `Δsel >= 0`), shifting only movable slots so
    every `library >= threshold` and documented (`doc > 0`) catalog seat keeps its exact Pass-1 index."""
    result = list(ordered)
    protected_limit = min(len(result), max(config.protected_top_k, config.protected_catalog_top_k))
    if protected_limit <= 0:
        return result
    result_cks = [_candidate_connectivity_key(cand, connectivity_keyer) for cand in result]
    for cand in queue:
        if cand.smiles not in generated_by_smiles:
            continue
        ck = _candidate_connectivity_key(cand, connectivity_keyer)
        cur_idx = result_cks.index(ck) if ck in result_cks else None
        if cur_idx is not None and _is_immovable_seat(result[cur_idx], config):
            continue
        search_limit = min(protected_limit, cur_idx) if cur_idx is not None else protected_limit
        target = next(
            (idx for idx in range(search_limit) if _beats_undocumented_catalog_by_consensus(cand, result[idx], config)),
            None,
        )
        if target is None:
            continue
        shift_end = (cur_idx + 1) if cur_idx is not None else len(result)
        mov_indices = [k for k in range(target, shift_end) if not _is_immovable_seat(result[k], config)]
        if not mov_indices or mov_indices[0] != target:
            continue
        shifted = [cand, *(result[k] for k in mov_indices[:-1])]
        for k, val in zip(mov_indices, shifted, strict=True):
            result[k] = val
            result_cks[k] = _candidate_connectivity_key(val, connectivity_keyer)
    return result


def apply_two_pass_seat_pinning(
    pass1_finalists: Sequence[PooledCandidate],
    pass2_ranked_smiles: Sequence[str],
    generated_by_smiles: dict[str, PooledCandidate],
    scored_by_smiles: dict[str, ScoredRegioisomer],
    config: RegioisomerConfig,
    connectivity_keyer: ConnectivityKeyer,
    *,
    top_k: int = DEFAULT_TOP_K,
    pool_by_smiles: dict[str, PooledCandidate] | None = None,
) -> tuple[list[str], list[PooledCandidate]]:
    base = list(pass1_finalists[:top_k])
    by_smiles: dict[str, PooledCandidate] = dict(pool_by_smiles) if pool_by_smiles is not None else {}
    by_smiles.update({c.smiles: c for c in base})
    by_smiles.update(generated_by_smiles)

    pinned: dict[int, PooledCandidate] = {}
    pinned_cks: set[str] = set()
    unpinned_seats: list[int] = []
    pass1_by_seat: dict[int, PooledCandidate] = {}

    for seat, candidate in enumerate(base):
        pass1_by_seat[seat] = candidate
        if _is_seat_protected(seat, candidate, config):
            pinned[seat] = candidate
            ck = connectivity_keyer.key(candidate.smiles) or candidate.structure_key[:CONNECTIVITY_KEY_LENGTH]
            pinned_cks.add(ck)
        else:
            unpinned_seats.append(seat)

    for extra_seat in range(len(base), top_k):
        unpinned_seats.append(extra_seat)

    if not unpinned_seats and not config.allow_undocumented_catalog_consensus:
        return [c.smiles for c in base], []

    # Candidate queue ordered by Pass-2 learned ranker, excluding pinned connectivity keys and duplicate keys.
    queue: list[PooledCandidate] = []
    seen_cks: set[str] = set(pinned_cks)
    for smi in pass2_ranked_smiles:
        cand = by_smiles.get(smi)
        if cand is None:
            continue
        ck = connectivity_keyer.key(cand.smiles) or cand.structure_key[:CONNECTIVITY_KEY_LENGTH]
        if ck in seen_cks:
            continue
        seen_cks.add(ck)
        queue.append(cand)
    # Append any unpinned Pass-1 incumbents absent from pass2_ranked_smiles to preserve pool completeness.
    for seat in unpinned_seats:
        cand = pass1_by_seat.get(seat)
        if cand is None:
            continue
        ck = connectivity_keyer.key(cand.smiles) or cand.structure_key[:CONNECTIVITY_KEY_LENGTH]
        if ck not in seen_cks:
            seen_cks.add(ck)
            queue.append(cand)

    result_by_seat: dict[int, PooledCandidate] = dict(pinned)
    used_cks: set[str] = set(pinned_cks)

    # First resolve consensus-gated top-k non-catalog seats (`seat < protected_top_k`).
    remaining_unpinned: list[int] = []
    for seat in unpinned_seats:
        if seat < config.protected_top_k and seat in pass1_by_seat:
            incumbent = pass1_by_seat[seat]
            chosen: PooledCandidate | None = None
            for cand in queue:
                ck = connectivity_keyer.key(cand.smiles) or cand.structure_key[:CONNECTIVITY_KEY_LENGTH]
                if ck in used_cks:
                    continue
                if cand.smiles in generated_by_smiles:
                    scored_item = scored_by_smiles.get(cand.smiles)
                    if (
                        config.allow_generated_top_k_consensus
                        and scored_item is not None
                        and _has_three_judge_consensus(scored_item, incumbent, config)
                    ):
                        chosen = cand
                        break
                    continue
                if cand.smiles == incumbent.smiles:
                    chosen = cand
                    break
            if chosen is None:
                chosen = incumbent
            result_by_seat[seat] = chosen
            used_cks.add(connectivity_keyer.key(chosen.smiles) or chosen.structure_key[:CONNECTIVITY_KEY_LENGTH])
        else:
            remaining_unpinned.append(seat)

    # Fill all remaining unpinned seats strictly in Pass-2 learned ranker order!
    q_iter = (
        cand
        for cand in queue
        if (connectivity_keyer.key(cand.smiles) or cand.structure_key[:CONNECTIVITY_KEY_LENGTH]) not in used_cks
    )
    for seat in remaining_unpinned:
        nxt = next(q_iter, None)
        if nxt is None:
            break
        result_by_seat[seat] = nxt
        used_cks.add(connectivity_keyer.key(nxt.smiles) or nxt.structure_key[:CONNECTIVITY_KEY_LENGTH])

    ordered = [result_by_seat[seat] for seat in sorted(result_by_seat)][:top_k]
    if config.allow_undocumented_catalog_consensus:
        ordered = _promote_undocumented_catalog_consensus(
            ordered, queue, generated_by_smiles, config, connectivity_keyer
        )
    surviving_generated = [cand for cand in ordered if cand.smiles in generated_by_smiles]
    return [cand.smiles for cand in ordered], surviving_generated


class RegioisomerCandidateGenerator:
    """Generates, scores, and safely inserts 0-Da positional-shift regioisomers from top finalists."""

    def __init__(
        self,
        precut_scorer: BaseStructureScorer,
        connectivity_keyer: ConnectivityKeyer,
        config: RegioisomerConfig | None = None,
        *,
        forward_scorer: ForwardMatchScorer | FragmentExplanationScorer | None = None,
        decoder_judge: BaseStructureJudge | None = None,
        run_timer: RunTimer = NO_TIMER,
    ):
        config = config or RegioisomerConfig()
        self.precut_scorer = precut_scorer
        self.connectivity_keyer = connectivity_keyer
        self.config = config
        self.forward_scorer = forward_scorer
        self.decoder_judge = decoder_judge
        self.run_timer = run_timer
        self.enumerator = RegioisomerEnumerator(
            shift_names=config.shifts,
            max_heavy_atoms=config.max_heavy_atoms,
            max_products_per_seed=config.max_products_per_seed,
        )
        self.counts: Counter[str] = Counter()
        self.seconds: Counter[str] = Counter()

    def augment(
        self,
        evidence: MassEvidence,
        finalists: Sequence[PooledCandidate],
        *,
        existing_keys: Collection[str] = (),
        top_k: int = DEFAULT_TOP_K,
        allow_undocumented_catalog_consensus: bool = False,
    ) -> RegioisomerAugmentation:
        """Augment ``finalists`` with guarded 0-Da regioisomers for one query molecule.

        Never raises on a single molecule failure: logs and returns ``finalists`` unchanged.
        """
        base_ranking = [candidate.smiles for candidate in finalists[:top_k]]
        if not evidence.spectra or not finalists:
            self.counts["skipped empty"] += 1
            return RegioisomerAugmentation(triggered=False, skip_reason="empty", ranking=base_ranking)

        max_library = max((c.library_score for c in finalists[:top_k] if c.library_score is not None), default=0.0)
        if max_library >= self.config.library_skip_threshold:
            self.counts["skipped library"] += 1
            return RegioisomerAugmentation(triggered=False, skip_reason="library-confidence", ranking=base_ranking)

        unpin_undoc = bool(self.config.allow_undocumented_catalog_consensus or allow_undocumented_catalog_consensus)
        if len(finalists) >= top_k and all(
            _is_immovable_seat(candidate, self.config)
            if unpin_undoc
            else _is_seat_protected(seat, candidate, self.config)
            for seat, candidate in enumerate(finalists[:top_k])
        ):
            self.counts["skipped all-pinned"] += 1
            return RegioisomerAugmentation(triggered=False, skip_reason="all-pinned", ranking=base_ranking)

        try:
            return self._augment_triggered(evidence, finalists[:top_k], existing_keys=existing_keys, top_k=top_k)
        except Exception:
            self.counts["failed molecules"] += 1
            logger.exception(
                "Regioisomer generator failed on molecule %s: keeping original ranking", evidence.molecule_id
            )
            return RegioisomerAugmentation(triggered=True, skip_reason="error", ranking=base_ranking)

    def _augment_triggered(
        self,
        evidence: MassEvidence,
        finalists: Sequence[PooledCandidate],
        *,
        existing_keys: Collection[str],
        top_k: int,
    ) -> RegioisomerAugmentation:
        base_ranking = [candidate.smiles for candidate in finalists]
        self.counts["triggered"] += 1

        seeds = finalists[: self.config.seed_top_k]
        finalist_cks: set[str] = set()
        excluded = set(existing_keys)
        for candidate in finalists:
            excluded.add(candidate.structure_key)
            excluded.add(candidate.structure_key[:CONNECTIVITY_KEY_LENGTH])
            ck = self.connectivity_keyer.key(candidate.smiles)
            if ck:
                finalist_cks.add(ck)
                excluded.add(ck)

        t0 = perf_counter()
        with self.run_timer.stage("regioisomers/enumerate"):
            products = self.enumerator.enumerate_from_seeds(
                [(candidate.structure_key, candidate.smiles) for candidate in seeds],
                exclude_keys=excluded,
            )
        self.seconds["enumerate"] += perf_counter() - t0
        self.counts["enumerated"] += len(products)
        if not products:
            return RegioisomerAugmentation(triggered=True, skip_reason="no-products", ranking=base_ranking)

        # Pre-cut with active RTE/structure scorer; also score parent seeds (and unpinned tail incumbents when using
        # an override precut scorer) in the same batch for exact delta_rte and incumbent comparison.
        extra_rte_tail = [
            idx
            for idx in range(len(seeds), len(finalists))
            if not _is_seat_protected(idx, finalists[idx], self.config)
            and (self.config.precut_network is not None or finalists[idx].tower_score is None)
        ]
        t1 = perf_counter()
        with self.run_timer.stage("regioisomers/precut"):
            to_score = (
                [prod.smiles for prod in products]
                + [seed.smiles for seed in seeds]
                + [finalists[idx].smiles for idx in extra_rte_tail]
            )
            rte_all = np.asarray(self.precut_scorer.scores(evidence.spectra, to_score), dtype=np.float64)
        self.seconds["precut"] += perf_counter() - t1

        prod_rte = rte_all[: len(products)]
        seed_rte = [float(rte_all[len(products) + idx]) for idx in range(len(seeds))]
        tail_rte = {
            idx: float(rte_all[len(products) + len(seeds) + offset]) for offset, idx in enumerate(extra_rte_tail)
        }

        order = np.argsort(-prod_rte, kind="stable")
        precut_products: list[tuple[RegioisomerProduct, str, float]] = []
        seen_cks = set(finalist_cks)
        for pos in order:
            prod = products[int(pos)]
            ck = self.connectivity_keyer.key(prod.smiles)
            if not ck or ck in seen_cks or ck in excluded:
                continue
            seen_cks.add(ck)
            precut_products.append((prod, ck, float(prod_rte[int(pos)])))
            if len(precut_products) >= self.config.precut_top_k:
                break

        self.counts["precut"] += len(precut_products)
        if not precut_products:
            return RegioisomerAugmentation(
                triggered=True, skip_reason="dedup-empty", enumerated_count=len(products), ranking=base_ranking
            )

        precut_smiles = [prod.smiles for prod, _, _ in precut_products]
        precut_rte_arr = np.array([score for _, _, score in precut_products], dtype=np.float64)

        # Score pre-cut regioisomers + parent seeds (and unpinned tail seats 6..25 whenever `forward_network` is
        # overridden) in the exact same forward batch for apples-to-apples delta_fg and incumbent comparisons.
        fg_arr: np.ndarray | None = None
        seed_fg: list[float | None] = [seed.fragment_explanation for seed in seeds]
        extra_fg_tail = [
            idx
            for idx in range(len(seeds), len(finalists))
            if not _is_seat_protected(idx, finalists[idx], self.config)
            and (self.config.forward_network is not None or finalists[idx].fragment_explanation is None)
        ]
        tail_fg: dict[int, float] = {}
        if self.forward_scorer is not None:
            t2 = perf_counter()
            with self.run_timer.stage("regioisomers/forward"):
                fg_inputs = (
                    precut_smiles + [seed.smiles for seed in seeds] + [finalists[idx].smiles for idx in extra_fg_tail]
                )
                fg_raw = self.forward_scorer.explained(evidence.spectra, fg_inputs)
            self.seconds["forward"] += perf_counter() - t2
            if fg_raw is not None:
                fg_all = np.asarray(fg_raw, dtype=np.float64)
                fg_arr = fg_all[: len(precut_smiles)]
                for idx in range(len(seeds)):
                    val = float(fg_all[len(precut_smiles) + idx])
                    seed_fg[idx] = val if np.isfinite(val) else None
                for offset, idx in enumerate(extra_fg_tail):
                    val = float(fg_all[len(precut_smiles) + len(seeds) + offset])
                    if np.isfinite(val):
                        tail_fg[idx] = val

        # Score only the top `decoder_top_k` regioisomers (by RTE + FG) with the decoder judge to bound latency.
        dec_arr: np.ndarray | None = None
        dec_f_arr: np.ndarray | None = None
        seed_dec: list[float | None] = [seed.decoder_score for seed in seeds]
        seed_dec_f: list[float | None] = [seed.decoder_formula_score for seed in seeds]
        if self.decoder_judge is not None and self.config.score_decoder:
            prelim_scores = score_regioisomers_rank(precut_rte_arr, fg_arr, None)
            dec_indices = np.argsort(-prelim_scores, kind="stable")[: self.config.decoder_top_k].tolist()
            t3 = perf_counter()
            needs_seed_formula = self.config.min_delta_decoder_net is not None or bool(
                self.config.consensus_use_decoder_net
            )
            with self.run_timer.stage("regioisomers/decoder"):
                dec_seed_indices = [
                    idx
                    for idx, seed in enumerate(seeds)
                    if self.config.decoder_network is not None
                    or seed.decoder_score is None
                    or (needs_seed_formula and seed.decoder_formula_score is None)
                ]
                dec_inputs = [precut_smiles[i] for i in dec_indices] + [seeds[idx].smiles for idx in dec_seed_indices]
                lp = self.decoder_judge.log_probabilities(evidence.spectra, dec_inputs)
            self.seconds["decoder"] += perf_counter() - t3
            dec_all = np.asarray([np.nan if v is None else float(v) for v in lp.given_spectra], dtype=np.float64)
            dec_f_all = np.asarray([np.nan if v is None else float(v) for v in lp.given_formula], dtype=np.float64)
            dec_arr = np.full(len(precut_smiles), np.nan, dtype=np.float64)
            dec_f_arr = np.full(len(precut_smiles), np.nan, dtype=np.float64)
            for out_pos, cand_idx in enumerate(dec_indices):
                dec_arr[cand_idx] = dec_all[out_pos]
                dec_f_arr[cand_idx] = dec_f_all[out_pos]
            for offset, idx in enumerate(dec_seed_indices):
                pos = len(dec_indices) + offset
                if self.config.decoder_network is not None or seeds[idx].decoder_score is None:
                    val = float(dec_all[pos])
                    seed_dec[idx] = val if np.isfinite(val) else None
                val_f = float(dec_f_all[pos])
                seed_dec_f[idx] = val_f if np.isfinite(val_f) else None

        rank_scores = score_regioisomers_rank(precut_rte_arr, fg_arr, dec_arr)

        scored: list[ScoredRegioisomer] = []
        mass_errs: list[float] = []
        for idx, (prod, ck, rte_val) in enumerate(precut_products):
            p_rte = seed_rte[prod.parent_index]
            d_rte = rte_val - p_rte
            fg_val = float(fg_arr[idx]) if (fg_arr is not None and np.isfinite(fg_arr[idx])) else None
            p_fg = seed_fg[prod.parent_index]
            d_fg = (fg_val - p_fg) if (fg_val is not None and p_fg is not None) else None
            dec_val = float(dec_arr[idx]) if (dec_arr is not None and np.isfinite(dec_arr[idx])) else None
            dec_f_val = float(dec_f_arr[idx]) if (dec_f_arr is not None and np.isfinite(dec_f_arr[idx])) else None
            p_dec = seed_dec[prod.parent_index]
            p_dec_f = seed_dec_f[prod.parent_index]
            d_dec = (dec_val - p_dec) if (dec_val is not None and p_dec is not None) else None
            d_dec_net = (
                (dec_val - dec_f_val) - (p_dec - p_dec_f)
                if (dec_val is not None and dec_f_val is not None and p_dec is not None and p_dec_f is not None)
                else None
            )

            fg_ok = (d_fg >= self.config.min_delta_fg) if d_fg is not None else True
            rte_ok = d_rte >= self.config.min_delta_rte
            if self.config.min_delta_decoder is not None and dec_arr is not None:
                dec_ok = d_dec is not None and d_dec >= self.config.min_delta_decoder
            else:
                dec_ok = True
            if self.config.min_delta_decoder_net is not None and dec_arr is not None:
                dec_net_ok = d_dec_net is not None and d_dec_net >= self.config.min_delta_decoder_net
            else:
                dec_net_ok = True
            qualified = bool(fg_ok and rte_ok and dec_ok and dec_net_ok)

            scored.append(
                ScoredRegioisomer(
                    structure_key=prod.structure_key,
                    connectivity_key=ck,
                    smiles=prod.smiles,
                    shift_name=prod.shift_name,
                    parent_index=prod.parent_index,
                    parent_key=prod.parent_key,
                    parent_smiles=prod.parent_smiles,
                    rte_score=rte_val,
                    parent_rte_score=p_rte,
                    delta_rte=d_rte,
                    fg_score=fg_val,
                    parent_fg_score=p_fg,
                    delta_fg=d_fg,
                    decoder_score=dec_val,
                    decoder_formula_score=dec_f_val,
                    parent_decoder_score=p_dec,
                    delta_decoder=d_dec,
                    parent_decoder_formula_score=p_dec_f,
                    delta_decoder_net=d_dec_net,
                    rank_score=float(rank_scores[idx]),
                    qualified=qualified,
                )
            )
            pmass = exact_mass(prod.smiles)
            mass_errs.append(float(np.median(mass_errors_ppm(evidence, pmass))) if pmass is not None else 0.0)

        # Sort descending by rank_score (stable deterministic tie-break by structure_key).
        sort_order = sorted(range(len(scored)), key=lambda i: (-scored[i].rank_score, scored[i].structure_key))
        scored = [scored[i] for i in sort_order]
        mass_errs = [mass_errs[i] for i in sort_order]

        qualified_count = sum(item.qualified for item in scored)
        self.counts["qualified"] += qualified_count

        # Hydrate seed scores (and any override-scored unpinned tail seats) with exact same-batch values.
        hydrated_finalists = list(finalists)
        for idx, seed in enumerate(seeds):
            updates: dict[str, float] = {"tower_score": seed_rte[idx]}
            if seed_fg[idx] is not None:
                updates["fragment_explanation"] = seed_fg[idx]
            if (self.config.decoder_network is not None or seed.decoder_score is None) and seed_dec[idx] is not None:
                updates["decoder_score"] = seed_dec[idx]
            if (self.config.decoder_network is not None or seed.decoder_formula_score is None) and seed_dec_f[
                idx
            ] is not None:
                updates["decoder_formula_score"] = seed_dec_f[idx]
            hydrated_finalists[idx] = seed.model_copy(update=updates)
        for idx in sorted(set(tail_rte) | set(tail_fg)):
            updates = {}
            if idx in tail_rte:
                updates["tower_score"] = tail_rte[idx]
            if idx in tail_fg:
                updates["fragment_explanation"] = tail_fg[idx]
            if updates:
                hydrated_finalists[idx] = hydrated_finalists[idx].model_copy(update=updates)

        new_ranking, inserted = insert_guarded_regioisomers(
            hydrated_finalists,
            scored,
            self.config,
            mass_errors=mass_errs,
            top_k=top_k,
        )
        self.counts["inserted"] += len(inserted)
        return RegioisomerAugmentation(
            triggered=True,
            enumerated_count=len(products),
            precut_count=len(precut_products),
            qualified_count=qualified_count,
            inserted_count=len(inserted),
            ranking=new_ranking,
            inserted=inserted,
            scored=scored,
        )

    def log_summary(self) -> None:
        triggered = self.counts["triggered"]
        total = (
            triggered
            + self.counts["skipped library"]
            + self.counts["skipped all-pinned"]
            + self.counts["skipped empty"]
        )
        if not total:
            return
        timing = ", ".join(f"{name} {sec / max(triggered, 1):.2f}s" for name, sec in self.seconds.items()) or "none"
        logger.info(
            "Regioisomers over %d molecules: %d triggered (%.1f%%), %d library-skipped, %d all-pinned-skipped; "
            "per triggered avg %.0f enumerated, %.0f precut, %.1f qualified, %.2f inserted; "
            "seconds/triggered: %s",
            total,
            triggered,
            100.0 * triggered / total,
            self.counts["skipped library"],
            self.counts["skipped all-pinned"],
            self.counts["enumerated"] / max(triggered, 1),
            self.counts["precut"] / max(triggered, 1),
            self.counts["qualified"] / max(triggered, 1),
            self.counts["inserted"] / max(triggered, 1),
            timing,
        )
