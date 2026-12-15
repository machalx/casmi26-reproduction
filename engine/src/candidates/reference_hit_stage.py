
import numpy as np

from src.candidates.base import BaseRankingStage
from src.candidates.candidate_union import submitted_candidates
from src.candidates.datamodels import (
    Candidate,
    MassEvidence,
    RankedCandidate,
    RankedList,
    ReferenceHitStageConfig,
    ReferenceName,
    StageContext,
)
from src.candidates.mass_evidence import mass_errors_ppm
from src.candidates.ranked_lists import vote_key
from src.candidates.reference_hit_index import ReferenceHitIndex
from src.chem.connectivity_key import ConnectivityKeyer

REFERENCE_HIT_STAGE = "reference-hit"
# One event a molecule (the first four), then what was done for it.
SHIELDED = "shielded by a library score"
NO_MATCH = "no match"
UNDER_THE_SCORE = "the best match is under the score"
TOO_MANY_NAMES = "the best match names too many structures"
FIRST_PLACE = "first place"
SECOND_PLACE = "second place"
ENTERED = "a structure the ranking lacked entered"
# The settings a replay reads the stage at (`reference_hit_variants`).
AS_SET, ONE_NAME, FIRST_ONLY, HELD_SCANS_IN = "as-set", "one-name", "first-only", "held-scans-in"


def reference_hit_variants(config: ReferenceHitStageConfig) -> dict[str, ReferenceHitStageConfig]:
    settings = config.model_dump()
    return {
        AS_SET: config,
        ONE_NAME: ReferenceHitStageConfig(**{**settings, "max_names": None, "listed_names": 1}),
        FIRST_ONLY: ReferenceHitStageConfig(**{**settings, "second_score": None}),
        HELD_SCANS_IN: ReferenceHitStageConfig(**{**settings, "leave_out_held": False}),
    }


class ReferenceHitStage(BaseRankingStage):
    """The names of the molecule's best reference match at the ranking's first places, or from its second     (`ReferenceHitStageConfig`), over the ranking's candidates (not its tail)."""

    def __init__(
        self,
        reference_hit_index: ReferenceHitIndex,
        connectivity_keyer: ConnectivityKeyer,
        config: ReferenceHitStageConfig,
    ):
        super().__init__(REFERENCE_HIT_STAGE)
        self.reference_hit_index = reference_hit_index
        self.connectivity_keyer = connectivity_keyer
        self.config = config

    def _staged(self, ranking: RankedList, context: StageContext) -> RankedList:
        config = self.config
        shield = config.library_shield
        if shield is not None and any((candidate.library_score or 0.0) >= shield for candidate in context.pool):
            self.counts[SHIELDED] += 1
            return ranking
        score, matched = self._best_match(context.evidence)
        if not matched:
            self.counts[NO_MATCH] += 1
            return ranking
        lowest = config.first_score if config.second_score is None else config.second_score
        if score < lowest:
            self.counts[UNDER_THE_SCORE] += 1
            return ranking
        entries = list(ranking.candidates)
        reachable = {
            id(candidate)
            for candidate in submitted_candidates(
                [entry.candidate for entry in entries], context.pool, context.submitted_groups
            )
        }
        live = [
            position
            for position, entry in enumerate(entries)
            if id(entry.candidate) in reachable and not context.masked(entry.candidate)
        ]
        # A candidate that takes no place (masked, outside the submitted groups, or of the tail) is not listed a
        # second time under the same identity: its name takes no place either.
        live_set = set(live)
        left_out = {entry.identity for position, entry in enumerate(entries) if position not in live_set}
        left_out |= {entry.identity for entry in ranking.tail}
        names: dict[str, ReferenceName] = {}
        for name in matched:
            key = self.connectivity_keyer.key(name.smiles)
            if key is not None and (name.structure_key, name.smiles) not in left_out:
                names.setdefault(key, name)
        if not names:
            self.counts[NO_MATCH] += 1
            return ranking
        if config.max_names is not None and len(names) > config.max_names:
            self.counts[TOO_MANY_NAMES] += 1
            return ranking
        held = self._held_positions(entries, live, names)
        # A name the ranking holds before one it does not; the held in the ranking's order, the others by SMILES.
        in_order = sorted(names, key=lambda key: (key not in held, held.get(key, 0), names[key].smiles, key))
        listed = in_order[: config.listed_names] if config.listed_names is not None else in_order
        block = [
            entries[held[key]] if key in held else self._entered(key, names[key], score, context) for key in listed
        ]
        moved = {held[key] for key in listed if key in held}
        place = FIRST_PLACE if score >= config.first_score else SECOND_PLACE
        self.counts[place] += 1
        self.counts[f"{place}, {len(block)} name{'s' if len(block) != 1 else ''}"] += 1
        if len(moved) < len(block):
            self.counts[ENTERED] += 1
        if place == FIRST_PLACE or not live:
            rest = [entry for position, entry in enumerate(entries) if position not in moved]
            return ranking.model_copy(update={"candidates": (*block, *rest)})
        # The second place: the ranking's leader stays first, also when it is one of the names.
        leader = live[0]
        block = [entry for entry in block if entry is not entries[leader]]
        kept = [position for position in range(len(entries)) if position not in moved or position == leader]
        after_leader = kept.index(leader) + 1
        rest = [entries[position] for position in kept]
        return ranking.model_copy(update={"candidates": (*rest[:after_leader], *block, *rest[after_leader:])})

    def _best_match(self, evidence: MassEvidence) -> tuple[float, list[ReferenceName]]:
        """The molecule's best score and the names of the scans that reach it, over its spectra: only the names whose
        exact mass fits the molecule's neutral mass, and only the scans that have such a name. No such scan:
        (0.0, [])."""
        config = self.config
        if not evidence.spectra:
            return 0.0, []
        neutral_mass = evidence.neutral_mass
        gate = max(config.mass_tolerance_da, neutral_mass * config.mass_tolerance_ppm * 1e-6)
        best, matched = 0.0, []
        for spectrum in evidence.spectra:
            hits = self.reference_hit_index.hits(
                spectrum, config.precursor_tolerance_ppm, config.precursor_tolerance_da, config.matched_peaks
            )
            for hit in hits:
                fitting = [name for name in hit.names if abs(name.exact_mass - neutral_mass) <= gate]
                if not fitting or hit.score < best:
                    continue
                if hit.score > best:
                    best, matched = hit.score, []
                matched.extend(fitting)
        return best, matched

    def _held_positions(
        self, entries: list[RankedCandidate], live: list[int], names: dict[str, ReferenceName]
    ) -> dict[str, int]:
        """For each name the ranking holds, the position of its first candidate that reaches the ranking: found by
        connectivity key among the ranking's first `held_places` places (a place is one key, as the ranking counts
        them), and by the library's structure key at any depth. Keying every candidate of a pool costs seconds, and
        the first places are keyed for the ranking anyway."""
        held: dict[str, int] = {}
        by_structure_key = {name.structure_key: key for key, name in names.items()}
        seen: set[str] = set()
        for position in live:
            entry = entries[position]
            key = by_structure_key.get(entry.structure_key)
            if len(seen) < self.config.held_places:
                key = vote_key(entry, self.connectivity_keyer)
                if key is not None:
                    seen.add(key)
            if key in names and key not in held:
                held[key] = position
                if len(held) == len(names):
                    break
        return held

    def _entered(self, key: str, name: ReferenceName, score: float, context: StageContext) -> RankedCandidate:
        """A name no candidate of the ranking holds, as a candidate of its own: the library's structure, the match as
        its score, and no column of the pool."""
        errors = mass_errors_ppm(context.evidence, name.exact_mass)
        return RankedCandidate(
            candidate=Candidate(
                structure_key=name.structure_key,
                smiles=name.smiles,
                score=score,
                mass_error_ppm=0.0 if context.mass_independent or not len(errors) else float(np.median(errors)),
            ),
            connectivity_key=key,
            score=score,
            origin=REFERENCE_HIT_STAGE,
        )
