
import math
from collections.abc import Callable, Collection, Mapping, Sequence

import numpy as np

from src.candidates.base import BasePoolScorer
from src.candidates.datamodels import Candidate, PooledCandidate, PoolGroupName
from src.candidates.documented_structures import DocumentationReader
from src.candidates.fragment_explanation import FragmentExplanationScorer
from src.candidates.natural_likeness import NaturalLikeness
from src.candidates.written_generator import WrittenBeamHit, WrittenBeamHits
from src.chem.connectivity_key import ConnectivityKeyer, heavy_atom_signature
from src.common.run_timer import NO_TIMER, RunTimer
from src.decoder.datamodels import StructureLogProbabilities
from src.forward.datamodels import PeakEvidence
from src.forward.forward_scorer import ForwardMatchScorer
from src.spectra.datamodels import Spectrum


def pooled_candidates(
    library_candidates: Sequence[Candidate],
    analog_candidates: Sequence[Candidate],
    fingerprint_candidates: Sequence[Candidate] = (),
    tower_candidates: Sequence[Candidate] = (),
    group_candidates: Mapping[PoolGroupName, Sequence[Candidate]] | None = None,
    deferring_groups: Collection[PoolGroupName] = (),
    *,
    writer_beam_hits: WrittenBeamHits | None = None,
) -> list[PooledCandidate]:
    pool: dict[str, PooledCandidate] = {}
    for score_name, candidates in (
        ("library_score", library_candidates),
        ("analog_score", analog_candidates),
        ("fingerprint_score", fingerprint_candidates),
        ("tower_score", tower_candidates),
    ):
        for candidate in candidates:
            if not candidate.in_pool:
                continue
            known = pool.get(candidate.structure_key) or PooledCandidate(
                structure_key=candidate.structure_key, smiles=candidate.smiles, mass_error_ppm=candidate.mass_error_ppm
            )
            pool[candidate.structure_key] = known.model_copy(update={score_name: candidate.score or None})
    database_keys = set(pool)
    for group_name, candidates in (group_candidates or {}).items():
        for candidate in candidates:
            if candidate.structure_key in database_keys:
                continue
            known = pool.get(candidate.structure_key)
            if known is not None and group_name in deferring_groups:
                continue
            pooled = (
                PooledCandidate(
                    structure_key=candidate.structure_key,
                    smiles=candidate.smiles,
                    mass_error_ppm=candidate.mass_error_ppm,
                    tower_score=candidate.score or None,
                    groups=frozenset({group_name}),
                )
                if known is None
                else known.model_copy(update={"groups": known.groups | {group_name}})
            )
            if group_name == PoolGroupName.PUBCHEM and (rank := getattr(candidate, "pubchem_admission_rank", None)):
                current = pooled.pubchem_admission_rank
                if current is None or rank < current:
                    pooled = pooled.model_copy(update={"pubchem_admission_rank": rank})
            pool[candidate.structure_key] = with_window_fit(pooled, candidate)
    hits = writer_beam_hits
    if hits is None and group_candidates:
        hits = getattr(group_candidates.get(PoolGroupName.WRITTEN), "beam_hits", None)
    result = list(pool.values())
    return writer_beam_candidates(result, hits) if hits is not None else result


def _merged_beam_hit(first: WrittenBeamHit | None, second: WrittenBeamHit) -> WrittenBeamHit:
    if first is None:
        return second
    best_by_rank = first if first.rank <= second.rank else second
    seq_candidates = [h for h in (first, second) if h.seq_rank is not None]
    best_seq = min(seq_candidates, key=lambda h: int(h.seq_rank)) if seq_candidates else best_by_rank
    zw_vals = [h.zipf_weight for h in (first, second) if h.zipf_weight is not None and math.isfinite(h.zipf_weight)]
    wr1_vals = [h.in_wr1 for h in (first, second) if h.in_wr1 is not None]
    fp4_vals = [h.in_fp4 for h in (first, second) if h.in_fp4 is not None]
    return WrittenBeamHit(
        rank=best_by_rank.rank,
        keep_score=best_by_rank.keep_score,
        member_share=max(first.member_share, second.member_share),
        seq_score=best_seq.seq_score,
        seq_rank=best_seq.seq_rank,
        zipf_weight=max(zw_vals) if zw_vals else None,
        in_wr1=any(wr1_vals) if wr1_vals else None,
        in_fp4=any(fp4_vals) if fp4_vals else None,
    )


def writer_beam_candidates(
    pool: Sequence[PooledCandidate],
    beam_hits: WrittenBeamHits | None,
    connectivity_keyer: ConnectivityKeyer | None = None,
) -> list[PooledCandidate]:
    if beam_hits is None or not beam_hits.by_structure_key:
        return list(pool)
    by_skey = beam_hits.by_structure_key
    direct_hits = [by_skey.get(candidate.structure_key) for candidate in pool]
    miss_indices = [idx for idx, hit in enumerate(direct_hits) if hit is None]

    by_ckey: dict[str, WrittenBeamHit] = {}
    miss_sigs: dict[int, tuple[tuple[int, int], ...] | None] = {}
    shared_sigs: set[tuple[tuple[int, int], ...]] = set()
    if miss_indices and connectivity_keyer is not None:
        miss_sig_set: set[tuple[tuple[int, int], ...]] = set()
        for idx in miss_indices:
            sig = heavy_atom_signature(pool[idx].smiles)
            miss_sigs[idx] = sig
            if sig is not None:
                miss_sig_set.add(sig)
        if miss_sig_set:
            beam_sig_entries: list[tuple[tuple[tuple[int, int], ...], str, WrittenBeamHit]] = []
            for skey, skey_hit in by_skey.items():
                smiles = beam_hits.smiles_by_structure_key.get(skey)
                if not smiles:
                    continue
                bsig = heavy_atom_signature(smiles)
                if bsig is not None and bsig in miss_sig_set:
                    shared_sigs.add(bsig)
                    beam_sig_entries.append((bsig, smiles, skey_hit))
            for _, smiles, skey_hit in beam_sig_entries:
                ckey = connectivity_keyer.key(smiles)
                if ckey is not None:
                    by_ckey[ckey] = _merged_beam_hit(by_ckey.get(ckey), skey_hit)

    updated: list[PooledCandidate] = []
    for idx, candidate in enumerate(pool):
        hit = direct_hits[idx]
        if hit is None and by_ckey:
            msig = miss_sigs.get(idx)
            if msig is not None and msig in shared_sigs:
                cand_ckey = connectivity_keyer.key(candidate.smiles)  # type: ignore[union-attr]
                if cand_ckey is not None:
                    hit = by_ckey.get(cand_ckey)
        if hit is not None:
            updates: dict[str, object] = {
                "writer_beam_rank": hit.rank,
                "writer_keep_score": hit.keep_score,
                "writer_member_share": hit.member_share,
            }
            if math.isfinite(hit.seq_score):
                updates["writer_seq_score"] = hit.seq_score
            if hit.seq_rank is not None:
                updates["writer_seq_rank"] = hit.seq_rank
            if hit.zipf_weight is not None and math.isfinite(hit.zipf_weight):
                updates["writer_zipf_weight"] = hit.zipf_weight
            if hit.in_wr1 is not None:
                updates["in_wr1"] = hit.in_wr1
            if hit.in_fp4 is not None:
                updates["in_fp4"] = hit.in_fp4
            updated.append(candidate.model_copy(update=updates))
        else:
            updated.append(candidate)
    return updated


def with_window_fit(pooled: PooledCandidate, carrier: Candidate | PooledCandidate) -> PooledCandidate:
    if carrier.window_fit_mean is None or pooled.window_fit_mean is not None:
        return pooled
    return pooled.model_copy(
        update={"window_fit_mean": carrier.window_fit_mean, "window_fit_spread": carrier.window_fit_spread}
    )


def window_fit_carrier(pool: Sequence[PooledCandidate]) -> PooledCandidate | None:
    """The first candidate of `pool` that holds the PubChem window's fit, the molecule's; None when none does."""
    return next((candidate for candidate in pool if candidate.window_fit_mean is not None), None)


def documented_candidates(
    pool: Sequence[PooledCandidate], documentation_reader: DocumentationReader
) -> list[PooledCandidate]:
    return [
        candidate.model_copy(update={"documentation": documentation_reader.documentation_of(candidate.structure_key)})
        for candidate in pool
    ]


def channel_prior_candidates(
    pool: Sequence[PooledCandidate], priors: Callable[[Sequence[str]], Sequence[float]]
) -> list[PooledCandidate]:
    places = [place for place, candidate in enumerate(pool) if candidate.pubchem_only]
    if not places:
        return list(pool)
    values = dict(zip(places, priors([pool[place].structure_key for place in places]), strict=True))
    return [
        candidate.model_copy(update={"channel_prior": float(values[place])}) if place in values else candidate
        for place, candidate in enumerate(pool)
    ]


def likeness_candidates(pool: Sequence[PooledCandidate], natural_likeness: NaturalLikeness) -> list[PooledCandidate]:
    likeness = natural_likeness.of([candidate.smiles for candidate in pool])
    return [
        candidate.model_copy(update={"natural_likeness": float(value)})
        for candidate, value in zip(pool, likeness, strict=True)
    ]


def generated_tower_candidates(pool: Sequence[PooledCandidate], scores: np.ndarray) -> list[PooledCandidate]:
    return [
        candidate.model_copy(update={"generated_tower_score": None if np.isnan(value) else float(value)})
        for candidate, value in zip(pool, scores, strict=True)
    ]


def fingerprint_separation_candidates(pool: Sequence[PooledCandidate], scores: np.ndarray) -> list[PooledCandidate]:
    return [
        candidate.model_copy(update={"fingerprint_separation_score": None if np.isnan(value) else float(value)})
        for candidate, value in zip(pool, scores, strict=True)
    ]


def fragment_explained_candidates(
    pool: Sequence[PooledCandidate],
    spectra: Sequence[Spectrum],
    fragment_scorer: FragmentExplanationScorer | ForwardMatchScorer,
    groups: Collection[PoolGroupName],
    pool_scorer: BasePoolScorer | None = None,
) -> list[PooledCandidate]:
    return fragment_explained_with_evidence(pool, spectra, fragment_scorer, groups, pool_scorer)[0]


def fragment_explained_with_evidence(
    pool: Sequence[PooledCandidate],
    spectra: Sequence[Spectrum],
    fragment_scorer: FragmentExplanationScorer | ForwardMatchScorer,
    groups: Collection[PoolGroupName],
    pool_scorer: BasePoolScorer | None = None,
    keep_evidence: bool = False,
    run_timer: RunTimer = NO_TIMER,
) -> tuple[list[PooledCandidate], PeakEvidence | None]:
    """`fragment_explained_candidates`, and with `keep_evidence` (or a `pool_scorer`) and the fragment generator as
    the judge, the pass's peak evidence for the whole pool: what a traced run keeps as `kept_landed.parquet` without a
    second pass. A candidate the judge did not judge lands nothing and has no generated spectrum there."""
    wanted = frozenset(groups)
    judged = [position for position, candidate in enumerate(pool) if not wanted or candidate.groups & wanted]
    if not judged:
        return list(pool), None
    smiles = [pool[position].smiles for position in judged]
    selector_scores, whole = None, None
    if (pool_scorer is not None or keep_evidence) and isinstance(fragment_scorer, ForwardMatchScorer):
        explained, evidence = fragment_scorer.explained_by_peak(spectra, smiles)
        if evidence is not None:
            if pool_scorer is not None:
                with run_timer.stage(":reader"):
                    selector_scores = pool_scorer.scores([pool[position] for position in judged], evidence)
            whole = _whole_pool_evidence(evidence, judged, len(pool))
    else:
        explained = fragment_scorer.explained(spectra, smiles)
    if explained is None:
        return list(pool), None
    answers = dict(zip(judged, explained.tolist(), strict=True))
    scores = dict(zip(judged, selector_scores, strict=True)) if selector_scores is not None else {}
    scored = [
        candidate.model_copy(
            update={"fragment_explanation": answers[position]}
            | ({"selector_score": scores[position]} if position in scores else {})
        )
        if position in answers
        else candidate
        for position, candidate in enumerate(pool)
    ]
    return scored, whole


def _whole_pool_evidence(evidence: PeakEvidence, judged: Sequence[int], count: int) -> PeakEvidence:
    if len(judged) == count:
        return evidence
    landed = []
    for spectrum_landed in evidence.landed:
        full = np.zeros((count, spectrum_landed.shape[1]))
        full[list(judged)] = spectrum_landed
        landed.append(full)
    generated = np.zeros(count, dtype=bool)
    generated[list(judged)] = evidence.generated
    return evidence.model_copy(update={"landed": tuple(landed), "generated": generated})


def judged_candidates(
    pool: Sequence[PooledCandidate], log_probabilities: StructureLogProbabilities
) -> list[PooledCandidate]:
    return [
        candidate.model_copy(update={"decoder_score": given_spectra, "decoder_formula_score": given_formula})
        for candidate, given_spectra, given_formula in zip(
            pool, log_probabilities.given_spectra, log_probabilities.given_formula, strict=True
        )
    ]


def submitted_candidates(
    ordered: Sequence[Candidate], pool: Sequence[PooledCandidate], submitted_groups: Sequence[PoolGroupName] | None
) -> list[Candidate]:
    if submitted_groups is None:
        return list(ordered)
    submitted = set(submitted_groups)
    database_group = frozenset({PoolGroupName.DATABASE})
    groups_by_candidate = {
        (candidate.structure_key, candidate.smiles): candidate.groups or database_group for candidate in pool
    }

    def belongs_to_submitted_groups(candidate: Candidate) -> bool:
        identity = (candidate.structure_key, candidate.smiles)
        return bool(groups_by_candidate.get(identity, database_group) & submitted)

    return [candidate for candidate in ordered if belongs_to_submitted_groups(candidate)]



MASKED_GROUPS = frozenset({PoolGroupName.PUBCHEM, PoolGroupName.DOCUMENTED, PoolGroupName.CATALOG_FINGERPRINT})


def absence_masking(
    pool: Sequence[PooledCandidate], absent_connectivity_keys: frozenset[str], connectivity_keyer: ConnectivityKeyer
) -> Callable[[Candidate | PooledCandidate], bool]:
    """Whether the ranking masks a candidate: a PubChem, documented or catalog candidate of `pool` whose connectivity
    key is among `absent_connectivity_keys` (a class 3 split's true structures). The key is computed only for a
    candidate of those groups, when it is asked about; with no absent key, nothing is masked.

    Example: a class 3 split whose true structure is ethanol masks PubChem's ethanol, and not the database's."""
    candidates_to_check = {
        (candidate.structure_key, candidate.smiles) for candidate in pool if candidate.groups & MASKED_GROUPS
    }

    def masked(candidate: Candidate | PooledCandidate) -> bool:
        return bool(
            absent_connectivity_keys
            and (candidate.structure_key, candidate.smiles) in candidates_to_check
            and connectivity_keyer.key(candidate.smiles) in absent_connectivity_keys
        )

    return masked
