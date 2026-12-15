
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Self

import numpy as np
from pydantic import ConfigDict, model_validator

from src.candidates.datamodels import (
    DecoderShareConfig,
    FragmentShareConfig,
    PooledCandidate,
    PoolGroupConfig,
    PoolGroupName,
    PoolOrder,
    TowersTerm,
    World,
)
from src.candidates.score_orderers import DecoderShareOrderer, FragmentShareOrderer, ScoreOrderer
from src.common.content_hash import content_fingerprint
from src.common.datamodels import FrozenModel

# The groups whose candidates only an outside source holds: a candidate of one is in the world `pubchem`.
OUTSIDE_SOURCE_GROUPS = frozenset({PoolGroupName.PUBCHEM, PoolGroupName.DOCUMENTED, PoolGroupName.CATALOG_FINGERPRINT})
# Generated 1-move edit/regioisomer groups that inherit `EDITS` penalty when not explicitly listed in `pool_groups`.
EDIT_LIKE_GROUPS = frozenset({PoolGroupName.EDITS, PoolGroupName.REGIOISOMERS, PoolGroupName.PUBCHEM_EDITS})
TERMS_FEATURE_SET = "terms-v1"
# `terms-v1` with each term standardized within its pool (`ConstantTerms.standardized`): over the whole pool, or
# over its best 50 by the profile's own order. The form `network` has the same two (`peak_reader`).
STANDARDIZED_TERMS_FEATURE_SET = "terms-z-v1"
STANDARDIZED_BEST_TERMS_FEATURE_SET = "terms-z50-v1"
STANDARDIZED_LANDED_FEATURE_SET = "landed-z-v1"
STANDARDIZED_BEST_LANDED_FEATURE_SET = "landed-z50-v1"
# Each standardized feature set: over how many of the profile's best candidates its means and spreads are taken
# (None: the whole pool).
STANDARDIZED_FEATURE_SETS: dict[str, int | None] = {
    STANDARDIZED_TERMS_FEATURE_SET: None,
    STANDARDIZED_BEST_TERMS_FEATURE_SET: 50,
    STANDARDIZED_LANDED_FEATURE_SET: None,
    STANDARDIZED_BEST_LANDED_FEATURE_SET: 50,
}
# `selector validate --standardize` and `fit --standardize`: the name of a standardizing, its two feature sets
# (the form `constants`'s, the form `network`'s).
STANDARDIZINGS: dict[str, tuple[str, str]] = {
    "pool": (STANDARDIZED_TERMS_FEATURE_SET, STANDARDIZED_LANDED_FEATURE_SET),
    "best50": (STANDARDIZED_BEST_TERMS_FEATURE_SET, STANDARDIZED_BEST_LANDED_FEATURE_SET),
}

# A spread under this is a constant column: its standardized values are 0.
CONSTANT_SPREAD = 1e-9
# The terms of `terms-v1`, in their order; a profile without one of the blocks has no column for it.
ANALOG_TERM, TOWERS_TERM, DECODER_TERM, FRAGMENTS_TERM = "analog", "towers", "decoder", "fragments"
# The terms a feature set adds after `terms-v1`'s, each a field of `PooledCandidate` the profile has no weight for

GRAPH_TERM = "graph"
JOINT_TERM = "joint"

# spectrum tower reading the candidate's generated spectra.
FINGERPRINT_TERM = "fingerprint"

FINGERPRINT_SEPARATION_TERM = "fingerprint-separation"
GENERATED_TOWER_TERM = "generated-tower"

DOCUMENTATION_TERM = "documentation"

NEIGHBOUR_MATCH_TERM = "neighbour-match"
NEIGHBOUR_LIKENESS_TERM = "neighbour-likeness"

# `table-ranker validate --write-column`, or by a run with the block `table_ranker`.
TABLE_RANKER_TERM = "table-ranker"

# without references.
REFERENCE_EVIDENCE_TERM = "reference-evidence"

# over the molecule's spectra of cos(z, z') / 0.05 plus the fragment leg for a network with the leg.
ROUND_TRIP_TERM = "round-trip"

# `analogs max-columns` writes, each a term of its own. A molecule without an analog reads 0 in each.
ANALOG_MAX_PRODUCT_TERM = "analog-max-product"
ANALOG_MAX_TANIMOTO_TERM = "analog-max-tanimoto"
ANALOG_BEST_TANIMOTO_TERM = "analog-best-tanimoto"
ANALOG_ISOMER_PRODUCT_TERM = "analog-isomer-product"
ANALOG_NP_MAX_PRODUCT_TERM = "analog-np-max-product"
ANALOG_NP_MAX_TANIMOTO_TERM = "analog-np-max-tanimoto"
# The three over every analog of the molecule, then the three over its analogs of one kind.
ANALOG_MAX_MAIN_TERMS = (ANALOG_MAX_PRODUCT_TERM, ANALOG_MAX_TANIMOTO_TERM, ANALOG_BEST_TANIMOTO_TERM)
ANALOG_MAX_TERMS = (
    *ANALOG_MAX_MAIN_TERMS,
    ANALOG_ISOMER_PRODUCT_TERM,
    ANALOG_NP_MAX_PRODUCT_TERM,
    ANALOG_NP_MAX_TANIMOTO_TERM,
)
EXTRA_TERM_FIELDS = {
    GRAPH_TERM: "graph_score",
    JOINT_TERM: "joint_score",
    FINGERPRINT_TERM: "fingerprint_network_score",
    FINGERPRINT_SEPARATION_TERM: "fingerprint_separation_score",
    GENERATED_TOWER_TERM: "generated_tower_score",
    DOCUMENTATION_TERM: "documentation",
    NEIGHBOUR_MATCH_TERM: "neighbour_match",
    NEIGHBOUR_LIKENESS_TERM: "neighbour_likeness",
    TABLE_RANKER_TERM: "table_ranker_score",
    REFERENCE_EVIDENCE_TERM: "reference_evidence",
    ROUND_TRIP_TERM: "round_trip_score",
    # Each max form's column is its term's name with underscores (`analog-max-product`: `analog_max_product`).
    **{term: term.replace("-", "_") for term in ANALOG_MAX_TERMS},
}

# projection, a tuple column (`round-trip-encoder embedding-column`) whose numbers are terms of their own, the leading
# first; and the score times the share of the molecule's spectra under 5 fragment peaks. A share the same for every
# candidate of a pool moves no order under the listwise loss, so it enters as that product: with the score's own
# weight w and this term's w', the score weighs w + w' on a molecule whose spectra all have few peaks and w on one
# whose spectra have none.
ROUND_TRIP_FEW_PEAKS_TERM = "round-trip-few-peaks"
ROUND_TRIP_PROJECTION_FIELD = "round_trip_projection"
ROUND_TRIP_PROJECTION_DIMENSIONS = 16
ROUND_TRIP_PROJECTION_TERMS = tuple(
    f"round-trip-projection-{place}" for place in range(1, ROUND_TRIP_PROJECTION_DIMENSIONS + 1)
)
# A term read as one number of a tuple column: the column and the number's place in it.
INDEXED_TERM_FIELDS: dict[str, tuple[str, int]] = {
    term: (ROUND_TRIP_PROJECTION_FIELD, place) for place, term in enumerate(ROUND_TRIP_PROJECTION_TERMS)
}
# A term read as the product of two columns.
PRODUCT_TERM_FIELDS: dict[str, tuple[str, str]] = {
    ROUND_TRIP_FEW_PEAKS_TERM: ("round_trip_score", "round_trip_few_peaks"),
}

# so a run computes them wherever it computes the judges. A judge is a term of `terms-v1`; each of its two terms is in
# the units of `STANDING_UNITS`.
STANDING_JUDGES = ("analog", "towers", "fragments")
STANDING_TERMS = tuple(f"standing-{judge}" for judge in STANDING_JUDGES)
OUTSIDE_TERMS = tuple(f"outside-{judge}" for judge in STANDING_JUDGES)
SIZE_PUBCHEM_TERM, SIZE_GENERATED_TERM = "size-pubchem", "size-generated"
SIZE_TERMS = (SIZE_PUBCHEM_TERM, SIZE_GENERATED_TERM)
STANDING_ROW_TERMS = (*STANDING_TERMS, *OUTSIDE_TERMS, *SIZE_TERMS)
# Ten times the competing order's hand-set weight of each judge (1, 0.5, 0.3): what the judge's own term weighs at a
# fit's start. A standing term is its difference times this, so a learned weight of 1 moves a candidate as far as the
# judge's own term does. The form `network` takes 300 steps of 0.02 from a weight of 0, and reaches a weight of a few
# tenths surely and one of ten never.
STANDING_UNITS = {"analog": 10.0, "towers": 5.0, "fragments": 3.0}
KNOWN_EXTRA_TERMS = (*EXTRA_TERM_FIELDS, *INDEXED_TERM_FIELDS, *PRODUCT_TERM_FIELDS, *STANDING_ROW_TERMS)


def extra_term_columns(term: str) -> tuple[str, ...]:
    """The columns of `PooledCandidate` an extra term reads; none for a term computed from the pool (the standing
    row)."""
    if term in STANDING_ROW_TERMS:
        return ()
    if term in INDEXED_TERM_FIELDS:
        return (INDEXED_TERM_FIELDS[term][0],)
    if term in PRODUCT_TERM_FIELDS:
        return PRODUCT_TERM_FIELDS[term]
    return (EXTRA_TERM_FIELDS[term],)


def extra_term_value(candidate: PooledCandidate, term: str) -> float | None:
    """An extra term's value for `candidate`: its column, one number of a tuple column, or the product of two
    columns; None when a column it reads is None (the term then reads 0).

    Example: `round_trip_score` 12.0 and `round_trip_few_peaks` 0.5 give `round-trip-few-peaks` 6.0; a projection
    (0.4, -1.2) gives `round-trip-projection-2` -1.2."""
    if term in INDEXED_TERM_FIELDS:
        field, place = INDEXED_TERM_FIELDS[term]
        values = getattr(candidate, field)
        return None if values is None or place >= len(values) else float(values[place])
    if term in PRODUCT_TERM_FIELDS:
        first, second = (getattr(candidate, field) for field in PRODUCT_TERM_FIELDS[term])
        return None if first is None or second is None else float(first) * float(second)
    return getattr(candidate, EXTRA_TERM_FIELDS[term])


GRAPH_TERMS_FEATURE_SET = "terms-graph-v1"
GRAPH_LANDED_FEATURE_SET = "landed-graph-v1"
JOINT_TERMS_FEATURE_SET = "terms-joint-v1"
JOINT_LANDED_FEATURE_SET = "landed-joint-v1"
FINGERPRINT_TERMS_FEATURE_SET = "terms-fingerprint-v1"
FINGERPRINT_LANDED_FEATURE_SET = "landed-fingerprint-v1"
GENERATED_TOWER_TERMS_FEATURE_SET = "terms-generated-tower-v1"
GENERATED_TOWER_LANDED_FEATURE_SET = "landed-generated-tower-v1"
BOTH_UNTRAINED_TERMS_FEATURE_SET = "terms-fingerprint-generated-tower-v1"
BOTH_UNTRAINED_LANDED_FEATURE_SET = "landed-fingerprint-generated-tower-v1"
DOCUMENTATION_TERMS_FEATURE_SET = "terms-documentation-v1"
DOCUMENTATION_LANDED_FEATURE_SET = "landed-documentation-v1"
JOINT_DOCUMENTATION_TERMS_FEATURE_SET = "terms-joint-documentation-v1"
JOINT_DOCUMENTATION_LANDED_FEATURE_SET = "landed-joint-documentation-v1"
FINGERPRINT_DOCUMENTATION_TERMS_FEATURE_SET = "terms-fingerprint-documentation-v1"
FINGERPRINT_DOCUMENTATION_LANDED_FEATURE_SET = "landed-fingerprint-documentation-v1"
SEPARATION_TERMS_FEATURE_SET = "terms-fingerprint-separation-v1"
SEPARATION_LANDED_FEATURE_SET = "landed-fingerprint-separation-v1"
SEPARATION_DOCUMENTATION_TERMS_FEATURE_SET = "terms-fingerprint-separation-documentation-v1"
SEPARATION_DOCUMENTATION_LANDED_FEATURE_SET = "landed-fingerprint-separation-documentation-v1"
BOTH_FINGERPRINTS_DOCUMENTATION_TERMS_FEATURE_SET = "terms-fingerprint-fingerprint-separation-documentation-v1"
BOTH_FINGERPRINTS_DOCUMENTATION_LANDED_FEATURE_SET = "landed-fingerprint-fingerprint-separation-documentation-v1"
# `--extra-term` for the two untrained columns read together, and for the joint encoder's score or the fingerprint
# network's with the documentation: several terms are a named pair, each with its own feature sets.
BOTH_UNTRAINED_TERMS = f"{FINGERPRINT_TERM}+{GENERATED_TOWER_TERM}"
JOINT_DOCUMENTATION_TERMS = f"{JOINT_TERM}+{DOCUMENTATION_TERM}"
FINGERPRINT_DOCUMENTATION_TERMS = f"{FINGERPRINT_TERM}+{DOCUMENTATION_TERM}"
SEPARATION_DOCUMENTATION_TERMS = f"{FINGERPRINT_SEPARATION_TERM}+{DOCUMENTATION_TERM}"
BOTH_FINGERPRINTS_DOCUMENTATION_TERMS = f"{FINGERPRINT_TERM}+{FINGERPRINT_SEPARATION_TERM}+{DOCUMENTATION_TERM}"
# Each feature set with extra terms: the terms, and the form whose feature set it is (`constants`, `network`).
EXTRA_TERM_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    GRAPH_TERMS_FEATURE_SET: (GRAPH_TERM,),
    GRAPH_LANDED_FEATURE_SET: (GRAPH_TERM,),
    JOINT_TERMS_FEATURE_SET: (JOINT_TERM,),
    JOINT_LANDED_FEATURE_SET: (JOINT_TERM,),
    FINGERPRINT_TERMS_FEATURE_SET: (FINGERPRINT_TERM,),
    FINGERPRINT_LANDED_FEATURE_SET: (FINGERPRINT_TERM,),
    GENERATED_TOWER_TERMS_FEATURE_SET: (GENERATED_TOWER_TERM,),
    GENERATED_TOWER_LANDED_FEATURE_SET: (GENERATED_TOWER_TERM,),
    BOTH_UNTRAINED_TERMS_FEATURE_SET: (FINGERPRINT_TERM, GENERATED_TOWER_TERM),
    BOTH_UNTRAINED_LANDED_FEATURE_SET: (FINGERPRINT_TERM, GENERATED_TOWER_TERM),
    DOCUMENTATION_TERMS_FEATURE_SET: (DOCUMENTATION_TERM,),
    DOCUMENTATION_LANDED_FEATURE_SET: (DOCUMENTATION_TERM,),
    JOINT_DOCUMENTATION_TERMS_FEATURE_SET: (JOINT_TERM, DOCUMENTATION_TERM),
    JOINT_DOCUMENTATION_LANDED_FEATURE_SET: (JOINT_TERM, DOCUMENTATION_TERM),
    FINGERPRINT_DOCUMENTATION_TERMS_FEATURE_SET: (FINGERPRINT_TERM, DOCUMENTATION_TERM),
    FINGERPRINT_DOCUMENTATION_LANDED_FEATURE_SET: (FINGERPRINT_TERM, DOCUMENTATION_TERM),
    SEPARATION_TERMS_FEATURE_SET: (FINGERPRINT_SEPARATION_TERM,),
    SEPARATION_LANDED_FEATURE_SET: (FINGERPRINT_SEPARATION_TERM,),
    SEPARATION_DOCUMENTATION_TERMS_FEATURE_SET: (FINGERPRINT_SEPARATION_TERM, DOCUMENTATION_TERM),
    SEPARATION_DOCUMENTATION_LANDED_FEATURE_SET: (FINGERPRINT_SEPARATION_TERM, DOCUMENTATION_TERM),
    BOTH_FINGERPRINTS_DOCUMENTATION_TERMS_FEATURE_SET: (
        FINGERPRINT_TERM,
        FINGERPRINT_SEPARATION_TERM,
        DOCUMENTATION_TERM,
    ),
    BOTH_FINGERPRINTS_DOCUMENTATION_LANDED_FEATURE_SET: (
        FINGERPRINT_TERM,
        FINGERPRINT_SEPARATION_TERM,
        DOCUMENTATION_TERM,
    ),
}
# `selector validate --extra-term` and `fit --extra-term`: the term's (or terms') two feature sets (the form
# `constants`'s, the form `network`'s).
EXTRA_TERM_SETS: dict[str, tuple[str, str]] = {
    GRAPH_TERM: (GRAPH_TERMS_FEATURE_SET, GRAPH_LANDED_FEATURE_SET),
    JOINT_TERM: (JOINT_TERMS_FEATURE_SET, JOINT_LANDED_FEATURE_SET),
    FINGERPRINT_TERM: (FINGERPRINT_TERMS_FEATURE_SET, FINGERPRINT_LANDED_FEATURE_SET),
    GENERATED_TOWER_TERM: (GENERATED_TOWER_TERMS_FEATURE_SET, GENERATED_TOWER_LANDED_FEATURE_SET),
    BOTH_UNTRAINED_TERMS: (BOTH_UNTRAINED_TERMS_FEATURE_SET, BOTH_UNTRAINED_LANDED_FEATURE_SET),
    DOCUMENTATION_TERM: (DOCUMENTATION_TERMS_FEATURE_SET, DOCUMENTATION_LANDED_FEATURE_SET),
    JOINT_DOCUMENTATION_TERMS: (JOINT_DOCUMENTATION_TERMS_FEATURE_SET, JOINT_DOCUMENTATION_LANDED_FEATURE_SET),
    FINGERPRINT_DOCUMENTATION_TERMS: (
        FINGERPRINT_DOCUMENTATION_TERMS_FEATURE_SET,
        FINGERPRINT_DOCUMENTATION_LANDED_FEATURE_SET,
    ),
    FINGERPRINT_SEPARATION_TERM: (SEPARATION_TERMS_FEATURE_SET, SEPARATION_LANDED_FEATURE_SET),
    SEPARATION_DOCUMENTATION_TERMS: (
        SEPARATION_DOCUMENTATION_TERMS_FEATURE_SET,
        SEPARATION_DOCUMENTATION_LANDED_FEATURE_SET,
    ),
    BOTH_FINGERPRINTS_DOCUMENTATION_TERMS: (
        BOTH_FINGERPRINTS_DOCUMENTATION_TERMS_FEATURE_SET,
        BOTH_FINGERPRINTS_DOCUMENTATION_LANDED_FEATURE_SET,
    ),
}

# score and the documentation (today's competing base), with the match alone there too (the flag withheld). Each is
# named by its terms joined by `+`, its feature sets `terms-` and `landed-` with the terms joined by `-`.
NEIGHBOUR_TERM_SETS: tuple[tuple[str, ...], ...] = (
    (NEIGHBOUR_MATCH_TERM, NEIGHBOUR_LIKENESS_TERM),
    (NEIGHBOUR_LIKENESS_TERM,),
    (FINGERPRINT_SEPARATION_TERM, DOCUMENTATION_TERM, NEIGHBOUR_MATCH_TERM, NEIGHBOUR_LIKENESS_TERM),
    (FINGERPRINT_SEPARATION_TERM, DOCUMENTATION_TERM, NEIGHBOUR_LIKENESS_TERM),
    (FINGERPRINT_SEPARATION_TERM, DOCUMENTATION_TERM, NEIGHBOUR_MATCH_TERM),
)

TABLE_RANKER_TERM_SETS: tuple[tuple[str, ...], ...] = (
    (FINGERPRINT_SEPARATION_TERM, DOCUMENTATION_TERM, TABLE_RANKER_TERM),
)

# (the competing base), read with and without it.
REFERENCE_EVIDENCE_TERM_SETS: tuple[tuple[str, ...], ...] = (
    (REFERENCE_EVIDENCE_TERM,),
    (FINGERPRINT_SEPARATION_TERM, DOCUMENTATION_TERM, REFERENCE_EVIDENCE_TERM),
)

# documentation in the separation score's place (replacing).
ROUND_TRIP_TERM_SETS: tuple[tuple[str, ...], ...] = (
    (ROUND_TRIP_TERM,),
    (FINGERPRINT_SEPARATION_TERM, DOCUMENTATION_TERM, ROUND_TRIP_TERM),
    (DOCUMENTATION_TERM, ROUND_TRIP_TERM),
)
for _terms in (*NEIGHBOUR_TERM_SETS, *TABLE_RANKER_TERM_SETS, *REFERENCE_EVIDENCE_TERM_SETS, *ROUND_TRIP_TERM_SETS):
    _sets = (f"terms-{'-'.join(_terms)}-v1", f"landed-{'-'.join(_terms)}-v1")
    EXTRA_TERM_SETS["+".join(_terms)] = _sets
    EXTRA_TERM_FEATURE_SETS.update(dict.fromkeys(_sets, _terms))


# set with the projection is named in short, `round-trip-embedding-kN`; its feature sets `terms-` and `landed-` with
# the name's `+` as `-`.
_EMBEDDING_BASE = (FINGERPRINT_SEPARATION_TERM, DOCUMENTATION_TERM, ROUND_TRIP_TERM, ROUND_TRIP_FEW_PEAKS_TERM)
ROUND_TRIP_EMBEDDING_TERM_SETS: dict[str, tuple[str, ...]] = {
    "+".join(_EMBEDDING_BASE): _EMBEDDING_BASE,
    **{
        f"{FINGERPRINT_SEPARATION_TERM}+{DOCUMENTATION_TERM}+{ROUND_TRIP_TERM}+round-trip-embedding-k{width}": (
            *_EMBEDDING_BASE,
            *ROUND_TRIP_PROJECTION_TERMS[:width],
        )
        for width in (8, 16)
    },
}
for _name, _terms in ROUND_TRIP_EMBEDDING_TERM_SETS.items():
    _sets = (f"terms-{_name.replace('+', '-')}-v1", f"landed-{_name.replace('+', '-')}-v1")
    EXTRA_TERM_SETS[_name] = _sets
    EXTRA_TERM_FEATURE_SETS.update(dict.fromkeys(_sets, _terms))

# by its terms joined by `+`, as the sets above), the three over every analog (`analog-max-main`) and all six
# (`analog-max-all`), those two named in short; their feature sets `terms-` and `landed-` with the name's `+` as `-`.
_COMPETING_BASE = (FINGERPRINT_SEPARATION_TERM, DOCUMENTATION_TERM)
ANALOG_MAX_TERM_SETS: dict[str, tuple[str, ...]] = {
    **{"+".join((*_COMPETING_BASE, term)): (*_COMPETING_BASE, term) for term in ANALOG_MAX_TERMS},
    "+".join((*_COMPETING_BASE, "analog-max-main")): (*_COMPETING_BASE, *ANALOG_MAX_MAIN_TERMS),
    "+".join((*_COMPETING_BASE, "analog-max-all")): (*_COMPETING_BASE, *ANALOG_MAX_TERMS),
}
for _name, _terms in ANALOG_MAX_TERM_SETS.items():
    _sets = (f"terms-{_name.replace('+', '-')}-v1", f"landed-{_name.replace('+', '-')}-v1")
    EXTRA_TERM_SETS[_name] = _sets
    EXTRA_TERM_FEATURE_SETS.update(dict.fromkeys(_sets, _terms))



# its three parts read apart for the mechanism (`standing`: the three terms against the candidate's own kind;
# `outside`: the three against the database's best; `sizes`: the two sizes). Named in short, as the max forms are.
STANDING_ROW_TERM_SETS: dict[str, tuple[str, ...]] = {
    "+".join((*_COMPETING_BASE, "standing-row")): (*_COMPETING_BASE, *STANDING_ROW_TERMS),
    "+".join((*_COMPETING_BASE, "standing")): (*_COMPETING_BASE, *STANDING_TERMS),
    "+".join((*_COMPETING_BASE, "outside")): (*_COMPETING_BASE, *OUTSIDE_TERMS),
    "+".join((*_COMPETING_BASE, "sizes")): (*_COMPETING_BASE, *SIZE_TERMS),
}
for _name, _terms in STANDING_ROW_TERM_SETS.items():
    _sets = (f"terms-{_name.replace('+', '-')}-v1", f"landed-{_name.replace('+', '-')}-v1")
    EXTRA_TERM_SETS[_name] = _sets
    EXTRA_TERM_FEATURE_SETS.update(dict.fromkeys(_sets, _terms))


def extra_terms(feature_set: str | None) -> tuple[str, ...]:
    """The terms `feature_set` adds after `terms-v1`'s; none for every other feature set."""
    return EXTRA_TERM_FEATURE_SETS.get(feature_set or "", ())


PENALTY_PREFIX = "penalty:"
# The orders whose score `terms-v1` can take apart: a confident library match, then the analog evidence alone or with
# the towers.
TERMS_ORDERS = frozenset({PoolOrder.CONFIDENT_LIBRARY, PoolOrder.CONFIDENT_LIBRARY_THEN_ANALOG_AND_TOWERS})


def candidate_world(candidate: PooledCandidate) -> World:
    """The world `candidate`'s being true would mean: a database candidate with a library score is `references`, one
    without is `database`, a candidate PubChem (or another outside source) proposed is `pubchem`, even when an edit
    made it too, and an edit product or a written structure that no source holds is `nowhere`."""
    if candidate.groups & OUTSIDE_SOURCE_GROUPS:
        return World.PUBCHEM
    if candidate.groups:
        return World.NOWHERE
    return World.REFERENCES if candidate.library_score is not None else World.DATABASE


def held_world(world: World) -> World:
    return World.DATABASE if world == World.REFERENCES else world


# A candidate's kind (`candidate_kind`), in the order the standing row's levels are kept.
KINDS = (World.DATABASE, World.PUBCHEM, World.NOWHERE)


def candidate_kind(candidate: PooledCandidate) -> int:
    """The place in `KINDS` of what holds `candidate`: 0 the database (with or without a reference spectrum), 1 an
    outside source (PubChem's group, also when an edit made it too), 2 a generator alone (an edit product or a
    written structure no source holds). `pool-v1` ranks a candidate within the same three (`rrw:`)."""
    return KINDS.index(held_world(candidate_world(candidate)))


class TermsOrder(FrozenModel):

    order: PoolOrder
    library_confidence: float
    tower_weight: float
    decoder_share: DecoderShareConfig | None
    pool_groups: tuple[PoolGroupConfig, ...]
    fragment_share: FragmentShareConfig | None
    # Terms after the profile's own, each read from a candidate's columns the profile has no weight for
    # (`extra_term_value`): their hand-set weight is 0.
    extra_terms: tuple[str, ...] = ()

    # `round-trip` alike (a reading of kept pools puts the encoder's score there first,
    # `towers_term_read_molecules`); `none` drops the term. Left out of the fingerprint when `towers`, so that every
    # stored selector's fingerprint holds.
    towers_term: TowersTerm = TowersTerm.TOWERS

    @classmethod
    def of(
        cls,
        order: PoolOrder,
        orderer_settings: Mapping[str, Any],
        extra_terms: tuple[str, ...] = (),
        towers_term: TowersTerm = TowersTerm.TOWERS,
    ) -> Self:
        """The order of a profile (`profile.order`, `profile.orderer_settings`), with `extra_terms` after its own and
        the term `towers` as `towers_term` says. Raises ValueError for an order or a term `terms-v1` does not take
        apart."""
        unknown = [term for term in extra_terms if term not in KNOWN_EXTRA_TERMS]
        if unknown:
            raise ValueError(f"no extra term {', '.join(unknown)}: one of {', '.join(KNOWN_EXTRA_TERMS)}")
        if order not in TERMS_ORDERS:
            raise ValueError(f"the order {order.value} is not one terms-v1 takes apart: {sorted(TERMS_ORDERS)}")
        for setting in ("catalog_fingerprint_weight", "documentation_weight", "likeness_weight"):
            if orderer_settings.get(setting):
                raise ValueError(f"the profile's order has {setting}, a term terms-v1 does not take apart")
        mass_error_term = orderer_settings.get("mass_error_term")
        if mass_error_term is not None and mass_error_term.weight:
            raise ValueError("the profile's order has the mass error term, which terms-v1 does not take apart")
        judged = {
            "analog": True,
            "towers": order == PoolOrder.CONFIDENT_LIBRARY_THEN_ANALOG_AND_TOWERS and towers_term != TowersTerm.NONE,
            "fragments": orderer_settings.get("fragment_share") is not None,
        }
        unjudged = [
            term
            for term in extra_terms
            if term in (*STANDING_TERMS, *OUTSIDE_TERMS) and not judged[term.split("-", 1)[1]]
        ]
        if unjudged:
            raise ValueError(f"the profile's order has no term for {', '.join(unjudged)} to stand on")
        return cls(
            order=order,
            library_confidence=orderer_settings["library_confidence"],
            # The term dropped: the order adds no towers' score.
            tower_weight=0.0 if towers_term == TowersTerm.NONE else orderer_settings["tower_weight"],
            decoder_share=orderer_settings.get("decoder_share"),
            pool_groups=tuple(orderer_settings.get("pool_groups", ())),
            fragment_share=orderer_settings.get("fragment_share"),
            extra_terms=tuple(extra_terms),
            towers_term=towers_term,
        )

    @property
    def reads_towers(self) -> bool:
        """Whether the order has the term `towers`: the order adds the towers' score and the term is not dropped."""
        return self.order == PoolOrder.CONFIDENT_LIBRARY_THEN_ANALOG_AND_TOWERS and self.towers_term != TowersTerm.NONE

    @property
    def penalized_groups(self) -> tuple[PoolGroupName, ...]:
        return tuple(group.name for group in self.pool_groups if group.penalty)

    @property
    def feature_names(self) -> tuple[str, ...]:
        """The learned numbers, in their order: the analog evidence's weight first (the scale of the others)."""
        names = [ANALOG_TERM]
        if self.reads_towers:
            names.append(TOWERS_TERM)
        if self.decoder_share is not None:
            names.append(DECODER_TERM)
        if self.fragment_share is not None:
            names.append(FRAGMENTS_TERM)
        names += self.extra_terms
        return (*names, *(f"{PENALTY_PREFIX}{group.value}" for group in self.penalized_groups))

    @property
    def hand_set(self) -> tuple[float, ...]:
        """The profile's own numbers, in `feature_names`' order."""
        numbers = {
            ANALOG_TERM: 1.0,
            TOWERS_TERM: self.tower_weight,
            DECODER_TERM: self.decoder_share.weight if self.decoder_share else 0.0,
            FRAGMENTS_TERM: self.fragment_share.weight if self.fragment_share else 0.0,
        }
        numbers |= dict.fromkeys(self.extra_terms, 0.0)
        numbers |= {f"{PENALTY_PREFIX}{group.name.value}": group.penalty for group in self.pool_groups}
        return tuple(numbers[name] for name in self.feature_names)

    @property
    def fingerprint(self) -> str:
        """Ten characters that name the order's settings with the learned numbers left out. An order without extra
        terms is named as before they existed, so a stored selector's fingerprint still matches."""
        settings = self.with_numbers(dict.fromkeys(self.feature_names, 0.0)).model_dump(mode="json")
        if not self.extra_terms:
            settings.pop("extra_terms")
        if self.towers_term == TowersTerm.TOWERS:
            settings.pop("towers_term")
        return content_fingerprint(settings)

    def with_numbers(self, numbers: Mapping[str, float]) -> Self:
        """This order with `numbers` (by feature name) in place of its own, each in units of the analog evidence's
        weight; a number not named stays."""
        update: dict[str, Any] = {}
        if TOWERS_TERM in numbers:
            update["tower_weight"] = numbers[TOWERS_TERM]
        if DECODER_TERM in numbers and self.decoder_share is not None:
            update["decoder_share"] = self.decoder_share.model_copy(update={"weight": numbers[DECODER_TERM]})
        if FRAGMENTS_TERM in numbers and self.fragment_share is not None:
            update["fragment_share"] = self.fragment_share.model_copy(update={"weight": numbers[FRAGMENTS_TERM]})
        update["pool_groups"] = tuple(
            group.model_copy(update={"penalty": numbers.get(f"{PENALTY_PREFIX}{group.name.value}", group.penalty)})
            for group in self.pool_groups
        )
        return self.model_copy(update=update)

    def without_plain_unpenalized_groups(self) -> Self:
        return self.model_copy(
            update={
                "pool_groups": tuple(
                    group
                    for group in self.pool_groups
                    if group.penalty or group.judged_apart or group.kept is not None or group.defers_to_earlier
                )
            }
        )

    def orderer_settings(self) -> dict[str, Any]:
        """What `pool_orderer` takes beside the order, as a profile's `orderer_settings` gives it."""
        return {
            "library_confidence": self.library_confidence,
            "tower_weight": self.tower_weight,
            "decoder_share": self.decoder_share,
            "pool_groups": self.pool_groups,
            "fragment_share": self.fragment_share,
        }


class ConstantTerms(FrozenModel):
    """A pool's `terms-v1`: one row a candidate."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # [candidates, terms]: the analog evidence, the towers' score, the decoder's share, the fragment judge's term,
    # each as the profile's order adds it at a weight of 1.
    terms: np.ndarray
    # [candidates, penalized groups]: the candidate is in the group.
    groups: np.ndarray
    # The candidate is in a group without a penalty too, and so pays none.
    unpenalized: np.ndarray

    @model_validator(mode="after")
    def _one_row_a_candidate(self) -> Self:
        if not len(self.terms) == len(self.groups) == len(self.unpenalized):
            raise ValueError("constant terms hold one row a candidate")
        return self

    def scores(self, numbers: Sequence[float]) -> np.ndarray:
        """Today's sum with `numbers` (`TermsOrder.feature_names`' order): each term times its weight, less the
        smallest penalty of the candidate's groups."""
        width = self.terms.shape[1]
        weights = np.asarray(numbers[:width], dtype=np.float64)
        penalties = np.asarray(numbers[width:], dtype=np.float64)
        return self.terms @ weights - paid_penalties(self.groups, self.unpenalized, penalties)

    def standardized(self, over_best: int | None = None, numbers: Sequence[float] = ()) -> Self:
        if not len(self.terms):
            return self
        basis = self.terms
        if over_best is not None and len(self.terms) > over_best:
            basis = self.terms[np.argsort(-self.scores(numbers), kind="stable")[:over_best]]
        spread = basis.std(axis=0)
        centred = self.terms - basis.mean(axis=0)
        return self.model_copy(
            update={"terms": np.where(spread > CONSTANT_SPREAD, centred / np.where(spread > 0, spread, 1.0), 0.0)}
        )


def standardized_terms(terms: ConstantTerms, feature_set: str, terms_order: TermsOrder) -> ConstantTerms:
    """`terms` as a selector of `feature_set` reads them: standardized for a feature set of
    `STANDARDIZED_FEATURE_SETS`, as they are for any other."""
    if feature_set not in STANDARDIZED_FEATURE_SETS:
        return terms
    return terms.standardized(STANDARDIZED_FEATURE_SETS[feature_set], terms_order.hand_set)


def paid_penalties(groups: np.ndarray, unpenalized: np.ndarray, penalties: np.ndarray) -> np.ndarray:
    """Each candidate's penalty: the smallest of its penalized groups', 0 when it is in none or in a group without
    one too (`GroupPenaltyOrderer`)."""
    if groups.shape[1] == 0:
        return np.zeros(len(groups))
    smallest = np.where(groups, penalties[None, :], np.inf).min(axis=1)
    return np.where(groups.any(axis=1) & ~unpenalized, smallest, 0.0)


def judge_columns(pool: Sequence[PooledCandidate], terms_order: TermsOrder) -> dict[str, np.ndarray]:
    """The terms of `terms-v1` that `terms_order` has, by name, each as the profile's order adds it at a weight of 1:
    the analog evidence, the term `towers`, the decoder's share, the fragment judge's term."""
    columns = {ANALOG_TERM: np.array([candidate.analog_score or 0.0 for candidate in pool], dtype=np.float64)}
    if terms_order.reads_towers:
        columns[TOWERS_TERM] = np.array([candidate.tower_score or 0.0 for candidate in pool], dtype=np.float64)
    if terms_order.decoder_share is not None:
        apart = [group.name for group in terms_order.pool_groups if group.judged_apart]
        columns[DECODER_TERM] = DecoderShareOrderer(_ZeroOrderer(), terms_order.decoder_share, apart).shares(pool)
    if terms_order.fragment_share is not None:
        unit = terms_order.fragment_share.model_copy(update={"weight": 1.0})
        columns[FRAGMENTS_TERM] = np.asarray(FragmentShareOrderer(_ZeroOrderer(), unit).scores(pool), dtype=np.float64)
    return columns


class PoolLevels(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # [judges, kinds]: the largest value, and the largest among the others (the same value when two share the best).
    # Minus infinity for a kind without a candidate, and `second` for a kind of one.
    best: np.ndarray
    second: np.ndarray
    # [judges, kinds]: the first candidate of the pool that holds the best; -1 for a kind without a candidate.
    leaders: np.ndarray
    # [kinds]: how many candidates of the pool are of the kind.
    sizes: np.ndarray


def pool_levels(judges: Mapping[str, np.ndarray], kinds: np.ndarray, present: np.ndarray | None = None) -> PoolLevels:
    """The levels of one pool: `judges` holds each judge's value of every candidate (`judge_columns`), `kinds` each     candidate's kind."""
    shape = (len(STANDING_JUDGES), len(KINDS))
    best, second = np.full(shape, -np.inf), np.full(shape, -np.inf)
    leaders = np.full(shape, -1, dtype=np.int64)
    counted = np.ones(len(kinds), dtype=bool) if present is None else np.asarray(present, dtype=bool)
    sizes = np.array([int(((kinds == kind) & counted).sum()) for kind in range(len(KINDS))], dtype=np.int64)
    for row, judge in enumerate(STANDING_JUDGES):
        if judge not in judges:
            continue
        for kind in range(len(KINDS)):
            members = np.flatnonzero((kinds == kind) & counted)
            if not len(members):
                continue
            values = judges[judge][members]
            first = int(np.argmax(values))
            best[row, kind], leaders[row, kind] = values[first], members[first]
            if len(members) > 1:
                second[row, kind] = np.delete(values, first).max()
    return PoolLevels(best=best, second=second, leaders=leaders, sizes=sizes)


def standing_row_columns(
    judges: Mapping[str, np.ndarray],
    kinds: np.ndarray,
    terms: Sequence[str],
    against: PoolLevels | None = None,
    present: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    own = pool_levels(judges, kinds, present)
    levels = own if against is None else against
    positions = np.arange(len(kinds))
    database = KINDS.index(World.DATABASE)
    columns: dict[str, np.ndarray] = {}
    for row, judge in enumerate(STANDING_JUDGES):
        standing, outside = f"standing-{judge}", f"outside-{judge}"
        if standing not in terms and outside not in terms:
            continue
        values, unit = judges[judge], STANDING_UNITS[judge]
        if standing in terms:
            if against is None:
                # Its own pool: the leader is measured against the second, a kind of one against nothing.
                leads = positions == own.leaders[row][kinds]
                reference = np.where(leads, own.second[row][kinds], own.best[row][kinds])
            else:
                reference = against.best[row][kinds]
            # A kind of one (or, against another pool, a kind that pool lacks) is measured against nothing: 0.
            columns[standing] = unit * (values - np.where(np.isfinite(reference), reference, values))
        if outside in terms:
            floor = levels.best[row, database] if levels.sizes[database] else 0.0
            columns[outside] = np.where(kinds != database, unit * (values - floor), 0.0)
    for term, world in ((SIZE_PUBCHEM_TERM, World.PUBCHEM), (SIZE_GENERATED_TERM, World.NOWHERE)):
        if term in terms:
            kind = KINDS.index(world)
            columns[term] = np.where(kinds == kind, np.log(max(int(levels.sizes[kind]), 1)), 0.0)
    return columns


def pool_kinds(pool: Sequence[PooledCandidate]) -> np.ndarray:
    """Each candidate's kind (`candidate_kind`)."""
    return np.array([candidate_kind(candidate) for candidate in pool], dtype=np.int64)


def constant_terms(
    pool: Sequence[PooledCandidate],
    terms_order: TermsOrder,
    standing_against: PoolLevels | None = None,
    standing_present: np.ndarray | None = None,
) -> ConstantTerms:
    """`pool`'s `terms-v1`, computed as the profile's own orderers compute them: for a candidate the guard does not     lead, `ConstantTerms.scores(terms_order.hand_set)` is the profile's score."""
    judges = judge_columns(pool, terms_order)
    columns = list(judges.values())
    computed = [term for term in terms_order.extra_terms if term in STANDING_ROW_TERMS]
    standing = (
        standing_row_columns(judges, pool_kinds(pool), computed, standing_against, standing_present) if computed else {}
    )
    for term in terms_order.extra_terms:
        if term in standing:
            columns.append(standing[term])
        else:
            columns.append(np.array([extra_term_value(candidate, term) or 0.0 for candidate in pool], dtype=np.float64))
    penalized = terms_order.penalized_groups
    configured_groups: frozenset[PoolGroupName] = frozenset(group.name for group in terms_order.pool_groups)
    unpenalized_groups: Collection[PoolGroupName] = {
        group.name for group in terms_order.pool_groups if not group.penalty
    }

    def _penalized_row(candidate: PooledCandidate) -> list[bool]:
        unconfigured_edit = bool(candidate.groups & EDIT_LIKE_GROUPS) and not (candidate.groups & configured_groups)
        return [
            (group in candidate.groups) or (unconfigured_edit and group == PoolGroupName.EDITS) for group in penalized
        ]

    return ConstantTerms(
        terms=np.column_stack(columns) if pool else np.zeros((0, len(columns))),
        groups=np.array([_penalized_row(candidate) for candidate in pool], dtype=bool).reshape(
            len(pool), len(penalized)
        ),
        unpenalized=np.array([bool(candidate.groups & unpenalized_groups) for candidate in pool], dtype=bool),
    )


class _ZeroOrderer(ScoreOrderer):
    """A score of 0 for every candidate: what a term is added to when it is read alone."""

    def score(self, candidate: PooledCandidate) -> float:
        return 0.0




POOL_FEATURE_SET = "pool-v1"
# The six scores of a candidate: the towers', the analog evidence, the decoder's log-probability given the peaks and
# from the formula alone, their difference (what the spectrum adds), and the fragment generator's match.
POOL_SCORES = ("tower", "analog", "decoder", "formula", "lift", "match")
# A score a candidate lacks is the pool's lowest less 1 for these, and 0 for the others.
LOG_PROBABILITY_SCORES = frozenset({"decoder", "formula", "lift"})
POOL_FORMS = ("raw", "miss", "z", "rr", "rrw")
POOL_FEATURE_NAMES = (
    "world:pubchem",
    "world:nowhere",
    "flag:edits",
    "flag:written",
    "flag:edits+pubchem",
    "flag:two groups",
    *(f"{form}:{score}" for score in POOL_SCORES for form in POOL_FORMS),
)


def _score_column(pool: Sequence[PooledCandidate], score: str) -> np.ndarray:
    """One score of every candidate, NaN where the candidate has none."""

    def value(number: float | None) -> float:
        return np.nan if number is None else float(number)

    if score == "lift":
        return _score_column(pool, "decoder") - _score_column(pool, "formula")
    field = {
        "tower": "tower_score",
        "analog": "analog_score",
        "decoder": "decoder_score",
        "formula": "decoder_formula_score",
        "match": "fragment_explanation",
    }[score]
    return np.array([value(getattr(candidate, field)) for candidate in pool], dtype=np.float64)


def reciprocal_ranks_in(values: np.ndarray) -> np.ndarray:
    """1 / each value's rank among `values`, the largest first, a tie sharing the better rank."""
    ordered = np.sort(values)
    return 1.0 / (len(values) - np.searchsorted(ordered, values, side="right") + 1.0)


def pool_features(pool: Sequence[PooledCandidate]) -> np.ndarray:
    """`pool-v1`: one row of `POOL_FEATURE_NAMES` a candidate, computed on the whole pool as     `retrieve predict` builds it."""
    count = len(pool)
    if count == 0:
        return np.zeros((0, len(POOL_FEATURE_NAMES)))
    worlds = np.array([held_world(candidate_world(candidate)) for candidate in pool])
    groups = [candidate.groups for candidate in pool]
    columns = [
        worlds == World.PUBCHEM,
        worlds == World.NOWHERE,
        [PoolGroupName.EDITS in g for g in groups],
        [PoolGroupName.WRITTEN in g for g in groups],
        [PoolGroupName.EDITS in g and PoolGroupName.PUBCHEM in g for g in groups],
        [len(g) >= 2 for g in groups],
    ]
    kinds = [worlds == world for world in (World.DATABASE, World.PUBCHEM, World.NOWHERE)]
    for score in POOL_SCORES:
        raw = _score_column(pool, score)
        missing = np.isnan(raw)
        fill = (np.nanmin(raw) - 1.0) if score in LOG_PROBABILITY_SCORES and not missing.all() else 0.0
        values = np.where(missing, fill, raw)
        spread = values.std()
        spread = spread if spread > 1e-9 else 1.0
        within_kind = np.zeros(count)
        for members in kinds:
            if members.any():
                within_kind[members] = reciprocal_ranks_in(values[members])
        columns += [values, missing, (values - values.mean()) / spread, reciprocal_ranks_in(values), within_kind]
    return np.column_stack([np.asarray(column, dtype=np.float64) for column in columns])
