
from collections.abc import Collection

from src.candidates.datamodels import PlaceScorer
from src.pipeline.datamodels import PipelineProfile, RoundTripBlock, ScorerPlacesBlock
ROUND_TRIP_NETWORK = "rte-1b-all"


def with_encoder_places(
    profile: PipelineProfile,
    places: Collection[str],
    network: str = ROUND_TRIP_NETWORK,
    fragments: str | None = None,
    name: str | None = None,
    description: str | None = None,
) -> PipelineProfile:
    """`profile` with the places `places` (fields of `ScorerPlacesBlock`) given to the round-trip encoder `network`,
    the others left as `profile` has them, and the block `round_trip` reading PubChem's stored fragments `fragments`
    (None: cut from each SMILES). A profile that leaves no place to the towers loses its block `towers`.

    Example: `with_encoder_places(twin, ["formula_vote"])` votes for the writer's formulas with the encoder, and keeps
    the towers everywhere else."""
    current = profile.scorer_places or ScorerPlacesBlock()
    unknown = set(places) - set(current.places)
    if unknown:
        raise ValueError(f"no place {', '.join(sorted(unknown))}: the places are {', '.join(current.places)}")
    scorer_places = current.model_copy(update=dict.fromkeys(places, PlaceScorer.ROUND_TRIP))
    round_trip = profile.round_trip or RoundTripBlock(network=network, fragments=fragments)
    if round_trip.network != network:
        raise ValueError(f"the profile's block round_trip reads {round_trip.network}, not {network}")
    towers = None if not scorer_places.given_to(PlaceScorer.TOWERS) else profile.towers
    return profile.derived(
        name=name or profile.name,
        description=description or profile.description,
        round_trip=round_trip,
        scorer_places=scorer_places,
        towers=towers,
    )
