
from collections.abc import Collection, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from src.round_trip_encoder.datamodels import RoundTripTrainingConfig, TrainingRows
from src.round_trip_encoder.wrong_structures import WrongStructureSampler

# A wrong structure's slot in a draw (`WrongStructureSampler`): its true structure's real near isomers, real
# structures of its formula drawn at random, and structures of its mass with another formula.
NEAR, OF_FORMULA, OF_MASS = "near", "formula", "mass"


def draw_shares(structure_places: np.ndarray) -> np.ndarray:
    """Each training spectrum's share of a step's examples: one over the true structures drawn, over its own
    structure's spectra. `structure_places`: each spectrum's true structure (any integer code). The shares sum to 1.

    Example: places (0, 0, 0, 0, 1, 2) give a twelfth four times and a third twice."""
    places = np.asarray(structure_places)
    if not len(places):
        return np.zeros(0, dtype=np.float64)
    _, inverse, counts = np.unique(places, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[inverse])


def balanced_draw_shares(
    structure_places: np.ndarray,
    domains: Sequence[str] | None = None,
    domain_shares: Mapping[str, float] | None = None,
    sources: Sequence[str] | None = None,
    source_shares: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Each spectrum's share of a step's examples under a balanced draw; 0 for a spectrum of no true structure     (`structure_places` under 0), the shares summing to 1."""
    places = np.asarray(structure_places)
    drawn = places >= 0
    shares = np.zeros(len(places), dtype=np.float64)
    if domain_shares is None:
        shares[drawn] = draw_shares(places[drawn])
    else:
        labels = np.asarray(domains, dtype=object)
        unnamed = sorted({str(label) for label in set(labels[drawn].tolist())} - set(domain_shares))
        if unnamed:
            raise ValueError(f"the draw's balance names no share for the domains {unnamed}")
        for domain, share in domain_shares.items():
            members = drawn & (labels == domain)
            if not members.any():
                raise ValueError(f"no training spectrum is of the domain {domain!r}")
            shares[members] = share * draw_shares(places[members])
    shares /= shares.sum()
    if not source_shares:
        return shares
    # What the named sources leave is drawn as above; each source's own share lies on its spectra alone.
    origins = np.asarray(sources, dtype=object)
    shares *= 1.0 - sum(source_shares.values())
    for source, share in source_shares.items():
        members = drawn & (origins == source)
        if not members.any():
            raise ValueError(f"no training spectrum is of the source {source!r}")
        shares[members] += share * draw_shares(places[members])
    return shares


def mix_table(labels: pd.DataFrame, structure_places: np.ndarray, by: Sequence[str]) -> pd.DataFrame:
    """The training spectra grouped by the labels `by` (columns of `labels`, a row a spectrum): the distinct true
    structures with a spectrum in the group, the spectra, their share of the spectra and their share of a step's
    examples (`draw_shares`). A structure with spectra in two groups counts in both.

    Example: grouped by instrument, a structure measured on a timsTOF and on an Orbitrap is a structure of each."""
    rows = labels[list(by)].assign(_place=np.asarray(structure_places), _share=draw_shares(structure_places))
    grouped = rows.groupby(list(by), sort=False, dropna=False)
    table = pd.DataFrame(
        {
            "structures": grouped._place.nunique(),
            "spectra": grouped.size(),
            "spectra_share": grouped.size() / max(len(rows), 1),
            "draw_share": grouped._share.sum(),
        }
    )
    return table.sort_values("draw_share", ascending=False).reset_index()


def wrong_structure_draw(
    rows: TrainingRows, training: RoundTripTrainingConfig, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One draw of every true structure's wrong structures by the trainer's sampler (part 1's real lists): the
    catalogue places (true structures, slots), which slots are kept, and each slot's kind (`NEAR`, `OF_FORMULA`,
    `OF_MASS`). A structure short of real isomers gives their slots to the mass, as in training."""
    sampler = WrongStructureSampler(
        torch.as_tensor(rows.near_wrong),
        torch.as_tensor(rows.formula_wrong),
        torch.as_tensor(rows.mass_wrong),
        training.near_wrong,
        training.formula_wrong,
        training.mass_wrong,
    )
    generator = torch.Generator().manual_seed(seed)
    places, kept = sampler.draw(torch.arange(len(rows.true_ids)), generator)
    near_slots = sampler.near.shape[1]
    slots = np.array(
        [NEAR] * near_slots
        + [OF_FORMULA] * training.formula_wrong
        + [OF_MASS] * (places.shape[1] - near_slots - training.formula_wrong),
        dtype=object,
    )
    return places.numpy(), kept.numpy(), slots


def wrong_structure_table(
    places: np.ndarray,
    kept: np.ndarray,
    slots: np.ndarray,
    true_groups: Sequence[str],
    roles: np.ndarray,
    keys: np.ndarray,
    natural_product_keys: Collection[str],
    drawn: np.ndarray | None = None,
) -> pd.DataFrame:
    groups = np.asarray(true_groups, dtype=object)
    chosen = np.ones(len(groups), dtype=bool) if drawn is None else np.asarray(drawn, dtype=bool)
    places, kept, groups = places[chosen], kept[chosen], groups[chosen]
    row, column = np.nonzero(kept)
    wrong = places[row, column]
    natural = pd.Series(keys[wrong]).isin(natural_product_keys).to_numpy()
    table = pd.DataFrame(
        {"true_group": groups[row], "slot": slots[column], "wrong_role": roles[wrong], "wrong_natural": natural}
    )
    counts = table.groupby(list(table.columns), sort=False).size().rename("wrong_structures").reset_index()
    examples = pd.Series(groups).value_counts()
    counts["per_example"] = counts.wrong_structures / counts.true_group.map(examples).to_numpy()
    counts["share"] = counts.wrong_structures / max(int(kept.sum()), 1)
    return counts.sort_values(["true_group", "slot", "wrong_structures"], ascending=[True, True, False]).reset_index(
        drop=True
    )


def wrong_structure_keys(catalogue: pd.DataFrame, *wrong_lists: np.ndarray) -> frozenset[str]:
    """The keys of every structure a training can draw as a wrong structure: the catalogue structures any true
    structure's lists hold (`near_wrong`, `formula_wrong`, `mass_wrong`; -1 for none), by `inchikey14` and, where the
    catalogue has it, by scorer key, so that a tautomer twin of a wrong structure counts as read too.

    Example: lists holding the places 4 and 9 give the two structures' `inchikey14` and their connectivity keys."""
    places = np.unique(np.concatenate([np.asarray(found).reshape(-1) for found in wrong_lists]))
    chosen = catalogue.iloc[places[places >= 0]]
    keys = set(chosen["inchikey14"].astype(str))
    if "connectivity_key" in chosen:
        keys |= set(chosen["connectivity_key"].fillna("").astype(str))
    return frozenset(keys - {""})


def supplemented_labels(file_labels: np.ndarray, rows: np.ndarray, structures: np.ndarray) -> np.ndarray:
    rows, structures = np.asarray(rows), np.asarray(structures)
    own = rows < len(file_labels)
    found = np.empty(len(rows), dtype=object)
    found[own] = np.asarray(file_labels, dtype=object)[rows[own]]
    if own.all():
        return found
    label_of = dict(zip(structures[own].tolist(), found[own].tolist(), strict=True))
    label_of.pop(-1, None)
    missing = [place for place in structures[~own].tolist() if place not in label_of]
    if missing:
        raise ValueError(f"{len(missing)} supplement spectra are of a structure without a training spectrum")
    found[~own] = [label_of[place] for place in structures[~own].tolist()]
    return found
