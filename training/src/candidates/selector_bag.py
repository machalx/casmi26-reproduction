
from collections.abc import Sequence

import numpy as np

from src.candidates.datamodels import FittedSelector, SelectorForm, World

# What the fits of one bag must share: the recipe, the pools and the profile's order they were fitted to.
SHARED_FIELDS = (
    "form",
    "feature_set",
    "feature_names",
    "means",
    "scales",
    "guard_confidence",
    "l2",
    "pools",
    "molecules",
    "make_up",
    "fitted_on",
    "exposure",
    "order_fingerprint",
    "documentation_table",
    "true_twins_left_out",
    "towers_term",
    "separation_kind",
)
READER_HIDDEN_LAYERS = ("hidden.weight", "hidden.bias")
READER_OUTPUT_WEIGHT, READER_OUTPUT_BIAS = "out.weight", "out.bias"


def bagged_reader(readers: Sequence[dict[str, tuple[float, ...]]]) -> dict[str, tuple[float, ...]]:
    """One peak reader that gives the mean of `readers`' numbers for every token (`PeakReaderNetwork.state` of each):
    their hidden units side by side, their output weights over the number of readers, their output biases averaged.

    Example: two readers of 16 hidden units give one of 32; a token the first reads as 0.4 and the second as 0.2 it
    reads as 0.3."""
    if not readers:
        raise ValueError("a bag's reader is made of one reader or more")
    names = set(readers[0])
    if any(set(reader) != names for reader in readers):
        raise ValueError("the readers of a bag have the same layers")
    return {
        **{name: tuple(value for reader in readers for value in reader[name]) for name in READER_HIDDEN_LAYERS},
        READER_OUTPUT_WEIGHT: tuple(
            value / len(readers) for reader in readers for value in reader[READER_OUTPUT_WEIGHT]
        ),
        READER_OUTPUT_BIAS: tuple(np.mean([reader[READER_OUTPUT_BIAS] for reader in readers], axis=0).tolist()),
    }


def bagged_selector(members: Sequence[FittedSelector], code: str) -> FittedSelector:
    """The bag of `members`: one selector whose score of a candidate is the mean of the members' scores of it (but     for a candidate of two penalized groups, see the module)."""
    if not members:
        raise ValueError("a bag is made of one fitted selector or more")
    first = members[0]
    if first.form == SelectorForm.LINEAR:
        raise ValueError("a bag is of the form constants or network: the form linear standardizes by each fit's means")
    for member in members[1:]:
        differing = [name for name in SHARED_FIELDS if getattr(member, name) != getattr(first, name)]
        if differing:
            raise ValueError(f"the fits of a bag share their recipe and pools; these differ: {', '.join(differing)}")
    if any(member.bag_seeds is not None for member in members):
        raise ValueError("a bag is made of single fits, not of bags")
    seeds = [member.seed for member in members]
    if first.form == SelectorForm.NETWORK and (None in seeds or len(set(seeds)) != len(seeds)):
        raise ValueError(f"the fits of a bag of the form network have each their own seed, not {seeds}")
    with_reader = [member.reader_weights is not None for member in members]
    if any(with_reader) and not all(with_reader):
        raise ValueError("either every fit of a bag has a peak reader or none has")
    priors = np.array([[member.fitted_prior.share(world) for world in World] for member in members])
    if not np.allclose(priors, priors[0], atol=1e-9):
        raise ValueError("the fits of a bag were fitted at one world prior")
    readers = [member.reader_weights for member in members if member.reader_weights is not None]
    member_steps = {member.steps for member in members}
    return first.model_copy(
        update={
            "weights": tuple(np.mean([member.weights for member in members], axis=0).tolist()),
            "reader_weights": bagged_reader(readers) if readers else None,
            "seed": None,
            "steps": first.steps if len(member_steps) == 1 else None,
            "whole_pool_losses": None,
            "bag_seeds": tuple(seed if seed is not None else 0 for seed in seeds),
            "code": code,
        }
    )
