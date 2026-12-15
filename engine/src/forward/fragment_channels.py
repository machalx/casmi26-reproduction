
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from pydantic import ConfigDict

from src.chem.adduct import CARBON, HYDROGEN, NITROGEN, OXYGEN, WATER
from src.chem.datamodels import FragmentSet
from src.chem.structure_fragments import CHARGE_CARRIER
from src.common.datamodels import FrozenModel

# The hydrogens a fragment gains (+) or loses (-) when its bonds break.
HYDROGEN_SHIFTS = np.arange(-2, 3)
# Charge carriers a fragment may take: the adduct's own, and a second slot for the adducts whose metal or water may

CARRIER_SLOTS = 2
CHANNELS_PER_FRAGMENT = len(HYDROGEN_SHIFTS) * CARRIER_SLOTS
# The elements a neutral loss is counted in, as columns of `element_counts`.
LOSS_ELEMENTS = ("C", "N", "O")


class NeutralLoss(FrozenModel):

    mass: float
    heavy: tuple[int, int, int]
    hydrogens: int


# A fragment less one of these is one more cut (a hydroxyl's bond, a carbonyl's) without a third broken bond.
NEUTRAL_LOSSES = {
    "water": NeutralLoss(mass=WATER, heavy=(0, 0, 1), hydrogens=2),
    "ammonia": NeutralLoss(mass=NITROGEN + 3 * HYDROGEN, heavy=(0, 1, 0), hydrogens=3),
    "carbon-monoxide": NeutralLoss(mass=CARBON + OXYGEN, heavy=(1, 0, 1), hydrogens=0),
    "carbon-dioxide": NeutralLoss(mass=CARBON + 2 * OXYGEN, heavy=(1, 0, 2), hydrogens=0),
    "methanol": NeutralLoss(mass=CARBON + OXYGEN + 4 * HYDROGEN, heavy=(1, 0, 1), hydrogens=4),
}


def channel_slots(losses: Sequence[str] = ()) -> int:
    return max(CARRIER_SLOTS, 1 + len(losses))


class ChannelGrid(FrozenModel):
    """Every channel of a candidate's fragments: row i is fragment i, column `shift x slots + slot`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mzs: np.ndarray
    # A channel that cannot exist: more hydrogens lost than the fragment has, more gained than the rest has, a carrier
    # the adduct does not allow, a neutral loss the fragment has not the atoms for, or an ion in the precursor region.
    valid: np.ndarray


@lru_cache(maxsize=32)
def _channel_layout(losses: tuple[str, ...]):
    """Static per-loss channel layout arrays, cached once per loss tuple."""
    slot_count = channel_slots(losses)
    shifts = np.repeat(HYDROGEN_SHIFTS, slot_count)
    slots = np.tile(np.arange(slot_count), len(HYDROGEN_SHIFTS))
    lost_mass = np.zeros(slot_count)
    lost_hydrogens = np.zeros(slot_count, dtype=np.int64)
    loss_specs = []
    for slot, name in enumerate(losses, start=1):
        loss = NEUTRAL_LOSSES[name]
        lost_mass[slot] = loss.mass
        lost_hydrogens[slot] = loss.hydrogens
        heavy = np.asarray(loss.heavy)
        loss_specs.append((slot, heavy, int(heavy.sum())))
    return (
        slot_count,
        slots,
        shifts * HYDROGEN,
        lost_mass[slots],
        lost_hydrogens[slots],
        np.maximum(-shifts, 0),
        np.maximum(shifts, 0),
        tuple(loss_specs),
    )


def channel_grid(
    fragments: FragmentSet,
    adduct: str,
    precursor_margin_below: float,
    losses: Sequence[str] = (),
    element_counts: np.ndarray | None = None,
) -> ChannelGrid | None:
    """The channels of `fragments` under `adduct`; None for an adduct without a charge carrier."""
    carrier = CHARGE_CARRIER.get(adduct)
    if carrier is None:
        return None
    if losses and element_counts is None:
        raise ValueError("neutral losses need each fragment's element counts")
    (
        slot_count,
        slots,
        shift_masses,
        lost_mass_by_slot,
        lost_hydrogens_by_slot,
        lost,
        gained,
        loss_specs,
    ) = _channel_layout(tuple(losses))
    count = fragments.fragment_count
    able = np.zeros((count, slot_count), dtype=bool)
    able[:, 0] = True
    if loss_specs:
        heavy_atoms = fragments.members.sum(axis=1)
        for slot, heavy, heavy_sum in loss_specs:
            able[:, slot] = (element_counts >= heavy[None, :]).all(axis=1) & (heavy_atoms > heavy_sum)
    mzs = fragments.masses[:, None] + shift_masses[None, :] + carrier - lost_mass_by_slot[None, :]
    rest = fragments.hydrogen_count - fragments.hydrogens[:, None]
    left = fragments.hydrogens[:, None] - lost_hydrogens_by_slot[None, :]
    valid = (left >= lost[None, :]) & (rest >= gained[None, :]) & able[:, slots]
    valid &= mzs < fragments.whole_mass + carrier - precursor_margin_below
    valid &= mzs > 0.0
    width = len(HYDROGEN_SHIFTS) * slot_count
    return ChannelGrid(mzs=mzs.reshape(count, width), valid=valid.reshape(count, width))
