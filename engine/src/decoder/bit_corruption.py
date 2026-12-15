
from enum import IntEnum

import torch

# A bit number above every real one: what padding sorts as.
_ABOVE_EVERY_BIT = 1 << 30


class BitCorruption(IntEnum):
    """The kinds of corruption, by their code in a step's tensor of kinds."""

    RANDOM = 0
    FORMULA = 1
    FAMILY = 2


def corrupted_bits(
    true_bits: torch.Tensor,
    partner_bits: torch.Tensor,
    kinds: torch.Tensor,
    found: torch.Tensor,
    kept: torch.Tensor,
    generator: torch.Generator,
    fingerprint_bits: int = 4096,
    places: int = 128,
) -> torch.Tensor:
    """The bits shown for each row: `true_bits` (rows, width), corrupted by `kinds[i]` at the found share
    `found[i]` (`random`, `formula`) or the kept share `kept[i]` (`family`). `partner_bits` (rows, partners, width)
    are the bits of structures of the same formula, a row of -1 for none; `family` reads the first. Random draws come
    from `generator`, on the tensors' device: the same seed gives the same bits. Returns (rows, `places`) bit numbers
    in ascending order, -1 after the last."""
    rows, width = true_bits.shape
    device = true_bits.device
    true_bits = true_bits.long()
    partner_bits = partner_bits.long()
    is_true = true_bits >= 0
    has_partner = (partner_bits[:, 0] >= 0).any(dim=1)
    kinds = torch.where((kinds != BitCorruption.RANDOM) & ~has_partner, BitCorruption.RANDOM, kinds)

    chances = torch.rand((rows, width), device=device, generator=generator)
    # `family`: what both structures have, and a share q of what only the true one has.
    partner = partner_bits[:, 0]
    shared = is_true & (true_bits[:, :, None] == partner[:, None, :]).any(dim=2)
    family_kept = is_true & (shared | (chances < kept[:, None]))
    # `random` and `formula`: each true bit kept with a chance r, then wrong bits until the precision is r.
    found_kept = is_true & (chances < found[:, None])
    found_count = found_kept.sum(dim=1).float()
    shares = found.clamp_min(1e-6)
    wrong_count = torch.round(found_count * (1 - shares) / shares).long()
    is_family = kinds == BitCorruption.FAMILY
    wrong_count = torch.where(is_family, torch.zeros_like(wrong_count), wrong_count)

    # The wrong bits' candidates: the partners' bits (for `formula`) before random bits, each in a random order.
    flat_partners = partner_bits.reshape(rows, -1)
    random_candidates = torch.randint(fingerprint_bits, (rows, 2 * places), device=device, generator=generator)
    candidates = torch.cat([flat_partners, random_candidates], dim=1)
    priorities = torch.cat(
        [
            torch.rand(flat_partners.shape, device=device, generator=generator),
            1.0 + torch.rand(random_candidates.shape, device=device, generator=generator),
        ],
        dim=1,
    )
    usable = candidates >= 0
    usable[:, : flat_partners.shape[1]] &= (kinds == BitCorruption.FORMULA)[:, None]
    usable &= ~(candidates[:, :, None] == true_bits[:, None, :]).any(dim=2)
    priorities = torch.where(usable, priorities, torch.full_like(priorities, float("inf")))
    order = priorities.argsort(dim=1)
    candidates, usable = candidates.gather(1, order), usable.gather(1, order)
    # A bit offered twice counts once: its first offer, in the order of the priorities.
    values = torch.where(usable, candidates, torch.full_like(candidates, _ABOVE_EVERY_BIT))
    by_value, positions = values.sort(dim=1, stable=True)
    repeated = torch.zeros_like(usable)
    repeated.scatter_(1, positions[:, 1:], (by_value[:, 1:] == by_value[:, :-1]) & (by_value[:, 1:] < _ABOVE_EVERY_BIT))
    usable &= ~repeated
    taken = usable & (usable.cumsum(dim=1) <= wrong_count[:, None])
    wrong = torch.where(taken, candidates, torch.full_like(candidates, -1))

    kept_true = torch.where(is_family[:, None], family_kept, found_kept)
    shown = torch.cat([torch.where(kept_true, true_bits, torch.full_like(true_bits, -1)), wrong], dim=1)
    return _ascending(shown, places)


def cut_bits(bits: torch.Tensor, cut: torch.Tensor) -> torch.Tensor:
    """Of each row of `bits` (ascending, -1 after the last), the first `cut[i]` places kept, the rest -1: a
    stream of 64 tokens of the bits in a fixed order when all are equally probable."""
    positions = torch.arange(bits.shape[1], device=bits.device)
    return torch.where(positions[None, :] < cut[:, None], bits, torch.full_like(bits, -1))


def top_bits(probabilities: torch.Tensor, count: torch.Tensor, places: int = 128) -> torch.Tensor:
    """The `count[i]` likeliest bits of each row of `probabilities` (rows, bits), the lower bit number first among
    equal probabilities; as `corrupted_bits` returns them: ascending, -1 after the last, `places` wide."""
    bits = probabilities.shape[1]
    numbers = torch.arange(bits, device=probabilities.device)
    # A stable sort of the probabilities, highest first, keeps equal ones in the order of their bit numbers.
    order = probabilities.argsort(dim=1, descending=True, stable=True)
    chosen = torch.where(
        numbers[None, : min(places, bits)] < count[:, None].clamp_max(places),
        order[:, : min(places, bits)],
        torch.full_like(order[:, : min(places, bits)], -1),
    )
    return _ascending(chosen, places)


def likeliest_bits(probabilities: torch.Tensor, places: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    order = probabilities.argsort(dim=1, descending=True, stable=True)[:, : min(places, probabilities.shape[1])]
    return order, probabilities.gather(1, order)


def _ascending(bits: torch.Tensor, places: int) -> torch.Tensor:
    """Each row's bits in ascending order, -1 after the last, `places` wide (the highest bit numbers dropped when a
    row has more)."""
    values = torch.where(bits >= 0, bits, torch.full_like(bits, _ABOVE_EVERY_BIT)).sort(dim=1).values
    if values.shape[1] < places:
        values = torch.cat(
            [values, torch.full((len(values), places - values.shape[1]), _ABOVE_EVERY_BIT, device=values.device)],
            dim=1,
        )
    values = values[:, :places]
    return torch.where(values < _ABOVE_EVERY_BIT, values, torch.full_like(values, -1))
