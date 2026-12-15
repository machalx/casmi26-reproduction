
import torch


def drawn_without_repeat(
    candidates: torch.Tensor, count: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Up to `count` of each row's candidates (rows, places; -1 for none), in a random order: the drawn places
    (rows, `count`; 0 where none) and which are kept."""
    if candidates.shape[1] < count:
        candidates = torch.nn.functional.pad(candidates, (0, count - candidates.shape[1]), value=-1)
    order = torch.rand(candidates.shape, device=candidates.device, generator=generator).masked_fill(
        candidates < 0, -1.0
    )
    chosen = candidates.gather(1, order.topk(count, dim=1).indices)
    kept = chosen >= 0
    return chosen.clamp_min(0), kept


class WrongStructureSampler:
    """The draw of section 3 over lists on the device, one row a true structure (its place among the true
    structures)."""

    def __init__(
        self,
        near: torch.Tensor,
        same_formula: torch.Tensor,
        same_mass: torch.Tensor,
        near_count: int,
        formula_count: int,
        mass_count: int,
    ):
        """`near`, `same_formula` and `same_mass` (true structures, places): catalogue places, -1 for none."""
        self.near = near[:, :near_count]
        self.same_formula = same_formula
        self.same_mass = same_mass
        self.near_count = near_count
        self.formula_count = formula_count
        self.mass_count = mass_count

    @property
    def width(self) -> int:
        """The slots a row's draw holds: the near isomers, the formula's, and the mass's with every slot the first two
        may give up."""
        return self.near_count + self.formula_count + self.near_count + self.formula_count + self.mass_count

    def draw(self, true_places: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """The wrong structures (rows, `width`; catalogue places) of each of `true_places` and which slots are kept:
        at most `near_count + formula_count + mass_count` kept a row."""
        near = self.near[true_places]
        near_kept = near >= 0
        formula, formula_kept = drawn_without_repeat(self.same_formula[true_places], self.formula_count, generator)
        twice = ((formula[:, :, None] == near[:, None, :]) & near_kept[:, None, :]).any(dim=2)
        formula_kept = formula_kept & ~twice
        spare = self.near_count + self.formula_count
        mass_slots = spare + self.mass_count
        mass, mass_kept = drawn_without_repeat(self.same_mass[true_places], mass_slots, generator)
        missing = spare - near_kept.sum(dim=1) - formula_kept.sum(dim=1)
        need = self.mass_count + missing
        # The kept mass draws in order: the first `need` of them.
        rank = mass_kept.long().cumsum(dim=1)
        mass_kept = mass_kept & (rank <= need[:, None])
        places = torch.cat([near.clamp_min(0), formula, mass], dim=1)
        kept = torch.cat([near_kept, formula_kept, mass_kept], dim=1)
        return places, kept


def level_draw(
    candidates: torch.Tensor,
    candidate_bands: torch.Tensor,
    real_bands: torch.Tensor,
    real_kept: torch.Tensor,
    slots: int,
    generator: torch.Generator,
    bands: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = len(candidates)
    asked = torch.zeros((rows, bands), dtype=torch.long, device=candidates.device)
    asked.scatter_add_(1, real_bands.clamp(0, bands - 1).long(), real_kept.long())
    present = candidates >= 0
    # A random order within each band: the band first, then a random key; a missing candidate last.
    keys = torch.rand(candidates.shape, device=candidates.device, generator=generator)
    order_key = torch.where(present, candidate_bands.clamp(0, bands - 1).double() + keys.double(), float(bands + 1))
    order = order_key.argsort(dim=1)
    sorted_bands = candidate_bands.gather(1, order).clamp(0, bands - 1).long()
    sorted_present = present.gather(1, order)
    # Each candidate's rank within its band, in the drawn order.
    same_band = functional_one_hot(sorted_bands, bands) & sorted_present[:, :, None]
    rank = (same_band.long().cumsum(dim=1) - 1).gather(2, sorted_bands[:, :, None]).squeeze(2)
    chosen = sorted_present & (rank < asked.gather(1, sorted_bands))
    # The chosen first, in their drawn order, cut to `slots`.
    take = (chosen.long() * 2 - torch.arange(chosen.shape[1], device=chosen.device)[None, :] / chosen.shape[1]).argsort(
        dim=1, descending=True
    )[:, :slots]
    if take.shape[1] < slots:
        pad = slots - take.shape[1]
        places = torch.nn.functional.pad(candidates.gather(1, order).gather(1, take), (0, pad), value=0)
        kept = torch.nn.functional.pad(chosen.gather(1, take), (0, pad), value=False)
    else:
        places = candidates.gather(1, order).gather(1, take)
        kept = chosen.gather(1, take)
    return places.clamp_min(0), kept


def functional_one_hot(values: torch.Tensor, classes: int) -> torch.Tensor:
    """A boolean one-hot of `values` (any shape) over `classes`, on the last axis."""
    return torch.nn.functional.one_hot(values, classes).bool()


class RowSampler:
    """Part 2's rows as wrong structures (section 6, on `rte-1b-all`'s recipe), drawn on the device level with the
    real wrong structures of `WrongStructureSampler`: rows of the true structure's formula (its sibling rows when it is
    a product positive) level with its real wrong structures of the formula, and rows of its mass with another formula
    level with its real wrong structures of the mass. Every list is a true structure's (rows, places), with each
    place's band against that true structure."""

    def __init__(
        self,
        real: WrongStructureSampler,
        near_bands: torch.Tensor,
        formula_bands: torch.Tensor,
        mass_bands: torch.Tensor,
        formula_rows: torch.Tensor,
        formula_row_bands: torch.Tensor,
        mass_rows: torch.Tensor,
        mass_row_bands: torch.Tensor,
        formula_row_count: int,
        mass_row_count: int,
    ):
        self.real = real
        self.near_bands = near_bands[:, : real.near_count]
        self.formula_bands = formula_bands
        self.mass_bands = mass_bands
        self.formula_rows = formula_rows
        self.formula_row_bands = formula_row_bands
        self.mass_rows = mass_rows
        self.mass_row_bands = mass_row_bands
        self.formula_row_count = formula_row_count
        self.mass_row_count = mass_row_count

    @property
    def width(self) -> int:
        return self.real.width + self.formula_row_count + self.mass_row_count

    def draw(self, true_places: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """The real wrong structures of `WrongStructureSampler.draw`, then the rows of the formula, then the rows of
        the mass (rows, `width`), and which slots are kept."""
        real, real_kept = self.real.draw(true_places, generator)
        near_count, formula_count = self.real.near_count, self.real.formula_count
        formula_slots = near_count + formula_count
        bands = self._real_bands(real, true_places)
        formula_real_bands, formula_real_kept = bands[:, :formula_slots], real_kept[:, :formula_slots]
        mass_real_bands, mass_real_kept = bands[:, formula_slots:], real_kept[:, formula_slots:]
        formula_rows, formula_kept = level_draw(
            self.formula_rows[true_places],
            self.formula_row_bands[true_places],
            formula_real_bands,
            formula_real_kept,
            self.formula_row_count,
            generator,
        )
        mass_rows, mass_kept = level_draw(
            self.mass_rows[true_places],
            self.mass_row_bands[true_places],
            mass_real_bands,
            mass_real_kept,
            self.mass_row_count,
            generator,
        )
        return (
            torch.cat([real, formula_rows, mass_rows], dim=1),
            torch.cat([real_kept, formula_kept, mass_kept], dim=1),
        )

    def _real_bands(self, real: torch.Tensor, true_places: torch.Tensor) -> torch.Tensor:
        """The band of each real wrong structure drawn (rows, the real draw's width), read from the precomputed bands
        of the true structure's lists by the place drawn."""
        near_count, formula_count = self.real.near_count, self.real.formula_count
        near = self.near_bands[true_places]
        formula_part = real[:, near_count : near_count + formula_count]
        mass_part = real[:, near_count + formula_count :]
        formula = _band_of(formula_part, self.real.same_formula[true_places], self.formula_bands[true_places])
        mass = _band_of(mass_part, self.real.same_mass[true_places], self.mass_bands[true_places])
        return torch.cat([near, formula, mass], dim=1)


def _band_of(drawn: torch.Tensor, listed: torch.Tensor, listed_bands: torch.Tensor) -> torch.Tensor:
    """For each drawn place (rows, drawn), the band of its entry in the row's list (rows, listed); 3 (33+) when not
    found (a slot not kept)."""
    match = drawn[:, :, None] == listed[:, None, :]
    found = match.any(dim=2)
    band = (match.long() * (listed_bands[:, None, :].long() + 1)).amax(dim=2) - 1
    return torch.where(found, band, torch.full_like(band, 3))
