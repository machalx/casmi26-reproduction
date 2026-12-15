
import numpy as np
import torch


class FormulaPartners:
    """Draws same-formula partners from `formula_codes`, one code a corpus row (-1: a formula of its own)."""

    def __init__(self, formula_codes: np.ndarray):
        codes = np.asarray(formula_codes, dtype=np.int64)
        order = np.argsort(codes, kind="stable")
        groups = int(codes.max()) + 1 if len(codes) else 0
        sizes = np.bincount(codes[codes >= 0], minlength=groups)
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]) if groups else np.zeros(0, dtype=np.int64)
        # Rows of code -1 sort first: they belong to no group, so the members begin after them.
        offset = int((codes < 0).sum())
        place = np.empty(len(codes), dtype=np.int64)
        place[order] = np.arange(len(codes)) - offset
        valid = codes >= 0
        place[valid] -= starts[codes[valid]]
        place[~valid] = -1
        self.members = torch.as_tensor(order[offset:])
        self.starts = torch.as_tensor(starts)
        self.sizes = torch.as_tensor(sizes)
        self.codes = torch.as_tensor(codes)
        self.places = torch.as_tensor(place)

    def of_rows(self, rows: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
        """`count` partners of each corpus row of `rows` (CPU), never the row itself: (rows, count) corpus rows."""
        return self.of_codes(self.codes[rows], self.places[rows], count, generator)

    def of_codes(
        self, codes: torch.Tensor, places: torch.Tensor, count: int, generator: torch.Generator
    ) -> torch.Tensor:
        """`count` partners of structures of the formula codes `codes` (-1: none), each one the member at `places`
        of its group (-1: not a member, so any member may be drawn): (structures, count) corpus rows, -1 for none."""
        codes, places = codes.long(), places.long()
        if not len(self.members):
            return torch.full((len(codes), count), -1, dtype=torch.long)
        known = codes >= 0
        safe = codes.clamp_min(0)
        sizes = torch.where(known, self.sizes[safe], torch.zeros_like(codes))
        member = places >= 0
        available = sizes - member.long()
        draws = torch.rand((len(codes), count), generator=generator)
        offsets = (draws * available[:, None].clamp_min(1)).long() + member.long()[:, None]
        within = (places.clamp_min(0)[:, None] + offsets) % sizes[:, None].clamp_min(1)
        partners = self.members[(self.starts[safe][:, None] + within).clamp_max(max(len(self.members) - 1, 0))]
        return torch.where((available > 0)[:, None], partners, torch.full_like(partners, -1))
