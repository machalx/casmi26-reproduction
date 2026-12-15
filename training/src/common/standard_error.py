
import math
from collections.abc import Sequence

import numpy as np

from src.common.datamodels import FrozenModel


def clustered_standard_error(values: np.ndarray | Sequence[float], clusters: np.ndarray | None = None) -> float | None:
    """The standard error of the mean of `values`, the values of one cluster (a structure) counted as one draw.
    `clusters` gives each value's cluster; None: every value is its own. None with fewer than two clusters."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return None
    if clusters is None:
        sums, groups = values - values.mean(), len(values)
    else:
        _, codes = np.unique(np.asarray(clusters), return_inverse=True)
        sums = np.bincount(codes.reshape(-1), weights=values - values.mean())
        groups = len(sums)
    if groups < 2:
        return None
    return math.sqrt(groups / (groups - 1) * float((sums**2).sum())) / len(values)


class KeptStep(FrozenModel):
    """The step whose weights a training kept, beside the best of the others: how far ahead it was, and whether that
    lead is inside one standard error of itself (then the kept step is a toss-up between the two)."""

    step: int
    figure: float
    figure_standard_error: float | None = None
    runner_up_step: int | None = None
    lead: float | None = None
    lead_standard_error: float | None = None
    # A training told which step to keep (`--keep-step`) did not choose by the figure.
    fixed: bool = False

    @property
    def inside_one_standard_error(self) -> bool | None:
        """Whether the lead over the runner-up is no more than one standard error of the lead; None when unknown."""
        if self.lead is None or self.lead_standard_error is None:
            return None
        return self.lead <= self.lead_standard_error

    def text(self, figure_name: str) -> str:
        """One line for a log. Example: "step 3000 kept by the tuning reciprocal rank 0.6017 ± 0.0098; its lead over
        step 2000 is 0.0027 ± 0.0031: inside one standard error, the kept step is a toss-up between the two"."""
        shown = f"step {self.step} kept" + (" (--keep-step)" if self.fixed else f" by the {figure_name}")
        shown += f" {self.figure:.4f}" + _plus_minus(self.figure_standard_error)
        if self.runner_up_step is None or self.lead is None:
            return shown
        shown += f"; its lead over step {self.runner_up_step} is {self.lead:.4f}" + _plus_minus(
            self.lead_standard_error
        )
        inside = self.inside_one_standard_error
        if inside is None:
            return shown
        return shown + (
            ": inside one standard error, the kept step is a toss-up between the two"
            if inside
            else ": outside one standard error"
        )


def _plus_minus(standard_error: float | None) -> str:
    return "" if standard_error is None else f" ± {standard_error:.4f}"


def kept_step(
    steps: Sequence[int],
    figures: Sequence[float],
    standard_errors: Sequence[float | None],
    lead_standard_error_over: dict[int, float | None] | None = None,
    kept: int | None = None,
    fixed: bool = False,
) -> KeptStep | None:
    """The kept step among the measured `steps` with their `figures` (higher is better) and each figure's standard
    error: the first with the best figure, as the trainers keep it, or `kept` when the caller names it. The runner-up
    is the best of the other steps. `lead_standard_error_over[step]` is the standard error of the kept step's lead
    over that step, read on the same questions; without it the lead's standard error is unknown. None without a
    measured step."""
    if not steps:
        return None
    order = list(range(len(steps)))
    best = max(order, key=lambda place: (figures[place], -place)) if kept is None else list(steps).index(kept)
    others = [place for place in order if place != best]
    if not others:
        return KeptStep(
            step=steps[best], figure=figures[best], figure_standard_error=standard_errors[best], fixed=fixed
        )
    second = max(others, key=lambda place: (figures[place], -place))
    return KeptStep(
        step=steps[best],
        figure=figures[best],
        figure_standard_error=standard_errors[best],
        runner_up_step=steps[second],
        lead=figures[best] - figures[second],
        lead_standard_error=(lead_standard_error_over or {}).get(steps[second]),
        fixed=fixed,
    )
