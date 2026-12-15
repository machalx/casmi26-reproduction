
from typing import Self

from src.public_stack.datamodels import SessionBudget
from src.public_stack.session_clock import BaseSessionClock


class LayerDeadline:

    def __init__(self, clock: BaseSessionClock, started: float, seconds: float):
        self._clock = clock
        self.started = started
        self.seconds = seconds

    @classmethod
    def starting(cls, clock: BaseSessionClock, clocks: SessionBudget) -> Self:
        """The deadline of a layer that starts now: one reading of the clock gives its start and its seconds."""
        started = clock.seconds()
        return cls(clock, started, clocks.seconds_allowed(started))

    def share(self, share: float) -> Self:
        """The deadline of a part of the layer that may spend `share` of its seconds, counted from the same start."""
        return type(self)(self._clock, self.started, share * self.seconds)

    def left(self) -> float:
        """Seconds until the budget is spent; negative past it."""
        return self.started + self.seconds - self._clock.seconds()

    def check(self, doing: str, inclusive: bool = False) -> None:
        """Raises when the budget is spent: past it, or at it too with `inclusive` (one of their layers compares
        with "at or past"). `doing` names the work for the report: "the adduct-pattern prior's fit"."""
        now, limit = self._clock.seconds(), self.started + self.seconds
        if now > limit or (inclusive and now == limit):
            raise TimeoutError(f"{doing} ran past its {self.seconds:.0f} s")
