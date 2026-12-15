
import time
from abc import ABC, abstractmethod


class BaseSessionClock(ABC):

    @abstractmethod
    def seconds(self) -> float:
        pass


class WallSessionClock(BaseSessionClock):

    def __init__(self, age: float = 0.0) -> None:
        if age < 0:
            raise ValueError(f"a session's age is not negative: {age}")
        self._started = time.monotonic() - age

    def seconds(self) -> float:
        return time.monotonic() - self._started


class SteppedSessionClock(BaseSessionClock):
    """A clock that reads what it is told: each reading is the next of `readings`, the last one for ever after.

    Example: `SteppedSessionClock([0.0, 6000.0])` reads 0 when a layer starts and 6,000 at its next look."""

    def __init__(self, readings: list[float]) -> None:
        if not readings:
            raise ValueError("a stepped clock needs a reading")
        self._readings = list(readings)
        self._next = 0

    def seconds(self) -> float:
        reading = self._readings[min(self._next, len(self._readings) - 1)]
        self._next += 1
        return reading
