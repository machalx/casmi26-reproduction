"""A line of progress for a long loop, printed about once a minute, so that a long command never sits silent."""

import time
from collections.abc import Callable


class ProgressLine:
    """Says how many items of a loop are done when `every_seconds` have passed since its last line."""

    def __init__(
        self,
        label: str,
        total: int | None = None,
        every_seconds: float = 60.0,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.label = label
        self.total = total
        self.every_seconds = every_seconds
        self.clock = clock
        self.started = clock()
        self.last_line = self.started

    def report(self, say: Callable[[str], None], done: int) -> bool:
        """Say `done` (of the total) through `say` when a line is due. Returns whether a line was said."""
        now = self.clock()
        if now - self.last_line < self.every_seconds:
            return False
        of_total = f" of {self.total}" if self.total is not None else ""
        say(f"{self.label}: {done}{of_total}, in {now - self.started:.0f} s")
        self.last_line = now
        return True
