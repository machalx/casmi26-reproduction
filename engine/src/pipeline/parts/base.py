
from abc import ABC, abstractmethod
from collections.abc import Sequence

from src.pipeline.parts.datamodels import PartPlan


class BasePartLauncher(ABC):
    """Runs the parts of one round at once, each a `retrieve predict` of its own molecules, and waits for all."""

    @abstractmethod
    def run(self, plans: Sequence[PartPlan]) -> list[int]:
        """Run every part of `plans` at once; their exit codes, in their order, once the last has ended."""
