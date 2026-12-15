from abc import ABC, abstractmethod

from rdkit import Chem


class BaseStructureRule(ABC):

    # What the rule requires, as the reports name it: "one fragment".
    name: str

    @abstractmethod
    def rejects(self, molecule: Chem.Mol) -> bool:
        """Whether `molecule` breaks the rule."""
