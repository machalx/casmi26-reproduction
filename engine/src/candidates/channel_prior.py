
from collections.abc import Collection, Sequence

from src.candidates.datamodels import ChannelPriorConfig, MassEvidence
from src.candidates.repository.documented_structure_repository import DocumentedStructureRepository


class ChannelPriorReader:
    """Reads the channel prior of a molecule's structures: the table's structures within `tolerance_ppm` of the
    molecule's neutral mass, the window PubChem's generator drew its candidates from. A structure the table lacks
    has 0, and so has a structure the run treats as in no database (a class 3 split's true structure): a structure
    new to science has no record."""

    def __init__(
        self,
        documented_structure_repository: DocumentedStructureRepository,
        table: str,
        weights: ChannelPriorConfig,
        tolerance_ppm: float,
        absent_structure_keys: Collection[str] = (),
    ):
        self.documented_structure_repository = documented_structure_repository
        self.table = table
        self.weights = weights
        self.tolerance_ppm = tolerance_ppm
        self.absent_structure_keys = frozenset(absent_structure_keys)

    def in_run(self, absent_structure_keys: Collection[str]) -> "ChannelPriorReader":
        """The reader of one run, whose `absent_structure_keys` have no record."""
        return ChannelPriorReader(
            self.documented_structure_repository, self.table, self.weights, self.tolerance_ppm, absent_structure_keys
        )

    def priors(self, evidence: MassEvidence, structure_keys: Sequence[str]) -> list[float]:
        """The channel prior of each of `structure_keys`, structures of the molecule of `evidence`'s mass. Raises
        ValueError for a table built without the channel's terms."""
        if not structure_keys:
            return []
        mass = evidence.neutral_mass
        margin = mass * self.tolerance_ppm * 1e-6
        window = self.documented_structure_repository.load_mass_window(self.table, mass - margin, mass + margin)
        return [
            0.0 if key in self.absent_structure_keys else window.channel_prior(key, self.weights)
            for key in structure_keys
        ]
