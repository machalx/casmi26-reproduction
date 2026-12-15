
from collections.abc import Iterable, Sequence

import pandas as pd

from src.common.datamodels import FrozenModel

# The catalogue's roles a network trains on, each with what it did with such a structure.
TRAINED_ROLES = {
    "training": "a true structure",
    "near": "a wrong structure",
    "database": "a wrong structure",
    "corpus": "a structure-only example",
}
# The roles read for the trainer's figures alone.
FIGURE_ROLES = ("tuning", "panel")


class ReadTrueStructure(FrozenModel):
    """A read molecule's true structure, by its two keys."""

    molecule_id: str
    inchikey14: str
    connectivity_key: str | None


class MetStructure(FrozenModel):
    """A read molecule whose true structure the catalogue holds, with every role it holds it in."""

    molecule_id: str
    inchikey14: str
    connectivity_key: str | None
    roles: tuple[str, ...]

    @property
    def trained(self) -> bool:
        """Whether the network trained on the structure (a role of `TRAINED_ROLES`)."""
        return any(role in TRAINED_ROLES for role in self.roles)


def _roles_by(catalogue: pd.DataFrame, column: str, wanted: set[str]) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    rows = catalogue[catalogue[column].isin(wanted)]
    for key, role in zip(rows[column].astype(str), rows["role"].astype(str), strict=True):
        found.setdefault(key, set()).add(role)
    return found


def met_structures(catalogue: pd.DataFrame, true_structures: Iterable[ReadTrueStructure]) -> list[MetStructure]:
    """The read molecules of `true_structures` whose true structure a row of `catalogue` (`inchikey14`,
    `connectivity_key`, `role`) holds by either key, in their order; an empty connectivity key matches nothing."""
    structures = list(true_structures)
    by_inchikey = _roles_by(catalogue, "inchikey14", {s.inchikey14 for s in structures if s.inchikey14})
    by_connectivity = _roles_by(
        catalogue, "connectivity_key", {s.connectivity_key for s in structures if s.connectivity_key}
    )
    met = []
    for structure in structures:
        roles = by_inchikey.get(structure.inchikey14, set()) | (
            by_connectivity.get(structure.connectivity_key, set()) if structure.connectivity_key else set()
        )
        if roles:
            met.append(MetStructure(**structure.model_dump(), roles=tuple(sorted(roles))))
    return met


def role_counts(met: Sequence[MetStructure]) -> dict[str, int]:
    """How many molecules each role holds, every role of `TRAINED_ROLES` and `FIGURE_ROLES` named, and `trained`:
    those met in any role the network trained on."""
    counts = {role: sum(role in structure.roles for structure in met) for role in (*TRAINED_ROLES, *FIGURE_ROLES)}
    return counts | {"trained": sum(structure.trained for structure in met)}
