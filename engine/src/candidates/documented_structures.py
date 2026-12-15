
from collections.abc import Collection, Mapping, Sequence

import numpy as np
import pandas as pd

from src.candidates.datamodels import ChannelPriorConfig
from src.candidates.structure_index import StructureIndex
from src.candidates.structure_table import EXACT_MASS
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY

ARTICLES = "articles"
PATENTS = "patents"
SUBSTANCES = "substances"
DOCUMENTATION = "documentation"

# compounds (`CID-Synonym-filtered.gz`), summed over them as the substance records are.
SYNONYMS = "synonyms"
# Whether a depositor of `ChannelPriorSources` (MassBank Europe, MoNA) deposited one of its compounds (`SID-Map.gz`).
LIBRARY_DEPOSITED = "library_deposited"
# The distinct references LOTUS reports the structure in (its frozen export's metadata), over its first block.
LOTUS_REFERENCES = "lotus_references"
CHANNEL_COUNTS = (SUBSTANCES, ARTICLES, SYNONYMS, LOTUS_REFERENCES)


def natural_column(table: str) -> str:
    """The flag column of a natural-product table. Example: `lotus-2026` is `in_lotus_2026`."""
    return "in_" + table.replace("-", "_")


def channel_terms_columns(natural_tables: Sequence[str]) -> tuple[str, ...]:
    """The columns of the channel's terms in a table built with the flags of `natural_tables`."""
    return (*CHANNEL_COUNTS, LIBRARY_DEPOSITED, *(natural_column(table) for table in natural_tables))


def channel_priors(terms: Mapping[str, np.ndarray], config: ChannelPriorConfig) -> np.ndarray:
    """The channel prior of each structure whose terms are given (columns of `channel_terms_columns`, one value a     structure): `config`'s weights on its six terms."""
    missing = [table for table in config.natural_tables if natural_column(table) not in terms]
    if missing:
        raise ValueError(f"the table has no flag of the natural-product tables {missing}")
    natural = np.zeros(len(terms[SUBSTANCES]), dtype=bool)
    for table in config.natural_tables:
        natural |= np.asarray(terms[natural_column(table)], dtype=bool)
    return (
        config.substances * np.log1p(np.asarray(terms[SUBSTANCES], dtype=np.float64))
        + config.articles * np.log1p(np.asarray(terms[ARTICLES], dtype=np.float64))
        + config.library * np.asarray(terms[LIBRARY_DEPOSITED], dtype=np.float64)
        + config.natural * natural
        + config.lotus * np.log1p(np.asarray(terms[LOTUS_REFERENCES], dtype=np.float64))
        + config.synonyms * np.log1p(np.asarray(terms[SYNONYMS], dtype=np.float64))
    )


def documentation_prior(articles: np.ndarray, patents: np.ndarray) -> np.ndarray:
    """`ln(1 + articles) + ln(1 + patents)`: the logarithm keeps one famous compound from outweighing everything.

    Example: 1 patent and no article give 0.69; 50 articles and 200 patents give 3.93 + 5.30 = 9.24.
    """
    return np.log1p(np.asarray(articles, dtype=np.float64)) + np.log1p(np.asarray(patents, dtype=np.float64))


def documented_structure_table(
    keys: Sequence[str],
    smiles: Sequence[str],
    masses: Sequence[float] | np.ndarray,
    articles: Sequence[int] | np.ndarray,
    patents: Sequence[int] | np.ndarray,
) -> pd.DataFrame:
    """One row for each structure key among the rows given: its counts, its documentation, and the SMILES and mass     of its most documented row."""
    rows = pd.DataFrame(
        {
            STRUCTURE_KEY: np.asarray(keys, dtype=object),
            SMILES: np.asarray(smiles, dtype=object),
            EXACT_MASS: np.asarray(masses, dtype=np.float64),
            ARTICLES: np.asarray(articles, dtype=np.int64),
            PATENTS: np.asarray(patents, dtype=np.int64),
        }
    )
    rows = rows[rows[STRUCTURE_KEY] != ""]
    rows = rows.assign(**{DOCUMENTATION: documentation_prior(rows[ARTICLES].to_numpy(), rows[PATENTS].to_numpy())})
    # The most documented row of a key first: its SMILES and mass are the key's.
    rows = rows.sort_values(DOCUMENTATION, ascending=False, kind="stable")
    grouped = rows.groupby(STRUCTURE_KEY, sort=False)
    table = grouped[[SMILES, EXACT_MASS]].first()
    table[ARTICLES] = grouped[ARTICLES].max()
    table[PATENTS] = grouped[PATENTS].max()
    table[DOCUMENTATION] = documentation_prior(table[ARTICLES].to_numpy(), table[PATENTS].to_numpy())
    return table.reset_index().sort_values(EXACT_MASS, kind="stable").reset_index(drop=True)


class DocumentedStructures:
    """The documented structures, found by mass and by key, each with its documentation, and with the channel's
    terms when its table has them (`pubchem-channel`)."""

    def __init__(
        self,
        keys: Sequence[str],
        smiles: Sequence[str],
        masses: Sequence[float] | np.ndarray,
        documentation: Sequence[float] | np.ndarray,
        channel_terms: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    ):
        """`channel_terms` (columns of `channel_terms_columns`, each a value of the structures in the order of
        `keys`) are the channel prior's terms; None for a table built without them."""
        if len(documentation) != len(keys):
            raise ValueError(f"{len(keys)} keys and {len(documentation)} documentation values")
        # The index sorts by mass; the documentation follows the same order.
        order = np.argsort(np.asarray(masses, dtype=np.float64), kind="stable")
        self.structure_index = StructureIndex(
            np.asarray(keys, dtype=object)[order],
            np.asarray(smiles, dtype=object)[order],
            np.asarray(masses, dtype=np.float64)[order],
        )
        self.documentation = np.asarray(documentation, dtype=np.float64)[order]
        self._by_key = dict(zip(self.structure_index.keys.tolist(), self.documentation.tolist(), strict=True))
        self.channel_terms: dict[str, np.ndarray] | None = None
        if channel_terms is not None:
            lengths = {column: len(values) for column, values in channel_terms.items() if len(values) != len(keys)}
            if lengths:
                raise ValueError(f"{len(keys)} keys and the channel's terms of lengths {lengths}")
            self.channel_terms = {column: np.asarray(values)[order] for column, values in channel_terms.items()}
            self._place_of = {key: place for place, key in enumerate(self.structure_index.keys.tolist())}

    def __len__(self) -> int:
        return len(self.structure_index)

    @property
    def structure_keys(self) -> frozenset[str]:
        return frozenset(self._by_key)

    def documentation_of(self, structure_key: str) -> float | None:
        """The documentation of the structure `structure_key`; None for a structure the table doesn't hold."""
        return self._by_key.get(structure_key)

    def channel_prior(self, structure_key: str, weights: ChannelPriorConfig) -> float:
        if self.channel_terms is None:
            raise ValueError(
                "this table of documented structures has no channel terms: build it with "
                "build-pubchem-documented-structures --synonyms --sid-map --lotus"
            )
        place = self._place_of.get(structure_key)
        if place is None:
            return 0.0
        terms = {column: values[place : place + 1] for column, values in self.channel_terms.items()}
        return float(channel_priors(terms, weights)[0])


class DocumentationReader:

    def __init__(self, documented_structures: DocumentedStructures, absent_structure_keys: Collection[str] = ()):
        self.documented_structures = documented_structures
        self.absent_structure_keys = frozenset(absent_structure_keys)

    def documentation_of(self, structure_key: str) -> float | None:
        if structure_key in self.absent_structure_keys:
            return None
        return self.documented_structures.documentation_of(structure_key)
