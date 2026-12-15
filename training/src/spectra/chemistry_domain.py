
from collections.abc import Collection, Sequence
from enum import StrEnum

import numpy as np
import pandas as pd


class ChemistryDomain(StrEnum):
    """The kind of chemistry a structure stands for, by the module's rule."""

    NATURAL_PRODUCT = "natural-product"
    ORGANIZER = "organizer"
    OTHER_PUBLIC = "other-public"


def structure_domains(
    structure_keys: Sequence[str],
    sources: Sequence[str],
    natural_product_keys: Collection[str],
    organizer_sources: Collection[str],
) -> dict[str, ChemistryDomain]:
    """Each distinct structure's domain, from one row a spectrum: its structure's `inchikey14` and its source
    (`ingest_lib`). A structure is the organizer's when any of its spectra is from `organizer_sources`.

    Example: keys (A, A, B, C), sources (enveda-180, massbank, massbank, enveda-180) with A in COCONUT give
    A natural-product, B other-public, C organizer."""
    rows = pd.DataFrame({"key": np.asarray(structure_keys, dtype=object), "source": np.asarray(sources, dtype=object)})
    organizer = rows.source.isin(list(organizer_sources)).groupby(rows.key, sort=False).any()
    natural = organizer.index.isin(natural_product_keys)
    domains = np.where(
        natural,
        ChemistryDomain.NATURAL_PRODUCT,
        np.where(organizer, ChemistryDomain.ORGANIZER, ChemistryDomain.OTHER_PUBLIC),
    )
    return {str(key): ChemistryDomain(domain) for key, domain in zip(organizer.index, domains, strict=True)}


def chemistry_domains(
    structure_keys: Sequence[str],
    sources: Sequence[str],
    natural_product_keys: Collection[str],
    organizer_sources: Collection[str],
) -> np.ndarray:
    """The domain of each row's structure (`structure_domains`), one value a row, as the domains' text. Every
    spectrum of one structure gets the same domain, whatever its own source.

    Example: the rows above give (natural-product, natural-product, other-public, organizer)."""
    found = structure_domains(structure_keys, sources, natural_product_keys, organizer_sources)
    return np.array([found[str(key)].value for key in structure_keys], dtype=object)
