
from collections.abc import Mapping, Sequence

import numpy as np

from src.spectra.repository.competition_data_repository import CompetitionDataRepository
from src.spectra.same_measurement import MirrorCopyRule, mirror_copy


class MirrorCopyFinder:
    """Finds, for each molecule, the reference spectra that are a mirror copy of one of its query spectra."""

    def __init__(self, competition_data_repository: CompetitionDataRepository, rule: MirrorCopyRule | None = None):
        self.competition_data_repository = competition_data_repository
        self.rule = rule or MirrorCopyRule()

    def mirror_copies(
        self, query_rows: Mapping[str, Sequence[int]], reference_rows: Mapping[str, Sequence[int]]
    ) -> dict[str, frozenset[int]]:
        """For each molecule of `query_rows` (its query spectra's training rows), the rows of its `reference_rows`
        (the library spectra it is compared with) that are a mirror copy of one of its query spectra, by the rule.
        Each spectrum is read once."""
        rows = np.unique(
            np.array(
                [row for molecule in query_rows for row in (*query_rows[molecule], *reference_rows.get(molecule, ()))],
                dtype=np.int64,
            )
        )
        spectra = dict(zip(rows.tolist(), self.competition_data_repository.read_training_spectra(rows), strict=True))
        found = {}
        for molecule, queries in query_rows.items():
            found[molecule] = frozenset(
                int(reference)
                for reference in reference_rows.get(molecule, ())
                if any(mirror_copy(spectra[int(query)], spectra[int(reference)], self.rule) for query in queries)
            )
        return found
