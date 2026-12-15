
import logging
from collections import Counter
from collections.abc import Sequence

import numpy as np

from src.candidates.round_trip_window_scorer import RoundTripWindowScorer
from src.chem.structure_edit import StructureEdit
from src.round_trip_encoder.virtual_product import virtual_product_inputs
from src.spectra.datamodels import Spectrum
from src.towers.base import BaseStructureScorer

logger = logging.getLogger(__name__)

# What the encoder's whole score is multiplied by in a place of the towers: its identity temperature, so that the
# cosine stands as it is and the leg's term is added at 0.05.
ROUND_TRIP_PLACE_SCALE = 0.05


class RoundTripPlaceScorer(BaseStructureScorer):
    """The round-trip encoder's whole score times 0.05, in a place the towers' score fills in a profile without the
    block `scorer_places`."""

    def __init__(self, round_trip_window_scorer: RoundTripWindowScorer):
        self.round_trip_window_scorer = round_trip_window_scorer
        # Molecules a place scored with no spectrum of the encoder's adducts, and molecules the score failed on.
        self.counts: Counter[str] = Counter()

    @property
    def reads_rows(self) -> bool:
        """Whether a PubChem window is scored with its table rows: the leg reads PubChem's stored fragments."""
        return self.round_trip_window_scorer.reads_rows

    def scores(
        self, spectra: Sequence[Spectrum], structures: Sequence[str], rows: np.ndarray | None = None
    ) -> np.ndarray:
        """One number for each of `structures`: the encoder's whole score times `ROUND_TRIP_PLACE_SCALE`; 0 for a
        structure it cannot read, and for all of them without a spectrum of its adducts or when the score fails.
        `rows`: each structure's row in PubChem's table (-1 for none), read when `reads_rows`."""
        if not structures:
            return np.zeros(0)
        try:
            whole = self.round_trip_window_scorer.scores(spectra, structures, rows if self.reads_rows else None)
        except Exception:
            self.counts["molecules the round-trip score failed on"] += 1
            logger.exception("The round-trip score failed on a molecule: its %d structures score 0", len(structures))
            return np.zeros(len(structures))
        if np.isnan(whole).all():
            self.counts["molecules without a spectrum of the encoder's adducts"] += 1
        return np.nan_to_num(whole, nan=0.0) * ROUND_TRIP_PLACE_SCALE

    def cosine_scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray | None:
        """Fast cosine-only pre-filter (skips `one_bond_fragments` cutting) when supported by the window scorer."""
        if not structures or not hasattr(self.round_trip_window_scorer, "cosine_scores"):
            return None
        try:
            cos = self.round_trip_window_scorer.cosine_scores(spectra, structures)
        except Exception:
            return None
        if cos is None or np.isnan(cos).all():
            return None
        return np.asarray(cos, dtype=np.float64)

    def virtual_product_scores(
        self, spectra: Sequence[Spectrum], parents: Sequence[tuple[str, StructureEdit]]
    ) -> np.ndarray:
        if not parents:
            return np.zeros(0)
        inputs = [virtual_product_inputs(smiles, edit) for smiles, edit in parents]
        try:
            score_fn = getattr(
                self.round_trip_window_scorer,
                "score_with_inputs",
                self.round_trip_window_scorer.round_trip_scorer.scores,
            )
            whole = np.asarray(
                score_fn(
                    spectra,
                    [smiles for smiles, _ in parents],
                    [fragment_set for _, fragment_set in inputs],
                    [formula for formula, _ in inputs],
                ),
                dtype=np.float64,
            )
        except Exception:
            self.counts["molecules the round-trip score failed on"] += 1
            logger.exception("The round-trip score failed on a molecule: its %d parents score 0", len(parents))
            return np.zeros(len(parents))
        if np.isnan(whole).all():
            self.counts["molecules without a spectrum of the encoder's adducts"] += 1
        return np.nan_to_num(whole, nan=0.0) * ROUND_TRIP_PLACE_SCALE

    def log_summary(self) -> None:
        """What fell back to 0, a line a kind, when anything did."""
        for what, count in sorted(self.counts.items()):
            logger.info("The round-trip encoder in a place of the towers: %s: %d", what, count)
