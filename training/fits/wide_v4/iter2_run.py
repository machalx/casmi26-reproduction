"""CASMI iter2 run."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from iter2_features import build_view_features

from cli.fit_pubchem_vote import OWN_PANEL
from cli.selector_rank_correction import CorrectionPanels


# Winning Iteration-1 G4_rr_top3_nofew regime weights


def build_panels_for_view(
    raw_by_split: dict[str, pd.DataFrame],
    rr_cache: pd.DataFrame,
    view: Literal["1R", "2A", "2B"],
    *,
    zero_true_doc: bool = False,
) -> tuple[CorrectionPanels, pd.DataFrame]:
    def _prep(split: str, panel: str, world: str) -> pd.DataFrame:
        df = raw_by_split[split].copy()
        df["panel"] = panel
        df["split"] = split
        df["world"] = world
        return build_view_features(df, rr_cache, view, depth=50, zero_true_doc=zero_true_doc)

    pub = pd.concat(
        [
            _prep("t1", "public", "references"),
            _prep("t2-coconut", "public", "database"),
            _prep("t2-far-pubchem", "public", "pubchem"),
            _prep("t3-far", "public", "nowhere"),
        ],
        ignore_index=True,
    )
    own = _prep("t1-own", OWN_PANEL, "references")
    cal = pd.concat(
        [
            _prep("s-timstof-fit.database", "calibration", "database"),
            _prep("s-timstof-fit.pubchem", "calibration", "pubchem"),
            _prep("s-timstof-fit.nowhere", "calibration", "nowhere"),
        ],
        ignore_index=True,
    )
    near = pd.concat(
        [
            _prep("s-public.database", "near", "database"),
            _prep("s-public.pubchem", "near", "pubchem"),
            _prep("s-public.nowhere", "near", "nowhere"),
        ],
        ignore_index=True,
    )
    p2 = pd.concat(
        [
            _prep("p2", "p2-dev", "database"),
            _prep("p2-pubchem", "p2-dev", "pubchem"),
        ],
        ignore_index=True,
    )
    folded = {"calibration": cal, "near": near}
    training = pd.concat([pub, cal, near], ignore_index=True)
    return CorrectionPanels(
        training=training, validation=pd.DataFrame(), public=pub, folded=folded, near=near, own=own
    ), p2


def g4_gate(df: pd.DataFrame) -> np.ndarray:
    """Winning Iteration 1 `G4_rr_top3_nofew` quality-aware smooth regime gate (zero panel-ID leak, strictly affine-invariant)."""
    t3 = df["leader_top3_covered"].to_numpy(dtype=np.float64)
    few = df["leader_few_pairs"].to_numpy(dtype=np.float64)
    return np.clip((t3 - 0.55) / 0.25, 0.0, 1.0) * (1.0 - 0.5 * few)
