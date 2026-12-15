"""CASMI screen p0a."""

from __future__ import annotations


import pandas as pd

from cli.fit_pubchem_vote import OWN_PANEL, SHARES
from src.evaluation.paired_comparison import paired_difference, weighted_difference


def summarize_against(
    arm_name: str,
    chal_oof: pd.DataFrame,
    chal_p2: pd.DataFrame,
    ctrl_oof: pd.DataFrame,
    ctrl_p2: pd.DataFrame,
    true_doc_map: dict[tuple[str, str, str], float],
) -> dict:
    by = ["panel", "split", "molecule_id", "world", "fold_key"]
    m = chal_oof.merge(
        ctrl_oof[[*by, "gated"]].rename(columns={"gated": "ctrl"}), on=by, how="inner", validate="one_to_one"
    )
    m["base"] = m["ctrl"]
    own = m[m.panel == OWN_PANEL]
    own_ref = (own.gated - own.base).set_axis(own.fold_key).to_dict()

    mixes = {}
    for panel in ("public-oof", "calibration-oof", "near-oof"):
        pgrp = m[m.panel == panel]
        joint = {}
        for world in ("database", "pubchem", "nowhere"):
            g = pgrp[pgrp.world == world].set_index("fold_key")
            joint[world] = (g.gated - g.base).to_dict()
        for p in (0.10, 0.30):
            weights = dict(SHARES, pubchem=p, nowhere=0.63 - p)
            d, se = weighted_difference(dict(joint, references=own_ref), weights)
            z = d / se if se > 0 else 0.0
            mixes[f"{panel}:{int(p * 100)}"] = {"delta": d, "se": se, "z": z}

    # Individual cells + doc=0 strata!
    cells = {}
    doc0 = {}
    for (panel, world), g in m.groupby(["panel", "world"]):
        g2 = g.set_index("fold_key")
        res = paired_difference(g2.base.to_dict(), g2.gated.to_dict())
        z = res.difference / res.standard_error if res.standard_error > 0 else 0.0
        cells[f"{panel}/{world}"] = {
            "n": len(g2),
            "ctrl": res.first_mean,
            "chal": res.second_mean,
            "delta": res.difference,
            "se": res.standard_error,
            "z": z,
            "better": res.better,
            "worse": res.worse,
        }
        # doc == 0 stratum (molecules whose true candidate has documentation == 0.0)
        d0_mask = [true_doc_map.get((panel, row.split, row.molecule_id), 0.0) == 0.0 for row in g.itertuples()]
        gd0 = g[d0_mask].set_index("fold_key")
        if len(gd0) >= 20:
            r0 = paired_difference(gd0.base.to_dict(), gd0.gated.to_dict())
            z0 = r0.difference / r0.standard_error if r0.standard_error > 0 else 0.0
            doc0[f"{panel}/{world}"] = {
                "n": len(gd0),
                "delta": r0.difference,
                "se": r0.standard_error,
                "z": z0,
                "better": r0.better,
                "worse": r0.worse,
            }

    # Unexposed p2-dev
    mp2 = chal_p2.merge(
        ctrl_p2[[*by, "gated"]].rename(columns={"gated": "ctrl"}), on=by, how="inner", validate="one_to_one"
    )
    mp2["base"] = mp2["ctrl"]
    p2_res = {}
    for world, g in mp2.groupby("world"):
        g2 = g.set_index("fold_key")
        res = paired_difference(g2.base.to_dict(), g2.gated.to_dict())
        z = res.difference / res.standard_error if res.standard_error > 0 else 0.0
        p2_res[world] = {
            "n": len(g2),
            "ctrl": res.first_mean,
            "chal": res.second_mean,
            "delta": res.difference,
            "se": res.standard_error,
            "z": z,
            "better": res.better,
            "worse": res.worse,
        }

    # Check P0a doc=0 gate (4 named strata: cal/pubchem, near/pubchem, t2-coconut, t1-own)
    doc0_strata = ("calibration-oof/pubchem", "near-oof/pubchem", "public-oof/database", f"{OWN_PANEL}/references")
    doc0_fails = [k for k in doc0_strata if k in doc0 and doc0[k]["z"] <= -1.0]

    def fm(v):
        return f"{v['delta']:+.5f}({v['z']:+.2f})"

    print(
        f"{arm_name:18s} | pub10={fm(mixes['public-oof:10']):>15s} pub30={fm(mixes['public-oof:30']):>15s} | "
        f"cal10={fm(mixes['calibration-oof:10']):>15s} cal30={fm(mixes['calibration-oof:30']):>15s} | "
        f"near10={fm(mixes['near-oof:10']):>15s} | p2_db={fm(p2_res['database']):>15s} p2_pc={fm(p2_res['pubchem']):>15s}",
        flush=True,
    )
    print(
        f"  doc=0 strata     | cal/pc={fm(doc0['calibration-oof/pubchem']):>15s} near/pc={fm(doc0['near-oof/pubchem']):>15s} "
        f"t2-coc={fm(doc0['public-oof/database']):>15s} t1-own={fm(doc0[f'{OWN_PANEL}/references']):>15s} | doc0_fails={doc0_fails}",
        flush=True,
    )
    return {"mixes": mixes, "cells": cells, "doc0": doc0, "p2_dev": p2_res, "doc0_fails": doc0_fails}
