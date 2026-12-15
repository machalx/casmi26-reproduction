
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from rdkit import DataStructs

from src.chem.fingerprint import StructureFingerprinter

# The kinds of spectra the tables are split by: the organizer's instrument (the test's) and public libraries.
ORGANIZER_KIND = "organizer"
PUBLIC_KIND = "public"

# 0047).
DISTANCE_EDGES = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01)
DISTANCE_LABELS = ("under 0.4", "0.4 to 0.5", "0.5 to 0.6", "0.6 to 0.7", "0.7 to 0.8", "0.8 and more")
FAR_SIMILARITY = 0.5

# gains have sat near the corpus.
NEAR_CORPUS = 0.7

# one a wider search could reach; a forced score within this much of the beam's own agrees with it.
FORCED_CLOSE = 4.0
FORCED_AGREE = 0.25

# The columns of a reading: one spectrum of one true structure, judged.
KEY = "key"
KIND = "kind"
NEAREST_LIBRARY = "nearest_library"
TOKENS = "tokens"
LOG_PROBABILITY = "log_probability"
LOG_PROBABILITY_FORMULA = "log_probability_formula"


def distance_band(similarity: float) -> str:
    """The band of `similarity`: 0.42 is "0.4 to 0.5", 0.85 "0.8 and more"."""
    for label, upper in zip(DISTANCE_LABELS, DISTANCE_EDGES[1:], strict=True):
        if similarity < upper:
            return label
    return DISTANCE_LABELS[-1]


def structure_nats(readings: pd.DataFrame) -> pd.DataFrame:
    # A reading of the formula alone (a prior's) has no log-probability with the peaks, and no worth.
    judged = readings.dropna(subset=[LOG_PROBABILITY_FORMULA])
    judged = judged.assign(worth=judged[LOG_PROBABILITY] - judged[LOG_PROBABILITY_FORMULA])
    structures = (
        judged.groupby([KIND, KEY], sort=True)
        .agg(
            worth=("worth", "mean"),
            formula_alone=(LOG_PROBABILITY_FORMULA, "first"),
            tokens=(TOKENS, "first"),
            nearest_library=(NEAREST_LIBRARY, "first"),
            spectra=("worth", "size"),
        )
        .reset_index()
    )
    structures["formula_alone"] = -structures["formula_alone"]
    structures["distance"] = structures[NEAREST_LIBRARY].map(distance_band)
    return structures


def nats_table(structures: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """`structure_nats`' rows summed up by the columns `by`: the structures, the mean nats from the formula alone,
    the loss a token from the formula alone, the mean worth and its standard error. A row "all" for each kind when
    `by` is the kind and the distance."""
    rows = []
    for name, group in structures.groupby(list(by), sort=True):
        name = name if isinstance(name, tuple) else (name,)
        rows.append({**dict(zip(by, name, strict=True)), **_summary(group)})
    return pd.DataFrame(rows)


def _summary(group: pd.DataFrame) -> dict[str, float]:
    count = len(group)
    spread = group["worth"].std(ddof=1) / math.sqrt(count) if count > 1 else float("nan")
    return {
        "structures": count,
        "formula_alone": float(group["formula_alone"].mean()),
        "formula_alone_a_token": float(group["formula_alone"].sum() / group["tokens"].sum()),
        "worth": float(group["worth"].mean()),
        "worth_se": float(spread),
    }


def summary_by_kind(structures: pd.DataFrame) -> pd.DataFrame:
    """Each kind of spectrum summed up whole, and its far structures (under `FAR_SIMILARITY`) apart."""
    rows = []
    for kind, group in structures.groupby(KIND, sort=True):
        rows.append({KIND: kind, "structures_of": "all", **_summary(group)})
        far = group[group[NEAREST_LIBRARY] < FAR_SIMILARITY]
        if len(far):
            rows.append({KIND: kind, "structures_of": "far", **_summary(far)})
    return pd.DataFrame(rows)


def isomer_reciprocal_rank(true_score: float | None, rival_scores: Sequence[float | None]) -> float:
    """1 / the true structure's rank among its rivals by score; a rival scores ahead on a tie. A score of None (or
    NaN) is one the judge couldn't give: such a rival is behind, and such a true structure is ranked last of all
    (0, as the metric counts a structure that is not ranked).

    Example: a true score of 1.5 against rivals 2.0, 1.5 and -3.0 ranks third: 1/3."""
    if true_score is None or math.isnan(true_score):
        return 0.0
    rivals = np.array([np.nan if score is None else score for score in rival_scores], dtype=float)
    ahead = int(np.sum(rivals[~np.isnan(rivals)] >= true_score))
    return 1.0 / (1 + ahead)


def reach_summary(molecules: pd.DataFrame, kept: int) -> dict[str, float]:
    """The writer's reach over `molecules` (one row a molecule: `formula_written` whether its true formula was one
    written for, `true_rank` the true structure's rank among everything the beam finished, 0 when not finished):
    how often the formula was written for, the true structure finished, and among the first `kept`."""
    count = len(molecules)
    finished = molecules["true_rank"] > 0
    return {
        "molecules": count,
        "formula_written": int(molecules["formula_written"].sum()),
        "finished": int(finished.sum()),
        "in_first": int(((molecules["true_rank"] > 0) & (molecules["true_rank"] <= kept)).sum()),
    }


def forced_summary(molecules: pd.DataFrame, close: float = FORCED_CLOSE, agree: float = FORCED_AGREE) -> str:
    missed = molecules[(molecules["true_rank"] == 0)]
    comparable = missed.dropna(subset=["forced_log_probability", "log_probability_25th"])
    gaps = comparable["forced_log_probability"].astype(float) - comparable["log_probability_25th"].astype(float)
    finished = molecules[molecules["true_rank"] > 0].dropna(subset=["forced_log_probability"])
    differences = (
        finished["forced_log_probability"].astype(float) - finished["true_log_probability"].astype(float)
    ).abs()
    illegal = int((molecules["forced_path"] != "legal").sum()) if "forced_path" in molecules else 0
    return (
        f"{len(comparable)} misses with a 25th: {int((gaps >= 0).sum())} at or above, "
        f"{int(((gaps < 0) & (gaps >= -close)).sum())} under by up to {close:g} nats, {int((gaps < -close).sum())} "
        f"further; median gap {gaps.median() if len(gaps) else float('nan'):.2f} nats; the beam's own: "
        f"{int((differences <= agree).sum())} of {len(differences)} within {agree:g} nat (median "
        f"{differences.median() if len(differences) else float('nan'):.3f}); {illegal} paths not forced"
    )


def nearest_similarities(
    structure_fingerprinter: StructureFingerprinter, structures: dict[str, str], library: dict[str, str]
) -> dict[str, float]:
    """Each of `structures` (key to SMILES): its largest Tanimoto similarity to a structure of `library` (key to
    SMILES) other than itself, by the fingerprinter's fingerprints. A structure RDKit can't read is left out.

    Example: a tuning structure 0.42 like its nearest library structure is far (under `FAR_SIMILARITY`)."""
    library_keys, library_fingerprints = [], []
    for key, smiles in library.items():
        fingerprint = structure_fingerprinter.fingerprint(smiles)
        if fingerprint is not None:
            library_keys.append(key)
            library_fingerprints.append(fingerprint)
    position_of = {key: position for position, key in enumerate(library_keys)}
    nearest = {}
    for key, smiles in structures.items():
        fingerprint = structure_fingerprinter.fingerprint(smiles)
        if fingerprint is None:
            continue
        similarities = np.array(DataStructs.BulkTanimotoSimilarity(fingerprint, library_fingerprints))
        if key in position_of:
            similarities[position_of[key]] = 0.0
        nearest[key] = float(similarities.max()) if len(similarities) else 0.0
    return nearest
