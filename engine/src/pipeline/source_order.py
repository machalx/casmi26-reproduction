"""Source-model promotion on B's already spectrally ordered candidates."""

import json
from pathlib import Path
from typing import Literal, get_args

import numpy as np

from src.candidates.datamodels import PoolGroupName
from src.candidates.direct_ion_order import FAMILIES, order_features
from src.chem.formula import smiles_formula
from src.common.content_hash import file_sha256

SourcePolicy = Literal["full", "guarded", "same-source", "generated-leader"]
SOURCE_MODEL = Path("models/spectral_order/b25-cheap-source-v1/weights.json")
SOURCE_SHA = "fa0de41ea2f84b63334dbce537aad995f4344db0830da9bf958d89aeeacbdb11"
NAMES = FAMILIES["cheap_source"]


def promotion_slots(smiles, library_score, groups, fragments, fingerprints, policy):
    """Positions eligible even for an answer-assisted choice, before any source-model vote."""
    if len(smiles) < 2 or (library_score is not None and library_score >= 0.8):
        return []
    if policy == "generated-leader" and not (groups[0] and groups[0] <= {PoolGroupName.WRITTEN, PoolGroupName.EDITS}):
        return []
    leader_formula = smiles_formula(smiles[0])
    if not leader_formula:
        return []
    return [
        i
        for i in range(1, min(5, len(smiles)))
        if fragments[i] > fragments[0]
        and fingerprints[i] > fingerprints[0]
        and np.isfinite([fragments[0], fragments[i], fingerprints[0], fingerprints[i]]).all()
        and (policy != "same-source" or groups[i] == groups[0])
        and smiles_formula(smiles[i]) == leader_formula
    ]


def promoted(order, position):
    return [order[position], *order[:position], *order[position + 1 :]]


class SourceOrder:
    def __init__(self, policy: SourcePolicy, weights):
        self.policy = policy
        self.weights = np.asarray(weights, dtype=float)
        if (
            policy not in get_args(SourcePolicy)
            or self.weights.shape != (2 * len(NAMES),)
            or not np.isfinite(self.weights).all()
        ):
            raise ValueError("Invalid B source ordering policy or coefficients")

    @classmethod
    def load(cls, path, policy):
        if file_sha256(path) != SOURCE_SHA:
            raise ValueError("B source model differs from its frozen release")
        model = json.loads(path.read_text())
        if model["feature_names"] != list(NAMES) or model["option"] != ["cheap_source", 0.03, 25]:
            raise ValueError("Unexpected source-model feature schema")
        return cls(policy, model["weights"])

    def rank(self, parent, candidates, fragments, fingerprints):
        if len(parent) < 2:
            return list(parent)
        wanted = set(parent)
        by_smiles = {}
        for candidate in candidates:
            if candidate.smiles in wanted:
                if candidate.smiles in by_smiles:
                    return list(parent)
                by_smiles[candidate.smiles] = candidate
        if len(by_smiles) != len(parent):
            return list(parent)
        rows = [by_smiles[smi] for smi in parent]
        if self.policy != "full":
            slots = promotion_slots(
                parent,
                rows[0].library_score,
                [c.groups for c in rows],
                fragments,
                fingerprints,
                self.policy,
            )
            if not slots:
                return list(parent)
        raw = []
        for c in rows:
            judge = (
                None
                if c.decoder_score is None or c.decoder_formula_score is None
                else c.decoder_score - c.decoder_formula_score
            )
            raw.append(
                (
                    c.fragment_explanation,
                    c.selector_score,
                    c.fingerprint_separation_score,
                    judge,
                    c.library_score,
                    c.analog_score,
                    c.tower_score,
                    PoolGroupName.PUBCHEM in c.groups,
                    PoolGroupName.WRITTEN in c.groups,
                    PoolGroupName.EDITS in c.groups,
                    not c.groups,
                )
            )
        scores = order_features(raw, NAMES) @ self.weights - np.log(np.arange(1, len(parent) + 1))
        if self.policy == "full":
            return [parent[i] for i in np.argsort(-scores, kind="stable")]
        best = max(slots, key=scores.__getitem__)
        return promoted(parent, best) if scores[best] > scores[0] else list(parent)
