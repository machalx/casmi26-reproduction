"""Reorder B's emitted connectivities using its original positions, s0 bit evidence and v4b fragment matches."""

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import Field, FiniteFloat, model_validator

from src.candidates.datamodels import PoolGroupName
from src.chem.formula import formula_slots
from src.common.content_hash import content_fingerprint
from src.common.datamodels import FrozenModel
from src.pipeline.direct_ion_evidence import STANDARD_IONS
from src.pipeline.source_order import SOURCE_MODEL, SourceOrder
from src.pipeline.writer_fingerprint import writer_query_spectra
from src.public_stack.native_fingerprint_bank import native_fingerprint_directory
from src.public_stack.natural_fragnet import NaturalFragnet
from src.public_stack.released_fragnet import ReleasedFragnet
from src.public_stack.spectral_residual_model import SpectralResidualModel
from src.spectra.peak_identity import distinct_acquisitions

logger = logging.getLogger(__name__)

FPCAP1 = "s0-rounded-enveda-wide-polarity"
CALIBRATION_DIRECTORY = Path("models/spectral_order")
FEATURES = ("stock_position", "stock_leader", "fragnet", "fingerprint", "measured_leader", "rte500")
Feature = Literal["stock_position", "stock_leader", "fragnet", "fingerprint", "measured_leader", "rte500"]


class SpectralCalibration(FrozenModel):
    scope: Literal["formula", "s0-slate", "pubchem-formula"] = "formula"
    pool_fraction: Literal[0.0, 0.5, 1.0] = 0.0
    features: tuple[Feature, ...]
    weights: tuple[FiniteFloat, ...]
    fingerprint: Literal["s0-rounded-enveda-wide-polarity"] = FPCAP1
    library_threshold: FiniteFloat = Field(default=0.8, ge=0, le=1)

    @model_validator(mode="after")
    def valid_weights(self):
        if len(set(self.features)) != len(self.features) or len(self.features) != len(self.weights):
            raise ValueError("Spectral calibration needs one weight per distinct feature")
        if "stock_position" not in self.features or any(
            w < 0 and k != "rte500" for k, w in zip(self.features, self.weights, strict=True)
        ):
            raise ValueError(
                "Spectral calibration must retain stock position and nonnegative stock and spectral weights"
            )
        return self

    def rank(self, smiles, design):
        order = list(smiles)
        columns = [FEATURES.index(name) for name in self.features]
        for slots, matrix in design:
            scores = matrix[:, columns] @ self.weights
            for target, source in zip(slots, slots[np.argsort(-scores, kind="stable")], strict=True):
                order[target] = smiles[source]
        return order


def _rte_term(idx, rte):
    term = np.zeros(len(idx))
    if rte is not None:
        values = rte[idx]
        keep = np.isfinite(values)
        if keep.sum() > 1 and (spread := values[keep].std()) > 1e-12:
            term[keep] = (values[keep] - values[keep].mean()) / spread
    return term


def spectral_design(slots, fragments, fingerprints, measured_leader, rte=None):
    groups = []
    for group in slots:
        terms = []
        eligible = np.ones(len(group), dtype=bool)
        for scores in (fragments, fingerprints):
            if np.isfinite(scores[group]).any():
                eligible &= np.isfinite(scores[group])
        idx = group[eligible]
        if len(idx) < 2:
            continue
        for scores in (fragments, fingerprints):
            v = scores[idx]
            if np.isfinite(v).all() and (sd := v.std()) > 1e-12:
                terms.append((v - v.mean()) / sd)
            else:
                terms.append(np.zeros(len(idx)))
        x = np.column_stack([-np.log1p(idx), idx == 0, *terms, (idx == 0) & measured_leader, _rte_term(idx, rte)])
        groups.append((idx, x))
    return groups


def pubchem_formula_design(slots, fragments, fingerprints, measured_leader, rte):
    """Pure PubChem isomers may exchange only their own positions in the stock order."""
    pure = np.isfinite(rte)
    same_source = [group[pure[group]] for group in slots]
    return spectral_design(same_source, fragments, fingerprints, measured_leader, rte)


def slate_design(slots, fragments, fingerprints, measured_leader, rte=None):
    """Allow s0 to compare formulae while keeping chemistry evidence relative to its isomers."""
    allowed = np.isfinite(fingerprints)
    if measured_leader and len(allowed):
        allowed[0] = False
    idx = np.flatnonzero(allowed)
    if len(idx) < 2:
        return []
    fp = fingerprints[idx]
    sd = fp.std()
    z_fp = (fp - fp.mean()) / sd if sd > 1e-12 else np.zeros(len(idx))
    z_frag = np.zeros(len(fragments))
    for group in slots:
        finite = group[np.isfinite(fragments[group])]
        if len(finite) > 1 and (spread := fragments[finite].std()) > 1e-12:
            z_frag[finite] = (fragments[finite] - fragments[finite].mean()) / spread
    return [
        (idx, np.column_stack([-np.log1p(idx), idx == 0, z_frag[idx], z_fp, np.zeros(len(idx)), _rte_term(idx, rte)]))
    ]


def calibrated_pool(pool, fingerprint, fraction):
    """Align the auxiliary score to the incumbent scale within the same admitted pool before mixing."""
    if not fraction or not pool:
        return pool
    incumbent = np.array([c.fingerprint_separation_score for c in pool], dtype=float)
    mask = np.isfinite(incumbent) & np.isfinite(fingerprint)
    if mask.sum() < 2:
        return pool
    source = fingerprint[mask]
    target = incumbent[mask]
    old_sd = target.std()
    new_sd = source.std()
    if min(old_sd, new_sd) <= 1e-12:
        return pool
    aligned = (source - source.mean()) * (old_sd / new_sd) + target.mean()
    new = incumbent.copy()
    new[mask] = (1 - fraction) * target + fraction * aligned
    return [
        c.model_copy(update={"fingerprint_separation_score": float(new[i])}) if mask[i] else c
        for i, c in enumerate(pool)
    ]


class SpectralEvidence:
    def __init__(self, data_dir: Path, device: torch.device, natural=None):
        self.fragnet = NaturalFragnet(data_dir, natural) if natural else ReleasedFragnet(data_dir)
        self.s0 = SpectralResidualModel.load(native_fingerprint_directory(data_dir, FPCAP1), device)
        self.active_bits = lru_cache(maxsize=20000)(self._active_bits)

    def _active_bits(self, smiles):
        bits = self.s0.fingerprint.selected_bits(smiles)
        return None if bits is None else np.flatnonzero(bits)

    def fingerprint_scores(self, smiles, logits):
        scores = np.full(len(smiles), np.nan)
        if logits is not None:
            for i, s in enumerate(smiles):
                active = self.active_bits(s)
                if active is not None:
                    scores[i] = np.sum(logits[active], dtype=np.float64)
        return scores

    def scores(self, mid, smiles, spectra):
        scans = distinct_acquisitions(spectra)
        logits = self.s0.predict(writer_query_spectra(mid, scans))
        return self.fragnet.scores(smiles, scans), self.fingerprint_scores(smiles, logits)


class SpectralOrder:
    def __init__(
        self, calibration: SpectralCalibration, evidence: SpectralEvidence, source_order: SourceOrder | None = None
    ):
        self.preview_ids = frozenset(json.loads(os.environ.get("CASMI_SPECTRAL_REPLAY_QUERIES", "[]")))
        self.source_order = source_order
        self.calibration = calibration
        self.evidence = evidence

    @classmethod
    def load(cls, data_dir: Path, name: str, source_policy=None, natural=None):
        model = SpectralCalibration.model_validate_json(
            (data_dir / CALIBRATION_DIRECTORY / name / "calibration.json").read_text()
        )
        # One small slate per query. CPU leaves the GPU available for S64's RTE and decoder.
        source = SourceOrder.load(data_dir / SOURCE_MODEL, source_policy) if source_policy else None
        return cls(model, SpectralEvidence(data_dir, torch.device("cpu"), natural), source)

    def adjust_pool(self, evidence, pool):
        scans = distinct_acquisitions(evidence.measured_spectra)
        logits = self.evidence.s0.predict(writer_query_spectra(evidence.molecule_id, scans))
        scores = self.evidence.fingerprint_scores([c.smiles for c in pool], logits)
        return calibrated_pool(pool, scores, self.calibration.pool_fraction), logits

    def rank(self, smiles, evidence, pool, logits=None):
        slots = formula_slots(smiles)
        ordered = list(smiles)
        fragment = fingerprint = None
        finite_pairs = 0
        library = 0.0
        rte = None
        if len(smiles) >= 2 and (slots or self.calibration.scope == "s0-slate") and evidence.measured_spectra:
            library = max((c.library_score or 0 for c in pool if c.smiles == smiles[0]), default=0)
            if logits is None:
                fragment, fingerprint = self.evidence.scores(evidence.molecule_id, smiles, evidence.measured_spectra)
            else:
                fragment = self.evidence.fragnet.scores(smiles, distinct_acquisitions(evidence.measured_spectra))
                fingerprint = self.evidence.fingerprint_scores(smiles, logits)
            finite_pairs = int(np.count_nonzero(np.isfinite(fragment) & np.isfinite(fingerprint)))
            pure_rte = {}
            if "rte500" in self.calibration.features or self.calibration.scope == "pubchem-formula":
                for candidate in pool:
                    if candidate.groups == {PoolGroupName.PUBCHEM} and candidate.tower_score is not None:
                        pure_rte[candidate.smiles] = max(pure_rte.get(candidate.smiles, -np.inf), candidate.tower_score)
            rte = np.array([pure_rte.get(s, np.nan) for s in smiles])
            build = {"s0-slate": slate_design, "formula": spectral_design, "pubchem-formula": pubchem_formula_design}[
                self.calibration.scope
            ]
            design = build(slots, fragment, fingerprint, library >= self.calibration.library_threshold, rte)
            ordered = self.calibration.rank(smiles, design)
        if (
            self.source_order
            and len(ordered) >= 2
            and any(s.adduct in STANDARD_IONS for s in evidence.measured_spectra)
        ):
            # The source policy's position prior is relative to the newly emitted spectral order.
            index = {s: i for i, s in enumerate(smiles)}
            take = [index[s] for s in ordered]
            if fragment is None:
                fragment = fingerprint = np.full(len(ordered), np.nan)
            ordered = self.source_order.rank(ordered, pool, fragment[take], fingerprint[take])
        if evidence.molecule_id in self.preview_ids:

            def values(scores):
                return None if scores is None else [float(x) if np.isfinite(x) else None for x in scores]

            logger.info(
                "B spectral replay %s",
                json.dumps(
                    {
                        "mid": evidence.molecule_id,
                        "stock": list(smiles),
                        "library_leader": library,
                        "rte": values(rte),
                        "fragnet": values(fragment),
                        "fingerprint": values(fingerprint),
                        "spectra": [s.spectrum_id for s in evidence.measured_spectra],
                        "calibration": content_fingerprint(self.calibration.model_dump(mode="json")),
                        "ranked": content_fingerprint(ordered),
                    },
                    allow_nan=False,
                    separators=(",", ":"),
                ),
            )
        logger.info(
            "B spectral order %s parent=%s ranked=%s members=%s both_scored=%d changed=%d",
            evidence.molecule_id,
            content_fingerprint(list(smiles)),
            content_fingerprint(ordered),
            content_fingerprint(sorted(smiles)),
            finite_pairs,
            sum(a != b for a, b in zip(smiles, ordered, strict=True)),
        )
        return ordered
