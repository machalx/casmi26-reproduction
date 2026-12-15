"""Per-candidate evidence from the standard ion acquisitions available to B's final ranking."""

import numpy as np
from scipy.stats import rankdata

from src.chem.adduct import STANDARD_IONS as STANDARD_IONS
from src.forward.datamodels import MatchConfig, SpectrumCondition
from src.forward.match_score import MeasuredPeaks, landed_shares
from src.public_stack.datamodels import QuerySpectrum


def direct_rte_evidence(scorer, spectra, structures, prefix):
    """Separate the embedding cosine, explained fragments and agreement between physical scans."""
    parts = [scorer.score_parts([s], structures) for s in spectra]
    whole = np.stack([p["whole"] for p in parts])
    rank = np.stack([rankdata(-np.nan_to_num(v, nan=-np.inf), method="average") for v in whole])
    empty = [s.model_copy(update={"mzs": np.empty(0), "intensities": np.empty(0)}) for s in spectra]
    ablated = scorer.score_parts(empty, structures)["whole"]
    return {
        f"{prefix}_whole": whole.mean(0),
        f"{prefix}_cosine": np.mean([p["cosine"] for p in parts], axis=0),
        f"{prefix}_leg": np.mean([p["leg"] for p in parts], axis=0),
        f"{prefix}_consensus": -np.log(rank).mean(0),
        f"{prefix}_delta": whole.mean(0) - ablated,
        f"{prefix}_empty": ablated,
    }


def direct_fingerprint_evidence(model, spectra, structures):
    queries = [
        QuerySpectrum(
            molecule_id=s.spectrum_id,
            precursor_mz=s.precursor_mz,
            adduct=s.adduct,
            mzs=s.mzs,
            intensities=np.square(s.intensities),
            ionization_mode="positive" if s.adduct.endswith("+") else "negative",
            collision_energies=s.acquisition.collision_energies_ev or None,
            instrument_type=s.acquisition.instrument_text,
        )
        for s in spectra
    ]
    blank = [s.model_copy(update={"mzs": np.empty(0), "intensities": np.empty(0)}) for s in queries]
    measured, empty = model.predict_many([queries, blank])

    def score(bits, logits):
        if bits is None or logits is None:
            return np.nan
        active = logits[np.flatnonzero(bits)]
        return np.cumsum(active, dtype=np.float32)[-1] if active.size else 0.0

    bits = [model.fingerprint.selected_bits(s) for s in structures]
    physical = np.array([score(b, measured) for b in bits])
    ablated = np.array([score(b, empty) for b in bits])
    return {"fp_score": physical, "fp_delta": physical - ablated}


def direct_forward_evidence(predictor, spectra, structures):
    """Compare measured peaks with each candidate and weight peaks by within-shortlist specificity."""
    cfg = MatchConfig()
    conditions = [SpectrumCondition(adduct=s.adduct, acquisition=s.acquisition) for s in spectra]
    unique = list(dict.fromkeys(conditions))
    generated = predictor.generated(structures, unique)
    cosine, idf, contrast = [], [], []
    for s, condition in zip(spectra, conditions, strict=True):
        measured = MeasuredPeaks.of(s, cfg)
        col = unique.index(condition)
        if measured.empty:
            continue
        p = np.stack(
            [
                landed_shares(measured, c[col], cfg) if c[col] is not None else np.zeros(len(measured.mzs))
                for c in generated
            ]
        )
        evidence = np.sqrt(p * measured.shares)
        cosine.append(evidence.sum(axis=1))
        weights = np.log1p(len(structures) / (1 + (p > 1e-4).sum(axis=0)))
        idf.append((evidence * weights).sum(axis=1))
        background = np.maximum(p.mean(axis=0), 1e-5)
        contrast.append((measured.shares * np.log((p + 0.0001) / (background + 0.0001))).sum(axis=1))
    missing = np.full(len(structures), np.nan)
    return {
        name: np.mean(values, axis=0) if values else missing
        for name, values in (("forward_direct", cosine), ("forward_idf", idf), ("forward_contrast", contrast))
    }
