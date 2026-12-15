
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from src.forward.datamodels import LandedSpectrum, PeakEvidence, SpectrumCondition

# The tallest peaks of a spectrum whose landed shares are kept one by one (section 15's reader reads 16).
PEAKS = 16


def landed_spectra(molecule_id: str, evidence: PeakEvidence, peaks: int = PEAKS) -> list[LandedSpectrum]:
    """The rows a molecule's peak evidence is kept as."""
    rows = []
    for place, spectrum in enumerate(evidence.spectra):
        landed = evidence.landed[place]
        kept = np.sort(np.argsort(-spectrum.shares, kind="stable")[:peaks])
        others = np.setdiff1d(np.arange(len(spectrum.shares)), kept)
        rest = np.sqrt(spectrum.shares[others][None, :] * landed[:, others]).sum(axis=1)
        rows.append(
            LandedSpectrum(
                molecule_id=molecule_id,
                spectrum_id=spectrum.spectrum_id,
                condition=spectrum.condition,
                precursor_mz=spectrum.precursor_mz,
                peak_mzs=spectrum.mzs[kept],
                peak_shares=spectrum.shares[kept],
                landed=landed[:, kept],
                rest=rest,
                lost=evidence.lost(place),
                generated=evidence.generated,
            )
        )
    return rows


def recomputed_match(rows: Sequence[LandedSpectrum]) -> np.ndarray:
    """Each candidate's match from one molecule's kept rows, as `ForwardMatchScorer.explained` computes it."""
    by_condition: dict[SpectrumCondition, list[np.ndarray]] = defaultdict(list)
    for row in rows:
        by_condition[row.condition].append(np.sqrt(row.peak_shares[None, :] * row.landed).sum(axis=1) + row.rest)
    return np.mean([np.mean(values, axis=0) for values in by_condition.values()], axis=0)


def assemble_landed_rows(
    target_smiles: Sequence[str],
    batches: Sequence[tuple[Sequence[str], Sequence[LandedSpectrum]]],
) -> list[LandedSpectrum]:
    """Assemble `LandedSpectrum` rows aligned to `target_smiles` from existing `(batch_smiles, batch_rows)` caches.

    Avoids recomputing `ForwardMatchScorer.explained_by_peak` over already-scored candidates when a pool gains new
    rows downstream (Pass-2 regioisomers/edits or Arm D). Unmatched SMILES receive zero shares (`generated=False`).
    """
    non_empty = [(smiles, rows) for smiles, rows in batches if rows]
    if not non_empty:
        return []
    template_rows = non_empty[0][1]
    n_spectra = len(template_rows)
    if n_spectra == 0:
        return []
    for _, rows in non_empty:
        if len(rows) != n_spectra:
            raise ValueError(f"Mismatched landed spectrum count: expected {n_spectra}, got {len(rows)}")

    lookup: dict[str, tuple[int, int]] = {}
    for batch_idx, (batch_smiles, rows) in enumerate(non_empty):
        expected_rows = len(batch_smiles)
        if any(row.landed.shape[0] != expected_rows for row in rows):
            raise ValueError("Landed row count does not match batch_smiles length")
        for cand_idx, smi in enumerate(batch_smiles):
            lookup.setdefault(smi, (batch_idx, cand_idx))

    n_target = len(target_smiles)
    mapped = [lookup.get(smi) for smi in target_smiles]
    assembled: list[LandedSpectrum] = []
    for spec_idx, tmpl in enumerate(template_rows):
        n_peaks = tmpl.landed.shape[1]
        landed = np.zeros((n_target, n_peaks), dtype=tmpl.landed.dtype)
        rest = np.zeros(n_target, dtype=tmpl.rest.dtype)
        lost = np.zeros(n_target, dtype=tmpl.lost.dtype)
        generated = np.zeros(n_target, dtype=bool)
        for dst_idx, src in enumerate(mapped):
            if src is None:
                continue
            batch_idx, cand_idx = src
            src_row = non_empty[batch_idx][1][spec_idx]
            landed[dst_idx] = src_row.landed[cand_idx]
            rest[dst_idx] = src_row.rest[cand_idx]
            lost[dst_idx] = src_row.lost[cand_idx]
            generated[dst_idx] = bool(src_row.generated[cand_idx])
        assembled.append(
            tmpl.model_copy(
                update={
                    "landed": landed,
                    "rest": rest,
                    "lost": lost,
                    "generated": generated,
                }
            )
        )
    return assembled
