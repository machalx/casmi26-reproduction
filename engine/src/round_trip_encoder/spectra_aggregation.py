
import numpy as np
import torch

from src.round_trip_encoder.datamodels import SpectrumAggregation, SpectrumParts
from src.spectra.fragment_peaks import FULL_WEIGHT_PEAKS, peak_weights

# The aggregations whose cosine is the mean over the spectra (divided by |z_bar| for the mean vector) and whose leg is
# a mean of per-spectrum terms; the rest combine each spectrum's whole score.
_MEAN_COSINE = frozenset(
    {
        SpectrumAggregation.MEAN,
        SpectrumAggregation.MEAN_VECTOR,
        SpectrumAggregation.UNION_LEG,
        SpectrumAggregation.UNION_FOUND,
        SpectrumAggregation.UNION_FOUND_ALL,
        SpectrumAggregation.MEAN_VECTOR_UNION_LEG,
    }
)
_MEAN_VECTOR = frozenset({SpectrumAggregation.MEAN_VECTOR, SpectrumAggregation.MEAN_VECTOR_UNION_LEG})


def paired_mean_vector_length(scan_dot: np.ndarray) -> np.ndarray:
    """Length of the arithmetic mean of two unit vectors given their inner product in [-1, 1]."""
    return np.sqrt((1.0 + scan_dot) / 2.0)


def merged_peaks(peaks: tuple[torch.Tensor, ...]) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    z, vectors, mzs, heights, padding, adducts = peaks
    codes, groups = torch.unique(adducts, return_inverse=True)
    gathered = []
    for group in range(len(codes)):
        chosen = groups == group
        kept = ~padding[chosen]
        group_mzs = mzs[chosen][kept]
        order = torch.argsort(group_mzs, stable=True)
        gathered.append((group_mzs[order], heights[chosen][kept][order], vectors[chosen][kept][order]))
    width = max([1, *(len(group_mzs) for group_mzs, _, _ in gathered)])
    merged_mzs = mzs.new_zeros((len(codes), width))
    merged_heights = heights.new_zeros((len(codes), width))
    merged_vectors = vectors.new_zeros((len(codes), width, vectors.shape[-1]))
    merged_padding = torch.ones((len(codes), width), dtype=torch.bool, device=mzs.device)
    for group, (group_mzs, group_heights, group_vectors) in enumerate(gathered):
        count = len(group_mzs)
        merged_mzs[group, :count] = group_mzs
        merged_heights[group, :count] = group_heights
        merged_vectors[group, :count] = group_vectors
        merged_padding[group, :count] = False
    merged = (z.new_zeros((len(codes), z.shape[-1])), merged_vectors, merged_mzs, merged_heights, merged_padding, codes)
    return merged, groups


def spectrum_weights(fragment_peaks: tuple[int, ...], aggregation: SpectrumAggregation) -> np.ndarray:
    """Each spectrum's weight in a weighted mean (`peak_weights`): min(n_s, 5) for `PEAK_WEIGHTED`, n_s for
    `PEAK_COUNT`, each over their sum; equal weights when no spectrum has a fragment peak. Example: (0, 2, 12) gives
    (0, 2/7, 5/7) peak-weighted and (0, 2/14, 12/14) by count."""
    return peak_weights(fragment_peaks, FULL_WEIGHT_PEAKS if aggregation == SpectrumAggregation.PEAK_WEIGHTED else None)


def _spectrum_legs(parts: SpectrumParts, aggregation: SpectrumAggregation) -> torch.Tensor:
    """b1 e1 + b2 e2 (spectra, candidates) of each spectrum: its own e1 and e2, or its adduct's merged ones."""
    groups = torch.as_tensor(parts.adduct_groups, dtype=torch.long)
    explained, found = parts.explained, parts.found
    if aggregation in (SpectrumAggregation.UNION_LEG, SpectrumAggregation.MEAN_VECTOR_UNION_LEG):
        explained, found = parts.merged_explained[groups], parts.merged_found[groups]
    elif aggregation == SpectrumAggregation.UNION_FOUND:
        found = parts.merged_found[groups]
    elif aggregation == SpectrumAggregation.UNION_FOUND_ALL:
        if parts.union_found_all is None:
            raise ValueError("the union of found fragments across adducts is read for a one-bond leg only")
        found = parts.union_found_all
    return parts.explained_weight * explained + parts.found_weight * found


def spectrum_scores(parts: SpectrumParts) -> np.ndarray:
    """Each candidate's score under each spectrum alone (spectra, candidates): cos(z_s, z') / T + b1 e1_s + b2 e2_s,
    or the cosine alone for a network without the leg. Read one spectrum at a time, the best of them chosen by the
    answers is the ceiling of any choice among a molecule's spectra."""
    whole = parts.cosines.T.double().cpu().numpy()
    if not parts.has_leg:
        return whole
    return whole / parts.temperature + _spectrum_legs(parts, SpectrumAggregation.MEAN).double().cpu().numpy()


def aggregated_scores(parts: SpectrumParts, aggregation: SpectrumAggregation) -> np.ndarray:
    """A candidate's one score from `parts` by `aggregation` (the module's docstring); NaN where its structure cannot
    be read. `MEAN` is `RoundTripScorer.scores` to the last bit: the mean cosine over T plus the mean leg, each
    averaged in float32 and added in float64."""
    candidates = parts.cosines.shape[0]
    if candidates == 0:
        return np.zeros(0)
    if aggregation in _MEAN_COSINE:
        cosine = parts.cosines.mean(dim=1).double().cpu().numpy()
        if aggregation in _MEAN_VECTOR:
            cosine = cosine / parts.mean_vector_length
        if not parts.has_leg:
            return cosine
        leg = _spectrum_legs(parts, aggregation).mean(dim=0).double().cpu().numpy()
        return cosine / parts.temperature + leg
    whole = spectrum_scores(parts)
    if aggregation == SpectrumAggregation.MAX:
        return whole.max(axis=0)
    return spectrum_weights(parts.fragment_peaks, aggregation) @ whole
