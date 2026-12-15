
import numpy as np
import torch

from src.round_trip_encoder.network import SpectrumSide
from src.spectra.datamodels import PeakArrays


def spectrum_side_embeddings(
    spectrum_side: SpectrumSide, peak_arrays: PeakArrays, device: torch.device, batch_size: int = 1024
) -> np.ndarray:
    """z of every spectrum of `peak_arrays` (spectra, the embedding's width) as float32, `batch_size` spectra at a
    time on `device`, in float32. A spectrum without a valid peak gets the z of its precursor and adduct alone (the
    peak transformer keeps its first token)."""
    spectrum_side = spectrum_side.to(device).eval()
    width = spectrum_side.projection.out_features
    found = np.zeros((len(peak_arrays.rows), width), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(found), batch_size):
            part = slice(start, start + batch_size)
            z = spectrum_side(
                torch.as_tensor(peak_arrays.mzs[part], device=device),
                torch.as_tensor(peak_arrays.intensities[part], device=device),
                torch.as_tensor(peak_arrays.precursor_mzs[part], device=device),
                torch.as_tensor(peak_arrays.adduct_codes[part], device=device),
            )
            found[part] = z.float().cpu().numpy()
    return found
