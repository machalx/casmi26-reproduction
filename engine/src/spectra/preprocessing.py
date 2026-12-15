
import numpy as np

from src.spectra.datamodels import Spectrum, SpectrumPreprocessingConfig


class SpectrumPreprocessor:
    """Cleans a spectrum's peaks and scales its intensities to a unit vector of square roots."""

    def __init__(self, config: SpectrumPreprocessingConfig):
        self.config = config

    def preprocess(self, spectrum: Spectrum) -> Spectrum:
        """`spectrum` with cleaned peaks, sorted by m/z, and intensities whose squares sum to 1. No peak may be left."""
        mzs = np.asarray(spectrum.mzs, dtype=np.float64)
        intensities = np.asarray(spectrum.intensities, dtype=np.float64)
        if len(mzs) != len(intensities):
            raise ValueError(
                f"spectrum {spectrum.spectrum_id}: {len(mzs)} m/z values but {len(intensities)} intensities"
            )

        keep = np.isfinite(mzs) & np.isfinite(intensities) & (mzs > 0) & (intensities > 0)
        keep &= mzs <= spectrum.precursor_mz + self.config.precursor_margin
        mzs, intensities = mzs[keep], intensities[keep]

        # Sum the peaks of exactly equal m/z; np.unique also sorts by m/z.
        mzs, positions = np.unique(mzs, return_inverse=True)
        intensities = np.bincount(positions, weights=intensities, minlength=len(mzs))

        if len(mzs) > self.config.max_peaks:
            # The most intense, then back in m/z order. A stable sort breaks ties by m/z: the choice is deterministic.
            strongest = np.sort(np.argsort(-intensities, kind="stable")[: self.config.max_peaks])
            mzs, intensities = mzs[strongest], intensities[strongest]

        intensities = np.sqrt(intensities)
        norm = np.linalg.norm(intensities)
        if norm > 0:
            intensities = intensities / norm
        return spectrum.model_copy(update={"mzs": mzs, "intensities": intensities})
