from enum import StrEnum
from typing import Self

import numpy as np
from pydantic import ConfigDict, Field, model_validator

from src.chem.adduct import TEST_ADDUCTS
from src.common.datamodels import FrozenModel


class AcquisitionConditions(FrozenModel):

    # The energies of `collision_energy_ev`, in file order; several mean acquisitions merged.
    collision_energies_ev: tuple[float, ...] = ()
    # The source's unit (`eV`, `NCE`, `V`), and its instrument as it spelled it.
    collision_energy_unit_text: str | None = None
    instrument_text: str | None = None


class Spectrum(FrozenModel):
    """One MS/MS spectrum: its precursor ion and its fragment peaks, the i-th m/z paired with the i-th intensity."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spectrum_id: str
    adduct: str
    precursor_mz: float
    mzs: np.ndarray
    intensities: np.ndarray
    acquisition: AcquisitionConditions = AcquisitionConditions()


class Molecule(FrozenModel):
    """One compound to identify: a `molecule_id` and all its spectra. The submission ranks structures per molecule."""

    molecule_id: str
    spectra: tuple[Spectrum, ...]


class SpectrumPreprocessingConfig(FrozenModel):

    # Peaks above the precursor m/z plus this margin are dropped: a fragment can't outweigh its singly charged
    # precursor. The test spectra had this done with 2 Da (the Data tab).
    precursor_margin: float = 2.0
    # The most intense peaks kept.
    max_peaks: int = 128


class PeakCleaningConfig(FrozenModel):

    # Drop a peak that sits 1.0034 Da (one 13C) or 2.0067 Da (two) above a more intense peak: its isotope copy.
    isotope_copies: bool = False
    # With `isotope_copies`: a copy is also at most m / 12 x 1.1% as tall as its fragment of m/z m, and a peak
    # taller than that is another fragment, kept. Example: above 153.018, a copy is at most 14% of it. The same bound
    # serves the copy with two 13C, which is smaller still.
    isotope_copy_bound: bool = False
    # How far, in Da, a peak may sit from the copy's offset and still be a copy. A hydrogen (1.0078) and a neutron
    # (1.0034) differ by 0.0045, so a wider tolerance takes a fragment with one more hydrogen for a copy. The

    isotope_tolerance: float = Field(default=0.003, gt=0.0)
    # Drop every peak from this many Da under the precursor's m/z upwards: the precursor and its neighbours, which
    # every candidate of the molecule's mass shares. None keeps them. Li et al. (2021) used 1.6.
    precursor_margin_below: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _drops_something(self) -> Self:
        if self.isotope_copy_bound and not self.isotope_copies:
            raise ValueError("isotope_copy_bound bounds the isotope copies, and isotope_copies is off")
        if not self.isotope_copies and self.precursor_margin_below is None:
            raise ValueError("a peak cleaning that drops nothing: leave the comparison's cleaning None instead")
        return self


class PeakBatch(FrozenModel):
    """Consecutive spectra of a file as flat arrays, for work on millions of spectra without an object each: spectrum
    i has `peak_counts[i]` peaks, and the peaks of all spectra follow each other in `mzs` and `intensities`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # The file position of the batch's first spectrum.
    first_row: int
    adducts: tuple[str, ...]
    precursor_mzs: np.ndarray
    peak_counts: np.ndarray
    mzs: np.ndarray
    intensities: np.ndarray


class BinnedSpectrumIndexConfig(FrozenModel):

    # The width of an m/z bin, in Da.
    bin_width: float = 0.01
    # Peaks above this m/z share the last bin: the test molecules weigh at most 1,159 Da.
    max_mz: float = 3000.0
    # A query peak also goes into this many bins on each side, so two peaks within one bin width always meet.
    neighbour_bins: int = 1


class SpectrumHits(FrozenModel):
    """The library spectra most like a query, best first: their file positions and similarities."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    rows: np.ndarray
    similarities: np.ndarray


class HitSimilarity(StrEnum):

    # Peaks paired as they are, or shifted by the difference of the two precursors.
    MODIFIED_COSINE = "modified-cosine"
    # Peaks paired as they are: the greedy cosine, a control for the shift.
    COSINE = "cosine"


class HitRescoringConfig(FrozenModel):

    similarity: HitSimilarity = HitSimilarity.MODIFIED_COSINE
    # The binned index's best hits a query spectrum that are scored again. The analog generator takes as many as it
    # asks for (its `hits`), the best by the new score: more here reaches further down the binned index's order. On

    searched: int = Field(default=1000, ge=1)


class BagOfPeaksConfig(FrozenModel):

    preprocessing: SpectrumPreprocessingConfig = SpectrumPreprocessingConfig()
    # The adducts the network knows, in the order of its adduct embedding.
    adducts: tuple[str, ...] = tuple(TEST_ADDUCTS)
    # Each peak's m/z, and each neutral loss (precursor m/z minus the peak's), goes to the bin `floor(value /
    # bin_width)`; values above `max_mz` share the last bin.
    bin_width: float = 0.01
    max_mz: float = 1500.0
    # The width of every hidden layer, and how many follow the input layer.
    hidden_size: int = 1024
    hidden_layers: int = 2
    dropout: float = 0.2

    @property
    def bins(self) -> int:
        return int(self.max_mz / self.bin_width) + 1


class PeakArrays(FrozenModel):
    """Many spectra as arrays a network reads: row i is one spectrum, with `max_peaks` peaks, zeros after its last."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # The spectra's file positions.
    rows: np.ndarray
    mzs: np.ndarray
    intensities: np.ndarray
    precursor_mzs: np.ndarray
    # Each spectrum's adduct, as its position in the network's `adducts`.
    adduct_codes: np.ndarray
    # Each spectrum's condition features (`src.spectra.acquisition`), one row each; None when not read.
    conditions: np.ndarray | None = None


class ElementSignConfig(FrozenModel):

    # R2: chlorine and bromine have a heavier isotope 1.997 (37Cl) and 1.998 (81Br) above the lighter one. A partner
    # this far above the precursor peak, at `partner_share` of its height or more, means Cl or Br: 0 of 2,720
    # spectra without either showed one at 0.25; 11 with several sulfurs did at 0.15.
    partner_shift: float = 1.9975
    partner_share: float = 0.25
    # The precursor peak must be seen: at least this share of the spectrum's largest peak.
    precursor_share: float = 0.02
    # A peak is the precursor's, or its partner's, within the larger of these.
    tolerance: float = 0.004
    tolerance_ppm: float = 8.0
    # The adducts whose spectra are read for the partner. `[M+Cl]-` brings its own chlorine and `[M+K]+` a
    # potassium whose heavier isotope (41K, 7%) is 1.998 above too.
    partner_adducts: tuple[str, ...] = tuple(name for name in TEST_ADDUCTS if name not in ("[M+Cl]-", "[M+K]+"))
    # R6: in a deprotonated molecule's spectrum the bromide ion, 79Br-, at a tenth of the largest peak or more, means
    # bromine: 0 of 5,817 spectra of molecules without bromine.
    bromide_mz: float = 78.918886
    bromide_share: float = 0.10
    bromide_tolerance: float = 0.003
    bromide_adducts: tuple[str, ...] = ("[M-H]-",)


class ElementSigns(FrozenModel):
    """What a molecule's spectra say about its elements by the signs of `ElementSignConfig`. Each is one way only:
    a sign that is absent says nothing."""

    # R2: some spectrum shows the precursor's partner 1.998 above it.
    chlorine_or_bromine: bool = False
    # R6: some deprotonated spectrum shows the bromide ion.
    bromine: bool = False


class DreamsConfig(FrozenModel):

    # The widths of the peak layers, from a token's two numbers (m/z over `max_mz`, intensity) to `d_peak`.
    peak_widths: tuple[int, ...] = (2, 44)
    # The widths of the Fourier layers, from the Fourier features (a cosine and a sine of each frequency) to
    # `d_fourier`.
    fourier_widths: tuple[int, ...] = (11994, 512, 512, 512, 512, 980)
    # The frequencies of the Fourier features of an m/z (stored with the weights).
    frequencies: int = 5997
    layers: int = 7
    heads: int = 8
    # A token's m/z is divided by this before the peak layers (DreaMS's data format A).
    max_mz: float = 1000.0
    # The precursor's token: its m/z and this intensity, the first token of every spectrum.
    precursor_intensity: float = 1.1
    # The tallest peaks a spectrum is read by; a spectrum of fewer is padded with tokens of zeros, which the model
    # reads as keys (only a padding query is masked), so every spectrum has exactly this many peak tokens.
    peaks: int = 100

    @property
    def width(self) -> int:
        """The width of a token inside the transformer, and of the embedding: `d_peak` + `d_fourier`."""
        return self.peak_widths[-1] + self.fourier_widths[-1]


class PeakTransformerConfig(FrozenModel):

    layers: int = 4
    width: int = 192
    heads: int = 6
    # The tallest peaks a spectrum is read by; the others are dropped, in training and in prediction alike.
    peaks: int = 100
    # A mass (a peak's m/z, or its gap to the precursor) is read as the cosine and sine of 2π · mass / wavelength for
    # this many wavelengths, spaced evenly in log between the shortest and the longest (in Da): the shortest tells
    # masses 0.001 Da apart, the longest tells 50 Da from 500 Da.
    frequencies: int = 64
    shortest_wavelength: float = 0.01
    longest_wavelength: float = 2000.0
    # The dropout inside the transformer's layers (the hidden layers after the pooling keep the network's own).
    dropout: float = 0.1

    @property
    def token_features(self) -> int:
        """A peak token's numbers: the Fourier features of its m/z and of its gap, and its intensity."""
        return 4 * self.frequencies + 1


class SetLinkConfig(FrozenModel):

    # Two precursors of one adduct are a move apart when their difference is a move's mass change to this, in Da.
    mass_tolerance: float = 0.005
    # The peaks at the precursor less this, and above, are left out before the modified cosine.
    precursor_region: float = 1.5
    # A spectrum with fewer fragment peaks than this, once the precursor region is out, is not read.
    min_peaks: int = 3
    # Two molecules are linked when their best spectrum pair at a move's mass reaches this modified cosine.
    cosine_threshold: float = 0.6
    # A molecule keeps its strongest links, this many.
    links_per_molecule: int = 5


class SetLink(FrozenModel):

    first: str
    second: str
    mass_change: float
    cosine: float
    adduct: str

    def change_from(self, molecule_id: str) -> float:
        """The other molecule's mass less `molecule_id`'s: the change a move makes from it to the other."""
        if molecule_id == self.first:
            return self.mass_change
        if molecule_id == self.second:
            return -self.mass_change
        raise ValueError(f"{molecule_id} is not one of the link's two molecules")

    def other(self, molecule_id: str) -> str:
        if molecule_id not in (self.first, self.second):
            raise ValueError(f"{molecule_id} is not one of the link's two molecules")
        return self.second if molecule_id == self.first else self.first
