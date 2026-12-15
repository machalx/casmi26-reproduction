
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from pydantic import Field

from src.chem.fingerprint import StructureFingerprinter
from src.chem.mass import exact_mass
from src.common.datamodels import FrozenModel
from src.spectra.base import BaseSpectrumIndex
from src.spectra.datamodels import HitRescoringConfig, HitSimilarity, Spectrum, SpectrumHits

# The columns of `PooledCandidate` the max forms fill, in the order of the module's list.
ANALOG_MAX_PRODUCT = "analog_max_product"
ANALOG_MAX_TANIMOTO = "analog_max_tanimoto"
ANALOG_BEST_TANIMOTO = "analog_best_tanimoto"
ANALOG_ISOMER_PRODUCT = "analog_isomer_product"
ANALOG_NP_MAX_PRODUCT = "analog_np_max_product"
ANALOG_NP_MAX_TANIMOTO = "analog_np_max_tanimoto"
ANALOG_MAX_FIELDS = (
    ANALOG_MAX_PRODUCT,
    ANALOG_MAX_TANIMOTO,
    ANALOG_BEST_TANIMOTO,
    ANALOG_ISOMER_PRODUCT,
    ANALOG_NP_MAX_PRODUCT,
    ANALOG_NP_MAX_TANIMOTO,
)
# The training file's sources (`ingest_lib`) read as natural-product libraries: those of whose structures the

# `masaryk` 0.85, `mona` 0.81, `msdial` 0.80, `riken` 0.79, `drug_plus` 0.78, `massbank` 0.63; left out: `gnps` 0.37,
# `spectraverse` 0.21, `pluskal_ms2` 0.17, `enveda-180` 0.0003. The rule was set before the count and nothing was
# read under it first. The file names a spectrum's source and no finer library, so a source that mixes
# natural-product libraries with others (`gnps`) is in or out as a whole.
NATURAL_PRODUCT_SOURCES = ("enveda-np-examples", "masaryk", "mona", "msdial", "riken", "drug_plus", "massbank")


class AnalogMaxConfig(FrozenModel):
    """The max forms' settings (the module's text)."""

    # Hits a spectrum taken from the spectrum index: the rescoring's own 1,000 (`HitRescoringConfig.searched`), so
    # the max forms search no further than the analog evidence does.
    hits: int = Field(default=1000, ge=1)
    # The molecule's analogs: distinct structures, the most similar first.
    analogs: int = Field(default=100, ge=1)
    # `analog_max_product` is the largest `tan x sim^power`: a high power lets only the nearest analogs speak.
    product_power: float = Field(default=4.0, gt=0)
    # An analog this close to the molecule's neutral mass, in Da, is of the molecule's own mass.
    isomer_tolerance_da: float = Field(default=0.01, gt=0)
    natural_product_sources: tuple[str, ...] = NATURAL_PRODUCT_SOURCES

    def shared_hit_depth(self, rescoring: HitRescoringConfig | None, analog_hits: int) -> int:
        """How many hits to share while keeping the same binned search cutoff for each reader."""
        if rescoring is None or rescoring.similarity != HitSimilarity.MODIFIED_COSINE:
            raise ValueError("analog_max needs one modified-cosine rescored binned index")
        depth = max(self.hits, analog_hits)
        if depth > rescoring.searched:
            raise ValueError("analog_max and analog generator hits must fit in analogs.rescoring.searched")
        return depth


class MoleculeAnalogs(FrozenModel):
    """A molecule's analogs in the three sets the columns read, each a tuple of (SMILES, similarity), the most
    similar first, at most `AnalogMaxConfig.analogs`."""

    every: tuple[tuple[str, float], ...] = ()
    own_mass: tuple[tuple[str, float], ...] = ()
    natural_product: tuple[tuple[str, float], ...] = ()


class AnalogMaxEvidence:
    """A molecule's analogs for the max forms, and each candidate's columns from them."""

    def __init__(
        self,
        spectrum_index: BaseSpectrumIndex,
        structure_fingerprinter: StructureFingerprinter,
        library_structure_keys: np.ndarray,
        library_smiles: Mapping[str, str],
        natural_product_rows: np.ndarray,
        config: AnalogMaxConfig,
    ):
        if len(natural_product_rows) != len(library_structure_keys):
            raise ValueError("the natural-product flags are one a library spectrum, as the structure keys")
        # The analog generator's own index, so that both read one search of a spectrum.
        self.spectrum_index = spectrum_index
        self.structure_fingerprinter = structure_fingerprinter
        # The structure key of each library spectrum, by file position, and each library structure's SMILES.
        self.library_structure_keys = library_structure_keys
        self.library_smiles = library_smiles
        # Whether each library spectrum's source is a natural-product library, by file position.
        self.natural_product_rows = np.asarray(natural_product_rows, dtype=bool)
        self.config = config
        # A library structure's exact mass, computed when a hit first names it; None for one RDKit can't read.
        self._masses: dict[str, float | None] = {}

    def analogs(self, spectra: Sequence[Spectrum], neutral_mass: float | None) -> MoleculeAnalogs:
        """The molecule's analogs: over `spectra`'s hits, each library structure's best similarity, and the most
        similar structures of each set. `neutral_mass` is the molecule's, in Da; None (no spectrum of a known
        adduct) leaves the set of its own mass empty."""
        return self.analogs_from_hits(
            (self.spectrum_index.search(spectrum, self.config.hits) for spectrum in spectra), neutral_mass
        )

    def analogs_from_hits(self, matches: Iterable[SpectrumHits], neutral_mass: float | None) -> MoleculeAnalogs:
        """The molecule's analogs from the rescored hits already found for its spectra."""
        # A structure's best hit: its similarity and that hit's file position.
        best: dict[str, tuple[float, int]] = {}
        best_natural: dict[str, tuple[float, int]] = {}
        for hits in matches:
            keys = self.library_structure_keys[hits.rows]
            natural = self.natural_product_rows[hits.rows]
            for key, row, similarity, is_natural in zip(keys, hits.rows, hits.similarities, natural, strict=True):
                key = str(key)
                if key not in self.library_smiles:
                    continue
                hit = (float(similarity), int(row))
                if _better(hit, best.get(key)):
                    best[key] = hit
                if is_natural and _better(hit, best_natural.get(key)):
                    best_natural[key] = hit
        own_mass = {key: hit for key, hit in best.items() if self._is_own_mass(key, neutral_mass)}
        return MoleculeAnalogs(
            every=self._most_similar(best),
            own_mass=self._most_similar(own_mass),
            natural_product=self._most_similar(best_natural),
        )

    def columns(self, analogs: MoleculeAnalogs, candidate_smiles: Sequence[str]) -> dict[str, np.ndarray] | None:
        """Each of `ANALOG_MAX_FIELDS` for each of `candidate_smiles`, one array a column in the candidates' order;
        None for a molecule without an analog. A candidate RDKit can't read is 0 alike every analog."""
        if not analogs.every:
            return None
        # One Tanimoto a candidate and analog, whatever sets the analog is in: the three sets share most of theirs.
        every_analog = list(
            dict.fromkeys(smiles for smiles, _ in (*analogs.every, *analogs.own_mass, *analogs.natural_product))
        )
        place = {smiles: position for position, smiles in enumerate(every_analog)}
        tanimoto = self.structure_fingerprinter.similarities(candidate_smiles, every_analog)

        def reductions(chosen: Sequence[tuple[str, float]], power: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Over `chosen` (best first): the largest `tan x sim^power`, the largest `tan`, and `tan` to the
            first; zeros without an analog."""
            if not chosen:
                return (np.zeros(len(candidate_smiles)),) * 3
            likeness = tanimoto[:, [place[smiles] for smiles, _ in chosen]]
            similarities = np.array([similarity for _, similarity in chosen], dtype=np.float64)
            return (likeness * similarities**power).max(axis=1), likeness.max(axis=1), likeness[:, 0].copy()

        product, largest, best = reductions(analogs.every, self.config.product_power)
        isomer_product, _, _ = reductions(analogs.own_mass, 1.0)
        natural_product, natural_largest, _ = reductions(analogs.natural_product, self.config.product_power)
        return {
            ANALOG_MAX_PRODUCT: product,
            ANALOG_MAX_TANIMOTO: largest,
            ANALOG_BEST_TANIMOTO: best,
            ANALOG_ISOMER_PRODUCT: isomer_product,
            ANALOG_NP_MAX_PRODUCT: natural_product,
            ANALOG_NP_MAX_TANIMOTO: natural_largest,
        }

    def _most_similar(self, best: Mapping[str, tuple[float, int]]) -> tuple[tuple[str, float], ...]:
        """The `analogs` structures of highest similarity, as (SMILES, similarity); equal similarities by file
        position, as the hits themselves are ordered (`RescoredSpectrumIndex`)."""
        ordered = sorted(best.items(), key=lambda item: (-item[1][0], item[1][1]))[: self.config.analogs]
        return tuple((self.library_smiles[key], similarity) for key, (similarity, _) in ordered)

    def _is_own_mass(self, key: str, neutral_mass: float | None) -> bool:
        if neutral_mass is None:
            return False
        if key not in self._masses:
            self._masses[key] = exact_mass(self.library_smiles[key])
        mass = self._masses[key]
        return mass is not None and abs(mass - neutral_mass) <= self.config.isomer_tolerance_da


def _better(hit: tuple[float, int], held: tuple[float, int] | None) -> bool:
    """Whether `hit` (similarity, file position) is a structure's best so far: more similar, or as similar and
    earlier in the file."""
    return held is None or hit[0] > held[0] or (hit[0] == held[0] and hit[1] < held[1])


def natural_product_rows(library_sources: Sequence[str] | np.ndarray, sources: Sequence[str]) -> np.ndarray:
    """Whether each library spectrum's source (the training file's `ingest_lib`, by file position) is one of
    `sources`."""
    return np.isin(np.asarray(library_sources, dtype=object), list(sources))
