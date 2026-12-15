"""Natural-product structure scores from the expanded fragnet and learned fragment intensities."""

from pathlib import Path
from typing import Annotated, Literal

import lightgbm as lgb
import numpy as np
from pydantic import Field, FiniteFloat, model_validator

from src.chem.fingerprint import StructureFingerprinter
from src.chem.formula import formula_slots
from src.common.content_hash import content_sha256, file_sha256
from src.common.datamodels import FrozenModel
from src.public_stack.expanded_fragnet import expanded_columns, expanded_features
from src.public_stack.fragment_intensities import BITS, combined, forward_scores
from src.public_stack.natural_fragnet_rich import CHANNEL_FILES, NaturalChannels, combined_score
from src.public_stack.released_fragnet import ReleasedFragnet

NATURAL_DIR = Path("models/fragnet/natural-v1")
BASE_FILES = ("expanded.txt", "forward.npz")
CALIBRATED_DIR = NATURAL_DIR.with_name("natural-calibrated-v1")
RICH_DIR = NATURAL_DIR.with_name("natural-rich-v1")
RICH_FILES = ("inverse.npz", "prior.npz", "roundtrip.pt")
NATURAL_MANIFEST = "manifest.json"
RICH_MANIFEST = NATURAL_MANIFEST
RICH_RECIPE_SHA256 = "dc764ef5cdd40faf18f472d0ed1fb932d83368bd00e296712bd22c4abf5fe3ef"
CALIBRATED_RECIPE_SHA256 = "14504fcea12f9325157be7a87c14beaf89a43681d28c3624bf2520ffe761c138"
NATURAL_FIT_DIR = Path("validation/fragment-studies/natural-fragnet-v1")
NaturalFragnetVersion = Literal["natural-v1", "natural-calibrated-v1", "natural-rich-v1"]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class NaturalFragnetRecipe(FrozenModel):
    columns: tuple[str, ...]
    weights: tuple[FiniteFloat, ...]

    @property
    def active_channels(self) -> tuple[str, ...]:
        return tuple(
            name for name, weight in zip(self.columns, self.weights, strict=True) if weight and name in CHANNEL_FILES
        )


class NaturalFittedRelease(FrozenModel):
    recipe: NaturalFragnetRecipe
    base_files: dict[str, Digest]
    fit_receipt_sha256: Digest

    def verify(self, recipe_digest, data_dir, extra_files=()):
        if content_sha256(self.recipe.model_dump(mode="json")) != recipe_digest:
            raise ValueError("Unexpected frozen natural-product recipe")
        if set(self.base_files) != set(BASE_FILES):
            raise ValueError("Unexpected natural-product base model files")
        for folder, hashes in ((NATURAL_DIR, self.base_files), *extra_files):
            for name, digest in hashes.items():
                path = data_dir / folder / name
                if file_sha256(path) != digest:
                    raise ValueError(f"Natural-product release checksum differs for {path}")


class NaturalRichRelease(NaturalFittedRelease):
    version: Literal["natural-rich-v1"]
    rich_files: dict[str, Digest]

    @model_validator(mode="after")
    def complete_files(self):
        active_files = {file for name in self.recipe.active_channels for file in CHANNEL_FILES[name]}
        if set(self.rich_files) != set(RICH_FILES) or active_files != set(RICH_FILES):
            raise ValueError("Unexpected natural-product rich model files")
        return self

    @classmethod
    def load(cls, data_dir: Path):
        release = cls.model_validate_json((data_dir / RICH_DIR / RICH_MANIFEST).read_text())
        release.verify(RICH_RECIPE_SHA256, data_dir, ((RICH_DIR, release.rich_files),))
        return release


class NaturalCatalogEvidence(FrozenModel):
    panel_sha256: Digest
    features_sha256: Digest
    result_sha256: Digest


class NaturalCalibratedRelease(NaturalFittedRelease):
    version: Literal["natural-calibrated-v1"]
    catalog_confirmation: NaturalCatalogEvidence

    @classmethod
    def load(cls, data_dir: Path):
        release = cls.model_validate_json((data_dir / CALIBRATED_DIR / NATURAL_MANIFEST).read_text())
        release.verify(CALIBRATED_RECIPE_SHA256, data_dir)
        return release


def load_fitted_release(data_dir: Path, version: NaturalFragnetVersion):
    if version == "natural-calibrated-v1":
        return NaturalCalibratedRelease.load(data_dir)
    if version == "natural-rich-v1":
        return NaturalRichRelease.load(data_dir)
    raise ValueError(f"No fitted natural-product fragment model {version}")


def natural_files(version: NaturalFragnetVersion) -> tuple[Path, ...]:
    base = tuple(NATURAL_DIR / name for name in BASE_FILES)
    if version == "natural-v1":
        return base
    if version == "natural-rich-v1":
        return base + tuple(RICH_DIR / name for name in (RICH_MANIFEST, *RICH_FILES))
    if version == "natural-calibrated-v1":
        return (*base, CALIBRATED_DIR / NATURAL_MANIFEST)
    raise ValueError(f"Unknown natural-product fragment model {version}")


def physical_record(s):
    return {
        "precursor_mz": s.precursor_mz,
        "adduct": s.adduct,
        "ms2_mzs": s.mzs,
        "ms2_normalized_intensities": s.intensities,
    }


class NaturalFragnet:
    def __init__(self, data_dir, version: NaturalFragnetVersion = "natural-v1"):
        self.recipe = None
        self.channels = None
        if version != "natural-v1":
            release = load_fitted_release(data_dir, version)
            self.recipe = release.recipe
            if isinstance(release, NaturalRichRelease):
                self.channels = NaturalChannels(data_dir / RICH_DIR, self.recipe.active_channels)
        self.core = ReleasedFragnet(data_dir)
        self.fp = StructureFingerprinter(size=BITS)
        self.expanded = lgb.Booster(model_file=str(data_dir / NATURAL_DIR / "expanded.txt"))
        with np.load(data_dir / NATURAL_DIR / "forward.npz", allow_pickle=False) as archive:
            self.forward = archive["weights"]
        if self.expanded.feature_name() != expanded_columns(self.core.fragment) or self.forward.shape != (
            2,
            BITS + 1,
            1024,
        ):
            raise ValueError("Invalid expanded natural-product fragnet release")

    def components(self, smiles, spectra):
        f = self.core.fragment
        prepared = self.core.prepared_scans(spectra)
        pk = f.peaks_of(prepared)
        ions = [s["adduct"] for s in prepared]
        if pk is not None and len(ions) != pk["S"]:
            ions = [s["adduct"] for s in prepared if f.peaks_of([s]) is not None]
        x = expanded_features(f, self.core.stage_a, self.core.record, pk, ions, smiles)
        valid = np.isfinite(x[:, :, 0])
        scores = np.full(valid.shape, np.nan)
        if valid.any():
            scores[valid] = self.expanded.predict(x[valid], num_threads=1)
        n = valid.sum(axis=1)
        head = np.divide(np.nansum(scores, axis=1), n, out=np.full(len(smiles), np.nan), where=n > 0)
        forward = (
            forward_scores(self.forward, self.fp, smiles, [physical_record(s) for s in spectra])
            if len(smiles)
            else np.empty(0)
        )
        return {"expanded": head, "forward": forward}

    def scores(self, smiles, spectra):
        values = self.components(smiles, spectra)
        if self.recipe is None:
            return combined(values["expanded"], values["forward"], formula_slots(smiles))
        if self.channels is not None:
            values.update(self.channels.scores(smiles, spectra, self.fp))
        for column, weight in zip(self.recipe.columns, self.recipe.weights, strict=True):
            if not weight:
                values[column] = np.zeros(len(smiles))
        return combined_score(smiles, values, self.recipe.columns, self.recipe.weights)
