"""A fitted top-25 selector correction and the identities used to fit it, in one private model file."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import lightgbm as lgb

from src.candidates.datamodels import SeparationKind
from src.candidates.selector_rank_correction import EVIDENCE_SETS, feature_columns_for
from src.candidates.wide_v4_features import WideV4CompositeSpec
from src.candidates.wide_v5_features import WideV5CompositeSpec
from src.candidates.wide_v6_arbitrator import WideV6ArbitratorSpec
from src.common.content_hash import file_sha256
from src.common.datamodels import FrozenModel
from src.common.serving_model_metadata import read_model_metadata

RANK_CORRECTIONS_DIRECTORY = Path("models") / "rank_correction"


class FittedRankCorrection(FrozenModel):
    version: Literal[1] = 1
    training_keys: tuple[str, ...]
    booster: str
    # Which scores the model reads (`EVIDENCE_SETS`): `s61` for S61's four, and for every file stored before the
    # field (it is left out of such a file, and of a new one that reads S61's four, so their hashes hold).
    evidence_set: Literal[
        "s61", "wide", "wide-v2", "wide-v2-nolib", "wide-v3", "wide-v4", "wide-v4.5", "wide-v5", "wide-v6"
    ] = "s61"

    boosters: tuple[str, ...] | None = None
    # What `fingerprint_separation_score` held in the tables it was fitted on (`separation_provenance`): None for a
    # `pt-fp` network's separation score, left out of such a file so that its hash holds; `native` for a native
    # release's fit. A profile whose block computes the other kind is refused.
    separation_kind: SeparationKind | None = None
    # Number of distinct eligible candidates the correction contests (`DEPTH = 25` by default, `50` for `wide-v3`

    shortlist_depth: int = 25

    composite: WideV4CompositeSpec | None = None

    composite_v5: WideV5CompositeSpec | None = None

    wide_v6: WideV6ArbitratorSpec | None = None

    @property
    def evidence(self) -> tuple[str, ...]:
        return EVIDENCE_SETS[self.evidence_set]

    def _expected_booster_columns(self) -> tuple[str, ...]:
        if self.wide_v6 is not None:
            return tuple(self.wide_v6.arm_r_members[0].columns)
        if self.composite_v5 is not None:
            return tuple(self.composite_v5.members[0].columns)
        return feature_columns_for(self.evidence_set)

    def model(self) -> lgb.Booster:
        model = lgb.Booster(model_str=self.booster)
        if tuple(model.feature_name()) != self._expected_booster_columns():
            raise ValueError("The rank correction was fitted on different candidate features")
        return model

    def models(self) -> tuple[lgb.Booster, ...]:
        if not self.boosters:
            return (self.model(),)
        expected = self._expected_booster_columns()
        loaded = tuple(lgb.Booster(model_str=text) for text in self.boosters)
        for model in loaded:
            if tuple(model.feature_name()) != expected:
                raise ValueError("A bagged rank correction was fitted on different candidate features")
        return loaded


class SelectorRankCorrectionRepository:
    def __init__(self, data: Path):
        self.directory = data / RANK_CORRECTIONS_DIRECTORY

    def path(self, name: str) -> Path:
        return self.directory / f"{name}.json"

    def content_hash(self, name: str) -> str:
        return file_sha256(self.path(name))

    def save(self, name: str, fitted: FittedRankCorrection) -> Path:
        self.directory.mkdir(exist_ok=True, parents=True)
        path = self.path(name)
        # A file of S61's four scores is written as before the field `evidence_set`, so its content and hash hold.
        left_out = (
            ({"evidence_set"} if fitted.evidence_set == "s61" else set())
            | ({"boosters"} if fitted.boosters is None else set())
            | ({"separation_kind"} if fitted.separation_kind is None else set())
            | ({"shortlist_depth"} if fitted.shortlist_depth == 25 else set())
            | ({"composite"} if fitted.composite is None else set())
            | ({"composite_v5"} if fitted.composite_v5 is None else set())
            | ({"wide_v6"} if fitted.wide_v6 is None else set())
        )
        data = fitted.model_dump_json(exclude=left_out or None) + "\n"
        # A concurrent refit cannot replace the file another profile fingerprint already names.
        with NamedTemporaryFile(dir=self.directory, mode="w", encoding="utf-8") as output:
            output.write(data)
            output.flush()
            try:
                os.link(output.name, path)
            except FileExistsError:
                if path.read_text(encoding="utf-8") != data:
                    raise FileExistsError(f"A different selector rank correction is already saved as {name}") from None
        return path

    def load(self, name: str, *, allow_serving_only: bool = False) -> FittedRankCorrection:
        fields = read_model_metadata(self.path(name), allow_serving_only=allow_serving_only)
        return FittedRankCorrection.model_validate(fields)
