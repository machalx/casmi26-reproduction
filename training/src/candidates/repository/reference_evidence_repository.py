
from pathlib import Path

from src.candidates.datamodels import FittedReferenceEvidence, ReferenceEvidenceExposure
from src.common.content_hash import file_sha256

REFERENCE_EVIDENCE_DIRECTORY = Path("models") / "reference-evidence"


class ReferenceEvidenceRepository:
    """Saves and loads fitted reference evidence by name, in `data_dir/models/reference-evidence/NAME.json`. A name
    is written once: a column or a run that read it names it."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / REFERENCE_EVIDENCE_DIRECTORY

    def path(self, name: str) -> Path:
        return self.directory / f"{name}.json"

    def exists(self, name: str) -> bool:
        return self.path(name).exists()

    def content_hash(self, name: str) -> str:
        return file_sha256(self.path(name))

    def save(self, name: str, fitted: FittedReferenceEvidence) -> Path:
        if self.exists(name):
            raise FileExistsError(f"the reference evidence {name!r} exists in {self.directory}: a name is written once")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path(name).write_text(fitted.model_dump_json(indent=1) + "\n", encoding="utf-8")
        return self.path(name)

    def fitted_on_everything(self, name: str) -> bool:
        """Whether the model `name` saw every molecule (Kaggle only); False when there is no such model."""
        if not self.exists(name):
            return False
        return self._read(name).exposure == ReferenceEvidenceExposure.EVERYTHING

    def load(self, name: str, local_scoring: bool = False) -> FittedReferenceEvidence:
        """The model `name`. With `local_scoring`, one fitted on everything is refused: it has seen the molecules a
        local reading is made on. Raises FileNotFoundError when it wasn't fitted, ValueError when it is refused."""
        if not self.exists(name):
            raise FileNotFoundError(f"no reference evidence {name!r} in {self.directory}: run reference-evidence fit")
        fitted = self._read(name)
        if local_scoring and fitted.exposure == ReferenceEvidenceExposure.EVERYTHING:
            raise ValueError(
                f"the reference evidence {name} was fitted on every molecule, the 250 and the tuning structures among "
                "them (reference-evidence fit --everything): read it on Kaggle only"
            )
        return fitted

    def _read(self, name: str) -> FittedReferenceEvidence:
        return FittedReferenceEvidence.model_validate_json(self.path(name).read_text(encoding="utf-8"))
