"""Model metadata shared by private fits and their serving copies."""

import json
from pathlib import Path
from typing import Any

SERVING_ONLY = "serving_only"


def read_model_metadata(path: Path, *, allow_serving_only: bool = False) -> dict[str, Any]:
    fields = json.loads(path.read_text(encoding="utf-8"))
    if SERVING_ONLY in fields:
        if fields.pop(SERVING_ONLY) is not True:
            raise ValueError(f"{path} has an invalid serving-only marker")
        if not allow_serving_only:
            raise ValueError(f"{path} is serving-only. Use the private model with its exposure roster for validation.")
    return fields
