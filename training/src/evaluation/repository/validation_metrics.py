"""Save per-split validation measures beside the training artifacts."""

import json
from pathlib import Path


class ValidationMetrics:
    def __init__(self, path: Path):
        self.path = path

    def record(self, measurements):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            for row in measurements:
                stream.write(json.dumps(row.model_dump(mode="json")) + "\n")
