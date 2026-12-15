
import json
from collections.abc import Mapping
from pathlib import Path

from src.public_stack.datamodels import SecondEngineList

SECOND_ENGINE_LISTS_FILE = "eng_lists.json"


class SecondEngineListRepository:
    """Reads and writes one file of second-engine lists. It owns the file's field names."""

    def __init__(self, path: Path):
        self.path = path

    def exists(self) -> bool:
        return self.path.is_file()

    def read(self) -> dict[str, SecondEngineList]:
        """Every molecule's list, in the file's order."""
        stored = json.loads(self.path.read_text(encoding="utf-8"))
        return {
            molecule_id: SecondEngineList(
                molecule_id=molecule_id, smiles=tuple(record["smiles"]), keys=tuple(record["keys"])
            )
            for molecule_id, record in stored.items()
        }

    def write(self, lists: Mapping[str, SecondEngineList]) -> None:
        records = {
            molecule_id: {"smiles": list(made.smiles), "keys": list(made.keys)} for molecule_id, made in lists.items()
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(records), encoding="utf-8")
