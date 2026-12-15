"""Stage inference assets without the private rosters that protect local scoring."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.candidates.repository.selector_rank_correction_repository import RANK_CORRECTIONS_DIRECTORY
from src.candidates.repository.table_ranker_repository import TABLE_RANKERS_DIRECTORY, TableRankerRepository
from src.common.serving_model_metadata import SERVING_ONLY, read_model_metadata
from src.pipeline.submission.dataset_files import place


def export_serving_model(source_data_dir: Path, output_data_dir: Path, relative_asset: Path) -> bool:
    """Write a complete model asset at the same path under a distinct data view if its metadata has an exposure roster.

    The served config is hashed with its marker. Learned fields and booster files keep their original values.
    Return False when the caller can stage the original asset.
    """
    if relative_asset.is_absolute() or ".." in relative_asset.parts:
        raise ValueError(f"Model asset path must be relative to the data directory: {relative_asset}")
    if source_data_dir.resolve() == output_data_dir.resolve():
        raise ValueError("A serving model export needs a distinct output data directory")
    source = source_data_dir / relative_asset
    is_table_ranker = relative_asset.parent == TABLE_RANKERS_DIRECTORY
    if is_table_ranker:
        metadata, *boosters = TableRankerRepository(source_data_dir).files(relative_asset.name)
        roster = "fitted_structures"
    elif relative_asset.parent == RANK_CORRECTIONS_DIRECTORY and relative_asset.suffix == ".json":
        metadata, boosters = source, []
        roster = "training_keys"
    else:
        return False

    fields = read_model_metadata(metadata, allow_serving_only=True)
    identities = fields.get(roster, [])
    if not isinstance(identities, list) or not all(isinstance(key, str) for key in identities):
        raise ValueError(f"{metadata} has an invalid exposure roster")
    if not identities:
        return False
    fields[roster] = []
    fields[SERVING_ONLY] = True
    destination = output_data_dir / relative_asset
    if destination.exists():
        raise FileExistsError(f"Serving model already staged at {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / relative_asset.name
        staged_metadata = staged
        if is_table_ranker:
            staged.mkdir()
            for booster in boosters:
                place(booster, staged / booster.name)
            staged_metadata = staged / metadata.name
        staged_metadata.write_text(json.dumps(fields, indent=1) + "\n", encoding="utf-8")
        staged.rename(destination)
    return True
