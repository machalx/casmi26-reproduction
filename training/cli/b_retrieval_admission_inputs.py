"""CASMI b retrieval admission inputs."""

import json

import pandas as pd

from src.common.content_hash import file_sha256


def signed_table(folder, filename, receipt, **kwargs):
    manifest = json.loads((folder / receipt).read_text())
    path = folder / filename
    if file_sha256(path) != manifest["files"][filename]:
        raise ValueError(f"Trace bytes changed: {path}")
    return pd.read_parquet(path, **kwargs)
