"""CASMI b direct fixed25."""

import json

import pandas as pd

from src.common.content_hash import file_sha256


def read_packet(folder, name, manifest="manifest.json"):
    expected = json.loads((folder / manifest).read_text())["files"][name]
    if file_sha256(folder / name) != expected:
        raise ValueError(f"{name}: file differs from its manifest")
    return pd.read_parquet(folder / name)
