"""Exact candidate identity lookup in the pinned natural-product source catalog."""

from pathlib import Path

import numpy as np

from src.common.content_hash import file_sha256

NATURAL_SOURCE_INDEX_FILE = Path("external/natural-product-candidate-keys-v1.npz")
NATURAL_SOURCE_INDEX_SHA256 = "1ab4525bb478386ccd8f863c75a8b5b846bddbd295afa9092ee9f61ca6014e20"


class NaturalSourceIndex:
    def __init__(self, canonical_keys: frozenset[str], deposited_keys: frozenset[str]):
        self.canonical_keys = canonical_keys
        self.deposited_keys = deposited_keys

    @classmethod
    def load(cls, data_dir: Path):
        path = data_dir / NATURAL_SOURCE_INDEX_FILE
        if file_sha256(path) != NATURAL_SOURCE_INDEX_SHA256:
            raise ValueError(f"Natural-product key index checksum differs for {path}")
        with np.load(path, allow_pickle=False) as archive:
            return cls(frozenset(archive["canonical"].tolist()), frozenset(archive["deposited"].tolist()))

    def contains_deposited(self, deposited_key: str) -> bool:
        return deposited_key in self.deposited_keys

    def contains(self, deposited_key: str, canonical_key: str) -> bool:
        return self.contains_deposited(deposited_key) or canonical_key in self.canonical_keys
