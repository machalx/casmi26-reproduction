"""Structural family and neutral-mass index for building private evaluation panels (0041)."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolHash

from src.candidates.structure_table import EXACT_MASS
from src.chem.connectivity_key import CONNECTIVITY_KEY_VERSION
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY


def structure_features(smiles: str) -> tuple[str | None, float | None]:
    """Generic ring-linker skeleton, or the entire anonymous topology for an acyclic molecule."""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0 or len(Chem.GetMolFrags(mol)) != 1:
            return None, None
        topology = rdMolHash.MolHash(mol, rdMolHash.HashFunction.AnonymousGraph)
        anonymous = Chem.MolFromSmiles(topology)
        if anonymous is None:
            return None, None
        rings = Chem.MolToSmiles(Chem.MurckoDecompose(anonymous))
        family = "ring:" + rings if rings else "acyclic:" + topology
        return family, Descriptors.ExactMolWt(mol)


def _features_for_chunk(smiles: list[str]) -> list[tuple[str | None, float | None]]:
    return [structure_features(item) for item in smiles]


def index_structures(train: Path, core: Path, workers: int) -> pd.DataFrame:
    """Preserve provenance of each deposited key in the two databases before assigning any roles."""
    from_train = pq.read_table(train, columns=[STRUCTURE_KEY, SMILES]).to_pandas()
    from_train = from_train.drop_duplicates([STRUCTURE_KEY, SMILES]).assign(in_train=True, in_core=False)
    from_core = pq.read_table(core, columns=[STRUCTURE_KEY, SMILES]).to_pandas().assign(in_train=False, in_core=True)
    union = pd.concat([from_train, from_core], ignore_index=True)
    # Keep every representation. Stereochemical variants often share a deposited key.
    union = union.groupby([STRUCTURE_KEY, SMILES], as_index=False, sort=True)[["in_train", "in_core"]].any()
    strings = union[SMILES].tolist()
    chunks = [strings[start : start + 512] for start in range(0, len(strings), 512)]
    if workers == 1:
        results = [_features_for_chunk(chunk) for chunk in chunks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_features_for_chunk, chunks))
    flattened = [pair for chunk in results for pair in chunk]
    union[["family", EXACT_MASS]] = pd.DataFrame(flattened, index=union.index)
    return union


def _key_chunk(strings: list[str]) -> list[str | None]:
    from src.chem.connectivity_key import ConnectivityKeyer

    keyer = ConnectivityKeyer(cache_size=0)
    return [keyer.key(s) for s in strings]


def cached_candidate_keys(panel: Path, workers: int = 3) -> dict[str, str | None]:
    """Amortize competition tautomer canonicalization across challengers, including valid cached misses."""
    import json
    from tempfile import TemporaryDirectory

    from src.common.content_hash import file_sha256

    inputs = panel / "candidates.parquet"
    key = file_sha256(inputs)
    # The RDKit release and the way the key is computed: a cache of keys computed otherwise is another cache.
    version = f"{rdBase.rdkitVersion}-key{CONNECTIVITY_KEY_VERSION}"
    cache = panel.parent / "scorer-cache" / f"{key}-{version}"
    cache.parent.mkdir(exist_ok=True)
    if not cache.exists():
        smiles = sorted(pq.read_table(inputs, columns=[SMILES]).column(0).unique().to_pylist())
        chunks = [smiles[i : i + 128] for i in range(0, len(smiles), 128)]
        if workers == 1:
            result = [_key_chunk(c) for c in chunks]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                result = list(pool.map(_key_chunk, chunks))
        with TemporaryDirectory(dir=cache.parent) as temp:
            out = Path(temp) / "cache"
            out.mkdir()
            frame = pd.DataFrame({SMILES: smiles, "scorer_key": [s for c in result for s in c]})
            frame.to_parquet(out / "keys.parquet", index=False)
            (out / "manifest.json").write_text(
                json.dumps({"candidates": key, "rdkit": version, "output": file_sha256(out / "keys.parquet")})
            )
            try:
                out.rename(cache)
            except OSError:
                if not cache.is_dir():
                    raise
    meta = json.loads((cache / "manifest.json").read_text())
    if meta != {"candidates": key, "rdkit": version, "output": file_sha256(cache / "keys.parquet")}:
        raise ValueError("candidate-key cache fingerprint mismatch")
    frame = pd.read_parquet(cache / "keys.parquet")
    keys = frame.scorer_key.to_numpy(dtype=object, na_value=None)
    return dict(zip(frame[SMILES], keys, strict=True))


class CandidateKeyer:
    """Exact competition scorer keys for the structures in a single frozen pool."""

    def __init__(self, keys: dict[str, str | None]):
        self._keys = keys

    def key(self, smiles: str) -> str | None:
        return self._keys[smiles]
