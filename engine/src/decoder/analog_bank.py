
import json
import logging
import multiprocessing
import warnings
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import ConfigDict
from rdkit import Chem, rdBase
from torch.nn import functional

from src.chem.adduct import TEST_ADDUCTS
from src.chem.connectivity_key import CONNECTIVITY_KEY_LENGTH, CONNECTIVITY_KEY_VERSION, ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.mass import exact_mass
from src.common.content_hash import file_sha256
from src.common.datamodels import FrozenModel
from src.decoder.base import BaseAnalogRetriever
from src.decoder.conditioning import ConditioningReader
from src.decoder.datamodels import AnalogBatch, AnalogStreamConfig, CatalogAnalogOverride
from src.decoder.structure_tokens import BUDGET_ELEMENTS, structure_description
from src.round_trip_encoder.formula_counts import FORMULA_COLUMNS, formula_counts
from src.round_trip_encoder.scorer import STRUCTURES_AT_A_TIME, RoundTripScorer

QUERY_BATCH_CUDA = 512
QUERY_BATCH_CPU = 64
SPECTRUM_CHUNK_CUDA = 524_288
SPECTRUM_CHUNK_CPU = 65_536
ENCODE_BATCH = 2048
CONNECTIVITY_CHUNK_SIZE = 256
logger = logging.getLogger(__name__)

CollapseMode = Literal["full", "adduct-mean", "conn-mean"]


def unpack_morgan_bits(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack big-endian `np.packbits` uint8 bytes `(..., ceil(bits/8))` to float32 0/1 bits `(..., bits)`."""
    masks = (1 << torch.arange(7, -1, -1, dtype=torch.uint8, device=packed.device)).view(
        *((1,) * (packed.ndim - 1)), 1, 8
    )
    unpacked = ((packed.unsqueeze(-1) & masks) != 0).reshape(*packed.shape[:-1], packed.shape[-1] * 8)
    return unpacked[..., :bits].float()


def _formula_worker(smiles_chunk: list[str]) -> tuple[np.ndarray, np.ndarray]:
    heavy = np.zeros((len(smiles_chunk), len(BUDGET_ELEMENTS) + 1), dtype=np.int16)
    hydrogens = np.zeros(len(smiles_chunk), dtype=np.int16)
    for row, smiles in enumerate(smiles_chunk):
        desc = structure_description(smiles)
        if desc is not None:
            heavy[row] = desc.heavy_atoms
            hydrogens[row] = desc.hydrogens
    return heavy, hydrogens


def formula_arrays_of(smiles: Sequence[str], workers: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Compute aligned `(heavy_atoms, hydrogens)` int16 arrays matching `structure_description`."""
    if not smiles:
        return np.zeros((0, len(BUDGET_ELEMENTS) + 1), dtype=np.int16), np.zeros(0, dtype=np.int16)
    if workers <= 1 or len(smiles) < 2000:
        return _formula_worker(list(smiles))
    chunk_size = max(1, (len(smiles) + workers - 1) // workers)
    chunks = [list(smiles[i : i + chunk_size]) for i in range(0, len(smiles), chunk_size)]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_formula_worker, chunks)
    return np.concatenate([h for h, _ in parts]), np.concatenate([y for _, y in parts])


def _morgan_and_formula_worker(
    args: tuple[list[str], int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    smiles_chunk, radius, bits = args
    fingerprinter = StructureFingerprinter(radius=radius, size=bits, cache_size=0)
    packed = np.packbits(fingerprinter.bits(smiles_chunk), axis=1)
    heavy, hydrogens = _formula_worker(smiles_chunk)
    masses = np.array([exact_mass(s) or 0.0 for s in smiles_chunk], dtype=np.float64)
    return packed, heavy, hydrogens, masses


def structure_metadata_arrays(
    smiles: Sequence[str],
    *,
    fingerprint_bits: int,
    fingerprint_radius: int,
    workers: int = 1,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Morgan bits, `(heavy_atoms, hydrogens)`, and exact neutral masses with multi-worker parallelism."""
    if not smiles:
        empty_bits = np.zeros((0, (fingerprint_bits + 7) // 8), dtype=np.uint8) if fingerprint_bits > 0 else None
        return (
            empty_bits,
            np.zeros((0, len(BUDGET_ELEMENTS) + 1), dtype=np.int16),
            np.zeros(0, dtype=np.int16),
            np.zeros(0, dtype=np.float64),
        )
    if fingerprint_bits <= 0:
        heavy, hydrogens = formula_arrays_of(smiles, workers)
        masses = np.array([exact_mass(s) or 0.0 for s in smiles], dtype=np.float64)
        return None, heavy, hydrogens, masses
    if workers <= 1 or len(smiles) < 2000:
        return _morgan_and_formula_worker((list(smiles), fingerprint_radius, fingerprint_bits))
    chunk_size = max(1, (len(smiles) + workers - 1) // workers)
    tasks = [
        (list(smiles[i : i + chunk_size]), fingerprint_radius, fingerprint_bits)
        for i in range(0, len(smiles), chunk_size)
    ]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_morgan_and_formula_worker, tasks)
    return (
        np.concatenate([p for p, _, _, _ in parts]),
        np.concatenate([h for _, h, _, _ in parts]),
        np.concatenate([y for _, _, y, _ in parts]),
        np.concatenate([m for _, _, _, m in parts]),
    )


def _rte_inputs_worker(
    args: tuple[list[str], int, int],
) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
    smiles_chunk, radius, size = args
    fingerprinter = StructureFingerprinter(radius=radius, size=size, cache_size=0)
    on_bits, formulas = fingerprinter.on_bits_and_formulas(smiles_chunk)
    counts = [formula_counts(formula) if formula is not None else None for formula in formulas]
    return on_bits, counts


def parallel_structure_vectors(
    scorer: RoundTripScorer,
    smiles: Sequence[str],
    workers: int = 1,
) -> np.ndarray:
    """Compute RTE structure embeddings `E_c` in parallel (`float16`, NaN rows zeroed), matching `RoundTripScorer`."""
    if not smiles:
        return np.zeros((0, scorer.network.config.embedding_size), dtype=np.float16)
    if workers <= 1 or len(smiles) < 2000 or scorer.network.config.fragment_input:
        vecs = scorer.structure_vectors(list(smiles)).float().cpu().numpy()
        return np.nan_to_num(vecs, nan=0.0).astype(np.float16)
    radius = scorer.structure_fingerprinter.radius
    size = scorer.structure_fingerprinter.size
    chunk_size = max(1, (len(smiles) + workers - 1) // workers)
    tasks = [(list(smiles[i : i + chunk_size]), radius, size) for i in range(0, len(smiles), chunk_size)]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_rte_inputs_worker, tasks)
    on_bits = [b for part_bits, _ in parts for b in part_bits]
    counts = [c for _, part_counts in parts for c in part_counts]
    vectors = torch.zeros(
        (len(smiles), scorer.network.config.embedding_size), dtype=torch.float32, device=scorer.device
    )
    readable = [i for i, (b, c) in enumerate(zip(on_bits, counts, strict=True)) if b is not None and c is not None]
    with torch.no_grad():
        for start in range(0, len(readable), STRUCTURES_AT_A_TIME):
            chosen = readable[start : start + STRUCTURES_AT_A_TIME]
            lengths = torch.as_tensor([len(on_bits[i]) for i in chosen], device=scorer.device)
            flat = torch.as_tensor(np.concatenate([on_bits[i] for i in chosen]).astype(np.int64), device=scorer.device)
            offsets = torch.zeros_like(lengths)
            offsets[1:] = lengths.cumsum(0)[:-1]
            formula = torch.as_tensor(
                np.stack([counts[i] for i in chosen]).reshape(-1, FORMULA_COLUMNS), device=scorer.device
            )
            vectors[torch.as_tensor(chosen, device=scorer.device)] = scorer.network.structure_side(
                flat, offsets, lengths, formula, None
            )
    return vectors.cpu().numpy().astype(np.float16)


def collapse_bank_vectors(
    vectors: np.ndarray,
    spectrum_structure: np.ndarray,
    spectrum_adduct_codes: np.ndarray | None,
    structure_connectivity: np.ndarray,
    representative_structure: np.ndarray,
    mode: CollapseMode,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse per-spectrum embeddings into mean unit vectors by connectivity key or `(connectivity_key, adduct)`."""
    if mode == "full" or len(vectors) == 0:
        return vectors, spectrum_structure
    spec_conn = structure_connectivity[spectrum_structure].astype(np.int64)
    if mode == "adduct-mean":
        if spectrum_adduct_codes is None:
            raise ValueError("adduct-mean collapse requires spectrum_adduct_codes")
        keys = spec_conn * 1024 + np.asarray(spectrum_adduct_codes, dtype=np.int64)
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        group_conn = (uniq_keys // 1024).astype(np.int32)
    elif mode == "conn-mean":
        uniq_keys, inv = np.unique(spec_conn, return_inverse=True)
        group_conn = uniq_keys.astype(np.int32)
    else:
        raise ValueError(f"unsupported collapse mode {mode!r}")
    summed = np.zeros((len(uniq_keys), vectors.shape[1]), dtype=np.float32)
    np.add.at(summed, inv, vectors.astype(np.float32))
    norms = np.linalg.norm(summed, axis=1, keepdims=True)
    normalized = np.divide(summed, np.maximum(norms, 1e-12)).astype(np.float16)
    return normalized, representative_structure[group_conn].astype(np.int32)


def _connectivity_index(
    connectivity_keys: np.ndarray,
    structure_keys: np.ndarray,
    spectrum_structure: np.ndarray,
    *,
    build_lookups: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int] | None, dict[str, int] | None]:
    unique_conn, struct_conn = np.unique(connectivity_keys, return_inverse=True)
    struct_conn = struct_conn.astype(np.int32)
    spec_conn = struct_conn[spectrum_structure]
    counts = np.bincount(spectrum_structure, minlength=len(structure_keys))
    if len(struct_conn):
        # Match deterministic argmax(counts) broken by smallest structure index in O(N log N).
        order = np.lexsort((np.arange(len(struct_conn)), -counts, struct_conn))
        sorted_conns = struct_conn[order]
        first = np.flatnonzero(np.concatenate([[True], sorted_conns[1:] != sorted_conns[:-1]]))
        representative = order[first].astype(np.int32)
    else:
        representative = np.zeros(0, dtype=np.int32)
    conn_of = {str(key): idx for idx, key in enumerate(unique_conn)} if build_lookups else None
    struct_of = {str(key): idx for idx, key in enumerate(structure_keys)} if build_lookups else None
    return unique_conn, struct_conn, spec_conn, representative, conn_of, struct_of


def _neutral_mass_constants(adducts: Sequence[str], device: torch.device) -> tuple[torch.Tensor, ...]:
    charges = torch.tensor([abs(TEST_ADDUCTS[a].charge) for a in adducts], dtype=torch.float64, device=device)
    shifts = torch.tensor([TEST_ADDUCTS[a].mass_shift for a in adducts], dtype=torch.float64, device=device)
    counts = torch.tensor([TEST_ADDUCTS[a].molecule_count for a in adducts], dtype=torch.float64, device=device)
    return charges, shifts, counts


_TORCH_TO_NP_DTYPE: dict[torch.dtype, np.dtype] = {
    torch.float16: np.dtype(np.float16),
    torch.float32: np.dtype(np.float32),
    torch.float64: np.dtype(np.float64),
    torch.uint8: np.dtype(np.uint8),
    torch.int16: np.dtype(np.int16),
    torch.int32: np.dtype(np.int32),
    torch.int64: np.dtype(np.int64),
}
_UPLOAD_CHUNK_BYTES = 32 * 1024 * 1024


def _as_dtype_view(arr: np.ndarray, dtype: object) -> np.ndarray:
    """Return `arr` without copying when its dtype already matches (preserving read-only `np.memmap` views)."""
    if isinstance(arr, np.ndarray):
        if dtype is str:
            if arr.dtype.kind == "U":
                return arr
        elif arr.dtype == np.dtype(dtype):
            return arr
    return np.asarray(arr, dtype=dtype)


def _tensor_from_array(arr: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Move `arr` onto `device` with `dtype` without forcing full-array CPU heap copies of large memmaps."""
    if device.type == "cpu":
        target_np = _TORCH_TO_NP_DTYPE.get(dtype)
        if isinstance(arr, np.ndarray) and target_np is not None and arr.dtype == target_np and arr.flags.c_contiguous:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                return torch.from_numpy(arr)
        return torch.as_tensor(np.array(arr, copy=True), device=device, dtype=dtype)
    if arr.size == 0:
        return torch.empty(arr.shape, dtype=dtype, device=device)
    out = torch.empty(arr.shape, dtype=dtype, device=device)
    if arr.ndim == 0:
        out.copy_(torch.as_tensor(arr.item(), dtype=dtype))
        return out
    row_bytes = max(int(np.prod(arr.shape[1:])) * max(arr.itemsize, out.element_size()), 1)
    chunk_rows = max(1, _UPLOAD_CHUNK_BYTES // row_bytes)
    for start in range(0, arr.shape[0], chunk_rows):
        end = min(start + chunk_rows, arr.shape[0])
        out[start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr[start:end])).to(device=device, dtype=dtype))
    return out


class AnalogBankData(FrozenModel):
    """In-memory arrays for Path 1 (measured) and optional Path 2 (NP E_c catalog) analog banks."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    manifest: dict
    spectrum_vectors: np.ndarray
    spectrum_structure: np.ndarray
    structure_keys: np.ndarray
    connectivity_keys: np.ndarray
    structure_smiles: np.ndarray | None = None
    exact_masses: np.ndarray
    heavy_atoms: np.ndarray | None = None
    hydrogens: np.ndarray | None = None
    morgan_packed: np.ndarray | None = None
    graph_vectors: np.ndarray | None = None
    unique_connectivity_keys: np.ndarray
    structure_connectivity: np.ndarray
    spectrum_connectivity: np.ndarray
    representative_structure: np.ndarray
    connectivity_id_of: dict[str, int]
    structure_id_of: dict[str, int]
    # Optional Path 2 unmeasured natural-product catalog indexed by RTE structure embedding E_c.
    catalog_vectors: np.ndarray | None = None
    catalog_structure_keys: np.ndarray | None = None
    catalog_connectivity_keys: np.ndarray | None = None
    catalog_smiles: np.ndarray | None = None
    catalog_exact_masses: np.ndarray | None = None
    catalog_heavy_atoms: np.ndarray | None = None
    catalog_hydrogens: np.ndarray | None = None
    catalog_morgan_packed: np.ndarray | None = None
    catalog_graph_vectors: np.ndarray | None = None
    catalog_unique_connectivity_keys: np.ndarray | None = None
    catalog_structure_connectivity: np.ndarray | None = None
    catalog_representative_structure: np.ndarray | None = None
    catalog_connectivity_id_of: dict[str, int] | None = None
    catalog_structure_id_of: dict[str, int] | None = None

    @classmethod
    def from_arrays(
        cls,
        manifest: dict,
        spectrum_vectors: np.ndarray,
        spectrum_structure: np.ndarray,
        structure_keys: np.ndarray,
        connectivity_keys: np.ndarray,
        structure_smiles: np.ndarray | None,
        exact_masses: np.ndarray,
        morgan_packed: np.ndarray | None = None,
        graph_vectors: np.ndarray | None = None,
        heavy_atoms: np.ndarray | None = None,
        hydrogens: np.ndarray | None = None,
        catalog_vectors: np.ndarray | None = None,
        catalog_structure_keys: np.ndarray | None = None,
        catalog_connectivity_keys: np.ndarray | None = None,
        catalog_smiles: np.ndarray | None = None,
        catalog_exact_masses: np.ndarray | None = None,
        catalog_heavy_atoms: np.ndarray | None = None,
        catalog_hydrogens: np.ndarray | None = None,
        catalog_morgan_packed: np.ndarray | None = None,
        catalog_graph_vectors: np.ndarray | None = None,
    ) -> "AnalogBankData":
        conn_array = _as_dtype_view(connectivity_keys, str)
        keys_array = _as_dtype_view(structure_keys, str)
        smiles_array = None if structure_smiles is None else _as_dtype_view(structure_smiles, str)
        spec_struct = _as_dtype_view(spectrum_structure, np.int32)
        unique_conn, struct_conn, spec_conn, representative, conn_of, struct_of = _connectivity_index(
            conn_array, keys_array, spec_struct
        )
        if heavy_atoms is None and smiles_array is not None and len(smiles_array) <= 5000:
            heavy_atoms, hydrogens = formula_arrays_of(smiles_array.tolist())

        cat_extra: dict = {}
        if catalog_vectors is not None:
            if catalog_structure_keys is None or catalog_connectivity_keys is None or catalog_exact_masses is None:
                raise ValueError("Path 2 catalog requires structure_keys, connectivity_keys, and exact_masses")
            cat_conn = _as_dtype_view(catalog_connectivity_keys, str)
            cat_keys = _as_dtype_view(catalog_structure_keys, str)
            cat_smiles = None if catalog_smiles is None else _as_dtype_view(catalog_smiles, str)
            cat_spec = np.arange(len(catalog_vectors), dtype=np.int32)
            # Skip building ~400k+ Python dict entries for Path-2 catalog at load time (~310 MB under `--parts 2`);
            # `_PathIndex` resolves connectivity IDs via O(log N) `np.searchsorted` on sorted `cu` and builds
            # `structure_id_of` lazily only when non-empty `excluded_structure_keys` are passed.
            cu, cs, _, crep, cc_of, cs_of = _connectivity_index(cat_conn, cat_keys, cat_spec, build_lookups=False)
            if catalog_heavy_atoms is None and cat_smiles is not None and len(cat_smiles) <= 5000:
                catalog_heavy_atoms, catalog_hydrogens = formula_arrays_of(cat_smiles.tolist())
            cat_extra = {
                "catalog_vectors": _as_dtype_view(catalog_vectors, np.float16),
                "catalog_structure_keys": cat_keys,
                "catalog_connectivity_keys": cat_conn,
                "catalog_smiles": cat_smiles,
                "catalog_exact_masses": _as_dtype_view(catalog_exact_masses, np.float64),
                "catalog_heavy_atoms": None
                if catalog_heavy_atoms is None
                else _as_dtype_view(catalog_heavy_atoms, np.int16),
                "catalog_hydrogens": None if catalog_hydrogens is None else _as_dtype_view(catalog_hydrogens, np.int16),
                "catalog_morgan_packed": None
                if catalog_morgan_packed is None
                else _as_dtype_view(catalog_morgan_packed, np.uint8),
                "catalog_graph_vectors": None
                if catalog_graph_vectors is None
                else _as_dtype_view(catalog_graph_vectors, np.float16),
                "catalog_unique_connectivity_keys": cu,
                "catalog_structure_connectivity": cs,
                "catalog_representative_structure": crep,
                "catalog_connectivity_id_of": cc_of,
                "catalog_structure_id_of": cs_of,
            }
        return cls(
            manifest=manifest,
            spectrum_vectors=_as_dtype_view(spectrum_vectors, np.float16),
            spectrum_structure=spec_struct,
            structure_keys=keys_array,
            connectivity_keys=conn_array,
            structure_smiles=smiles_array,
            exact_masses=_as_dtype_view(exact_masses, np.float64),
            heavy_atoms=None if heavy_atoms is None else _as_dtype_view(heavy_atoms, np.int16),
            hydrogens=None if hydrogens is None else _as_dtype_view(hydrogens, np.int16),
            morgan_packed=None if morgan_packed is None else _as_dtype_view(morgan_packed, np.uint8),
            graph_vectors=None if graph_vectors is None else _as_dtype_view(graph_vectors, np.float16),
            unique_connectivity_keys=unique_conn,
            structure_connectivity=struct_conn,
            spectrum_connectivity=spec_conn,
            representative_structure=representative,
            connectivity_id_of=conn_of,
            structure_id_of=struct_of,
            **cat_extra,
        )


def build_analog_bank(
    *,
    spectrum_mzs: np.ndarray,
    spectrum_intensities: np.ndarray,
    spectrum_precursor_mzs: np.ndarray,
    spectrum_adduct_codes: np.ndarray,
    spectrum_structure: np.ndarray,
    structure_keys: Sequence[str],
    connectivity_keys: Sequence[str],
    structure_smiles: Sequence[str],
    encoder: ConditioningReader,
    encoder_name: str,
    device: torch.device,
    adducts: Sequence[str],
    fingerprint_bits: int = 4096,
    fingerprint_radius: int = 2,
    graph_vectors: np.ndarray | None = None,
    graph_name: str | None = None,
    trained_on_everything: bool = False,
    collapse_mode: CollapseMode = "full",
    workers: int = 1,
    catalog_vectors: np.ndarray | None = None,
    catalog_structure_keys: Sequence[str] | None = None,
    catalog_connectivity_keys: Sequence[str] | None = None,
    catalog_smiles: Sequence[str] | None = None,
    catalog_graph_vectors: np.ndarray | None = None,
) -> AnalogBankData:
    """Build an `AnalogBankData` (Path 1 measured spectra + optional Path 2 NP `E_c` catalog)."""
    n_spec = len(spectrum_mzs)
    n_struct = len(structure_keys)
    vectors = np.zeros((n_spec, encoder.features), dtype=np.float16)
    with torch.no_grad():
        for start in range(0, n_spec, ENCODE_BATCH):
            end = min(start + ENCODE_BATCH, n_spec)
            z = encoder.read(
                torch.as_tensor(spectrum_mzs[start:end], device=device),
                torch.as_tensor(spectrum_intensities[start:end], device=device),
                torch.as_tensor(spectrum_precursor_mzs[start:end], device=device),
                torch.as_tensor(spectrum_adduct_codes[start:end], device=device, dtype=torch.long),
            ).float()
            vectors[start:end] = functional.normalize(z, dim=-1).cpu().numpy().astype(np.float16)

    morgan_packed, heavy_atoms, hydrogens, masses = structure_metadata_arrays(
        structure_smiles,
        fingerprint_bits=fingerprint_bits,
        fingerprint_radius=fingerprint_radius,
        workers=workers,
    )
    resolved_graph_vectors = None
    graph_dim = 0
    if graph_vectors is not None:
        resolved_graph_vectors = np.asarray(graph_vectors, dtype=np.float16)
        if resolved_graph_vectors.ndim != 2 or len(resolved_graph_vectors) != n_struct:
            raise ValueError(
                f"graph_vectors must have shape ({n_struct}, graph_dim), got {resolved_graph_vectors.shape}"
            )
        graph_dim = int(resolved_graph_vectors.shape[1])

    conn_array = np.asarray(connectivity_keys, dtype=str)
    keys_array = np.asarray(structure_keys, dtype=str)
    spec_struct = np.asarray(spectrum_structure, dtype=np.int32)
    _, struct_conn, _, representative, _, _ = _connectivity_index(conn_array, keys_array, spec_struct)
    vectors, spec_struct = collapse_bank_vectors(
        vectors, spec_struct, spectrum_adduct_codes, struct_conn, representative, collapse_mode
    )

    cat_kw: dict = {}
    catalog_count = 0
    if catalog_vectors is not None:
        if catalog_smiles is None or catalog_structure_keys is None or catalog_connectivity_keys is None:
            raise ValueError(
                "catalog_vectors requires catalog_smiles, catalog_structure_keys, catalog_connectivity_keys"
            )
        catalog_count = len(catalog_vectors)
        cat_morgan, cat_heavy, cat_hyd, cat_masses = structure_metadata_arrays(
            catalog_smiles,
            fingerprint_bits=fingerprint_bits,
            fingerprint_radius=fingerprint_radius,
            workers=workers,
        )
        cat_kw = {
            "catalog_vectors": catalog_vectors,
            "catalog_structure_keys": np.asarray(catalog_structure_keys, dtype=str),
            "catalog_connectivity_keys": np.asarray(catalog_connectivity_keys, dtype=str),
            "catalog_smiles": np.asarray(catalog_smiles, dtype=str),
            "catalog_exact_masses": cat_masses,
            "catalog_heavy_atoms": cat_heavy,
            "catalog_hydrogens": cat_hyd,
            "catalog_morgan_packed": cat_morgan,
            "catalog_graph_vectors": catalog_graph_vectors,
        }

    manifest = {
        "encoder_network": encoder_name,
        "graph_network": graph_name,
        "trained_on_everything": trained_on_everything,
        "collapse_mode": collapse_mode,
        "fingerprint_bits": fingerprint_bits,
        "fingerprint_radius": fingerprint_radius,
        "graph_dim": graph_dim,
        "adducts": list(adducts),
        "structure_count": n_struct,
        "spectrum_count": len(vectors),
        "raw_spectrum_count": n_spec,
        "catalog_count": catalog_count,
    }
    return AnalogBankData.from_arrays(
        manifest=manifest,
        spectrum_vectors=vectors,
        spectrum_structure=spec_struct,
        structure_keys=keys_array,
        connectivity_keys=conn_array,
        structure_smiles=np.asarray(structure_smiles, dtype=str),
        exact_masses=masses,
        heavy_atoms=heavy_atoms,
        hydrogens=hydrogens,
        morgan_packed=morgan_packed,
        graph_vectors=resolved_graph_vectors,
        **cat_kw,
    )


class _PathIndex:
    """Shared device tensors and exact cosine search over one analog path (measured or catalog E_c)."""

    def __init__(
        self,
        *,
        source_id: int,
        vectors: np.ndarray,
        connectivity: np.ndarray,
        representative_structure: np.ndarray,
        exact_masses: np.ndarray,
        heavy_atoms: np.ndarray | None,
        hydrogens: np.ndarray | None,
        morgan_packed: np.ndarray | None,
        graph_vectors: np.ndarray | None,
        unique_connectivity_keys: np.ndarray,
        structure_keys: np.ndarray,
        connectivity_keys: np.ndarray,
        structure_smiles: np.ndarray | None,
        structure_connectivity: np.ndarray,
        connectivity_id_of: dict[str, int] | None,
        structure_id_of: dict[str, int] | None,
        config: AnalogStreamConfig,
        device: torch.device,
        charges: torch.Tensor,
        mass_shifts: torch.Tensor,
        molecule_counts: torch.Tensor,
        excluded_structure_keys: frozenset[str],
        excluded_connectivity_keys: frozenset[str],
        shared_tensors: dict[str, torch.Tensor] | None = None,
    ):
        self.source_id = source_id
        self.config = config
        self.device = device
        self._charges = charges
        self._mass_shifts = mass_shifts
        self._molecule_counts = molecule_counts
        self.unique_connectivity_keys = unique_connectivity_keys
        self.structure_keys = structure_keys
        self.connectivity_keys = connectivity_keys
        self.structure_smiles = structure_smiles
        self.structure_connectivity = structure_connectivity
        self.connectivity_id_of = connectivity_id_of
        self.structure_id_of = structure_id_of

        if config.fingerprint_bits > 0 and morgan_packed is None:
            raise ValueError(f"path {source_id}: analog_stream requires Morgan bits, but none are stored")
        if config.graph_dim > 0 and (graph_vectors is None or graph_vectors.shape[1] != config.graph_dim):
            raise ValueError(f"path {source_id}: analog_stream requires {config.graph_dim}-dim graph vectors")
        if config.formula_deltas and (heavy_atoms is None or hydrogens is None):
            raise ValueError(f"path {source_id}: formula_deltas requires heavy_atoms and hydrogens in bank")

        conn_np = np.asarray(connectivity, dtype=np.int64)
        n_conn = len(unique_connectivity_keys)
        self._unique_conn_per_vector = (
            n_conn > 0
            and len(conn_np) == n_conn
            and bool(np.all((conn_np >= 0) & (conn_np < n_conn)))
            and int(np.bincount(conn_np, minlength=n_conn).max()) == 1
        )
        if shared_tensors is None:
            tensors: dict[str, torch.Tensor] = {
                "vectors": _tensor_from_array(vectors, device, torch.float16),
                "connectivity": _tensor_from_array(connectivity, device, torch.long),
                "representative_structure": _tensor_from_array(representative_structure, device, torch.long),
                "exact_masses": _tensor_from_array(exact_masses, device, torch.float64),
            }
            if self._unique_conn_per_vector and not np.array_equal(conn_np, np.arange(n_conn, dtype=conn_np.dtype)):
                vec_of_conn = torch.empty(n_conn, dtype=torch.long, device=device)
                vec_of_conn[tensors["connectivity"]] = torch.arange(n_conn, dtype=torch.long, device=device)
                tensors["vec_of_conn"] = vec_of_conn
            if morgan_packed is not None and config.fingerprint_bits > 0:
                tensors["morgan_packed"] = _tensor_from_array(morgan_packed, device, torch.uint8)
            if graph_vectors is not None and config.graph_dim > 0:
                tensors["graph_vectors"] = _tensor_from_array(graph_vectors, device, torch.float16)
            if heavy_atoms is not None and hydrogens is not None and config.formula_deltas:
                tensors["heavy_atoms"] = _tensor_from_array(heavy_atoms, device, torch.int16)
                tensors["hydrogens"] = _tensor_from_array(hydrogens, device, torch.int16)
        else:
            tensors = shared_tensors
        self._tensors = tensors
        self._vec_of_conn = tensors.get("vec_of_conn")

        static_mask = np.zeros(len(unique_connectivity_keys), dtype=bool)
        if excluded_structure_keys:
            struct_map = self._ensure_structure_id_of()
            for key in excluded_structure_keys:
                if (struct_id := struct_map.get(key)) is not None:
                    static_mask[int(structure_connectivity[struct_id])] = True
        if excluded_connectivity_keys:
            for key in excluded_connectivity_keys:
                if (conn_id := self._lookup_connectivity_id(key)) is not None:
                    static_mask[conn_id] = True
        self._static_excluded = torch.as_tensor(static_mask, device=device, dtype=torch.bool)

    def _lookup_connectivity_id(self, key: str) -> int | None:
        """Resolve `key` in `unique_connectivity_keys` (dict O(1) if built, else O(log N) binary search)."""
        if self.connectivity_id_of is not None:
            return self.connectivity_id_of.get(key)
        n = len(self.unique_connectivity_keys)
        if n == 0:
            return None
        idx = int(np.searchsorted(self.unique_connectivity_keys, key))
        if idx < n and str(self.unique_connectivity_keys[idx]) == key:
            return idx
        return None

    def _ensure_structure_id_of(self) -> dict[str, int]:
        if self.structure_id_of is None:
            self.structure_id_of = {str(key): idx for idx, key in enumerate(self.structure_keys)}
        return self.structure_id_of

    def retrieve(
        self,
        query_z: torch.Tensor,
        top_k: int,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        threshold: float,
        excluded_connectivity_keys: Sequence[str | None] | None,
        excluded_structure_keys: Sequence[str | None] | None,
        extra_excluded_connectivity_keys: Collection[str] = (),
        *,
        include_connectivity_keys: bool = False,
    ) -> AnalogBatch:
        batch = len(query_z)
        if batch == 0 or top_k <= 0 or len(self.unique_connectivity_keys) == 0 or len(self._tensors["vectors"]) == 0:
            return self._empty_batch(batch, max(top_k, 0), include_connectivity_keys=include_connectivity_keys)
        row_excluded = self._row_excluded_ids(batch, excluded_connectivity_keys, excluded_structure_keys)
        extra_ids = [
            cid
            for key in extra_excluded_connectivity_keys
            if key and (cid := self._lookup_connectivity_id(key)) is not None
        ]
        if extra_ids:
            saved_static = self._static_excluded
            merged_static = saved_static.clone()
            merged_static[torch.as_tensor(extra_ids, device=self.device, dtype=torch.long)] = True
            self._static_excluded = merged_static
            try:
                top_sims, top_conns = self._search_connectivity(query_z, row_excluded, top_k)
            finally:
                self._static_excluded = saved_static
        else:
            top_sims, top_conns = self._search_connectivity(query_z, row_excluded, top_k)
        return self._assemble_batch(
            top_sims,
            top_conns,
            precursor_mzs,
            adduct_codes,
            threshold,
            include_connectivity_keys=include_connectivity_keys,
        )

    def retrieve_hits(
        self,
        query_z: torch.Tensor,
        top_k: int,
        threshold: float,
        excluded_connectivity_keys: Sequence[str | None] | None,
        excluded_structure_keys: Sequence[str | None] | None,
    ) -> list[list[tuple[str, str, str, float]]]:
        batch = len(query_z)
        if self.structure_smiles is None:
            raise ValueError("retrieve_hits requires structure_smiles (load the analog bank with include_smiles=True)")
        if batch == 0 or len(self.unique_connectivity_keys) == 0 or len(self._tensors["vectors"]) == 0:
            return [[] for _ in range(batch)]
        row_excluded = self._row_excluded_ids(batch, excluded_connectivity_keys, excluded_structure_keys)
        top_sims, top_conns = self._search_connectivity(query_z, row_excluded, top_k)
        struct_ids = self._tensors["representative_structure"][top_conns].cpu().numpy()
        sims_np = top_sims.cpu().numpy()
        found: list[list[tuple[str, str, str, float]]] = []
        for row_sims, row_structs in zip(sims_np, struct_ids, strict=True):
            hits = []
            for sim, struct_id in zip(row_sims.tolist(), row_structs.tolist(), strict=True):
                if not np.isfinite(sim) or sim < threshold:
                    continue
                hits.append(
                    (
                        str(self.structure_keys[struct_id]),
                        str(self.connectivity_keys[struct_id]),
                        str(self.structure_smiles[struct_id]),
                        float(sim),
                    )
                )
            found.append(hits)
        return found

    def _row_excluded_ids(
        self,
        batch: int,
        excluded_connectivity_keys: Sequence[str | None] | None,
        excluded_structure_keys: Sequence[str | None] | None,
    ) -> list[torch.Tensor]:
        ids: list[torch.Tensor] = []
        if excluded_connectivity_keys is not None:
            mapped = [
                cid if (key and (cid := self._lookup_connectivity_id(key)) is not None) else -1
                for key in excluded_connectivity_keys
            ]
            ids.append(torch.as_tensor(mapped, device=self.device, dtype=torch.long))
        if excluded_structure_keys is not None:
            if any(excluded_structure_keys):
                struct_map = self._ensure_structure_id_of()
                mapped = [
                    int(self.structure_connectivity[struct_map[key]]) if key and key in struct_map else -1
                    for key in excluded_structure_keys
                ]
            else:
                mapped = [-1] * len(excluded_structure_keys)
            ids.append(torch.as_tensor(mapped, device=self.device, dtype=torch.long))
        if any(len(entry) != batch for entry in ids):
            raise ValueError("excluded keys must align with query batch size")
        return ids

    def _search_connectivity(
        self, query_z: torch.Tensor, row_excluded: list[torch.Tensor], top_k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_conn = len(self.unique_connectivity_keys)
        k = min(top_k, n_conn)
        if self._unique_conn_per_vector:
            top_sims, top_conns = self._search_connectivity_unique(query_z, row_excluded, k)
        elif self.device.type == "cuda":
            top_sims, top_conns = self._search_connectivity_scatter_coalesced(query_z, row_excluded, k, n_conn)
        else:
            top_sims, top_conns = self._search_connectivity_scatter(query_z, row_excluded, k, n_conn)
        if k < top_k:
            pad = top_k - k
            pad_sims = torch.full((len(query_z), pad), float("-inf"), device=self.device)
            pad_conns = torch.zeros((len(query_z), pad), dtype=torch.long, device=self.device)
            top_sims = torch.cat([top_sims, pad_sims], dim=1)
            top_conns = torch.cat([top_conns, pad_conns], dim=1)
        return top_sims, top_conns

    def _search_connectivity_unique(
        self, query_z: torch.Tensor, row_excluded: list[torch.Tensor], k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact chunked top-k without `scatter_reduce_` when every vector represents a distinct connectivity key."""
        vecs = self._tensors["vectors"]
        spec_conn = self._tensors["connectivity"]
        query_batch = QUERY_BATCH_CUDA if self.device.type == "cuda" else QUERY_BATCH_CPU
        chunk_size = SPECTRUM_CHUNK_CUDA if self.device.type == "cuda" else SPECTRUM_CHUNK_CPU
        has_static = bool(self._static_excluded.any())
        vec_excluded: list[torch.Tensor] = []
        for excluded in row_excluded:
            if self._vec_of_conn is None:
                vec_excluded.append(excluded)
            else:
                mapped = torch.full_like(excluded, -1)
                valid = excluded >= 0
                if bool(valid.any()):
                    mapped[valid] = self._vec_of_conn[excluded[valid]]
                vec_excluded.append(mapped)
        top_sims_parts, top_conns_parts = [], []
        on_cuda = self.device.type == "cuda"
        with torch.no_grad():
            for q_start in range(0, len(query_z), query_batch):
                q_end = min(q_start + query_batch, len(query_z))
                q_sub = query_z[q_start:q_end]
                run_sims: torch.Tensor | None = None
                run_conns: torch.Tensor | None = None
                for s_start in range(0, len(vecs), chunk_size):
                    s_end = min(s_start + chunk_size, len(vecs))
                    sims = q_sub @ vecs[s_start:s_end].T
                    if not on_cuda:
                        sims = sims.float()
                    chunk_conns = spec_conn[s_start:s_end]
                    if has_static:
                        sims.masked_fill_(self._static_excluded[chunk_conns][None, :], float("-inf"))
                    for excluded in vec_excluded:
                        sub_excl = excluded[q_start:q_end]
                        in_chunk = (sub_excl >= s_start) & (sub_excl < s_end)
                        if bool(in_chunk.any()):
                            rows = torch.nonzero(in_chunk, as_tuple=True)[0]
                            sims[rows, sub_excl[rows] - s_start] = float("-inf")
                    c_sims, c_idx = sims.topk(min(k, s_end - s_start), dim=1)
                    c_conns = chunk_conns[c_idx]
                    if run_sims is None:
                        run_sims, run_conns = c_sims, c_conns
                    else:
                        merged_sims = torch.cat([run_sims, c_sims], dim=1)
                        merged_conns = torch.cat([run_conns, c_conns], dim=1)
                        run_sims, take = merged_sims.topk(k, dim=1)
                        run_conns = merged_conns.gather(1, take)
                top_sims_parts.append(run_sims.float())
                top_conns_parts.append(run_conns)
        return torch.cat(top_sims_parts, dim=0), torch.cat(top_conns_parts, dim=0)

    def _search_connectivity_scatter_coalesced(
        self, query_z: torch.Tensor, row_excluded: list[torch.Tensor], k: int, n_conn: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Coalesced `dim=0` scatter in `(n_conn, B_q)` layout (fp16 on CUDA, fp32 on CPU)."""
        vecs = self._tensors["vectors"]
        spec_conn = self._tensors["connectivity"]
        on_cuda = self.device.type == "cuda"
        query_batch = QUERY_BATCH_CUDA if on_cuda else QUERY_BATCH_CPU
        chunk_size = SPECTRUM_CHUNK_CUDA if on_cuda else SPECTRUM_CHUNK_CPU
        acc_dtype = torch.float16 if on_cuda else torch.float32
        has_static = bool(self._static_excluded.any())
        top_sims_parts, top_conns_parts = [], []
        with torch.no_grad():
            for q_start in range(0, len(query_z), query_batch):
                q_end = min(q_start + query_batch, len(query_z))
                q_sub = query_z[q_start:q_end]
                q_t = q_sub.T
                best_t = torch.full((n_conn, len(q_sub)), float("-inf"), dtype=acc_dtype, device=self.device)
                for s_start in range(0, len(vecs), chunk_size):
                    s_end = min(s_start + chunk_size, len(vecs))
                    sims_t = vecs[s_start:s_end] @ q_t
                    if not on_cuda:
                        sims_t = sims_t.float()
                    index = spec_conn[s_start:s_end, None].expand(-1, len(q_sub))
                    best_t.scatter_reduce_(0, index, sims_t, reduce="amax", include_self=True)
                if has_static:
                    best_t[self._static_excluded, :] = float("-inf")
                for excluded in row_excluded:
                    sub_excl = excluded[q_start:q_end]
                    valid = sub_excl >= 0
                    if bool(valid.any()):
                        rows = torch.nonzero(valid, as_tuple=True)[0]
                        best_t[sub_excl[rows], rows] = float("-inf")
                sub_sims, sub_conns = best_t.T.float().topk(k, dim=1)
                top_sims_parts.append(sub_sims)
                top_conns_parts.append(sub_conns)
        return torch.cat(top_sims_parts, dim=0), torch.cat(top_conns_parts, dim=0)

    def _search_connectivity_scatter(
        self, query_z: torch.Tensor, row_excluded: list[torch.Tensor], k: int, n_conn: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vecs = self._tensors["vectors"]
        spec_conn = self._tensors["connectivity"]
        query_batch = QUERY_BATCH_CUDA if self.device.type == "cuda" else QUERY_BATCH_CPU
        chunk_size = SPECTRUM_CHUNK_CUDA if self.device.type == "cuda" else SPECTRUM_CHUNK_CPU
        top_sims_parts, top_conns_parts = [], []
        with torch.no_grad():
            for q_start in range(0, len(query_z), query_batch):
                q_end = min(q_start + query_batch, len(query_z))
                q_sub = query_z[q_start:q_end]
                best = torch.full((len(q_sub), n_conn), float("-inf"), dtype=torch.float32, device=self.device)
                for s_start in range(0, len(vecs), chunk_size):
                    s_end = min(s_start + chunk_size, len(vecs))
                    sims = (q_sub @ vecs[s_start:s_end].T).float()
                    index = spec_conn[s_start:s_end][None, :].expand(len(q_sub), -1)
                    best.scatter_reduce_(1, index, sims, reduce="amax", include_self=True)
                if bool(self._static_excluded.any()):
                    best.masked_fill_(self._static_excluded[None, :], float("-inf"))
                for excluded in row_excluded:
                    sub_excl = excluded[q_start:q_end]
                    valid = sub_excl >= 0
                    if bool(valid.any()):
                        rows = torch.nonzero(valid, as_tuple=True)[0]
                        best[rows, sub_excl[rows]] = float("-inf")
                sub_sims, sub_conns = best.topk(k, dim=1)
                top_sims_parts.append(sub_sims)
                top_conns_parts.append(sub_conns)
        return torch.cat(top_sims_parts, dim=0), torch.cat(top_conns_parts, dim=0)

    def _assemble_batch(
        self,
        top_sims: torch.Tensor,
        top_conns: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        threshold: float,
        *,
        include_connectivity_keys: bool = False,
    ) -> AnalogBatch:
        present = torch.isfinite(top_sims) & (top_sims >= threshold)
        struct_ids = self._tensors["representative_structure"][top_conns.clamp_min(0)]
        parts = []
        if self.config.fingerprint_bits > 0:
            parts.append(unpack_morgan_bits(self._tensors["morgan_packed"][struct_ids], self.config.fingerprint_bits))
        if self.config.graph_dim > 0:
            parts.append(self._tensors["graph_vectors"][struct_ids].float())
        vectors = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        analog_masses = self._tensors["exact_masses"][struct_ids]
        codes = adduct_codes.long()
        query_neutral = (
            self._charges[codes] * precursor_mzs.double() - self._mass_shifts[codes]
        ) / self._molecule_counts[codes]
        deltas = query_neutral[:, None] - analog_masses
        rounded_deltas = torch.round(deltas / self.config.mass_round_da) * self.config.mass_round_da
        mask_f = present.float()
        heavy_atoms = (
            self._tensors["heavy_atoms"][struct_ids] * present[..., None].to(torch.int16)
            if self.config.formula_deltas
            else None
        )
        hydrogens = (
            self._tensors["hydrogens"][struct_ids] * present.to(torch.int16) if self.config.formula_deltas else None
        )
        connectivity_keys: tuple[tuple[str, ...], ...] | None = None
        if include_connectivity_keys:
            conns_np = top_conns.cpu().numpy()
            present_np = present.cpu().numpy()
            connectivity_keys = tuple(
                tuple(
                    str(self.unique_connectivity_keys[int(conn_id)]) if ok and int(conn_id) >= 0 else ""
                    for conn_id, ok in zip(row_conns, row_present, strict=True)
                )
                for row_conns, row_present in zip(conns_np, present_np, strict=True)
            )
        return AnalogBatch(
            vectors=vectors * mask_f[..., None],
            similarities=torch.where(present, top_sims, torch.zeros_like(top_sims)),
            masses=analog_masses.float() * mask_f,
            mass_deltas=rounded_deltas.float() * mask_f,
            present=present,
            heavy_atoms=heavy_atoms,
            hydrogens=hydrogens,
            sources=torch.full(present.shape, self.source_id, dtype=torch.long, device=self.device),
            connectivity_keys=connectivity_keys,
        )

    def _empty_batch(self, batch: int, top_k: int, *, include_connectivity_keys: bool = False) -> AnalogBatch:
        return _empty_analog_batch(
            batch,
            top_k,
            self.config,
            self.device,
            self.source_id,
            include_connectivity_keys=include_connectivity_keys,
        )


def _empty_analog_batch(
    batch: int,
    top_k: int,
    config: AnalogStreamConfig,
    device: torch.device,
    source_id: int,
    *,
    include_connectivity_keys: bool = False,
) -> AnalogBatch:
    """Zero-masked `AnalogBatch` of shape `(batch, top_k, ...)` for empty or unpadded analog slots."""
    return AnalogBatch(
        vectors=torch.zeros((batch, top_k, config.feature_dim), dtype=torch.float32, device=device),
        similarities=torch.zeros((batch, top_k), dtype=torch.float32, device=device),
        masses=torch.zeros((batch, top_k), dtype=torch.float32, device=device),
        mass_deltas=torch.zeros((batch, top_k), dtype=torch.float32, device=device),
        present=torch.zeros((batch, top_k), dtype=torch.bool, device=device),
        heavy_atoms=(
            torch.zeros((batch, top_k, len(BUDGET_ELEMENTS) + 1), dtype=torch.int16, device=device)
            if config.formula_deltas
            else None
        ),
        hydrogens=torch.zeros((batch, top_k), dtype=torch.int16, device=device) if config.formula_deltas else None,
        sources=torch.full((batch, top_k), source_id, dtype=torch.long, device=device),
        connectivity_keys=(("",) * top_k,) * batch if include_connectivity_keys else None,
    )


def _concat_analog_batches(first: AnalogBatch, second: AnalogBatch) -> AnalogBatch:
    """Concatenate two `AnalogBatch` tensors along the analog-slot dimension (`dim=1`)."""
    fields: dict = {}
    for field in AnalogBatch.model_fields:
        left = getattr(first, field)
        right = getattr(second, field)
        if left is None or right is None:
            fields[field] = None
        elif field == "connectivity_keys":
            fields[field] = tuple(a + b for a, b in zip(left, right, strict=True))
        else:
            fields[field] = torch.cat([left, right], dim=1)
    return AnalogBatch(**fields)


class BankAnalogRetriever(BaseAnalogRetriever):
    """Exact cosine top-k analog retriever over Path 1 (measured) and optional Path 2 (NP `E_c` catalog)."""

    def __init__(
        self,
        bank: AnalogBankData,
        encoder: ConditioningReader,
        config: AnalogStreamConfig,
        device: torch.device,
        adducts: Sequence[str] = tuple(TEST_ADDUCTS),
        excluded_structure_keys: Collection[str] = (),
        excluded_connectivity_keys: Collection[str] = (),
        shared_tensors: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None] | None = None,
        allow_missing_catalog: bool = False,
    ):
        self.bank = bank
        self.encoder = encoder
        self.config = config
        self.device = device
        self.adducts = tuple(adducts)
        self.excluded_structure_keys = frozenset(excluded_structure_keys)
        self.excluded_connectivity_keys = frozenset(excluded_connectivity_keys)
        self._allow_missing_catalog = allow_missing_catalog
        charges, mass_shifts, molecule_counts = _neutral_mass_constants(self.adducts, device)
        self._charges = charges
        self._mass_shifts = mass_shifts
        self._molecule_counts = molecule_counts

        primary_shared = None if shared_tensors is None else shared_tensors[0]
        catalog_shared = None if shared_tensors is None else shared_tensors[1]
        self._primary = _PathIndex(
            source_id=0,
            vectors=bank.spectrum_vectors,
            connectivity=bank.spectrum_connectivity,
            representative_structure=bank.representative_structure,
            exact_masses=bank.exact_masses,
            heavy_atoms=bank.heavy_atoms,
            hydrogens=bank.hydrogens,
            morgan_packed=bank.morgan_packed,
            graph_vectors=bank.graph_vectors,
            unique_connectivity_keys=bank.unique_connectivity_keys,
            structure_keys=bank.structure_keys,
            connectivity_keys=bank.connectivity_keys,
            structure_smiles=bank.structure_smiles,
            structure_connectivity=bank.structure_connectivity,
            connectivity_id_of=bank.connectivity_id_of,
            structure_id_of=bank.structure_id_of,
            config=config,
            device=device,
            charges=charges,
            mass_shifts=mass_shifts,
            molecule_counts=molecule_counts,
            excluded_structure_keys=self.excluded_structure_keys,
            excluded_connectivity_keys=self.excluded_connectivity_keys,
            shared_tensors=primary_shared,
        )
        self._catalog: _PathIndex | None = None
        if config.catalog_top_k > 0:
            if bank.catalog_vectors is None:
                if not allow_missing_catalog:
                    raise ValueError("analog_stream has catalog_top_k > 0, but the analog bank has no Path 2 catalog")
            else:
                self._catalog = _PathIndex(
                    source_id=1,
                    vectors=bank.catalog_vectors,
                    connectivity=bank.catalog_structure_connectivity,
                    representative_structure=bank.catalog_representative_structure,
                    exact_masses=bank.catalog_exact_masses,
                    heavy_atoms=bank.catalog_heavy_atoms,
                    hydrogens=bank.catalog_hydrogens,
                    morgan_packed=bank.catalog_morgan_packed,
                    graph_vectors=bank.catalog_graph_vectors,
                    unique_connectivity_keys=bank.catalog_unique_connectivity_keys,
                    structure_keys=bank.catalog_structure_keys,
                    connectivity_keys=bank.catalog_connectivity_keys,
                    structure_smiles=bank.catalog_smiles,
                    structure_connectivity=bank.catalog_structure_connectivity,
                    connectivity_id_of=bank.catalog_connectivity_id_of,
                    structure_id_of=bank.catalog_structure_id_of,
                    config=config,
                    device=device,
                    charges=charges,
                    mass_shifts=mass_shifts,
                    molecule_counts=molecule_counts,
                    excluded_structure_keys=self.excluded_structure_keys,
                    excluded_connectivity_keys=self.excluded_connectivity_keys,
                    shared_tensors=catalog_shared,
                )

    def restricted_to(
        self,
        *,
        excluded_structure_keys: Collection[str] = (),
        excluded_connectivity_keys: Collection[str] = (),
    ) -> "BankAnalogRetriever":
        shared = (self._primary._tensors, None if self._catalog is None else self._catalog._tensors)
        return BankAnalogRetriever(
            self.bank,
            self.encoder,
            self.config,
            self.device,
            self.adducts,
            self.excluded_structure_keys | frozenset(excluded_structure_keys),
            self.excluded_connectivity_keys | frozenset(excluded_connectivity_keys),
            shared_tensors=shared,
            allow_missing_catalog=self._allow_missing_catalog,
        )

    def _query_z(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        query_vectors: torch.Tensor | None,
    ) -> torch.Tensor:
        if query_vectors is None:
            with torch.no_grad():
                query_vectors = self.encoder.read(mzs, intensities, precursor_mzs, adduct_codes)
        return functional.normalize(query_vectors.float(), dim=-1).to(torch.float16)

    def retrieve(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        *,
        excluded_connectivity_keys: Sequence[str | None] | None = None,
        excluded_structure_keys: Sequence[str | None] | None = None,
        query_vectors: torch.Tensor | None = None,
        min_similarity: float | None = None,
        catalog_override: CatalogAnalogOverride | None = None,
        include_connectivity_keys: bool = False,
    ) -> AnalogBatch:
        query_z = self._query_z(mzs, intensities, precursor_mzs, adduct_codes, query_vectors)
        t1 = self.config.min_similarity if min_similarity is None else min_similarity
        primary = self._primary.retrieve(
            query_z,
            self.config.top_k,
            precursor_mzs,
            adduct_codes,
            t1,
            excluded_connectivity_keys,
            excluded_structure_keys,
            include_connectivity_keys=include_connectivity_keys,
        )
        if self.config.catalog_top_k == 0:
            return primary.model_copy(update={"sources": None})
        t2 = self.config.catalog_min_similarity if min_similarity is None else min_similarity
        if catalog_override is not None:
            catalog = self._catalog_from_override(
                catalog_override,
                query_z,
                precursor_mzs,
                adduct_codes,
                t2,
                excluded_connectivity_keys,
                excluded_structure_keys,
                include_connectivity_keys=include_connectivity_keys,
            )
        elif self._catalog is not None:
            catalog = self._catalog.retrieve(
                query_z,
                self.config.catalog_top_k,
                precursor_mzs,
                adduct_codes,
                t2,
                excluded_connectivity_keys,
                excluded_structure_keys,
                include_connectivity_keys=include_connectivity_keys,
            )
        else:
            raise ValueError(
                "analog_stream has catalog_top_k > 0, but Path-2 catalog bank was not loaded (include_catalog=False); "
                "pass catalog_override with fallback_to_bank=False"
            )
        return _concat_analog_batches(primary, catalog)

    def _catalog_from_override(
        self,
        override: CatalogAnalogOverride,
        query_z: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        threshold: float,
        excluded_connectivity_keys: Sequence[str | None] | None,
        excluded_structure_keys: Sequence[str | None] | None,
        *,
        include_connectivity_keys: bool = False,
    ) -> AnalogBatch:
        """Assemble Path-2 (`source_id=1`) analog slots from a runtime catalog override, with optional bank fallback."""
        # Fail fast on molecule #1 even when `m >= target_k` so a slimmed bank cannot crash mid-run on hidden test.
        if override.fallback_to_bank and self._catalog is None:
            raise ValueError(
                "catalog_override.fallback_to_bank=True requires Path-2 analog bank catalog, "
                "but the bank was loaded without catalog arrays (include_catalog=False)"
            )
        batch = len(query_z)
        target_k = self.config.catalog_top_k
        if batch == 0:
            return _empty_analog_batch(
                0,
                target_k,
                self.config,
                self.device,
                source_id=1,
                include_connectivity_keys=include_connectivity_keys,
            )

        # Filter statically excluded and duplicate connectivity keys while preserving caller rank order.
        skeys = (
            override.structure_keys
            if len(override.structure_keys) == len(override.smiles)
            else ("",) * len(override.smiles)
        )
        kept: list[int] = []
        seen_conns: set[str] = set()
        for idx, (ckey, skey) in enumerate(zip(override.connectivity_keys, skeys, strict=True)):
            if ckey and (ckey in self.excluded_connectivity_keys or ckey in seen_conns):
                continue
            if skey and skey in self.excluded_structure_keys:
                continue
            if ckey:
                seen_conns.add(ckey)
            kept.append(idx)
            if len(kept) >= target_k:
                break

        m = len(kept)
        if m == 0:
            if override.fallback_to_bank:
                assert self._catalog is not None
                return self._catalog.retrieve(
                    query_z,
                    target_k,
                    precursor_mzs,
                    adduct_codes,
                    threshold,
                    excluded_connectivity_keys,
                    excluded_structure_keys,
                    include_connectivity_keys=include_connectivity_keys,
                )
            return _empty_analog_batch(
                batch,
                target_k,
                self.config,
                self.device,
                source_id=1,
                include_connectivity_keys=include_connectivity_keys,
            )

        sel = np.asarray(kept, dtype=np.int64)
        # Compute exact per-reading E_s · E_c similarities `(B, m)` matching `_PathIndex`.
        if override.structure_vectors is not None:
            cand_e = torch.as_tensor(override.structure_vectors[sel], device=self.device, dtype=torch.float32)
            norms = cand_e.norm(dim=-1, keepdim=True)
            valid_e = norms.squeeze(-1) > 1e-12
            cand_e = torch.where(valid_e[:, None], cand_e / norms.clamp_min(1e-12), torch.zeros_like(cand_e))
            sims = (query_z @ cand_e.to(torch.float16).T).float()
        else:
            sims = torch.zeros((batch, m), dtype=torch.float32, device=self.device)

        # Apply per-row query exclusions (e.g. self/tautomer exclusion during evaluation).
        kept_conns = [override.connectivity_keys[i] for i in kept]
        kept_skeys = [skeys[i] for i in kept]
        if excluded_connectivity_keys is not None:
            if len(excluded_connectivity_keys) != batch:
                raise ValueError("excluded keys must align with query batch size")
            for row, ex_c in enumerate(excluded_connectivity_keys):
                if ex_c:
                    for col, ckey in enumerate(kept_conns):
                        if ckey == ex_c:
                            sims[row, col] = float("-inf")
        if excluded_structure_keys is not None:
            if len(excluded_structure_keys) != batch:
                raise ValueError("excluded keys must align with query batch size")
            for row, ex_s in enumerate(excluded_structure_keys):
                if ex_s:
                    for col, skey in enumerate(kept_skeys):
                        if skey == ex_s:
                            sims[row, col] = float("-inf")

        present = torch.isfinite(sims) & (sims >= threshold)
        parts: list[torch.Tensor] = []
        if self.config.fingerprint_bits > 0:
            if override.morgan_packed is None:
                raise ValueError("catalog_override requires morgan_packed when analog_stream.fingerprint_bits > 0")
            packed = torch.as_tensor(override.morgan_packed[sel], device=self.device, dtype=torch.uint8)
            morgan = unpack_morgan_bits(packed, self.config.fingerprint_bits)  # (m, fp_bits)
            parts.append(morgan[None].expand(batch, -1, -1))
        if self.config.graph_dim > 0:
            if override.graph_vectors is None:
                graph = torch.zeros((m, self.config.graph_dim), dtype=torch.float32, device=self.device)
            else:
                graph = torch.as_tensor(override.graph_vectors[sel], device=self.device, dtype=torch.float32)
                if graph.shape != (m, self.config.graph_dim):
                    raise ValueError(
                        f"catalog_override graph_vectors shape {tuple(graph.shape)} does not match "
                        f"expected {(m, self.config.graph_dim)}"
                    )
            parts.append(graph[None].expand(batch, -1, -1))
        vectors = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

        analog_masses = torch.as_tensor(override.exact_masses[sel], device=self.device, dtype=torch.float64)[
            None
        ].expand(batch, -1)
        codes = adduct_codes.long()
        query_neutral = (
            self._charges[codes] * precursor_mzs.double() - self._mass_shifts[codes]
        ) / self._molecule_counts[codes]
        deltas = query_neutral[:, None] - analog_masses
        rounded_deltas = torch.round(deltas / self.config.mass_round_da) * self.config.mass_round_da
        mask_f = present.float()

        heavy_atoms = None
        hydrogens = None
        if self.config.formula_deltas:
            if override.heavy_atoms is None or override.hydrogens is None:
                raise ValueError("catalog_override requires heavy_atoms and hydrogens when formula_deltas=True")
            ha = torch.as_tensor(override.heavy_atoms[sel], device=self.device, dtype=torch.int16)[None].expand(
                batch, -1, -1
            )
            hy = torch.as_tensor(override.hydrogens[sel], device=self.device, dtype=torch.int16)[None].expand(batch, -1)
            heavy_atoms = ha * present[..., None].to(torch.int16)
            hydrogens = hy * present.to(torch.int16)

        override_keys: tuple[tuple[str, ...], ...] | None = None
        if include_connectivity_keys:
            present_np = present.cpu().numpy()
            override_keys = tuple(
                tuple(str(kept_conns[col]) if ok else "" for col, ok in enumerate(row_present))
                for row_present in present_np
            )
        override_batch = AnalogBatch(
            vectors=vectors * mask_f[..., None],
            similarities=torch.where(present, sims, torch.zeros_like(sims)),
            masses=analog_masses.float() * mask_f,
            mass_deltas=rounded_deltas.float() * mask_f,
            present=present,
            heavy_atoms=heavy_atoms,
            hydrogens=hydrogens,
            sources=torch.full(present.shape, 1, dtype=torch.long, device=self.device),
            connectivity_keys=override_keys,
        )
        if m == target_k:
            return override_batch
        rem = target_k - m
        if override.fallback_to_bank:
            assert self._catalog is not None
            fallback = self._catalog.retrieve(
                query_z,
                rem,
                precursor_mzs,
                adduct_codes,
                threshold,
                excluded_connectivity_keys,
                excluded_structure_keys,
                extra_excluded_connectivity_keys=seen_conns,
                include_connectivity_keys=include_connectivity_keys,
            )
        else:
            fallback = _empty_analog_batch(
                batch,
                rem,
                self.config,
                self.device,
                source_id=1,
                include_connectivity_keys=include_connectivity_keys,
            )
        return _concat_analog_batches(override_batch, fallback)

    def retrieve_hits(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        *,
        excluded_connectivity_keys: Sequence[str | None] | None = None,
        excluded_structure_keys: Sequence[str | None] | None = None,
        min_similarity: float | None = None,
        source: Literal["all", "measured", "catalog"] = "all",
    ) -> list[list[tuple[str, str, str, float]]]:
        """Return `(structure_key, connectivity_key, smiles, similarity)` per query for diagnostics and ceilings."""
        batch = len(mzs)
        if batch == 0:
            return []
        query_z = self._query_z(mzs, intensities, precursor_mzs, adduct_codes, None)
        t1 = self.config.min_similarity if min_similarity is None else min_similarity
        if source == "measured":
            return self._primary.retrieve_hits(
                query_z, self.config.top_k, t1, excluded_connectivity_keys, excluded_structure_keys
            )
        if source == "catalog":
            if self.config.catalog_top_k == 0:
                return [[] for _ in range(batch)]
            if self._catalog is None:
                raise ValueError("retrieve_hits(source='catalog') requires Path-2 catalog (include_catalog=True)")
            t2 = self.config.catalog_min_similarity if min_similarity is None else min_similarity
            return self._catalog.retrieve_hits(
                query_z, self.config.catalog_top_k, t2, excluded_connectivity_keys, excluded_structure_keys
            )
        p1 = self._primary.retrieve_hits(
            query_z, self.config.top_k, t1, excluded_connectivity_keys, excluded_structure_keys
        )
        if self.config.catalog_top_k == 0:
            return p1
        if self._catalog is None:
            raise ValueError("retrieve_hits(source='all') requires Path-2 catalog (include_catalog=True)")
        t2 = self.config.catalog_min_similarity if min_similarity is None else min_similarity
        p2 = self._catalog.retrieve_hits(
            query_z, self.config.catalog_top_k, t2, excluded_connectivity_keys, excluded_structure_keys
        )
        return [a + b for a, b in zip(p1, p2, strict=True)]


def murcko_scaffold_smiles(smiles: str) -> str | None:
    """Generic Murcko framework SMILES of `smiles`, used for answer-assisted scaffold overlap diagnostics."""
    from rdkit.Chem.Scaffolds import MurckoScaffold

    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold) if scaffold is not None and scaffold.GetNumAtoms() > 0 else None


def _connectivity_worker(smiles_chunk: list[str]) -> list[str]:
    keyer = ConnectivityKeyer(cache_size=50_000)
    return [keyer.key(smiles) or "" for smiles in smiles_chunk]


def compute_connectivity_keys(
    smiles: Sequence[str],
    workers: int = 1,
    *,
    chunk_size: int = CONNECTIVITY_CHUNK_SIZE,
    known: dict[str, str] | None = None,
    log_every: int = 500_000,
) -> list[str]:
    """Compute scorer connectivity keys in balanced small batches, deduplicating and reusing `known` SMILES."""
    if not smiles:
        return []
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for item in smiles:
        if item in resolved:
            continue
        if known is not None and item in known:
            resolved[item] = known[item]
        else:
            resolved[item] = ""
            missing.append(item)
    if missing:
        if workers <= 1 or len(missing) < 2000:
            computed = _connectivity_worker(missing)
            for item, key in zip(missing, computed, strict=True):
                resolved[item] = key
        else:
            step = max(1, min(chunk_size, len(missing)))
            chunks = [missing[start : start + step] for start in range(0, len(missing), step)]
            cursor = 0
            next_log = log_every
            with multiprocessing.get_context("spawn").Pool(workers) as pool:
                for part in pool.imap(_connectivity_worker, chunks):
                    end = cursor + len(part)
                    for item, key in zip(missing[cursor:end], part, strict=True):
                        resolved[item] = key
                    cursor = end
                    if cursor >= next_log:
                        logger.info("Computed connectivity keys for %d / %d unique SMILES", cursor, len(missing))
                        next_log += log_every
    return [resolved[item] for item in smiles]


def corpus_connectivity_keys(
    corpus_dir: Path,
    corpus_keys: Sequence[str] | np.ndarray,
    smiles_fn: Callable[[], Sequence[str]],
    *,
    workers: int = 1,
    known: dict[str, str] | None = None,
) -> np.ndarray:
    """Load or build an exact `CONNECTIVITY_KEY_VERSION` cache (`connectivity_keys_v2.npy`) under `corpus_dir`."""
    count = len(corpus_keys)
    dtype = f"U{CONNECTIVITY_KEY_LENGTH}"
    if count == 0:
        return np.zeros(0, dtype=dtype)
    npy_path = corpus_dir / f"connectivity_keys_v{CONNECTIVITY_KEY_VERSION}.npy"
    meta_path = corpus_dir / f"connectivity_keys_v{CONNECTIVITY_KEY_VERSION}.json"
    first_key, last_key = str(corpus_keys[0]), str(corpus_keys[-1])
    if npy_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("version") == CONNECTIVITY_KEY_VERSION
            and meta.get("count") == count
            and meta.get("first_key") == first_key
            and meta.get("last_key") == last_key
            and meta.get("npy_sha256") == file_sha256(npy_path)
        ):
            cached = np.load(npy_path)
            if len(cached) == count:
                return cached
    smiles = smiles_fn()
    if len(smiles) != count:
        raise ValueError(f"corpus {corpus_dir} SMILES length {len(smiles)} != keys length {count}")
    keys = compute_connectivity_keys(smiles, workers=workers, known=known)
    array = np.asarray(keys, dtype=dtype)
    tmp_npy = corpus_dir / f".connectivity_keys_v{CONNECTIVITY_KEY_VERSION}.tmp.npy"
    with tmp_npy.open("wb") as handle:
        np.save(handle, array)
    tmp_npy.replace(npy_path)
    meta = {
        "version": CONNECTIVITY_KEY_VERSION,
        "count": count,
        "first_key": first_key,
        "last_key": last_key,
        "npy_sha256": file_sha256(npy_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return array
