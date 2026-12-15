"""Keep the published banks' scoring and pass the project model each physical acquisition's context."""

import atexit
import inspect
import json
import os
import textwrap
from collections import Counter
from collections.abc import Sequence
from contextvars import ContextVar
from functools import cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.common.content_hash import file_sha256
from src.public_stack.adduct_table import FIRST_ADDUCTS, NETWORK_ADDUCTS
from src.public_stack.main_fingerprint_projection import PUBLIC_MAIN_BITS, PUBLIC_MAIN_BITS_SHA256
from src.public_stack.native_fingerprint import (
    CONTEXT_VALUES,
    FULL_CONTEXT_FALLBACK,
    NativeFingerprintFamily,
    acquisition_context,
)
from src.public_stack.native_fingerprint_bank import full_native_context
from src.round_trip_encoder.peak_reader import RoundTripPeakReader
from src.spectra.repository.competition_data_repository import CompetitionDataRepository

SCAN_ID = "project_physical_scan_id"
PUBLISHED_ADDUCTS = (*NETWORK_ADDUCTS, "<unk>")
PUBLISHED_FILES = {"fpnet_0.pt", "fpnet_1.pt", "fpnet_fold0.pt", "fpnet_full1.pt", "fe_A.pt", "fe_B.pt"}
MANIFEST = "project-fingerprint.json"
RUNTIME_ENV = "CASMI_S69_PROJECT_FINGERPRINT"
CACHE_ENV = "CASMI_S69_PROJECT_CONTEXT"
ABSENT = object()
FOLD0_ONLY = {"fpnet_fold0.pt"}
UNTOUCHED = {"fe_D.pt"}
ENGINE_SHA = {
    "casmi.engine": "d914bf9d5eb56cfff434b5d53a4d55881b97697aa834a627d9932a4f8c650d27",
    "v1engine": "9074546910ba850a98bb95afe531669c62a26c15ab8b6bf9d6b6020c77ea0e8a",
}


def physical_view_ids(source: str) -> str:
    """Pass an acquisition ID alongside each single view, marking the constructed merge explicitly."""
    for name in ("s", "m"):
        anchor = f"items_{name}.append(dict("
        if source.count(anchor) != 1:
            raise ValueError(f"Pinned acquisition constructor differs for {name}")
        value = f"s[{SCAN_ID!r}]" if name == "s" else "None"
        source = source.replace(anchor, f"{anchor}{SCAN_ID}={value}, ")
    return source


def _asset(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing project fingerprint asset {relative}")
    return path


def _manifest(root: Path) -> dict:
    data = json.loads((root / MANIFEST).read_bytes())
    if set(data["aliases"]) not in (FOLD0_ONLY, PUBLISHED_FILES):
        raise ValueError("Select exactly published fold0 or all seven-block S69 aliases")
    return data


def _context_data(root, metadata):
    releases = {Path(relative) for relative in metadata["aliases"].values()}
    reader = set()
    for release in releases:
        relative = str(release / "model.json")
        model_path = _asset(root, relative)
        if (model_path.parent / "spectral-residual.json").exists():
            raise ValueError("A's portable residual releases require a complete fingerprint slots manifest")
        if file_sha256(model_path) != metadata["files"][relative]:
            raise ValueError(f"Fingerprint description differs from the staged model: {release}")
        context = json.loads(model_path.read_bytes()).get("context")
        if context is not None:
            if context.get("fallback") != FULL_CONTEXT_FALLBACK:
                raise ValueError(f"Fingerprint release has no fitted merged/unsupported fallback: {release}")
            reader.add((context["channel"], context["channel_sha256"]))
    if len(reader) > 1:
        raise ValueError("All conditioned roles need the same measured PCA release")
    return next(iter(reader), None)


def prepare_context(root: Path, competition: Path, destination: Path) -> None:
    """Compute the released PCA records once from this execution's official physical acquisitions."""
    root = root.resolve()
    metadata = _manifest(root)
    for relative, expected in metadata["files"].items():
        if file_sha256(_asset(root, relative)) != expected:
            raise ValueError(f"Project fingerprint asset differs: {relative}")
    context = _context_data(root, metadata)
    os.environ[RUNTIME_ENV] = str(root)
    if context is None:
        return
    channel, digest = context
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    peak = RoundTripPeakReader(root, channel, device)
    if peak.channel_sha256 != digest:
        raise ValueError("The staged PCA model differs from its fitted checkpoint")
    molecules = CompetitionDataRepository(competition).read_test_molecules()
    measured = [s for molecule in molecules for s in molecule.spectra]
    ids = np.asarray([s.spectrum_id for s in measured])
    if not len(ids) or len(set(ids)) != len(ids):
        raise ValueError("The official physical acquisition IDs must be unique and nonempty")
    matrix = full_native_context(peak, measured)
    supported = np.any(matrix != 0, axis=1)
    if not np.isfinite(matrix).all():
        raise ValueError("A measured PCA record is nonfinite")
    np.savez(destination, ids=ids, pca=matrix, supported=supported)
    del peak
    if device.type == "cuda":
        torch.cuda.empty_cache()
    os.environ[CACHE_ENV] = str(destination)
    print(f"Project fingerprint contexts {int(supported.sum())}/{len(ids)} physical acquisitions", flush=True)


class AcquisitionContexts:
    """Resolve public prepared items by physical spectrum ID and count their actual view policy."""

    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            self.index = {scan: index for index, scan in enumerate(data["ids"].tolist())}
            self.matrix = data["pca"]
            self.supported = data["supported"]
        if self.matrix.shape != (len(self.index), CONTEXT_VALUES) or self.supported.shape != (len(self.index),):
            raise ValueError("The prepared acquisition cache does not align")

    def aligned(self, scans: Sequence, seen: Counter) -> np.ndarray:
        values = np.zeros((len(scans), CONTEXT_VALUES), np.float32)
        for place, scan in enumerate(scans):
            if scan is None:
                seen["merged"] += 1
                continue
            if scan is ABSENT or str(scan) not in self.index:
                raise ValueError(f"A prepared fingerprint view has no official acquisition binding: {scan}")
            index = self.index[str(scan)]
            seen["physical with context" if self.supported[index] else "physical raw fallback"] += 1
            values[place] = self.matrix[index]
        return values


@cache
def context_rows(path: str) -> AcquisitionContexts:
    return AcquisitionContexts(Path(path))


class ProjectFingerprint(nn.Module):
    """The actual 10,226 trained logits in stock FPNet's bit layout and call signature."""

    def __init__(self, release, scans, contexts, counts):
        super().__init__()
        self.release = release
        self.network = release.network
        self.nbits = PUBLIC_MAIN_BITS
        self.scans, self.contexts, self.counts = scans, contexts, counts
        adducts = {name: index for index, name in enumerate(release.config.adducts)}
        if not set(FIRST_ADDUCTS) <= adducts.keys():
            raise ValueError("The project fingerprint lacks a competition adduct")
        self.register_buffer(
            "adduct_indices", torch.tensor([adducts.get(name, len(adducts)) for name in PUBLISHED_ADDUCTS])
        )

    def forward(self, *inputs):
        remapped = list(inputs)
        remapped[4] = self.adduct_indices[inputs[4]]
        context = None
        if self.contexts is not None:
            binding = self.scans.get()
            if len(binding) != len(remapped[0]):
                raise ValueError("The project fingerprint batch has a different acquisition count")
            values = torch.as_tensor(self.contexts.aligned(binding, self.counts), device=remapped[0].device)
            context = self.release._projection(acquisition_context(values, self.release._kept_values))
        else:
            self.counts["raw views"] += len(remapped[0])
        return self.network(*remapped, spectrum_context=context)


def install_models(fpnet, adducts: Sequence[str], role: str) -> None:
    """Bind only this public module's model aliases and retain native batching, dtype and averaging."""
    if tuple(adducts) != PUBLISHED_ADDUCTS:
        raise ValueError("The public main adduct index order has changed")
    root = Path(os.environ[RUNTIME_ENV])
    aliases = _manifest(root)["aliases"]
    original_load, original_collate = fpnet.load_model, fpnet.collate
    axisfile = _asset(root, "public-main-axes.npy")
    if file_sha256(axisfile) != PUBLIC_MAIN_BITS_SHA256:
        raise ValueError("The deployed fingerprint axes differ from the original S69 pool")
    axes = np.load(axisfile, allow_pickle=False)
    scan_ids = ContextVar("physical acquisition IDs", default=())
    counts = Counter()

    def collate(items, device):
        scan_ids.set(tuple(item.get(SCAN_ID, ABSENT) for item in items))
        return original_collate(items, device)

    @cache
    def genuine(release, device):
        directory = (root / release).resolve()
        if not directory.is_relative_to(root.resolve()):
            raise ValueError("The fingerprint release is outside its runtime")
        context = json.loads((directory / "model.json").read_bytes()).get("context")
        model = NativeFingerprintFamily.load(
            directory, torch.device(device), channel_sha256=None if context is None else context["channel_sha256"]
        )
        if not np.array_equal(model.positions, axes):
            raise ValueError("The checkpoint has not been fitted and projected to the exact public main axes")
        contexts = None if context is None else context_rows(os.environ[CACHE_ENV])
        return ProjectFingerprint(model, scan_ids, contexts, counts).to(device).eval()

    def load_model(path, device="cuda"):
        alias = Path(path).name
        if alias in UNTOUCHED or (alias in PUBLISHED_FILES and alias not in aliases):
            return original_load(path, device)
        model = genuine(aliases[alias], device)
        print(f"Project fingerprint {role} {alias} <- {aliases[alias]}", flush=True)
        return model

    fpnet.collate, fpnet.load_model = collate, load_model
    atexit.register(lambda: print(f"Project fingerprint {role} views {dict(counts)}", flush=True))


def install_main_views(engine_module, feature_module) -> None:
    """Forward the acquisition ID across the two attached Engine 1 view constructors."""
    for module, owner, name, pin in (
        (engine_module, engine_module.Engine, "run", ENGINE_SHA["casmi.engine"]),
        (feature_module, feature_module, "v6_items", ENGINE_SHA["v1engine"]),
    ):
        source_path = Path(module.__file__)
        if file_sha256(source_path) != pin:
            raise ValueError(f"Pinned fingerprint view constructor differs: {source_path}")
        fn = getattr(owner, name)
        source = physical_view_ids(textwrap.dedent(inspect.getsource(fn)))
        namespace = {}
        exec(compile(source, str(source_path), "exec", flags=0, dont_inherit=False), module.__dict__, namespace)
        setattr(owner, name, namespace[name])
