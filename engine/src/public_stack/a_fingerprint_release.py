"""Use one portable fingerprint predictor in A's native single and merged view consumers."""

import atexit
import inspect
import json
import textwrap
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from src.common.content_hash import file_sha256
from src.public_stack.adduct_table import PublicAdductTable
from src.public_stack.datamodels import MoleculeLogits, QuerySpectrum, SpectrumView
from src.public_stack.engine_source_patch import PATCHED_SHA256
from src.public_stack.fingerprint_bank import FingerprintNetworkBank
from src.public_stack.fingerprint_slot_export import their_adduct_order
from src.public_stack.fingerprint_slots import PHYSICAL
from src.public_stack.fingerprint_union import verify_published_positions
from src.public_stack.main_fingerprint_serving import ENGINE_SHA
from src.public_stack.spectral_residual_model import MANIFEST_FILE, SpectralResidualModel
from src.public_stack.spectrum_views import SpectrumViewReader


def portable_slot(overrides: Mapping[str, Path], names: Sequence[str]) -> Path | None:
    paths = [overrides.get(name) for name in names]
    portable = {path for path in paths if path is not None and path.name == MANIFEST_FILE}
    if not portable:
        return None
    if len(portable) != 1 or any(path not in portable for path in paths):
        raise ValueError("A's portable fingerprint release must serve the whole bank")
    return next(iter(portable))


@lru_cache(maxsize=4)
def released_model(path: Path, device: torch.device) -> SpectralResidualModel:
    model = SpectralResidualModel.load(path.parent, device)
    verify_published_positions(model.positions)
    return model


class PortableAViewBank(FingerprintNetworkBank):
    """Keep A's view semantics and add the release's head to physical views on published indices."""

    def __init__(self, path: Path, device: torch.device, consumer: str) -> None:
        self.release = released_model(path.resolve(), device)
        base = self.release.base
        self.index_map = their_adduct_order(base.config.adducts).tolist()
        self.receipt = Counter()
        super().__init__(SpectrumViewReader(PublicAdductTable()), [base.network], device, base.bank.precision)
        atexit.register(self.report, consumer)

    def report(self, consumer: str) -> None:
        print(f"A fingerprint {consumer}: {json.dumps(dict(self.receipt), sort_keys=True)}", flush=True)

    def view_outputs(self, views: Sequence[SpectrumView], *, physical: bool = True) -> tuple[np.ndarray, np.ndarray]:
        if not views:
            return super().view_outputs(views)
        prepared = [
            view.model_copy(
                update={
                    "adduct_index": self.index_map[view.adduct_index],
                    "precursor_mz": round(view.precursor_mz, 1),
                }
            )
            for view in views
        ]
        backbone, elements = super().view_outputs(prepared)
        self.receipt["physical_views" if physical else "merged_views"] += len(prepared)
        if not physical:
            return backbone, elements
        logits = self.release.head.attach(backbone, self.release.features.spectra(prepared), self.release.scale)
        self.receipt["changed_physical_views"] += int(np.any(logits != backbone, axis=1).sum())
        return logits, elements

    def molecule_logits(self, spectra: Sequence[QuerySpectrum]) -> MoleculeLogits | None:
        if not spectra:
            return None
        single, single_elements = self.view_outputs(self.view_reader.single_views(spectra))
        merged, merged_elements = self.view_outputs(self.view_reader.merged_views(spectra), physical=False)
        return MoleculeLogits(
            single=single.mean(0),
            merged=merged.mean(0),
            single_elements=single_elements.mean(0),
            merged_elements=merged_elements.mean(0),
        )


class MainPreparedViewBank:
    """A's engine-facing ModelBank interface for a portable bank and the existing shared-view cache."""

    def __init__(self, bank: PortableAViewBank) -> None:
        self.bank = bank
        self.models = bank.networks
        self.nbits = bank.bit_count

    def logits_el_each(self, items: Sequence[dict], bs: int = 64) -> tuple[np.ndarray, np.ndarray]:
        physical = {item[PHYSICAL] for item in items}
        if len(physical) > 1:
            raise ValueError("A's engine must batch physical and merged views separately")
        views = [
            SpectrumView(
                mzs=item["mz"],
                intensities=item["it"],
                precursor_mz=item["prec"],
                adduct_index=item["adduct_ix"],
                energy=item["ce"],
                energy_known=item["ce_known"],
                merged_count=item["n_merged"],
                mode=item["mode"],
            )
            for item in items
        ]
        logits, elements = self.bank.view_outputs(views, physical=physical == {True})
        return logits[None, ...], elements[None, ...]


def mark_prepared_views(engine_module, feature_module) -> None:
    """Tag A's two pinned view constructors without changing how either prepares its inputs."""
    for module, owner, name, expected in (
        (engine_module, engine_module.Engine, "run", PATCHED_SHA256),
        (feature_module, feature_module, "v6_items", ENGINE_SHA["v1engine"]),
    ):
        origin = Path(module.__file__)
        if file_sha256(origin) != expected:
            raise ValueError(f"A's prepared view constructor differs: {origin}")
        source = textwrap.dedent(inspect.getsource(getattr(owner, name)))
        for suffix, physical in (("s", True), ("m", False)):
            anchor = f"items_{suffix}.append(dict("
            if source.count(anchor) != 1:
                raise ValueError(f"A's {name} has a different view constructor for {suffix}")
            source = source.replace(anchor, f"{anchor}{PHYSICAL}={physical}, ")
        namespace = {}
        exec(compile(source, str(origin), "exec", dont_inherit=True), module.__dict__, namespace)
        setattr(owner, name, namespace[name])
