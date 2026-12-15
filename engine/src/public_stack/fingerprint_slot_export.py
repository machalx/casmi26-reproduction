"""The export and output check of fingerprint slot files (`fingerprint_slots.py` describes the slots and what a
slot file is): a native release, or their own checkpoint, written as one of their checkpoints and read back through
our loader on one view of each of their 60 adduct places."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.common.content_hash import file_sha256
from src.public_stack.adduct_table import FIRST_ADDUCTS, NETWORK_ADDUCTS, PublicAdductTable
from src.public_stack.channel_gate_calibration import CHANNEL_GATES_FILE, CHANNEL_SLOTS, ChannelGateCalibration
from src.public_stack.datamodels import SpectrumView
from src.public_stack.fingerprint_bank import spectrum_view_tensors
from src.public_stack.fingerprint_network import SpectrumFingerprintNetwork, their_state_dict
from src.public_stack.fingerprint_slots import (
    PORTABLE_BANKS,
    SLOTS,
    SLOTS_FILE,
    FingerprintSlots,
    SlotFile,
    slot_network,
)
from src.public_stack.fingerprint_union import PUBLISHED_BITS, verify_published_positions
from src.public_stack.native_fingerprint import MODEL_FILE, NativeFingerprintFamily
from src.public_stack.native_fingerprint_bank import NATIVE_FINGERPRINT_FILES, native_fingerprint_directory
from src.public_stack.repository.fingerprint_checkpoint_repository import FingerprintCheckpointRepository
from src.public_stack.spectral_residual_model import HEAD_FILE, MANIFEST_FILE

PUBLISHED_SOURCE = "published"
CHECK_ENERGIES = (None, 35.0)


def their_adduct_order(adducts: tuple[str, ...]) -> torch.Tensor:
    """For each of their 60 places, the place of the same ion in a release's table; unknown to unknown."""
    places = {name: place for place, name in enumerate(adducts)}
    missing = sorted(set(FIRST_ADDUCTS) - places.keys())
    if missing:
        raise ValueError(f"the release has no vector for the test's adducts {missing}")
    return torch.tensor([places.get(name, len(adducts)) for name in NETWORK_ADDUCTS] + [len(adducts)])


def slot_checkpoint(
    network: SpectrumFingerprintNetwork, adducts: tuple[str, ...] | None, step: int, project: Mapping[str, object]
) -> dict:
    """The network as one of their checkpoints, with its adduct vectors in their table's places. `adducts` is the
    network's own table (a release's); None when it is already theirs."""
    state = {name: tensor.detach().cpu().clone() for name, tensor in network.state_dict().items()}
    if adducts is not None:
        state["adduct_embedding.weight"] = state["adduct_embedding.weight"][their_adduct_order(adducts)]
    blocks = network.attention_blocks
    return {
        "model": their_state_dict(state),
        "step": int(step),
        "nbits": int(network.bits),
        "d": int(network.adduct_embedding.embedding_dim),
        "layers": len(blocks),
        "heads": int(blocks[0].heads),
        "arch": "fpnet",
        "project": dict(project),
    }


def check_views() -> list[SpectrumView]:
    """One view of each of their 60 adduct places, in both modes, with an unknown and a known energy."""
    rng = np.random.default_rng(60)
    views = []
    for place in range(len(NETWORK_ADDUCTS) + 1):
        for energy in CHECK_ENERGIES:
            peaks = np.sort(rng.uniform(40, 380, 12)).astype(np.float32)
            views.append(
                SpectrumView(
                    mzs=peaks,
                    intensities=np.sqrt(rng.uniform(0.01, 1, 12)).astype(np.float32),
                    precursor_mz=400.0 + place,
                    adduct_index=place,
                    energy=0.0 if energy is None else energy,
                    energy_known=float(energy is not None),
                    merged_count=1 + place % 3,
                    mode=1 if place % 2 == 0 else -1,
                )
            )
    return views


@torch.no_grad()
def _outputs(network: torch.nn.Module, views: list[SpectrumView], adducts: torch.Tensor | None) -> torch.Tensor:
    inputs = list(spectrum_view_tensors(views, torch.device("cpu")))
    if adducts is not None:
        inputs[4] = adducts[inputs[4]]
    bits, elements = network.eval()(*inputs)
    return torch.cat([bits, elements], 1)


def _release_network(data: Path, name: str) -> tuple[SpectrumFingerprintNetwork, tuple[str, ...], int, dict]:
    folder = native_fingerprint_directory(data, name)
    family = NativeFingerprintFamily.load(folder, torch.device("cpu"))
    if family.metadata.get("context") is not None:
        raise ValueError(f"{name} reads measured context; a slot reads raw peaks only")
    verify_published_positions(family.positions)
    recipe = family.metadata["recipe"]
    release = {
        "name": name,
        "model_sha256": file_sha256(folder / MODEL_FILE),
        "weights_sha256": family.metadata["weights_sha256"],
        "positions_sha256": family.metadata["positions_sha256"],
        "fit_manifest_sha256": family.metadata["fit_manifest_sha256"],
        "updates": int(family.metadata["updates"]),
        "seed": int(recipe["seed"]),
        "training_code": str(recipe.get("training_code", "")),
    }
    return family.network, family.config.adducts, int(family.metadata["updates"]), release


def _write_manifest(folder: Path, manifest: FingerprintSlots, calibration: Path | None) -> FingerprintSlots:
    if calibration is not None:
        raw = calibration.read_bytes()
        fitted = ChannelGateCalibration.model_validate_json(raw)
        parents = {name: slot.sha256 for name, slot in manifest.bindings.items() if name in CHANNEL_SLOTS}
        main_fit = manifest.bindings.get("full1")
        if (
            fitted.parents.single_main_provider != (manifest.single.sha256 if manifest.single else None)
            or not parents
            or parents != fitted.parents.channel_overrides
            or fitted.parents.main_fingerprint != (main_fit.sha256 if main_fit else "original-full1")
        ):
            raise ValueError("The fitted channel gates belong to different fingerprint slots")
        (folder / CHANNEL_GATES_FILE).write_bytes(raw)
        manifest = manifest.model_copy(
            update={
                "requires_channel_calibration": True,
                "channel_gate_sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    (folder / SLOTS_FILE).write_text(json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n")
    return manifest


def _portable_export(
    source: Path, output: Path, views: list[SpectrumView], calibration: Path | None, names: tuple[str, ...]
) -> FingerprintSlots:
    from src.public_stack.a_fingerprint_release import PortableAViewBank

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".slots-") as temporary:
        folder = Path(temporary) / output.name
        folder.mkdir()
        for name in (*NATIVE_FINGERPRINT_FILES, MANIFEST_FILE, HEAD_FILE):
            copyfile(source / name, folder / name)
        bank = PortableAViewBank(folder / MANIFEST_FILE, torch.device("cpu"), "slot export")
        observed, elements = bank.view_outputs(views)
        raw, merged_elements = bank.view_outputs(views, physical=False)
        if np.array_equal(observed, raw) or not np.array_equal(elements, merged_elements):
            raise ValueError("The A portable export must change only the physical-view fingerprint logits")
        record = SlotFile(
            file=MANIFEST_FILE,
            sha256=file_sha256(folder / MANIFEST_FILE),
            source=source.name,
            checked_views=len(views),
        )
        manifest = FingerprintSlots(slots=dict.fromkeys(names, record), requires_channel_calibration=True)
        manifest = _write_manifest(folder, manifest, calibration)
        folder.rename(output)
    return manifest


def export_fingerprint_slots(
    data: Path, inputs: Path, sources: Mapping[str, str], output: Path, *, calibration: Path | None = None
) -> FingerprintSlots:
    """Write each slot's checkpoint from its source, check its outputs and write `slots.json`. A source is a native
    release's name under `data`, `published` for their own checkpoint of that slot under `inputs`, or
    `published:SLOT` for their checkpoint of another slot (their A alone in every slot)."""
    if output.exists():
        raise FileExistsError(output)
    if set(sources) == {"single"}:
        source = native_fingerprint_directory(data, sources["single"])
        return _portable_export(source, output, check_views(), calibration, ("single",))
    if not sources or not set(sources) <= set(SLOTS):
        raise ValueError(f"fingerprint slots are some of {SLOTS}")
    releases = {
        native_fingerprint_directory(data, source)
        for source in sources.values()
        if source != PUBLISHED_SOURCE and not source.startswith(f"{PUBLISHED_SOURCE}:")
    }
    portable = {path for path in releases if (path / MANIFEST_FILE).is_file()}
    if portable:
        if len(set(sources.values())) != 1 or set(sources) not in PORTABLE_BANKS:
            raise ValueError("A portable release must fill all four slots or all three PubChem channel slots")
        return _portable_export(next(iter(portable)), output, check_views(), calibration, tuple(sources))
    theirs = FingerprintCheckpointRepository(inputs, PublicAdductTable())
    views = check_views()
    output.parent.mkdir(parents=True, exist_ok=True)
    slots = {}
    with TemporaryDirectory(dir=output.parent, prefix=".slots-") as temporary:
        folder = Path(temporary) / output.name
        folder.mkdir()
        written: dict[str, tuple[Path, torch.nn.Module, torch.Tensor | None, dict | None]] = {}
        for slot, given in sorted(sources.items()):
            source = f"{PUBLISHED_SOURCE}:{slot}" if given == PUBLISHED_SOURCE else given
            if source in written:
                # One source in several slots is one file, which a process loads once and runs once.
                path, network, adducts, release = written[source]
            elif source.startswith(f"{PUBLISHED_SOURCE}:"):
                theirs_slot = source.partition(":")[2]
                original = torch.load(theirs.path(slot_network(theirs_slot)), map_location="cpu", weights_only=True)
                network = theirs.load(slot_network(theirs_slot), torch.device("cpu"))
                checkpoint = slot_checkpoint(network, None, original["step"], {"source": source})
                if checkpoint["model"].keys() != original["model"].keys() or not all(
                    torch.equal(checkpoint["model"][key], original["model"][key]) for key in original["model"]
                ):
                    raise ValueError(f"their {theirs_slot} checkpoint does not survive the export unchanged")
                path, adducts, release = folder / f"{PUBLISHED_SOURCE}-{theirs_slot}.pt", None, None
                torch.save(checkpoint, path)
                written[source] = (path, network, adducts, release)
            else:
                network, own_adducts, updates, release = _release_network(data, source)
                if network.bits != PUBLISHED_BITS:
                    raise ValueError(f"{source} does not predict the published positions")
                adducts = their_adduct_order(own_adducts)
                path = folder / f"{source}.pt"
                torch.save(slot_checkpoint(network, own_adducts, updates, {"source": source} | release), path)
                written[source] = (path, network, adducts, release)
            reread = FingerprintCheckpointRepository(inputs, PublicAdductTable(), {slot_network(slot): path})
            served = reread.load(slot_network(slot), torch.device("cpu"))
            if not torch.equal(_outputs(served, views, None), _outputs(network, views, adducts)):
                raise ValueError(f"the {slot} slot file does not reproduce its source's outputs")
            slots[slot] = SlotFile(
                file=path.name, sha256=file_sha256(path), source=source, release=release, checked_views=len(views)
            )
        changes_channel = any(
            slot != "full1" and record.source != f"{PUBLISHED_SOURCE}:{slot}" for slot, record in slots.items()
        )
        manifest = FingerprintSlots(slots=slots, requires_channel_calibration=changes_channel)
        manifest = _write_manifest(folder, manifest, calibration)
        folder.rename(output)
    return manifest
