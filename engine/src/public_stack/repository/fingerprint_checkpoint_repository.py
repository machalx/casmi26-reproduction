
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from src.public_stack.adduct_table import PublicAdductTable
from src.public_stack.fingerprint_bank import FingerprintNetworkBank, card_precision
from src.public_stack.fingerprint_network import SpectrumFingerprintNetwork, our_state_dict
from src.public_stack.spectral_residual_model import MANIFEST_FILE
from src.public_stack.spectrum_views import SpectrumViewReader

REPRODUCTION_ASSETS = "datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
NETWORK_A = f"{REPRODUCTION_ASSETS}/casmi26-v3-models/fpnet_0.pt"
NETWORK_B = f"{REPRODUCTION_ASSETS}/casmi26-v3-models/fpnet_1.pt"
FULL_NETWORK = f"{REPRODUCTION_ASSETS}/casmi26-fpnet-full1/fpnet_full1.pt"
FOLD_SAFE_NETWORK = "datasets/dmitriigluzdov/casmi26-fold-safe-fpnet/fpnet_fold0.pt"
CHANNEL_BANK = (NETWORK_A, NETWORK_B, FOLD_SAFE_NETWORK)
# The one architecture this repository builds; a checkpoint that names another is refused.
BUILT_ARCHITECTURE = "fpnet"
DEFAULT_HEADS = 8
BIT_SELECTION_FILE = "fp_bits.npy"


# Slot files loaded in this process, by file and device: one slot file is one network however many places it fills.
_SLOT_NETWORKS: dict[tuple[Path, str], SpectrumFingerprintNetwork] = {}


class FingerprintCheckpointRepository:
    """Loads their fingerprint networks. `input_folder` is the folder their datasets are mounted in. `overrides`
    are checkpoint files in their format that stand in a network's place, by its path (`NETWORK_A`): a run's
    fingerprint slots (`fingerprint_slots.py`), their hashes already checked. A slot file is loaded once in a process
    for each device, and every consumer and every place it fills reads that one network."""

    def __init__(
        self, input_folder: Path, adduct_table: PublicAdductTable, overrides: Mapping[str, Path] | None = None
    ):
        self.input_folder = input_folder
        self.adduct_table = adduct_table
        self.overrides = dict(overrides or {})

    def path(self, relative: str) -> Path:
        return self.input_folder / relative

    def load(self, relative: str, device: torch.device) -> SpectrumFingerprintNetwork:
        """The network of the checkpoint at `relative` (`NETWORK_A`), or of the slot file standing in its place, on
        `device`, in evaluation mode. Raises ValueError for a checkpoint of another architecture, and when a tensor
        does not fit the network."""
        override = self.overrides.get(relative)
        if override is None:
            return self._read(self.path(relative), relative, device)
        key = (override.resolve(), str(device))
        if key not in _SLOT_NETWORKS:
            _SLOT_NETWORKS[key] = self._read(override, relative, device)
        return _SLOT_NETWORKS[key]

    def _read(self, path: Path, relative: str, device: torch.device) -> SpectrumFingerprintNetwork:
        if path.name == MANIFEST_FILE:
            raise ValueError("A portable spectral residual slot must be loaded through its complete view bank")
        stored = torch.load(path, map_location="cpu", weights_only=True)
        architecture = stored.get("arch", BUILT_ARCHITECTURE)
        if architecture != BUILT_ARCHITECTURE:
            raise ValueError(f"{relative} is a checkpoint of the architecture {architecture!r}, which is not built")
        network = SpectrumFingerprintNetwork(
            bits=int(stored["nbits"]),
            adducts=self.adduct_table.places,
            width=int(stored["d"]),
            layers=int(stored["layers"]),
            heads=int(stored.get("heads", DEFAULT_HEADS)),
        )
        try:
            network.load_state_dict(our_state_dict(stored["model"]))
        except (KeyError, RuntimeError) as error:
            raise ValueError(f"{relative} does not fit the fingerprint network: {error}") from error
        return network.to(device).eval()

    def selection_beside(self, relative: str) -> np.ndarray:
        """The bit selection a checkpoint's dataset ships beside it (`fp_bits.npy`): the bits its logits are over.
        Their runner refuses to start when the fold-safe network's selection is not the pool's, bit for bit."""
        override = self.overrides.get(relative)
        if override is not None and override.name == MANIFEST_FILE:
            return np.load(override.parent / "positions.npy", allow_pickle=False)
        return np.load(self.path(relative).parent / BIT_SELECTION_FILE)

    def bank_networks(
        self, device: torch.device, names: tuple[str, ...] = CHANNEL_BANK
    ) -> list[SpectrumFingerprintNetwork]:
        """The networks of a bank in its order; the channel's three when no names are given. One slot file in several
        places is one member: a bank of their A, B and fold0 that one file fills is a bank of one network."""
        return list(dict.fromkeys(self.load(relative, device) for relative in names))

    def view_bank(self, device: torch.device, names: tuple[str, ...], consumer: str) -> FingerprintNetworkBank:
        from src.public_stack.a_fingerprint_release import PortableAViewBank, portable_slot

        portable = portable_slot(self.overrides, names)
        if portable is not None:
            return PortableAViewBank(portable, device, consumer)
        return FingerprintNetworkBank(
            SpectrumViewReader(self.adduct_table), self.bank_networks(device, names), device, card_precision(device)
        )
