"""The single published fold0 checkpoint, isolated from the historical public stack."""

import json
from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.common.content_hash import content_sha256, file_sha256
from src.public_stack.adduct_table import ADDUCT_ROWS, PublicAdductTable
from src.public_stack.datamodels import ChannelConfig, QuerySpectrum
from src.public_stack.fingerprint_bank import FingerprintNetworkBank, card_precision
from src.public_stack.fingerprint_network import SpectrumFingerprintNetwork, our_state_dict
from src.public_stack.fitted_bit_selection import pack_structures
from src.public_stack.rte_fingerprint_scorer import score_selected_bits
from src.public_stack.selected_fingerprint import RAW_BITS, RAW_BLOCKS
from src.public_stack.spectrum_views import SpectrumViewReader
from src.spectra.datamodels import Spectrum

PUBLISHED_FOLD0_RELEASE = "published-fold0-82855"
PUBLISHED_FOLD0_FILES = ("model.json", "weights.pt", "fp_bits.npy", "CREDITS.md")
SOURCE_CHECKPOINT = "fpnet_fold0.pt"
SOURCE_CHECKPOINT_SHA256 = "ddf6eaaa8e541a16e3f0357ed30f0346e529054f75d5619aedb6024dcb1bd7f0"
SOURCE_LAYOUT_SHA256 = "c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677"
TENSOR_SHA256 = "5979382f8fa9bde079020926d9ddfdddb4fa22d69a4f42076dd4c1aa9bc8526e"
ADDUCT_ROWS_SHA256 = "880b7a006d503447ec35173a93be6993dedc21b4d985fa1257d7213be2afd2ea"
# Exact shape and training step from the pinned original file.
CONFIG = {"nbits": 10226, "d": 512, "layers": 8, "heads": 8, "step": 82855}
SOURCE = "https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet"
LAYOUT_SOURCE = "https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v2-pool"
ARCHITECTURE_SOURCE = "https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v3-models"
COMPETITION_TERMS = "https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules"
COCONUT = "https://coconut.naturalproducts.net/download"
CREDITS = f"""# Published fold0 FPNet

Dmitrii Gluzdov trained and released the original 82,855-update `fpnet_fold0.pt`.
The tensor names are converted to match this project's inference code. The values
and the selected bit-position file are unchanged. The source checkpoint and
competition-derived material are subject to the CASMI 2026 competition terms
(non-commercial use and attribution). The Apache-2.0 training scripts have separate
terms. [Checkpoint and terms]({SOURCE}) · [Competition terms]({COMPETITION_TERMS})

Ahmed Berat Özer published the original FPNet architecture, adduct mapping,
preprocessing and bit selection. Özer's published `casmi` source code is MIT.
The original source terms for the bit indices continue to apply. Enveda provided
the official competition training spectra. The decoy pool is built from the
competition training structures and COCONUT structures, under CC BY 4.0 as
credited by the pool author. Credit Venkata Chandrasekhar and collaborators for
COCONUT. [Architecture]({ARCHITECTURE_SOURCE}) ·
[Bit selection and decoy pool]({LAYOUT_SOURCE}) · [COCONUT]({COCONUT})
"""


def published_fold0_directory(data: Path) -> Path:
    return data / "models" / "published_fingerprint" / PUBLISHED_FOLD0_RELEASE


def _provenance(adduct_table: PublicAdductTable) -> dict:
    rows = sorted(ADDUCT_ROWS, key=lambda row: adduct_table.index(row[0]))
    if content_sha256(rows) != ADDUCT_ROWS_SHA256 or adduct_table.places != len(rows) + 1:
        raise ValueError("The published fold0 adduct mapping changed")
    return {
        "release": PUBLISHED_FOLD0_RELEASE,
        "origin": "original-public-checkpoint",
        "source": SOURCE,
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "source_layout": LAYOUT_SOURCE,
        "source_layout_sha256": SOURCE_LAYOUT_SHA256,
        "tensors_sha256": TENSOR_SHA256,
        "raw_blocks": [list(block) for block in RAW_BLOCKS],
        "adduct_names": [name for name, *_ in rows],
        "adduct_rows_sha256": ADDUCT_ROWS_SHA256,
        "unknown_adduct_index": len(rows),
        "architecture_source": ARCHITECTURE_SOURCE,
        "original_model": CONFIG,
        "views": "single-and-merged",
        "licence_terms": COMPETITION_TERMS,
        "credits_sha256": sha256(CREDITS.encode()).hexdigest(),
    }


def _validate_tensors(tensors: Mapping[str, torch.Tensor]) -> None:
    if not isinstance(tensors, dict) or not all(
        isinstance(name, str) and isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float32
        for name, tensor in tensors.items()
    ):
        raise ValueError("The published fold0 release needs a tensor-only float32 state")
    if _tensor_content_sha256(tensors) != TENSOR_SHA256:
        raise ValueError("The published fold0 tensor content differs from the original checkpoint")


def _tensor_content_sha256(tensors: Mapping[str, torch.Tensor]) -> str:
    return content_sha256(
        {
            name: (
                str(tensor.dtype),
                tensor.shape,
                sha256(tensor.contiguous().numpy().astype("<f4", copy=False)).hexdigest(),
            )
            for name, tensor in tensors.items()
        }
    )


def _positions(path: Path) -> np.ndarray:
    if file_sha256(path) != SOURCE_LAYOUT_SHA256:
        raise ValueError("The published fold0 bit layout differs from the original positions")
    selection = np.load(path, allow_pickle=False)
    if (
        selection.shape != (CONFIG["nbits"],)
        or selection.dtype != np.int32
        or np.any(selection[1:] <= selection[:-1])
        or selection[0] < 0
        or selection[-1] >= RAW_BITS
    ):
        raise ValueError("The published fold0 bit layout is inconsistent with its output")
    selection.flags.writeable = False
    return selection


def import_published_fold0(source: Path, destination: Path) -> None:
    """Publish the pinned original tensor values and their unchanged bit layout as a standalone asset."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    checkpoint = source / SOURCE_CHECKPOINT
    layout = source / "fp_bits.npy"
    if file_sha256(checkpoint) != SOURCE_CHECKPOINT_SHA256:
        raise ValueError("The source file differs from the pinned published fold0 checkpoint")
    _positions(layout)
    stored = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if any(stored[key] != value for key, value in CONFIG.items()):
        raise ValueError("The published fold0 checkpoint architecture or update count changed")
    state = our_state_dict(stored["model"])
    _validate_tensors(state)
    provenance = _provenance(PublicAdductTable())
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        release = Path(temp) / "release"
        release.mkdir()
        copyfile(layout, release / "fp_bits.npy")
        _positions(release / "fp_bits.npy")
        (release / "CREDITS.md").write_bytes(CREDITS.encode())
        weights = release / "weights.pt"
        torch.save(state, weights)
        provenance["weights_sha256"] = file_sha256(weights)
        (release / "model.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        release.rename(destination)


class PublishedFold0:
    """Only the original fold0, with its original spectral views and fingerprint positions."""

    def __init__(self, network: FingerprintNetworkBank, positions: np.ndarray, adducts: Sequence[str]):
        self.network = network
        self.positions = positions
        self.adducts = frozenset(adducts)

    @classmethod
    def load(cls, directory: Path, device: torch.device) -> "PublishedFold0":
        adduct_table = PublicAdductTable()
        expected = _provenance(adduct_table)
        metadata = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        weights_sha256 = metadata.pop("weights_sha256", None)
        weights = directory / "weights.pt"
        if (
            metadata != expected
            or file_sha256(directory / "CREDITS.md") != expected["credits_sha256"]
            or weights_sha256 != file_sha256(weights)
        ):
            raise ValueError("The published fold0 release hashes or source provenance changed")
        positions = _positions(directory / "fp_bits.npy")
        state = torch.load(weights, weights_only=True, map_location="cpu")
        _validate_tensors(state)
        network = SpectrumFingerprintNetwork(
            bits=CONFIG["nbits"],
            adducts=adduct_table.places,
            width=CONFIG["d"],
            layers=CONFIG["layers"],
            heads=CONFIG["heads"],
        )
        network.load_state_dict(state)
        bank = FingerprintNetworkBank(
            SpectrumViewReader(adduct_table), [network.to(device).eval()], device, card_precision(device)
        )
        return cls(bank, positions, expected["adduct_names"])

    def scores(
        self,
        spectra: Sequence[QuerySpectrum],
        candidates: Sequence[str],
        config: ChannelConfig,
        packed: Callable[[Sequence[str]], np.ndarray] = pack_structures,
        *,
        measured: Sequence[Spectrum] | None = None,
    ) -> np.ndarray | None:
        """Score the selected bits using the bank's single and merged spectrum views."""
        logits = self.network.molecule_logits(spectra[: config.spectra_read])
        if logits is None:
            return None
        weights = logits.scaled_mean(config.logit_scale)
        if not np.isfinite(weights).all():
            raise ValueError("Published fold0 fingerprint logits are nonfinite")
        return score_selected_bits(candidates, self.positions, weights, packed)
