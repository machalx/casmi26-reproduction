
import contextlib
from collections.abc import Sequence

import numpy as np
import torch

from src.public_stack.base import BaseFingerprintLogitNetwork
from src.public_stack.datamodels import MoleculeLogits, QuerySpectrum, SpectrumView
from src.public_stack.fingerprint_network import ELEMENTS, SpectrumFingerprintNetwork
from src.public_stack.spectrum_views import SpectrumViewReader

# The views the networks read at a time.
VIEWS_AT_A_TIME = 64
# A view's merged count is given to the network over this.
MERGED_COUNT_SCALE = 4.0
# The compute capability from which a card runs the networks in bfloat16; an older one runs them in float16.
BFLOAT16_CAPABILITY = 8


def card_precision(device: torch.device) -> torch.dtype | None:
    """The precision their bank runs its networks in on `device`: bfloat16 or float16 by the card's compute
    capability, None (plain float32, no mixed precision) on a CPU.

    Example: an RTX 5070 Ti gives bfloat16, a T4 (capability 7.5) float16."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= BFLOAT16_CAPABILITY else torch.float16


class FingerprintNetworkBank(BaseFingerprintLogitNetwork):
    """Their fingerprint networks as one. The networks arrive loaded, in evaluation mode, on `device`; `precision`
    is the mixed-precision type they run in there (`card_precision`), None for plain float32.

    Example: `molecule_logits` of a molecule's first 16 spectra gives `single` and `merged`, 10,226 logits each;
    the channel fits a candidate by 1.5 x 0.5 x their sum over the candidate's set bits."""

    def __init__(
        self,
        view_reader: SpectrumViewReader,
        networks: Sequence[SpectrumFingerprintNetwork],
        device: torch.device,
        precision: torch.dtype | None = None,
    ):
        if not networks:
            raise ValueError("a bank needs a network")
        if len({network.bits for network in networks}) != 1:
            raise ValueError(f"the bank's networks predict {sorted({network.bits for network in networks})} bits")
        self.view_reader = view_reader
        self.networks = list(networks)
        self.device = device
        self.precision = precision

    @property
    def bit_count(self) -> int:
        return self.networks[0].bits

    def molecule_logits(self, spectra: Sequence[QuerySpectrum]) -> MoleculeLogits | None:
        if not spectra:
            return None
        single, single_elements = self.view_outputs(self.view_reader.single_views(spectra))
        merged, merged_elements = self.view_outputs(self.view_reader.merged_views(spectra))
        return MoleculeLogits(
            single=single.mean(0),
            merged=merged.mean(0),
            single_elements=single_elements.mean(0),
            merged_elements=merged_elements.mean(0),
        )

    @torch.no_grad()
    def view_outputs(self, views: Sequence[SpectrumView]) -> tuple[np.ndarray, np.ndarray]:
        """Each view's bit logits and element estimates, the mean over the bank's networks: two float32 arrays with a
        row a view."""
        if not views:
            return np.zeros((0, self.bit_count), np.float32), np.zeros((0, ELEMENTS), np.float32)
        logits, elements = [], []
        for first in range(0, len(views), VIEWS_AT_A_TIME):
            batch = self._batch(views[first : first + VIEWS_AT_A_TIME])
            with self._mixed_precision():
                outputs = [network(*batch) for network in self.networks]
            logits.append(torch.stack([bits.float() for bits, _ in outputs]).mean(0).cpu().numpy())
            elements.append(torch.stack([counts.float() for _, counts in outputs]).mean(0).cpu().numpy())
        return np.concatenate(logits), np.concatenate(elements)

    def _mixed_precision(self) -> contextlib.AbstractContextManager:
        if self.precision is None:
            return contextlib.nullcontext()
        return torch.autocast("cuda", dtype=self.precision)

    def _batch(self, views: Sequence[SpectrumView]) -> tuple[torch.Tensor, ...]:
        return spectrum_view_tensors(views, self.device)


def spectrum_view_tensors(views: Sequence[SpectrumView], device: torch.device) -> tuple[torch.Tensor, ...]:
    """The views as the network's nine inputs, the peaks padded with zeros to the longest view's. A view
    without a peak keeps its first, empty row as a peak."""
    longest = max(1, max(len(view.mzs) for view in views))
    mzs = np.zeros((len(views), longest), np.float32)
    intensities = np.zeros((len(views), longest), np.float32)
    padding = np.ones((len(views), longest), bool)
    for row, view in enumerate(views):
        peaks = len(view.mzs)
        mzs[row, :peaks] = view.mzs
        intensities[row, :peaks] = view.intensities
        padding[row, :peaks] = False
        if peaks == 0:
            padding[row, 0] = False

    def tensor(values: object, dtype: type) -> torch.Tensor:
        return torch.as_tensor(np.asarray(values, dtype), device=device)

    return (
        tensor(mzs, np.float32),
        tensor(intensities, np.float32),
        tensor(padding, bool),
        tensor([view.precursor_mz for view in views], np.float32),
        tensor([view.adduct_index for view in views], np.int64),
        tensor([view.energy for view in views], np.float32),
        tensor([view.energy_known for view in views], np.float32),
        tensor([view.merged_count / MERGED_COUNT_SCALE for view in views], np.float32),
        tensor([view.mode for view in views], np.float32),
    )
