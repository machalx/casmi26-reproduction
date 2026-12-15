"""Serve the exact S69 main fingerprint axes using fitted project outputs."""

import torch
from torch import nn

from src.public_stack.fingerprint_union import PUBLISHED_BITS, PUBLISHED_SELECTION_FILE_SHA256
from src.public_stack.native_fingerprint import NativeFingerprintFamily

PUBLIC_MAIN_BITS_SHA256 = PUBLISHED_SELECTION_FILE_SHA256
PUBLIC_MAIN_BITS = PUBLISHED_BITS


def ordered_positions(positions: torch.Tensor) -> torch.Tensor:
    if positions.ndim != 1 or positions.dtype not in (torch.int32, torch.int64) or not len(positions):
        raise ValueError("Fingerprint axes must be a nonempty integer vector")
    if positions[0] < 0 or torch.any(positions[1:] <= positions[:-1]):
        raise ValueError("Fingerprint axes must be distinct and increasing")
    return positions.to(dtype=torch.int64, device="cpu")


def projection_axes(native: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the covered destinations and their matching source row indices in output order."""
    native = ordered_positions(native)
    target = ordered_positions(target)
    indices = torch.searchsorted(native, target).clamp(max=len(native) - 1)
    return native[indices] == target, indices


@torch.no_grad()
def splice_readout(
    native: nn.Linear,
    native_positions: torch.Tensor,
    target: torch.Tensor,
    fitted: nn.Linear | None,
    fitted_positions: torch.Tensor | None,
) -> nn.Linear:
    """Retain the original learned rows and insert the learned missing rows in the public output order."""
    covered, source = projection_axes(native_positions, target)
    required = target[~covered]
    if native.out_features != len(native_positions):
        raise ValueError("Native output rows and axis metadata disagree")
    if len(required):
        if (
            fitted is None
            or fitted_positions is None
            or not torch.equal(required, fitted_positions)
            or (fitted.in_features, fitted.out_features) != (native.in_features, len(required))
        ):
            raise ValueError(f"A fitted readout for exactly {len(required)} missing fingerprint rows is required")
    elif fitted is not None or fitted_positions is not None:
        raise ValueError("The target axes already have learned outputs")
    device, dtype = native.weight.device, native.weight.dtype
    project = nn.Linear(native.in_features, len(target), device=device, dtype=dtype)
    project.weight[covered] = native.weight[source[covered]]
    project.bias[covered] = native.bias[source[covered]]
    if fitted is not None:
        project.weight[~covered] = fitted.weight.to(device=device, dtype=dtype)
        project.bias[~covered] = fitted.bias.to(device=device, dtype=dtype)
    return project


class FingerprintReadoutFeatures:
    """Read the exact frozen activations entering the native fingerprint output layer."""

    def __init__(self, family: NativeFingerprintFamily):
        self.family = family

    @torch.no_grad()
    def features(self, inputs: tuple[torch.Tensor, ...], context: torch.Tensor | None = None) -> torch.Tensor:
        layer = self.family.network.bit_head[-1]
        capture = []
        handle = layer.register_forward_pre_hook(lambda module, args: capture.append(args[0]))
        try:
            self.family.network(*inputs, spectrum_context=context)
        finally:
            handle.remove()
        (features,) = capture
        return features
