"""Portable serving checkpoints for the in-house spectral fingerprint network."""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from pydantic import Field, model_validator
from torch import nn
from torch.nn import functional

from src.common.content_hash import file_sha256
from src.common.datamodels import FrozenModel
from src.public_stack.adduct_table import PublicAdductTable
from src.public_stack.datamodels import SpectrumView
from src.public_stack.exact_fingerprint_pilots import EXACT_PILOT_STEPS, EXACT_RAW_FIT_SHA, HARD_PILOT, PCA_PILOT
from src.public_stack.fingerprint_bank import FingerprintNetworkBank, card_precision, spectrum_view_tensors
from src.public_stack.fingerprint_network import SpectrumFingerprintNetwork
from src.public_stack.fingerprint_union import (
    PUBLISHED_CREDIT,
    PUBLISHED_SELECTION_FILE_SHA256,
    PUBLISHED_SELECTION_VALUES_SHA256,
    UNION_LAYOUT,
    UNION_SUPERVISION,
    published_indices,
    verify_published_positions,
)
from src.public_stack.selected_fingerprint import FIRST_BLOCK_BITS, RAW_BITS, RAW_BLOCKS, SELECTED_LAYOUT
from src.public_stack.spectrum_views import (
    ABOVE_PRECURSOR,
    INTENSITY_FLOOR,
    MERGE_TOLERANCE,
    MOST_MERGED,
    MOST_PEAKS,
    SpectrumViewReader,
)

MODEL_FILE = "model.json"
POSITIONS_FILE = "positions.npy"
WEIGHTS_FILE = "weights.pt"
ARCHITECTURE = "native-spectrum-fingerprint-v1"
CONTEXT_VALUES = 384
RTE_NATIVE_VALUES = 256
CONTEXT_WEIGHT = "context_projection.weight"
CONTEXT_POLICY = "single physical acquisition"
MATURE_CONTINUATION_ROLE = "mature-single-view-continuation"
FULL_CONTEXT_ROLE = "published-budget-fold0-measured-pca384"
FULL_CONTEXT_FALLBACK = "unconditioned merged or unsupported views"
RAW_FULL_FIT_SHA = "6ae9aec3d7f05c7a326460bd792d2ef10492bdf9cd87d1fccab54b8b18e7fb83"
EXACT_PUBLISHED_TARGET = "exact-published-fold0"
EXACT_PUBLISHED_VOCABULARY = {
    "kind": EXACT_PUBLISHED_TARGET,
    "credit": PUBLISHED_CREDIT,
    "source_positions_sha256": PUBLISHED_SELECTION_FILE_SHA256,
    "source_axes_values_sha256": PUBLISHED_SELECTION_VALUES_SHA256,
    "base_fit_manifest_sha256": RAW_FULL_FIT_SHA,
    "shared_labels_sha256": "05d4a6fc4207bb1c906c31647029df591c8a7cc67383f05941e8502675194ee5",
    "labels": "RDKit fingerprints of the admitted fit gallery structures",
}

EVERYTHING_FULL_FIT_SHA = "0e6148ff82d80911447fcf9e7f8712b295b6ff3808829b31d7d8da780fc163b9"
EXACT_EVERYTHING_VOCABULARY = EXACT_PUBLISHED_VOCABULARY | {
    "base_fit_manifest_sha256": EVERYTHING_FULL_FIT_SHA,
    "shared_labels_sha256": "5f2a54385d70cff23da046d830c818237ab412a2af3cce7ae892601be39bfca6",
    "labels": "RDKit fingerprints of the everything fit gallery structures, every held-out reservation lifted",
}
# Each audited exact-layout fit by its base fit manifest. A release binds to one of these vocabularies.
EXACT_VOCABULARIES = {
    vocabulary["base_fit_manifest_sha256"]: vocabulary
    for vocabulary in (EXACT_PUBLISHED_VOCABULARY, EXACT_EVERYTHING_VOCABULARY)
}
# s0's own exact-layout fit (the everything fit's labels on the published 10,226 positions), the parent fit of the

EVERYTHING_EXACT_FIT_SHA = "37cca7f60a6a833e8b29b748b408667d85e0813a7598da9c1eb779c721cb321f"
ONEW_FIT_ROLE = "everything-exact-plus-onew-fit"
# A release continued from a finished from-random release's private final state, which its recipe pins.
FROM_RANDOM, CONTINUED = "from-random", "continued-from-final-state"
CONTINUATION_PARENT_FIELDS = (
    "parent_state_sha256",
    "parent_model_sha256",
    "parent_weights_sha256",
    "parent_fit_manifest_sha256",
)
READER = {
    "version": "physical-spectrum-views-v1",
    "most_peaks": MOST_PEAKS,
    "above_precursor": ABOVE_PRECURSOR,
    "min_relative_intensity": INTENSITY_FLOOR,
    "intensity_transform": "square-root",
    "merge_tolerance_da": MERGE_TOLERANCE,
    "most_merged": MOST_MERGED,
}


def acquisition_context(values: torch.Tensor, kept_values: int) -> torch.Tensor:
    """Keep the original projection width while suppressing the unused suffix."""
    if kept_values == CONTEXT_VALUES:
        return values
    if kept_values == 0:
        return torch.zeros_like(values)
    return functional.pad(values[..., :kept_values], (0, CONTEXT_VALUES - kept_values))


@torch.no_grad()
def apply_rounded_precursor_filter(network: SpectrumFingerprintNetwork) -> None:
    """Fold the mean Fourier features across a 0.1 Da bin into the two input projections."""
    for wave, layer, first in (
        (network.precursor_waves, network.acquisition_layer, 0),
        (network.loss_waves, network.peak_layer, network.peak_mz_waves.angular_rates.numel() * 2),
    ):
        gain = torch.sinc(wave.angular_rates * 0.05 / torch.pi).repeat(2)
        layer.weight[:, first : first + len(gain)].mul_(gain)


class NativeFingerprintConfig(FrozenModel):
    adducts: tuple[str, ...]
    width: int = Field(default=512, gt=0)
    layers: int = Field(default=8, gt=0)
    heads: int = Field(default=8, gt=0)
    dropout: float = Field(default=0.1, ge=0, lt=1)

    @model_validator(mode="after")
    def valid_shape(self):
        if not self.adducts or len(set(self.adducts)) != len(self.adducts) or not all(self.adducts):
            raise ValueError("the adduct order must contain distinct nonempty names")
        if self.width % 8 or self.width % self.heads:
            raise ValueError("the width must support both wave tables and the attention heads")
        return self

    def view_reader(self) -> SpectrumViewReader:
        return SpectrumViewReader(PublicAdductTable(network_names=self.adducts))

    def network(self, bits: int) -> SpectrumFingerprintNetwork:
        return SpectrumFingerprintNetwork(
            bits, len(self.adducts) + 1, self.width, self.layers, self.heads, self.dropout
        )


class NativeFingerprintFamily:
    """A native network, its matching seven-block bit positions, and the same view reader used in fit."""

    def __init__(
        self,
        config: NativeFingerprintConfig,
        network: SpectrumFingerprintNetwork,
        positions: np.ndarray,
        device: torch.device,
        metadata: dict,
        projection: nn.Linear | None = None,
    ):
        self.config = config
        self.positions = positions
        self.metadata = metadata
        self.view_reader = config.view_reader()
        self.network = network.to(device).eval()
        self.device = device
        self._bank = FingerprintNetworkBank(self.view_reader, [self.network], device, card_precision(device))
        self._projection = None if projection is None else projection.to(device).eval()
        self._kept_values = metadata.get("context", {}).get("kept_values", CONTEXT_VALUES)
        self.published_indices = (
            published_indices(positions, metadata["union"]) if metadata["layout"] == UNION_LAYOUT else None
        )

    @property
    def bank(self) -> FingerprintNetworkBank:
        if self._projection is not None:
            raise ValueError("the conditioned checkpoint requires measured PCA384 vectors for its single views")
        return self._bank

    @classmethod
    def load(
        cls,
        directory: Path,
        device: torch.device,
        *,
        fit_manifest_sha256: str | None = None,
        channel_sha256: str | None = None,
    ) -> "NativeFingerprintFamily":
        metadata = json.loads((directory / MODEL_FILE).read_text(encoding="utf-8"))
        if (
            metadata["architecture"] != ARCHITECTURE
            or metadata["layout"] not in (SELECTED_LAYOUT, UNION_LAYOUT)
            or tuple(map(tuple, metadata["blocks"])) != RAW_BLOCKS
            or metadata["reader"] != READER
        ):
            raise ValueError("the checkpoint expects another fingerprint layout or spectrum reader")
        if fit_manifest_sha256 is not None and metadata["fit_manifest_sha256"] != fit_manifest_sha256:
            raise ValueError("the model was fitted to a different audited release")
        context = metadata.get("context")
        expected_channel = None if context is None else context["channel_sha256"]
        if channel_sha256 != expected_channel:
            raise ValueError("the conditioned checkpoint requires its exact PCA384 release hash")
        if context is not None and (
            context["values"] != CONTEXT_VALUES
            or context["policy"] != CONTEXT_POLICY
            or type(context.get("kept_values", CONTEXT_VALUES)) is not int
            or context.get("kept_values", CONTEXT_VALUES) not in (RTE_NATIVE_VALUES, CONTEXT_VALUES)
        ):
            raise ValueError("the conditioned checkpoint has an invalid single-acquisition input mask")
        if (
            context is not None
            and "fallback" in context
            and (
                context["fallback"] != FULL_CONTEXT_FALLBACK
                or context.get("base_fit_manifest_sha256") != RAW_FULL_FIT_SHA
                or context.get("kept_values") != CONTEXT_VALUES
            )
        ):
            raise ValueError("the full native challenger requires its pinned raw fit and unconditioned fallback")
        if metadata["layout"] == UNION_LAYOUT and (
            context is None
            or context.get("kept_values", CONTEXT_VALUES) != CONTEXT_VALUES
            or metadata["recipe"].get("structural_supervision") not in UNION_SUPERVISION.values()
        ):
            raise ValueError("the union pilot expects the audited full PCA384 context and its supervised block")
        for filename, hash_key in ((WEIGHTS_FILE, "weights_sha256"), (POSITIONS_FILE, "positions_sha256")):
            if file_sha256(directory / filename) != metadata[hash_key]:
                raise ValueError(f"{filename} differs from the native fingerprint manifest")
        positions = np.load(directory / POSITIONS_FILE, allow_pickle=False)
        _verify_positions(positions)
        if "target_vocabulary" in metadata:
            _verify_exact_targets(metadata["target_vocabulary"], positions, metadata["recipe"])
            if metadata["layout"] != SELECTED_LAYOUT:
                raise ValueError("the exact layout release requires selected bits in their original order")
            _verify_exact_pilot(metadata["recipe"], metadata["updates"], context)
        if metadata["bits"] != len(positions) or metadata["updates"] < 1:
            raise ValueError("the checkpoint has inconsistent bit dimensions or no fitted updates")
        config = NativeFingerprintConfig.model_validate(metadata["config"])
        network = config.network(len(positions))
        tensors = torch.load(directory / WEIGHTS_FILE, weights_only=True, map_location="cpu")
        projection = None
        if context is not None:
            projection = nn.Linear(CONTEXT_VALUES, config.width, bias=False)
            projection.load_state_dict({"weight": tensors.pop(CONTEXT_WEIGHT)})
        network.load_state_dict(tensors)
        return cls(config, network, positions, device, metadata, projection)

    @torch.no_grad()
    def view_outputs_with_context(
        self,
        views: Sequence[SpectrumView],
        continuous: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One score row per single view, with one measured PCA vector from each of the same acquisitions."""
        if self._projection is None or continuous.shape != (len(views), CONTEXT_VALUES):
            raise ValueError("expected a conditioned model and one PCA384 vector per single view")
        if not len(views) or not np.isfinite(continuous).all():
            raise ValueError("expected finite context vectors for one or more measured views")
        logits, aux = [], []
        for start in range(0, len(views), 64):
            part = slice(start, start + 64)
            inputs = spectrum_view_tensors(views[part], self.device)
            vector = torch.as_tensor(continuous[part], dtype=torch.float32, device=self.device)
            with self._bank._mixed_precision():
                context = self._projection(acquisition_context(vector, self._kept_values))
                bits, elements = self.network(*inputs, spectrum_context=context)
            logits.append(bits.float().cpu().numpy())
            aux.append(elements.float().cpu().numpy())
        return np.concatenate(logits), np.concatenate(aux)

    def writer_probabilities_with_context(self, views: Sequence[SpectrumView], continuous: np.ndarray) -> np.ndarray:
        """Radius-2 Morgan probabilities in the writer's original order, one row per physical acquisition."""
        if self.published_indices is None:
            raise ValueError("the writer requires the complete 4,096-position Morgan block")
        logits, _ = self.view_outputs_with_context(views, continuous)
        return torch.from_numpy(logits[:, :FIRST_BLOCK_BITS]).sigmoid().numpy()


def _verify_positions(positions: np.ndarray) -> None:
    if (
        positions.ndim != 1
        or positions.dtype.kind not in "iu"
        or not len(positions)
        or positions[0] < 0
        or positions[-1] >= RAW_BITS
        or np.any(positions[1:] <= positions[:-1])
    ):
        raise ValueError("selected positions must be increasing distinct indices into the seven raw blocks")


def _verify_exact_targets(vocabulary: dict, positions: np.ndarray, recipe: dict) -> None:
    verify_published_positions(positions)
    policy = recipe.get("initialization_policy")
    if (
        vocabulary not in EXACT_VOCABULARIES.values()
        or recipe.get("target_supervision") != EXACT_PUBLISHED_TARGET
        or policy not in (FROM_RANDOM, CONTINUED)
        or (policy == FROM_RANDOM and "initialization" in recipe)
        or (policy == CONTINUED and not _pinned_parent(recipe.get("initialization")))
        or re.fullmatch(r"[a-f0-9]{40}", recipe.get("training_code", "")) is None
    ):
        raise ValueError("the release does not have the attributed from-random exact target recipe")


def _pinned_parent(initialization: object) -> bool:
    """A continuation names its parent's private state, portable files and fit by SHA-256, and its updates."""
    return (
        isinstance(initialization, dict)
        and all(
            re.fullmatch(r"[a-f0-9]{64}", str(initialization.get(field, ""))) for field in CONTINUATION_PARENT_FIELDS
        )
        and type(initialization.get("parent_updates")) is int
        and initialization["parent_updates"] > 0
    )


def _verify_exact_pilot(recipe: dict, updates: int, context: dict | None) -> None:
    arm = recipe.get("exact_pilot_arm")
    if arm is None:
        if context is not None:
            raise ValueError("the full direct exact-layout release requires the raw reader")
        return
    if (
        arm not in (PCA_PILOT, HARD_PILOT)
        or updates != EXACT_PILOT_STEPS
        or (context is not None) != (arm == PCA_PILOT)
        or recipe.get("exact_control_fit_sha256") != EXACT_RAW_FIT_SHA
        or re.fullmatch(r"[a-f0-9]{64}", recipe.get("exact_intervention_sha256", "")) is None
    ):
        raise ValueError("the exact-target pilot must bind its sole intervention and the fixed endpoint")


def export_native_fingerprint(
    directory: Path,
    network: SpectrumFingerprintNetwork,
    config: NativeFingerprintConfig,
    positions: np.ndarray,
    *,
    fit_manifest_sha256: str,
    updates: int,
    recipe: dict,
    conditioner: nn.Linear | None = None,
    context_source: dict | None = None,
    kept_values: int = CONTEXT_VALUES,
    union: dict | None = None,
    target_vocabulary: dict | None = None,
) -> None:
    """Stage only serving files. Optimizer state, row rosters and audit manifests stay with the fit."""
    _verify_positions(positions)
    if updates < 1 or network.bits != len(positions):
        raise ValueError("expected an updated model with one output per selected position")
    if (conditioner is None) != (context_source is None):
        raise ValueError("provide the context projection and its release together")
    if conditioner is not None and kept_values not in (RTE_NATIVE_VALUES, CONTEXT_VALUES):
        raise ValueError("conditioned checkpoints keep either the native prefix or the complete PCA vector")
    if union is not None:
        published_indices(positions, union)
        if (
            conditioner is None
            or kept_values != CONTEXT_VALUES
            or recipe.get("structural_supervision") not in UNION_SUPERVISION.values()
        ):
            raise ValueError("the union pilot expects the full context and a supervised block")
    if target_vocabulary is not None:
        _verify_exact_targets(target_vocabulary, positions, recipe)
        if union is not None:
            raise ValueError("the exact layout release requires selected bits in their original order")
        _verify_exact_pilot(recipe, updates, context_source)
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix=".native-fp-") as work:
        staged = Path(work) / directory.name
        staged.mkdir()
        tensors = {name: tensor.detach().cpu() for name, tensor in network.state_dict().items()}
        if conditioner is not None:
            tensors[CONTEXT_WEIGHT] = conditioner.weight.detach().cpu()
        torch.save(tensors, staged / WEIGHTS_FILE)
        np.save(staged / POSITIONS_FILE, positions.astype(np.int64), allow_pickle=False)
        metadata = {
            "architecture": ARCHITECTURE,
            "layout": SELECTED_LAYOUT if union is None else UNION_LAYOUT,
            "blocks": RAW_BLOCKS,
            "bits": len(positions),
            "config": config.model_dump(mode="json"),
            "reader": READER,
            "updates": updates,
            "recipe": recipe,
            "fit_manifest_sha256": fit_manifest_sha256,
            "positions_sha256": file_sha256(staged / POSITIONS_FILE),
            "weights_sha256": file_sha256(staged / WEIGHTS_FILE),
        }
        if context_source is not None:
            metadata["context"] = {
                "channel": context_source["channel"],
                "channel_sha256": context_source["channel_sha256"],
                "policy": CONTEXT_POLICY,
                "values": CONTEXT_VALUES,
                "kept_values": kept_values,
            }
            if "fallback" in context_source:
                metadata["context"].update(
                    fallback=context_source["fallback"],
                    base_fit_manifest_sha256=context_source["base_fit_manifest_sha256"],
                )
        if union is not None:
            metadata["union"] = union
        if target_vocabulary is not None:
            metadata["target_vocabulary"] = target_vocabulary
        (staged / MODEL_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staged.rename(directory)
