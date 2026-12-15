
from collections.abc import Sequence

import numpy as np
import torch
from pydantic import ConfigDict

from src.candidates.datamodels import PooledCandidate
from src.candidates.selector_features import POOL_FEATURE_NAMES, pool_features
from src.common.datamodels import FrozenModel
from src.forward.condition_grid import GRIDS
from src.forward.datamodels import LandedSpectrum

NETWORK_FEATURE_SET = "landed-v2"
PEAKS = 16
TOKEN_FEATURES = 9
# The grid a spectrum's energy setting and adduct are read on (`ConditionGrid.place`).
GRID = GRIDS["test-v1"]
SPECTRUM_FEATURES = 3 + len(GRID.settings) + len(GRID.adducts)
# A candidate reaches a peak when this much of its generated spectrum lands on it (section 15's reading).
REACHED = 0.005


class NetworkInputs(FrozenModel):
    """One pool's inputs: [candidates, spectra, peaks, 9] tokens and their mask, [candidates, spectra, 9] the
    spectra's own numbers, [spectra] which spectra are real (a pool of no voting spectrum has none), [candidates, 36]
    `pool-v1`, and [candidates] whether each candidate has a generated spectrum."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tokens: np.ndarray
    token_mask: np.ndarray
    spectra: np.ndarray
    generated: np.ndarray
    features: np.ndarray

    def rows(self, index: np.ndarray) -> "NetworkInputs":
        return NetworkInputs(
            tokens=self.tokens[index],
            token_mask=self.token_mask[index],
            spectra=self.spectra[index],
            generated=self.generated[index],
            features=self.features[index],
        )


def network_inputs(
    pool: Sequence[PooledCandidate], rows: Sequence[LandedSpectrum], with_features: bool = True
) -> NetworkInputs:
    """`sel-n1`'s inputs of one pool and its kept landed shares (none: no spectrum voted). Without `with_features`
    the encoder's `pool-v1` inputs are zeros: the network reads the spectra alone beside form C (the arm
    `sel-n1-spectra`)."""
    count = len(pool)
    spectra = max(len(rows), 1)
    tokens = np.zeros((count, spectra, PEAKS, TOKEN_FEATURES), dtype=np.float32)
    token_mask = np.zeros((count, spectra, PEAKS), dtype=np.float32)
    numbers = np.zeros((count, spectra, SPECTRUM_FEATURES), dtype=np.float32)
    generated = np.zeros(count, dtype=bool)
    for number, row in enumerate(rows):
        if row.landed.shape[0] != count:
            raise ValueError(f"{row.molecule_id}: {row.landed.shape[0]} candidates landed, the pool has {count}")
        has = np.asarray(row.generated, dtype=bool)
        generated |= has
        shares = np.asarray(row.peak_shares, dtype=np.float64)
        order = np.argsort(-shares, kind="stable")
        kept = order[:PEAKS]
        rank = np.empty(len(shares))
        rank[order] = np.arange(1, len(shares) + 1)
        landed = np.clip(np.asarray(row.landed, dtype=np.float64)[:, kept], 0.0, None)
        root = np.sqrt(landed)
        reach = (landed[has] >= REACHED).mean(axis=0) if has.any() else np.zeros(len(kept))
        mean = root[has].mean(axis=0) if has.any() else np.zeros(len(kept))
        width = len(kept)
        block = tokens[:, number, :width]
        block[..., 0] = np.sqrt(shares[kept])[None, :]
        block[..., 1] = root
        block[..., 2] = np.sqrt(shares[kept])[None, :] * root
        block[..., 3] = landed > 0
        block[..., 4] = (np.asarray(row.peak_mzs)[kept] / row.precursor_mz)[None, :]
        block[..., 5] = (1.0 / rank[kept])[None, :]
        block[..., 6] = reach[None, :]
        block[..., 7] = mean[None, :]
        block[..., 8] = root - mean[None, :]
        token_mask[:, number, :width] = has[:, None]
        lost = np.clip(np.asarray(row.lost, dtype=np.float64), 0.0, 1.0)
        numbers[:, number, 0] = np.sqrt(lost)
        numbers[:, number, 1] = 1.0 - lost
        numbers[:, number, 2] = (landed > 0).mean(axis=1)
        place = GRID.place(row.condition)
        if place is not None:
            adduct, setting = place
            numbers[:, number, 3 + setting] = 1.0
            numbers[:, number, 3 + len(GRID.settings) + adduct] = 1.0
        numbers[~has, number] = 0.0
    return NetworkInputs(
        tokens=tokens,
        token_mask=token_mask,
        spectra=numbers,
        generated=generated,
        features=pool_features(pool).astype(np.float32)
        if count and with_features
        else np.zeros((count, len(POOL_FEATURE_NAMES)), dtype=np.float32),
    )


class PoolSelectorNetwork(torch.nn.Module):
    """`sel-n1` without the direct path: the reader's and the encoder's layers and the head, the head at zero to
    start. `pool-v1`'s features are standardized by the fit's means and spreads, held as buffers."""

    def __init__(self, means: np.ndarray | None = None, scales: np.ndarray | None = None):
        super().__init__()
        self.token = torch.nn.Sequential(
            torch.nn.Linear(TOKEN_FEATURES, 32), torch.nn.Tanh(), torch.nn.Linear(32, 16), torch.nn.Tanh()
        )
        self.spectrum = torch.nn.Sequential(torch.nn.Linear(16 + SPECTRUM_FEATURES, 16), torch.nn.Tanh())
        self.candidate = torch.nn.Sequential(
            torch.nn.Linear(32 + len(POOL_FEATURE_NAMES) + 1, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 32),
            torch.nn.Tanh(),
        )
        self.head = torch.nn.Linear(32, 1)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)
        features = len(POOL_FEATURE_NAMES)
        self.register_buffer("means", torch.tensor(np.zeros(features) if means is None else means, dtype=torch.float32))
        self.register_buffer(
            "scales", torch.tensor(np.ones(features) if scales is None else scales, dtype=torch.float32)
        )

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """One number a candidate."""
        tokens = self.token(inputs["tokens"]) * inputs["token_mask"].unsqueeze(-1)
        per_spectrum = self.spectrum(torch.cat([tokens.sum(dim=2), inputs["spectra"]], dim=-1))
        real = inputs["token_mask"].amax(dim=2, keepdim=True)
        count = real.sum(dim=1).clamp_min(1.0)
        mean = (per_spectrum * real).sum(dim=1) / count
        largest = torch.where(real > 0, per_spectrum, torch.full_like(per_spectrum, -1.0)).amax(dim=1)
        largest = torch.where(real.amax(dim=1) > 0, largest, torch.zeros_like(largest))
        features = (inputs["features"] - self.means) / self.scales
        missing = (~inputs["generated"]).float().unsqueeze(-1)
        encoded = self.candidate(torch.cat([mean, largest, features, missing], dim=-1))
        return self.head(encoded).squeeze(-1)

    @property
    def state(self) -> dict[str, tuple[float, ...]]:
        return {name: tuple(float(v) for v in value.detach().flatten()) for name, value in self.state_dict().items()}

    @classmethod
    def of(cls, state: dict[str, tuple[float, ...]]) -> "PoolSelectorNetwork":
        network = cls()
        shapes = {name: value.shape for name, value in network.state_dict().items()}
        if set(state) != set(shapes):
            raise ValueError(f"sel-n1's layers are {sorted(shapes)}, not {sorted(state)}")
        network.load_state_dict(
            {name: torch.tensor(state[name], dtype=torch.float32).reshape(shape) for name, shape in shapes.items()}
        )
        return network


def tensors(inputs: NetworkInputs) -> dict[str, torch.Tensor]:
    return {
        "tokens": torch.from_numpy(inputs.tokens),
        "token_mask": torch.from_numpy(inputs.token_mask),
        "spectra": torch.from_numpy(inputs.spectra),
        "generated": torch.from_numpy(inputs.generated),
        "features": torch.from_numpy(np.asarray(inputs.features, dtype=np.float32)),
    }


def network_scores(network: PoolSelectorNetwork, inputs: NetworkInputs) -> np.ndarray:
    with torch.no_grad():
        return network(tensors(inputs)).numpy().astype(np.float64)
