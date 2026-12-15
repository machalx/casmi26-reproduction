
from collections.abc import Sequence

import numpy as np
import torch
from pydantic import ConfigDict

from src.candidates.base import BasePoolRanker, BasePoolScorer
from src.candidates.datamodels import PooledCandidate
from src.common.datamodels import FrozenModel
from src.forward.datamodels import LandedSpectrum, PeakEvidence
from src.forward.landed_spectra import landed_spectra

LANDED_FEATURE_SET = "landed-v1"
# A token's numbers: the square root of the peak's share, of the candidate's landed share, their product (the
# match's own term), whether anything lands, the peak's m/z over the precursor's, and 1 / its rank by height.
PEAK_FEATURES = ("share", "landed", "product", "lands", "place", "height rank")
PEAKS = 16
HIDDEN = 16


class PeakTokens(FrozenModel):
    """A pool's tokens: [candidates, spectra x peaks, features], and each token's weight in the candidate's sum (one
    over the molecule's voting spectra, 0 for a padded peak or a candidate without a generated spectrum)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tokens: np.ndarray
    weights: np.ndarray

    def rows(self, index: np.ndarray) -> "PeakTokens":
        return PeakTokens(tokens=self.tokens[index], weights=self.weights[index])

    def materialize(self, index: np.ndarray | None = None) -> "PeakTokens":
        return self if index is None else self.rows(index)


class CompactPeakTokens:
    """Memory-compact representation of a pool's peak tokens (2 bytes/entry vs 28 bytes/entry in float32).

    Stores only the float16 landed matrix `[candidates, spectra x peaks]` (lossless with `kept_landed.parquet`) plus
    1D per-token metadata and per-spectrum `generated` flags, reconstructing bit-exact `PeakTokens` on demand.
    """

    __slots__ = ("generated", "inv_rank", "landed_f16", "mz_ratio", "n_spectra", "sqrt_shares", "token_spectrum")

    def __init__(
        self,
        landed_f16: np.ndarray,
        sqrt_shares: np.ndarray,
        mz_ratio: np.ndarray,
        inv_rank: np.ndarray,
        generated: np.ndarray,
        token_spectrum: np.ndarray,
        n_spectra: int,
    ):
        self.landed_f16 = landed_f16
        self.sqrt_shares = sqrt_shares
        self.mz_ratio = mz_ratio
        self.inv_rank = inv_rank
        self.generated = generated
        self.token_spectrum = token_spectrum
        self.n_spectra = n_spectra

    @classmethod
    def empty(cls, candidates: int) -> "CompactPeakTokens":
        return cls(
            landed_f16=np.zeros((candidates, 0), dtype=np.float16),
            sqrt_shares=np.zeros(0, dtype=np.float64),
            mz_ratio=np.zeros(0, dtype=np.float32),
            inv_rank=np.zeros(0, dtype=np.float32),
            generated=np.zeros((candidates, 0), dtype=np.bool_),
            token_spectrum=np.zeros(0, dtype=np.int16),
            n_spectra=0,
        )

    @property
    def num_candidates(self) -> int:
        return int(self.landed_f16.shape[0])

    def has_tokens_mask(self) -> np.ndarray:
        if self.n_spectra == 0 or not (self.token_spectrum >= 0).any():
            return np.zeros(self.num_candidates, dtype=bool)
        active_spectra = np.unique(self.token_spectrum[self.token_spectrum >= 0])
        return self.generated[:, active_spectra].any(axis=1)

    def rows(self, index: np.ndarray) -> "CompactPeakTokens":
        return CompactPeakTokens(
            landed_f16=self.landed_f16[index],
            sqrt_shares=self.sqrt_shares,
            mz_ratio=self.mz_ratio,
            inv_rank=self.inv_rank,
            generated=self.generated[index],
            token_spectrum=self.token_spectrum,
            n_spectra=self.n_spectra,
        )

    def materialize(self, index: np.ndarray | None = None) -> PeakTokens:
        sub_landed = self.landed_f16 if index is None else self.landed_f16[index]
        sub_gen = self.generated if index is None else self.generated[index]
        candidates, width = sub_landed.shape
        tokens = np.zeros((candidates, width, len(PEAK_FEATURES)), dtype=np.float32)
        weights = np.zeros((candidates, width), dtype=np.float32)
        if candidates == 0 or width == 0 or self.n_spectra == 0:
            return PeakTokens(tokens=tokens, weights=weights)
        valid = self.token_spectrum >= 0
        if valid.all():
            landed = sub_landed.astype(np.float64)
            sqrt_landed = np.sqrt(landed)
            tokens[:, :, 0] = self.sqrt_shares[None, :]
            tokens[:, :, 1] = sqrt_landed
            tokens[:, :, 2] = self.sqrt_shares[None, :] * sqrt_landed
            tokens[:, :, 3] = landed > 0
            tokens[:, :, 4] = self.mz_ratio[None, :]
            tokens[:, :, 5] = self.inv_rank[None, :]
            weights = sub_gen[:, self.token_spectrum].astype(np.float32) / self.n_spectra
        elif valid.any():
            landed = sub_landed[:, valid].astype(np.float64)
            sqrt_landed = np.sqrt(landed)
            sqrt_shares = self.sqrt_shares[valid]
            tokens[:, valid, 0] = sqrt_shares[None, :]
            tokens[:, valid, 1] = sqrt_landed
            tokens[:, valid, 2] = sqrt_shares[None, :] * sqrt_landed
            tokens[:, valid, 3] = landed > 0
            tokens[:, valid, 4] = self.mz_ratio[valid][None, :]
            tokens[:, valid, 5] = self.inv_rank[valid][None, :]
            weights[:, valid] = sub_gen[:, self.token_spectrum[valid]].astype(np.float32) / self.n_spectra
        return PeakTokens(tokens=tokens, weights=weights)


PeakTokensLike = PeakTokens | CompactPeakTokens


def peak_tokens(rows: Sequence[LandedSpectrum], candidates: int, peaks: int = PEAKS) -> PeakTokens:
    """The tokens of one molecule's kept landed shares (`kept_landed.parquet`); none when it has no voting spectrum."""
    tokens = np.zeros((candidates, len(rows) * peaks, len(PEAK_FEATURES)), dtype=np.float32)
    weights = np.zeros((candidates, len(rows) * peaks), dtype=np.float32)
    for number, row in enumerate(rows):
        if row.landed.shape[0] != candidates:
            raise ValueError(f"{row.molecule_id}: {row.landed.shape[0]} candidates landed, the pool has {candidates}")
        shares = np.asarray(row.peak_shares, dtype=np.float64)
        kept = np.argsort(-shares, kind="stable")[:peaks]
        rank = np.empty(len(shares))
        rank[np.argsort(-shares, kind="stable")] = np.arange(1, len(shares) + 1)
        landed = np.clip(np.asarray(row.landed, dtype=np.float64)[:, kept], 0.0, None)
        block = slice(number * peaks, number * peaks + len(kept))
        tokens[:, block, 0] = np.sqrt(shares[kept])[None, :]
        tokens[:, block, 1] = np.sqrt(landed)
        tokens[:, block, 2] = np.sqrt(shares[kept])[None, :] * np.sqrt(landed)
        tokens[:, block, 3] = landed > 0
        tokens[:, block, 4] = (np.asarray(row.peak_mzs)[kept] / row.precursor_mz)[None, :]
        tokens[:, block, 5] = (1.0 / rank[kept])[None, :]
        weights[:, block] = np.asarray(row.generated, dtype=np.float32)[:, None] / len(rows)
    return PeakTokens(tokens=tokens, weights=weights)


class PeakReaderNetwork(torch.nn.Module):
    """The peak reader's layers: six numbers a token to 16 to one, the last layer at zero to start."""

    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.hidden = torch.nn.Linear(len(PEAK_FEATURES), hidden)
        self.out = torch.nn.Linear(hidden, 1)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def forward(self, tokens: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """One number a candidate: the weighed sum of its tokens' worths."""
        return (self.out(torch.tanh(self.hidden(tokens))).squeeze(-1) * weights).sum(dim=-1)

    @property
    def state(self) -> dict[str, tuple[float, ...]]:
        return {name: tuple(float(v) for v in value.detach().flatten()) for name, value in self.state_dict().items()}

    @classmethod
    def of(cls, state: dict[str, tuple[float, ...]]) -> "PeakReaderNetwork":
        """The reader a stored `state` holds. Its width is read off the hidden layer's biases: `HIDDEN` for one fit,
        a multiple of it for a bag. Raises ValueError for other layers, or layers whose sizes do not fit one width."""
        names = set(cls().state_dict())
        if set(state) != names:
            raise ValueError(f"a peak reader's layers are {sorted(names)}, not {sorted(state)}")
        hidden = len(state["hidden.bias"])
        if hidden < HIDDEN or hidden % HIDDEN:
            raise ValueError(f"a peak reader has {HIDDEN} hidden units a fit, not {hidden}")
        network = cls(hidden)
        shapes = {name: value.shape for name, value in network.state_dict().items()}
        wrong = [name for name, shape in shapes.items() if len(state[name]) != shape.numel()]
        if wrong:
            raise ValueError(
                f"a peak reader of {hidden} hidden units does not fit the stored {', '.join(sorted(wrong))}"
            )
        network.load_state_dict(
            {name: torch.tensor(state[name], dtype=torch.float32).reshape(shape) for name, shape in shapes.items()}
        )
        return network


def reader_scores(network: PeakReaderNetwork, peak_tokens_: PeakTokensLike) -> np.ndarray:
    with torch.no_grad():
        if isinstance(peak_tokens_, CompactPeakTokens):
            count = peak_tokens_.num_candidates
            if count == 0 or peak_tokens_.n_spectra == 0:
                return np.zeros(count, dtype=np.float64)
            # Chunked materialization keeps temporary peak-token RAM under ~2 MB even for huge pools.
            chunk = 512
            if count <= chunk:
                materialized = peak_tokens_.materialize()
                return (
                    network(torch.from_numpy(materialized.tokens), torch.from_numpy(materialized.weights))
                    .numpy()
                    .astype(np.float64)
                )
            out = np.empty(count, dtype=np.float64)
            for start in range(0, count, chunk):
                idx = np.arange(start, min(start + chunk, count), dtype=np.int64)
                materialized = peak_tokens_.materialize(idx)
                out[start : start + len(idx)] = (
                    network(torch.from_numpy(materialized.tokens), torch.from_numpy(materialized.weights))
                    .numpy()
                    .astype(np.float64)
                )
            return out
        return (
            network(torch.from_numpy(peak_tokens_.tokens), torch.from_numpy(peak_tokens_.weights))
            .numpy()
            .astype(np.float64)
        )


class PeakReaderSelector(BasePoolRanker):
    """One molecule's selector of the form `network`: form C's score (`constants`, in the profile's units) and the
    reader's number for each candidate of the pool (`reader_scores`) over the selector's scale. The reader is run
    when the selector is made, so that ordering needs no torch: orderers run in forked processes, where a torch
    thread pool made before the fork can hang."""

    def __init__(self, constants: BasePoolRanker, reader_values: np.ndarray, scale: float):
        self.constants = constants
        self.reader_values = np.asarray(reader_values, dtype=np.float64)
        self.scale = scale

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        if not len(pool):
            return []
        if len(pool) != len(self.reader_values):
            raise ValueError(f"the reader read {len(self.reader_values)} candidates, the pool has {len(pool)}")
        base = np.asarray(self.constants.scores(pool), dtype=np.float64)
        return (base + self.reader_values / self.scale).tolist()


class PeakReaderScorer(BasePoolScorer):

    def __init__(self, network: PeakReaderNetwork, peaks: int = PEAKS):
        self.network = network
        self.peaks = peaks

    def scores(self, pool: Sequence[PooledCandidate], peak_evidence: PeakEvidence) -> list[float]:
        rows = landed_spectra("", peak_evidence, self.peaks)
        return reader_scores(self.network, peak_tokens(rows, len(pool), self.peaks)).tolist()


class NetworkPoolSelector(BasePoolRanker):
    """A selector of the form `network` in a run: form C's score (in the profile's units) and the candidate's
    `selector_score` over the selector's scale. A candidate without one (its molecule had no landed shares) has form
    C's score alone."""

    def __init__(self, constants: BasePoolRanker, scale: float):
        self.constants = constants
        self.scale = scale

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        base = self.constants.scores(pool)
        return [
            score + (candidate.selector_score or 0.0) / self.scale for candidate, score in zip(pool, base, strict=True)
        ]
