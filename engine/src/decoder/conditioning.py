
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import torch
from pydantic import ConfigDict
from torch.nn import functional

from src.common.datamodels import FrozenModel


class CosineCalibration(FrozenModel):
    """The cosines of the frozen network's z to the true structure's z': on measured training pairs (`trained`, read as
    the training reads them) and on held-out structures (`held`), each sorted."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    trained: np.ndarray
    held: np.ndarray

    def summary(self) -> dict[str, dict[str, float]]:
        """Each distribution's size, mean and centiles, for the record."""
        return {
            name: {
                "count": float(len(values)),
                "mean": float(np.mean(values)),
                **{f"q{q:02d}": float(np.quantile(values, q / 100)) for q in (10, 25, 50, 75, 90)},
            }
            for name, values in (("trained", self.trained), ("held", self.held))
        }


class ConditioningReader(FrozenModel):
    """A frozen network as the trainer calls it: `read(mzs, intensities, precursor_mzs, adduct_codes)` of many
    spectra (rows, peaks), cleaned as the decoder's arrays are, gives one vector a spectrum (rows, features) with no
    gradient; `calibration` for a stream shown `calibrated` on measured pairs."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    read: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    features: int
    calibration: CosineCalibration | None = None
    # Optional fast GPU-training reader (bfloat16 autocast, no GPU->CPU syncs); inference always calls `read` in fp32.
    read_bf16: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None


def target_cosines(cosines: torch.Tensor, calibration: CosineCalibration) -> torch.Tensor:
    """Each in-sample cosine's held-out cosine of the same quantile (the empirical distributions of `calibration`)."""
    trained = torch.as_tensor(calibration.trained, dtype=torch.float32, device=cosines.device)
    held = torch.as_tensor(calibration.held, dtype=torch.float32, device=cosines.device)
    quantiles = torch.searchsorted(trained, cosines.float().contiguous()).float() / max(len(trained), 1)
    places = (quantiles * (len(held) - 1)).round().long().clamp(0, len(held) - 1)
    return held[places]


def calibrated_vectors(
    vectors: torch.Tensor,
    truths: torch.Tensor,
    calibration: CosineCalibration,
    generator: torch.Generator,
) -> torch.Tensor:
    """`vectors` (rows, features; each of length 1) moved by noise so that each one's cosine to its row of `truths`
    falls to its held-out target (`target_cosines`), and brought back to length 1. A row whose cosine is at or under
    its target, or whose truth is unknown (not finite), is left as it is."""
    vectors = vectors.float()
    known = torch.isfinite(truths).all(dim=1)
    cosines = functional.cosine_similarity(vectors, torch.nan_to_num(truths.float()), dim=1)
    targets = target_cosines(cosines, calibration)
    ratio = cosines / targets.clamp_min(1e-3)
    scales = torch.where(known & (cosines > targets), (ratio.square() - 1).clamp_min(0).sqrt(), torch.zeros_like(ratio))
    noise = torch.randn(vectors.shape, device=vectors.device, generator=generator) / vectors.shape[1] ** 0.5
    return functional.normalize(vectors + scales[:, None] * noise, dim=1)


# The kinds of frozen network a stream reads, by the stream's name (`MemoryStreamConfig.name`), each with its width.

STREAM_KINDS = {"rte": 256, "fp": 4096, "nat": 256}
# The streams that read a round-trip encoder's spectrum side.
ENCODER_STREAMS = ("rte", "nat")


def frozen_reader(
    data_dir: Path, stream: str, network: str, device: torch.device, local_scoring: bool = True
) -> ConditioningReader:
    """The frozen network `network` read as stream `stream` is read in training (`cli.writer_sweep`): the round-trip
    encoder's spectrum side for `rte`, the fingerprint network's mean bit probabilities for `fp`. The same function at
    training, in `decoder reach` and in the judge. `local_scoring` False reads a network trained on everything, which
    the repositories refuse for a local reading: for a refit on everything and for a decoder trained on everything
    (both for Kaggle only)."""
    if stream in ENCODER_STREAMS:
        from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository

        encoder = RoundTripEncoderRepository(data_dir).load(network, device, local_scoring=local_scoring)
        side = encoder.eval().spectrum_side.to(device).eval()

        def read_rte(mzs, intensities, precursor_mzs, adduct_codes) -> torch.Tensor:
            with torch.no_grad(), torch.autocast(mzs.device.type, enabled=False):
                return side(mzs.float(), intensities.float(), precursor_mzs.float(), adduct_codes.long())

        def read_rte_bf16(mzs, intensities, precursor_mzs, adduct_codes) -> torch.Tensor:
            on_gpu = mzs.device.type == "cuda"
            with torch.no_grad(), torch.autocast(mzs.device.type, dtype=torch.bfloat16, enabled=on_gpu):
                return side(mzs.float(), intensities.float(), precursor_mzs.float(), adduct_codes.long()).float()

        return ConditioningReader(read=read_rte, features=STREAM_KINDS[stream], read_bf16=read_rte_bf16)
    if stream == "fp":
        from src.fingerprint.measurement_reader import mean_slot_probabilities
        from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository

        fingerprint = FingerprintModelRepository(data_dir).load(network, device, local_scoring=local_scoring)
        fingerprint = fingerprint.to(device).eval()

        def read_fp(mzs, intensities, precursor_mzs, adduct_codes) -> torch.Tensor:
            present = torch.ones((len(mzs), 1), dtype=torch.bool, device=mzs.device)
            with torch.no_grad():
                return mean_slot_probabilities(
                    fingerprint,
                    mzs[:, None],
                    intensities[:, None],
                    precursor_mzs[:, None],
                    adduct_codes[:, None],
                    present,
                )

        def read_fp_bf16(mzs, intensities, precursor_mzs, adduct_codes) -> torch.Tensor:
            on_gpu = mzs.device.type == "cuda"
            with torch.no_grad(), torch.autocast(mzs.device.type, dtype=torch.bfloat16, enabled=on_gpu):
                logits = fingerprint(mzs.float(), intensities.float(), precursor_mzs.float(), adduct_codes.long())
                return torch.sigmoid(logits.float())

        return ConditioningReader(read=read_fp, features=STREAM_KINDS[stream], read_bf16=read_fp_bf16)
    raise ValueError(f"no frozen network reads a stream named {stream!r}: one of {', '.join(STREAM_KINDS)}")


def frozen_readers(
    data_dir: Path, networks: Mapping[str, str], device: torch.device, local_scoring: bool = True
) -> dict[str, ConditioningReader]:
    """`frozen_reader` of each stream named in `networks` (stream name to the frozen network's release)."""
    return {
        stream: frozen_reader(data_dir, stream, network, device, local_scoring) for stream, network in networks.items()
    }
