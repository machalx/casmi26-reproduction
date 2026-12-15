"""Fit native A's two raw-gap thresholds on paired, post-forward merge inputs."""

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from src.common.content_hash import file_sha256
from src.common.datamodels import FrozenModel
from src.public_stack.channel_merge import GatedChannelMerge
from src.public_stack.datamodels import ChannelConfig, ChannelMergeConfig, PinnedListInputs
from src.public_stack.fingerprint_slots import CHANNEL_SLOTS, ResolvedSlots
from src.public_stack.repository.live_inputs_repository import MERGE_INPUTS_FILE
from src.public_stack.repository.whole_run_repository import INFO_FILE

CHANNEL_GATES_FILE = "channel-gates.json"
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


# Original native channel settings used in receipts written before this field existed (including S78).
LEGACY_CHANNEL_CONFIG = "320f093ced070a2381f3b7d00571c7acc97cfbeaa75dc64685f3a1ed0393e5a2"


def channel_config_hash(config: ChannelConfig | None = None) -> str:
    return hashlib.sha256((config or ChannelConfig()).model_dump_json().encode()).hexdigest()


class GateParents(FrozenModel):
    # Missing channel members use the original mounted checkpoint in that slot.
    channel_overrides: dict[Literal["A", "B", "fold0"], Digest]
    main_ranker: Digest | Literal["original-v4b", "legacy-run-o"]
    main_fingerprint: Digest | Literal["original-full1"]
    single_main_provider: Digest | None = Field(default=None, exclude_if=lambda value: value is None)
    channel_config_sha256: Digest
    depositor_flag: bool
    forward_models: bool
    ranked_second_source: Digest | None = Field(default=None, exclude_if=lambda value: value is None)
    # Native ICEBERG/GLACIER and historical native receipts have no project replacement.
    project_forward_release: str | None = Field(default=None, exclude_if=lambda value: value is None)

    @classmethod
    def from_receipt(cls, info: dict[str, str]) -> "GateParents":
        depositor, forward_cut = info.get("depositor_flag"), info.get("cut.forward-models")
        if depositor not in {"on", "off"} or forward_cut not in {"yes", "no"}:
            raise ValueError("The gate inputs must identify the channel prior and the forward-model setting")
        overrides = {
            name: info[f"fingerprint_slot.{name}"].rsplit(" ", 1)[-1]
            for name in CHANNEL_SLOTS
            if f"fingerprint_slot.{name}" in info
        }
        project_forward = None
        if forward_cut == "no" and info.get("part.forward-models") == "ours":
            project_forward = info.get("our_model.fragment_generator")
            if not project_forward:
                raise ValueError("The gate inputs must identify the replacement forward scorer")
        return cls(
            project_forward_release=project_forward,
            single_main_provider=info.get("single_main_provider"),
            ranked_second_source=info.get("ranked_second_source"),
            channel_overrides={} if info.get("channel_bank") == "original" else overrides,
            main_ranker=info.get(
                "main_ranker.description_sha256",
                "original-v4b" if info.get("part.main-ranker", "theirs") == "theirs" else "legacy-run-o",
            ),
            main_fingerprint=info.get("fingerprint_slot.full1", "original-full1").rsplit(" ", 1)[-1],
            channel_config_sha256=info.get("channel_config_sha256", LEGACY_CHANNEL_CONFIG),
            depositor_flag=depositor == "on",
            forward_models=forward_cut == "no",
        )


class GapFit(FrozenModel):
    threshold: float = Field(allow_inf_nan=False)
    reference_threshold: float = Field(allow_inf_nan=False)
    reference_fires: int = Field(ge=0)
    fitted_fires: int = Field(ge=0)


class ChannelGateCalibration(FrozenModel):
    format: Literal["native-a-post-forward-gap-quantiles-v1"] = "native-a-post-forward-gap-quantiles-v1"
    parents: GateParents
    reference_inputs_sha256: Digest
    replacement_inputs_sha256: Digest
    query_file_sha256: Digest
    fit_ids_sha256: Digest
    fit_roster_size: int = Field(gt=0)
    eligible_pairs: int = Field(gt=0)
    dense: GapFit
    promotion: GapFit

    @model_validator(mode="after")
    def consistent_fit_counts(self):
        if self.eligible_pairs > self.fit_roster_size:
            raise ValueError("Eligible gate pairs exceed the fit roster")
        for gate in (self.dense, self.promotion):
            if not 0 < gate.reference_fires < self.eligible_pairs or gate.fitted_fires > self.eligible_pairs:
                raise ValueError("Gate firing counts are inconsistent with the paired fit sample")
        return self

    def config(self, parents: GateParents) -> ChannelMergeConfig:
        if parents != self.parents:
            raise ValueError("Gate calibration parents differ from the live channel bank or serving settings")
        config = ChannelMergeConfig(dense_lead=self.dense.threshold, promotion_lead=self.promotion.threshold)
        if max(config.dense_lead, config.promotion_lead) >= config.lead_without_pool:
            raise ValueError("The fitted thresholds would change the missing-pool fallback")
        return config


def matched_cutoff(original: list[float], replacement: list[float], threshold: float) -> GapFit:
    """Match the teacher's firing count under the strict greater-than test. On ties promote fewer."""
    if len(original) != len(replacement) or not np.isfinite([*original, *replacement]).all():
        raise ValueError("Gap observations must be finite and paired")
    target = sum(value > threshold for value in original)
    if not 0 < target < len(original):
        raise ValueError(f"The fit roster does not straddle the original threshold {threshold}")
    before, after = np.sort(original), np.sort(replacement)
    if after[0] == after[-1]:
        raise ValueError("The replacement fingerprint gave a constant gap on the fit roster")
    # Interpolating inside the reference order-statistic interval recovers an exact affine rescaling.
    split = len(before) - target
    fraction = (threshold - before[split - 1]) / (before[split] - before[split - 1])
    cutoff = float(after[split - 1] + fraction * (after[split] - after[split - 1]))
    if after[split] == after[split - 1]:
        below = float(np.nextafter(cutoff, -np.inf))
        more, fewer = int(np.sum(after > below)), int(np.sum(after > cutoff))
        if abs(more - target) < abs(fewer - target):
            cutoff = below
    return GapFit(
        threshold=cutoff,
        reference_threshold=threshold,
        reference_fires=target,
        fitted_fires=int(np.sum(after > cutoff)),
    )


def read_gate_receipt(run: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in (run / INFO_FILE).read_text().splitlines() if "=" in line)


def _read_inputs(run: Path):
    info = read_gate_receipt(run)
    if info.get("merge_inputs") != "live" or info.get("status") != "0":
        raise ValueError(f"Gate fitting requires a successful live input capture in {run}")
    path = run / "working" / MERGE_INPUTS_FILE
    raw = path.read_bytes()
    return info, hashlib.sha256(raw).hexdigest(), PinnedListInputs.model_validate_json(raw)


def _query_ids(path: Path) -> list[str]:
    ids = json.loads(path.read_bytes())
    if not isinstance(ids, list) or not ids or not all(isinstance(mid, str) and mid for mid in ids):
        raise ValueError("Supply a nonempty list of query IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("Query IDs must be unique")
    return ids


def replay_channel_gates(run: Path, query_ids: Path, calibration: Path | None) -> dict[str, tuple[str, ...]]:
    """Apply one gate policy to the saved post-forward inputs, before later A fusions."""
    info, _, inputs = _read_inputs(run)
    ids = _query_ids(query_ids)
    if not set(ids) <= inputs.processed:
        raise ValueError("Replay IDs must be processed by the saved run")
    config = ChannelMergeConfig()
    if calibration is not None:
        artifact = ChannelGateCalibration.model_validate_json(calibration.read_bytes())
        config = artifact.config(GateParents.from_receipt(info))
    merge = GatedChannelMerge(config)
    return {mid: merge.merged(mid, inputs.main.get(mid), inputs.channel.get(mid))[0] for mid in ids}


def fit_channel_gates(reference: Path, replacement: Path, fit_ids: Path) -> ChannelGateCalibration:
    info_a, hash_a, first = _read_inputs(reference)
    info_b, hash_b, second = _read_inputs(replacement)
    if not info_a.get("test_sha256") or info_a["test_sha256"] != info_b.get("test_sha256"):
        raise ValueError("Both runs must identify the same measured query file")
    original, candidate = GateParents.from_receipt(info_a), GateParents.from_receipt(info_b)
    if (
        original.channel_overrides
        or (info_a.get("part.fingerprint-networks") != "theirs" and info_a.get("channel_bank") != "original")
        or not candidate.channel_overrides
        or candidate.main_ranker == "legacy-run-o"
        or candidate.model_copy(update={"channel_overrides": {}}) != original
    ):
        raise ValueError("Use the original channel as teacher and match the remaining serving settings")
    ids = _query_ids(fit_ids)
    if not set(ids) <= first.processed & second.processed:
        raise ValueError("Calibration IDs must be processed by both runs")

    if any(
        first.main.get(mid) != second.main.get(mid) or first.second.get(mid) != second.second.get(mid) for mid in ids
    ):
        raise ValueError("Both runs must use the same main and second lists on the fit roster")

    config = ChannelMergeConfig()
    merge = GatedChannelMerge(config)
    reference_gaps, replacement_gaps = [], []
    for mid in ids:
        pair = []
        for source in (first, second):
            channel = source.channel.get(mid)
            main = source.main.get(mid)
            if (
                main is None
                or channel is None
                or not math.isfinite(channel.best_pool_fit)
                or channel.best_outside_fit is None
                or not math.isfinite(channel.best_outside_fit)
            ):
                break
            _, decision = merge.merged(mid, main, channel)
            if decision.channel_lead is None or decision.leader_lead is None:
                break
            pair.append((decision.channel_lead, decision.leader_lead))
        if len(pair) == 2:
            reference_gaps.append(pair[0])
            replacement_gaps.append(pair[1])
    if not reference_gaps:
        raise ValueError("No fit query has finite, unshielded merge evidence in both runs")
    a_dense, a_promotion = zip(*reference_gaps, strict=True)
    b_dense, b_promotion = zip(*replacement_gaps, strict=True)
    return ChannelGateCalibration(
        parents=candidate,
        reference_inputs_sha256=hash_a,
        replacement_inputs_sha256=hash_b,
        query_file_sha256=info_a["test_sha256"],
        fit_ids_sha256=file_sha256(fit_ids),
        fit_roster_size=len(ids),
        eligible_pairs=len(reference_gaps),
        dense=matched_cutoff(list(a_dense), list(b_dense), config.dense_lead),
        promotion=matched_cutoff(list(a_promotion), list(b_promotion), config.promotion_lead),
    )


def serving_gates(
    slots: ResolvedSlots | None,
    parents: GateParents,
    calibration: Path | None,
    original_thresholds: bool,
) -> tuple[ChannelMergeConfig, dict[str, str]]:
    if original_thresholds and calibration is not None:
        raise ValueError("Choose either a fitted gate artifact or the original-threshold diagnostic")
    if calibration is not None and (slots is None or not parents.channel_overrides):
        raise ValueError("A fitted channel gate artifact needs replacement channel fingerprints")
    if calibration is None and slots is not None and parents.channel_overrides and not original_thresholds:
        sidecar = slots.manifest.with_name(CHANNEL_GATES_FILE)
        if sidecar.exists():
            calibration = sidecar
        elif slots.slots.requires_channel_calibration:
            raise ValueError(
                f"Fit {CHANNEL_GATES_FILE} for this bank or request --original-channel-gates for a diagnostic"
            )
    if calibration is None:
        mode = "original" if not parents.channel_overrides else "original-threshold diagnostic"
        return ChannelMergeConfig(), {"channel_gate_mode": mode}
    raw = calibration.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if slots.slots.channel_gate_sha256 is not None and slots.slots.channel_gate_sha256 != digest:
        raise ValueError("Channel gate artifact differs from the digest pinned in slots.json")
    artifact = ChannelGateCalibration.model_validate_json(raw)
    config = artifact.config(parents)
    return config, {
        "channel_gate_mode": "fitted",
        "channel_gate_sha256": digest,
        "channel_dense_lead": str(config.dense_lead),
        "channel_promotion_lead": str(config.promotion_lead),
    }
