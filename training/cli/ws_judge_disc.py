"""CASMI ws judge disc."""

from __future__ import annotations

from typing import Annotated

import torch
import typer

from cli.decoder import default_device
from cli.writer_sft_dpo import (
    VERIFIED_LEAK_RECEIPT_FILENAME,
    _load_or_build_exclusions,
    _scratch_dir,
    _write_json_atomic,
    has_verified_zero_leak_receipt,
)
from src.common.code_version import code_version
from src.common.log import configure_logging
from src.common.paths import ROOT_DIR
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.common.settings import AppSettings
from src.decoder.conditioning import frozen_readers
from src.decoder.datamodels import DecoderMeasurement, DecoderTrainingConfig
from src.decoder.judge_disc import (
    JudgeDiscConfig,
    JudgeDiscTrainer,
    canonicalize_rollout_groups,
    precompute_raw_conditioner_streams,
)
from src.decoder.network import StructureDecoderNetwork
from src.decoder.repository.structure_decoder_repository import StructureDecoderRepository
from src.decoder.sft_dpo import load_rollout_shards

app = typer.Typer(add_completion=False, no_args_is_help=True)

ENTRY = "EXP-ws-fp4-judge-disc"
DEFAULT_OUTPUT = "ws-fp4-judge-disc"
DEFAULT_PARENT = "ws-fp4-rte4-cd30"
DEFAULT_ROLLOUTS_NAME = "wr1-sft-dpo"
DEFAULT_ROLLOUTS_PARENT = "wr1-analog-rag-v2"


def check_compatible_rollout_decoders(parent_cfg, rollouts_parent_cfg) -> None:
    """Ensure the rollout corpus shares exact vocabulary, adducts, and peak preprocessing with `parent_cfg`."""
    if parent_cfg.analog_stream is not None:
        raise ValueError("EXP-ws-fp4-judge-disc targets echo-free analog_stream=None decoders only")
    if parent_cfg.adducts != rollouts_parent_cfg.adducts:
        raise ValueError("adduct list mismatch between target Judge parent and rollout parent")
    if parent_cfg.vocabulary != rollouts_parent_cfg.vocabulary:
        raise ValueError("vocabulary mismatch between target Judge parent and rollout parent")
    if parent_cfg.preprocessing != rollouts_parent_cfg.preprocessing:
        raise ValueError("peak preprocessing mismatch between target Judge parent and rollout parent")


@app.command()
def train(
    ctx: typer.Context,
    name: Annotated[str, typer.Option()] = DEFAULT_OUTPUT,
    parent: Annotated[str, typer.Option()] = DEFAULT_PARENT,
    rollouts_name: Annotated[str, typer.Option()] = DEFAULT_ROLLOUTS_NAME,
    rollouts_parent: Annotated[str, typer.Option()] = DEFAULT_ROLLOUTS_PARENT,
    everything: Annotated[
        bool, typer.Option(help="Allow --everything parent/output for Kaggle final refit ONLY.")
    ] = False,
    steps: Annotated[int, typer.Option(min=1)] = 3_000,
    batch_size: Annotated[int, typer.Option(min=1)] = 32,
    learning_rate: Annotated[float, typer.Option(min=1e-9)] = 1.5e-5,
    warmup_steps: Annotated[int, typer.Option(min=0)] = 150,
    beta_norm: Annotated[float, typer.Option(min=1e-6)] = 2.0,
    w_dpo_norm: Annotated[float, typer.Option(min=0.0)] = 0.5,
    tau_judge: Annotated[float, typer.Option(min=1e-6)] = 2.5,
    w_ce_judge: Annotated[float, typer.Option(min=0.0)] = 0.2,
    lambda_sft: Annotated[float, typer.Option(min=0.5)] = 1.0,
    lambda_kl_spec: Annotated[float, typer.Option(min=0.0)] = 1.0,
    lambda_kl_prior: Annotated[float, typer.Option(min=0.0)] = 1.0,
    prior_sft_weight: Annotated[float, typer.Option(min=0.0)] = 0.2,
    snapshot_every: Annotated[int, typer.Option(min=1)] = 500,
    stop_after: Annotated[int | None, typer.Option(min=1)] = None,
    seed: Annotated[int, typer.Option()] = 42,
    resume: Annotated[bool, typer.Option()] = True,
    device: Annotated[str | None, typer.Option()] = None,
    workers: Annotated[int, typer.Option(min=1)] = 4,
) -> None:
    """Train pure discriminative Judge-only post-training on echo-free `ws-fp4` from verified zero-leak rollouts."""
    app_settings: AppSettings = ctx.obj
    data = app_settings.data_dir
    chosen_device = torch.device(device) if device else default_device()
    decoders = StructureDecoderRepository(data)
    if not everything and (decoders.trained_on_everything(parent) or decoders.trained_on_everything(name)):
        raise typer.BadParameter(f"refusing --everything model ({parent!r} or {name!r}) without --everything")
    if everything and not decoders.trained_on_everything(parent):
        raise typer.BadParameter(f"--everything requires an --everything parent model (got {parent!r})")

    parent_cfg = decoders.network_config(parent)
    parent_connections = decoders.connections(parent)
    rollouts_parent_cfg = decoders.network_config(rollouts_parent)
    check_compatible_rollout_decoders(parent_cfg, rollouts_parent_cfg)

    rollout_dir = _scratch_dir(data, rollouts_name) / "rollouts"
    typer.echo(f"Loading verified rollout shards from {rollout_dir}...")
    groups = load_rollout_shards(rollout_dir)

    exclusions_path = rollout_dir / "exclusions.json"
    exclusions = _load_or_build_exclusions(
        data_dir=data,
        adducts=parent_cfg.adducts,
        exclusions_path=exclusions_path,
        workers=workers,
        allow_cache=True,
    )
    receipt_verified = has_verified_zero_leak_receipt(rollout_dir, exclusions_path)
    if receipt_verified:
        typer.echo(f"Verified {VERIFIED_LEAK_RECEIPT_FILENAME} SHA-256 receipt across {len(groups)} groups.")

    typer.echo(f"Canonicalizing rollout token sequences to target Judge vocabulary (workers={workers})...")
    groups = canonicalize_rollout_groups(groups, parent_cfg, workers=workers)

    cond_specs = decoders.conditioners(parent)
    if cond_specs:
        typer.echo(f"Recomputing raw uncalibrated conditioners {cond_specs} across {len(groups)} rollout groups...")
        conditioners = frozen_readers(data, cond_specs, chosen_device, local_scoring=not everything)
        groups = precompute_raw_conditioner_streams(groups, parent_cfg, conditioners, chosen_device)
        del conditioners
        if chosen_device.type == "cuda":
            torch.cuda.empty_cache()

    parent_state = torch.load(decoders.weights_path(parent), map_location="cpu", weights_only=True)
    policy = StructureDecoderNetwork(parent_cfg)
    policy.load_state_dict(parent_state)
    reference = StructureDecoderNetwork(parent_cfg)
    reference.load_state_dict(parent_state)
    del parent_state

    cfg = JudgeDiscConfig(
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        beta_norm=beta_norm,
        w_dpo_norm=w_dpo_norm,
        tau_judge=tau_judge,
        w_ce_judge=w_ce_judge,
        lambda_sft=lambda_sft,
        lambda_kl_spec=lambda_kl_spec,
        lambda_kl_prior=lambda_kl_prior,
        prior_sft_weight=prior_sft_weight,
        snapshot_every=snapshot_every,
        checkpoint_every=snapshot_every,
        seed=seed,
    )

    model_dir = decoders.directory / name
    snapshots_dir = model_dir / "snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = TrainingCheckpointRepository(decoders.checkpoint_directory(name))
    identity = {
        "entry": ENTRY,
        "parent": parent,
        "parent_weights_sha256": decoders.weights_hash(parent),
        "rollouts_name": rollouts_name,
        "rollout_groups": len(groups),
        "everything": bool(everything),
    }
    trainer = JudgeDiscTrainer(cfg, chosen_device, checkpoints, identity)

    def on_snapshot(current: StructureDecoderNetwork, step: int, metrics: dict[str, float]) -> None:
        snap_path = snapshots_dir / f"step_{step:06d}.pt"
        tmp = snap_path.with_name(f"{snap_path.name}.partial")
        torch.save({k: v.detach().cpu().clone() for k, v in current.state_dict().items()}, tmp)
        tmp.replace(snap_path)
        _write_json_atomic(snapshots_dir / f"step_{step:06d}.json", metrics)
        typer.echo(f"Saved snapshot {snap_path.name}: {metrics}")

    trained_net, history = trainer.train(
        policy=policy,
        reference=reference,
        groups=groups,
        exclusions=exclusions,
        resume=resume and checkpoints.exists(),
        stop_after=stop_after,
        recheck_connectivity=not receipt_verified,
        on_snapshot=on_snapshot,
    )

    parent_reader = dict(decoders.reader_training(parent) or {})
    parent_reader["judge_disc"] = {
        "entry": ENTRY,
        "parent": parent,
        "parent_weights_sha256": decoders.weights_hash(parent),
        "rollouts_name": rollouts_name,
        "rollouts_parent": rollouts_parent,
        "config": cfg.model_dump(mode="json"),
        "rollout_groups": len(groups),
        "code": code_version(ROOT_DIR),
    }
    schedule = DecoderTrainingConfig(
        steps=cfg.steps,
        batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        warmup_steps=cfg.warmup_steps,
        evaluate_every=cfg.snapshot_every,
        seed=cfg.seed,
    )
    measurements = [
        DecoderMeasurement(
            step=int(row["step"]),
            training_loss=float(row["dpo_norm_loss"] + cfg.lambda_sft * row["sft_loss"]),
            tuning_loss=None,
            tuning_loss_formula_alone=None,
        )
        for row in history
    ]
    decoders.save(
        name,
        trained_net,
        schedule,
        measurements,
        trained_on_everything=everything,
        reader=parent_reader,
    )
    decoders.save_connections(name, parent_connections)
    _write_json_atomic(snapshots_dir / "history.json", history)
    typer.echo(
        f"Saved Judge-disc decoder {name!r} to {model_dir} (last_step={trainer.last_step}, everything={everything})"
    )


@app.callback()
def ws_judge_disc(ctx: typer.Context) -> None:
    configure_logging()
    ctx.obj = AppSettings()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
