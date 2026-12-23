#!/usr/bin/env python3
"""Train the patch-based multivariable REFINE downscaler."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

# Isolate MIOpen SQLite DB per local DDP rank before ROCm/PyTorch initializes.
if "LOCAL_RANK" in os.environ and os.environ.get("MIOPEN_USER_DB_PATH"):
    _rank_miopen_db = f"{os.environ['MIOPEN_USER_DB_PATH']}_rank{os.environ['LOCAL_RANK']}"
    os.makedirs(_rank_miopen_db, exist_ok=True)
    os.environ["MIOPEN_USER_DB_PATH"] = _rank_miopen_db
    os.environ["MIOPEN_CUSTOM_CACHE_DIR"] = _rank_miopen_db

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.utils.data import DataLoader, DistributedSampler

from refine_downscaling.data import MultivariablePatchDataset, load_manifest
from refine_downscaling.distributed import (
    all_reduce_mean,
    barrier,
    cleanup_distributed,
    initialize_distributed,
)
from refine_downscaling.losses import MultivariableLoss
from refine_downscaling.model import REFINE, REFINEConfig, count_parameters
from refine_downscaling.transforms import specs_from_manifest


def load_training_layout(data_dir: Path):
    raw = json.loads((Path(data_dir) / "manifest.json").read_text())
    layout = raw.get("storage_layout")
    if layout == "variable_separable_npy":
        return load_manifest(data_dir), MultivariablePatchDataset
    if layout == "netcdf_patch_index":
        from refine_downscaling.stage2_data import (
            Stage2NetCDFPatchDataset,
            load_stage2_manifest,
        )

        return load_stage2_manifest(data_dir), Stage2NetCDFPatchDataset
    raise ValueError(f"Unsupported training storage layout: {layout!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("daymet/prepared"))
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/runs/refine_6x"))
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument("--resume", type=Path)
    checkpoint_group.add_argument(
        "--init-model", type=Path,
        help="Fine-tune: load every weight of a trained model with the same configuration into a "
             "new run (fresh optimizer and schedule). Its validation score is the incumbent best.",
    )
    checkpoint_group.add_argument(
        "--init-from-model", type=Path,
        help="Fine-tune into a model whose predicted variables differ: copy every shared tensor "
             "and map decoder heads by variable name (e.g. a three-output model into a "
             "rainfall-only model). Its validation score is the incumbent best.",
    )
    checkpoint_group.add_argument(
        "--init-backbone", type=Path,
        help="Warm-start compatible encoder/fusion weights; optimizer and upsampling head start fresh",
    )
    parser.add_argument(
        "--variables", nargs="+",
        help="Prepared variables to train, in channel order (default: every manifest variable)",
    )
    parser.add_argument(
        "--output-variables", nargs="+",
        help="Subset of --variables to predict; the others are inputs only (default: all)",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4, help="Per process")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--patches-per-day", type=int, default=8)
    parser.add_argument("--validation-patches-per-day", type=int, default=4)
    parser.add_argument("--core-size", type=int, default=8)
    parser.add_argument("--halo", type=int, default=2)
    parser.add_argument("--embed-dim", type=int, default=96)
    parser.add_argument("--num-groups", type=int, default=6)
    parser.add_argument("--blocks-per-group", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--mlp-ratio", type=float, default=2.0)
    parser.add_argument("--drop-path", type=float, default=0.1)
    parser.add_argument("--variable-dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--early-stop-patience", type=int, default=20)
    parser.add_argument("--mae-weight", type=float, default=0.1)
    parser.add_argument("--gradient-weight", type=float, default=0.1)
    parser.add_argument("--temperature-order-weight", type=float, default=0.05)
    parser.add_argument("--precipitation-conservation-weight", type=float, default=0.05)
    parser.add_argument("--precipitation-huber-beta", type=float, default=1.0,
                        help="Huber transition for rainfall in transformed units (1.0 = original objective)")
    parser.add_argument("--precipitation-gradient-weight", type=float, default=None,
                        help="Gradient-loss weight for rainfall only (default: --gradient-weight)")
    parser.add_argument("--runoff-conservation-weight", type=float, default=0.05)
    parser.add_argument("--runoff-huber-beta", type=float, default=1.0,
                        help="Huber transition for runoff in transformed units (1.0 = original objective)")
    parser.add_argument("--runoff-gradient-weight", type=float, default=None,
                        help="Gradient-loss weight for runoff only (default: --gradient-weight)")
    parser.add_argument("--temperature-huber-beta", type=float, default=1.0,
                        help="Huber transition for temperature variables in transformed units (default: 1.0)")
    parser.add_argument("--variable-weights", nargs="+", default=None,
                        help="Optional per-variable loss weights as NAME=WEIGHT (e.g. tmean=2.0)")
    parser.add_argument("--decoder-norm", action="store_true",
                        help="Use GroupNorm inside variable decoder heads")
    parser.add_argument("--decoder-output-init-std", type=float, default=0.0,
                        help="Initial weight std for decoder output layers (0.0 = exact bilinear start)")
    parser.add_argument("--no-stage1-predictions", action="store_true",
                        help="Ignore stage1_predictions in manifest and train on reference LR inputs")
    parser.add_argument("--max-run-seconds", type=float, default=None,
                        help="Stop gracefully after an epoch once elapsed walltime reaches this limit")
    parser.add_argument("--amp", action="store_true", help="Use bfloat16 autocast on GPU")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_variable_weights(
    items: list[str] | None, variable_names: tuple[str, ...]
) -> dict[str, float] | None:
    if not items:
        return None
    weights: dict[str, float] = {}
    for entry in items:
        if "=" not in entry:
            raise ValueError(f"Expected NAME=WEIGHT for --variable-weights, got {entry!r}")
        name, raw_weight = entry.split("=", 1)
        weight = float(raw_weight)
        if weight <= 0.0:
            raise ValueError(f"Variable weight must be positive for {name!r}: {weight}")
        if name not in variable_names:
            raise ValueError(f"Unknown variable {name!r} in --variable-weights; outputs={list(variable_names)}")
        weights[name] = weight
    return weights


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(
    dataset,
    batch_size: int,
    workers: int,
    distributed: bool,
    shuffle: bool,
    spawn_workers: bool = False,
):
    sampler = None
    if distributed:
        sampler = DistributedSampler(dataset, shuffle=shuffle, drop_last=shuffle)
    kwargs = {}
    if workers > 0:
        kwargs["worker_init_fn"] = _seed_worker
        if spawn_workers:
            kwargs["multiprocessing_context"] = "spawn"
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=False,
        persistent_workers=workers > 0,
        drop_last=shuffle,
        **kwargs,
    )
    return loader, sampler


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: value.to(device, non_blocking=True) for name, value in batch.items()}


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def learning_rate_multiplier(epoch: int, warmup: int, total: int) -> float:
    if warmup > 0 and epoch < warmup:
        return float(epoch + 1) / warmup
    progress = (epoch - warmup) / max(total - warmup - 1, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def initialize_backbone(model: torch.nn.Module, checkpoint_path: Path) -> dict:
    """Load compatible representation weights, excluding scale-specific heads."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source_config = REFINEConfig.from_dict(checkpoint["model_config"])
    target = unwrap_model(model)
    if source_config.variable_names != target.config.variable_names:
        raise ValueError(
            "Backbone checkpoint variables do not match: "
            f"{source_config.variable_names} != {target.config.variable_names}"
        )
    prefixes = (
        "variable_stem.",
        "static_lr_stem.",
        "season_embedding.",
        "shallow.",
        "groups.",
        "encoder_output.",
    )
    target_state = target.state_dict()
    transferred = {
        name: value
        for name, value in checkpoint["model"].items()
        if name.startswith(prefixes)
        and name in target_state
        and target_state[name].shape == value.shape
    }
    if not transferred:
        raise ValueError(f"No compatible backbone weights found in {checkpoint_path}")
    target.load_state_dict(transferred, strict=False)
    transferable = [name for name in target_state if name.startswith(prefixes)]
    return {
        "checkpoint": str(checkpoint_path),
        "source_scale_factor": source_config.scale_factor,
        "loaded_tensors": len(transferred),
        "eligible_tensors": len(transferable),
        "skipped_tensors": len(transferable) - len(transferred),
    }


def load_initial_model(
    model: torch.nn.Module, checkpoint_path: Path, config: REFINEConfig, manifest: dict
) -> None:
    """Load a full trained model for fine-tuning; configuration and data must match."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["model_config"] != config.to_dict():
        raise ValueError("Initial model configuration does not match the CLI configuration")
    source = checkpoint.get("data_manifest", {})
    for key in ("scale_factor", "lr_shape", "hr_shape", "variables", "transforms", "static"):
        if key in source and source[key] != manifest.get(key):
            raise ValueError(f"Initial model and training data differ in {key}")
    unwrap_model(model).load_state_dict(checkpoint["model"], strict=True)


def initialize_from_model(
    model: torch.nn.Module, checkpoint_path: Path, manifest: dict
) -> dict:
    """Copy a trained model into one whose predicted variables may differ.

    Inputs, architecture and data normalization must match. Every non-decoder
    tensor is copied; decoder heads are matched by variable name.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source_config = REFINEConfig.from_dict(checkpoint["model_config"])
    target = unwrap_model(model)
    if source_config.variable_names != target.config.variable_names:
        raise ValueError(
            f"Input variables differ: {source_config.variable_names} != {target.config.variable_names}"
        )
    source = checkpoint.get("data_manifest", {})
    for key in ("scale_factor", "lr_shape", "hr_shape", "transforms", "static"):
        if key in source and source[key] != manifest.get(key):
            raise ValueError(f"Initial model and training data differ in {key}")
    source_state = checkpoint["model"]
    source_index = {name: index for index, name in enumerate(source_config.outputs)}
    loaded, decoder_map = {}, {}
    for key, value in target.state_dict().items():
        source_key = key
        if key.startswith("decoders."):
            _, index, rest = key.split(".", 2)
            name = target.config.outputs[int(index)]
            if name not in source_index:
                raise ValueError(f"Source checkpoint has no {name!r} decoder")
            source_key = f"decoders.{source_index[name]}.{rest}"
            decoder_map[name] = source_index[name]
        if source_key not in source_state or source_state[source_key].shape != value.shape:
            raise ValueError(f"Incompatible or missing source tensor for {key} ({source_key})")
        loaded[key] = source_state[source_key]
    target.load_state_dict(loaded, strict=True)
    return {
        "checkpoint": str(checkpoint_path),
        "source_outputs": list(source_config.outputs),
        "target_outputs": list(target.config.outputs),
        "decoder_source_indices": decoder_map,
        "loaded_tensors": len(loaded),
    }


def recover_early_stop_patience(history_path: Path, checkpoint: dict) -> int:
    if "early_stop_patience_count" in checkpoint:
        return int(checkpoint["early_stop_patience_count"])
    if not history_path.exists():
        return 0
    best_validation = float(checkpoint["best_validation"])
    checkpoint_epoch = int(checkpoint["epoch"])
    patience = 0
    records = [
        json.loads(line) for line in history_path.read_text().splitlines()
        if line.strip()
    ]
    for record in reversed(records):
        if int(record["epoch"]) > checkpoint_epoch:
            continue
        if float(record["validation"]["total"]) <= best_validation + 1e-12:
            break
        patience += 1
    return patience


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_validation: float,
    early_stop_patience_count: int,
    model_config: REFINEConfig,
    data_manifest: dict,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "best_validation": best_validation,
            "early_stop_patience_count": early_stop_patience_count,
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "model_config": model_config.to_dict(),
            "variables": list(model_config.variable_names),
            "data_manifest": data_manifest,
        },
        temporary,
    )
    os.replace(temporary, path)


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    objective: MultivariableLoss,
    device: torch.device,
    amp: bool,
    optimizer: torch.optim.Optimizer | None = None,
    gradient_clip: float = 1.0,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    sums: dict[str, torch.Tensor] = {}
    steps = 0
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for batch in loader:
            batch = move_batch(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp):
                prediction = model(
                    batch["lr"], batch["static_lr"], batch["static_hr"], batch["season"]
                )
            loss, components = objective(
                prediction.float(),
                batch["target"],
                batch["lr"],
                batch["loss_mask"],
                lr_mask=batch.get("lr_mask"),
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss encountered: "
                    f"{ {k: float(v.detach().cpu()) for k, v in components.items()} }"
                )
            if training:
                loss.backward()
                if gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
            for name, value in components.items():
                sums[name] = sums.get(name, torch.zeros((), device=device)) + value.detach().float()
            steps += 1
    if steps == 0:
        raise RuntimeError("Data loader yielded no batches; reduce batch size or increase samples")
    return {name: float(all_reduce_mean(value / steps).cpu()) for name, value in sums.items()}


def main() -> None:
    args = build_parser().parse_args()
    context = initialize_distributed()
    try:
        seed_everything(args.seed + context.rank)
        manifest, patch_dataset_class = load_training_layout(args.data_dir)
        if any(not manifest["splits"][split]["samples"] for split in ("train", "val")):
            raise ValueError("Training requires nonempty train/val splits in the selected manifest")
        variables = tuple(args.variables or manifest["variables"])
        output_variables = tuple(args.output_variables) if args.output_variables else None
        if output_variables == variables:
            output_variables = None
        config = REFINEConfig(
            variable_names=variables,
            embed_dim=args.embed_dim,
            num_groups=args.num_groups,
            blocks_per_group=args.blocks_per_group,
            num_heads=args.num_heads,
            window_size=args.window_size,
            mlp_ratio=args.mlp_ratio,
            scale_factor=int(manifest["scale_factor"]),
            variable_dropout=args.variable_dropout,
            drop_path=args.drop_path,
            output_variables=output_variables,
            decoder_norm=args.decoder_norm,
            decoder_output_init_std=args.decoder_output_init_std,
        )
        dataset_kwargs = {}
        if output_variables is not None:
            dataset_kwargs["target_variables"] = output_variables
        if args.no_stage1_predictions and manifest.get("storage_layout") == "netcdf_patch_index":
            dataset_kwargs["use_stage1_predictions"] = False
        train_dataset = patch_dataset_class(
            args.data_dir,
            split="train",
            core_size=args.core_size,
            halo=args.halo,
            patches_per_day=args.patches_per_day,
            random_patches=True,
            variable_names=variables,
            **dataset_kwargs,
        )
        validation_dataset = patch_dataset_class(
            args.data_dir,
            split="val",
            core_size=args.core_size,
            halo=args.halo,
            patches_per_day=args.validation_patches_per_day,
            random_patches=False,
            variable_names=variables,
            **dataset_kwargs,
        )
        distributed = context.world_size > 1
        spawn_workers = manifest.get("storage_layout") == "netcdf_patch_index"
        train_loader, train_sampler = make_loader(
            train_dataset, args.batch_size, args.num_workers, distributed, shuffle=True,
            spawn_workers=spawn_workers,
        )
        validation_loader, _ = make_loader(
            validation_dataset, args.batch_size, args.num_workers, distributed, shuffle=False,
            spawn_workers=spawn_workers,
        )

        model = REFINE(config).to(context.device)
        if args.init_model:
            load_initial_model(model, args.init_model, config, manifest)
            if context.is_main:
                print(f"Fine-tuning from {args.init_model}", flush=True)
        backbone_initialization = None
        if args.init_from_model:
            backbone_initialization = initialize_from_model(model, args.init_from_model, manifest)
            if context.is_main:
                print(f"Warm-started from {args.init_from_model}: {backbone_initialization}", flush=True)
        if args.init_backbone:
            backbone_initialization = initialize_backbone(model, args.init_backbone)
            if context.is_main:
                print(
                    "Initialized Stage-2 representation from "
                    f"{args.init_backbone}: {backbone_initialization['loaded_tensors']}/"
                    f"{backbone_initialization['eligible_tensors']} tensors",
                    flush=True,
                )
        if distributed:
            device_ids = [context.device.index] if context.device.type == "cuda" else None
            model = DistributedDataParallel(model, device_ids=device_ids)
        variable_weights = parse_variable_weights(args.variable_weights, config.outputs)
        objective = MultivariableLoss(
            variable_names=config.outputs,
            input_variable_names=variables,
            specs=specs_from_manifest(manifest),
            variable_weights=variable_weights,
            mae_weight=args.mae_weight,
            gradient_weight=args.gradient_weight,
            temperature_order_weight=args.temperature_order_weight,
            precipitation_conservation_weight=args.precipitation_conservation_weight,
            scale_factor=config.scale_factor,
            precipitation_huber_beta=args.precipitation_huber_beta,
            precipitation_gradient_weight=args.precipitation_gradient_weight,
            runoff_conservation_weight=args.runoff_conservation_weight,
            runoff_huber_beta=args.runoff_huber_beta,
            runoff_gradient_weight=args.runoff_gradient_weight,
            temperature_huber_beta=args.temperature_huber_beta,
        ).to(context.device)
        optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: learning_rate_multiplier(epoch, args.warmup_epochs, args.epochs),
        )

        history_path = args.run_dir / "history.jsonl"
        start_epoch = 0
        best_validation = float("inf")
        patience = 0
        if args.resume:
            checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
            if checkpoint["model_config"] != config.to_dict():
                raise ValueError("Resume checkpoint model configuration does not match CLI configuration")
            unwrap_model(model).load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            start_epoch = int(checkpoint["epoch"]) + 1
            best_validation = float(checkpoint["best_validation"])
            patience = recover_early_stop_patience(history_path, checkpoint)
            if context.is_main:
                print(
                    f"Resuming after epoch {start_epoch - 1}; "
                    f"best_validation={best_validation:.8f}; patience={patience}",
                    flush=True,
                )

        if context.is_main:
            args.run_dir.mkdir(parents=True, exist_ok=True)
            run_config = vars(args).copy()
            run_config.update({
                "data_dir": str(args.data_dir),
                "run_dir": str(args.run_dir),
                "resume": str(args.resume) if args.resume else None,
                "init_backbone": str(args.init_backbone) if args.init_backbone else None,
                "init_model": str(args.init_model) if args.init_model else None,
                "init_from_model": str(args.init_from_model) if args.init_from_model else None,
                "backbone_initialization": backbone_initialization,
                "model": config.to_dict(),
                "parameters": count_parameters(unwrap_model(model)),
                "world_size": context.world_size,
            })
            (args.run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
            print(json.dumps(run_config, indent=2), flush=True)
        barrier()

        if args.init_model or args.init_from_model:
            # The starting model is the incumbent under the new objective, so a
            # fine-tune that never improves keeps it as best.pt.
            initial_validation = run_epoch(model, validation_loader, objective, context.device, args.amp)
            best_validation = initial_validation["total"]
            if context.is_main:
                (args.run_dir / "initial_validation.json").write_text(
                    json.dumps(initial_validation, indent=2) + "\n"
                )
                save_checkpoint(
                    args.run_dir / "best.pt", model, optimizer, scheduler, -1,
                    best_validation, 0, config, manifest,
                )
                print(json.dumps({"initial_validation": initial_validation}), flush=True)
            barrier()

        run_start = time.monotonic()
        last_completed_epoch = start_epoch - 1
        completed = start_epoch >= args.epochs or patience >= args.early_stop_patience
        stop_reason = "already_complete" if completed else "max_epochs"
        for epoch in ([] if completed else range(start_epoch, args.epochs)):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            train_metrics = run_epoch(
                model, train_loader, objective, context.device, args.amp,
                optimizer=optimizer, gradient_clip=args.gradient_clip,
            )
            validation_metrics = run_epoch(
                model, validation_loader, objective, context.device, args.amp,
            )
            scheduler.step()
            validation_total = validation_metrics["total"]
            improved = validation_total < best_validation
            if improved:
                best_validation = validation_total
                patience = 0
            else:
                patience += 1
            last_completed_epoch = epoch

            if context.is_main:
                record = {
                    "epoch": epoch,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "train": train_metrics,
                    "validation": validation_metrics,
                    "best_validation": best_validation,
                }
                with history_path.open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                save_checkpoint(
                    args.run_dir / "last.pt", model, optimizer, scheduler, epoch,
                    best_validation, patience, config, manifest,
                )
                if improved:
                    save_checkpoint(
                        args.run_dir / "best.pt", model, optimizer, scheduler, epoch,
                        best_validation, patience, config, manifest,
                    )
                print(json.dumps(record), flush=True)
            early_stop = patience >= args.early_stop_patience
            reached_last_epoch = (epoch + 1) >= args.epochs
            time_limit = (
                args.max_run_seconds is not None
                and (time.monotonic() - run_start) >= args.max_run_seconds
            )
            if distributed:
                flags = torch.tensor(
                    [int(early_stop), int(time_limit)], device=context.device
                )
                dist.broadcast(flags, src=0)
                early_stop = bool(flags[0].item())
                time_limit = bool(flags[1].item())
            if early_stop:
                completed = True
                stop_reason = "early_stopping"
                if context.is_main:
                    print(f"Early stopping after epoch {epoch}", flush=True)
                break
            if reached_last_epoch:
                completed = True
                stop_reason = "max_epochs"
                break
            if time_limit:
                completed = False
                stop_reason = "max_run_seconds"
                if context.is_main:
                    print(f"Stopping cleanly after epoch {epoch} due to --max-run-seconds", flush=True)
                break

        if context.is_main:
            status = {
                "complete": bool(completed),
                "reason": stop_reason,
                "last_epoch": int(last_completed_epoch),
                "target_epochs": int(args.epochs),
                "best_validation": float(best_validation),
                "early_stop_patience_count": int(patience),
            }
            status_tmp = args.run_dir / "training_status.json.tmp"
            status_tmp.write_text(json.dumps(status, indent=2) + "\n")
            os.replace(status_tmp, args.run_dir / "training_status.json")
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
