#!/usr/bin/env python3
"""Resumable DDP trainer for 1980-2019 terrain-aware patch SRGAN (Stage 1 & Stage 2).

Streams paired LR/HR patches directly from yearly Daymet/ERA5 NetCDF files to
match the REFINE long-record split (train 1980-2019, validate 2020-2021, hold
out 2022-2023) without duplicating uncompressed Stage-2 .npy caches.

Supports graceful walltime exit (--max-run-seconds) and exact epoch/optimizer
resumption across chained Frontier batch jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import socket
import time
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, DistributedSampler

from loss_torch import WithLoss_D, WithLoss_G_balanced
from netcdf_patch_dataset import (
    STAGE_SPECS,
    NetCDFPatchDaymetDataset,
    fit_minmax_scaler_distributed,
    load_scaled_elevations,
    scan_year_metadata,
)
from srgan_torch import (
    SRGAN_d_lr_odd,
    SRGAN_g_hr_patch_hr_elev,
    SRGAN_g_lr_patch_hr_elev,
)


DEFAULT_BASE_DIR = Path(
    os.environ.get("SRGAN_BASE_DIR", str(Path(__file__).resolve().parent))
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="1980-2019 terrain-aware patch SRGAN (Stage 1 & 2)")
    p.add_argument("--stage", type=int, choices=[1, 2], required=True,
                   help="1: 1deg->0.25deg (4x), 2: 0.25deg->1/24deg (6x)")
    p.add_argument("--var", type=str, choices=["tmax", "tmin", "prcp"], required=True)
    p.add_argument("--version", type=str, default=None,
                   help="Model version name (defaults to srgan_stage{stage}_{var}_1980_2019_hr_elev)")
    p.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    p.add_argument("--data-root", type=Path, default=None,
                   help="Directory of yearly Daymet_ERA5_{var}_dy_{year}_{suffix}.nc files")
    p.add_argument("--dem-root", type=Path, default=None,
                   help="Directory of VICa_DEM_{suffix}_fill0.nc files")

    # REFINE-matched 40-year split (inclusive bounds)
    p.add_argument("--train-year-start", type=int, default=1980)
    p.add_argument("--train-year-end", type=int, default=2019)
    p.add_argument("--val-year-start", type=int, default=2020)
    p.add_argument("--val-year-end", type=int, default=2021)
    p.add_argument("--test-year-start", type=int, default=2022)
    p.add_argument("--test-year-end", type=int, default=2023)

    # Patch & caching configuration (defaults come from STAGE_SPECS)
    p.add_argument("--batch-size", type=int, default=32, help="Per-GPU batch size")
    p.add_argument("--lr-patch-size", type=int, default=None)
    p.add_argument("--patches-per-day", type=int, default=None)
    p.add_argument("--val-patches-per-day", type=int, default=None)
    p.add_argument("--max-cached-lr-days", type=int, default=None)
    p.add_argument("--max-cached-hr-days", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader workers per rank (0 recommended on Frontier ROCm)")

    # Architecture
    p.add_argument("--channels", type=int, default=96)
    p.add_argument("--num-residual-blocks", type=int, default=4)

    # Training schedule & stable optimization (matches tmax_stage1_patch_hr_elev_stable_10yr)
    p.add_argument("--n-epoch-init", type=int, default=50)
    p.add_argument("--n-epoch", type=int, default=50)
    p.add_argument("--early-stop-patience-init", type=int, default=15)
    p.add_argument("--early-stop-patience-adv", type=int, default=20)
    p.add_argument("--w-gan", type=float, default=1e-4)
    p.add_argument("--w-content", type=float, default=1.0)
    p.add_argument("--w-absolute", type=float, default=0.1)
    p.add_argument("--w-gradient", type=float, default=0.1)
    p.add_argument("--lr-init", type=float, default=5e-5)
    p.add_argument("--lr-generator", type=float, default=2e-5)
    p.add_argument("--lr-discriminator", type=float, default=1e-5)
    p.add_argument("--gradient-clip", type=float, default=1.0)
    p.add_argument("--d-train-threshold", type=float, default=0.6)
    p.add_argument("--amp", action="store_true",
                   help="Enable bfloat16 autocast (off by default to preserve fp32 residual precision)")
    p.add_argument("--seed", type=int, default=42)

    # Resumability & debugging
    p.add_argument("--max-run-seconds", type=float, default=6300.0,
                   help="Exit cleanly after an epoch once elapsed time exceeds this budget (seconds)")
    p.add_argument("--max-steps-per-epoch", type=int, default=None,
                   help="Optional cap on train steps per epoch (for smoke tests)")
    p.add_argument("--max-val-steps", type=int, default=None,
                   help="Optional cap on validation steps (for smoke tests)")
    p.add_argument("--detect-anomaly", action="store_true")
    return p


# ============================== DISTRIBUTED ==============================

def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def barrier() -> None:
    if is_dist():
        dist.barrier()


def initialize_distributed():
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    world_size = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))

    if torch.cuda.is_available():
        visible = max(torch.cuda.device_count(), 1)
        device_index = local_rank % visible
        torch.cuda.set_device(device_index)
        device = torch.device("cuda", device_index)
        backend = "nccl"
    else:
        device_index = 0
        device = torch.device("cpu")
        backend = "gloo"

    if world_size > 1 and not dist.is_initialized():
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(local_rank)
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "3443")
        kwargs = {
            "backend": backend,
            "init_method": "env://",
            "rank": rank,
            "world_size": world_size,
        }
        if device.type == "cuda":
            try:
                dist.init_process_group(**kwargs, device_id=device)
            except TypeError:
                dist.init_process_group(**kwargs)
        else:
            dist.init_process_group(**kwargs)

    return rank, world_size, local_rank, device


def cleanup_distributed() -> None:
    if is_dist():
        dist.destroy_process_group()


def broadcast_int(value: int, device: torch.device) -> int:
    if not is_dist():
        return int(value)
    t = torch.tensor([int(value)], dtype=torch.int64, device=device)
    dist.broadcast(t, src=0)
    return int(t.item())


def reduce_sums(values: list[float], device: torch.device) -> list[float]:
    t = torch.tensor(values, dtype=torch.float64, device=device)
    if is_dist():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return [float(x) for x in t.tolist()]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================== ATOMIC I/O ===============================

def atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json_write(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def atomic_pickle_write(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def atomic_npy_save(arr: np.ndarray, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def save_loss_plots(history: dict, path_output: Path) -> None:
    if history["g_init_losses"]:
        plt.figure(figsize=(10, 5))
        plt.plot(history["g_init_losses"], label="Train Init Loss")
        if history["val_init_losses"]:
            plt.plot(history["val_init_losses"], label="Val Init Loss (2020-2021)")
        plt.title("Initial Training Loss (G)")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(path_output / "initial_training_loss.png", dpi=200)
        plt.close()

    if history["g_losses"] and history["d_losses"]:
        fig, ax1 = plt.subplots(figsize=(10, 5))
        ax2 = ax1.twinx()
        l1 = ax1.plot(history["g_losses"], label="Train G Loss", color="tab:blue")
        l2 = ax1.plot(history["val_adv_losses"], label="Val Loss (2020-2021)", color="tab:green")
        l3 = ax2.plot(history["d_losses"], label="Train D Loss", color="tab:orange", alpha=0.8)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("G / Val Loss")
        ax2.set_ylabel("D Loss")
        lines = l1 + l2 + l3
        ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper right")
        fig.suptitle("Adversarial Training Losses")
        ax1.grid(True)
        fig.tight_layout()
        plt.savefig(path_output / "training_loss.png", dpi=200)
        plt.close()


# =============================== TRAINING ================================

def set_requires_grad(model: nn.Module, flag: bool) -> None:
    for param in model.parameters():
        param.requires_grad = flag


def build_loaders(train_dataset, val_dataset, args):
    if is_dist():
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=get_world_size(), rank=get_rank(),
            shuffle=True, drop_last=True, seed=args.seed,
        )
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=get_world_size(), rank=get_rank(),
            shuffle=False, drop_last=False,
        )
    else:
        train_sampler = None
        val_sampler = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=(len(train_dataset) >= args.batch_size),
        num_workers=args.num_workers,
        pin_memory=False,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=False,
        persistent_workers=False,
    )
    return train_loader, val_loader


def make_empty_history() -> dict:
    return {
        "g_init_losses": [],
        "val_init_losses": [],
        "val_init_mae_phys": [],
        "val_init_rmse_phys": [],
        "g_losses": [],
        "d_losses": [],
        "g_content_losses": [],
        "g_gan_losses": [],
        "g_gradient_losses": [],
        "val_adv_losses": [],
        "val_adv_mae_phys": [],
        "val_adv_rmse_phys": [],
        "val_bilinear_mae_phys": None,
        "val_bilinear_rmse_phys": None,
    }


def main() -> None:
    run_start = time.monotonic()
    args = build_parser().parse_args()
    spec = STAGE_SPECS[args.stage]

    lr_patch_size = args.lr_patch_size or spec["default_lr_patch_size"]
    patches_per_day = args.patches_per_day or spec["default_patches_per_day"]
    val_patches_per_day = args.val_patches_per_day or spec["default_val_patches_per_day"]
    max_cached_lr_days = (
        spec["default_max_cached_lr_days"]
        if args.max_cached_lr_days is None else args.max_cached_lr_days
    )
    max_cached_hr_days = (
        spec["default_max_cached_hr_days"]
        if args.max_cached_hr_days is None else args.max_cached_hr_days
    )
    scale_factor = spec["scale_factor"]
    lr_suffix = spec["lr_suffix"]
    hr_suffix = spec["hr_suffix"]

    version = args.version or f"srgan_stage{args.stage}_{args.var}_1980_2019_hr_elev"
    base_dir = Path(args.base_dir).resolve()
    data_root = Path(args.data_root) if args.data_root else (base_dir / "daymet" / "long_record" / "data")
    dem_root = Path(args.dem_root) if args.dem_root else (base_dir / "daymet" / "long_record" / "dem")

    checkpoint_dir = base_dir / "models" / version
    path_output = base_dir / "output" / version

    rank, world_size, local_rank, device = initialize_distributed()
    seed_everything(args.seed + rank * 1009)
    if args.detect_anomaly and rank == 0:
        torch.autograd.set_detect_anomaly(True)

    if rank == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path_output.mkdir(parents=True, exist_ok=True)
    barrier()

    status_path = checkpoint_dir / "training_status.json"
    state_path = checkpoint_dir / "training_state.pt"
    g_init_path = checkpoint_dir / "g_init.pth"
    g_path = checkpoint_dir / "g.pth"
    d_path = checkpoint_dir / "d.pth"
    scaler_path = checkpoint_dir / "scaler.pkl"
    loss_json_path = checkpoint_dir / "avg_loss_data.json"

    already_done = 0
    if rank == 0 and status_path.exists():
        try:
            st = json.loads(status_path.read_text())
            if st.get("complete") is True:
                already_done = 1
        except Exception:
            already_done = 0
    if broadcast_int(already_done, device) == 1:
        if rank == 0:
            print(f"[{version}] Training already complete ({status_path}); exiting cleanly.", flush=True)
        cleanup_distributed()
        return

    train_years = list(range(args.train_year_start, args.train_year_end + 1))
    val_years = list(range(args.val_year_start, args.val_year_end + 1))
    test_years = list(range(args.test_year_start, args.test_year_end + 1))
    active_years = sorted(set(train_years + val_years))

    if rank == 0:
        gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        print("=" * 80, flush=True)
        print(f"SRGAN Long-Record Training: {version}", flush=True)
        print(f"Host={socket.gethostname()} world_size={world_size} device={gpu_name}", flush=True)
        print(f"Stage={args.stage} ({lr_suffix} -> {hr_suffix}, {scale_factor}x) var={args.var}", flush=True)
        print(
            f"Years: train={args.train_year_start}-{args.train_year_end} ({len(train_years)}y), "
            f"val={args.val_year_start}-{args.val_year_end} ({len(val_years)}y), "
            f"heldout_test={args.test_year_start}-{args.test_year_end} ({len(test_years)}y)",
            flush=True,
        )
        print("=" * 80, flush=True)

    # 1) Header metadata scan on rank 0, then broadcast
    meta_box = [None]
    if rank == 0:
        year_lengths, lr_shape, hr_shape = scan_year_metadata(
            data_root=data_root,
            var=args.var,
            years=active_years,
            lr_suffix=lr_suffix,
            hr_suffix=hr_suffix,
            scale_factor=scale_factor,
        )
        meta_box[0] = (year_lengths, lr_shape, hr_shape)
    if is_dist():
        dist.broadcast_object_list(meta_box, src=0)
    year_lengths, lr_shape, hr_shape = meta_box[0]

    # 2) Scaled 2D elevations (written once on rank 0, loaded by all ranks)
    elev_lr_path = path_output / "elev_lr_scaled.npy"
    elev_hr_path = path_output / "elev_hr_scaled.npy"
    elev_meta_box = [None]
    if rank == 0:
        elev_lr_scaled, elev_hr_scaled, elev_meta = load_scaled_elevations(
            dem_root=dem_root,
            lr_suffix=lr_suffix,
            hr_suffix=hr_suffix,
            scale_factor=scale_factor,
        )
        if not elev_lr_path.exists():
            atomic_npy_save(elev_lr_scaled, elev_lr_path)
        if not elev_hr_path.exists():
            atomic_npy_save(elev_hr_scaled, elev_hr_path)
        elev_meta_box[0] = elev_meta
    barrier()
    if is_dist():
        dist.broadcast_object_list(elev_meta_box, src=0)
    elev_meta = elev_meta_box[0]
    elev_lr_scaled = np.load(elev_lr_path)
    elev_hr_scaled = np.load(elev_hr_path)

    # 3) MinMax scaler fit over 1980-2019 training years only (distributed, cached to scaler.pkl)
    has_scaler = broadcast_int(int(scaler_path.exists()), device)
    if has_scaler == 1:
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        if rank == 0:
            print(
                f"[scaler] Loaded existing {scaler_path}: "
                f"min={scaler.data_min_:.4f}, max={scaler.data_max_:.4f}",
                flush=True,
            )
    else:
        t0 = time.monotonic()
        if rank == 0:
            print(f"[scaler] Fitting distributed MinMaxScaler over {len(train_years)} training years...", flush=True)
        scaler = fit_minmax_scaler_distributed(
            data_root=data_root,
            var=args.var,
            train_years=train_years,
            lr_suffix=lr_suffix,
            hr_suffix=hr_suffix,
            device=device,
        )
        if rank == 0:
            atomic_pickle_write(scaler, scaler_path)
            print(
                f"[scaler] Fit complete in {time.monotonic() - t0:.1f}s: "
                f"min={scaler.data_min_:.4f}, max={scaler.data_max_:.4f}, scale={scaler.scale_:.4f}",
                flush=True,
            )
        barrier()

    # 4) Datasets and DataLoaders
    train_dataset = NetCDFPatchDaymetDataset(
        data_root=data_root,
        var=args.var,
        years=train_years,
        year_lengths=year_lengths,
        lr_shape=lr_shape,
        hr_shape=hr_shape,
        lr_suffix=lr_suffix,
        hr_suffix=hr_suffix,
        scaler=scaler,
        elev_lr_scaled=elev_lr_scaled,
        elev_hr_scaled=elev_hr_scaled,
        lr_patch_size=lr_patch_size,
        scale_factor=scale_factor,
        patches_per_day=patches_per_day,
        random_patches=True,
        max_cached_lr_days=max_cached_lr_days,
        max_cached_hr_days=max_cached_hr_days,
    )
    val_dataset = NetCDFPatchDaymetDataset(
        data_root=data_root,
        var=args.var,
        years=val_years,
        year_lengths=year_lengths,
        lr_shape=lr_shape,
        hr_shape=hr_shape,
        lr_suffix=lr_suffix,
        hr_suffix=hr_suffix,
        scaler=scaler,
        elev_lr_scaled=elev_lr_scaled,
        elev_hr_scaled=elev_hr_scaled,
        lr_patch_size=lr_patch_size,
        scale_factor=scale_factor,
        patches_per_day=val_patches_per_day,
        random_patches=False,
        max_cached_lr_days=len(val_years) * 366,
        max_cached_hr_days=(len(val_years) * 366 if args.stage == 1 else 0),
    )
    train_loader, val_loader = build_loaders(train_dataset, val_dataset, args)

    # 5) Models
    if args.stage == 1:
        gen_name = "patch_hr_elev"
        G_raw = SRGAN_g_lr_patch_hr_elev(
            in_channels=2, channels=args.channels, num_residual_blocks=args.num_residual_blocks
        ).to(device)
    else:
        gen_name = "patch_hr_elev_6x"
        G_raw = SRGAN_g_hr_patch_hr_elev(
            in_channels=2, channels=args.channels, num_residual_blocks=args.num_residual_blocks
        ).to(device)

    D_raw = SRGAN_d_lr_odd(hr_size=train_dataset.hr_patch_shape).to(device)

    g_params = sum(p.numel() for p in G_raw.parameters())
    d_params = sum(p.numel() for p in D_raw.parameters())

    if rank == 0:
        run_config = {
            "model_version": version,
            "stage": args.stage,
            "var": args.var,
            "generator": gen_name,
            "discriminator": "SRGAN_d_lr_odd",
            "generator_params": g_params,
            "discriminator_params": d_params,
            "channels": args.channels,
            "num_residual_blocks": args.num_residual_blocks,
            "lr_suffix": lr_suffix,
            "hr_suffix": hr_suffix,
            "lr_shape": list(lr_shape),
            "hr_shape": list(hr_shape),
            "lr_patch_size": lr_patch_size,
            "hr_patch_size": train_dataset.hr_patch_size,
            "scale_factor": scale_factor,
            "patches_per_day": patches_per_day,
            "val_patches_per_day": val_patches_per_day,
            "batch_size_per_gpu": args.batch_size,
            "world_size": world_size,
            "train_years": [args.train_year_start, args.train_year_end],
            "val_years": [args.val_year_start, args.val_year_end],
            "test_years": [args.test_year_start, args.test_year_end],
            "train_days": len(train_dataset.samples),
            "val_days": len(val_dataset.samples),
            "data_root": str(data_root),
            "dem_root": str(dem_root),
            "scaler_min": float(scaler.data_min_),
            "scaler_max": float(scaler.data_max_),
            "elev_norm": elev_meta,
            "n_epoch_init": args.n_epoch_init,
            "n_epoch": args.n_epoch,
            "lr_init": args.lr_init,
            "lr_generator": args.lr_generator,
            "lr_discriminator": args.lr_discriminator,
            "w_gan": args.w_gan,
            "w_content": args.w_content,
            "w_absolute": args.w_absolute,
            "w_gradient": args.w_gradient,
            "gradient_clip": args.gradient_clip,
            "d_train_threshold": args.d_train_threshold,
            "amp": bool(args.amp),
        }
        atomic_json_write(run_config, path_output / "run_config.json")
        print(
            f"[config] G={gen_name} ({g_params:,} params), D=SRGAN_d_lr_odd ({d_params:,} params), "
            f"patch={lr_patch_size}->{train_dataset.hr_patch_size}, "
            f"train_steps/epoch={len(train_loader)}, val_steps={len(val_loader)}",
            flush=True,
        )

    # 6) Optimizers, schedulers, and resumable state (loaded BEFORE DDP wrap)
    g_optimizer_init = optim.Adam(G_raw.parameters(), lr=args.lr_init, betas=(0.9, 0.999))
    g_optimizer = optim.Adam(G_raw.parameters(), lr=args.lr_generator, betas=(0.9, 0.999))
    d_optimizer = optim.Adam(D_raw.parameters(), lr=args.lr_discriminator, betas=(0.5, 0.999))

    g_lr_sched_init = optim.lr_scheduler.StepLR(g_optimizer_init, step_size=25, gamma=0.5)
    g_lr_sched = optim.lr_scheduler.StepLR(g_optimizer, step_size=50, gamma=0.8)
    d_lr_sched = optim.lr_scheduler.StepLR(d_optimizer, step_size=100, gamma=0.8)

    phase = "init" if args.n_epoch_init > 0 else "adv"
    next_epoch = 0
    best_loss_init = float("inf")
    wait_init = 0
    best_val_adv = float("inf")
    wait_adv = 0
    prev_g_avg = float("inf")
    prev_d_avg = float("inf")
    history = make_empty_history()

    has_state = broadcast_int(int(state_path.exists()), device)
    if has_state == 1:
        ckpt = torch.load(state_path, map_location=device, weights_only=False)
        G_raw.load_state_dict(ckpt["G"])
        D_raw.load_state_dict(ckpt["D"])
        g_optimizer_init.load_state_dict(ckpt["g_optimizer_init"])
        g_optimizer.load_state_dict(ckpt["g_optimizer"])
        d_optimizer.load_state_dict(ckpt["d_optimizer"])
        g_lr_sched_init.load_state_dict(ckpt["g_lr_sched_init"])
        g_lr_sched.load_state_dict(ckpt["g_lr_sched"])
        d_lr_sched.load_state_dict(ckpt["d_lr_sched"])
        phase = str(ckpt["phase"])
        next_epoch = int(ckpt["next_epoch"])
        best_loss_init = float(ckpt["best_loss_init"])
        wait_init = int(ckpt["wait_init"])
        best_val_adv = float(ckpt["best_val_adv"])
        wait_adv = int(ckpt["wait_adv"])
        prev_g_avg = float(ckpt["prev_g_avg"])
        prev_d_avg = float(ckpt["prev_d_avg"])
        history = ckpt["history"]
        if rank == 0:
            print(
                f"[resume] Loaded {state_path}: phase={phase}, next_epoch={next_epoch}, "
                f"best_init={best_loss_init:.6e} (wait={wait_init}), "
                f"best_adv={best_val_adv:.6e} (wait={wait_adv})",
                flush=True,
            )
    barrier()

    if is_dist():
        ddp_kwargs = {"find_unused_parameters": True}
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [device.index]
        G = nn.parallel.DistributedDataParallel(G_raw, **ddp_kwargs)
        D = nn.parallel.DistributedDataParallel(D_raw, **ddp_kwargs)
    else:
        G = G_raw
        D = D_raw

    criterion_gan = nn.BCEWithLogitsLoss().to(device)
    criterion_content = nn.MSELoss().to(device)
    criterion_absolute = nn.L1Loss().to(device)
    net_with_loss_D = WithLoss_D(D_net=D, loss_fn=criterion_gan)
    net_with_loss_G = WithLoss_G_balanced(
        D_net=D,
        loss_fn_gan=criterion_gan,
        loss_fn_content=criterion_content,
        loss_fn_abs=criterion_absolute,
        w_gan=args.w_gan,
        w_content=args.w_content,
        w_abs=args.w_absolute,
        w_gradient=args.w_gradient,
    )

    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (args.amp and device.type == "cuda") else nullcontext()
    )
    phys_scale = float(scaler.scale_)

    @torch.no_grad()
    def evaluate_validation(compute_bilinear: bool = False):
        G.eval()
        totals = torch.zeros(5, device=device, dtype=torch.float64)
        for step_idx, (lr_patch, hr_patch, hr_elev) in enumerate(val_loader):
            if args.max_val_steps is not None and step_idx >= args.max_val_steps:
                break
            lr_patch = lr_patch.to(device, non_blocking=True)
            hr_patch = hr_patch.to(device, non_blocking=True)
            hr_elev = hr_elev.to(device, non_blocking=True)
            with autocast_ctx:
                pred = G(lr_patch, hr_elev)
            diff = pred.float() - hr_patch.float()
            totals[0] += torch.sum(diff * diff).double()
            totals[1] += torch.sum(torch.abs(diff)).double()
            totals[2] += float(diff.numel())
            if compute_bilinear:
                base = F.interpolate(
                    lr_patch[:, :1].float(),
                    scale_factor=scale_factor,
                    mode="bilinear",
                    align_corners=False,
                )
                bdiff = base - hr_patch.float()
                totals[3] += torch.sum(bdiff * bdiff).double()
                totals[4] += torch.sum(torch.abs(bdiff)).double()
        if is_dist():
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        G.train()
        n = max(float(totals[2].item()), 1.0)
        mse = float(totals[0].item()) / n
        mae = float(totals[1].item()) / n
        val_loss = mse + args.w_absolute * mae
        mae_phys = mae * phys_scale
        rmse_phys = (mse ** 0.5) * phys_scale
        base_mae_phys = None
        base_rmse_phys = None
        if compute_bilinear:
            base_mse = float(totals[3].item()) / n
            base_mae = float(totals[4].item()) / n
            base_mae_phys = base_mae * phys_scale
            base_rmse_phys = (base_mse ** 0.5) * phys_scale
        return val_loss, mae_phys, rmse_phys, base_mae_phys, base_rmse_phys

    def save_progress(cur_phase: str, cur_next_epoch: int) -> None:
        if rank != 0:
            return
        state_payload = {
            "phase": cur_phase,
            "next_epoch": cur_next_epoch,
            "G": G_raw.state_dict(),
            "D": D_raw.state_dict(),
            "g_optimizer_init": g_optimizer_init.state_dict(),
            "g_optimizer": g_optimizer.state_dict(),
            "d_optimizer": d_optimizer.state_dict(),
            "g_lr_sched_init": g_lr_sched_init.state_dict(),
            "g_lr_sched": g_lr_sched.state_dict(),
            "d_lr_sched": d_lr_sched.state_dict(),
            "best_loss_init": best_loss_init,
            "wait_init": wait_init,
            "best_val_adv": best_val_adv,
            "wait_adv": wait_adv,
            "prev_g_avg": prev_g_avg,
            "prev_d_avg": prev_d_avg,
            "history": history,
        }
        atomic_torch_save(state_payload, state_path)
        atomic_json_write(history, loss_json_path)
        atomic_json_write(
            {
                "version": version,
                "stage": args.stage,
                "var": args.var,
                "complete": cur_phase == "complete",
                "phase": cur_phase,
                "next_epoch": cur_next_epoch,
                "best_val_init": best_loss_init if np.isfinite(best_loss_init) else None,
                "best_val_adv": best_val_adv if np.isfinite(best_val_adv) else None,
                "best_init_mae_phys": min(history["val_init_mae_phys"]) if history["val_init_mae_phys"] else None,
                "best_adv_mae_phys": min(history["val_adv_mae_phys"]) if history["val_adv_mae_phys"] else None,
                "val_bilinear_mae_phys": history["val_bilinear_mae_phys"],
                "val_bilinear_rmse_phys": history["val_bilinear_rmse_phys"],
            },
            status_path,
        )

    def walltime_reached() -> bool:
        hit = 0
        if rank == 0 and args.max_run_seconds is not None:
            if (time.monotonic() - run_start) >= args.max_run_seconds:
                hit = 1
        return broadcast_int(hit, device) == 1

    min_delta = 1e-8

    # =====================================================================
    # Phase 1: Generator Pretraining (Content + L1 + Spatial Gradient)
    # =====================================================================
    if phase == "init":
        if next_epoch >= args.n_epoch_init:
            if g_init_path.exists():
                G_raw.load_state_dict(torch.load(g_init_path, map_location=device, weights_only=True))
            phase = "adv" if args.n_epoch > 0 else "complete"
            next_epoch = 0
            save_progress(phase, next_epoch)
            barrier()
        set_requires_grad(G, True)
        set_requires_grad(D, False)
        for epoch in range(next_epoch, args.n_epoch_init):
            ep_t0 = time.monotonic()
            if is_dist() and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            seed_everything(args.seed + epoch * 10007 + rank * 1009)

            G.train()
            g_sum = 0.0
            steps = 0
            for step_idx, (lr_patch, hr_patch, hr_elev) in enumerate(train_loader):
                if args.max_steps_per_epoch is not None and step_idx >= args.max_steps_per_epoch:
                    break
                lr_patch = lr_patch.to(device, non_blocking=True)
                hr_patch = hr_patch.to(device, non_blocking=True)
                hr_elev = hr_elev.to(device, non_blocking=True)

                g_optimizer_init.zero_grad(set_to_none=True)
                with autocast_ctx:
                    prediction = G(lr_patch, hr_elev)
                    loss = (
                        criterion_content(prediction, hr_patch)
                        + args.w_absolute * criterion_absolute(prediction, hr_patch)
                        + args.w_gradient * WithLoss_G_balanced.gradient_loss(prediction, hr_patch)
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(G.parameters(), args.gradient_clip)
                g_optimizer_init.step()

                g_sum += float(loss.detach().item())
                steps += 1

            red_g, red_steps = reduce_sums([g_sum, float(steps)], device)
            g_avg = red_g / max(red_steps, 1.0)

            need_bilinear = history["val_bilinear_mae_phys"] is None
            val_loss, val_mae_c, val_rmse_c, base_mae_c, base_rmse_c = evaluate_validation(
                compute_bilinear=need_bilinear
            )
            if need_bilinear and base_mae_c is not None:
                history["val_bilinear_mae_phys"] = base_mae_c
                history["val_bilinear_rmse_phys"] = base_rmse_c

            history["g_init_losses"].append(g_avg)
            history["val_init_losses"].append(val_loss)
            history["val_init_mae_phys"].append(val_mae_c)
            history["val_init_rmse_phys"].append(val_rmse_c)
            g_lr_sched_init.step()

            if val_loss < best_loss_init - min_delta:
                best_loss_init = val_loss
                wait_init = 0
                if rank == 0:
                    atomic_torch_save(G_raw.state_dict(), g_init_path)
            else:
                wait_init += 1

            next_epoch = epoch + 1
            init_done = (next_epoch >= args.n_epoch_init) or (wait_init >= args.early_stop_patience_init)

            if rank == 0:
                base_str = (
                    f" bil_mae={history['val_bilinear_mae_phys']:.4f}"
                    if history["val_bilinear_mae_phys"] is not None else ""
                )
                print(
                    f"[init] epoch {epoch + 1}/{args.n_epoch_init} "
                    f"g_loss={g_avg:.6e} val_loss={val_loss:.6e} "
                    f"val_mae={val_mae_c:.4f} val_rmse={val_rmse_c:.4f}{base_str} "
                    f"best={best_loss_init:.6e} wait={wait_init}/{args.early_stop_patience_init} "
                    f"time={time.monotonic() - ep_t0:.1f}s",
                    flush=True,
                )

            barrier()
            if init_done:
                if rank == 0:
                    reason = "early stopping" if wait_init >= args.early_stop_patience_init else "max init epochs"
                    print(f"[init] Completed ({reason}); loading best g_init.pth for adversarial phase.", flush=True)
                if g_init_path.exists():
                    G_raw.load_state_dict(torch.load(g_init_path, map_location=device, weights_only=True))
                phase = "adv" if args.n_epoch > 0 else "complete"
                next_epoch = 0
                save_progress(phase, next_epoch)
                barrier()
                break

            save_progress("init", next_epoch)
            barrier()

            if walltime_reached():
                if rank == 0:
                    print(f"[walltime] Reached {args.max_run_seconds:.0f}s during init; exiting for resume.", flush=True)
                    save_loss_plots(history, path_output)
                train_dataset.close()
                val_dataset.close()
                cleanup_distributed()
                return

    # Check walltime before entering adversarial phase if we just transitioned
    if phase == "adv" and walltime_reached():
        if rank == 0:
            print(f"[walltime] Reached {args.max_run_seconds:.0f}s before adv start; exiting for resume.", flush=True)
            save_loss_plots(history, path_output)
        train_dataset.close()
        val_dataset.close()
        cleanup_distributed()
        return

    # =====================================================================
    # Phase 2: Adversarial Fine-Tuning (Balanced Content + Gradient + GAN)
    # =====================================================================
    if phase == "adv":
        for epoch in range(next_epoch, args.n_epoch):
            ep_t0 = time.monotonic()
            if is_dist() and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(args.n_epoch_init + epoch)
            seed_everything(args.seed + (args.n_epoch_init + epoch) * 10007 + rank * 1009)

            train_G = True
            train_D_flag = int((prev_d_avg > args.d_train_threshold) or (epoch == 0))
            train_D = bool(broadcast_int(train_D_flag, device))

            G.train()
            D.train()
            g_sum = d_sum = content_sum = gan_sum = gradient_sum = 0.0
            steps = 0

            for step_idx, (lr_patch, hr_patch, hr_elev) in enumerate(train_loader):
                if args.max_steps_per_epoch is not None and step_idx >= args.max_steps_per_epoch:
                    break
                lr_patch = lr_patch.to(device, non_blocking=True)
                hr_patch = hr_patch.to(device, non_blocking=True)
                hr_elev = hr_elev.to(device, non_blocking=True)

                # 1) Generator update
                set_requires_grad(D, False)
                set_requires_grad(G, True)
                g_optimizer.zero_grad(set_to_none=True)
                with autocast_ctx:
                    fake = G(lr_patch, hr_elev)
                    g_loss_val, content_val, gan_val, _, _, gradient_val = net_with_loss_G.components(
                        hr_patch, fake
                    )
                g_loss_val.backward()
                torch.nn.utils.clip_grad_norm_(G.parameters(), args.gradient_clip)
                g_optimizer.step()

                # 2) Discriminator update (or monitor-only when D is already strong)
                fake_d = fake.detach()
                if train_D:
                    set_requires_grad(D, True)
                    set_requires_grad(G, False)
                    d_optimizer.zero_grad(set_to_none=True)
                    with autocast_ctx:
                        d_loss_val = net_with_loss_D(hr_patch, fake_d)
                    d_loss_val.backward()
                    torch.nn.utils.clip_grad_norm_(D.parameters(), args.gradient_clip)
                    d_optimizer.step()
                else:
                    with torch.no_grad(), autocast_ctx:
                        d_loss_val = net_with_loss_D(hr_patch, fake_d)

                g_sum += float(g_loss_val.detach().item())
                d_sum += float(d_loss_val.detach().item())
                content_sum += float(content_val.detach().item())
                gan_sum += float(gan_val.detach().item())
                gradient_sum += float(gradient_val.detach().item())
                steps += 1

            red_g, red_d, red_c, red_gan, red_grad, red_steps = reduce_sums(
                [g_sum, d_sum, content_sum, gan_sum, gradient_sum, float(steps)], device
            )
            denom = max(red_steps, 1.0)
            g_avg = red_g / denom
            d_avg = red_d / denom
            content_avg = red_c / denom
            gan_avg = red_gan / denom
            gradient_avg = red_grad / denom

            need_bilinear = history["val_bilinear_mae_phys"] is None
            val_loss, val_mae_c, val_rmse_c, base_mae_c, base_rmse_c = evaluate_validation(
                compute_bilinear=need_bilinear
            )
            if need_bilinear and base_mae_c is not None:
                history["val_bilinear_mae_phys"] = base_mae_c
                history["val_bilinear_rmse_phys"] = base_rmse_c

            history["g_losses"].append(g_avg)
            history["d_losses"].append(d_avg)
            history["g_content_losses"].append(content_avg)
            history["g_gan_losses"].append(gan_avg)
            history["g_gradient_losses"].append(gradient_avg)
            history["val_adv_losses"].append(val_loss)
            history["val_adv_mae_phys"].append(val_mae_c)
            history["val_adv_rmse_phys"].append(val_rmse_c)

            prev_g_avg = g_avg
            prev_d_avg = d_avg

            if val_loss < best_val_adv - min_delta:
                best_val_adv = val_loss
                wait_adv = 0
                if rank == 0:
                    atomic_torch_save(G_raw.state_dict(), g_path)
                    atomic_torch_save(D_raw.state_dict(), d_path)
            else:
                wait_adv += 1

            g_lr_sched.step()
            if train_D:
                d_lr_sched.step()

            next_epoch = epoch + 1
            adv_done = (next_epoch >= args.n_epoch) or (wait_adv >= args.early_stop_patience_adv)

            if rank == 0:
                print(
                    f"[adv] epoch {epoch + 1}/{args.n_epoch} "
                    f"G_loss={g_avg:.6e} content={content_avg:.6e} gan={gan_avg:.4f} "
                    f"grad={gradient_avg:.6e} D_loss={d_avg:.4f} train_D={train_D} "
                    f"val_loss={val_loss:.6e} val_mae={val_mae_c:.4f} val_rmse={val_rmse_c:.4f} "
                    f"best={best_val_adv:.6e} wait={wait_adv}/{args.early_stop_patience_adv} "
                    f"time={time.monotonic() - ep_t0:.1f}s",
                    flush=True,
                )

            if adv_done:
                phase = "complete"
                save_progress(phase, next_epoch)
                if rank == 0:
                    save_loss_plots(history, path_output)
                    print(f"[{version}] Training complete!", flush=True)
                barrier()
                break

            save_progress("adv", next_epoch)
            barrier()

            if walltime_reached():
                if rank == 0:
                    print(f"[walltime] Reached {args.max_run_seconds:.0f}s during adv; exiting for resume.", flush=True)
                    save_loss_plots(history, path_output)
                train_dataset.close()
                val_dataset.close()
                cleanup_distributed()
                return

    if phase == "complete" and rank == 0:
        save_loss_plots(history, path_output)

    train_dataset.close()
    val_dataset.close()
    cleanup_distributed()


if __name__ == "__main__":
    main()
