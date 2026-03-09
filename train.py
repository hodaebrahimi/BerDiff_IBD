"""
Training script for BerDiff-IBD: Uncertainty-guided Bernoulli diffusion
for intestinal tract segmentation.

Usage:
    python train.py --data_dir /path/to/Dataset300_RAOS_IBD_FullSplit --epochs 100

Reads directly from the nnUNet Dataset300 directory.
Soft pseudo-labels --> binary mask + Bernoulli variance map.
"""

import argparse
import os
import sys
import time
import json

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

# Add codes/ to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "codes"))

from scripts.script_util import create_model_and_diffusion
from diffusion.resample import UniformSampler
from data.intestinal_tract_dataset import (
    IntestinalTractDataset,
    get_train_test_cases,
    train_val_split,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train BerDiff-IBD")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to nnUNet dataset dir (Dataset300_RAOS_IBD_FullSplit)")
    parser.add_argument("--cache_dir", type=str, default="cache",
                        help="Directory to cache slice index for faster re-init")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--save_every", type=int, default=10,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--log_every", type=int, default=50,
                        help="Log training loss every N steps")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")

    # Model config
    parser.add_argument("--image_size", type=int, default=None,
                        help="Spatial size to crop/pad to (None = use native resolution)")
    parser.add_argument("--n_context", type=int, default=3,
                        help="Number of neighboring CT slices on each side")
    parser.add_argument("--min_foreground", type=int, default=50,
                        help="Minimum foreground voxels in center mask slice")
    parser.add_argument("--num_channels", type=int, default=128,
                        help="Base channel count for UNet")
    parser.add_argument("--num_res_blocks", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--attention_resolutions", type=str, default="16,8")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--diffusion_steps", type=int, default=1000)
    parser.add_argument("--noise_schedule", type=str, default="linear")
    parser.add_argument("--ltype", type=str, default="bce",
                        choices=["bce", "kl", "rescale_kl", "mix"])
    parser.add_argument("--mean_type", type=str, default="xstart",
                        choices=["xstart", "epsilon", "previous"])
    parser.add_argument("--use_spatial_variance", action="store_true", default=True,
                        help="Use spatially non-uniform forward process")
    parser.add_argument("--no_spatial_variance", dest="use_spatial_variance",
                        action="store_false")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main():
    args = parse_args()

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data — read from nnUNet format
    train_cases, test_cases = get_train_test_cases(args.data_dir)
    print(f"Found {len(train_cases)} training cases, {len(test_cases)} test cases")
    if len(train_cases) == 0:
        raise RuntimeError(f"No training cases found in {args.data_dir}")

    train_split, val_split = train_val_split(train_cases, val_ratio=args.val_ratio, seed=args.seed)
    print(f"Train: {len(train_split)} cases, Val: {len(val_split)} cases")

    train_ds = IntestinalTractDataset(
        train_split, n_context=args.n_context,
        min_foreground=args.min_foreground, image_size=args.image_size,
        cache_dir=args.cache_dir,
    )
    val_ds = IntestinalTractDataset(
        val_split, n_context=args.n_context,
        min_foreground=args.min_foreground, image_size=args.image_size,
        cache_dir=args.cache_dir,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
    )

    # Determine image size from a sample if not specified
    sample_ct, sample_mask, sample_var = train_ds[0]
    H, W = sample_ct.shape[1], sample_ct.shape[2]
    n_ct_channels = sample_ct.shape[0]  # 2*n_context + 1
    print(f"CT stack channels: {n_ct_channels}, Spatial size: {H}x{W}")

    # img_channels = CT stack (7) + variance map (1) = 8
    # in_channels = noisy mask = 1
    # Total input to UNet = in_channels + img_channels = 9
    img_channels = n_ct_channels + 1  # CT + variance

    # Determine a valid image_size for channel_mult selection
    # Use the minimum of H, W rounded down to nearest power of 2
    if args.image_size is not None:
        model_image_size = args.image_size
    else:
        # Pick a supported image size
        min_dim = min(H, W)
        if min_dim >= 512:
            model_image_size = 512
        elif min_dim >= 256:
            model_image_size = 256
        elif min_dim >= 128:
            model_image_size = 128
        elif min_dim >= 64:
            model_image_size = 64
        else:
            model_image_size = 32
        print(f"Auto-selected model_image_size={model_image_size} for spatial dim {H}x{W}")

    # Create model and diffusion
    model, diffusion = create_model_and_diffusion(
        image_size=model_image_size,
        img_channels=img_channels,
        num_channels=args.num_channels,
        num_res_blocks=args.num_res_blocks,
        num_heads=args.num_heads,
        num_heads_upsample=-1,
        attention_resolutions=args.attention_resolutions,
        dropout=args.dropout,
        diffusion_steps=args.diffusion_steps,
        noise_schedule=args.noise_schedule,
        timestep_respacing="",
        ltype=args.ltype,
        mean_type=args.mean_type,
        rescale_timesteps=True,
        use_checkpoint=False,
        use_scale_shift_norm=True,
        use_spatial_variance=args.use_spatial_variance,
    )
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    schedule_sampler = UniformSampler(diffusion)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Resume
    start_epoch = 0
    if args.resume is not None and os.path.isfile(args.resume):
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Resumed at epoch {start_epoch}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Save config
    config_path = os.path.join(args.checkpoint_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2)

    # Training loop
    log_file = os.path.join(args.checkpoint_dir, "training_log.csv")
    if start_epoch == 0:
        with open(log_file, "w") as f:
            f.write("epoch,train_loss,val_loss,time_sec\n")

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        # Train
        model.train()
        train_losses = []
        for step, (ct_stack, mask, var_map) in enumerate(train_loader):
            ct_stack = ct_stack.to(device)   # (B, 7, H, W)
            mask = mask.to(device)           # (B, 1, H, W)
            var_map = var_map.to(device)     # (B, 1, H, W)

            # Build conditioning image: concatenate CT stack + variance map
            # img shape: (B, 8, H, W)
            img = torch.cat([ct_stack, var_map], dim=1)

            # Sample timesteps
            t, weights = schedule_sampler.sample(mask.shape[0], device)

            # Compute loss
            # x_start = mask, model_kwargs = {"img": img}, var_map = var_map
            losses = diffusion.training_losses(
                model, mask, t,
                model_kwargs={"img": img},
                var_map=var_map if args.use_spatial_variance else None,
            )
            loss = (losses["loss"] * weights).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_losses.append(loss.item())

            if step % args.log_every == 0:
                print(f"  Epoch {epoch+1}/{args.epochs}, Step {step}/{len(train_loader)}, "
                      f"Loss: {loss.item():.6f}")

        avg_train_loss = np.mean(train_losses)

        # Validate
        model.eval()
        val_losses = []
        with torch.no_grad():
            for ct_stack, mask, var_map in val_loader:
                ct_stack = ct_stack.to(device)
                mask = mask.to(device)
                var_map = var_map.to(device)

                img = torch.cat([ct_stack, var_map], dim=1)
                t, weights = schedule_sampler.sample(mask.shape[0], device)

                losses = diffusion.training_losses(
                    model, mask, t,
                    model_kwargs={"img": img},
                    var_map=var_map if args.use_spatial_variance else None,
                )
                loss = (losses["loss"] * weights).mean()
                val_losses.append(loss.item())

        avg_val_loss = np.mean(val_losses) if val_losses else float("nan")
        epoch_time = time.time() - epoch_start

        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train Loss: {avg_train_loss:.6f} | "
              f"Val Loss: {avg_val_loss:.6f} | "
              f"Time: {epoch_time:.1f}s")

        # Log
        with open(log_file, "a") as f:
            f.write(f"{epoch+1},{avg_train_loss:.6f},{avg_val_loss:.6f},{epoch_time:.1f}\n")

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
            ckpt_path = os.path.join(args.checkpoint_dir, f"epoch_{epoch+1}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "config": vars(args),
            }, ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

    print("Training complete!")


if __name__ == "__main__":
    main()
