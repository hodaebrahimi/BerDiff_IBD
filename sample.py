"""
Inference/sampling script for BerDiff-IBD.

Generates multiple plausible segmentation masks for a given case
using the trained reverse diffusion process.

Usage:
    python sample.py \
        --checkpoint checkpoints/epoch_100.pt \
        --data_dir /path/to/Dataset300_RAOS_IBD_FullSplit \
        --case_id test_1.3.12... \
        --output_dir outputs/
"""

import argparse
import os
import sys
import json

import numpy as np
import nibabel as nib
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "codes"))

from scripts.script_util import create_model_and_diffusion
from data.intestinal_tract_dataset import (
    preprocess_ct, preprocess_variance, parse_nnunet_dataset,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Sample from BerDiff-IBD")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained checkpoint (.pt)")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to nnUNet dataset dir (Dataset300_RAOS_IBD_FullSplit)")
    parser.add_argument("--case_id", type=str, required=True,
                        help="Case ID to sample (e.g. 'test_1.3.12...' or 'IBD_0042')")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for sampled volumes")
    parser.add_argument("--n_samples", type=int, default=16,
                        help="Number of sampled segmentations to generate")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for sampling (slices per batch)")
    parser.add_argument("--min_foreground", type=int, default=0,
                        help="Min foreground voxels to include a slice (0=include all)")
    parser.add_argument("--use_ddim", action="store_true", default=False,
                        help="Use DDIM sampling instead of standard reverse process")
    parser.add_argument("--timestep_respacing", type=str, default="",
                        help="Timestep respacing for faster sampling (e.g., 'ddimuni50')")
    return parser.parse_args()


def load_volume(path):
    """Load NIfTI volume as float32."""
    nii = nib.load(path)
    return np.asarray(nii.dataobj, dtype=np.float32), nii.affine, nii.header


def get_ct_stack(ct_vol, center_d, n_context=3):
    """Extract 2.5D CT stack around center slice."""
    H, W, D = ct_vol.shape
    slices = []
    for offset in range(-n_context, n_context + 1):
        d = center_d + offset
        if 0 <= d < D:
            s = preprocess_ct(ct_vol[:, :, d])
        else:
            s = np.zeros((H, W), dtype=np.float32)
        slices.append(s)
    return np.stack(slices, axis=0)  # (2*n_context+1, H, W)


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    config = ckpt.get("config", {})

    # Reconstruct model
    n_context = config.get("n_context", 3)
    n_ct_channels = 2 * n_context + 1
    img_channels = n_ct_channels + 1  # CT + variance

    # Use respacing if specified
    timestep_respacing = args.timestep_respacing if args.timestep_respacing else ""

    model, diffusion = create_model_and_diffusion(
        image_size=config.get("image_size", 128) or 128,
        img_channels=img_channels,
        num_channels=config.get("num_channels", 128),
        num_res_blocks=config.get("num_res_blocks", 2),
        num_heads=config.get("num_heads", 4),
        num_heads_upsample=-1,
        attention_resolutions=config.get("attention_resolutions", "16,8"),
        dropout=0.0,
        diffusion_steps=config.get("diffusion_steps", 1000),
        noise_schedule=config.get("noise_schedule", "linear"),
        timestep_respacing=timestep_respacing,
        ltype=config.get("ltype", "bce"),
        mean_type=config.get("mean_type", "xstart"),
        rescale_timesteps=True,
        use_checkpoint=False,
        use_scale_shift_norm=True,
        use_spatial_variance=config.get("use_spatial_variance", True),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    print("Model loaded.")

    # Load case data from nnUNet format
    all_cases = parse_nnunet_dataset(args.data_dir)
    case_info = None
    for c in all_cases:
        if c["case_id"] == args.case_id:
            case_info = c
            break
    if case_info is None:
        raise RuntimeError(f"Case '{args.case_id}' not found in {args.data_dir}")

    ct_nii = nib.load(case_info["image_path"])
    ct_vol = np.asarray(ct_nii.dataobj, dtype=np.float32)
    affine = ct_nii.affine
    header = ct_nii.header

    soft_vol = np.asarray(nib.load(case_info["soft_label_path"]).dataobj, dtype=np.float32)
    # Derive mask and variance from soft label
    mask_vol = (soft_vol >= 0.5).astype(np.float32)
    var_vol = soft_vol * (1.0 - soft_vol)  # Bernoulli variance [0, 0.25]

    H, W, D = ct_vol.shape
    print(f"Volume shape: ({H}, {W}, {D})")

    # Determine which slices to sample
    valid_slices = []
    for d in range(D):
        if args.min_foreground > 0:
            fg = (mask_vol[:, :, d] > 0.5).sum()
            if fg < args.min_foreground:
                continue
        valid_slices.append(d)

    print(f"Sampling {args.n_samples} masks for {len(valid_slices)}/{D} slices")

    # Choose sampling function
    if args.use_ddim:
        sample_fn = diffusion.ddim_sample_loop
    else:
        sample_fn = diffusion.p_sample_loop

    # Output: (n_samples, H, W, D)
    all_samples = np.zeros((args.n_samples, H, W, D), dtype=np.float32)

    use_spatial = config.get("use_spatial_variance", True)

    # Sample each valid slice
    for sample_idx in range(args.n_samples):
        print(f"\n--- Sample {sample_idx + 1}/{args.n_samples} ---")

        # Process slices in batches
        for batch_start in tqdm(range(0, len(valid_slices), args.batch_size),
                                desc=f"Sample {sample_idx+1}"):
            batch_slice_ids = valid_slices[batch_start:batch_start + args.batch_size]
            B = len(batch_slice_ids)

            # Prepare batch
            ct_stacks = []
            var_maps = []
            for d in batch_slice_ids:
                ct_stacks.append(get_ct_stack(ct_vol, d, n_context))
                var_maps.append(preprocess_variance(var_vol[:, :, d])[np.newaxis])

            ct_batch = torch.from_numpy(np.stack(ct_stacks)).to(device)   # (B, 7, H, W)
            var_batch = torch.from_numpy(np.stack(var_maps)).to(device)   # (B, 1, H, W)

            # Conditioning: CT + variance
            img = torch.cat([ct_batch, var_batch], dim=1)  # (B, 8, H, W)

            with torch.no_grad():
                sampled = sample_fn(
                    model,
                    shape=(B, 1, H, W),
                    model_kwargs={"img": img},
                    device=device,
                    progress=False,
                    var_map=var_batch if use_spatial else None,
                )  # (B, 1, H, W)

            # Store results
            sampled_np = sampled[:, 0].cpu().numpy()  # (B, H, W)
            for i, d in enumerate(batch_slice_ids):
                all_samples[sample_idx, :, :, d] = sampled_np[i]

    # Save sampled volumes
    os.makedirs(args.output_dir, exist_ok=True)

    for s in range(args.n_samples):
        out_path = os.path.join(args.output_dir, f"sample_{s:03d}.nii.gz")
        # Binarize at 0.5
        binary_vol = (all_samples[s] > 0.5).astype(np.float32)
        nii_out = nib.Nifti1Image(binary_vol, affine, header)
        nib.save(nii_out, out_path)
        print(f"Saved {out_path}")

    # Save soft (probabilistic) samples too
    for s in range(args.n_samples):
        out_path = os.path.join(args.output_dir, f"sample_soft_{s:03d}.nii.gz")
        nii_out = nib.Nifti1Image(all_samples[s], affine, header)
        nib.save(nii_out, out_path)

    # Compute and save variance summary (generative uncertainty)
    sample_variance = np.var(all_samples, axis=0)  # (H, W, D)
    var_path = os.path.join(args.output_dir, "generative_variance.nii.gz")
    nii_var = nib.Nifti1Image(sample_variance, affine, header)
    nib.save(nii_var, var_path)
    print(f"Saved generative variance: {var_path}")

    # Also save mean prediction
    sample_mean = np.mean(all_samples, axis=0)
    mean_path = os.path.join(args.output_dir, "sample_mean.nii.gz")
    nii_mean = nib.Nifti1Image(sample_mean, affine, header)
    nib.save(nii_mean, mean_path)
    print(f"Saved mean prediction: {mean_path}")

    print(f"\nDone! {args.n_samples} samples saved to {args.output_dir}")


if __name__ == "__main__":
    main()
