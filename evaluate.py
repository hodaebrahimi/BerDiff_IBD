"""
Evaluation script for BerDiff-IBD.

Computes:
1. Generalized Energy Distance (GED) between generated samples and ground truth
2. Hungarian-matched IoU (HM-IoU) 
3. Sample diversity: mean pairwise Dice distance among samples

Usage (nnUNet format — recommended):
    python evaluate.py \
        --samples_dir outputs/test_case_id/ \
        --data_dir /path/to/Dataset300_RAOS_IBD_FullSplit \
        --case_id test_1.3.12...

Usage (direct GT path):
    python evaluate.py \
        --samples_dir outputs/case_id/ \
        --gt_mask /path/to/gt.nii.gz
"""

import argparse
import os
import sys
import glob
import json

import numpy as np
import nibabel as nib
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "codes"))


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate BerDiff-IBD samples")
    parser.add_argument("--samples_dir", type=str, required=True,
                        help="Directory containing sample_000.nii.gz ... sample_015.nii.gz")
    parser.add_argument("--gt_mask", type=str, default=None,
                        help="Direct path to ground truth mask NIfTI")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Path to nnUNet dataset dir (for auto-resolving GT)")
    parser.add_argument("--case_id", type=str, default=None,
                        help="Case ID for looking up GT in nnUNet labelsTr/")
    parser.add_argument("--gt_masks", type=str, nargs="*", default=None,
                        help="Additional GT masks for multi-annotator GED")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Binarization threshold for samples")
    parser.add_argument("--use_soft_samples", action="store_true", default=False,
                        help="Use soft (probabilistic) samples instead of binary")
    return parser.parse_args()


def load_volume(path):
    """Load NIfTI volume as float32 numpy array."""
    return np.asarray(nib.load(path).dataobj, dtype=np.float32)


def dice_coefficient(a, b):
    """Compute Dice coefficient between two binary masks."""
    a = a.astype(bool).flatten()
    b = b.astype(bool).flatten()
    if a.sum() + b.sum() == 0:
        return 1.0  # both empty = perfect agreement
    intersection = np.logical_and(a, b).sum()
    return 2.0 * intersection / (a.sum() + b.sum())


def dice_distance(a, b):
    """1 - Dice coefficient."""
    return 1.0 - dice_coefficient(a, b)


def iou_coefficient(a, b):
    """Compute IoU between two binary masks."""
    a = a.astype(bool).flatten()
    b = b.astype(bool).flatten()
    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return intersection / union


def iou_distance(a, b):
    """1 - IoU coefficient."""
    return 1.0 - iou_coefficient(a, b)


def compute_ged(samples, gt_masks, distance_fn=dice_distance):
    """
    Compute Generalized Energy Distance.
    
    GED = 2 * E[d(sample, gt)] - E[d(sample, sample)] - E[d(gt, gt)]
    
    :param samples: list of binary volumes (n_samples)
    :param gt_masks: list of binary volumes (n_gt)
    :param distance_fn: pairwise distance function
    :return: GED value
    """
    n_s = len(samples)
    n_g = len(gt_masks)

    # E[d(sample, gt)]
    d_sg = 0.0
    for s in samples:
        for g in gt_masks:
            d_sg += distance_fn(s, g)
    d_sg /= (n_s * n_g)

    # E[d(sample, sample)]
    d_ss = 0.0
    for i in range(n_s):
        for j in range(n_s):
            d_ss += distance_fn(samples[i], samples[j])
    d_ss /= (n_s * n_s)

    # E[d(gt, gt)]
    d_gg = 0.0
    if n_g > 1:
        for i in range(n_g):
            for j in range(n_g):
                d_gg += distance_fn(gt_masks[i], gt_masks[j])
        d_gg /= (n_g * n_g)

    ged = 2.0 * d_sg - d_ss - d_gg
    return ged


def compute_hungarian_iou(samples, gt_masks):
    """
    Hungarian-matched IoU.
    
    Build a cost matrix of IoU distances between each sample and each GT mask,
    find optimal assignment, and return mean IoU of matched pairs.
    
    If there are more samples than GT masks, we replicate GT masks to match.
    """
    n_s = len(samples)
    n_g = len(gt_masks)

    # Replicate GT masks if needed to match n_samples
    if n_g < n_s:
        reps = (n_s + n_g - 1) // n_g
        gt_expanded = (gt_masks * reps)[:n_s]
    else:
        gt_expanded = gt_masks[:n_s]

    n = len(gt_expanded)

    # Build cost matrix (IoU distance)
    cost_matrix = np.zeros((n_s, n))
    for i in range(n_s):
        for j in range(n):
            cost_matrix[i, j] = iou_distance(samples[i], gt_expanded[j])

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matched_ious = 1.0 - cost_matrix[row_ind, col_ind]
    return matched_ious.mean()


def compute_sample_diversity(samples, distance_fn=dice_distance):
    """
    Mean pairwise Dice distance among the samples.
    Higher = more diverse = model captures more uncertainty.
    """
    n = len(samples)
    if n <= 1:
        return 0.0

    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += distance_fn(samples[i], samples[j])
            count += 1
    return total / count


def main():
    args = parse_args()

    # Load samples
    prefix = "sample_soft_" if args.use_soft_samples else "sample_"
    sample_files = sorted(glob.glob(os.path.join(args.samples_dir, f"{prefix}*.nii.gz")))
    if not sample_files:
        raise FileNotFoundError(f"No sample files found in {args.samples_dir} with prefix '{prefix}'")

    print(f"Found {len(sample_files)} samples")

    samples = []
    for sf in sample_files:
        vol = load_volume(sf)
        if not args.use_soft_samples:
            vol = (vol > args.threshold).astype(np.float32)
        else:
            vol = (vol > args.threshold).astype(np.float32)
        samples.append(vol)

    # Load GT masks
    gt_masks = []

    # Resolve GT mask path
    gt_path = args.gt_mask
    if gt_path is None and args.data_dir and args.case_id:
        # Look up from nnUNet labelsTr/
        gt_path = os.path.join(args.data_dir, "labelsTr", f"{args.case_id}.nii.gz")
        if not os.path.exists(gt_path):
            print(f"[WARNING] No hard label found at {gt_path}")
            # Fall back to soft label thresholded
            soft_path = os.path.join(args.data_dir, "labelsTr_soft", f"{args.case_id}.nii.gz")
            gt_path = soft_path
            print(f"  Using thresholded soft label instead: {soft_path}")
    if gt_path is None:
        raise ValueError("Provide --gt_mask or --data_dir + --case_id")

    gt_main = load_volume(gt_path)
    gt_main = (gt_main > 0.5).astype(np.float32)
    gt_masks.append(gt_main)

    if args.gt_masks:
        for gp in args.gt_masks:
            g = load_volume(gp)
            g = (g > 0.5).astype(np.float32)
            gt_masks.append(g)

    print(f"GT masks: {len(gt_masks)}")
    print(f"Sample volume shape: {samples[0].shape}")
    print(f"GT volume shape: {gt_masks[0].shape}")

    # Validate shapes
    for s in samples:
        assert s.shape == gt_masks[0].shape, \
            f"Shape mismatch: sample {s.shape} vs GT {gt_masks[0].shape}"

    # Compute metrics
    print("\n--- Computing metrics ---")

    # 1. GED
    ged = compute_ged(samples, gt_masks, distance_fn=dice_distance)
    print(f"Generalized Energy Distance (GED): {ged:.6f}")

    # 2. Hungarian-matched IoU
    hm_iou = compute_hungarian_iou(samples, gt_masks)
    print(f"Hungarian-matched IoU (HM-IoU):    {hm_iou:.6f}")

    # 3. Sample diversity
    diversity = compute_sample_diversity(samples, distance_fn=dice_distance)
    print(f"Sample Diversity (mean pairwise Dice dist): {diversity:.6f}")

    # Additional: per-sample Dice with consensus GT
    per_sample_dice = [dice_coefficient(s, gt_masks[0]) for s in samples]
    print(f"\nPer-sample Dice (vs primary GT):")
    print(f"  Mean:   {np.mean(per_sample_dice):.6f}")
    print(f"  Std:    {np.std(per_sample_dice):.6f}")
    print(f"  Min:    {np.min(per_sample_dice):.6f}")
    print(f"  Max:    {np.max(per_sample_dice):.6f}")

    # Save results
    results = {
        "ged": float(ged),
        "hm_iou": float(hm_iou),
        "sample_diversity": float(diversity),
        "per_sample_dice_mean": float(np.mean(per_sample_dice)),
        "per_sample_dice_std": float(np.std(per_sample_dice)),
        "n_samples": len(samples),
        "n_gt_masks": len(gt_masks),
    }

    results_path = os.path.join(args.samples_dir, "evaluation_results.json")
    import json
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
