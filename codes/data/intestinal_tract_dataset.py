"""
IntestinalTractDataset: 2.5D slice-based dataset for CT intestinal tract segmentation.

Reads directly from nnUNet Dataset300_RAOS_IBD_FullSplit format:
  imagesTr/IBD_XXXX_0000.nii.gz   (CT volumes)
  labelsTr_soft/IBD_XXXX.nii.gz   (soft probability maps from ensemble)

Derives from the soft label:
  mask     = (soft >= 0.5)            -> binary segmentation target
  variance = soft * (1 - soft)        -> Bernoulli variance map

Input channels per sample:
  - CT stack:      2*n_context + 1 channels  (default 7)
  - Variance map:  1 channel                  (center slice)
  Total conditioning = CT stack + variance = 8 channels passed as img
  The noisy mask (1 ch) is the diffusion variable x.
"""

import os
import json
import hashlib
import pickle
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset


def preprocess_ct(ct_slice):
    """Clip to [-150, 250] HU, normalize to [-1, 1] via (ct - 50) / 200."""
    ct_slice = np.clip(ct_slice, -150.0, 250.0)
    ct_slice = (ct_slice - 50.0) / 200.0
    return ct_slice


def preprocess_variance(var_slice):
    """Normalize from [0, 0.25] to [0, 1] by dividing by 0.25."""
    return np.clip(var_slice, 0.0, 0.25) / 0.25


# ---------------------------------------------------------------------------
# Helper: parse nnUNet dataset.json to get case ID lists
# ---------------------------------------------------------------------------

def parse_nnunet_dataset(nnunet_dir):
    """
    Parse the nnUNet dataset directory and return case info.

    Returns:
        cases: list of dicts with keys:
            'case_id': str (e.g. 'IBD_0000')
            'image_path': str (absolute path to CT)
            'soft_label_path': str (absolute path to soft label)
            'hard_label_path': str or None (absolute path to GT if available)
    """
    json_path = os.path.join(nnunet_dir, "dataset.json")
    with open(json_path, "r") as f:
        meta = json.load(f)

    images_dir = os.path.join(nnunet_dir, "imagesTr")
    soft_dir = os.path.join(nnunet_dir, "labelsTr_soft")
    hard_dir = os.path.join(nnunet_dir, "labelsTr")

    cases = []
    for case_id, info in sorted(meta["dataset"].items()):
        # CT image path
        img_rel = info["images"][0]  # e.g. "imagesTr/IBD_0000_0000.nii.gz"
        img_path = os.path.join(nnunet_dir, img_rel)

        # Soft label
        soft_rel = info.get("soft_label", f"labelsTr_soft/{case_id}.nii.gz")
        soft_path = os.path.join(nnunet_dir, soft_rel)

        # Hard label (ground truth, may not exist)
        hard_path = os.path.join(hard_dir, f"{case_id}.nii.gz")
        if not os.path.exists(hard_path):
            hard_path = None

        if os.path.exists(img_path) and os.path.exists(soft_path):
            cases.append({
                "case_id": case_id,
                "image_path": img_path,
                "soft_label_path": soft_path,
                "hard_label_path": hard_path,
            })

    return cases


def get_train_test_cases(nnunet_dir):
    """
    Split cases into train and test sets based on naming convention.

    - IBD_XXXX cases without hard labels -> train (pseudo-labeled)
    - test_* cases with hard labels -> test (expert-annotated)
    - IBD_XXXX cases WITH hard labels -> train (but also have GT for validation)

    Returns:
        train_cases: list of case dicts (all IBD_* cases)
        test_cases: list of case dicts (all test_* cases)
    """
    all_cases = parse_nnunet_dataset(nnunet_dir)
    train_cases = [c for c in all_cases if c["case_id"].startswith("IBD_")]
    test_cases = [c for c in all_cases if c["case_id"].startswith("test_")]
    return train_cases, test_cases


def train_val_split(cases, val_ratio=0.1, seed=42):
    """Split case list into train and val sets (case-level)."""
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(cases))
    n_val = max(1, int(len(cases) * val_ratio))
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]
    train_cases = [cases[i] for i in sorted(train_indices)]
    val_cases = [cases[i] for i in sorted(val_indices)]
    return train_cases, val_cases


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class IntestinalTractDataset(Dataset):
    """
    2.5D slice-based dataset for intestinal tract binary segmentation.

    Reads CT volumes and soft pseudo-labels from the nnUNet directory,
    derives binary masks and Bernoulli variance maps on-the-fly.

    For each center slice i, stacks n_context neighboring CT slices on each side
    giving (2*n_context + 1) CT channels. Mask and variance are center-slice only.

    Only includes slices where the center soft-label has >= min_foreground
    foreground voxels (thresholded at 0.5).

    Args:
        cases: list of case dicts from parse_nnunet_dataset()
        n_context: number of neighboring slices on each side (default 3 -> 7 CT)
        min_foreground: minimum foreground voxels in center mask to include
        image_size: spatial size to center-crop/pad to (None = native)
        cache_dir: directory to cache slice indices (speeds up re-init)
    """

    def __init__(self, cases, n_context=3, min_foreground=50, image_size=None,
                 cache_dir=None):
        super().__init__()
        self.n_context = n_context
        self.min_foreground = min_foreground
        self.image_size = image_size
        self.cases = cases  # list of case dicts

        # Build slice index: list of (case_idx, slice_idx_in_depth)
        self.slices = []
        self._build_index(cache_dir)

    def _build_index(self, cache_dir=None):
        """Scan all soft labels to find valid slices (with foreground)."""
        # Try to load from cache
        if cache_dir is not None:
            cache_key = hashlib.md5(
                json.dumps([c["case_id"] for c in self.cases], sort_keys=True).encode()
                + f"_mf{self.min_foreground}".encode()
            ).hexdigest()[:12]
            cache_path = os.path.join(cache_dir, f"slice_index_{cache_key}.pkl")
            if os.path.exists(cache_path):
                with open(cache_path, "rb") as f:
                    self.slices = pickle.load(f)
                print(f"IntestinalTractDataset: loaded cached index "
                      f"({len(self.cases)} cases, {len(self.slices)} slices)")
                return

        print(f"IntestinalTractDataset: scanning {len(self.cases)} cases for valid slices...")
        for case_idx, case in enumerate(self.cases):
            soft_path = case["soft_label_path"]
            soft_nii = nib.load(soft_path)
            soft_data = np.asarray(soft_nii.dataobj, dtype=np.float32)
            depth = soft_data.shape[2]  # (H, W, D)

            for d in range(depth):
                fg_count = (soft_data[:, :, d] >= 0.5).sum()
                if fg_count >= self.min_foreground:
                    self.slices.append((case_idx, d))

            if (case_idx + 1) % 100 == 0:
                print(f"  Scanned {case_idx + 1}/{len(self.cases)} cases, "
                      f"{len(self.slices)} valid slices so far")

        print(f"IntestinalTractDataset: {len(self.cases)} cases, {len(self.slices)} valid slices")

        # Save cache
        if cache_dir is not None:
            os.makedirs(cache_dir, exist_ok=True)
            with open(cache_path, "wb") as f:
                pickle.dump(self.slices, f)
            print(f"  Saved slice index cache to {cache_path}")

    def __len__(self):
        return len(self.slices)

    def _load_volume(self, path):
        """Load a NIfTI volume as float32 numpy array (H, W, D)."""
        return np.asarray(nib.load(path).dataobj, dtype=np.float32)

    def _get_ct_stack(self, ct_vol, center_d):
        """Extract 2.5D CT stack around center slice with zero-padding at boundaries."""
        H, W, D = ct_vol.shape
        n = self.n_context
        slices = []
        for offset in range(-n, n + 1):
            d = center_d + offset
            if 0 <= d < D:
                s = preprocess_ct(ct_vol[:, :, d])
            else:
                s = np.zeros((H, W), dtype=np.float32)
            slices.append(s)
        return np.stack(slices, axis=0)  # (2*n+1, H, W)

    def _maybe_resize(self, arr):
        """Center-crop or pad to image_size if specified. arr shape: (C, H, W)."""
        if self.image_size is None:
            return arr
        target = self.image_size
        C, H, W = arr.shape
        # Center-crop
        if H > target:
            start_h = (H - target) // 2
            arr = arr[:, start_h:start_h + target, :]
        if W > target:
            start_w = (W - target) // 2
            arr = arr[:, :, start_w:start_w + target]
        # Pad if smaller
        C, H, W = arr.shape
        if H < target or W < target:
            pad_h = max(0, target - H)
            pad_w = max(0, target - W)
            arr = np.pad(arr, ((0, 0), (pad_h // 2, pad_h - pad_h // 2),
                                (pad_w // 2, pad_w - pad_w // 2)), mode='constant')
        return arr

    def __getitem__(self, idx):
        case_idx, slice_d = self.slices[idx]
        case = self.cases[case_idx]

        ct_vol = self._load_volume(case["image_path"])
        soft_vol = self._load_volume(case["soft_label_path"])

        # Derive mask and variance from soft label
        # mask = binarize at 0.5
        # variance = Bernoulli variance p*(1-p)
        soft_slice = soft_vol[:, :, slice_d]
        center_mask = (soft_slice >= 0.5).astype(np.float32)[np.newaxis]  # (1, H, W)
        raw_var = soft_slice * (1.0 - soft_slice)  # [0, 0.25]
        center_var = preprocess_variance(raw_var)[np.newaxis]  # (1, H, W) -> [0, 1]

        # CT stack: (2*n_context+1, H, W)
        ct_stack = self._get_ct_stack(ct_vol, slice_d)

        # Optional resize
        ct_stack = self._maybe_resize(ct_stack)
        center_mask = self._maybe_resize(center_mask)
        center_var = self._maybe_resize(center_var)

        return (
            torch.from_numpy(ct_stack),       # (7, H, W) float32 - CT context
            torch.from_numpy(center_mask),     # (1, H, W) float32 - binary mask (x_start)
            torch.from_numpy(center_var),      # (1, H, W) float32 - variance map [0,1]
        )
