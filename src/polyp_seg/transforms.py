"""Image/mask preprocessing, deterministic splitting, and synchronized augmentations."""

from __future__ import annotations

import random
from typing import Any

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MASK_THRESHOLD_U8 = 128


def compute_train_val_indices(
    total_count: int,
    *,
    val_size: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Deterministically split [0..total_count-1] into disjoint train and val index lists."""
    if total_count <= 1:
        raise ValueError(f"total_count must be > 1, got {total_count}")
    if val_size <= 0 or val_size >= total_count:
        raise ValueError(f"val_size must be in [1, {total_count - 1}], got {val_size}")
    indices = list(range(total_count))
    random.Random(seed).shuffle(indices)
    val_indices = sorted(indices[:val_size])
    train_indices = sorted(indices[val_size:])
    return train_indices, val_indices


def binarize_mask_bytes_python(
    gray_bytes: bytes,
    *,
    threshold: int = MASK_THRESHOLD_U8,
) -> bytes:
    """Clean JPEG compression artifacts in grayscale mask bytes into crisp {0, 255} bytes."""
    return bytes(255 if value >= threshold else 0 for value in gray_bytes)


def mask_foreground_ratio_python(binary_bytes: bytes) -> float:
    """Compute fraction of foreground pixels (>0) in a mask buffer."""
    if not binary_bytes:
        raise ValueError("binary_bytes must be non-empty")
    fg_count = sum(1 for v in binary_bytes if v > 0)
    return float(fg_count) / float(len(binary_bytes))


def resize_pair_to_arrays(
    pil_image: Any,
    pil_mask: Any,
    *,
    image_size: int,
) -> tuple[Any, Any]:
    """Resize RGB image and grayscale mask, returning uint8 HWC image and {0, 255} HW mask."""
    import numpy as np
    from PIL import Image

    rgb = pil_image.convert("RGB").resize(
        (image_size, image_size),
        resample=Image.Resampling.BILINEAR,
    )
    gray_mask = pil_mask.convert("L").resize(
        (image_size, image_size),
        resample=Image.Resampling.BILINEAR,
    )
    img_arr = np.asarray(rgb, dtype=np.uint8)
    mask_u8 = np.where(np.asarray(gray_mask, dtype=np.uint8) >= MASK_THRESHOLD_U8, 255, 0).astype(
        np.uint8
    )
    return img_arr, mask_u8


def augment_pair_numpy(
    img_hwc: Any,
    mask_hw: Any,
    *,
    rng: Any,
) -> tuple[Any, Any]:
    """Apply synchronized spatial flips/rot90 and image-only brightness/contrast jitter."""
    import numpy as np

    img = img_hwc.copy()
    mask = mask_hw.copy()

    if rng.random() < 0.5:
        img = np.fliplr(img)
        mask = np.fliplr(mask)
    if rng.random() < 0.5:
        img = np.flipud(img)
        mask = np.flipud(mask)
    k_rot = int(rng.integers(0, 4))
    if k_rot > 0:
        img = np.rot90(img, k=k_rot)
        mask = np.rot90(mask, k=k_rot)

    alpha = float(rng.uniform(0.90, 1.10))
    beta = float(rng.uniform(-12.0, 12.0))
    jittered = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(jittered), np.ascontiguousarray(mask)


def image_hwc_to_normalized_tensor(img_hwc: Any) -> Any:
    """Convert uint8 (H, W, 3) array to ImageNet-normalized float32 (3, H, W) tensor."""
    import numpy as np
    import torch

    arr = img_hwc.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    normed = (arr - mean) / std
    return torch.from_numpy(np.transpose(normed, (2, 0, 1)).copy())


def mask_hw_to_tensor(mask_hw: Any) -> Any:
    """Convert {0, 255} uint8 (H, W) array to float32 {0.0, 1.0} (1, H, W) tensor."""
    import numpy as np
    import torch

    binary = (mask_hw > 0).astype(np.float32)
    return torch.from_numpy(binary[None, :, :].copy())
