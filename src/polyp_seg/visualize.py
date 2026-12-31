"""Mask overlay rendering and visual comparison grid generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

PRED_COLOR = (235, 64, 52)
GT_COLOR = (46, 204, 113)


def _erode_binary_2d(mask_bool: Any) -> Any:
    import numpy as np

    padded = np.pad(mask_bool, 1, mode="constant", constant_values=False)
    return (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )


def render_mask_overlay(
    image_hwc: Any,
    mask_bool: Any,
    *,
    color: tuple[int, int, int] = PRED_COLOR,
    alpha: float = 0.40,
) -> Any:
    """Blend translucent foreground mask and crisp 2px outline onto uint8 RGB image."""
    import numpy as np
    from PIL import Image

    out = image_hwc.astype(np.float32).copy()
    tint = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    if bool(mask_bool.any()):
        out[mask_bool] = (1.0 - alpha) * out[mask_bool] + alpha * tint
        inner = _erode_binary_2d(_erode_binary_2d(mask_bool))
        border = mask_bool & (~inner)
        out[border] = tint
    return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")


def mask_bool_to_pil(mask_bool: Any) -> Any:
    """Convert boolean (H, W) array to grayscale {0, 255} PIL Image."""
    import numpy as np
    from PIL import Image

    arr = np.where(mask_bool, 255, 0).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def save_comparison_grid(
    rows_data: list[tuple[Any, Any, Any]],
    output_path: str | Path,
) -> Path:
    """Save vertical stack of [Original | Ground Truth (Green) | Prediction (Red)] rows."""
    from PIL import Image

    if not rows_data:
        raise ValueError("rows_data must be non-empty")
    h, w, _ = rows_data[0][0].shape
    cols = 3
    canvas = Image.new("RGB", (w * cols, h * len(rows_data)))

    for row_idx, (img_hwc, gt_bool, pred_bool) in enumerate(rows_data):
        orig_pil = Image.fromarray(img_hwc, mode="RGB")
        gt_pil = render_mask_overlay(img_hwc, gt_bool, color=GT_COLOR, alpha=0.40)
        pred_pil = render_mask_overlay(img_hwc, pred_bool, color=PRED_COLOR, alpha=0.40)
        y = row_idx * h
        canvas.paste(orig_pil, (0, y))
        canvas.paste(gt_pil, (w, y))
        canvas.paste(pred_pil, (w * 2, y))

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    return dest
