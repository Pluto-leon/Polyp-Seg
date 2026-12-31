"""Shared checkpoint loading and polyp mask prediction for CLI and Gradio UI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from polyp_seg.config import ModelConfig, load_config
from polyp_seg.model import ResNet34UNet
from polyp_seg.transforms import image_hwc_to_normalized_tensor
from polyp_seg.visualize import PRED_COLOR, mask_bool_to_pil, render_mask_overlay


@dataclass
class SegInferenceBundle:
    """Loaded segmentation model and runtime device configuration."""

    model: ResNet34UNet
    model_config: ModelConfig
    device: Any


@dataclass(frozen=True, kw_only=True)
class SegPrediction:
    """Predicted binary mask, translucent overlay image, and polyp area percentage."""

    mask_bool: Any
    mask_pil: Any
    overlay_pil: Any
    area_percent: float


def _resolve_device(device_str: str | None) -> Any:
    import torch

    if device_str:
        return torch.device(device_str)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_seg_bundle(
    checkpoint_path: str | Path,
    *,
    config_path: str | Path | None = None,
    device: str | None = None,
) -> SegInferenceBundle:
    """Load trained ResNet34UNet checkpoint cleanly for inference."""
    import torch

    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    if config_path is not None:
        model_cfg = load_config(config_path).model
    elif "config" in ckpt:
        raw_model = ckpt["config"]["model"]
        model_cfg = ModelConfig(
            image_size=int(raw_model["image_size"]),
            pretrained=False,
            dropout=float(raw_model["dropout"]),
        )
    else:
        raise ValueError(f"Checkpoint '{ckpt_file}' has no embedded config; please pass --config.")

    # Never download ImageNet weights at inference time when loading a trained state_dict.
    infer_cfg = ModelConfig(
        image_size=model_cfg.image_size,
        pretrained=False,
        dropout=model_cfg.dropout,
    )
    target_device = _resolve_device(device)
    model = ResNet34UNet(infer_cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device=target_device)
    model.eval()
    return SegInferenceBundle(model=model, model_config=infer_cfg, device=target_device)


def predict_polyp_mask(
    bundle: SegInferenceBundle,
    image_pil: Any,
    *,
    threshold: float = 0.5,
) -> SegPrediction:
    """Predict polyp segmentation mask at original aspect ratio using model resolution."""
    import numpy as np
    from PIL import Image
    import torch

    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must be in (0.0, 1.0), got {threshold}")

    rgb_orig = image_pil.convert("RGB")
    orig_w, orig_h = rgb_orig.size
    sz = bundle.model_config.image_size
    resized_pil = rgb_orig.resize((sz, sz), resample=Image.Resampling.BILINEAR)
    img_hwc_in = np.asarray(resized_pil, dtype=np.uint8)
    tensor_in = image_hwc_to_normalized_tensor(img_hwc_in).unsqueeze(0).to(device=bundle.device)

    with torch.no_grad():
        logits = bundle.model(tensor_in)
        prob_small = torch.sigmoid(logits)[0, 0].cpu().numpy()

    prob_img = Image.fromarray(prob_small.astype(np.float32), mode="F").resize(
        (orig_w, orig_h),
        resample=Image.Resampling.BILINEAR,
    )
    mask_bool = np.asarray(prob_img, dtype=np.float32) >= threshold
    orig_hwc = np.asarray(rgb_orig, dtype=np.uint8)
    overlay_pil = render_mask_overlay(orig_hwc, mask_bool, color=PRED_COLOR, alpha=0.40)
    mask_pil = mask_bool_to_pil(mask_bool)
    area_percent = float(mask_bool.mean() * 100.0)
    return SegPrediction(
        mask_bool=mask_bool,
        mask_pil=mask_pil,
        overlay_pil=overlay_pil,
        area_percent=area_percent,
    )
