#!/usr/bin/env python3
"""Run polyp segmentation inference on a single image or directory of images."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polyp_seg.inference import load_seg_bundle, predict_polyp_mask

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt")
    parser.add_argument("--input", type=Path, required=True, help="Image file or folder")
    parser.add_argument("--threshold", type=float, default=0.5, help="Foreground threshold")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "predict")
    return parser.parse_args(argv)


def _collect_images(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    raise FileNotFoundError(f"Input path does not exist: {target}")


def main(argv: list[str] | None = None) -> int:
    """Predict binary mask and overlay PNGs for one or more images."""
    from PIL import Image

    args = _parse_args(argv)
    bundle = load_seg_bundle(args.checkpoint)
    inputs = _collect_images(args.input)
    if not inputs:
        raise ValueError(f"No images found at {args.input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for img_path in inputs:
        with Image.open(img_path) as handle:
            pred = predict_polyp_mask(bundle, handle, threshold=args.threshold)
        stem = img_path.stem
        mask_out = args.output_dir / f"{stem}_mask.png"
        overlay_out = args.output_dir / f"{stem}_overlay.png"
        pred.mask_pil.save(mask_out)
        pred.overlay_pil.save(overlay_out)
        print(f"{img_path.name}: area={pred.area_percent:.2f}% -> {overlay_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
