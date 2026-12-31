#!/usr/bin/env python3
"""Evaluate a trained checkpoint on the held-out test split and save best/worst visual grids."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polyp_seg.config import load_config
from polyp_seg.dataset import KvasirSegDataset
from polyp_seg.inference import load_seg_bundle
from polyp_seg.metrics import SegmentationMetrics, average_metrics, compute_batch_sample_metrics
from polyp_seg.visualize import save_comparison_grid


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt or latest.pt")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "resnet34_unet.toml",
        help="Path to TOML config",
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "eval")
    return parser.parse_args(argv)


def _score_samples(
    bundle: Any,
    dataset: KvasirSegDataset,
    *,
    threshold: float,
) -> list[tuple[int, SegmentationMetrics, Any, Any, Any]]:
    import numpy as np
    from PIL import Image
    import torch

    scored: list[tuple[int, SegmentationMetrics, Any, Any, Any]] = []
    with torch.no_grad():
        for idx in range(len(dataset)):
            rec = dataset.records[idx]
            with Image.open(dataset.root / rec.image_rel) as img_f:
                img_hwc = np.asarray(img_f.convert("RGB"), dtype=np.uint8)
            img_t, mask_t = dataset[idx]
            logits = bundle.model(img_t.unsqueeze(0).to(device=bundle.device))
            m = compute_batch_sample_metrics(
                logits,
                mask_t.unsqueeze(0).to(device=bundle.device),
                threshold=threshold,
            )[0]
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            pred_bool = prob >= threshold
            gt_bool = mask_t[0].numpy() >= 0.5
            scored.append((idx, m, img_hwc, gt_bool, pred_bool))
    return scored


def main(argv: list[str] | None = None) -> int:
    """Compute held-out test metrics and save best/worst qualitative inspection sheets."""
    args = _parse_args(argv)
    cfg = load_config(args.config)
    threshold = args.threshold if args.threshold is not None else cfg.train.threshold

    bundle = load_seg_bundle(args.checkpoint, config_path=args.config)
    dataset = KvasirSegDataset(cfg.data.data_dir, split=args.split, augment=False, preload_ram=False)
    scored = _score_samples(bundle, dataset, threshold=threshold)

    summary = average_metrics([item[1] for item in scored])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "split": args.split,
        "count": len(scored),
        "threshold": threshold,
        **asdict(summary),
    }
    (args.output_dir / f"{args.split}_metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    ordered = sorted(scored, key=lambda item: item[1].dice)
    worst_rows = [(item[2], item[3], item[4]) for item in ordered[:4]]
    best_rows = [(item[2], item[3], item[4]) for item in ordered[-4:][::-1]]
    save_comparison_grid(worst_rows, args.output_dir / f"{args.split}_worst_cases.png")
    save_comparison_grid(best_rows, args.output_dir / f"{args.split}_best_cases.png")

    print(
        f"[{args.split} | n={len(scored)}] Dice={summary.dice:.4f} IoU={summary.iou:.4f} "
        f"Precision={summary.precision:.4f} Recall={summary.recall:.4f}"
    )
    print(f"Saved report and best/worst comparison sheets to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
