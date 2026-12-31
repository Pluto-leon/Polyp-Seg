#!/usr/bin/env python3
"""Download kowndinya23/Kvasir-SEG, resize/binarize masks, and export train/val/test PNG pairs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polyp_seg.config import ProjectConfig, load_config
from polyp_seg.dataset import (
    KvasirManifest,
    MANIFEST_FILENAME,
    MANIFEST_VERSION,
    SampleRecord,
    write_manifest,
)
from polyp_seg.transforms import compute_train_val_indices, resize_pair_to_arrays


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "resnet34_unet.toml",
        help="Path to TOML configuration file",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on train+val source rows for smoke tests",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing prepared dataset directory",
    )
    return parser.parse_args(argv)


def _extract_pair(row: dict[str, Any]) -> tuple[str, Any, Any]:
    pil_img = row.get("image")
    pil_mask = row.get("annotation") if row.get("annotation") is not None else row.get("mask")
    if pil_img is None or pil_mask is None:
        raise ValueError(f"Row missing expected 'image' or 'annotation'/'mask' columns: {list(row.keys())}")
    raw_name = str(row.get("name") or "").strip()
    return raw_name, pil_img, pil_mask


def _export_split(
    dataset_split: Any,
    indices: list[int],
    *,
    split_name: str,
    cfg: ProjectConfig,
) -> tuple[SampleRecord, ...]:
    from PIL import Image
    from tqdm import tqdm

    data_dir = Path(cfg.data.data_dir)
    img_dir = data_dir / split_name / "images"
    mask_dir = data_dir / split_name / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    records: list[SampleRecord] = []
    for pos, src_idx in enumerate(tqdm(indices, desc=f"Exporting {split_name}")):
        row = dataset_split[int(src_idx)]
        raw_name, pil_img, pil_mask = _extract_pair(row)
        safe_stem = Path(raw_name).stem if raw_name else f"{split_name}_{pos:04d}"
        img_arr, mask_u8 = resize_pair_to_arrays(
            pil_img,
            pil_mask,
            image_size=cfg.data.image_size,
        )
        img_rel = f"{split_name}/images/{safe_stem}.png"
        mask_rel = f"{split_name}/masks/{safe_stem}.png"
        Image.fromarray(img_arr, mode="RGB").save(data_dir / img_rel)
        Image.fromarray(mask_u8, mode="L").save(data_dir / mask_rel)
        records.append(SampleRecord(name=safe_stem, image_rel=img_rel, mask_rel=mask_rel))
    return tuple(records)


def main(argv: list[str] | None = None) -> int:
    """Prepare train/val/test PNG pairs and manifest.json from Hugging Face."""
    args = _parse_args(argv)
    cfg = load_config(args.config)
    data_dir = Path(cfg.data.data_dir)
    manifest_path = data_dir / MANIFEST_FILENAME
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Prepared dataset already exists at {manifest_path}. Pass --overwrite to rebuild."
        )

    from datasets import load_dataset

    t_start = time.monotonic()
    hf_ds = load_dataset(cfg.data.dataset_name)
    raw_train = hf_ds["train"]
    raw_test = hf_ds["validation"] if "validation" in hf_ds else hf_ds["test"]

    total_train_pool = len(raw_train)
    if args.max_samples is not None:
        total_train_pool = min(total_train_pool, args.max_samples)
    effective_val_size = min(cfg.data.val_size, max(1, total_train_pool // 5))
    train_indices, val_indices = compute_train_val_indices(
        total_train_pool,
        val_size=effective_val_size,
        seed=cfg.data.seed,
    )

    test_count = len(raw_test)
    if args.max_samples is not None:
        test_count = min(test_count, max(4, args.max_samples // 4))
    test_indices = list(range(test_count))

    train_records = _export_split(raw_train, train_indices, split_name="train", cfg=cfg)
    val_records = _export_split(raw_train, val_indices, split_name="val", cfg=cfg)
    test_records = _export_split(raw_test, test_indices, split_name="test", cfg=cfg)

    manifest = KvasirManifest(
        version=MANIFEST_VERSION,
        dataset_name=cfg.data.dataset_name,
        image_size=cfg.data.image_size,
        seed=cfg.data.seed,
        train=train_records,
        val=val_records,
        test=test_records,
    )
    write_manifest(data_dir, manifest)

    elapsed = time.monotonic() - t_start
    print(
        f"Prepared Kvasir-SEG in {elapsed:.1f}s -> "
        f"train={len(train_records)}, val={len(val_records)}, test={len(test_records)} at {data_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
