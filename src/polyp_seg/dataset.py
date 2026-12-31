"""Prepared PNG dataset manifest validation and RAM-friendly PyTorch Dataset."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from polyp_seg.transforms import (
    augment_pair_numpy,
    image_hwc_to_normalized_tensor,
    mask_hw_to_tensor,
)

MANIFEST_FILENAME = "manifest.json"
MANIFEST_VERSION = 1
VALID_SPLITS = frozenset({"train", "val", "test"})


@dataclass(frozen=True, kw_only=True)
class SampleRecord:
    """One prepared (image, mask) PNG pair relative to data_dir."""

    name: str
    image_rel: str
    mask_rel: str


@dataclass(frozen=True, kw_only=True)
class KvasirManifest:
    """Validated metadata and deterministic train/val/test splits for Kvasir-SEG."""

    version: int
    dataset_name: str
    image_size: int
    seed: int
    train: tuple[SampleRecord, ...]
    val: tuple[SampleRecord, ...]
    test: tuple[SampleRecord, ...]


def write_manifest(data_dir: str | Path, manifest: KvasirManifest) -> Path:
    """Atomically write manifest.json into data_dir."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / MANIFEST_FILENAME
    tmp = root / f".{MANIFEST_FILENAME}.tmp"
    tmp.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def _parse_records(raw_list: Any) -> tuple[SampleRecord, ...]:
    if not isinstance(raw_list, list):
        raise ValueError("Manifest split entry must be a list")
    return tuple(SampleRecord(**item) for item in raw_list)


def load_manifest(data_dir: str | Path) -> KvasirManifest:
    """Load and parse manifest.json from data_dir."""
    manifest_path = Path(data_dir) / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if raw.get("version") != MANIFEST_VERSION:
        raise ValueError(f"Unsupported manifest version: {raw.get('version')}")
    return KvasirManifest(
        version=int(raw["version"]),
        dataset_name=str(raw["dataset_name"]),
        image_size=int(raw["image_size"]),
        seed=int(raw["seed"]),
        train=_parse_records(raw["train"]),
        val=_parse_records(raw["val"]),
        test=_parse_records(raw["test"]),
    )


def validate_manifest_files(data_dir: str | Path) -> KvasirManifest:
    """Verify every referenced image and mask file exists on disk."""
    root = Path(data_dir)
    manifest = load_manifest(root)
    all_records = (*manifest.train, *manifest.val, *manifest.test)
    if not all_records:
        raise ValueError("Manifest contains zero samples across all splits")
    for rec in all_records:
        img_path = root / rec.image_rel
        mask_path = root / rec.mask_rel
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing image file: {img_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing mask file: {mask_path}")
    return manifest


def get_split_records(manifest: KvasirManifest, *, split: str) -> tuple[SampleRecord, ...]:
    """Retrieve SampleRecord tuple for 'train', 'val', or 'test'."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}, got '{split}'")
    if split == "train":
        return manifest.train
    if split == "val":
        return manifest.val
    return manifest.test


class KvasirSegDataset:
    """PyTorch Dataset for Kvasir-SEG PNG pairs with optional RAM preloading and augmentation."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        split: str = "train",
        augment: bool = False,
        preload_ram: bool = True,
        seed: int = 42,
    ) -> None:
        import numpy as np

        self.root = Path(data_dir)
        self.manifest = validate_manifest_files(self.root)
        self.records = get_split_records(self.manifest, split=split)
        self.augment = augment
        self.preload_ram = preload_ram
        self.rng = np.random.default_rng(seed)
        self._cached_arrays: list[tuple[Any, Any]] | None = None
        if preload_ram:
            self._cached_arrays = [self._read_pair(rec) for rec in self.records]

    def _read_pair(self, rec: SampleRecord) -> tuple[Any, Any]:
        import numpy as np
        from PIL import Image

        with Image.open(self.root / rec.image_rel) as img_f:
            img_arr = np.asarray(img_f.convert("RGB"), dtype=np.uint8)
        with Image.open(self.root / rec.mask_rel) as mask_f:
            mask_arr = np.asarray(mask_f.convert("L"), dtype=np.uint8)
        return img_arr, mask_arr

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[Any, Any]:
        if self._cached_arrays is not None:
            img_hwc, mask_hw = self._cached_arrays[idx]
        else:
            img_hwc, mask_hw = self._read_pair(self.records[idx])

        if self.augment:
            img_hwc, mask_hw = augment_pair_numpy(img_hwc, mask_hw, rng=self.rng)

        return image_hwc_to_normalized_tensor(img_hwc), mask_hw_to_tensor(mask_hw)
