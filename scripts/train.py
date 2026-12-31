#!/usr/bin/env python3
"""Train ResNet34-UNet on Kvasir-SEG with BCE+Dice loss and validation previews."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polyp_seg.config import ProjectConfig, config_to_dict, load_config
from polyp_seg.dataset import KvasirSegDataset
from polyp_seg.metrics import (
    SegmentationMetrics,
    average_metrics,
    compute_batch_sample_metrics,
    compute_bce_dice_loss,
)
from polyp_seg.model import ResNet34UNet, count_trainable_parameters, resolve_torch_dtype
from polyp_seg.visualize import save_comparison_grid

PREVIEW_COUNT = 4


@dataclass
class TrainRuntime:
    """Active training runtime objects bundled cleanly."""

    cfg: ProjectConfig
    device: Any
    model: ResNet34UNet
    optimizer: Any
    scheduler: Any
    scaler: Any


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "resnet34_unet.toml",
        help="Path to TOML training config",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to .pt checkpoint or 'auto' to resume from output_dir/latest.pt",
    )
    return parser.parse_args(argv)


def _set_seed(seed: int) -> None:
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _make_autocast(runtime: TrainRuntime) -> Any:
    import torch

    if runtime.device.type != "cuda" or runtime.cfg.train.mixed_precision == "no":
        return nullcontext()
    return torch.amp.autocast("cuda", dtype=resolve_torch_dtype(runtime.cfg.train.mixed_precision))


def _train_one_epoch(runtime: TrainRuntime, train_loader: Any) -> float:
    import torch

    runtime.model.train()
    total_loss = 0.0
    steps = 0
    for images, masks in train_loader:
        images_dev = images.to(device=runtime.device, non_blocking=True)
        masks_dev = masks.to(device=runtime.device, non_blocking=True)
        runtime.optimizer.zero_grad(set_to_none=True)

        with _make_autocast(runtime):
            logits = runtime.model(images_dev)
            loss = compute_bce_dice_loss(
                logits,
                masks_dev,
                bce_weight=runtime.cfg.train.bce_weight,
                dice_weight=runtime.cfg.train.dice_weight,
            )

        runtime.scaler.scale(loss).backward()
        runtime.scaler.step(runtime.optimizer)
        runtime.scaler.update()
        total_loss += float(loss.item())
        steps += 1
    runtime.scheduler.step()
    return total_loss / max(steps, 1)


def _evaluate_split(
    runtime: TrainRuntime,
    val_loader: Any,
) -> tuple[float, SegmentationMetrics]:
    import torch

    runtime.model.eval()
    total_loss = 0.0
    steps = 0
    sample_metrics: list[SegmentationMetrics] = []
    with torch.no_grad():
        for images, masks in val_loader:
            images_dev = images.to(device=runtime.device, non_blocking=True)
            masks_dev = masks.to(device=runtime.device, non_blocking=True)
            with _make_autocast(runtime):
                logits = runtime.model(images_dev)
                loss = compute_bce_dice_loss(
                    logits,
                    masks_dev,
                    bce_weight=runtime.cfg.train.bce_weight,
                    dice_weight=runtime.cfg.train.dice_weight,
                )
            total_loss += float(loss.item())
            steps += 1
            sample_metrics.extend(
                compute_batch_sample_metrics(
                    logits,
                    masks_dev,
                    threshold=runtime.cfg.train.threshold,
                )
            )
    return total_loss / max(steps, 1), average_metrics(sample_metrics)


def _save_val_preview(
    runtime: TrainRuntime,
    val_ds: KvasirSegDataset,
    *,
    epoch: int,
    output_dir: Path,
) -> Path:
    import numpy as np
    from PIL import Image
    import torch

    count = min(PREVIEW_COUNT, len(val_ds))
    rows: list[tuple[Any, Any, Any]] = []
    runtime.model.eval()
    with torch.no_grad():
        for idx in range(count):
            rec = val_ds.records[idx]
            with Image.open(val_ds.root / rec.image_rel) as img_f:
                img_hwc = np.asarray(img_f.convert("RGB"), dtype=np.uint8)
            img_t, mask_t = val_ds[idx]
            logits = runtime.model(img_t.unsqueeze(0).to(device=runtime.device))
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            pred_bool = prob >= runtime.cfg.train.threshold
            gt_bool = mask_t[0].numpy() >= 0.5
            rows.append((img_hwc, gt_bool, pred_bool))

    return save_comparison_grid(rows, output_dir / "previews" / f"epoch_{epoch:03d}.png")


def _save_checkpoint(
    runtime: TrainRuntime,
    *,
    epoch: int,
    best_dice: float,
    target_path: Path,
) -> None:
    import torch

    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "best_dice": best_dice,
        "model": runtime.model.state_dict(),
        "optimizer": runtime.optimizer.state_dict(),
        "scheduler": runtime.scheduler.state_dict(),
        "scaler": runtime.scaler.state_dict(),
        "config": config_to_dict(runtime.cfg),
    }
    tmp = target_path.with_name(f".{target_path.name}.tmp")
    torch.save(payload, tmp)
    tmp.replace(target_path)


def _resolve_resume(resume_arg: str | None, *, output_dir: Path) -> Path | None:
    if not resume_arg:
        return None
    if resume_arg == "auto":
        candidate = output_dir / "latest.pt"
        return candidate if candidate.is_file() else None
    explicit = Path(resume_arg)
    if not explicit.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {explicit}")
    return explicit


def _load_resume(runtime: TrainRuntime, ckpt_path: Path) -> tuple[int, float]:
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    runtime.model.load_state_dict(ckpt["model"])
    runtime.optimizer.load_state_dict(ckpt["optimizer"])
    runtime.scheduler.load_state_dict(ckpt["scheduler"])
    if "scaler" in ckpt and runtime.scaler.is_enabled():
        runtime.scaler.load_state_dict(ckpt["scaler"])
    return int(ckpt["epoch"]), float(ckpt.get("best_dice", 0.0))


def _build_runtime(cfg: ProjectConfig) -> TrainRuntime:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet34UNet(cfg.model).to(device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.train.epochs,
        eta_min=cfg.train.learning_rate * 0.05,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda" and cfg.train.mixed_precision == "fp16"),
    )
    return TrainRuntime(
        cfg=cfg,
        device=device,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
    )


def main(argv: list[str] | None = None) -> int:
    """Run training loop, validation evaluation, checkpointing, and preview saving."""
    from torch.utils.data import DataLoader

    args = _parse_args(argv)
    cfg = load_config(args.config)
    _set_seed(cfg.train.seed)

    output_dir = Path(cfg.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_ds = KvasirSegDataset(
        cfg.data.data_dir,
        split="train",
        augment=True,
        preload_ram=cfg.train.preload_ram,
        seed=cfg.train.seed,
    )
    val_ds = KvasirSegDataset(
        cfg.data.data_dir,
        split="val",
        augment=False,
        preload_ram=cfg.train.preload_ram,
        seed=cfg.train.seed,
    )

    runtime = _build_runtime(cfg)
    pin_mem = runtime.device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=min(cfg.train.batch_size, len(train_ds)),
        shuffle=True,
        drop_last=len(train_ds) >= cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(cfg.train.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=0,
        pin_memory=pin_mem,
    )

    start_epoch = 0
    best_dice = -1.0
    history: list[dict[str, Any]] = []
    resume_path = _resolve_resume(args.resume, output_dir=output_dir)
    if resume_path is not None:
        start_epoch, best_dice = _load_resume(runtime, resume_path)
        hist_file = output_dir / "history.json"
        if hist_file.is_file():
            history = json.loads(hist_file.read_text(encoding="utf-8"))
        print(f"Resumed from {resume_path} at epoch {start_epoch} (best_dice={best_dice:.4f})")

    param_m = count_trainable_parameters(runtime.model) / 1e6
    print(
        f"ResNet34UNet ({param_m:.2f}M params) on {runtime.device} | "
        f"train={len(train_ds)} val={len(val_ds)} precision={cfg.train.mixed_precision}"
    )

    for epoch in range(start_epoch + 1, cfg.train.epochs + 1):
        t0 = time.monotonic()
        train_loss = _train_one_epoch(runtime, train_loader)
        val_loss, val_m = _evaluate_split(runtime, val_loader)
        elapsed = time.monotonic() - t0
        lr_now = runtime.scheduler.get_last_lr()[0]

        is_best = val_m.dice > best_dice
        if is_best:
            best_dice = val_m.dice
            _save_checkpoint(runtime, epoch=epoch, best_dice=best_dice, target_path=output_dir / "best.pt")
        _save_checkpoint(runtime, epoch=epoch, best_dice=best_dice, target_path=output_dir / "latest.pt")

        entry = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": lr_now,
            **asdict(val_m),
        }
        history.append(entry)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        star = " *BEST*" if is_best else ""
        print(
            f"[epoch {epoch:03d}/{cfg.train.epochs:03d}] train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} dice={val_m.dice:.4f} iou={val_m.iou:.4f} "
            f"rec={val_m.recall:.4f} ({elapsed:.1f}s){star}"
        )

        if epoch % cfg.train.preview_every == 0 or epoch == cfg.train.epochs:
            preview_path = _save_val_preview(runtime, val_ds, epoch=epoch, output_dir=output_dir)
            print(f"  saved preview -> {preview_path}")

    print(f"Training complete. Best val Dice={best_dice:.4f} -> {output_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
