"""PyTorch integration tests for ResNet34UNet, BCE+Dice loss, and inference pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import numpy as np
    from PIL import Image
    import torch
    from polyp_seg.config import ModelConfig
    from polyp_seg.inference import SegInferenceBundle, predict_polyp_mask
    from polyp_seg.metrics import compute_batch_sample_metrics, compute_bce_dice_loss
    from polyp_seg.model import ResNet34UNet, count_trainable_parameters

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch/torchvision not installed in current environment")
class PolypModelTorchTests(unittest.TestCase):
    def test_resnet34_unet_forward_backward_and_metrics(self) -> None:
        cfg = ModelConfig(image_size=256, pretrained=False, dropout=0.1)
        model = ResNet34UNet(cfg)
        self.assertGreater(count_trainable_parameters(model), 20_000_000)

        x = torch.randn(2, 3, 256, 256)
        targets = torch.zeros(2, 1, 256, 256)
        targets[:, :, 64:160, 64:160] = 1.0

        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 1, 256, 256))

        loss = compute_bce_dice_loss(logits, targets, bce_weight=0.5, dice_weight=0.5)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()

        batch_metrics = compute_batch_sample_metrics(logits, targets, threshold=0.5)
        self.assertEqual(len(batch_metrics), 2)
        for item in batch_metrics:
            self.assertGreaterEqual(item.dice, 0.0)
            self.assertLessEqual(item.dice, 1.0)

    def test_predict_polyp_mask_preserves_original_resolution(self) -> None:
        cfg = ModelConfig(image_size=256, pretrained=False, dropout=0.0)
        model = ResNet34UNet(cfg)
        model.eval()
        bundle = SegInferenceBundle(model=model, model_config=cfg, device=torch.device("cpu"))

        raw_img = Image.fromarray(np.full((320, 480, 3), 120, dtype=np.uint8), mode="RGB")
        pred = predict_polyp_mask(bundle, raw_img, threshold=0.5)
        self.assertEqual(pred.mask_pil.size, (480, 320))
        self.assertEqual(pred.overlay_pil.size, (480, 320))
        self.assertGreaterEqual(pred.area_percent, 0.0)
        self.assertLessEqual(pred.area_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
