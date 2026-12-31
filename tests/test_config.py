"""Unit tests for Polyp-Seg TOML configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from polyp_seg.config import config_to_dict, load_config


class ConfigTests(unittest.TestCase):
    def test_loads_shipped_configs(self) -> None:
        main_cfg = load_config(PROJECT_ROOT / "configs" / "resnet34_unet.toml")
        self.assertEqual(main_cfg.data.image_size, 256)
        self.assertEqual(main_cfg.train.epochs, 40)
        self.assertTrue(main_cfg.model.pretrained)

        smoke_cfg = load_config(PROJECT_ROOT / "configs" / "smoke_test.toml")
        self.assertEqual(smoke_cfg.train.epochs, 4)
        self.assertEqual(config_to_dict(smoke_cfg)["data"]["val_size"], 16)

    def _assert_bad_toml(self, tmp: str, *, idx: int, text: str) -> None:
        cfg_path = Path(tmp) / f"bad_{idx}.toml"
        cfg_path.write_text(text, encoding="utf-8")
        with self.subTest(case=idx):
            with self.assertRaises(ValueError):
                load_config(cfg_path)

    def test_rejects_invalid_configurations(self) -> None:
        cases = [
            "[unknown]\na = 1\n",
            "[data]\nmissing_field = 1\n",
            "[data]\nimage_size = 250\n[model]\nimage_size = 250\n",
            "[data]\nimage_size = 256\n[model]\nimage_size = 128\n",
            "[train]\nbce_weight = 0.0\ndice_weight = 0.0\n",
            "[train]\nthreshold = 1.0\n",
            '[train]\nmixed_precision = "fp8"\n',
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, text in enumerate(cases):
                self._assert_bad_toml(tmp, idx=idx, text=text)


if __name__ == "__main__":
    unittest.main()
