"""Unit tests for Kvasir-SEG manifest serialization and file integrity validation."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from polyp_seg.dataset import (
    KvasirManifest,
    MANIFEST_VERSION,
    SampleRecord,
    get_split_records,
    load_manifest,
    validate_manifest_files,
    write_manifest,
)


class ManifestTests(unittest.TestCase):
    def test_manifest_roundtrip_and_missing_file_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val", "test"):
                (root / split / "images").mkdir(parents=True)
                (root / split / "masks").mkdir(parents=True)
                (root / split / "images" / "sample.png").write_bytes(b"png")
                (root / split / "masks" / "sample.png").write_bytes(b"mask")

            rec_tr = SampleRecord(name="s1", image_rel="train/images/sample.png", mask_rel="train/masks/sample.png")
            rec_va = SampleRecord(name="s2", image_rel="val/images/sample.png", mask_rel="val/masks/sample.png")
            rec_te = SampleRecord(name="s3", image_rel="test/images/sample.png", mask_rel="test/masks/sample.png")

            manifest = KvasirManifest(
                version=MANIFEST_VERSION,
                dataset_name="kowndinya23/Kvasir-SEG",
                image_size=256,
                seed=42,
                train=(rec_tr,),
                val=(rec_va,),
                test=(rec_te,),
            )
            write_manifest(root, manifest)
            loaded = load_manifest(root)
            self.assertEqual(loaded, manifest)
            validate_manifest_files(root)
            self.assertEqual(get_split_records(loaded, split="test"), (rec_te,))

            (root / "val/masks/sample.png").unlink()
            with self.assertRaises(FileNotFoundError):
                validate_manifest_files(root)


if __name__ == "__main__":
    unittest.main()
