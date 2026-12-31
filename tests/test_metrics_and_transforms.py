"""Unit tests for binary segmentation metrics and dataset transform utilities."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from polyp_seg.metrics import (
    SegmentationMetrics,
    average_metrics,
    compute_binary_counts_python,
    metrics_from_counts,
)
from polyp_seg.transforms import (
    binarize_mask_bytes_python,
    compute_train_val_indices,
    mask_foreground_ratio_python,
)


class MetricsAndTransformsTests(unittest.TestCase):
    def test_confusion_counts_and_segmentation_metrics(self) -> None:
        pred = [1, 1, 0, 0]
        target = [1, 0, 1, 0]
        tp, fp, fn = compute_binary_counts_python(pred, target)
        self.assertEqual((tp, fp, fn), (1, 1, 1))
        m = metrics_from_counts(tp, fp, fn)
        self.assertAlmostEqual(m.dice, 2.0 / 4.0, places=9)
        self.assertAlmostEqual(m.iou, 1.0 / 3.0, places=9)
        self.assertAlmostEqual(m.precision, 0.5, places=9)
        self.assertAlmostEqual(m.recall, 0.5, places=9)

    def test_empty_union_and_mismatch_edge_cases(self) -> None:
        both_empty = metrics_from_counts(0, 0, 0)
        self.assertEqual(both_empty, SegmentationMetrics(dice=1.0, iou=1.0, precision=1.0, recall=1.0))

        only_fp = metrics_from_counts(0, 5, 0)
        self.assertEqual(only_fp.dice, 0.0)
        self.assertEqual(only_fp.iou, 0.0)
        self.assertEqual(only_fp.precision, 0.0)
        self.assertEqual(only_fp.recall, 1.0)

        avg = average_metrics([both_empty, only_fp])
        self.assertAlmostEqual(avg.dice, 0.5, places=9)

    def test_deterministic_disjoint_train_val_split(self) -> None:
        train_a, val_a = compute_train_val_indices(880, val_size=100, seed=42)
        train_b, val_b = compute_train_val_indices(880, val_size=100, seed=42)
        self.assertEqual(train_a, train_b)
        self.assertEqual(val_a, val_b)
        self.assertEqual(len(train_a), 780)
        self.assertEqual(len(val_a), 100)
        self.assertTrue(set(train_a).isdisjoint(set(val_a)))
        self.assertEqual(set(train_a) | set(val_a), set(range(880)))

    def test_mask_binarization_cleans_jpeg_halos(self) -> None:
        noisy_gray = bytes([0, 12, 127, 128, 240, 255])
        cleaned = binarize_mask_bytes_python(noisy_gray, threshold=128)
        self.assertEqual(list(cleaned), [0, 0, 0, 255, 255, 255])
        self.assertAlmostEqual(mask_foreground_ratio_python(cleaned), 0.5, places=9)


if __name__ == "__main__":
    unittest.main()
