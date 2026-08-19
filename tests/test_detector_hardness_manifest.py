from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "disease-detection"
    / "training"
    / "build_hardness_manifest.py"
)
SPEC = importlib.util.spec_from_file_location("build_hardness_manifest", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class DetectorHardnessManifestTests(unittest.TestCase):
    def test_class_names_require_contiguous_matching_order(self) -> None:
        self.assertEqual(
            MODULE.ordered_class_names({0: "leaf_spot", 1: "rust"}),
            ["leaf_spot", "rust"],
        )
        with self.assertRaisesRegex(ValueError, "contiguous"):
            MODULE.ordered_class_names({0: "leaf_spot", 2: "rust"})

    def test_positive_hardness_is_one_minus_class_aware_recall(self) -> None:
        ground_truth = [
            (0, (0.0, 0.0, 0.4, 0.4)),
            (0, (0.6, 0.6, 1.0, 1.0)),
        ]
        predictions = [
            (0, 0.8, (0.0, 0.0, 0.4, 0.4)),
            (1, 0.9, (0.6, 0.6, 1.0, 1.0)),
            (0, 0.05, (0.6, 0.6, 1.0, 1.0)),
        ]

        self.assertEqual(MODULE.sample_hardness(ground_truth, predictions), 0.5)

    def test_negative_hardness_is_maximum_prediction_confidence(self) -> None:
        predictions = [
            (0, 0.2, (0.0, 0.0, 0.4, 0.4)),
            (1, 0.7, (0.6, 0.6, 1.0, 1.0)),
        ]

        self.assertEqual(MODULE.sample_hardness([], predictions), 0.7)
        self.assertEqual(MODULE.sample_hardness([], []), 0.0)


if __name__ == "__main__":
    unittest.main()
