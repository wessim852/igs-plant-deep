from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "disease-detection" / "training" / "evaluate_v1.py"
SPEC = importlib.util.spec_from_file_location("evaluate_v1", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class DetectorV1EvaluationTests(unittest.TestCase):
    def test_disease_centric_coverage_hard_test_defaults(self) -> None:
        with patch.object(sys, "argv", [str(SCRIPT)]):
            args = MODULE.parse_args()

        self.assertEqual(args.split, "test")
        self.assertEqual(args.imgsz, 640)
        self.assertEqual(
            args.checkpoint,
            MODULE.ROOT
            / "detector-v1-disease-centric-clean"
            / "runs"
            / "yolo11s_640_coverage_hard_from_pretrained"
            / "weights"
            / "best.pt",
        )
        self.assertEqual(
            args.data,
            MODULE.ROOT
            / "detector-v1-disease-centric-clean"
            / "object-centric"
            / "data.yaml",
        )

    def test_fixed_confidence_metrics_are_interpolated_from_curves(self) -> None:
        class Box:
            px = np.array([0.0, 0.5, 1.0])
            p_curve = np.array([[0.2, 0.6, 1.0], [0.4, 0.8, 1.0]])
            r_curve = np.array([[1.0, 0.5, 0.0], [0.8, 0.4, 0.0]])
            ap_class_index = np.array([0, 2])
            ap50 = np.array([0.7, 0.5])
            ap = np.array([0.4, 0.3])
            map50 = 0.6
            map = 0.35

        class Metrics:
            box = Box()

        aggregate, per_class = MODULE.metrics_at_confidence(Metrics(), 0.5)

        self.assertAlmostEqual(aggregate["precision"], 0.7)
        self.assertAlmostEqual(aggregate["recall"], 0.45)
        self.assertEqual([row["class_id"] for row in per_class], [0, 2])
        self.assertAlmostEqual(per_class[0]["f1"], 2 * 0.6 * 0.5 / 1.1)


if __name__ == "__main__":
    unittest.main()
