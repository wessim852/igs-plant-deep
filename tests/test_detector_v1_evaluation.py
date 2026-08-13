from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "disease-detection" / "training" / "evaluate_v1.py"
SPEC = importlib.util.spec_from_file_location("evaluate_v1", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class DetectorV1EvaluationTests(unittest.TestCase):
    def test_crop_specific_oversampled_test_defaults(self) -> None:
        with patch.object(sys, "argv", [str(SCRIPT)]):
            args = MODULE.parse_args()

        self.assertEqual(args.split, "test")
        self.assertEqual(args.imgsz, 640)
        self.assertEqual(
            args.checkpoint,
            MODULE.ROOT
            / "detector-v1-crop-specific"
            / "runs"
            / "yolo11s_640_oversampled"
            / "weights"
            / "best.pt",
        )


if __name__ == "__main__":
    unittest.main()
