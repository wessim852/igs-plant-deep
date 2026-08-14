from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "disease-detection" / "training" / "create_object_crops.py"
SPEC = importlib.util.spec_from_file_location("create_object_crops", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class ObjectCropTests(unittest.TestCase):
    def test_crop_clips_and_renormalizes_visible_boxes(self) -> None:
        boxes = [(3, 0.5, 0.5, 0.1, 0.2), (4, 0.8, 0.5, 0.4, 0.2)]
        cropped = MODULE.boxes_in_crop(boxes, (400, 300, 600, 700), 1000, 1000, 0.3)

        self.assertEqual(len(cropped), 1)
        self.assertEqual(cropped[0][0], 3)
        self.assertAlmostEqual(cropped[0][1], 0.5)
        self.assertAlmostEqual(cropped[0][2], 0.5)
        self.assertAlmostEqual(cropped[0][3], 0.5)
        self.assertAlmostEqual(cropped[0][4], 0.5)


if __name__ == "__main__":
    unittest.main()
