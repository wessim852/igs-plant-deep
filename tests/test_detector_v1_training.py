from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "disease-detection" / "training" / "train_detector_v1.py"
SPEC = importlib.util.spec_from_file_location("train_detector_v1", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class DetectorV1TrainingTests(unittest.TestCase):
    def test_image_sampling_weights_use_max_class_weight_and_default(self) -> None:
        labels = [
            {"cls": np.array([[0], [8]], dtype=np.float32)},
            {"cls": np.array([[11]], dtype=np.float32)},
            {"cls": np.array([[3]], dtype=np.float32)},
            {"cls": np.empty((0, 1), dtype=np.float32)},
        ]

        self.assertEqual(MODULE.image_sampling_weights(labels), [4.0, 3.0, 1.0, 1.0])

    def test_instance_weights_use_box_frequency_with_cap(self) -> None:
        labels = [
            {"cls": np.zeros((25, 1), dtype=np.float32)},
            {"cls": np.array([[1]], dtype=np.float32)},
            {"cls": np.empty((0, 1), dtype=np.float32)},
        ]

        class_weights = MODULE.instance_class_weights(labels)

        self.assertEqual(class_weights, {0: 1.0, 1: 4.0})
        self.assertEqual(MODULE.image_sampling_weights(labels, class_weights), [1.0, 4.0, 1.0])

    def test_instance_aware_is_a_cli_experiment(self) -> None:
        with patch.object(sys, "argv", [str(SCRIPT), "--experiment", "instance_aware"]):
            args = MODULE.parse_args()

        self.assertEqual(args.experiment, "instance_aware")

    def test_image_check_does_not_rewrite_jpeg(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "truncated.jpg"
            Image.new("RGB", (16, 16)).save(image_path)
            original = image_path.read_bytes()[:-2]
            image_path.write_bytes(original)

            self.assertEqual(MODULE.check_image_read_only(str(image_path))[1], (16, 16))
            self.assertEqual(image_path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
