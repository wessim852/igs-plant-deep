from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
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

    def test_irfs_combines_image_and_box_frequency_with_cap(self) -> None:
        labels = [{"cls": np.zeros((9, 1), dtype=np.float32)}]
        labels.append({"cls": np.array([[1]], dtype=np.float32)})
        labels.extend({"cls": np.array([[2]], dtype=np.float32)} for _ in range(5))
        labels.extend({"cls": np.empty((0, 1), dtype=np.float32)} for _ in range(3))

        repeat_factors = MODULE.irfs_class_repeat_factors(
            labels,
            threshold=0.5,
            max_repeat_factor=3.0,
        )

        self.assertAlmostEqual(repeat_factors[0], np.sqrt(0.5 / np.sqrt(0.1 * 0.6)))
        self.assertAlmostEqual(repeat_factors[1], np.sqrt(0.5 / np.sqrt(0.1 / 15)))
        self.assertAlmostEqual(repeat_factors[2], np.sqrt(0.5 / np.sqrt(0.5 / 3)))
        self.assertEqual(
            MODULE.irfs_class_repeat_factors(labels, threshold=1.0, max_repeat_factor=1.5)[1],
            1.5,
        )

    def test_irfs_loader_uses_repeat_length_and_seed(self) -> None:
        labels = [{"cls": np.array([[0]], dtype=np.float32)} for _ in range(99)]
        labels.append({"cls": np.array([[11]], dtype=np.float32)})

        class Dataset:
            def __init__(self) -> None:
                self.labels = labels

            def __len__(self) -> int:
                return len(self.labels)

            def __getitem__(self, index: int) -> int:
                return index

        dataset = Dataset()

        def build_loader(trainer_class: type) -> MODULE.InfiniteDataLoader:
            trainer = object.__new__(trainer_class)
            trainer.args = SimpleNamespace(workers=0, seed=42, compile=False)
            trainer.device = torch.device("cpu")
            trainer.build_dataset = lambda *_: dataset
            return trainer.get_dataloader("unused", batch_size=16, rank=-1, mode="train")

        first = build_loader(MODULE.IRFSTrainer)
        second = build_loader(MODULE.IRFSTrainer)
        self.assertEqual(len(first.sampler), 102)
        self.assertEqual(len(first), 7)
        self.assertEqual(list(first.sampler), list(second.sampler))
        self.assertEqual([len(batch) for batch in build_loader(MODULE.IRFSTrainer)], [16] * 6 + [6])

        manual = build_loader(MODULE.MinorityWeightedTrainer)
        self.assertEqual(len(manual.sampler), 100)
        self.assertEqual(len(manual), 7)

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
