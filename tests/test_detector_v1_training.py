from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "disease-detection" / "training" / "train_detector_v1.py"
SPEC = importlib.util.spec_from_file_location("train_detector_v1", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class DetectorV1TrainingTests(unittest.TestCase):
    def test_coverage_hard_sampler_preserves_full_positive_coverage(self) -> None:
        labels = [{"cls": np.array([[0]], dtype=np.float32)} for _ in range(9)]
        labels.extend({"cls": np.empty((0, 1), dtype=np.float32)} for _ in range(3))
        image_paths = [f"full_{index}.jpg" for index in range(6)]
        image_paths.extend(f"full_{index}__object_00.jpg" for index in range(3))
        image_paths.extend(f"healthy_{index}.jpg" for index in range(3))

        def build_sampler() -> MODULE.CoveragePreservingHardSampler:
            return MODULE.CoveragePreservingHardSampler(
                labels,
                image_paths,
                [1.0] * len(labels),
                hard_positive_fraction=0.10,
                object_crop_fraction=0.20,
                negative_fraction=0.10,
                seed=42,
            )

        sampled = list(build_sampler())
        self.assertEqual(len(sampled), 10)
        self.assertTrue(set(range(6)).issubset(sampled))
        self.assertEqual(sum(index in range(6) for index in sampled), 7)
        self.assertEqual(sum(index in range(6, 9) for index in sampled), 2)
        self.assertEqual(sum(index in range(9, 12) for index in sampled), 1)
        self.assertEqual(sampled, list(build_sampler()))

    def test_coverage_hard_sampler_replays_hard_full_positives(self) -> None:
        labels = [{"cls": np.array([[0]], dtype=np.float32)} for _ in range(4)]
        sampler = MODULE.CoveragePreservingHardSampler(
            labels,
            [f"full_{index}.jpg" for index in range(4)],
            [1000.0, 1.0, 1.0, 1.0],
            hard_positive_fraction=0.25,
            object_crop_fraction=0.0,
            negative_fraction=0.0,
            seed=42,
        )

        sampled = list(sampler)

        self.assertTrue(set(range(4)).issubset(sampled))
        self.assertGreater(sampled.count(0), 1)

    def test_hardness_manifest_accepts_sample_ids_and_caps_weights(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "hardness.csv"
            manifest.write_text(
                "sample_id,hardness\nfull_0,0.25\nfull_1,3.0\nfull_2,0.0\n",
                encoding="utf-8",
            )

            self.assertEqual(
                MODULE.hardness_sampling_weights(
                    [
                        "/data/full_0.jpg",
                        "/data/full_1.jpg",
                        "/data/full_1__object_00.jpg",
                        "/data/full_2.jpg",
                    ],
                    manifest,
                    max_weight=2.0,
                ),
                [1.25, 2.0, 2.0, 1.0],
            )
            with self.assertRaisesRegex(ValueError, "missing 1 source samples"):
                MODULE.hardness_sampling_weights(["/data/not_scored.jpg"], manifest)

    def test_coverage_hard_loader_uses_ultralytics_image_file_attribute(self) -> None:
        class Dataset:
            labels = [
                {"cls": np.array([[0]], dtype=np.float32)},
                {"cls": np.array([[0]], dtype=np.float32)},
                {"cls": np.array([[0]], dtype=np.float32)},
                {"cls": np.empty((0, 1), dtype=np.float32)},
            ]
            im_files = ["full_0.jpg", "full_1.jpg", "full_0__object_00.jpg", "healthy.jpg"]

            def __len__(self) -> int:
                return len(self.labels)

            def __getitem__(self, index: int) -> int:
                return index

        trainer = object.__new__(MODULE.CoveragePreservingHardTrainer)
        trainer.args = SimpleNamespace(workers=0, seed=42, compile=False)
        trainer.device = torch.device("cpu")
        trainer.hard_positive_fraction = 0.10
        trainer.object_crop_fraction = 0.20
        trainer.negative_fraction = 0.10
        trainer.max_hard_weight = 2.0
        trainer.hardness_manifest = None
        trainer.build_dataset = lambda *_: Dataset()

        loader = trainer.get_dataloader("unused", batch_size=2, rank=-1, mode="train")

        self.assertEqual(len(loader.sampler), 4)
        self.assertTrue({0, 1}.issubset(list(loader.sampler)))

    def test_cli_defaults_match_retained_experiment(self) -> None:
        with patch.object(sys, "argv", [str(SCRIPT)]):
            args = MODULE.parse_args()

        self.assertEqual(args.model, "yolo11s.pt")
        self.assertEqual(args.imgsz, 640)
        self.assertEqual(args.hard_positive_fraction, 0.10)
        self.assertEqual(args.object_crop_fraction, 0.20)
        self.assertEqual(args.negative_fraction, 0.10)
        self.assertEqual(args.data, MODULE.DEFAULT_DATA)
        self.assertEqual(args.hardness_manifest, MODULE.DEFAULT_HARDNESS_MANIFEST)

    def test_resume_loads_only_the_training_checkpoint(self) -> None:
        checkpoint = Path("runs/coverage-hard/weights/last.pt")
        detector = Mock()
        with patch.object(MODULE, "YOLO", return_value=detector) as yolo:
            result = MODULE.load_training_model("yolo11s.pt", checkpoint)

        yolo.assert_called_once_with(str(checkpoint.resolve()))
        self.assertIs(result, detector)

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
