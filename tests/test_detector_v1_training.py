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
P2_MODEL = SCRIPT.with_name("yolo11s-p2.yaml")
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

    def test_negative_aware_sampler_caps_only_empty_label_images(self) -> None:
        labels = [
            {"cls": np.array([[0]], dtype=np.float32)},
            {"cls": np.array([[1]], dtype=np.float32)},
            {"cls": np.empty((0, 1), dtype=np.float32)},
            {"cls": np.empty((0, 1), dtype=np.float32)},
            {"cls": np.empty((0, 1), dtype=np.float32)},
            {"cls": np.empty((0, 1), dtype=np.float32)},
        ]
        weights = [2.0, 1.0, 1.0, 1.0, 1.0, 1.0]

        capped = MODULE.cap_negative_sampling_weights(labels, weights, 0.20)

        self.assertEqual(capped[:2], weights[:2])
        for weight in capped[2:]:
            self.assertAlmostEqual(weight, 0.1875)
        self.assertAlmostEqual(sum(capped[2:]) / sum(capped), 0.20)

        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            MODULE.cap_negative_sampling_weights(labels, weights, 1.0)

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
        trainer.max_negative_fraction = 0.10
        trainer.max_hard_weight = 2.0
        trainer.hardness_manifest = None
        trainer.build_dataset = lambda *_: Dataset()

        loader = trainer.get_dataloader("unused", batch_size=2, rank=-1, mode="train")

        self.assertEqual(len(loader.sampler), 4)
        self.assertTrue({0, 1}.issubset(list(loader.sampler)))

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

    def test_negative_aware_is_a_cli_experiment(self) -> None:
        with patch.object(
            sys,
            "argv",
            [
                str(SCRIPT),
                "--experiment",
                "negative_aware",
                "--negative-fraction",
                "0.25",
            ],
        ):
            args = MODULE.parse_args()

        self.assertEqual(args.experiment, "negative_aware")
        self.assertEqual(args.negative_fraction, 0.25)

    def test_coverage_hard_is_a_cli_experiment(self) -> None:
        with patch.object(sys, "argv", [str(SCRIPT), "--experiment", "coverage_hard"]):
            args = MODULE.parse_args()

        self.assertEqual(args.experiment, "coverage_hard")
        self.assertEqual(args.hard_positive_fraction, 0.10)
        self.assertEqual(args.object_crop_fraction, 0.20)
        self.assertIsNone(args.negative_fraction)

    def test_p2_model_has_four_detection_strides(self) -> None:
        model = MODULE.YOLO(str(P2_MODEL))

        self.assertEqual(model.model.model[-1].stride.tolist(), [4.0, 8.0, 16.0, 32.0])

    def test_p2_model_preserves_pretrained_layers(self) -> None:
        stock_state = MODULE.YOLO("yolo11s.yaml").model.state_dict()
        p2_state = MODULE.YOLO(str(P2_MODEL)).model.state_dict()
        reusable = {
            key: value
            for key, value in stock_state.items()
            if key.startswith("model.") and int(key.split(".")[1]) < 23
        }

        self.assertTrue(reusable)
        self.assertEqual(
            {key: value.shape for key, value in reusable.items()},
            {key: p2_state[key].shape for key in reusable},
        )

    def test_custom_model_loads_pretrained_weights(self) -> None:
        detector = Mock()
        with patch.object(MODULE, "YOLO", return_value=detector) as yolo:
            result = MODULE.load_training_model(str(P2_MODEL), "yolo11s.pt", None)

        yolo.assert_called_once_with(str(P2_MODEL))
        detector.load.assert_called_once_with("yolo11s.pt")
        self.assertIs(result, detector)

        with self.assertRaisesRegex(ValueError, "YAML model"):
            MODULE.load_training_model("yolo11s.pt", "other.pt", None)

    def test_resume_loads_only_the_training_checkpoint(self) -> None:
        checkpoint = Path("runs/p2/weights/last.pt")
        detector = Mock()
        with patch.object(MODULE, "YOLO", return_value=detector) as yolo:
            result = MODULE.load_training_model("ignored.yaml", None, checkpoint)

        yolo.assert_called_once_with(str(checkpoint.resolve()))
        detector.load.assert_not_called()
        self.assertIs(result, detector)
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            MODULE.load_training_model("ignored.yaml", "yolo11s.pt", checkpoint)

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
