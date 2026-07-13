from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data"))
sys.path.insert(0, str(ROOT / "src" / "training"))

from preprocessing import AUGMENTATIONS, get_transforms
import train
from train import BalancedSoftmaxLoss, class_balanced_weights


split_spec = importlib.util.spec_from_file_location("split_dataset", ROOT / "src" / "data" / "03_split_dataset.py")
split_module = importlib.util.module_from_spec(split_spec)
assert split_spec.loader is not None
split_spec.loader.exec_module(split_module)


class TrainingStrategyTest(unittest.TestCase):
    @staticmethod
    def _metrics(macro_f1):
        return {
            "loss": 1.0,
            "accuracy": 0.5,
            "top3_accuracy": 0.8,
            "macro_f1": macro_f1,
            "macro_recall": 0.5,
            "tail_macro_recall": 0.5,
        }

    def test_early_stopping_applies_only_when_patience_is_provided(self):
        args = SimpleNamespace(max_batches=None, output_dir=Path("/tmp"))
        val_scores = [0.5, 0.4, 0.3, 0.2, 0.1]

        def run(patience):
            results = []
            for score in val_scores:
                results.extend([self._metrics(0.5), self._metrics(score)])
            with (
                patch.object(train, "run_epoch", side_effect=results),
                patch.object(train, "save_checkpoint"),
                patch.object(train, "log_epoch"),
            ):
                return train.train_stage(
                    "stage",
                    len(val_scores),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    args,
                    {},
                    [],
                    -1.0,
                    patience,
                )

        self.assertEqual(len(run(None)[1]), 5)
        self.assertEqual(len(run(2)[1]), 3)

    def test_olive_cap_is_deterministic_and_keeps_groups_intact(self):
        rows = [
            {"train_label": "basil", "source": "x", "source_record_id": "b", "local_path": "b.jpg"},
            *[
                {"train_label": "olive", "source": "x", "source_record_id": group, "local_path": f"{group}-{index}.jpg"}
                for group in ("a", "b", "c")
                for index in range(2)
            ],
        ]
        capped = split_module.cap_class_groups(rows, "olive", 3, 42)
        self.assertEqual(capped, split_module.cap_class_groups(rows, "olive", 3, 42))
        olive_rows = [row for row in capped if row["train_label"] == "olive"]
        self.assertLessEqual(len(olive_rows), 3)
        self.assertEqual(len({row["source_record_id"] for row in olive_rows}), 1)

    def test_losses_use_expected_class_frequency_adjustment(self):
        counts = torch.tensor([10.0, 100.0])
        weights = class_balanced_weights(counts, 0.999)
        self.assertTrue(torch.isfinite(weights).all())
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=6)
        self.assertGreater(float(weights[0]), float(weights[1]))

        logits = torch.tensor([[1.0, 2.0]])
        targets = torch.tensor([0])
        expected = torch.nn.functional.cross_entropy(logits + counts.log(), targets)
        actual = BalancedSoftmaxLoss(counts)(logits, targets)
        self.assertTrue(torch.allclose(actual, expected))

    def test_every_augmentation_produces_model_input_shape(self):
        image = np.full((240, 360, 3), 127, dtype=np.uint8)
        for augmentation in AUGMENTATIONS:
            output = get_transforms("train", augmentation)(image=image)["image"]
            self.assertEqual(tuple(output.shape), (3, 380, 380))
            self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
