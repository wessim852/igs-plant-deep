import sys
import unittest
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "training"))
from train import targeted_class_weights


class TargetedClassWeightsTests(unittest.TestCase):
    def test_weights_only_requested_classes(self):
        weights = targeted_class_weights(
            {"hibiscus": 0, "olive": 1, "plum": 2},
            ["plum", "hibiscus"],
            1.25,
        )

        torch.testing.assert_close(weights, torch.tensor([1.25, 1.0, 1.25]))

    def test_rejects_unknown_classes(self):
        with self.assertRaisesRegex(ValueError, "unknown target classes: orchid"):
            targeted_class_weights({"plum": 0}, ["orchid"], 1.25)

    def test_rejects_non_increasing_weight(self):
        with self.assertRaisesRegex(ValueError, "greater than 1"):
            targeted_class_weights({"plum": 0}, ["plum"], 1.0)


if __name__ == "__main__":
    unittest.main()
