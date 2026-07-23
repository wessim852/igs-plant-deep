from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "training"))

from train import CrossEntropySoftFbetaLoss


class FbetaLossTests(unittest.TestCase):
    def test_loss_is_differentiable_and_rewards_correct_predictions(self) -> None:
        targets = torch.tensor([0, 0, 1, 2])
        good = torch.tensor(
            [[5.0, 0.0, 0.0], [4.0, 1.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            requires_grad=True,
        )
        poor = torch.zeros_like(good, requires_grad=True)
        criterion = CrossEntropySoftFbetaLoss(beta=2, weight=0.25)

        good_loss = criterion(good, targets)
        poor_loss = criterion(poor, targets)
        good_loss.backward()

        self.assertLess(good_loss.item(), poor_loss.item())
        self.assertGreater(good.grad.abs().sum().item(), 0)

    def test_invalid_configuration_is_rejected(self) -> None:
        for beta, weight in [(1, 0.25), (2, 0), (float("nan"), 0.25)]:
            with self.subTest(beta=beta, weight=weight):
                with self.assertRaises(ValueError):
                    CrossEntropySoftFbetaLoss(beta=beta, weight=weight)


if __name__ == "__main__":
    unittest.main()
