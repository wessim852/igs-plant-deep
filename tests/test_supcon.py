from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "training"))

from dataset import BalancedClassBatchSampler
from train import ProjectionHead, SupConLoss, set_backbone_trainable, set_model_mode, train_supcon


class SupConTests(unittest.TestCase):
    def test_balanced_batches_have_positive_pairs(self) -> None:
        targets = [target for target in range(6) for _ in range(4)]
        sampler = BalancedClassBatchSampler(
            targets,
            classes_per_batch=3,
            samples_per_class=2,
            batches_per_epoch=8,
            seed=42,
        )

        class_usage = Counter()
        for batch in sampler:
            counts = Counter(targets[index] for index in batch)
            self.assertEqual(len(batch), 6)
            self.assertEqual(len(set(batch)), len(batch))
            self.assertEqual(sorted(counts.values()), [2, 2, 2])
            class_usage.update(counts.keys())

        self.assertLessEqual(max(class_usage.values()) - min(class_usage.values()), 1)

    def test_sampler_is_reproducible_and_never_repeats_an_image_in_a_batch(self) -> None:
        targets = [target for target in range(4) for _ in range(3)]
        options = dict(classes_per_batch=2, samples_per_class=2, batches_per_epoch=6, seed=0)

        first = list(BalancedClassBatchSampler(targets, **options))
        second = list(BalancedClassBatchSampler(targets, **options))

        self.assertEqual(first, second)
        self.assertTrue(all(len(batch) == len(set(batch)) for batch in first))

    def test_sampler_rejects_classes_without_distinct_positives(self) -> None:
        with self.assertRaisesRegex(ValueError, "fewer than 2 distinct samples"):
            BalancedClassBatchSampler([0, 1, 1], 2, 2, 1, 42)

    def test_supcon_loss_rewards_same_class_clusters(self) -> None:
        targets = torch.tensor([0, 0, 1, 1])
        clustered = torch.tensor([[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0], [-0.9, -0.1]])
        mixed = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.9, 0.1], [-0.9, -0.1]])
        criterion = SupConLoss(temperature=0.1)

        self.assertLess(criterion(clustered, targets).item(), criterion(mixed, targets).item())
        with self.assertRaisesRegex(ValueError, "same-class positive"):
            criterion(torch.eye(3), torch.tensor([0, 1, 2]))
        for temperature in [float("nan"), float("inf"), 1e-45]:
            with self.subTest(temperature=temperature):
                with self.assertRaisesRegex(ValueError, "finite and at least"):
                    SupConLoss(temperature)

    def test_projection_head_is_normalized_and_differentiable(self) -> None:
        head = ProjectionHead(4, 3)
        features = torch.randn(5, 4, requires_grad=True)

        projected = head(features)
        projected[:, 0].sum().backward()

        torch.testing.assert_close(projected.norm(dim=1), torch.ones(5))
        self.assertIsNotNone(features.grad)
        self.assertGreater(features.grad.abs().sum().item(), 0)

    def test_frozen_stage_keeps_backbone_batchnorm_state_fixed(self) -> None:
        model = _TinyModel()
        set_backbone_trainable(model, False)
        set_model_mode(model, training=True, freeze_backbone=True)
        running_mean = model.features[1].running_mean.clone()
        model(torch.randn(4, 3, 8, 8) + 5)

        self.assertFalse(model.features.training)
        self.assertTrue(model.classifier.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.features.parameters()))
        torch.testing.assert_close(model.features[1].running_mean, running_mean)

        set_backbone_trainable(model, True)
        set_model_mode(model, training=True)
        model(torch.randn(4, 3, 8, 8) + 5)
        self.assertTrue(model.features.training)
        self.assertTrue(all(parameter.requires_grad for parameter in model.features.parameters()))
        self.assertFalse(torch.equal(model.features[1].running_mean, running_mean))

    def test_supcon_updates_backbone_without_persisting_projection_head(self) -> None:
        torch.manual_seed(7)
        model = _TinyModel()
        before = {name: value.clone() for name, value in model.features.state_dict().items()}
        loader = DataLoader(
            TensorDataset(torch.randn(4, 3, 8, 8), torch.tensor([0, 0, 1, 1])),
            batch_size=4,
        )
        args = SimpleNamespace(
            supcon_projection_dim=3,
            supcon_temperature=0.1,
            lr_supcon=1e-2,
            weight_decay=0.0,
            epochs_supcon=1,
            max_batches=1,
        )

        metrics = train_supcon(model, loader, torch.device("cpu"), args)

        self.assertTrue(torch.isfinite(torch.tensor(metrics[0]["loss"])))
        self.assertTrue(any(not torch.equal(before[name], value) for name, value in model.features.state_dict().items()))
        self.assertFalse(any("projection" in name for name in model.state_dict()))


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4), nn.ReLU())
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(), nn.Linear(4, 2))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = torch.flatten(self.avgpool(self.features(images)), 1)
        return self.classifier(features)


if __name__ == "__main__":
    unittest.main()
