from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "training"))

from train import train_stage


class EmaTrainingTests(unittest.TestCase):
    def test_stage2_updates_and_saves_ema_as_best_model(self) -> None:
        torch.manual_seed(42)
        dataset = TensorDataset(torch.randn(4, 3), torch.tensor([0, 1, 0, 1]))
        dataset.class_to_idx = {"a": 0, "b": 1}
        loader = DataLoader(dataset, batch_size=2)
        model = nn.Linear(3, 2)
        ema_model = AveragedModel(
            model,
            multi_avg_fn=get_ema_multi_avg_fn(0.9),
            use_buffers=True,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                output_dir=Path(directory),
                max_batches=None,
                ema_start_epoch=1,
            )
            train_stage(
                "stage2",
                1,
                model,
                loader,
                loader,
                nn.CrossEntropyLoss(),
                optimizer,
                None,
                torch.device("cpu"),
                args,
                dataset.class_to_idx,
                -1.0,
                ema_model=ema_model,
            )

            best = torch.load(
                args.output_dir / "checkpoints" / "best_model.pt",
                weights_only=True,
            )

            self.assertEqual(ema_model.n_averaged.item(), len(loader))
            self.assertEqual(best["model_kind"], "ema")
            for name, value in ema_model.module.state_dict().items():
                torch.testing.assert_close(best["model"][name], value)
            self.assertTrue(
                (args.output_dir / "checkpoints" / "best_raw_model.pt").is_file()
            )


if __name__ == "__main__":
    unittest.main()
