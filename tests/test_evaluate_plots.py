from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "training"))

from evaluate import plt, save_multilabel_confusion_matrices


class EvaluationPlotTests(unittest.TestCase):
    def test_multilabel_confusion_matrix_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            save_multilabel_confusion_matrices(
                output_dir,
                targets=[0, 1, 2, 2],
                predictions=[0, 2, 2, 1],
                class_ids=[0, 1, 2],
                labels=["a", "b", "c"],
            )

            frame = pd.read_csv(output_dir / "multilabel_confusion_matrices.csv")
            class_b = frame.set_index("class").loc["b"]
            self.assertEqual(class_b[["tn", "fp", "fn", "tp"]].tolist(), [2, 1, 1, 0])
            self.assertTrue((output_dir / "multilabel_confusion_matrices.png").is_file())

    def test_all_wrong_predictions_render_integer_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            save_multilabel_confusion_matrices(
                output_dir,
                targets=[0, 1, 2],
                predictions=[1, 2, 0],
                class_ids=[0, 1, 2],
                labels=["a", "b", "c"],
            )

            frame = pd.read_csv(output_dir / "multilabel_confusion_matrices.csv")
            class_b = frame.set_index("class").loc["b"]
            self.assertEqual(class_b[["tn", "fp", "fn", "tp"]].tolist(), [1, 1, 1, 0])

    def test_figure_is_closed_when_plotting_fails(self) -> None:
        before = set(plt.get_fignums())
        with tempfile.TemporaryDirectory() as directory:
            with patch("evaluate.sns.heatmap", side_effect=RuntimeError("plot failed")):
                with self.assertRaisesRegex(RuntimeError, "plot failed"):
                    save_multilabel_confusion_matrices(
                        Path(directory),
                        targets=[0],
                        predictions=[0],
                        class_ids=[0],
                        labels=["a"],
                    )

        self.assertEqual(set(plt.get_fignums()), before)


if __name__ == "__main__":
    unittest.main()
