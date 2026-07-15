from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data"))
sys.path.insert(0, str(ROOT / "src" / "training"))


def load_script(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


split_script = load_script("split_script", "src/data/03_split_dataset.py")
collection_script = load_script("collection_script", "src/data/04_prepare_targeted_collection.py")
merge_script = load_script("merge_script", "src/data/05_merge_targeted_v4.py")
audit_script = load_script("audit_script", "src/analysis/load_r3_error_audit.py")
dataset_script = load_script("dataset_script", "src/training/dataset.py")


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class WorkflowSafetyTests(unittest.TestCase):
    def test_train_only_extension_preserves_new_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fields = [
                "local_path",
                "source",
                "source_record_id",
                "train_label",
                "dup_cluster_id",
                "keep",
                "split",
                "sample_weight",
            ]
            old = {
                "local_path": "old.jpg",
                "source": "inaturalist",
                "source_record_id": "old",
                "train_label": "tomato",
                "dup_cluster_id": "old",
                "keep": "true",
                "split": "train",
                "sample_weight": "",
            }
            for name in ("train", "val", "test"):
                write_csv(root / "splits" / f"{name}.csv", [old] if name == "train" else [], fields)

            (root / "new.jpg").write_bytes(b"image")
            new = {
                **old,
                "local_path": "new.jpg",
                "source": "plantclef",
                "source_record_id": "new",
                "dup_cluster_id": "new",
                "new_metadata": "preserved",
            }
            cleaned = root / "cleaned.csv"
            write_csv(cleaned, [new], list(new))

            previous_root = split_script.ROOT
            split_script.ROOT = root
            try:
                split_script.extend_training_split(cleaned, root / "splits", "plantclef")
            finally:
                split_script.ROOT = previous_root

            with (root / "splits" / "train.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0].get("new_metadata", ""), "preserved")

    def test_external_image_names_cannot_escape_target_directory(self) -> None:
        for value in ("../escape.jpg", "/tmp/escape.jpg", "folder/image.jpg", ""):
            with self.assertRaises(ValueError):
                collection_script.validate_image_name(value)
            with self.assertRaises(ValueError):
                merge_script.validate_image_name(value)

    def test_plantclef_ids_include_class_and_source_identity(self) -> None:
        tomato = merge_script.plantclef_image_id("tomato", {"obs_id": "1", "image_name": "same.jpg"})
        pepper = merge_script.plantclef_image_id("pepper", {"obs_id": "1", "image_name": "same.jpg"})
        other_photo = merge_script.plantclef_image_id("tomato", {"obs_id": "2", "image_name": "same.jpg"})
        self.assertEqual(len({tomato, pepper, other_photo}), 3)

    def test_fiftyone_existing_dataset_is_not_deleted_before_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            predictions = root / "predictions.csv"
            test_split = root / "test.csv"
            write_csv(
                predictions,
                [
                    {
                        "local_path": "missing.jpg",
                        "true_label": "tomato",
                        "pred_label": "tomato",
                        "correct": "true",
                        "calibrated_confidence": "0.9",
                        "raw_confidence": "0.8",
                        "top3_labels": "tomato",
                        "top3_calibrated_scores": "0.9",
                    }
                ],
                [
                    "local_path",
                    "true_label",
                    "pred_label",
                    "correct",
                    "calibrated_confidence",
                    "raw_confidence",
                    "top3_labels",
                    "top3_calibrated_scores",
                ],
            )
            write_csv(
                test_split,
                [{"local_path": "missing.jpg", "train_label": "tomato"}],
                ["local_path", "train_label"],
            )
            deleted = []
            fake_fiftyone = types.ModuleType("fiftyone")
            fake_fiftyone.list_datasets = lambda: ["audit"]
            fake_fiftyone.delete_dataset = deleted.append
            args = argparse.Namespace(
                dataset_name="audit",
                overwrite=True,
                predictions=predictions,
                test_split=test_split,
            )

            with patch.dict(sys.modules, {"fiftyone": fake_fiftyone}):
                with self.assertRaises(FileNotFoundError):
                    audit_script.build_dataset(args)
            self.assertEqual(deleted, [])

    def test_dataset_rejects_missing_manifest_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "split.csv"
            write_csv(
                manifest,
                [{"local_path": "missing.jpg", "train_label": "tomato"}],
                ["local_path", "train_label"],
            )
            previous_root = dataset_script.ROOT
            dataset_script.ROOT = root
            try:
                with self.assertRaisesRegex(RuntimeError, "contains 1 invalid rows"):
                    dataset_script.PlantDataset(manifest, verify_images=False)
            finally:
                dataset_script.ROOT = previous_root


if __name__ == "__main__":
    unittest.main()
