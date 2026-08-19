from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "disease-detection" / "prepare-data"


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


CONVERTER = load_module("convert_healthy_to_negatives", "convert_healthy_to_negatives.py")
BUILDER = load_module(
    "remap_detector_v1_disease_centric_negatives",
    "remap_detector_v1_disease_centric.py",
)


class NegativeProvenanceTests(unittest.TestCase):
    def test_empty_annotation_is_not_explicitly_healthy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            label = Path(directory) / "label.txt"
            label.write_text("", encoding="utf-8")

            self.assertFalse(CONVERTER.has_explicit_healthy_annotation(label, {4}))

            label.write_text("4 0.5 0.5 1.0 1.0\n", encoding="utf-8")
            self.assertTrue(CONVERTER.has_explicit_healthy_annotation(label, {4}))

    def test_unhealthy_is_not_a_healthy_class_name(self) -> None:
        self.assertTrue(CONVERTER.is_healthy_class_name("Tomato___healthy"))
        self.assertFalse(CONVERTER.is_healthy_class_name("Unhealthy Leaf"))
        self.assertIsNone(
            BUILDER.healthy_negative_provenance({"source_class": "Unhealthy Leaf"})
        )

    def test_only_explicit_healthy_sources_are_accepted(self) -> None:
        trusted = (
            {"source_dataset": "apricot_healthy"},
            {"source_class": "Healthy Leaf"},
            {
                "source_dataset": "grape_leaf",
                "source_image": "Grape___healthy_101.jpg",
            },
            {
                "source_dataset": "PlantVillage_for_object_detection",
                "source_image": "TMHE_image (1).jpg",
            },
        )
        for row in trusted:
            with self.subTest(row=row):
                self.assertIsNotNone(BUILDER.healthy_negative_provenance(row))

        ambiguous = (
            {
                "source_dataset": "Detection of Olive Tree diseases.v1i.yolov11",
                "source_image": "359_jpg.rf.example.jpg",
            },
            {
                "source_dataset": "Tomato Disease.v5-remapped-class.yolov11",
                "source_image": "tomato-leaf_jpg.rf.example.jpg",
            },
            {"source_dataset": "unknown", "source_image": "empty-label.jpg"},
            {"source_class": "Unhealthy Leaf"},
        )
        for row in ambiguous:
            with self.subTest(row=row):
                self.assertIsNone(BUILDER.healthy_negative_provenance(row))

    def test_near_duplicate_negatives_are_kept_in_one_split(self) -> None:
        samples = [
            BUILDER.NegativeSample(
                row={
                    "sample_id": f"negative_{index}",
                    "crop": "grape",
                    "brain_group_id": "",
                    "perceptual_hash": perceptual_hash,
                    "difference_hash": "0000000000000000",
                },
                image_source=Path(f"negative_{index}.jpg"),
                group_keys=(f"sha256:{index}",),
                forced_split=None,
            )
            for index, perceptual_hash in enumerate(
                ("0000000000000000", "0000000000000003")
            )
        ]

        assignments, _ = BUILDER.assign_negative_splits(samples, [])

        self.assertEqual(assignments[0], assignments[1])

    def test_perceptual_duplicate_prefers_original_plantvillage_image(self) -> None:
        samples = [
            BUILDER.NegativeSample(
                row={
                    "sample_id": sample_id,
                    "crop": "grape",
                    "source_dataset": source_dataset,
                    "source_image": source_image,
                    "sha256": sample_id,
                    "brain_group_id": "",
                    "perceptual_hash": perceptual_hash,
                    "difference_hash": "0000000000000000",
                    "merged_duplicate_sources": "",
                },
                image_source=Path(source_image),
                group_keys=(f"sha256:{sample_id}",),
                forced_split=None,
            )
            for sample_id, source_dataset, source_image, perceptual_hash in (
                ("roboflow", "grape_leaf", "leaf.rf.augmented.jpg", "0000000000000003"),
                (
                    "original",
                    "PlantVillage_for_object_detection",
                    "GRHE_image.jpg",
                    "0000000000000000",
                ),
            )
        ]

        kept, rejected = BUILDER.deduplicate_negative_samples(samples)

        self.assertEqual([sample.row["sample_id"] for sample in kept], ["original"])
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["canonical_sample_id"], "original")

    def test_phash_collision_requires_matching_difference_hash(self) -> None:
        samples = [
            BUILDER.NegativeSample(
                row={
                    "perceptual_hash": "0000000000000000",
                    "difference_hash": difference_hash,
                },
                image_source=Path(f"leaf_{index}.jpg"),
                group_keys=(f"sha256:{index}",),
                forced_split=None,
            )
            for index, difference_hash in enumerate(
                ("0000000000000000", "ffffffffffffffff")
            )
        ]

        self.assertEqual(list(BUILDER.near_perceptual_pairs(samples)), [])


if __name__ == "__main__":
    unittest.main()
