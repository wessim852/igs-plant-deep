from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "disease-detection"
    / "prepare-data"
    / "remap_detector_v1_disease_centric.py"
)
SPEC = importlib.util.spec_from_file_location("remap_detector_v1_disease_centric", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class DiseaseCentricDatasetTests(unittest.TestCase):
    def test_taxonomy_mapping_matches_requested_diseases(self) -> None:
        self.assertEqual(len(MODULE.CLASSES), 12)
        self.assertEqual(len(MODULE.CLASS_MAP), 23)
        self.assertEqual(MODULE.CLASS_MAP["tomato_leaf_spot"], "leaf_spot")
        self.assertEqual(
            MODULE.CLASS_MAP["pepper_bacterial_spot"],
            "bacterial_leaf_spot",
        )
        self.assertEqual(MODULE.CLASS_MAP["fig_rust"], "leaf_rust")
        self.assertEqual(MODULE.CLASS_MAP["wheat_leaf_rust"], "leaf_rust")
        self.assertEqual(MODULE.CLASS_MAP["wheat_stem_rust"], "stem_rust")
        self.assertEqual(MODULE.CLASS_MAP["wheat_stripe_rust"], "stripe_rust")
        self.assertEqual(
            MODULE.CLASS_MAP["wheat_septoria_leaf_blotch"],
            "septoria_leaf_blotch",
        )

    def test_annotation_remap_preserves_boxes(self) -> None:
        annotation = "0 0.1 0.2 0.3 0.4\n18 0.5 0.6 0.2 0.1\n21 0.4 0.3 0.2 0.1\n"

        remapped = MODULE.remap_annotation(annotation, Path("sample.txt"))

        self.assertEqual(
            remapped,
            "0 0.1 0.2 0.3 0.4\n6 0.5 0.6 0.2 0.1\n11 0.4 0.3 0.2 0.1\n",
        )

    def test_negative_splits_respect_groups_and_existing_assignments(self) -> None:
        def sample(
            sample_id: str,
            group_keys: tuple[str, ...],
            forced_split: str | None = None,
        ) -> MODULE.NegativeSample:
            return MODULE.NegativeSample(
                row={"sample_id": sample_id, "sha256": sample_id, "crop": "tomato"},
                image_source=Path(f"{sample_id}.jpg"),
                group_keys=group_keys,
                forced_split=forced_split,
            )

        samples = [
            sample("one", ("source_group:pair",)),
            sample("two", ("source_group:pair",)),
            sample("forced", ("sha256:forced",), "train"),
            sample("linked", ("source_group:existing",)),
        ]
        positive_rows = [
            {
                "split": "val",
                "sha256": "positive",
                "source_group": "existing",
            }
        ]

        assignments, group_ids = MODULE.assign_negative_splits(samples, positive_rows)

        self.assertEqual(assignments[0], assignments[1])
        self.assertEqual(group_ids[0], group_ids[1])
        self.assertEqual(assignments[2], "train")
        self.assertEqual(assignments[3], "val")


if __name__ == "__main__":
    unittest.main()
