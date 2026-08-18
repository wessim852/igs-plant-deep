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


if __name__ == "__main__":
    unittest.main()
