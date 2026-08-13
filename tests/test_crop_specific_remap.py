from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "disease-detection"
    / "prepare-data"
    / "remap_detector_v1_crop_specific.py"
)
SPEC = importlib.util.spec_from_file_location("remap_detector_v1_crop_specific", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class CropSpecificRemapTests(unittest.TestCase):
    def test_row_and_annotation_keep_generic_provenance(self) -> None:
        row = {
            "crop": "grape",
            "label": "powdery_mildew",
            "class_id": "0",
            "mapping_reason": "normalized",
            "sha256": "old-hash",
        }

        transformed = MODULE.transform_row(row, "current-hash")

        self.assertEqual(transformed["label"], "grape_powdery_mildew")
        self.assertEqual(transformed["class_id"], 20)
        self.assertEqual(transformed["generic_label"], "powdery_mildew")
        self.assertEqual(transformed["generic_class_id"], 0)
        self.assertEqual(transformed["source_sha256"], "old-hash")
        self.assertEqual(
            MODULE.remap_annotation("0 0.5 0.5 0.2 0.2\n", 0, 20, Path("sample.txt")),
            "20 0.5 0.5 0.2 0.2\n",
        )


if __name__ == "__main__":
    unittest.main()
