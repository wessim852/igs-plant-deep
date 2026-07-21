from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data"))

from labels import CLASSES, train_label


class LabelTests(unittest.TestCase):
    def test_damask_rose_is_merged_into_rose(self) -> None:
        self.assertEqual(len(CLASSES), 39)
        self.assertNotIn("damask_rose", CLASSES)
        self.assertEqual(train_label("damask_rose"), "rose")


if __name__ == "__main__":
    unittest.main()
