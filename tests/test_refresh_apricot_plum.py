from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data"))

import refresh_apricot_plum_inaturalist as refresh


def observation(observation_id: str, quality_grade: str, taxon_name: str, photo_id: str) -> dict:
    return {
        "id": int(observation_id),
        "quality_grade": quality_grade,
        "uri": f"https://example.test/{observation_id}",
        "taxon": {"id": 135331, "name": taxon_name, "rank": "species", "ancestor_ids": []},
        "photos": [
            {
                "id": int(photo_id),
                "url": "https://example.test/square.jpg",
                "license_code": "cc-by",
                "attribution": "author",
            }
        ],
    }


class RefreshApricotPlumTests(unittest.TestCase):
    def test_clean_rows_keeps_only_valid_research_target_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / "dataset" / "apricot" / "inaturalist"
            image_dir.mkdir(parents=True)
            for name in ("research.jpg", "casual.jpg"):
                Image.new("RGB", (32, 32), "green").save(image_dir / name)

            base = {
                "target_label": "apricot",
                "source": "inaturalist",
                "requested_species": "Prunus armeniaca",
                "returned_species": "Prunus armeniaca",
                "download_status": "downloaded",
                "photo_license": "cc-by",
            }
            rows = [
                {
                    **base,
                    "image_id": "research",
                    "source_record_id": "1",
                    "photo_or_media_id": "11",
                    "local_path": "dataset/apricot/inaturalist/research.jpg",
                },
                {
                    **base,
                    "image_id": "casual",
                    "source_record_id": "2",
                    "photo_or_media_id": "22",
                    "local_path": "dataset/apricot/inaturalist/casual.jpg",
                },
                {"image_id": "external", "target_label": "apricot", "source": "plantclef"},
            ]
            observations = {
                "1": observation("1", "research", "Prunus armeniaca", "11"),
                "2": observation("2", "casual", "Prunus armeniaca", "22"),
            }

            kept, removed = refresh.clean_rows(rows, observations, root)

            self.assertEqual([row["image_id"] for row in kept], ["research", "external"])
            self.assertEqual([(row["image_id"], reason) for row, reason in removed], [("casual", "quality_grade:casual")])


if __name__ == "__main__":
    unittest.main()
