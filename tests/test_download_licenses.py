from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data"))

import download_new_inaturalist as downloader


class DownloadLicenseTests(unittest.TestCase):
    def test_noncommercial_license_can_be_enabled_explicitly(self) -> None:
        with patch.object(downloader, "ALLOWED_LICENSES", {"cc0", "cc-by"}):
            self.assertFalse(downloader.is_allowed_license("cc-by-nc"))

        with patch.object(downloader, "ALLOWED_LICENSES", {"cc0", "cc-by", "cc-by-nc"}):
            self.assertTrue(downloader.is_allowed_license("cc-by-nc"))
            self.assertFalse(downloader.is_allowed_license("cc-by-nd"))

    def test_observation_params_include_phenology_filter(self) -> None:
        params = downloader.observation_params(123, "research", ["flowering", "fruiting"])

        self.assertEqual(params["term_id"], 12)
        self.assertEqual(params["term_value_id"], "13,14")

    def test_allowed_photos_skips_restricted_first_photo(self) -> None:
        observation = {
            "photos": [
                {"id": 1, "license_code": "cc-by-nc-nd"},
                {"id": 2, "license_code": "cc-by"},
                {"id": 3, "license_code": "cc0"},
            ]
        }

        self.assertEqual(
            [photo["id"] for photo in downloader.allowed_photos(observation)],
            [2],
        )


if __name__ == "__main__":
    unittest.main()
