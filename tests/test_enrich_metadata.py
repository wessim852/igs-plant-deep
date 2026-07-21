from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data"))
spec = importlib.util.spec_from_file_location("enrich_metadata", ROOT / "src" / "data" / "01_enrich_metadata.py")
enrich_metadata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(enrich_metadata)


class EnrichMetadataTests(unittest.TestCase):
    def test_complete_observation_metadata_is_reused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["source", "source_record_id", *enrich_metadata.ENRICHMENT_FIELDS],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "source": "inaturalist",
                        "source_record_id": "123",
                        "quality_grade": "research",
                        "phenology": "flowering",
                        "taxon_name": "Olea europaea",
                        "observed_on": "2026-01-01",
                        "has_flowering_evidence": "true",
                    }
                )

            cached = enrich_metadata.load_cached_inat_metadata(path)

            self.assertEqual(cached["123"]["taxon_name"], "Olea europaea")


if __name__ == "__main__":
    unittest.main()
