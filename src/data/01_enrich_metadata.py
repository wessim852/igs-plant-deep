from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import requests
from tqdm import tqdm

from labels import SOURCE_TO_TRAIN_LABEL, train_label


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "metadata" / "combined_manifest.csv"
OUTPUT = ROOT / "metadata" / "metadata_manifest.csv"
INAT_URL = "https://api.inaturalist.org/v1/observations"
PHENOLOGY_ATTRIBUTE_ID = 12
PHENOLOGY_VALUES = {
    13: "flowering",
    14: "fruiting",
    15: "flower_budding",
    21: "no_evidence",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def chunks(values: list[str], size: int):
    for index in range(0, len(values), size):
        yield values[index : index + size]


def fetch_inat_metadata(observation_ids: list[str], delay: float) -> dict[str, dict[str, str]]:
    metadata: dict[str, dict[str, str]] = {}
    session = requests.Session()
    for batch in tqdm(list(chunks(observation_ids, 200)), desc="iNaturalist metadata"):
        response = session.get(INAT_URL, params={"id": ",".join(batch), "per_page": len(batch)}, timeout=45)
        response.raise_for_status()
        for item in response.json().get("results", []):
            obs_id = str(item.get("id", ""))
            phenology = []
            for annotation in item.get("annotations") or []:
                if annotation.get("controlled_attribute_id") != PHENOLOGY_ATTRIBUTE_ID:
                    continue
                value = PHENOLOGY_VALUES.get(annotation.get("controlled_value_id"))
                if value:
                    phenology.append(value)
            metadata[obs_id] = {
                "quality_grade": item.get("quality_grade") or "",
                "phenology": ",".join(sorted(set(phenology))),
                "taxon_name": ((item.get("taxon") or {}).get("name")) or "",
                "observed_on": item.get("observed_on") or "",
                "has_flowering_evidence": str("flowering" in phenology).lower(),
            }
        if delay:
            time.sleep(delay)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--delay", type=float, default=0.25)
    parser.add_argument("--skip-api", action="store_true")
    args = parser.parse_args()

    rows = [
        row
        for row in read_rows(args.input)
        if row.get("download_status") == "downloaded" and row.get("target_label") in SOURCE_TO_TRAIN_LABEL
    ]
    inat_ids = sorted({row["source_record_id"] for row in rows if row.get("source") == "inaturalist" and row.get("source_record_id")})
    inat_meta = {} if args.skip_api else fetch_inat_metadata(inat_ids, args.delay)

    output = []
    for row in rows:
        meta = inat_meta.get(row.get("source_record_id", ""), {})
        phenology = meta.get("phenology", "")
        output.append(
            {
                **row,
                "train_label": train_label(row["target_label"]),
                "observation_id": row.get("source_record_id", ""),
                "photo_id": row.get("photo_or_media_id", ""),
                "quality_grade": meta.get("quality_grade", ""),
                "phenology": phenology,
                "taxon_name": meta.get("taxon_name", row.get("returned_species", "")),
                "observed_on": meta.get("observed_on", ""),
                "has_flowering_evidence": meta.get("has_flowering_evidence", str("flowering" in phenology).lower()),
            }
        )

    fieldnames = list(rows[0].keys()) + [
        "train_label",
        "observation_id",
        "photo_id",
        "quality_grade",
        "phenology",
        "taxon_name",
        "observed_on",
        "has_flowering_evidence",
    ]
    write_rows(args.output, output, fieldnames)
    counts = defaultdict(int)
    for row in output:
        counts[row["train_label"]] += 1
    print(f"wrote {len(output)} rows to {args.output}")
    print(dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
