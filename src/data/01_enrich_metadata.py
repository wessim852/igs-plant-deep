from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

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
ENRICHMENT_FIELDS = (
    "quality_grade",
    "phenology",
    "taxon_name",
    "observed_on",
    "has_flowering_evidence",
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def chunks(values: list[str], size: int):
    for index in range(0, len(values), size):
        yield values[index : index + size]


def load_cached_inat_metadata(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}

    metadata = {}
    for row in read_rows(path):
        observation_id = row.get("source_record_id", "")
        if row.get("source") != "inaturalist" or not observation_id or not row.get("quality_grade"):
            continue
        metadata.setdefault(observation_id, {field: row.get(field, "") for field in ENRICHMENT_FIELDS})
    return metadata


def retrying_session() -> requests.Session:
    retry = Retry(
        total=8,
        connect=8,
        read=8,
        status=8,
        backoff_factor=1,
        backoff_max=60,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods={"GET"},
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.headers["User-Agent"] = "tunisia-plant-dataset/1.0"
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_inat_metadata(observation_ids: list[str], delay: float) -> dict[str, dict[str, str]]:
    metadata: dict[str, dict[str, str]] = {}
    with retrying_session() as session:
        for batch in tqdm(list(chunks(observation_ids, 200)), desc="iNaturalist metadata"):
            response = session.get(INAT_URL, params={"id": ",".join(batch), "per_page": len(batch)}, timeout=(10, 60))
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
    parser.add_argument("--refresh-api", action="store_true", help="ignore cached enrichment and refetch every observation")
    args = parser.parse_args()
    if args.skip_api and args.refresh_api:
        parser.error("--skip-api and --refresh-api cannot be used together")

    rows = [
        row
        for row in read_rows(args.input)
        if row.get("download_status") == "downloaded" and row.get("target_label") in SOURCE_TO_TRAIN_LABEL
    ]
    inat_ids = sorted({row["source_record_id"] for row in rows if row.get("source") == "inaturalist" and row.get("source_record_id")})
    cached_meta = {} if args.refresh_api else load_cached_inat_metadata(args.output)
    cached_meta = {observation_id: cached_meta[observation_id] for observation_id in inat_ids if observation_id in cached_meta}
    missing_ids = [observation_id for observation_id in inat_ids if observation_id not in cached_meta]
    print(f"iNaturalist metadata cache: reused={len(cached_meta)} fetch={0 if args.skip_api else len(missing_ids)}")
    fetched_meta = {} if args.skip_api else fetch_inat_metadata(missing_ids, args.delay)
    inat_meta = {**cached_meta, **fetched_meta}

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
