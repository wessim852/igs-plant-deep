from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

import download_new_inaturalist as inat


ROOT = Path(__file__).resolve().parents[2]
TARGETS = (
    inat.TaxonSpec("apricot", "Prunus armeniaca", "species", 135331),
    inat.TaxonSpec("plum", "Prunus domestica", "species", 63735),
)
TARGET_BY_LABEL = {target.label: target for target in TARGETS}
NONCOMMERCIAL_LICENSES = {"cc-by-nc", "cc-by-nc-sa"}


def read_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return list(reader), reader.fieldnames or inat.MANIFEST_COLUMNS


def write_manifest(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def target_row(row: dict[str, str]) -> bool:
    return row.get("source") == "inaturalist" and row.get("target_label") in TARGET_BY_LABEL


def fetch_observations(observation_ids: set[str]) -> dict[str, dict[str, Any]]:
    observations = {}
    ordered = sorted(observation_ids, key=int)
    for start in range(0, len(ordered), 200):
        batch = ordered[start : start + 200]
        payload = inat.request_json(
            f"{inat.INAT_API}/observations",
            {"id": ",".join(batch), "per_page": len(batch)},
        )
        for observation in payload.get("results", []):
            observations[str(observation["id"])] = observation
    return observations


def valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, UnidentifiedImageError):
        return False


def refreshed_research_row(
    row: dict[str, str], observation: dict[str, Any] | None, root: Path
) -> tuple[dict[str, str] | None, str]:
    target = TARGET_BY_LABEL[row["target_label"]]
    if observation is None:
        return None, "observation_missing"
    if observation.get("quality_grade") != "research":
        return None, f"quality_grade:{observation.get('quality_grade') or 'missing'}"
    taxon = observation.get("taxon") or {}
    if not inat.taxon_matches_observation(taxon, int(target.taxon_id), target):
        return None, f"taxon_mismatch:{taxon.get('name') or 'missing'}"

    photo_id = row.get("photo_or_media_id", "")
    photo = next(
        (candidate for candidate in observation.get("photos") or [] if str(candidate.get("id")) == photo_id),
        None,
    )
    if photo is None:
        return None, "photo_missing"
    license_code = inat.normalize_license(photo.get("license_code"))
    if not inat.is_allowed_license(license_code):
        return None, f"unsupported_license:{license_code or 'missing'}"

    local_path = Path(row.get("local_path", ""))
    image_path = local_path if local_path.is_absolute() else root / local_path
    if row.get("download_status") != "downloaded" or not image_path.is_file():
        return None, "file_missing"
    if not valid_image(image_path):
        return None, "file_corrupt"

    return {
        **row,
        "requested_species": target.name,
        "returned_species": taxon.get("name", ""),
        "source_url": observation.get("uri") or row.get("source_url", ""),
        "image_url": inat.inat_large_url(photo.get("url") or row.get("image_url", "")),
        "photo_license": license_code or "",
        "attribution": photo.get("attribution") or row.get("attribution", ""),
        "download_status": "downloaded",
        "rejection_reason": "",
    }, ""


def clean_rows(
    rows: list[dict[str, str]], observations: dict[str, dict[str, Any]], root: Path
) -> tuple[list[dict[str, str]], list[tuple[dict[str, str], str]]]:
    kept = []
    removed = []
    seen_observations = set()
    for row in rows:
        if not target_row(row):
            kept.append(row)
            continue

        observation_id = row.get("source_record_id", "")
        refreshed, reason = refreshed_research_row(row, observations.get(observation_id), root)
        if refreshed is not None and observation_id in seen_observations:
            refreshed, reason = None, "duplicate_observation"
        if refreshed is None:
            removed.append((row, reason))
            continue
        seen_observations.add(observation_id)
        kept.append(refreshed)
    return kept, removed


def remove_unreferenced_files(
    removed: list[tuple[dict[str, str], str]], kept: list[dict[str, str]], root: Path
) -> int:
    kept_paths = {row.get("local_path", "") for row in kept}
    deleted = 0
    for row, _reason in removed:
        relative = row.get("local_path", "")
        if not relative or relative in kept_paths:
            continue
        label = row.get("target_label", "")
        allowed_root = (root / "dataset" / label / "inaturalist").resolve()
        path = Path(relative)
        path = path if path.is_absolute() else root / path
        path = path.resolve()
        if not path.is_relative_to(allowed_root):
            raise RuntimeError(f"refusing to delete path outside {allowed_root}: {path}")
        if path.is_file():
            path.unlink()
            deleted += 1
    return deleted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replace apricot/plum iNaturalist data with exact, research-grade observations"
    )
    parser.add_argument("--apply", action="store_true", help="apply removals and downloads; default is a dry run")
    parser.add_argument("--allow-noncommercial", action="store_true")
    parser.add_argument("--min-blur-score", type=float, default=inat.MIN_BLUR_SCORE)
    parser.add_argument("--record-rejections", action="store_true")
    args = parser.parse_args()
    if args.min_blur_score < 0:
        parser.error("--min-blur-score must be non-negative")
    if not inat.MANIFEST_PATH.is_file():
        raise FileNotFoundError(inat.MANIFEST_PATH)

    inat.TARGET_TAXA = list(TARGETS)
    inat.TAXA_REPORT = ROOT / "metadata" / "inaturalist_apricot_plum_taxa.csv"
    if args.allow_noncommercial:
        inat.ALLOWED_LICENSES.update(NONCOMMERCIAL_LICENSES)

    rows, fieldnames = read_manifest(inat.MANIFEST_PATH)
    observation_ids = {
        row["source_record_id"] for row in rows if target_row(row) and row.get("source_record_id")
    }
    observations = fetch_observations(observation_ids)
    kept, removed = clean_rows(rows, observations, ROOT)
    reasons = Counter(reason for _row, reason in removed)
    preserved = Counter(row["target_label"] for row in kept if target_row(row))
    print(f"existing target observations: {len(observation_ids)}")
    print(f"preserved research images: {dict(sorted(preserved.items()))}")
    print(f"rows to remove: {len(removed)} {dict(sorted(reasons.items()))}")

    resolved = []
    taxa_report = []
    for target in TARGETS:
        taxon = inat.resolve_taxon(target)
        total = inat.observation_total(int(taxon["id"]), "research", [])
        print(
            f"{target.label}: {target.name} taxon_id={taxon['id']} "
            f"research observations with allowed photos={total}"
        )
        resolved.append((target, taxon, {"research": total}))
        taxa_report.append(
            {
                "label": target.label,
                "requested_name": target.name,
                "requested_rank": target.rank,
                "taxon_id": taxon["id"],
                "resolved_name": taxon.get("name", ""),
                "resolved_rank": taxon.get("rank", ""),
                "is_active": taxon.get("is_active", ""),
                "quality_totals": f"research:{total}",
            }
        )

    if not args.apply:
        print("dry run only; rerun with --apply to remove rows/files and download remaining images")
        return

    write_manifest(inat.MANIFEST_PATH, kept, fieldnames)
    deleted = remove_unreferenced_files(removed, kept, ROOT)
    print(f"deleted files: {deleted}")
    inat.write_taxa_report(taxa_report)

    ids, hashes, counts = inat.read_existing()
    args.quality_grades = ["research"]
    args.phenology = []
    for target, taxon, totals in resolved:
        count_key = inat.taxon_count_key(target.label, target.name)
        added = inat.collect_taxon(
            target,
            taxon,
            totals,
            args,
            ids,
            hashes,
            counts,
            totals["research"],
        )
        print(f"{target.label}: downloaded {added}; total={counts[count_key]}")

    print(f"manifest: {inat.MANIFEST_PATH}")
    print("next: .venv/bin/python src/data/01_enrich_metadata.py --refresh-api")
    print("next: .venv/bin/python src/data/02_deduplicate.py")
    print("next: .venv/bin/python src/data/03_split_dataset.py")


if __name__ == "__main__":
    main()
