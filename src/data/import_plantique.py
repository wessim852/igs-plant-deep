from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import warnings
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from labels import SOURCE_TO_TRAIN_LABEL, train_label


ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("/home/wassim/Downloads/plantique_plants_dataset")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SOURCE_NAME = "plantique"
TARGET_ALIASES = {"grape": "grapevine"}

COMBINED = ROOT / "metadata" / "combined_manifest.csv"
METADATA = ROOT / "metadata" / "metadata_manifest.csv"
CLEANED = ROOT / "metadata" / "cleaned_manifest.csv"

Image.MAX_IMAGE_PIXELS = None
warnings.simplefilter("ignore", Image.DecompressionBombWarning)


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return list(reader), list(reader.fieldnames or [])


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def average_hash(image: Image.Image) -> str:
    small = image.convert("L").resize((8, 8))
    if hasattr(small, "get_flattened_data"):
        pixels = list(small.get_flattened_data())
    else:
        pixels = list(small.getdata())
    mean = sum(pixels) / len(pixels)
    bits = "".join("1" if pixel >= mean else "0" for pixel in pixels)
    return f"{int(bits, 2):016x}"


def image_info(path: Path) -> tuple[int, int, str]:
    with Image.open(path) as image:
        return image.width, image.height, average_hash(image)


def target_label(source_label: str) -> str:
    return TARGET_ALIASES.get(source_label, source_label)


def plantique_rows(source_dir: Path) -> tuple[list[dict[str, str]], Counter]:
    rows = []
    counts = Counter()
    for class_dir in sorted(path for path in source_dir.iterdir() if path.is_dir()):
        src_label = class_dir.name
        target = target_label(src_label)
        if target not in SOURCE_TO_TRAIN_LABEL:
            counts["unknown_label"] += 1
            continue
        for source_path in sorted(path for path in class_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTS):
            image_id = f"plantique_{target}_{source_path.stem}"
            dest = ROOT / "dataset" / target / SOURCE_NAME / f"{image_id}{source_path.suffix.lower()}"
            local_path = dest.relative_to(ROOT).as_posix()
            try:
                width, height, phash = image_info(source_path)
            except (OSError, UnidentifiedImageError):
                counts["invalid_image"] += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(source_path, dest)
                counts["copied"] += 1
            else:
                counts["already_present"] += 1
            file_hash = sha256(dest)
            file_size = dest.stat().st_size
            label = train_label(target)
            base = {
                "image_id": image_id,
                "target_label": target,
                "source": SOURCE_NAME,
                "requested_species": src_label,
                "returned_species": src_label,
                "source_record_id": image_id,
                "photo_or_media_id": source_path.name,
                "source_url": "",
                "image_url": str(source_path),
                "photo_license": "unknown",
                "attribution": "plantique_plants_dataset local import",
                "country": "",
                "place_guess": "",
                "width": str(width),
                "height": str(height),
                "file_size_bytes": str(file_size),
                "sha256": file_hash,
                "local_path": local_path,
                "download_status": "downloaded",
                "rejection_reason": "",
                "train_label": label,
                "observation_id": image_id,
                "photo_id": source_path.name,
                "quality_grade": "",
                "phenology": "",
                "taxon_name": src_label,
                "observed_on": "",
                "has_flowering_evidence": "false",
                "phash": phash,
                "dup_cluster_id": f"plantique_{image_id}",
                "keep": "true",
            }
            rows.append(base)
            counts[label] += 1
    return rows, counts


def merge(path: Path, new_rows: list[dict[str, str]], fields: list[str]) -> None:
    rows, _old_fields = read_rows(path)
    kept = [row for row in rows if row.get("source") != SOURCE_NAME]
    write_rows(path, kept + new_rows, fields)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()

    rows, counts = plantique_rows(args.source)
    if not rows:
        raise SystemExit("no Plantique rows imported")

    combined_fields = read_rows(COMBINED)[1]
    metadata_fields = read_rows(METADATA)[1]
    cleaned_fields = read_rows(CLEANED)[1]
    merge(COMBINED, rows, combined_fields)
    merge(METADATA, rows, metadata_fields)
    merge(CLEANED, rows, cleaned_fields)
    print(f"plantique rows: {len(rows)}")
    print(dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
