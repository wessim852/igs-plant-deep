from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from collections import Counter
from pathlib import Path

from labels import CLASSES


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGING_ROOT = ROOT / "dataset" / "targeted_v4" / "plantclef"
DEFAULT_DATASET_ROOT = ROOT / "dataset"
DEFAULT_DOWNLOAD_MANIFEST = ROOT / "metadata" / "r3_next_iteration" / "plantclef_download_manifest.csv"
DEFAULT_COMBINED_MANIFEST = ROOT / "metadata" / "combined_manifest.csv"
VALID_DOWNLOAD_STATUSES = {"downloaded", "already_present"}


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return list(reader), list(reader.fieldnames or [])


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fieldnames} for row in rows)
    temporary.replace(path)


def normalize_label(value: str) -> str:
    label = value.strip().lower().replace("-", "_").replace(" ", "_")
    if label not in CLASSES:
        raise ValueError(f"unknown target label: {value!r}")
    return label


def validate_image_name(value: str) -> str:
    name = str(value).strip()
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"unsafe image_name: {value!r}")
    return name


def plantclef_image_id(label: str, row: dict[str, str]) -> str:
    identity = "\0".join((label, row.get("obs_id", ""), validate_image_name(row.get("image_name", ""))))
    return f"plantclef_{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:24]}"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError as error:
        raise ValueError(f"dataset files must remain inside the repository: {path}") from error


def staged_path(row: dict[str, str], staging_root: Path, label: str) -> Path:
    recorded = Path(row.get("local_path", ""))
    if row.get("local_path"):
        recorded = recorded if recorded.is_absolute() else ROOT / recorded
        if recorded.is_file():
            return recorded

    image_name = row.get("image_name", "")
    for folder_name in (label, label.replace("_", "-")):
        candidate = staging_root / folder_name / image_name
        if candidate.is_file():
            return candidate
    return staging_root / label / image_name


def combined_record(
    row: dict[str, str],
    label: str,
    content_path: Path,
    destination: Path,
    digest: str,
) -> dict[str, str]:
    image_name = validate_image_name(row["image_name"])
    return {
        "image_id": plantclef_image_id(label, row),
        "target_label": label,
        "source": "plantclef",
        "requested_species": row.get("species", ""),
        "returned_species": row.get("species", ""),
        "source_record_id": row.get("obs_id", ""),
        "photo_or_media_id": Path(image_name).stem,
        "source_url": row.get("references") or row.get("url", ""),
        "image_url": row.get("image_backup_url") or row.get("url", ""),
        "photo_license": row.get("license", ""),
        "attribution": row.get("author", ""),
        "country": "",
        "place_guess": "",
        "width": row.get("width", ""),
        "height": row.get("height", ""),
        "file_size_bytes": str(content_path.stat().st_size),
        "sha256": digest,
        "local_path": repo_path(destination),
        "download_status": "downloaded",
        "rejection_reason": "",
    }


def remove_empty_staging_directories(staging_root: Path) -> None:
    targeted_root = staging_root.parent
    for directory in sorted(targeted_root.rglob("*"), key=lambda path: len(path.parts), reverse=True):
        if directory.is_dir():
            try:
                directory.rmdir()
            except OSError:
                pass
    try:
        targeted_root.rmdir()
    except OSError:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Move targeted_v4 images into class/source folders and update metadata.")
    parser.add_argument("--staging-root", type=Path, default=DEFAULT_STAGING_ROOT)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--download-manifest", type=Path, default=DEFAULT_DOWNLOAD_MANIFEST)
    parser.add_argument("--combined-manifest", type=Path, default=DEFAULT_COMBINED_MANIFEST)
    parser.add_argument("--apply", action="store_true", help="perform moves and write manifests; default is dry-run")
    args = parser.parse_args()
    args.staging_root = args.staging_root.resolve()
    args.dataset_root = args.dataset_root.resolve()
    args.download_manifest = args.download_manifest.resolve()
    args.combined_manifest = args.combined_manifest.resolve()

    if not args.download_manifest.is_file():
        raise FileNotFoundError(args.download_manifest)
    if not args.combined_manifest.is_file():
        raise FileNotFoundError(args.combined_manifest)

    download_rows, download_fields = read_rows(args.download_manifest)
    combined_rows, combined_fields = read_rows(args.combined_manifest)
    if not download_rows:
        raise ValueError("download manifest is empty")
    if not combined_fields:
        raise ValueError("combined manifest has no header")

    actions = []
    merged_records = []
    status_counts = Counter()
    referenced_staged_files = set()
    for row in download_rows:
        if row.get("download_status") not in VALID_DOWNLOAD_STATUSES:
            continue
        label = normalize_label(row.get("target_label", ""))
        image_name = validate_image_name(row.get("image_name", ""))
        source = staged_path(row, args.staging_root, label)
        destination = args.dataset_root / label / "plantclef" / image_name
        source_resolved = source.resolve()
        if source_resolved != destination.resolve() and not source_resolved.is_relative_to(args.staging_root):
            raise ValueError(f"source file is outside the staging root: {source}")
        if source.is_file() and args.staging_root in source.parents:
            referenced_staged_files.add(source.resolve())

        actual = destination if destination.is_file() else source
        if not actual.is_file():
            row["local_path"] = ""
            row["download_status"] = "missing"
            row["rejection_reason"] = "staged_file_missing"
            status_counts["missing"] += 1
            continue

        digest = file_sha256(actual)
        expected_digest = row.get("sha256", "")
        if expected_digest and digest != expected_digest:
            raise RuntimeError(f"SHA-256 mismatch for {actual}")
        if destination.is_file() and source.is_file() and source.resolve() != destination.resolve():
            if file_sha256(source) != digest:
                raise FileExistsError(f"destination collision: {destination}")
            action = "remove_duplicate_source"
        elif destination.is_file():
            action = "already_moved"
        else:
            action = "move"

        row["target_label"] = label
        row["local_path"] = repo_path(destination)
        row["download_status"] = "downloaded"
        row["rejection_reason"] = ""
        row["sha256"] = digest
        actions.append((action, source, destination))
        status_counts[action] += 1
        merged_records.append((row, label, actual, destination, digest))

    staged_files = {path.resolve() for path in args.staging_root.rglob("*") if path.is_file()}
    untracked_files = sorted(staged_files - referenced_staged_files)
    if untracked_files:
        raise RuntimeError(f"staged files missing from download manifest: {untracked_files[:3]}")

    existing_by_id = {}
    existing_by_path = {}
    for existing in combined_rows:
        image_id = existing.get("image_id", "")
        local_path = existing.get("local_path", "")
        if image_id:
            previous = existing_by_id.get(image_id)
            if previous is not None and previous != existing:
                raise RuntimeError(f"combined manifest contains conflicting image_id: {image_id}")
            existing_by_id.setdefault(image_id, existing)
        if local_path:
            previous = existing_by_path.get(local_path)
            if previous is not None and previous != existing:
                raise RuntimeError(f"combined manifest contains conflicting local_path: {local_path}")
            existing_by_path.setdefault(local_path, existing)
    inserted = updated = 0
    for row, label, content_path, destination, digest in merged_records:
        record = combined_record(row, label, content_path, destination, digest)
        existing = existing_by_id.get(record["image_id"]) or existing_by_path.get(record["local_path"])
        if existing is None:
            combined_rows.append(record)
            existing_by_id[record["image_id"]] = record
            existing_by_path[record["local_path"]] = record
            inserted += 1
        else:
            if existing.get("source") not in {"", "plantclef"}:
                raise RuntimeError(f"image_id collision: {record['image_id']}")
            conflicting = existing_by_id.get(record["image_id"])
            if conflicting is not None and conflicting is not existing:
                raise RuntimeError(f"image_id collision: {record['image_id']}")
            old_id = existing.get("image_id", "")
            existing.update(record)
            if old_id and old_id != record["image_id"]:
                existing_by_id.pop(old_id, None)
            existing_by_id[record["image_id"]] = existing
            existing_by_path[record["local_path"]] = existing
            updated += 1

    print("mode:", "apply" if args.apply else "dry-run")
    print("files:", dict(sorted(status_counts.items())))
    print(f"combined metadata: insert={inserted} update={updated}")
    if not args.apply:
        print("no files or manifests changed; rerun with --apply")
        return

    for action, source, destination in actions:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if action == "move":
            shutil.move(str(source), str(destination))
        elif action == "remove_duplicate_source":
            source.unlink()

    write_rows(args.download_manifest, download_rows, download_fields)
    write_rows(args.combined_manifest, combined_rows, combined_fields)
    remove_empty_staging_directories(args.staging_root)
    print(f"updated {args.download_manifest}")
    print(f"updated {args.combined_manifest}")


if __name__ == "__main__":
    main()
