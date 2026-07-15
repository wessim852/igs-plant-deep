from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = Path("/home/wassim/Downloads/PlantCLEF2024singleplanttrainingdata.csv")
DEFAULT_OUTPUT = ROOT / "metadata" / "r3_next_iteration"
DEFAULT_DOWNLOAD_ROOT = ROOT / "dataset" / "targeted_v4" / "plantclef"
ALLOWED_LICENSES = {"cc0", "cc-by", "cc-by-sa"}
REQUIRED_COLUMNS = {
    "image_name",
    "organ",
    "obs_id",
    "license",
    "species",
    "url",
    "image_backup_url",
}


@dataclass(frozen=True)
class Target:
    label: str
    scientific_names: tuple[str, ...]
    minimum: int
    maximum: int
    priority: str
    audit_gate: bool = False


TARGETS = (
    Target("damask_rose", ("Rosa x damascena",), 400, 600, "primary"),
    Target("apricot", ("Prunus armeniaca",), 300, 500, "primary"),
    Target("plum", ("Prunus domestica",), 300, 500, "primary"),
    Target(
        "hibiscus",
        ("Hibiscus syriacus", "Hibiscus moscheutos", "Hibiscus trionum"),
        250,
        250,
        "primary",
    ),
    Target("aloe_vera", ("Aloe vera",), 200, 300, "primary", audit_gate=True),
    Target("scented_geranium", ("Pelargonium graveolens",), 0, 0, "coverage_audit"),
    Target("zz_plant", ("Zamioculcas zamiifolia",), 0, 0, "coverage_audit"),
    Target("basil", ("Ocimum basilicum",), 0, 0, "coverage_audit"),
    Target("rubber_plant", ("Ficus elastica",), 0, 0, "coverage_audit"),
)

CANDIDATE_COLUMNS = [
    "target_label",
    "image_name",
    "organ",
    "species_id",
    "obs_id",
    "license",
    "license_allowed",
    "species",
    "genus",
    "family",
    "dataset",
    "publisher",
    "author",
    "references",
    "url",
    "image_backup_url",
    "already_present",
]


def canonical_name(value: str) -> str:
    parts = value.replace("×", "x").split()
    if len(parts) >= 3 and parts[1].lower() == "x":
        return " ".join(parts[:3]).lower()
    return " ".join(parts[:2]).lower()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_rows(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fieldnames} for row in rows)
    temporary.replace(path)


def validate_image_name(value: str) -> str:
    name = str(value).strip()
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"unsafe image_name: {value!r}")
    return name


def stored_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def existing_dataset_urls(splits_dir: Path) -> set[str]:
    urls = set()
    for split in ("train", "val", "test"):
        for row in read_rows(splits_dir / f"{split}.csv"):
            urls.update(value for value in (row.get("source_url"), row.get("image_url")) if value)
    return urls


def current_train_counts(splits_dir: Path) -> Counter[str]:
    return Counter(row["train_label"] for row in read_rows(splits_dir / "train.csv"))


def scan_plantclef(path: Path, existing_urls: set[str]) -> list[dict[str, object]]:
    lookup = {
        canonical_name(name): target.label
        for target in TARGETS
        for name in target.scientific_names
    }
    candidates = []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter=";")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"PlantCLEF metadata is missing columns: {sorted(missing)}")
        for row in tqdm(reader, desc="Scanning PlantCLEF metadata", unit=" rows"):
            label = lookup.get(canonical_name(row["species"]))
            if not label:
                continue
            candidate = {key: row.get(key, "") for key in CANDIDATE_COLUMNS}
            candidate.update(
                {
                    "target_label": label,
                    "image_name": validate_image_name(row["image_name"]),
                    "license_allowed": str(row["license"].lower() in ALLOWED_LICENSES).lower(),
                    "already_present": str(
                        row.get("url") in existing_urls
                        or row.get("references") in existing_urls
                        or row.get("image_backup_url") in existing_urls
                    ).lower(),
                }
            )
            candidates.append(candidate)
    return candidates


def balanced_shortlist(candidates: list[dict[str, object]]) -> list[dict[str, object]]:
    by_label = defaultdict(list)
    for row in candidates:
        if row["license_allowed"] == "true" and row["already_present"] == "false":
            by_label[str(row["target_label"])].append(row)

    shortlist = []
    targets = {target.label: target for target in TARGETS}
    for label, rows in by_label.items():
        target = targets[label]
        if target.maximum == 0:
            continue

        unique_observations = {}
        for row in sorted(rows, key=lambda item: (str(item["obs_id"]), str(item["image_name"]))):
            unique_observations.setdefault(str(row["obs_id"]), row)

        organ_queues = defaultdict(deque)
        for row in unique_observations.values():
            organ_queues[str(row["organ"] or "unknown")].append(row)

        rank = 1
        organs = sorted(organ_queues)
        while organs and rank <= target.maximum:
            remaining = []
            for organ in organs:
                if rank > target.maximum:
                    break
                queue = organ_queues[organ]
                if queue:
                    row = dict(queue.popleft())
                    row["shortlist_rank"] = rank
                    row["collection_status"] = "audit_required" if target.audit_gate else "ready"
                    shortlist.append(row)
                    rank += 1
                if queue:
                    remaining.append(organ)
            organs = remaining
    return sorted(shortlist, key=lambda row: (str(row["target_label"]), int(row["shortlist_rank"])))


def build_collection_plan(
    candidates: list[dict[str, object]],
    shortlist: list[dict[str, object]],
    train_counts: Counter[str],
) -> list[dict[str, object]]:
    candidate_counts = Counter(str(row["target_label"]) for row in candidates)
    observation_ids = defaultdict(set)
    licensed_observation_ids = defaultdict(set)
    shortlist_counts = Counter(str(row["target_label"]) for row in shortlist)
    for row in candidates:
        label = str(row["target_label"])
        observation_ids[label].add(str(row["obs_id"]))
        if row["license_allowed"] == "true" and row["already_present"] == "false":
            licensed_observation_ids[label].add(str(row["obs_id"]))

    return [
        {
            "target_label": target.label,
            "scientific_names": ";".join(target.scientific_names),
            "current_train_images": train_counts[target.label],
            "recommended_additions_min": target.minimum,
            "recommended_additions_max": target.maximum,
            "priority": target.priority,
            "audit_gate": str(target.audit_gate).lower(),
            "plantclef_images": candidate_counts[target.label],
            "plantclef_observations": len(observation_ids[target.label]),
            "licensed_new_observations": len(licensed_observation_ids[target.label]),
            "shortlisted_images": shortlist_counts[target.label],
            "next_action": next_action(target, shortlist_counts[target.label], candidate_counts[target.label]),
        }
        for target in TARGETS
    ]


def next_action(target: Target, shortlisted: int, candidates: int) -> str:
    if target.priority == "coverage_audit":
        return "coverage_available_no_collection_target" if candidates else "use_another_source"
    if target.audit_gate and shortlisted:
        return "audit_labels_before_download"
    if shortlisted:
        return "download_and_quality_audit"
    return "use_another_source"


def request_image(url: str) -> bytes:
    headers = {"User-Agent": "tunisia-plant-dataset/1.0"}
    for attempt in range(1, 9):
        try:
            response = requests.get(url, headers=headers, timeout=90)
            if response.status_code in {403, 429}:
                retry_after = response.headers.get("Retry-After")
                wait = int(retry_after) if retry_after and retry_after.isdigit() else min(600, 15 * 2 ** (attempt - 1))
                wait += random.randint(1, 10)
                tqdm.write(f"HTTP {response.status_code}; waiting {wait}s")
                time.sleep(wait)
                continue
            response.raise_for_status()
            return response.content
        except requests.RequestException as error:
            if attempt == 8:
                raise
            wait = min(300, attempt * 10) + random.randint(1, 5)
            tqdm.write(f"download error: {error}; waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError("image download failed")


def inspect_image(content: bytes) -> tuple[int, int, str]:
    try:
        with Image.open(BytesIO(content)) as image:
            image.verify()
        with Image.open(BytesIO(content)) as image:
            width, height = image.size
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError("download is not a valid image") from error
    if width < 256 or height < 256:
        raise ValueError(f"image is too small: {width}x{height}")
    return width, height, hashlib.sha256(content).hexdigest()


def download_shortlist(
    rows: list[dict[str, object]],
    destination: Path,
    output_dir: Path,
    classes: set[str] | None,
    per_class_limit: int | None,
    include_audit_gated: bool,
) -> None:
    if not rows:
        print("PlantCLEF shortlist is empty; nothing to download")
        return
    selected = []
    class_counts = Counter()
    for row in rows:
        label = str(row["target_label"])
        if classes and label not in classes:
            continue
        if row["collection_status"] == "audit_required" and not include_audit_gated:
            continue
        if per_class_limit is not None and class_counts[label] >= per_class_limit:
            continue
        selected.append(row)
        class_counts[label] += 1

    manifest_path = output_dir / "plantclef_download_manifest.csv"
    existing = {}
    if manifest_path.exists():
        existing = {
            (row.get("target_label", ""), row["image_name"]): row
            for row in read_rows(manifest_path)
        }

    for row in tqdm(selected, desc="Downloading PlantCLEF shortlist", unit=" images"):
        image_name = validate_image_name(str(row["image_name"]))
        label = str(row["target_label"])
        manifest_key = (label, image_name)
        existing_record = existing.get(manifest_key, {})
        if existing_record.get("download_status") in {"downloaded", "already_present"}:
            continue
        target_path = destination / label / image_name
        record = {**row, "local_path": stored_path(target_path)}
        try:
            if target_path.is_file():
                content = target_path.read_bytes()
                status = "already_present"
            else:
                content = request_image(str(row["image_backup_url"] or row["url"]))
                status = "downloaded"
            width, height, digest = inspect_image(content)
            if status == "downloaded":
                target_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = target_path.with_suffix(target_path.suffix + ".part")
                temporary.write_bytes(content)
                temporary.replace(target_path)
            record.update(
                {
                    "width": width,
                    "height": height,
                    "sha256": digest,
                    "download_status": status,
                    "rejection_reason": "",
                }
            )
        except (requests.RequestException, ValueError, OSError) as error:
            record.update(
                {
                    "width": "",
                    "height": "",
                    "sha256": "",
                    "download_status": "rejected",
                    "rejection_reason": str(error),
                }
            )
        existing[manifest_key] = record

    fieldnames = list(rows[0].keys()) + [
        "local_path",
        "width",
        "height",
        "sha256",
        "download_status",
        "rejection_reason",
    ]
    write_rows(manifest_path, list(existing.values()), fieldnames)
    statuses = Counter(row["download_status"] for row in existing.values())
    print(f"download manifest: {manifest_path}")
    print(f"download statuses: {dict(sorted(statuses.items()))}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and stage exact-taxon PlantCLEF candidates for R3 errors.")
    parser.add_argument("--plantclef-metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--download-root", type=Path, default=DEFAULT_DOWNLOAD_ROOT)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--classes", help="Comma-separated labels to download")
    parser.add_argument("--per-class-limit", type=int)
    parser.add_argument("--include-audit-gated", action="store_true")
    args = parser.parse_args()

    if not args.plantclef_metadata.is_file():
        raise FileNotFoundError(args.plantclef_metadata)
    if args.per_class_limit is not None and args.per_class_limit <= 0:
        raise ValueError("--per-class-limit must be positive")

    candidates = scan_plantclef(args.plantclef_metadata, existing_dataset_urls(args.splits_dir))
    shortlist = balanced_shortlist(candidates)
    plan = build_collection_plan(candidates, shortlist, current_train_counts(args.splits_dir))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "plantclef_candidates.csv", candidates, CANDIDATE_COLUMNS)
    shortlist_columns = CANDIDATE_COLUMNS + ["shortlist_rank", "collection_status"]
    write_rows(args.output_dir / "plantclef_shortlist.csv", shortlist, shortlist_columns)
    write_rows(args.output_dir / "collection_plan.csv", plan, list(plan[0]))

    summary = {
        "metadata_path": str(args.plantclef_metadata),
        "matched_images": len(candidates),
        "shortlisted_images": len(shortlist),
        "classes": plan,
        "policy": {
            "exact_scientific_names_only": True,
            "allowed_licenses": sorted(ALLOWED_LICENSES),
            "one_image_per_observation_in_shortlist": True,
            "new_images_are_staged_outside_frozen_splits": True,
            "aloe_vera_requires_label_audit_before_download": True,
        },
    }
    summary_path = args.output_dir / "plantclef_coverage.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"collection plan: {args.output_dir / 'collection_plan.csv'}")
    for row in plan:
        print(
            row["target_label"],
            f"matched={row['plantclef_images']}",
            f"licensed_observations={row['licensed_new_observations']}",
            f"shortlisted={row['shortlisted_images']}",
            f"next={row['next_action']}",
        )

    if args.download:
        classes = {value.strip() for value in args.classes.split(",") if value.strip()} if args.classes else None
        known_labels = {target.label for target in TARGETS}
        if classes and not classes <= known_labels:
            raise ValueError(f"unknown labels: {sorted(classes - known_labels)}")
        download_shortlist(
            shortlist,
            args.download_root,
            args.output_dir,
            classes,
            args.per_class_limit,
            args.include_audit_gated,
        )


if __name__ == "__main__":
    main()
