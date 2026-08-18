from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "detector-v1-crop-specific"
OUTPUT_ROOT = ROOT / "detector-v1-disease-centric"
SPLITS = ("train", "val", "test")
CLASSES = (
    "powdery_mildew",
    "early_blight",
    "late_blight",
    "leaf_spot",
    "bacterial_leaf_spot",
    "phytophthora_blight",
    "leaf_rust",
    "stem_rust",
    "stripe_rust",
    "septoria_leaf_blotch",
    "fusarium_head_blight",
    "downy_mildew",
)
CLASS_IDS = {label: class_id for class_id, label in enumerate(CLASSES)}
CLASS_MAP = {
    "tomato_powdery_mildew": "powdery_mildew",
    "tomato_early_blight": "early_blight",
    "tomato_late_blight": "late_blight",
    "tomato_leaf_spot": "leaf_spot",
    "olive_leaf_spot": "leaf_spot",
    "pepper_bacterial_spot": "bacterial_leaf_spot",
    "pepper_leaf_spot": "leaf_spot",
    "pepper_powdery_mildew": "powdery_mildew",
    "pepper_phytophthora_blight": "phytophthora_blight",
    "potato_early_blight": "early_blight",
    "potato_late_blight": "late_blight",
    "wheat_leaf_rust": "leaf_rust",
    "wheat_stem_rust": "stem_rust",
    "wheat_stripe_rust": "stripe_rust",
    "wheat_septoria_leaf_blotch": "septoria_leaf_blotch",
    "wheat_powdery_mildew": "powdery_mildew",
    "wheat_fusarium_head_blight": "fusarium_head_blight",
    "fig_leaf_spot": "leaf_spot",
    "fig_rust": "leaf_rust",
    "grape_leaf_spot": "leaf_spot",
    "grape_powdery_mildew": "powdery_mildew",
    "grape_downy_mildew": "downy_mildew",
    "citrus_leaf_spot": "leaf_spot",
}
SOURCE_CLASSES = tuple(CLASS_MAP)


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def remap_annotation(text: str, path: Path, expected_class_id: int | None = None) -> str:
    output = []
    for line_number, line in enumerate(text.splitlines(), 1):
        values = line.split()
        if not values:
            continue
        if len(values) != 5:
            raise ValueError(f"{path}:{line_number}: expected a YOLO bounding box")
        old_class_id = int(values[0])
        if not 0 <= old_class_id < len(SOURCE_CLASSES):
            raise ValueError(f"{path}:{line_number}: invalid source class {old_class_id}")
        if expected_class_id is not None and old_class_id != expected_class_id:
            raise ValueError(
                f"{path}:{line_number}: expected source class {expected_class_id}, "
                f"found {old_class_id}"
            )
        source_label = SOURCE_CLASSES[old_class_id]
        output.append(
            " ".join((str(CLASS_IDS[CLASS_MAP[source_label]]), *values[1:]))
        )
    if not output:
        raise ValueError(f"empty annotation: {path}")
    return "\n".join(output) + "\n"


def transform_row(row: dict[str, str]) -> dict[str, object]:
    source_label = row["label"]
    source_class_id = int(row["class_id"])
    if not 0 <= source_class_id < len(SOURCE_CLASSES) or SOURCE_CLASSES[source_class_id] != source_label:
        raise ValueError(f"invalid source class metadata: {row['sample_id']}")
    label = CLASS_MAP[source_label]
    return {
        **row,
        "label": label,
        "class_id": CLASS_IDS[label],
        "generic_label": label,
        "generic_class_id": CLASS_IDS[label],
        "mapping_reason": f"disease-centric merge from {source_label}; {row['mapping_reason']}",
        "source_detector_label": source_label,
        "source_detector_class_id": source_class_id,
        "source_generic_label": row["generic_label"],
        "source_generic_class_id": row["generic_class_id"],
    }


def field_values(row: dict[str, object], field: str) -> list[str]:
    return [value for value in str(row.get(field, "")).split("|") if value]


def cross_split_values(rows: list[dict[str, object]], field: str) -> int:
    locations: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for value in field_values(row, field):
            locations[value].add(str(row["split"]))
    return sum(len(splits) > 1 for splits in locations.values())


def roboflow_group(row: dict[str, object]) -> str:
    filename = Path(str(row.get("source_image", ""))).name
    parts = re.split(r"\.rf\.", filename, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return ""
    stem = re.sub(r"_(?:jpe?g|png)$", "", parts[0], flags=re.IGNORECASE)
    return f"{row.get('source_dataset', '')}:{stem.casefold()}"


def split_hash(rows: list[dict[str, object]]) -> str:
    payload = "".join(
        f"{row['sample_id']}\0{row['sha256']}\0{row['leakage_group_id']}\n"
        for row in sorted(rows, key=lambda item: str(item["sample_id"]))
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def transform_duplicate_audit(
    source_root: Path,
    output_root: Path,
    labels_by_filename: dict[str, str],
) -> list[dict[str, object]]:
    rows, fields = read_csv(source_root / "duplicate_audit" / "duplicate_pairs.csv")
    output = []
    images_by_class_method: dict[tuple[str, str], set[str]] = defaultdict(set)
    groups_by_class_method: dict[tuple[str, str], set[str]] = defaultdict(set)
    combined_images: dict[str, set[str]] = defaultdict(set)
    dataset_name = output_root.name.removesuffix(".building")
    for row in rows:
        left_name = Path(row["left_path"]).name
        right_name = Path(row["right_path"]).name
        left_label = labels_by_filename[left_name]
        right_label = labels_by_filename[right_name]
        transformed = {
            **row,
            "left_path": f"{dataset_name}/images/{left_name}",
            "left_classes": left_label,
            "right_path": f"{dataset_name}/images/{right_name}",
            "right_classes": right_label,
            "class_conflict": left_label != right_label,
        }
        output.append(transformed)
        method = row["method"]
        for label, name in ((left_label, left_name), (right_label, right_name)):
            images_by_class_method[label, method].add(name)
            groups_by_class_method[label, method].add(row["group_id"])
            combined_images[label].add(name)

    audit_root = output_root / "duplicate_audit"
    write_csv(audit_root / "duplicate_pairs.csv", output, fields)
    summary = [
        {
            "dataset": dataset_name,
            "class": label,
            "exact_groups": len(groups_by_class_method[label, "exact"]),
            "exact_images": len(images_by_class_method[label, "exact"]),
            "perceptual_groups": len(groups_by_class_method[label, "perceptual"]),
            "perceptual_images": len(images_by_class_method[label, "perceptual"]),
            "embedding_groups": len(groups_by_class_method[label, "embedding"]),
            "embedding_images": len(images_by_class_method[label, "embedding"]),
            "combined_duplicate_images": len(combined_images[label]),
        }
        for label in CLASSES
    ]
    write_csv(audit_root / "duplicate_summary_by_class.csv", summary, list(summary[0]))
    return output


def build_leakage_audit(
    rows: list[dict[str, object]],
    duplicate_pairs: list[dict[str, object]],
    source_split_ids: dict[str, set[str]],
    output_split_ids: dict[str, set[str]],
    source_name: str,
) -> dict[str, object]:
    split_by_filename = {
        Path(str(row["split_image_path"])).name: str(row["split"])
        for row in rows
    }
    roboflow_locations: dict[str, set[str]] = defaultdict(set)
    sample_locations: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        sample_locations[str(row["sample_id"])].add(str(row["split"]))
        key = roboflow_group(row)
        if key:
            roboflow_locations[key].add(str(row["split"]))
    visual_leaks = Counter()
    for pair in duplicate_pairs:
        left = split_by_filename[Path(str(pair["left_path"])).name]
        right = split_by_filename[Path(str(pair["right_path"])).name]
        if left != right:
            visual_leaks[str(pair["method"])] += 1
    coverage = {
        split: {str(row["label"]) for row in rows if row["split"] == split}
        for split in SPLITS
    }
    checks = {
        "split_assignment_changes": sum(
            source_split_ids[split] != output_split_ids[split] for split in SPLITS
        ),
        "cross_split_sample_ids": sum(len(parts) > 1 for parts in sample_locations.values()),
        "cross_split_sha256": cross_split_values(rows, "sha256"),
        "cross_split_source_groups": cross_split_values(rows, "source_group"),
        "cross_split_brain_groups": cross_split_values(rows, "brain_group_id"),
        "cross_split_roboflow_augmentation_groups": sum(
            len(parts) > 1 for parts in roboflow_locations.values()
        ),
        "cross_split_leakage_group_ids": cross_split_values(rows, "leakage_group_id"),
        "cross_split_visual_pairs": dict(sorted(visual_leaks.items())),
        "missing_classes": {
            split: sorted(set(CLASSES) - labels)
            for split, labels in coverage.items()
            if labels != set(CLASSES)
        },
    }
    scalar_failure = any(
        value
        for key, value in checks.items()
        if key not in {"cross_split_visual_pairs", "missing_classes"}
    )
    return {
        "passed": not scalar_failure and not visual_leaks and not checks["missing_classes"],
        "checks": checks,
        "images": {split: len(output_split_ids[split]) for split in SPLITS},
        "taxonomy": "disease-centric classes aligned with m.xlsx",
        "classes": len(CLASSES),
        "split_assignments": f"preserved from {source_name}",
        "duplicate_evidence": "reused because output images are byte-identical hard links or copies",
    }


def transform_mapping(source_root: Path, output_root: Path) -> int:
    rows, _ = read_csv(source_root / "label_mapping.csv")
    output = []
    for row in rows:
        source_label = row["label"]
        label = CLASS_MAP[source_label]
        output.append(
            {
                "dataset": row["dataset"],
                "crop": row["crop"],
                "original_label": row["original_label"],
                "label": label,
                "class_id": CLASS_IDS[label],
                "source_detector_label": source_label,
                "source_detector_class_id": row["class_id"],
                "source_generic_label": row["generic_label"],
                "source_generic_class_id": row["generic_class_id"],
                "mapping_reason": f"disease-centric merge from {source_label}; {row['mapping_reason']}",
            }
        )
    write_csv(output_root / "label_mapping.csv", output, list(output[0]))
    return len(output)


def transform_original_distribution(source_root: Path, output_root: Path) -> None:
    rows, _ = read_csv(source_root / "original_class_distribution.csv")
    output = []
    for row in rows:
        source_label = row["label"]
        label = CLASS_MAP[source_label]
        output.append(
            {
                "crop": row["crop"],
                "original_label": row["original_label"],
                "label": label,
                "class_id": CLASS_IDS[label],
                "source_detector_label": source_label,
                "source_detector_class_id": row["class_id"],
                "images": row["images"],
                "boxes": row["boxes"],
            }
        )
    write_csv(output_root / "original_class_distribution.csv", output, list(output[0]))


def build(source_root: Path, output_root: Path) -> None:
    if source_root.resolve() == output_root.resolve():
        raise ValueError("refusing to overwrite the source dataset")
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite existing {output_root}")
    building = output_root.with_name(output_root.name + ".building")
    if building.exists():
        raise FileExistsError(f"remove stale build directory: {building}")
    (building / "images").mkdir(parents=True)
    (building / "labels").mkdir()
    for split in SPLITS:
        (building / "splits" / "images" / split).mkdir(parents=True)
        (building / "splits" / "labels" / split).mkdir(parents=True)
    (building / "splits" / "manifests").mkdir()

    try:
        source_manifest, _ = read_csv(source_root / "manifest.csv")
        transformed_manifest = []
        transformed_by_id: dict[str, dict[str, object]] = {}
        for row in source_manifest:
            image_source = source_root / row["image_path"]
            label_source = source_root / row["label_path"]
            if file_sha256(image_source) != row["sha256"]:
                raise ValueError(f"image hash changed: {image_source}")
            transformed = transform_row(row)
            image_output = building / row["image_path"]
            label_output = building / row["label_path"]
            link_or_copy(image_source, image_output)
            remapped = remap_annotation(
                label_source.read_text(encoding="utf-8"),
                label_source,
                int(row["class_id"]),
            )
            if len(remapped.splitlines()) != int(row["box_count"]):
                raise ValueError(f"box count changed: {label_source}")
            label_output.write_text(remapped, encoding="utf-8")
            transformed_manifest.append(transformed)
            transformed_by_id[row["sample_id"]] = transformed
        write_csv(building / "manifest.csv", transformed_manifest, list(transformed_manifest[0]))

        labels_by_filename = {
            Path(str(row["image_path"])).name: str(row["label"])
            for row in transformed_manifest
        }
        duplicate_pairs = transform_duplicate_audit(source_root, building, labels_by_filename)
        transform_original_distribution(source_root, building)
        source_mappings = transform_mapping(source_root, building)

        rejected, rejected_fields = read_csv(source_root / "rejected.csv")
        write_csv(building / "rejected.csv", rejected, rejected_fields)

        source_split_ids: dict[str, set[str]] = {}
        output_split_ids: dict[str, set[str]] = {}
        split_rows: dict[str, list[dict[str, object]]] = {}
        all_split_rows = []
        split_summary = Counter()
        for split in SPLITS:
            rows, _ = read_csv(source_root / "splits" / "manifests" / f"{split}.csv")
            source_split_ids[split] = {row["sample_id"] for row in rows}
            transformed_rows = []
            for row in rows:
                transformed = {
                    **transformed_by_id[row["sample_id"]],
                    "split": split,
                    "split_policy": row["split_policy"],
                    "leakage_group_id": row["leakage_group_id"],
                    "split_image_path": row["split_image_path"],
                    "split_label_path": row["split_label_path"],
                }
                transformed_rows.append(transformed)
                all_split_rows.append(transformed)
                split_summary[split, transformed["label"], "images"] += 1
                split_summary[split, transformed["label"], "boxes"] += int(transformed["box_count"])
                link_or_copy(
                    building / str(transformed["image_path"]),
                    building / str(transformed["split_image_path"]),
                )
                link_or_copy(
                    building / str(transformed["label_path"]),
                    building / str(transformed["split_label_path"]),
                )
            split_rows[split] = transformed_rows
            output_split_ids[split] = {str(row["sample_id"]) for row in transformed_rows}
            write_csv(
                building / "splits" / "manifests" / f"{split}.csv",
                transformed_rows,
                list(transformed_rows[0]),
            )

        if set().union(*output_split_ids.values()) != set(transformed_by_id):
            raise RuntimeError("split manifests do not cover the full dataset exactly once")

        image_counts = Counter(str(row["label"]) for row in transformed_manifest)
        box_counts = Counter()
        for row in transformed_manifest:
            box_counts[str(row["label"])] += int(row["box_count"])
        distribution = [
            {
                "class_id": CLASS_IDS[label],
                "label": label,
                "images": image_counts[label],
                "boxes": box_counts[label],
            }
            for label in CLASSES
        ]
        write_csv(
            building / "class_distribution.csv",
            distribution,
            ["class_id", "label", "images", "boxes"],
        )
        split_distribution = [
            {
                "split": split,
                "class_id": CLASS_IDS[label],
                "label": label,
                "images": split_summary[split, label, "images"],
                "boxes": split_summary[split, label, "boxes"],
            }
            for split in SPLITS
            for label in CLASSES
        ]
        write_csv(
            building / "splits" / "split_summary.csv",
            split_distribution,
            ["split", "class_id", "label", "images", "boxes"],
        )

        source_groups, _ = read_csv(source_root / "splits" / "leakage_groups.csv")
        labels_by_group: dict[str, set[str]] = defaultdict(set)
        for row in all_split_rows:
            labels_by_group[str(row["leakage_group_id"])].add(str(row["label"]))
        group_rows = [
            {**row, "labels": "|".join(sorted(labels_by_group[row["leakage_group_id"]]))}
            for row in source_groups
        ]
        write_csv(building / "splits" / "leakage_groups.csv", group_rows, list(group_rows[0]))

        audit = build_leakage_audit(
            all_split_rows,
            duplicate_pairs,
            source_split_ids,
            output_split_ids,
            source_root.name,
        )
        if not audit["passed"]:
            raise RuntimeError(f"leakage audit failed: {audit['checks']}")
        (building / "splits" / "leakage_audit.json").write_text(
            json.dumps(audit, indent=2) + "\n",
            encoding="utf-8",
        )

        split_hashes = {split: split_hash(rows) for split, rows in split_rows.items()}
        source_hashes = json.loads(
            (source_root / "splits" / "split_hashes.json").read_text(encoding="utf-8")
        )
        if split_hashes != source_hashes:
            raise RuntimeError("frozen split hashes changed")
        (building / "splits" / "split_hashes.json").write_text(
            json.dumps(split_hashes, indent=2) + "\n",
            encoding="utf-8",
        )
        (building / "splits" / "data.yaml").write_text(
            "\n".join(
                [
                    "train: images/train",
                    "val: images/val",
                    "test: images/test",
                    "names:",
                    *(f"  {CLASS_IDS[label]}: {label}" for label in CLASSES),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (building / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
        summary = {
            "version": output_root.name,
            "source_version": source_root.name,
            "status": "split",
            "taxonomy": "disease-centric classes aligned with m.xlsx",
            "classes": len(CLASSES),
            "images": len(transformed_manifest),
            "boxes": sum(box_counts.values()),
            "source_mappings": source_mappings,
            "split_assignments": f"preserved from {source_root.name}",
            "class_distribution": distribution,
        }
        (building / "build_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
        building.replace(output_root)
    except Exception:
        shutil.rmtree(building, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Build disease-centric classes from detector-v1.")
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    rows, _ = read_csv(args.source_root / "manifest.csv")
    distribution = Counter(CLASS_MAP[row["label"]] for row in rows)
    print(f"classes={len(distribution)}, images={len(rows)}")
    for label in CLASSES:
        print(f"{CLASS_IDS[label]:2d} {label:28s} images={distribution[label]:5d}")
    if not args.apply:
        print("dry run only; pass --apply to build")
        return
    build(args.source_root.resolve(), args.output_root.resolve())
    print(f"build complete: {args.output_root.resolve()}")


if __name__ == "__main__":
    main()
