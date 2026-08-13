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
SOURCE_ROOT = ROOT / "detector-v1"
OUTPUT_ROOT = ROOT / "detector-v1-crop-specific"
SPLITS = ("train", "val", "test")
CLASSES = (
    "tomato_powdery_mildew",
    "tomato_early_blight",
    "tomato_late_blight",
    "tomato_leaf_spot",
    "olive_leaf_spot",
    "pepper_bacterial_spot",
    "pepper_leaf_spot",
    "pepper_powdery_mildew",
    "pepper_phytophthora_blight",
    "potato_early_blight",
    "potato_late_blight",
    "wheat_leaf_rust",
    "wheat_stem_rust",
    "wheat_stripe_rust",
    "wheat_septoria_leaf_blotch",
    "wheat_powdery_mildew",
    "wheat_fusarium_head_blight",
    "fig_leaf_spot",
    "fig_rust",
    "grape_leaf_spot",
    "grape_powdery_mildew",
    "grape_downy_mildew",
    "citrus_leaf_spot",
)
CLASS_IDS = {label: class_id for class_id, label in enumerate(CLASSES)}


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


def crop_specific_label(row: dict[str, str]) -> str:
    label = f"{row['crop']}_{row['label']}"
    if label not in CLASS_IDS:
        raise ValueError(f"unexpected crop-disease combination: {label}")
    return label


def transform_row(row: dict[str, str], current_sha256: str | None = None) -> dict[str, object]:
    generic_label = row["label"]
    generic_class_id = int(row["class_id"])
    label = crop_specific_label(row)
    output: dict[str, object] = {}
    for field, value in row.items():
        if field == "label":
            output[field] = label
        elif field == "class_id":
            output[field] = CLASS_IDS[label]
            output["generic_label"] = generic_label
            output["generic_class_id"] = generic_class_id
        elif field == "mapping_reason":
            output[field] = f"crop-specific detector class; {value}"
        elif field == "sha256" and current_sha256 is not None:
            output[field] = current_sha256
            output["source_sha256"] = value
        else:
            output[field] = value
    return output


def remap_annotation(text: str, old_class_id: int, new_class_id: int, path: Path) -> str:
    output = []
    for line_number, line in enumerate(text.splitlines(), 1):
        values = line.split()
        if not values:
            continue
        if len(values) != 5:
            raise ValueError(f"{path}:{line_number}: expected a YOLO bounding box")
        if int(values[0]) != old_class_id:
            raise ValueError(
                f"{path}:{line_number}: expected class {old_class_id}, found {values[0]}"
            )
        output.append(" ".join((str(new_class_id), *values[1:])))
    if not output:
        raise ValueError(f"empty annotation: {path}")
    return "\n".join(output) + "\n"


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def transform_distribution(source_root: Path, output_root: Path) -> None:
    rows, _ = read_csv(source_root / "original_class_distribution.csv")
    output = []
    for row in rows:
        label = crop_specific_label(row)
        output.append(
            {
                "crop": row["crop"],
                "original_label": row["original_label"],
                "label": label,
                "class_id": CLASS_IDS[label],
                "generic_label": row["label"],
                "images": row["images"],
                "boxes": row["boxes"],
            }
        )
    fields = ["crop", "original_label", "label", "class_id", "generic_label", "images", "boxes"]
    write_csv(output_root / "original_class_distribution.csv", output, fields)


def transform_mapping(source_root: Path, output_root: Path) -> int:
    rows, _ = read_csv(source_root / "label_mapping.csv")
    output = []
    for row in rows:
        label = crop_specific_label(row)
        output.append(
            {
                "dataset": row["dataset"],
                "crop": row["crop"],
                "original_label": row["original_label"],
                "label": label,
                "class_id": CLASS_IDS[label],
                "generic_label": row["label"],
                "generic_class_id": row["class_id"],
                "mapping_reason": f"crop-specific detector class; {row['mapping_reason']}",
            }
        )
    fields = [
        "dataset",
        "crop",
        "original_label",
        "label",
        "class_id",
        "generic_label",
        "generic_class_id",
        "mapping_reason",
    ]
    write_csv(output_root / "label_mapping.csv", output, fields)
    return len(output)


def transform_rejected(source_root: Path, output_root: Path) -> int:
    rows, fields = read_csv(source_root / "rejected.csv")
    output = []
    for row in rows:
        label = crop_specific_label(row)
        output.append({**row, "label": label, "generic_label": row["label"]})
    if "generic_label" not in fields:
        fields.insert(fields.index("label") + 1, "generic_label")
    write_csv(output_root / "rejected.csv", output, fields)
    return len(output)


def remap_path(value: str, source_name: str, output_name: str) -> str:
    path = Path(value)
    if path.parts and path.parts[0] == source_name:
        path = Path(output_name, *path.parts[1:])
    return path.as_posix()


def transform_duplicate_audit(
    source_root: Path,
    output_root: Path,
    labels_by_filename: dict[str, str],
) -> list[dict[str, object]]:
    rows, fields = read_csv(source_root / "duplicate_audit" / "duplicate_pairs.csv")
    output = []
    images_by_label_method: dict[tuple[str, str], set[str]] = defaultdict(set)
    groups_by_label_method: dict[tuple[str, str], set[str]] = defaultdict(set)
    combined_images: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        left_label = labels_by_filename[Path(row["left_path"]).name]
        right_label = labels_by_filename[Path(row["right_path"]).name]
        transformed: dict[str, object] = {
            **row,
            "left_path": remap_path(row["left_path"], source_root.name, output_root.name),
            "left_classes": left_label,
            "right_path": remap_path(row["right_path"], source_root.name, output_root.name),
            "right_classes": right_label,
            "class_conflict": left_label != right_label,
        }
        output.append(transformed)
        method = row["method"]
        for label, path in ((left_label, row["left_path"]), (right_label, row["right_path"])):
            groups_by_label_method[label, method].add(row["group_id"])
            images_by_label_method[label, method].add(Path(path).name)
            combined_images[label].add(Path(path).name)

    audit_root = output_root / "duplicate_audit"
    write_csv(audit_root / "duplicate_pairs.csv", output, fields)
    summary = []
    for label in CLASSES:
        summary.append(
            {
                "dataset": output_root.name,
                "class": label,
                "exact_groups": len(groups_by_label_method[label, "exact"]),
                "exact_images": len(images_by_label_method[label, "exact"]),
                "perceptual_groups": len(groups_by_label_method[label, "perceptual"]),
                "perceptual_images": len(images_by_label_method[label, "perceptual"]),
                "embedding_groups": len(groups_by_label_method[label, "embedding"]),
                "embedding_images": len(images_by_label_method[label, "embedding"]),
                "combined_duplicate_images": len(combined_images[label]),
            }
        )
    write_csv(audit_root / "duplicate_summary_by_class.csv", summary, list(summary[0]))
    return output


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


def build_leakage_audit(
    rows: list[dict[str, object]],
    duplicate_pairs: list[dict[str, object]],
    source_audit: dict[str, object],
) -> dict[str, object]:
    split_by_filename = {
        Path(str(row["split_image_path"])).name: str(row["split"])
        for row in rows
    }
    roboflow_locations: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        key = roboflow_group(row)
        if key:
            roboflow_locations[key].add(str(row["split"]))
    visual_leaks = Counter()
    for pair in duplicate_pairs:
        left = split_by_filename[Path(str(pair["left_path"])).name]
        right = split_by_filename[Path(str(pair["right_path"])).name]
        if left != right:
            visual_leaks[str(pair["method"])] += 1
    expected = set(CLASSES)
    coverage = {
        split: {str(row["label"]) for row in rows if row["split"] == split}
        for split in SPLITS
    }
    checks = {
        "cross_split_sha256": cross_split_values(rows, "sha256"),
        "cross_split_source_groups": cross_split_values(rows, "source_group"),
        "cross_split_brain_groups": cross_split_values(rows, "brain_group_id"),
        "cross_split_roboflow_augmentation_groups": sum(
            len(splits) > 1 for splits in roboflow_locations.values()
        ),
        "cross_split_leakage_group_ids": cross_split_values(rows, "leakage_group_id"),
        "cross_split_visual_pairs": dict(sorted(visual_leaks.items())),
        "missing_classes": {
            split: sorted(expected - labels)
            for split, labels in coverage.items()
            if labels != expected
        },
    }
    scalar_failure = any(
        value
        for key, value in checks.items()
        if key not in {"cross_split_visual_pairs", "missing_classes"}
    )
    passed = not scalar_failure and not visual_leaks and not checks["missing_classes"]
    return {
        **source_audit,
        "passed": passed,
        "checks": checks,
        "taxonomy": "crop-specific disease classes",
        "classes": len(CLASSES),
        "split_assignments": "preserved from detector-v1",
    }


def validate_build(
    source_root: Path,
    output_root: Path,
    source_split_ids: dict[str, set[str]],
) -> None:
    observed = set()
    for split in SPLITS:
        rows, _ = read_csv(output_root / "splits" / "manifests" / f"{split}.csv")
        if {row["sample_id"] for row in rows} != source_split_ids[split]:
            raise RuntimeError(f"{split} assignments changed")
        for row in rows:
            image_path = output_root / row["split_image_path"]
            label_path = output_root / row["split_label_path"]
            if not image_path.is_file() or not label_path.is_file():
                raise FileNotFoundError(f"missing split pair: {image_path}, {label_path}")
            class_id = int(row["class_id"])
            if CLASSES[class_id] != row["label"]:
                raise ValueError(f"invalid class metadata: {row['sample_id']}")
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if int(line.split()[0]) != class_id:
                    raise ValueError(f"invalid annotation class: {label_path}")
            observed.add(row["label"])
    if observed != set(CLASSES):
        raise RuntimeError(f"missing output classes: {set(CLASSES) - observed}")
    if source_root.resolve() == output_root.resolve():
        raise RuntimeError("source and output roots must differ")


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
        changed_hashes = 0
        for row in source_manifest:
            image_source = source_root / row["image_path"]
            label_source = source_root / row["label_path"]
            current_sha256 = file_sha256(image_source)
            changed_hashes += current_sha256 != row["sha256"]
            transformed = transform_row(row, current_sha256)
            label = str(transformed["label"])
            image_output = building / row["image_path"]
            label_output = building / row["label_path"]
            link_or_copy(image_source, image_output)
            label_output.write_text(
                remap_annotation(
                    label_source.read_text(encoding="utf-8"),
                    int(row["class_id"]),
                    CLASS_IDS[label],
                    label_source,
                ),
                encoding="utf-8",
            )
            transformed_manifest.append(transformed)
            transformed_by_id[row["sample_id"]] = transformed

        write_csv(building / "manifest.csv", transformed_manifest, list(transformed_manifest[0]))
        labels_by_filename = {
            Path(str(row["image_path"])).name: str(row["label"])
            for row in transformed_manifest
        }
        duplicate_pairs = transform_duplicate_audit(source_root, building, labels_by_filename)
        transform_distribution(source_root, building)
        source_mappings = transform_mapping(source_root, building)
        rejected = transform_rejected(source_root, building)

        source_split_ids: dict[str, set[str]] = {}
        split_rows: dict[str, list[dict[str, object]]] = {}
        split_summary = Counter()
        all_split_rows = []
        for split in SPLITS:
            rows, _ = read_csv(source_root / "splits" / "manifests" / f"{split}.csv")
            source_split_ids[split] = {row["sample_id"] for row in rows}
            transformed_rows = []
            for row in rows:
                base = transformed_by_id[row["sample_id"]]
                transformed = {
                    **base,
                    "split": row["split"],
                    "split_policy": row["split_policy"],
                    "leakage_group_id": row["leakage_group_id"],
                    "split_image_path": row["split_image_path"],
                    "split_label_path": row["split_label_path"],
                }
                transformed_rows.append(transformed)
                all_split_rows.append(transformed)
                split_summary[split, transformed["label"], "images"] += 1
                split_summary[split, transformed["label"], "boxes"] += int(
                    transformed["box_count"]
                )
                image_source = building / str(transformed["image_path"])
                label_source = building / str(transformed["label_path"])
                link_or_copy(image_source, building / row["split_image_path"])
                link_or_copy(label_source, building / row["split_label_path"])
            split_rows[split] = transformed_rows
            write_csv(
                building / "splits" / "manifests" / f"{split}.csv",
                transformed_rows,
                list(transformed_rows[0]),
            )

        distribution_images = Counter(str(row["label"]) for row in transformed_manifest)
        distribution_boxes = Counter()
        for row in transformed_manifest:
            distribution_boxes[str(row["label"])] += int(row["box_count"])
        class_distribution = [
            {
                "class_id": CLASS_IDS[label],
                "label": label,
                "images": distribution_images[label],
                "boxes": distribution_boxes[label],
            }
            for label in CLASSES
        ]
        write_csv(
            building / "class_distribution.csv",
            class_distribution,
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
        write_csv(
            building / "splits" / "leakage_groups.csv",
            group_rows,
            list(group_rows[0]),
        )

        source_audit = json.loads(
            (source_root / "splits" / "leakage_audit.json").read_text(encoding="utf-8")
        )
        audit = build_leakage_audit(all_split_rows, duplicate_pairs, source_audit)
        if not audit["passed"]:
            raise RuntimeError(f"leakage audit failed: {audit['checks']}")
        (building / "splits" / "leakage_audit.json").write_text(
            json.dumps(audit, indent=2) + "\n",
            encoding="utf-8",
        )
        split_hashes = {
            split: hashlib.sha256(
                "".join(
                    f"{row['sample_id']}\0{row['sha256']}\0{row['leakage_group_id']}\n"
                    for row in sorted(split_rows[split], key=lambda item: str(item["sample_id"]))
                ).encode()
            ).hexdigest()
            for split in SPLITS
        }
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
            "taxonomy": "crop-specific disease classes",
            "classes": len(CLASSES),
            "images": len(transformed_manifest),
            "boxes": sum(distribution_boxes.values()),
            "source_mappings": source_mappings,
            "rejected": rejected,
            "image_hashes_changed_from_source_manifest": changed_hashes,
            "split_assignments": "preserved from detector-v1",
            "class_distribution": class_distribution,
        }
        (building / "build_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )

        validate_build(source_root, building, source_split_ids)
        building.replace(output_root)
    except Exception:
        shutil.rmtree(building, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Build crop-specific classes from detector-v1.")
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    rows, _ = read_csv(args.source_root / "manifest.csv")
    distribution = Counter(crop_specific_label(row) for row in rows)
    print(f"classes={len(distribution)}, images={len(rows)}")
    for label in CLASSES:
        print(f"{CLASS_IDS[label]:2d} {label:36s} images={distribution[label]:5d}")
    if not args.apply:
        print("dry run only; pass --apply to build")
        return
    build(args.source_root.resolve(), args.output_root.resolve())
    print(f"build complete: {args.output_root.resolve()}")


if __name__ == "__main__":
    main()
