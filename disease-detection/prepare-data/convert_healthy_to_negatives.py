from __future__ import annotations

import csv
import hashlib
import os
import re
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "disease-dataset"


def is_healthy_class_name(name: str) -> bool:
    return re.search(r"(?<![a-z])healthy(?![a-z])", name.casefold()) is not None


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_atomic(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def remap_lines(
    path: Path,
    healthy_ids: set[int],
    id_map: dict[int, int],
) -> tuple[list[str], list[int]]:
    lines = []
    class_ids = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        values = line.split()
        if not values:
            continue
        old_id = int(values[0])
        if old_id in healthy_ids:
            continue
        if old_id not in id_map:
            raise ValueError(f"{path}:{line_number}: invalid class ID {old_id}")
        new_id = id_map[old_id]
        lines.append(f"{new_id} {' '.join(values[1:])}")
        class_ids.append(new_id)
    return lines, class_ids


def has_explicit_healthy_annotation(path: Path, healthy_ids: set[int]) -> bool:
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        values = line.split()
        if not values:
            continue
        try:
            class_id = int(values[0])
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: invalid class ID {values[0]}") from error
        if class_id in healthy_ids:
            return True
    return False


def main() -> None:
    total_negatives = 0
    total_removed_boxes = 0
    for dataset_root in sorted(path for path in ROOT.iterdir() if path.is_dir()):
        manifest_path = dataset_root / "manifest.csv"
        classes_path = dataset_root / "classes.txt"
        if not manifest_path.is_file() or not classes_path.is_file():
            continue

        classes = classes_path.read_text(encoding="utf-8").splitlines()
        healthy_ids = {
            index for index, name in enumerate(classes) if is_healthy_class_name(name)
        }
        if not healthy_ids:
            continue
        remaining_classes = [name for index, name in enumerate(classes) if index not in healthy_ids]
        id_map = {
            old_id: remaining_classes.index(name)
            for old_id, name in enumerate(classes)
            if old_id not in healthy_ids
        }

        with manifest_path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            fields = list(reader.fieldnames or [])
            rows = list(reader)
        if "is_negative" not in fields:
            fields.append("is_negative")
        if "negative_provenance" not in fields:
            fields.append("negative_provenance")

        for row in rows:
            label = dataset_root / row["label_path"]
            new_lines, _ = remap_lines(label, healthy_ids, id_map)
            if not new_lines and not has_explicit_healthy_annotation(label, healthy_ids):
                raise ValueError(
                    f"{label}: empty annotation is not proof of a healthy image"
                )

        cleanup = []
        dataset_negatives = 0
        dataset_removed_boxes = 0
        for row in rows:
            old_image = dataset_root / row["image_path"]
            old_label = dataset_root / row["label_path"]
            old_lines = [line for line in old_label.read_text(encoding="utf-8").splitlines() if line.strip()]
            new_lines, new_ids = remap_lines(old_label, healthy_ids, id_map)
            dataset_removed_boxes += len(old_lines) - len(new_lines)
            names = list(dict.fromkeys(remaining_classes[class_id] for class_id in new_ids))
            is_negative = not names
            current_storage = row.get("storage_class") or row.get("target_class", "")
            storage = "" if is_negative else current_storage if current_storage in names else names[0]
            folder = "negatives" if is_negative else storage
            filename = (
                f"negative_{row['sha256'][:16]}{old_image.suffix.lower()}"
                if is_negative
                else old_image.name
            )
            image_relative = Path(folder) / "images" / filename
            label_relative = Path(folder) / "labels" / f"{Path(filename).stem}.txt"
            new_image = dataset_root / image_relative
            new_label = dataset_root / label_relative
            new_image.parent.mkdir(parents=True, exist_ok=True)
            new_label.parent.mkdir(parents=True, exist_ok=True)

            if new_image != old_image:
                if new_image.exists() and digest(new_image) != row["sha256"]:
                    raise ValueError(f"destination collision: {new_image}")
                if not new_image.exists():
                    shutil.copy2(old_image, new_image)
                cleanup.append(old_image)
            write_atomic(new_label, "\n".join(new_lines) + ("\n" if new_lines else ""))
            if new_label != old_label:
                cleanup.append(old_label)

            polygon_field = row.get("polygon_label_path", "")
            if polygon_field:
                old_polygon = dataset_root / polygon_field
                polygon_lines, _ = remap_lines(old_polygon, healthy_ids, id_map)
                polygon_relative = Path(folder) / "polygon-labels" / f"{Path(filename).stem}.txt"
                new_polygon = dataset_root / polygon_relative
                new_polygon.parent.mkdir(parents=True, exist_ok=True)
                write_atomic(
                    new_polygon,
                    "\n".join(polygon_lines) + ("\n" if polygon_lines else ""),
                )
                row["polygon_label_path"] = polygon_relative.as_posix()
                if new_polygon != old_polygon:
                    cleanup.append(old_polygon)

            row["image_path"] = image_relative.as_posix()
            row["label_path"] = label_relative.as_posix()
            row["box_count"] = str(len(new_lines))
            row["is_negative"] = str(is_negative)
            row["negative_provenance"] = (
                "explicit healthy class annotation" if is_negative else ""
            )
            for field in ("target_class", "target_classes"):
                if field in row:
                    row[field] = "|".join(names)
            if "storage_class" in row:
                row["storage_class"] = storage
            if is_negative:
                dataset_negatives += 1

        write_atomic(classes_path, "\n".join(remaining_classes) + "\n")
        temporary_manifest = manifest_path.with_suffix(".csv.tmp")
        with temporary_manifest.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_manifest, manifest_path)

        for path in cleanup:
            if path.exists():
                path.unlink()
        for directory in sorted(
            dataset_root.rglob("*"), key=lambda path: len(path.parts), reverse=True
        ):
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()

        total_negatives += dataset_negatives
        total_removed_boxes += dataset_removed_boxes
        print(
            f"{dataset_root.name}: removed {dataset_removed_boxes} healthy boxes; "
            f"kept {dataset_negatives} negative images"
        )

    print(f"total: removed {total_removed_boxes} healthy boxes; kept {total_negatives} negatives")


if __name__ == "__main__":
    main()
