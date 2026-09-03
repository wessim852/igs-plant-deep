from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from PIL import Image
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLITS = ROOT / "detector-v1-disease-centric-clean" / "splits"
DEFAULT_OUTPUT = ROOT / "detector-v1-disease-centric-clean" / "object-centric"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for line_number, line in enumerate(label_path.read_text().splitlines(), 1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected a YOLO detection box")
        class_id, x, y, width, height = fields
        box = (int(class_id), float(x), float(y), float(width), float(height))
        if not all(0.0 <= value <= 1.0 for value in box[1:]) or box[3] <= 0 or box[4] <= 0:
            raise ValueError(f"{label_path}:{line_number}: invalid normalized box")
        boxes.append(box)
    return boxes


def crop_window(
    box: tuple[int, float, float, float, float],
    image_width: int,
    image_height: int,
    context: float,
    minimum_size: int,
) -> tuple[int, int, int, int]:
    _, x, y, width, height = box
    crop_width = min(image_width, max(minimum_size, round(width * image_width * context)))
    crop_height = min(image_height, max(minimum_size, round(height * image_height * context)))
    center_x, center_y = x * image_width, y * image_height
    left = round(min(max(0.0, center_x - crop_width / 2), image_width - crop_width))
    top = round(min(max(0.0, center_y - crop_height / 2), image_height - crop_height))
    return left, top, left + crop_width, top + crop_height


def window_iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


def boxes_in_crop(
    boxes: list[tuple[int, float, float, float, float]],
    window: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    minimum_visibility: float,
) -> list[tuple[int, float, float, float, float]]:
    crop_left, crop_top, crop_right, crop_bottom = window
    crop_width, crop_height = crop_right - crop_left, crop_bottom - crop_top
    cropped = []
    for class_id, x, y, width, height in boxes:
        left = (x - width / 2) * image_width
        top = (y - height / 2) * image_height
        right = (x + width / 2) * image_width
        bottom = (y + height / 2) * image_height
        clipped_left, clipped_top = max(left, crop_left), max(top, crop_top)
        clipped_right, clipped_bottom = min(right, crop_right), min(bottom, crop_bottom)
        visible_width = max(0.0, clipped_right - clipped_left)
        visible_height = max(0.0, clipped_bottom - clipped_top)
        if visible_width * visible_height < minimum_visibility * width * image_width * height * image_height:
            continue
        cropped.append(
            (
                class_id,
                ((clipped_left + clipped_right) / 2 - crop_left) / crop_width,
                ((clipped_top + clipped_bottom) / 2 - crop_top) / crop_height,
                visible_width / crop_width,
                visible_height / crop_height,
            )
        )
    return cropped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create training-only object-centric YOLO crops.")
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-object-area", type=float, default=0.02)
    parser.add_argument("--context", type=float, default=4.0)
    parser.add_argument("--minimum-crop-size", type=int, default=256)
    parser.add_argument("--max-crops-per-image", type=int, default=2)
    parser.add_argument("--minimum-visibility", type=float, default=0.3)
    parser.add_argument("--dedup-iou", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_yaml = args.splits / "data.yaml"
    image_dir = args.splits / "images" / "train"
    label_dir = args.splits / "labels" / "train"
    output_images = args.output / "images" / "train"
    output_labels = args.output / "labels" / "train"
    if not source_yaml.is_file() or not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"invalid source split directory: {args.splits}")
    if output_images.exists() or output_labels.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    if not 0 < args.max_object_area <= 1 or not 0 <= args.minimum_visibility <= 1 or not 0 <= args.dedup_iou <= 1:
        raise ValueError("area must be in (0, 1] and visibility/IoU must be in [0, 1]")
    if args.context <= 1 or args.minimum_crop_size < 10 or args.max_crops_per_image < 1:
        raise ValueError("context must exceed 1, minimum crop size must be >=10, and crop count must be positive")

    output_images.mkdir(parents=True)
    output_labels.mkdir(parents=True)
    manifest_rows = []
    crop_hashes = set()
    for image_path in sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES):
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue
        boxes = load_boxes(label_path)
        candidates = sorted(
            (box for box in boxes if box[3] * box[4] <= args.max_object_area),
            key=lambda box: box[3] * box[4],
            reverse=True,
        )
        if not candidates:
            continue

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            windows: list[tuple[int, int, int, int]] = []
            for focus_box in candidates:
                window = crop_window(focus_box, image.width, image.height, args.context, args.minimum_crop_size)
                if any(window_iou(window, previous) >= args.dedup_iou for previous in windows):
                    continue
                crop_boxes = boxes_in_crop(
                    boxes, window, image.width, image.height, args.minimum_visibility
                )
                if not crop_boxes:
                    continue
                crop_index = len(windows)
                crop_name = f"{image_path.stem}__object_{crop_index:02}.jpg"
                crop_path = output_images / crop_name
                image.crop(window).save(crop_path, quality=90)
                with crop_path.open("rb") as file:
                    crop_hash = hashlib.file_digest(file, "sha256").digest()
                if crop_hash in crop_hashes:
                    crop_path.unlink()
                    continue
                crop_hashes.add(crop_hash)
                (output_labels / f"{Path(crop_name).stem}.txt").write_text(
                    "".join(
                        f"{class_id} {x:.6f} {y:.6f} {width:.6f} {height:.6f}\n"
                        for class_id, x, y, width, height in crop_boxes
                    )
                )
                windows.append(window)
                manifest_rows.append(
                    {
                        "crop_path": f"images/train/{crop_name}",
                        "source_image": image_path.relative_to(args.splits.parent).as_posix(),
                        "source_label": label_path.relative_to(args.splits.parent).as_posix(),
                        "focus_class_id": focus_box[0],
                        "source_box_area": f"{focus_box[3] * focus_box[4]:.8f}",
                        "crop_left": window[0],
                        "crop_top": window[1],
                        "crop_right": window[2],
                        "crop_bottom": window[3],
                    }
                )
                if len(windows) >= args.max_crops_per_image:
                    break

    with (args.output / "manifest.csv").open("w", newline="") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=manifest_rows[0].keys() if manifest_rows else [])
        if manifest_rows:
            writer.writeheader()
            writer.writerows(manifest_rows)

    source_data = yaml.safe_load(source_yaml.read_text())
    output_data = {
        "train": ["../splits/images/train", "images/train"],
        "val": "../splits/images/val",
        "test": "../splits/images/test",
        "names": source_data["names"],
    }
    (args.output / "data.yaml").write_text(yaml.safe_dump(output_data, sort_keys=False))
    print(f"Created {len(manifest_rows):,} object-centric crops in {args.output}")


if __name__ == "__main__":
    main()
