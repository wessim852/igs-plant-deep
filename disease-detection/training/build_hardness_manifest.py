from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = (
    ROOT / "detector-v1-disease-centric-clean" / "splits" / "manifests" / "train.csv"
)
Box = tuple[float, float, float, float]
GroundTruth = tuple[int, Box]
Prediction = tuple[int, float, Box]


def ordered_class_names(names: object) -> list[str]:
    if isinstance(names, list):
        return [str(name) for name in names]
    if not isinstance(names, dict):
        raise ValueError("class names must be a list or ID-to-name mapping")
    normalized = {int(class_id): str(name) for class_id, name in names.items()}
    if set(normalized) != set(range(len(normalized))):
        raise ValueError("class IDs must be contiguous from zero")
    return [normalized[class_id] for class_id in range(len(normalized))]


def intersection_over_union(first: Box, second: Box) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def sample_hardness(
    ground_truth: list[GroundTruth],
    predictions: list[Prediction],
    confidence_threshold: float = 0.10,
    iou_threshold: float = 0.50,
) -> float:
    """Return missed-GT fraction for positives and max confidence for negatives."""
    if not ground_truth:
        return max((confidence for _, confidence, _ in predictions), default=0.0)

    candidates = []
    for ground_truth_index, (target_class, target_box) in enumerate(ground_truth):
        for prediction_index, (predicted_class, confidence, predicted_box) in enumerate(predictions):
            if predicted_class != target_class or confidence < confidence_threshold:
                continue
            overlap = intersection_over_union(target_box, predicted_box)
            if overlap >= iou_threshold:
                candidates.append((overlap, ground_truth_index, prediction_index))

    matched_ground_truth: set[int] = set()
    matched_predictions: set[int] = set()
    for _, ground_truth_index, prediction_index in sorted(candidates, reverse=True):
        if ground_truth_index in matched_ground_truth or prediction_index in matched_predictions:
            continue
        matched_ground_truth.add(ground_truth_index)
        matched_predictions.add(prediction_index)
    return 1.0 - len(matched_ground_truth) / len(ground_truth)


def load_yolo_ground_truth(label_path: Path) -> list[GroundTruth]:
    ground_truth = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        class_id, center_x, center_y, width, height = map(float, line.split())
        ground_truth.append(
            (
                int(class_id),
                (
                    center_x - width / 2,
                    center_y - height / 2,
                    center_x + width / 2,
                    center_y + height / 2,
                ),
            )
        )
    return ground_truth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build deterministic detector hardness scores.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")
    if not args.manifest.is_file():
        raise FileNotFoundError(f"train manifest not found: {args.manifest}")
    output = args.output or args.manifest.with_name("hardness.csv")
    if output.resolve() == args.manifest.resolve():
        raise ValueError("hardness output cannot overwrite the train manifest")

    dataset_root = args.manifest.resolve().parents[2]
    with args.manifest.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("train manifest is empty")
    sample_ids = [row["sample_id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("train manifest contains duplicate sample IDs")

    image_paths = [
        dataset_root / (row.get("split_image_path") or row["image_path"])
        for row in rows
    ]
    label_paths = [
        dataset_root / (row.get("split_label_path") or row["label_path"])
        for row in rows
    ]
    missing = [path for path in [*image_paths, *label_paths] if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing dataset file: {missing[0]}")

    from ultralytics import YOLO

    samples_by_stem = {
        image_path.stem: (row, label_path)
        for row, image_path, label_path in zip(rows, image_paths, label_paths, strict=True)
    }
    if len(samples_by_stem) != len(rows):
        raise ValueError("train manifest contains duplicate image stems")
    image_directories = {path.parent for path in image_paths}
    if len(image_directories) != 1:
        raise ValueError("train manifest images must share one split directory")

    model = YOLO(str(args.checkpoint.resolve()))
    data_yaml = dataset_root / "splits" / "data.yaml"
    dataset_config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    expected_names = ordered_class_names(dataset_config["names"])
    checkpoint_names = ordered_class_names(model.names)
    if checkpoint_names != expected_names:
        raise ValueError(
            "checkpoint classes do not match the dataset: "
            f"checkpoint={checkpoint_names}, dataset={expected_names}"
        )
    results = model.predict(
        source=str(image_directories.pop()),
        stream=True,
        conf=0.001,
        iou=0.70,
        max_det=300,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        verbose=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["sample_id", "hardness"])
        writer.writeheader()
        pending = dict(samples_by_stem)
        for result in results:
            result_stem = Path(result.path).stem
            if result_stem not in pending:
                raise ValueError(f"prediction source is not in train manifest: {result.path}")
            row, label_path = pending.pop(result_stem)
            boxes = result.boxes
            predictions = [
                (int(class_id), float(confidence), tuple(map(float, box)))
                for class_id, confidence, box in zip(
                    boxes.cls.cpu().tolist(),
                    boxes.conf.cpu().tolist(),
                    boxes.xyxyn.cpu().tolist(),
                    strict=True,
                )
            ]
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "hardness": f"{sample_hardness(load_yolo_ground_truth(label_path), predictions):.8f}",
                }
            )
        if pending:
            raise RuntimeError(
                f"model did not score {len(pending)} train images; first: {min(pending)}"
            )
    temporary.replace(output)
    print(f"wrote {len(rows)} hardness scores to {output}")


if __name__ == "__main__":
    main()
