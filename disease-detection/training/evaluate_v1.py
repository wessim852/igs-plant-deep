from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from tqdm import tqdm
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "detector-v1-disease-centric-clean"
DEFAULT_DATA = DATASET_ROOT / "object-centric" / "data.yaml"
DEFAULT_CHECKPOINT = (
    DATASET_ROOT
    / "runs"
    / "yolo11s_640_coverage_hard_from_pretrained"
    / "weights"
    / "best.pt"
)
DEFAULT_OUTPUT = DATASET_ROOT / "detector-v1-evaluation"


def scalar(value: object) -> float:
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def load_config(data_path: Path) -> tuple[Path, list[str]]:
    config = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    configured_root = config.get("path")
    if configured_root:
        dataset_root = Path(configured_root)
        if not dataset_root.is_absolute():
            dataset_root = (data_path.parent / dataset_root).resolve()
    else:
        dataset_root = data_path.parent.parent.resolve()
    names = config["names"]
    if isinstance(names, dict):
        names = [
            names[index] if index in names else names[str(index)]
            for index in range(len(names))
        ]
    return dataset_root, list(names)


def write_standard_metrics(metrics: object, names: list[str], output_dir: Path) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {
        str(key): scalar(value)
        for key, value in metrics.results_dict.items()
    }
    results.update(
        {
            "map50_95": float(metrics.box.map),
            "map50": float(metrics.box.map50),
            "recall": float(metrics.box.mr),
            "precision": float(metrics.box.mp),
            "fitness": scalar(metrics.fitness),
        }
    )
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )

    class_summary = metrics.summary()
    with (output_dir / "per_class_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        fields = list(class_summary[0]) if class_summary else []
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(class_summary)

    matrix = np.asarray(metrics.confusion_matrix.matrix)
    if matrix.shape[0] == matrix.shape[1]:
        if len(matrix) == len(names) + 1:
            labels = [*names, "background"]
        elif len(matrix) == len(names):
            labels = names
        else:
            labels = [f"class_{index}" for index in range(len(matrix))]
        with (output_dir / "confusion_matrix.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow(["predicted/actual", *labels])
            writer.writerows(
                [label, *row]
                for label, row in zip(labels, matrix.tolist())
            )
    return results


def parse_float_list(value: str) -> list[float]:
    values = [float(item) for item in value.split(",")]
    if not values or any(not 0.0 <= item <= 1.0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated values between 0 and 1")
    return values


def parse_int_list(value: str) -> list[int]:
    values = [int(item) for item in value.split(",")]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def metrics_at_confidence(metrics: object, confidence: float) -> tuple[dict[str, float], list[dict[str, object]]]:
    box = metrics.box
    class_ids = np.asarray(box.ap_class_index, dtype=int)
    precision = np.array(
        [np.interp(confidence, box.px, curve) for curve in box.p_curve]
    )
    recall = np.array(
        [np.interp(confidence, box.px, curve) for curve in box.r_curve]
    )
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-16)
    aggregate = {
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "map50": float(box.map50),
        "map50_95": float(box.map),
    }
    per_class = [
        {
            "class_id": int(class_id),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "map50": float(box.ap50[index]),
            "map50_95": float(box.ap[index]),
        }
        for index, class_id in enumerate(class_ids)
    ]
    return aggregate, per_class


def run_standard_sweep(
    model: YOLO,
    args: argparse.Namespace,
    names: list[str],
    output_root: Path,
) -> None:
    sweep_root = output_root / "confidence_nms_resolution_sweep"
    sweep_root.mkdir(parents=True, exist_ok=True)
    aggregate_rows = []
    class_rows = []
    for imgsz in args.sweep_imgsz:
        for nms_iou in args.sweep_nms_iou:
            run_name = f"imgsz{imgsz}_nms{nms_iou:g}".replace(".", "p")
            metrics = model.val(
                data=str(args.data.resolve()),
                split=args.split,
                imgsz=imgsz,
                batch=args.batch,
                device=args.device,
                workers=args.workers,
                conf=0.001,
                iou=nms_iou,
                max_det=args.max_det,
                nms=True,
                agnostic_nms=False,
                plots=False,
                save_json=False,
                augment=False,
                project=str(sweep_root),
                name=run_name,
                exist_ok=True,
                verbose=False,
            )
            for confidence in args.sweep_confidence:
                aggregate, per_class = metrics_at_confidence(metrics, confidence)
                settings = {
                    "imgsz": imgsz,
                    "nms_iou": nms_iou,
                    "confidence": confidence,
                }
                aggregate_rows.append({**settings, **aggregate})
                class_rows.extend(
                    {
                        **settings,
                        "class_id": row["class_id"],
                        "class_name": names[row["class_id"]],
                        **{key: value for key, value in row.items() if key != "class_id"},
                    }
                    for row in per_class
                )

    with (sweep_root / "sweep_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)
    with (sweep_root / "per_class_sweep.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(class_rows[0]))
        writer.writeheader()
        writer.writerows(class_rows)

    best_recall = max(aggregate_rows, key=lambda row: (row["recall"], row["precision"]))
    best_f1 = max(aggregate_rows, key=lambda row: row["f1"])
    best_map50 = max(aggregate_rows, key=lambda row: row["map50"])
    (sweep_root / "best_settings.json").write_text(
        json.dumps(
            {"best_recall": best_recall, "best_f1": best_f1, "best_map50": best_map50},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Sweep results: {sweep_root / 'sweep_results.csv'}")
    print(json.dumps({"best_recall": best_recall, "best_f1": best_f1}, indent=2))


def yolo_to_coco(
    dataset_root: Path,
    names: list[str],
    output_path: Path,
    split: str,
) -> list[dict[str, object]]:
    manifest_path = dataset_root / "splits" / "manifests" / f"{split}.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{split} manifest not found: {manifest_path}")
    images = []
    annotations = []
    rows = []
    annotation_id = 1
    with manifest_path.open(newline="", encoding="utf-8") as file:
        for image_id, row in enumerate(csv.DictReader(file), 1):
            image_relative = row.get("split_image_path") or row["image_path"]
            label_relative = row.get("split_label_path") or row["label_path"]
            image_path = dataset_root / image_relative
            label_path = dataset_root / label_relative
            with Image.open(image_path) as image:
                width, height = image.size
            images.append(
                {
                    "id": image_id,
                    "file_name": image_relative,
                    "width": width,
                    "height": height,
                }
            )
            rows.append({"id": image_id, "path": image_path})
            for line in label_path.read_text(encoding="utf-8").splitlines():
                class_id, center_x, center_y, box_width, box_height = map(float, line.split())
                width_pixels = box_width * width
                height_pixels = box_height * height
                x = center_x * width - width_pixels / 2
                y = center_y * height - height_pixels / 2
                annotations.append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": int(class_id) + 1,
                        "bbox": [x, y, width_pixels, height_pixels],
                        "area": width_pixels * height_pixels,
                        "iscrowd": 0,
                    }
                )
                annotation_id += 1
    ground_truth = {
        "info": {"description": f"Disease detector V1 {split} set"},
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": index + 1, "name": name}
            for index, name in enumerate(names)
        ],
    }
    output_path.write_text(json.dumps(ground_truth), encoding="utf-8")
    return rows


def evaluate_coco(
    ground_truth_path: Path,
    predictions_path: Path,
    output_dir: Path,
) -> dict[str, float]:
    coco_ground_truth = COCO(str(ground_truth_path))
    if predictions_path.stat().st_size == 2:  # run_sahi writes an empty list as []
        return {"map50_95": 0.0, "map50": 0.0, "recall_ar100": 0.0}
    coco_predictions = coco_ground_truth.loadRes(str(predictions_path))
    evaluation = COCOeval(coco_ground_truth, coco_predictions, "bbox")
    evaluation.evaluate()
    evaluation.accumulate()
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        evaluation.summarize()
    summary = capture.getvalue()
    print(summary, end="")
    (output_dir / "coco_summary.txt").write_text(summary, encoding="utf-8")
    return {
        "map50_95": float(evaluation.stats[0]),
        "map50": float(evaluation.stats[1]),
        "recall_ar100": float(evaluation.stats[8]),
    }


def run_sahi(
    checkpoint: Path,
    dataset_root: Path,
    names: list[str],
    output_dir: Path,
    device: str,
    confidence: float,
    slice_size: int,
    overlap: float,
    nms_iou: float,
    batch_size: int,
    split: str,
) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    ground_truth_path = output_dir / "ground_truth_coco.json"
    rows = yolo_to_coco(dataset_root, names, ground_truth_path, split)
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(checkpoint),
        confidence_threshold=confidence,
        device=device,
    )
    predictions_path = output_dir / "predictions_coco.json"
    with predictions_path.open("w", encoding="utf-8") as file:
        file.write("[")
        first = True
        for row in tqdm(rows, desc=f"SAHI {split} inference", unit="image"):
            result = get_sliced_prediction(
                str(row["path"]),
                detection_model,
                slice_height=slice_size,
                slice_width=slice_size,
                overlap_height_ratio=overlap,
                overlap_width_ratio=overlap,
                perform_standard_pred=True,
                postprocess_type="NMS",
                postprocess_match_metric="IOU",
                postprocess_match_threshold=nms_iou,
                postprocess_class_agnostic=False,
                batch_size=batch_size,
                verbose=0,
            )
            for prediction in result.to_coco_predictions(image_id=row["id"]):
                prediction["category_id"] = int(prediction["category_id"]) + 1
                if not first:
                    file.write(",")
                json.dump(prediction, file, default=scalar)
                first = False
        file.write("]")
    metrics = evaluate_coco(ground_truth_path, predictions_path, output_dir)
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the retained disease-centric detector.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument(
        "--sweep-confidence",
        type=parse_float_list,
        default=[0.05, 0.075, 0.10, 0.15, 0.20],
    )
    parser.add_argument(
        "--sweep-nms-iou",
        type=parse_float_list,
        default=[0.70, 0.80, 0.85, 0.90],
    )
    parser.add_argument(
        "--sweep-imgsz",
        type=parse_int_list,
        default=[640, 960],
    )
    parser.add_argument("--sahi-nms-iou", type=float, default=0.5)
    parser.add_argument("--sahi-confidence", type=float, default=0.001)
    parser.add_argument("--slice-size", type=int, default=1024)
    parser.add_argument("--slice-overlap", type=float, default=0.2)
    parser.add_argument("--sahi-batch", type=int, default=4)
    parser.add_argument("--skip-sahi", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"dataset config not found: {args.data}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")
    dataset_root, names = load_config(args.data.resolve())
    output_root = args.output.resolve() / args.checkpoint.parent.parent.name / args.split
    output_root.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.checkpoint.resolve()))
    if args.sweep:
        run_standard_sweep(model, args, names, output_root)
        return
    standard = model.val(
        data=str(args.data.resolve()),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        conf=0.001,
        iou=args.nms_iou,
        max_det=args.max_det,
        nms=True,
        agnostic_nms=False,
        plots=True,
        save_json=True,
        augment=False,
        project=str(output_root),
        name="standard_nms",
        exist_ok=True,
    )
    standard_metrics = write_standard_metrics(
        standard,
        names,
        output_root / "standard_nms",
    )
    comparison = {"standard_nms": standard_metrics}
    if not args.skip_sahi:
        comparison["sahi_nms"] = run_sahi(
            args.checkpoint.resolve(),
            dataset_root,
            names,
            output_root / "sahi_nms",
            args.device,
            args.sahi_confidence,
            args.slice_size,
            args.slice_overlap,
            args.sahi_nms_iou,
            args.sahi_batch,
            args.split,
        )
    (output_root / "evaluation_comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
