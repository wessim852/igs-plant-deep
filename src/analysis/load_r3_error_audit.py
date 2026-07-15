from __future__ import annotations

import argparse
import csv
import hashlib
import os
import uuid
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTIONS = (
    ROOT / "outputs" / "efficientnet_b3_40class_v3" / "r3_trivial" / "predictions_calibrated.csv"
)
DEFAULT_TEST_SPLIT = ROOT / "splits" / "test.csv"
DEFAULT_DATASET_NAME = "tunisia_plant_r3_error_audit"
HIGH_CONFIDENCE_AUDIT_THRESHOLD = 0.9
LOW_SUPPORT_CLASSES = {
    "damask_rose",
    "scented_geranium",
    "zz_plant",
    "basil",
    "rubber_plant",
    "apricot",
}
TARGETED_PAIRS = {
    frozenset(("apricot", "plum")): "audit_apricot_plum",
    frozenset(("olive", "thyme")): "audit_olive_thyme",
    frozenset(("mulberry", "grapevine")): "audit_mulberry_grapevine",
    frozenset(("orchid", "peperomia")): "audit_orchid_peperomia",
    frozenset(("tomato", "pepper")): "audit_tomato_pepper",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_list(value: str) -> list[str]:
    return [part for part in value.split(";") if part]


def parse_scores(value: str) -> list[float]:
    return [float(part) for part in value.split(";") if part]


def targeted_tags(true_label: str, predicted_label: str, correct: bool) -> list[str]:
    if correct:
        return []
    tags = []
    if true_label == "damask_rose":
        tags.append("audit_damask_rose_errors")
    if true_label == "aloe_vera" and predicted_label == "apricot":
        tags.append("audit_aloe_to_apricot")
    if true_label == "hibiscus":
        tags.append("audit_hibiscus_errors")
    pair_tag = TARGETED_PAIRS.get(frozenset((true_label, predicted_label)))
    if pair_tag:
        tags.append(pair_tag)
    return tags


def validated_samples(args: argparse.Namespace, fo):
    test_rows = read_rows(args.test_split)
    predictions = read_rows(args.predictions)
    test_by_path = {row["local_path"]: row for row in test_rows}
    prediction_paths = {row["local_path"] for row in predictions}
    if len(test_by_path) != len(test_rows):
        raise RuntimeError("test split contains duplicate local_path values")
    if len(prediction_paths) != len(predictions):
        raise RuntimeError("prediction cache contains duplicate local_path values")
    if prediction_paths != set(test_by_path):
        raise RuntimeError("prediction cache does not exactly match the frozen test split")

    info = {
        "purpose": "R3 calibrated test error and targeted confusion audit",
        "predictions": str(args.predictions.resolve()),
        "test_split": str(args.test_split.resolve()),
        "predictions_sha256": file_sha256(args.predictions),
        "test_split_sha256": file_sha256(args.test_split),
        "high_confidence_audit_threshold": HIGH_CONFIDENCE_AUDIT_THRESHOLD,
        "frozen_test_rows": len(test_rows),
    }

    samples = []
    for prediction in predictions:
        metadata = test_by_path[prediction["local_path"]]
        true_label = prediction["true_label"]
        predicted_label = prediction["pred_label"]
        correct = prediction["correct"].lower() == "true"
        if true_label != metadata.get("train_label"):
            raise RuntimeError(f"prediction truth does not match test split: {prediction['local_path']}")
        if correct != (true_label == predicted_label):
            raise RuntimeError(f"incorrect correctness flag: {prediction['local_path']}")
        confidence = float(prediction["calibrated_confidence"])
        top3_labels = parse_list(prediction["top3_labels"])
        top3_scores = parse_scores(prediction["top3_calibrated_scores"])
        if len(top3_labels) != len(top3_scores):
            raise RuntimeError(f"top-3 labels/scores mismatch: {prediction['local_path']}")

        tags = ["r3_test", "correct" if correct else "incorrect"]
        if not correct and confidence >= HIGH_CONFIDENCE_AUDIT_THRESHOLD:
            tags.append("high_calibrated_confidence_wrong")
        if true_label in LOW_SUPPORT_CLASSES:
            tags.append("low_support_class")
        tags.extend(targeted_tags(true_label, predicted_label, correct))

        image_path = Path(prediction["local_path"])
        image_path = image_path if image_path.is_absolute() else ROOT / image_path
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        sample = fo.Sample(
            filepath=str(image_path.resolve()),
            tags=tags,
            ground_truth=fo.Classification(label=true_label),
            prediction=fo.Classification(label=predicted_label, confidence=confidence),
            true_label=true_label,
            predicted_label=predicted_label,
            is_correct=correct,
            calibrated_confidence=confidence,
            raw_confidence=float(prediction["raw_confidence"]),
            top3_labels=top3_labels,
            top3_calibrated_scores=top3_scores,
            review_status="pending" if not correct else "not_needed",
            source=metadata.get("source", ""),
            observation_id=metadata.get("observation_id", ""),
            source_record_id=metadata.get("source_record_id", ""),
            photo_id=metadata.get("photo_id", ""),
            quality_grade=metadata.get("quality_grade", ""),
            taxon_name=metadata.get("taxon_name", ""),
            phenology=metadata.get("phenology", ""),
            observed_on=metadata.get("observed_on", ""),
            photo_license=metadata.get("photo_license", ""),
            country=metadata.get("country", ""),
            split="test",
        )
        width = metadata.get("width")
        height = metadata.get("height")
        if width and height:
            sample.metadata = fo.ImageMetadata(width=int(width), height=int(height))
        samples.append(sample)

    return samples, info


def build_dataset(args: argparse.Namespace):
    import fiftyone as fo

    samples, info = validated_samples(args, fo)
    existing_names = set(fo.list_datasets())
    if args.dataset_name in existing_names and not args.overwrite:
        dataset = fo.load_dataset(args.dataset_name)
        if all(dataset.info.get(key) == info[key] for key in ("predictions_sha256", "test_split_sha256")):
            return dataset, False
        raise RuntimeError(
            f"FiftyOne dataset {args.dataset_name!r} was built from different inputs; "
            "rerun with --overwrite after preserving any manual review tags"
        )

    temporary_name = f"{args.dataset_name}__building_{uuid.uuid4().hex[:8]}"
    dataset = fo.Dataset(temporary_name, persistent=True)
    dataset.info = info
    try:
        dataset.add_samples(samples)
        save_views(dataset)
        dataset.save()
    except Exception:
        fo.delete_dataset(temporary_name)
        raise

    if args.dataset_name in existing_names:
        old_dataset = fo.load_dataset(args.dataset_name)
        backup_name = f"{args.dataset_name}__backup_{uuid.uuid4().hex[:8]}"
        old_dataset.name = backup_name
        try:
            dataset.name = args.dataset_name
        except Exception:
            old_dataset.name = args.dataset_name
            raise
        fo.delete_dataset(backup_name)
    else:
        dataset.name = args.dataset_name

    return dataset, True


def save_views(dataset) -> None:
    from fiftyone import ViewField as F

    views = {
        "01_all_incorrect": dataset.match(F("is_correct") == False),
        "02_high_calibrated_confidence_wrong": dataset.match(
            (F("is_correct") == False) & (F("calibrated_confidence") >= HIGH_CONFIDENCE_AUDIT_THRESHOLD)
        ),
        "03_damask_rose_errors": dataset.match_tags("audit_damask_rose_errors"),
        "04_aloe_to_apricot": dataset.match_tags("audit_aloe_to_apricot"),
        "05_apricot_plum": dataset.match_tags("audit_apricot_plum"),
        "06_hibiscus_errors": dataset.match_tags("audit_hibiscus_errors"),
        "07_olive_thyme": dataset.match_tags("audit_olive_thyme"),
        "08_mulberry_grapevine": dataset.match_tags("audit_mulberry_grapevine"),
        "09_orchid_peperomia": dataset.match_tags("audit_orchid_peperomia"),
        "10_tomato_pepper": dataset.match_tags("audit_tomato_pepper"),
        "11_low_support_classes": dataset.match_tags("low_support_class"),
    }
    for name, view in views.items():
        dataset.save_view(name, view)


def print_summary(dataset, created: bool) -> None:
    counts = Counter(dataset.values("tags", unwind=True))
    print(f"dataset: {dataset.name} ({'created' if created else 'reused'})")
    print(f"samples: {len(dataset)}")
    for tag in (
        "incorrect",
        "high_calibrated_confidence_wrong",
        "audit_damask_rose_errors",
        "audit_aloe_to_apricot",
        "audit_apricot_plum",
        "audit_hibiscus_errors",
        "audit_olive_thyme",
        "audit_mulberry_grapevine",
        "audit_orchid_peperomia",
        "audit_tomato_pepper",
    ):
        print(f"{tag}: {counts[tag]}")
    print(f"saved views: {', '.join(dataset.list_saved_views())}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load the calibrated R3 test audit into FiftyOne.")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--test-split", type=Path, default=DEFAULT_TEST_SPLIT)
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--database-uri", default="mongodb://127.0.0.1:27017")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-launch", action="store_true")
    parser.add_argument("--address", default="localhost")
    parser.add_argument("--port", type=int, default=5151)
    parser.add_argument("--remote", action="store_true")
    args = parser.parse_args()

    if not args.predictions.is_file():
        raise FileNotFoundError(args.predictions)
    if not args.test_split.is_file():
        raise FileNotFoundError(args.test_split)

    os.environ["FIFTYONE_DATABASE_URI"] = args.database_uri
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/tunisia-plant-matplotlib")
    dataset, created = build_dataset(args)
    print_summary(dataset, created)

    if not args.no_launch:
        import fiftyone as fo

        session = fo.launch_app(
            dataset,
            address=args.address,
            port=args.port,
            remote=args.remote,
        )
        print(f"FiftyOne App: http://{args.address}:{args.port}")
        session.wait()


if __name__ == "__main__":
    main()
