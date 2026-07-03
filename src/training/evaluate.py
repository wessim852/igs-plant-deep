from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path, PosixPath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b3
from tqdm.auto import tqdm

from dataset import CLASS_TO_IDX, PlantDataset, assert_no_overlap
from preprocessing import get_transforms


ROOT = Path(__file__).resolve().parents[2]
CONFUSABLE = ["tomato", "potato", "pepper"]


def resolve_device(value: str) -> torch.device:
    if value:
        return torch.device(value)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_model(num_classes: int):
    model = efficientnet_b3(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def load_checkpoint(path: Path, device: torch.device):
    with torch.serialization.safe_globals([PosixPath]):
        checkpoint = torch.load(path, map_location=device)
    class_to_idx = checkpoint.get("class_to_idx", CLASS_TO_IDX)
    model = make_model(len(class_to_idx))
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, class_to_idx


@torch.inference_mode()
def predict(model, loader, device: torch.device, desc: str):
    predictions = []
    targets = []
    for images, labels in tqdm(loader, desc=desc, leave=False):
        logits = model(images.to(device, non_blocking=True))
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(labels.tolist())
    return targets, predictions


def split_path(output_dir: Path, split: str, name: str) -> Path:
    return output_dir / name if split == "test" else output_dir / f"{split}_{name}"


def save_confusion_matrix(output_dir: Path, split: str, matrix, labels: list[str]) -> None:
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(split_path(output_dir, split, "confusion_matrix.csv"))
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, square=True)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{split} confusion matrix")
    plt.tight_layout()
    plt.savefig(split_path(output_dir, split, "confusion_matrix.png"), dpi=150)
    plt.close()


def save_classification_report(output_dir: Path, split: str, report: dict, labels: list[str]) -> None:
    frame = pd.DataFrame(report).transpose()
    frame.to_csv(split_path(output_dir, split, "classification_report.csv"))
    plot_frame = frame.loc[labels, ["precision", "recall", "f1-score"]]
    plt.figure(figsize=(9, 6))
    sns.heatmap(plot_frame, annot=True, fmt=".3f", cmap="Greens", vmin=0, vmax=1)
    plt.title(f"{split} classification report")
    plt.tight_layout()
    plt.savefig(split_path(output_dir, split, "classification_report.png"), dpi=150)
    plt.close()


def phenology_table(rows: list[dict], targets: list[int], predictions: list[int], idx_to_class: dict[int, str]):
    table = []
    for label in CONFUSABLE:
        for bucket, token in [("flowering", "flowering"), ("no_evidence", "no_evidence")]:
            indexes = [
                index
                for index, row in enumerate(rows)
                if row["train_label"] == label and token in str(row.get("phenology", "")).split(",")
            ]
            if not indexes:
                table.append({"species": label, "phenology": bucket, "images": 0, "accuracy": None})
                continue
            correct = sum(idx_to_class[predictions[index]] == label for index in indexes)
            table.append({"species": label, "phenology": bucket, "images": len(indexes), "accuracy": correct / len(indexes)})
    return table


def write_results_md(path: Path, metrics: dict, report: dict, phenology: list[dict]) -> None:
    lines = [
        "# Whole-Plant Classifier Results",
        "",
        f"- Test accuracy: `{metrics['accuracy']:.4f}`",
        f"- Test macro F1: `{metrics['macro_f1']:.4f}`",
        f"- Test weighted F1: `{metrics['weighted_f1']:.4f}`",
        "",
        "## Confusion Highlights",
        "",
    ]
    class_rows = [(label, values["f1-score"], values["support"]) for label, values in report.items() if isinstance(values, dict) and "f1-score" in values]
    for label, f1, support in sorted(class_rows, key=lambda item: item[1])[:5]:
        lines.append(f"- `{label}`: F1 `{f1:.4f}` over `{support}` images")
    lines.extend(["", "## Phenology Accuracy", "", "| species | phenology | images | accuracy |", "| --- | --- | ---: | ---: |"])
    for row in phenology:
        accuracy = "" if row["accuracy"] is None else f"{row['accuracy']:.4f}"
        lines.append(f"| {row['species']} | {row['phenology']} | {row['images']} | {accuracy} |")
    path.write_text("\n".join(lines) + "\n")


def evaluate_split(model, split: str, csv_path: Path, labels: list[str], device: torch.device, args):
    dataset = PlantDataset(csv_path, get_transforms("test"))
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False, pin_memory=torch.cuda.is_available())
    targets, predictions = predict(model, loader, device, split)
    class_ids = list(range(len(labels)))
    metrics = {
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(targets, predictions, average="weighted", zero_division=0),
    }
    report = classification_report(targets, predictions, labels=class_ids, target_names=labels, output_dict=True, zero_division=0)
    text_report = classification_report(targets, predictions, labels=class_ids, target_names=labels, zero_division=0)
    matrix = confusion_matrix(targets, predictions, labels=class_ids)

    print(f"{split} accuracy: {metrics['accuracy']:.4f}")
    print(f"{split} macro_f1: {metrics['macro_f1']:.4f}")
    print(f"{split} weighted_f1: {metrics['weighted_f1']:.4f}")
    print(text_report)

    save_classification_report(args.output_dir, split, report, labels)
    return dataset.rows, targets, predictions, metrics, report, matrix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs" / "efficientnet_b3_whole_plant" / "checkpoints" / "best_model.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "efficientnet_b3_whole_plant")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    assert_no_overlap(args.splits_dir / "train.csv", args.splits_dir / "val.csv", args.splits_dir / "test.csv")
    device = resolve_device(args.device)
    model, class_to_idx = load_checkpoint(args.checkpoint, device)
    idx_to_class = {index: label for label, index in class_to_idx.items()}
    labels = [idx_to_class[index] for index in range(len(idx_to_class))]

    results = {}
    test_rows = test_targets = test_predictions = None
    test_matrix = None
    for split in ["train", "val", "test"]:
        rows, targets, predictions, metrics, report, matrix = evaluate_split(model, split, args.splits_dir / f"{split}.csv", labels, device, args)
        results[split] = {"metrics": metrics, "classification_report": report}
        if split == "test":
            test_rows, test_targets, test_predictions, test_matrix = rows, targets, predictions, matrix

    phenology = phenology_table(test_rows, test_targets, test_predictions, idx_to_class)
    print("phenology-stratified accuracy")
    for row in phenology:
        print(row)

    save_confusion_matrix(args.output_dir, "test", test_matrix, labels)
    payload = {"splits": results, "phenology_accuracy": phenology}
    (args.output_dir / "evaluation_report.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_results_md(ROOT / "RESULTS.md", results["test"]["metrics"], results["test"]["classification_report"], phenology)


if __name__ == "__main__":
    main()
