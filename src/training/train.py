from __future__ import annotations

import argparse
import csv
import json
import os
import random
from collections import Counter
from pathlib import Path, PosixPath

os.environ.setdefault("MPLCONFIGDIR", "/tmp")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score
from torch import nn
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3
from tqdm.auto import tqdm

from dataset import build_dataloaders


ROOT = Path(__file__).resolve().parents[2]
STALE_EVALUATION_ARTIFACTS = [
    "evaluation_report.json",
    "temperature_calibration.json",
    "acceptance_thresholds.json",
    "classification_report.csv",
    "classification_report.png",
    "train_classification_report.csv",
    "train_classification_report.png",
    "val_classification_report.csv",
    "val_classification_report.png",
    "val_classification_report.txt",
    "val_classification_report.json",
    "test_classification_report.txt",
    "test_classification_report.json",
    "predictions_calibrated.csv",
    "val_predictions_calibrated.csv",
    "calibration_before.json",
    "calibration_before_bins.csv",
    "calibration_after_temperature.json",
    "calibration_after_temperature_bins.csv",
    "reliability_before.png",
    "reliability_after_temperature.png",
    "logits.npz",
    "train_logits.npz",
    "val_logits.npz",
    "class_uncertainty.csv",
    "train_class_uncertainty.csv",
    "val_class_uncertainty.csv",
    "source_metrics.csv",
    "train_source_metrics.csv",
    "val_source_metrics.csv",
    "confusion_matrix.csv",
    "confusion_matrix.png",
    "train_confusion_matrix.csv",
    "train_confusion_matrix.png",
    "val_confusion_matrix.csv",
    "val_confusion_matrix.png",
    "checkpoints/temperature_calibration.json",
    "checkpoints/acceptance_thresholds.json",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def clear_stale_evaluation_artifacts(output_dir: Path) -> None:
    for relative_path in STALE_EVALUATION_ARTIFACTS:
        path = output_dir / relative_path
        if path.is_file() or path.is_symlink():
            path.unlink()


def resolve_device(value: str) -> torch.device:
    if value:
        return torch.device(value)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_model(num_classes: int):
    model = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def set_backbone_trainable(model, trainable: bool) -> None:
    for parameter in model.features.parameters():
        parameter.requires_grad = trainable


def topk_correct(logits, labels, k: int) -> int:
    k = min(k, logits.size(1))
    return logits.topk(k, dim=1).indices.eq(labels[:, None]).any(dim=1).sum().item()


def run_epoch(model, loader, criterion, optimizer, device, desc: str, max_batches: int | None = None):
    training = optimizer is not None
    model.train(training)
    total = min(len(loader), max_batches) if max_batches else len(loader)
    running_loss = 0.0
    correct = 0
    top3 = 0
    seen = 0
    predictions = []
    targets = []

    for batch_index, (images, labels) in enumerate(tqdm(loader, total=total, desc=desc, leave=False)):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        batch_size = labels.size(0)
        pred = logits.argmax(dim=1)
        running_loss += loss.item() * batch_size
        correct += (pred == labels).sum().item()
        top3 += topk_correct(logits, labels, 3)
        seen += batch_size
        predictions.extend(pred.detach().cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())

    return {
        "loss": running_loss / max(1, seen),
        "accuracy": correct / max(1, seen),
        "top3_accuracy": top3 / max(1, seen),
        "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0) if targets else 0.0,
    }


def log_epoch(stage: str, epoch: int, train_metrics: dict[str, float], val_metrics: dict[str, float]) -> None:
    print(
        f"{stage} epoch {epoch:02d} | "
        f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} train_top3={train_metrics['top3_accuracy']:.4f} train_macro_f1={train_metrics['macro_f1']:.4f} | "
        f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} val_top3={val_metrics['top3_accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}"
    )


def save_checkpoint(path: Path, model, class_to_idx, val_macro_f1: float, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    saved_args = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    torch.save(
        {
            "model": model.state_dict(),
            "class_to_idx": class_to_idx,
            "val_macro_f1": val_macro_f1,
            "args": saved_args,
        },
        path,
    )


def load_model_state(path: Path, model, device) -> None:
    with torch.serialization.safe_globals([PosixPath]):
        try:
            checkpoint = torch.load(path, map_location=device, weights_only=True)
        except TypeError:
            checkpoint = torch.load(path, map_location=device)
        except Exception as error:
            if "Weights only load failed" not in str(error):
                raise
            checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])


def train_stage(stage, epochs, model, train_loader, val_loader, criterion, optimizer, scheduler, device, args, class_to_idx, best_f1):
    metrics = []
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, f"{stage} epoch {epoch} train", args.max_batches)
        val_metrics = run_epoch(model, val_loader, criterion, None, device, f"{stage} epoch {epoch} val", args.max_batches)
        if scheduler:
            scheduler.step()
        log_epoch(stage, epoch, train_metrics, val_metrics)
        metrics.append({"stage": stage, "epoch": epoch, "train": train_metrics, "val": val_metrics})
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            save_checkpoint(args.output_dir / "checkpoints" / "best_model.pt", model, class_to_idx, best_f1, args)
    return best_f1, metrics


def plot_distribution(labels: list[str], values: list[float], title: str, ylabel: str, path: Path) -> None:
    plt.figure(figsize=(max(12, len(labels) * 0.35), 7))
    plt.bar(labels, values)
    plt.xticks(rotation=90)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_class_distribution(splits_dir: Path, output_dir: Path) -> None:
    counts_by_split = {}
    train_rows = []
    for split in ["train", "val", "test"]:
        with (splits_dir / f"{split}.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        counts_by_split[split] = Counter(row["train_label"] for row in rows)
        if split == "train":
            train_rows = rows
    labels = sorted(set().union(*(counts.keys() for counts in counts_by_split.values())))
    bottom = np.zeros(len(labels))
    plt.figure(figsize=(max(12, len(labels) * 0.35), 7))
    for split in ["train", "val", "test"]:
        values = np.array([counts_by_split[split].get(label, 0) for label in labels])
        plt.bar(labels, values, bottom=bottom, label=split)
        bottom += values
    plt.xticks(rotation=90)
    plt.ylabel("images")
    plt.title("Class distribution by split")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.savefig(output_dir / "class_distribution_before_augmentation.png", dpi=150)
    plt.close()

    weights_by_label = Counter()
    for row in train_rows:
        weights_by_label[row["train_label"]] += float(row.get("sample_weight", 1.0) or 1.0)
    total_weight = sum(weights_by_label.values()) or 1.0
    sampled = [len(train_rows) * weights_by_label[label] / total_weight for label in labels]
    plot_distribution(
        labels,
        sampled,
        "Expected train class exposure after weighted sampler",
        "images sampled per epoch",
        output_dir / "class_distribution_after_augmentation.png",
    )


def save_metric_curves(metrics: list[dict], output_dir: Path) -> None:
    if not metrics:
        return
    xs = list(range(1, len(metrics) + 1))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, key, title in [
        (axes[0, 0], "loss", "Loss"),
        (axes[0, 1], "accuracy", "Top-1 accuracy"),
        (axes[1, 0], "top3_accuracy", "Top-3 accuracy"),
        (axes[1, 1], "macro_f1", "Macro F1"),
    ]:
        axis.plot(xs, [row["train"][key] for row in metrics], label="train")
        axis.plot(xs, [row["val"][key] for row in metrics], label="val")
        axis.set_title(title)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "metrics_curves.png", dpi=150)
    plt.close(fig)


@torch.inference_mode()
def save_final_classification_report(
    model,
    loader,
    split: str,
    class_to_idx: dict[str, int],
    device,
    output_dir: Path,
    max_batches: int | None = None,
) -> None:
    model.eval()
    predictions = []
    targets = []
    total = min(len(loader), max_batches) if max_batches else len(loader)
    for batch_index, (images, labels) in enumerate(tqdm(loader, total=total, desc=f"final {split} report", leave=False)):
        if max_batches is not None and batch_index >= max_batches:
            break
        logits = model(images.to(device, non_blocking=True))
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(labels.tolist())

    idx_to_class = {index: label for label, index in class_to_idx.items()}
    labels = list(range(len(idx_to_class)))
    names = [idx_to_class[index] for index in labels]
    text = classification_report(targets, predictions, labels=labels, target_names=names, zero_division=0)
    report = classification_report(targets, predictions, labels=labels, target_names=names, output_dict=True, zero_division=0)
    print(f"final {split} classification report")
    print(text)
    (output_dir / f"{split}_classification_report.txt").write_text(text + "\n")
    (output_dir / f"{split}_classification_report.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    parser.add_argument("--epochs-stage1", type=int, default=5)
    parser.add_argument("--epochs-stage2", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "efficientnet_b3_40class_v1")
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clear_stale_evaluation_artifacts(args.output_dir)
    print(f"seed: {args.seed}")
    device = resolve_device(args.device)
    print(f"device: {device}")

    save_class_distribution(args.splits_dir, args.output_dir)
    train_loader, val_loader, test_loader, class_to_idx = build_dataloaders(
        args.splits_dir,
        args.batch_size,
        args.num_workers,
        args.output_dir,
    )
    print(f"train/val batches: {len(train_loader)}/{len(val_loader)}")

    model = make_model(len(class_to_idx)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    print(f"label_smoothing: {args.label_smoothing}")
    best_f1 = -1.0
    all_metrics = []

    set_backbone_trainable(model, False)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr_head)
    best_f1, stage_metrics = train_stage("stage1", args.epochs_stage1, model, train_loader, val_loader, criterion, optimizer, None, device, args, class_to_idx, best_f1)
    all_metrics.extend(stage_metrics)

    set_backbone_trainable(model, True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_finetune)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs_stage2))
    best_f1, stage_metrics = train_stage("stage2", args.epochs_stage2, model, train_loader, val_loader, criterion, optimizer, scheduler, device, args, class_to_idx, best_f1)
    all_metrics.extend(stage_metrics)

    (args.output_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2) + "\n")
    save_metric_curves(all_metrics, args.output_dir)
    checkpoint_path = args.output_dir / "checkpoints" / "best_model.pt"
    load_model_state(checkpoint_path, model, device)
    save_final_classification_report(model, val_loader, "val", class_to_idx, device, args.output_dir, args.max_batches)
    save_final_classification_report(model, test_loader, "test", class_to_idx, device, args.output_dir, args.max_batches)
    print(f"best val macro F1: {best_f1:.4f}")
    print(f"checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
