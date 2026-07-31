from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from collections import Counter
from contextlib import nullcontext
from pathlib import Path, PosixPath

os.environ.setdefault("MPLCONFIGDIR", "/tmp")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score, recall_score
from torch import nn
from torch.nn import functional as F
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3
from tqdm.auto import tqdm

from dataset import build_dataloaders, build_supcon_loader, isolated_output_dir


ROOT = Path(__file__).resolve().parents[2]
MIN_SUPCON_TEMPERATURE = 1e-6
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
    "class_distribution_before_augmentation.png",
    "class_distribution_after_augmentation.png",
    "supcon_metrics.json",
    "supcon_loss.png",
    "training_loss.png",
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


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(inplace=True),
            nn.Linear(input_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.layers(features), dim=1)


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        if not math.isfinite(temperature) or temperature < MIN_SUPCON_TEMPERATURE:
            raise ValueError(f"SupCon temperature must be finite and at least {MIN_SUPCON_TEMPERATURE}")
        self.temperature = temperature

    def forward(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or targets.ndim != 1 or features.size(0) != targets.size(0):
            raise ValueError("SupCon expects features [batch, dim] and targets [batch]")

        features = F.normalize(features, dim=1)
        logits = features @ features.T / self.temperature
        not_self = ~torch.eye(features.size(0), dtype=torch.bool, device=features.device)
        positive_mask = targets[:, None].eq(targets[None, :]) & not_self
        positive_counts = positive_mask.sum(dim=1)
        if torch.any(positive_counts == 0):
            raise ValueError("every SupCon sample must have a same-class positive in its batch")

        log_denominator = torch.logsumexp(logits.masked_fill(~not_self, -torch.inf), dim=1)
        log_probabilities = logits - log_denominator[:, None]
        loss = -((log_probabilities * positive_mask).sum(dim=1) / positive_counts).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("SupCon loss became non-finite")
        return loss


def extract_features(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    features = model.features(images)
    return torch.flatten(model.avgpool(features), 1)


def set_backbone_trainable(model, trainable: bool) -> None:
    for parameter in model.features.parameters():
        parameter.requires_grad = trainable


def set_model_mode(model, training: bool, freeze_backbone: bool = False) -> None:
    model.train(training)
    if training and freeze_backbone:
        model.features.eval()


def topk_correct(logits, labels, k: int) -> int:
    k = min(k, logits.size(1))
    return logits.topk(k, dim=1).indices.eq(labels[:, None]).any(dim=1).sum().item()


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    desc: str,
    max_batches: int | None = None,
    freeze_backbone: bool = False,
):
    training = optimizer is not None
    set_model_mode(model, training, freeze_backbone)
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

    class_ids = list(range(len(loader.dataset.class_to_idx)))
    return {
        "loss": running_loss / max(1, seen),
        "accuracy": correct / max(1, seen),
        "top3_accuracy": top3 / max(1, seen),
        "macro_f1": f1_score(targets, predictions, labels=class_ids, average="macro", zero_division=0) if targets else 0.0,
        "macro_recall": recall_score(targets, predictions, labels=class_ids, average="macro", zero_division=0) if targets else 0.0,
    }


def log_epoch(
    stage: str,
    epoch: int,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
) -> None:
    print(
        f"{stage} epoch {epoch:02d} | "
        f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} train_top3={train_metrics['top3_accuracy']:.4f} "
        f"train_macro_f1={train_metrics['macro_f1']:.4f} | "
        f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} val_top3={val_metrics['top3_accuracy']:.4f} "
        f"val_macro_f1={val_metrics['macro_f1']:.4f} "
        f"val_macro_recall={val_metrics['macro_recall']:.4f}"
    )


def save_checkpoint(
    path: Path,
    model,
    class_to_idx,
    val_metrics: dict[str, float],
    args,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    saved_args = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    payload = {
        "model": model.state_dict(),
        "class_to_idx": class_to_idx,
        "val_macro_f1": val_metrics["macro_f1"],
        "selection_metric": "macro_f1",
        "selection_score": val_metrics["macro_f1"],
        "args": saved_args,
    }
    torch.save(payload, path)


def load_model_state(path: Path, model, device) -> dict:
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    context = safe_globals([PosixPath]) if safe_globals is not None else nullcontext()
    with context:
        try:
            checkpoint = torch.load(path, map_location=device, weights_only=True)
        except TypeError as error:
            raise RuntimeError("This PyTorch build does not support safe weights-only checkpoint loading") from error
    model.load_state_dict(checkpoint["model"])
    return checkpoint


def train_stage(
    stage,
    epochs,
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    args,
    class_to_idx,
    best_score,
    early_stopping_patience: int | None = None,
):
    metrics = []
    epochs_without_improvement = 0
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            f"{stage} epoch {epoch} train",
            args.max_batches,
            freeze_backbone=stage == "stage1",
        )
        val_metrics = run_epoch(model, val_loader, criterion, None, device, f"{stage} epoch {epoch} val", args.max_batches)
        if scheduler:
            scheduler.step()
        log_epoch(stage, epoch, train_metrics, val_metrics)
        metrics.append({"stage": stage, "epoch": epoch, "train": train_metrics, "val": val_metrics})
        if val_metrics["macro_f1"] > best_score:
            best_score = val_metrics["macro_f1"]
            epochs_without_improvement = 0
            save_checkpoint(
                args.output_dir / "checkpoints" / "best_model.pt",
                model,
                class_to_idx,
                val_metrics,
                args,
            )
        elif early_stopping_patience is not None:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stopping_patience:
                print(
                    f"early stopping {stage} after epoch {epoch}: "
                    f"validation macro_f1 did not improve for {early_stopping_patience} epochs"
                )
                break
    return best_score, metrics


def train_supcon(model, loader, device, args) -> list[dict[str, float | int]]:
    projection = ProjectionHead(model.classifier[-1].in_features, args.supcon_projection_dim).to(device)
    criterion = SupConLoss(args.supcon_temperature)
    parameters = [*model.features.parameters(), *projection.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr_supcon, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs_supcon))
    metrics = []
    set_backbone_trainable(model, True)

    for epoch in range(1, args.epochs_supcon + 1):
        model.train()
        projection.train()
        total = min(len(loader), args.max_batches) if args.max_batches else len(loader)
        running_loss = 0.0
        seen = 0
        for batch_index, (images, targets) in enumerate(
            tqdm(loader, total=total, desc=f"supcon epoch {epoch} train", leave=False)
        ):
            if args.max_batches is not None and batch_index >= args.max_batches:
                break
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            embeddings = projection(extract_features(model, images))
            loss = criterion(embeddings, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * targets.size(0)
            seen += targets.size(0)

        scheduler.step()
        mean_loss = running_loss / max(1, seen)
        metrics.append({"epoch": epoch, "loss": mean_loss})
        print(f"supcon epoch {epoch:02d} | train_loss={mean_loss:.4f}")

    return metrics


def save_loss_plot(
    series: dict[str, list[float]],
    title: str,
    path: Path,
) -> None:
    plt.figure(figsize=(9, 6))
    for label, values in series.items():
        plt.plot(range(1, len(values) + 1), values, marker="o", label=label)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_class_distribution(splits_dir: Path, output_dir: Path) -> None:
    counts_by_split = {}
    for split in ["train", "val", "test"]:
        with (splits_dir / f"{split}.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        counts_by_split[split] = Counter(row["train_label"] for row in rows)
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
    plt.close()


def save_metric_curves(metrics: list[dict], output_dir: Path) -> None:
    if not metrics:
        return
    xs = list(range(1, len(metrics) + 1))
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for axis, key, title in [
        (axes[0, 0], "accuracy", "Top-1 accuracy"),
        (axes[0, 1], "top3_accuracy", "Top-3 accuracy"),
        (axes[1, 0], "macro_f1", "Macro F1"),
        (axes[1, 1], "macro_recall", "Macro recall"),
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


def save_training_loss(metrics: list[dict], output_dir: Path) -> None:
    save_loss_plot(
        {
            "train": [row["train"]["loss"] for row in metrics],
            "validation": [row["val"]["loss"] for row in metrics],
        },
        "Cross-entropy training loss",
        output_dir / "training_loss.png",
    )


def save_supcon_metrics(metrics: list[dict[str, float | int]], output_dir: Path) -> None:
    (output_dir / "supcon_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    save_loss_plot(
        {"train": [float(row["loss"]) for row in metrics]},
        "SupCon pretraining loss",
        output_dir / "supcon_loss.png",
    )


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
    parser = argparse.ArgumentParser(
        description="Train the V7 EfficientNet-B3 recipe: SupCon, CE, and TrivialAugment."
    )
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    parser.add_argument("--epochs-stage1", type=int, default=5)
    parser.add_argument("--epochs-stage2", type=int, default=15)
    parser.add_argument("--epochs-supcon", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "efficientnet_b3_v7_supcon_ce_trivial",
    )
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--lr-supcon", type=float, default=1e-4)
    parser.add_argument("--supcon-temperature", type=float, default=0.07)
    parser.add_argument("--supcon-projection-dim", type=int, default=128)
    parser.add_argument("--supcon-classes-per-batch", type=int, default=16)
    parser.add_argument("--supcon-samples-per-class", type=int, default=4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=4)
    parser.add_argument("--olive-train-cap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.early_stopping_patience <= 0:
        parser.error("--early-stopping-patience must be positive")
    if min(args.epochs_supcon, args.epochs_stage1, args.epochs_stage2) <= 0:
        parser.error("all epoch counts must be positive")
    if any(
        not math.isfinite(learning_rate) or learning_rate <= 0
        for learning_rate in (args.lr_head, args.lr_finetune, args.lr_supcon)
    ):
        parser.error("all learning rates must be finite and positive")
    if not 0 <= args.label_smoothing < 1:
        parser.error("--label-smoothing must be in [0, 1)")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and non-negative")
    if args.olive_train_cap <= 0:
        parser.error("--olive-train-cap must be positive")
    if (
        not math.isfinite(args.supcon_temperature)
        or args.supcon_temperature < MIN_SUPCON_TEMPERATURE
        or args.supcon_projection_dim <= 0
        or args.supcon_classes_per_batch < 2
        or args.supcon_samples_per_class < 2
    ):
        parser.error(
            "SupCon requires a finite temperature of at least "
            f"{MIN_SUPCON_TEMPERATURE}, a positive projection dimension, and at least "
            "two classes and samples per class"
        )
    if args.max_batches is not None and args.max_batches <= 0:
        parser.error("--max-batches must be positive")

    set_seed(args.seed)
    args.output_dir = isolated_output_dir(args.output_dir, args.max_batches)
    if args.max_batches is not None:
        print(f"smoke artifacts isolated at: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clear_stale_evaluation_artifacts(args.output_dir)
    print(f"seed: {args.seed}")
    device = resolve_device(args.device)
    print(f"device: {device}")

    save_class_distribution(args.splits_dir, args.output_dir)
    train_loader, val_loader, class_to_idx = build_dataloaders(
        args.splits_dir,
        args.batch_size,
        args.num_workers,
        args.output_dir,
        args.seed,
    )
    print(f"train/val batches: {len(train_loader)}/{len(val_loader)}")

    counts_by_label = Counter(row["train_label"] for row in train_loader.dataset.rows)
    if counts_by_label["olive"] > args.olive_train_cap:
        raise RuntimeError(
            f"olive training count is {counts_by_label['olive']}, expected at most {args.olive_train_cap}; "
            "rerun src/data/03_split_dataset.py"
        )
    print("recipe: SupCon + cross-entropy + TrivialAugment")

    model = make_model(len(class_to_idx)).to(device)
    criterion = nn.CrossEntropyLoss(
        label_smoothing=args.label_smoothing,
    )
    print(f"label_smoothing/weight_decay: {args.label_smoothing}/{args.weight_decay}")
    best_score = -1.0
    all_metrics = []

    supcon_loader = build_supcon_loader(
        train_loader.dataset,
        args.supcon_classes_per_batch,
        args.supcon_samples_per_class,
        args.num_workers,
        args.seed,
    )
    print(
        f"supcon: epochs={args.epochs_supcon} batches={len(supcon_loader)} "
        f"batch={args.supcon_classes_per_batch}x{args.supcon_samples_per_class} "
        f"temperature={args.supcon_temperature}"
    )
    save_supcon_metrics(train_supcon(model, supcon_loader, device, args), args.output_dir)

    set_backbone_trainable(model, False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr_head, weight_decay=args.weight_decay)
    best_score, stage_metrics = train_stage(
        "stage1",
        args.epochs_stage1,
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        None,
        device,
        args,
        class_to_idx,
        best_score,
    )
    all_metrics.extend(stage_metrics)

    set_backbone_trainable(model, True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_finetune, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs_stage2))
    best_score, stage_metrics = train_stage(
        "stage2",
        args.epochs_stage2,
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        device,
        args,
        class_to_idx,
        best_score,
        args.early_stopping_patience,
    )
    all_metrics.extend(stage_metrics)

    (args.output_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2) + "\n")
    save_training_loss(all_metrics, args.output_dir)
    save_metric_curves(all_metrics, args.output_dir)
    checkpoint_path = args.output_dir / "checkpoints" / "best_model.pt"
    checkpoint = load_model_state(checkpoint_path, model, device)
    save_final_classification_report(model, val_loader, "val", class_to_idx, device, args.output_dir, args.max_batches)
    print(f"best checkpoint val macro_f1: {checkpoint['val_macro_f1']:.4f}")
    print(f"checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
