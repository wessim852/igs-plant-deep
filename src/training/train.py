from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3
from tqdm.auto import tqdm

from dataset import build_dataloaders


ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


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


def run_epoch(model, loader, criterion, optimizer, device, desc: str, max_batches: int | None = None):
    training = optimizer is not None
    model.train(training)
    total = min(len(loader), max_batches) if max_batches else len(loader)
    running_loss = 0.0
    correct = 0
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
        seen += batch_size
        predictions.extend(pred.detach().cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())

    return {
        "loss": running_loss / max(1, seen),
        "accuracy": correct / max(1, seen),
        "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0) if targets else 0.0,
    }


def log_epoch(stage: str, epoch: int, train_metrics: dict[str, float], val_metrics: dict[str, float]) -> None:
    print(
        f"{stage} epoch {epoch:02d} | "
        f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} train_macro_f1={train_metrics['macro_f1']:.4f} | "
        f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}"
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    parser.add_argument("--epochs-stage1", type=int, default=5)
    parser.add_argument("--epochs-stage2", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "efficientnet_b3_whole_plant")
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"seed: {args.seed}")
    device = resolve_device(args.device)
    print(f"device: {device}")

    train_loader, val_loader, _test_loader, class_to_idx = build_dataloaders(args.splits_dir, args.batch_size, args.num_workers, args.output_dir)
    print(f"train/val batches: {len(train_loader)}/{len(val_loader)}")

    model = make_model(len(class_to_idx)).to(device)
    criterion = nn.CrossEntropyLoss()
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
    print(f"best val macro F1: {best_f1:.4f}")
    print(f"checkpoint: {args.output_dir / 'checkpoints' / 'best_model.pt'}")


if __name__ == "__main__":
    main()
