from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path, PosixPath

os.environ.setdefault("MPLCONFIGDIR", "/tmp")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b3
from tqdm.auto import tqdm

from dataset import CLASS_TO_IDX, PlantDataset, assert_no_overlap, isolated_output_dir
from preprocessing import get_transforms


ROOT = Path(__file__).resolve().parents[2]
CONFUSABLE = ["tomato", "potato", "pepper"]
STALE_EVALUATION_ARTIFACTS = [
    "train_confusion_matrix.csv",
    "train_confusion_matrix.png",
    "val_confusion_matrix.csv",
    "val_confusion_matrix.png",
]


def resolve_device(value: str) -> torch.device:
    if value:
        return torch.device(value)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_model(num_classes: int):
    model = efficientnet_b3(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def checkpoint_run_dir(checkpoint: Path) -> Path:
    return checkpoint.parent.parent if checkpoint.parent.name == "checkpoints" else checkpoint.parent


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(path: Path, device: torch.device):
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    context = safe_globals([PosixPath]) if safe_globals is not None else nullcontext()
    with context:
        try:
            checkpoint = torch.load(path, map_location=device, weights_only=True)
        except TypeError as error:
            raise RuntimeError("This PyTorch build does not support safe weights-only checkpoint loading") from error
    class_to_idx = checkpoint.get("class_to_idx", CLASS_TO_IDX)
    model = make_model(len(class_to_idx))
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, class_to_idx


def clear_stale_evaluation_artifacts(output_dir: Path) -> None:
    for relative_path in STALE_EVALUATION_ARTIFACTS:
        path = output_dir / relative_path
        if path.is_file() or path.is_symlink():
            path.unlink()


def read_split_labels(splits_dir: Path) -> set[str]:
    labels = set()
    for split in ["train", "val", "test"]:
        frame = pd.read_csv(splits_dir / f"{split}.csv", usecols=["train_label"])
        labels.update(frame["train_label"].dropna().astype(str))
    return labels


def validate_checkpoint_labels(splits_dir: Path, class_to_idx: dict[str, int]) -> None:
    split_labels = read_split_labels(splits_dir)
    checkpoint_labels = set(class_to_idx)
    missing_from_checkpoint = sorted(split_labels - checkpoint_labels)
    extra_in_checkpoint = sorted(checkpoint_labels - split_labels)
    if missing_from_checkpoint or extra_in_checkpoint:
        raise RuntimeError(
            "checkpoint class labels do not match split labels; "
            f"missing_from_checkpoint={missing_from_checkpoint}; "
            f"extra_in_checkpoint={extra_in_checkpoint}"
        )


def top3_predictions(logits) -> list[list[int]]:
    k = min(3, logits.size(1))
    return logits.topk(k, dim=1).indices.cpu().tolist()


@torch.inference_mode()
def predict(model, loader, device: torch.device, desc: str, max_batches: int | None = None):
    predictions = []
    top3 = []
    targets = []
    logits_parts = []
    total = min(len(loader), max_batches) if max_batches else len(loader)
    for batch_index, (images, labels) in enumerate(tqdm(loader, desc=desc, total=total, leave=False)):
        if max_batches is not None and batch_index >= max_batches:
            break
        logits = model(images.to(device, non_blocking=True))
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        top3.extend(top3_predictions(logits))
        targets.extend(labels.tolist())
        logits_parts.append(logits.detach().cpu().numpy())
    logits_array = np.concatenate(logits_parts, axis=0) if logits_parts else np.empty((0, 0), dtype=np.float32)
    return targets, predictions, top3, logits_array


def split_path(output_dir: Path, split: str, name: str) -> Path:
    return output_dir / name if split == "test" else output_dir / f"{split}_{name}"


def save_confusion_matrix(output_dir: Path, split: str, matrix, labels: list[str]) -> None:
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(split_path(output_dir, split, "confusion_matrix.csv"))
    size = max(10, min(22, len(labels) * 0.42))
    plt.figure(figsize=(size, size))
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
    plt.figure(figsize=(9, max(8, len(labels) * 0.28)))
    sns.heatmap(plot_frame, annot=True, fmt=".3f", cmap="Greens", vmin=0, vmax=1)
    plt.title(f"{split} classification report")
    plt.tight_layout()
    plt.savefig(split_path(output_dir, split, "classification_report.png"), dpi=150)
    plt.close()


def top3_accuracy(targets: list[int], top3: list[list[int]]) -> float:
    if not targets:
        return 0.0
    return sum(target in guesses for target, guesses in zip(targets, top3)) / len(targets)


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if logits.size == 0:
        return logits
    scaled = logits.astype(np.float64) / max(float(temperature), 1e-6)
    scaled -= scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def calibration_table(probs: np.ndarray, targets: list[int], bins: int) -> dict:
    if probs.size == 0:
        return {"n": 0, "bins": bins, "accuracy": 0.0, "mean_confidence": 0.0, "expected_calibration_error": 0.0, "maximum_calibration_error": 0.0, "bin_rows": []}
    targets_array = np.asarray(targets)
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = predictions == targets_array
    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_index = np.digitize(confidence, edges[1:-1], right=True)
    rows = []
    ece = 0.0
    mce = 0.0
    for index in range(bins):
        mask = bin_index == index
        count = int(mask.sum())
        if count:
            mean_confidence = float(confidence[mask].mean())
            accuracy = float(correct[mask].mean())
            gap = abs(accuracy - mean_confidence)
            ece += gap * count / len(targets_array)
            mce = max(mce, gap)
        else:
            mean_confidence = accuracy = gap = None
        rows.append(
            {
                "bin": index + 1,
                "bin_lower": float(edges[index]),
                "bin_upper": float(edges[index + 1]),
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
                "absolute_gap": gap,
            }
        )
    high_confidence = []
    for threshold in [0.80, 0.90, 0.95, 0.99]:
        mask = confidence >= threshold
        count = int(mask.sum())
        high_confidence.append(
            {
                "threshold": threshold,
                "count": count,
                "accuracy": float(correct[mask].mean()) if count else None,
                "wrong": int((~correct[mask]).sum()) if count else 0,
            }
        )
    return {
        "n": int(len(targets_array)),
        "bins": int(bins),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(confidence.mean()),
        "expected_calibration_error": float(ece),
        "maximum_calibration_error": float(mce),
        "high_confidence_thresholds": high_confidence,
        "bin_rows": rows,
    }


def save_calibration_artifacts(output_dir: Path, prefix: str, calibration: dict) -> None:
    payload = {key: value for key, value in calibration.items() if key != "bin_rows"}
    (output_dir / f"{prefix}.json").write_text(json.dumps(payload, indent=2) + "\n")
    pd.DataFrame(calibration["bin_rows"]).to_csv(output_dir / f"{prefix}_bins.csv", index=False)
    reliability_name = prefix.replace("calibration_", "reliability_")
    plot_reliability(calibration, output_dir / f"{reliability_name}.png")


def plot_reliability(calibration: dict, path: Path) -> None:
    rows = [row for row in calibration["bin_rows"] if row["count"] > 0]
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#4b5563", linewidth=1.2, label="perfect calibration")
    if rows:
        xs = [row["mean_confidence"] for row in rows]
        ys = [row["accuracy"] for row in rows]
        ax.bar(xs, ys, width=0.055, color="#2563eb", alpha=0.72, label="observed accuracy")
        ax.scatter(xs, ys, color="#111827", s=22, zorder=3)
        for row in rows:
            ax.text(row["mean_confidence"], max(0.02, row["accuracy"] - 0.045), str(row["count"]), ha="center", va="top", fontsize=7)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(f"Reliability diagram | ECE={calibration['expected_calibration_error']:.4f}")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def fit_temperature(logits: np.ndarray, targets: list[int], device: torch.device) -> float:
    if logits.size == 0:
        return 1.0
    logits_tensor = torch.as_tensor(logits, dtype=torch.float32, device=device)
    targets_tensor = torch.as_tensor(targets, dtype=torch.long, device=device)
    log_temperature = torch.zeros((), device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=50, line_search_fn="strong_wolfe")
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(logits_tensor / log_temperature.exp(), targets_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(1e-3, 100.0).cpu())


def select_acceptance_threshold(probs: np.ndarray, targets: list[int], target_precision: float) -> dict:
    if not 0 < target_precision <= 1:
        raise ValueError("target precision must be in (0, 1]")
    if probs.size == 0:
        return {
            "target_precision": target_precision,
            "target_achieved": False,
            "threshold": None,
            "validation_precision": None,
            "validation_coverage": 0.0,
            "validation_accepted": 0,
            "validation_total": 0,
        }
    targets_array = np.asarray(targets)
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == targets_array
    best = None
    for threshold in sorted(np.unique(confidence)):
        accepted = confidence >= threshold
        accepted_count = int(accepted.sum())
        if not accepted_count:
            continue
        precision = float(correct[accepted].mean())
        if precision >= target_precision:
            best = {
                "target_precision": target_precision,
                "target_achieved": True,
                "threshold": float(threshold),
                "validation_precision": precision,
                "validation_coverage": accepted_count / len(targets_array),
                "validation_accepted": accepted_count,
                "validation_total": int(len(targets_array)),
            }
            break
    if best is not None:
        return best
    return {
        "target_precision": target_precision,
        "target_achieved": False,
        "threshold": None,
        "validation_precision": None,
        "validation_coverage": 0.0,
        "validation_accepted": 0,
        "validation_total": int(len(targets_array)),
    }


def topk_labels_and_scores(probs: np.ndarray, labels: list[str], k: int = 3) -> tuple[list[str], list[str]]:
    order = np.argsort(-probs)[: min(k, len(probs))]
    return [labels[index] for index in order], [f"{float(probs[index]):.6f}" for index in order]


def save_prediction_csv(
    output_dir: Path,
    split: str,
    rows: list[dict],
    targets: list[int],
    raw_probs: np.ndarray,
    calibrated_probs: np.ndarray,
    labels: list[str],
    threshold: float | None,
) -> None:
    records = []
    for index, row in enumerate(rows):
        raw_top3_labels, raw_top3_scores = topk_labels_and_scores(raw_probs[index], labels)
        calibrated_top3_labels, calibrated_top3_scores = topk_labels_and_scores(calibrated_probs[index], labels)
        pred_index = int(calibrated_probs[index].argmax())
        calibrated_confidence = float(calibrated_probs[index, pred_index])
        auto_accept = threshold is not None and calibrated_confidence >= threshold
        if auto_accept:
            review_reason = ""
        elif threshold is None:
            review_reason = "acceptance_target_unattainable"
        else:
            review_reason = f"calibrated_confidence_below_{threshold:.6f}"
        records.append(
            {
                "row_index": index,
                "local_path": row.get("local_path", ""),
                "true_label": labels[targets[index]],
                "pred_label": labels[pred_index],
                "correct": labels[targets[index]] == labels[pred_index],
                "raw_confidence": float(raw_probs[index].max()),
                "calibrated_confidence": calibrated_confidence,
                "confidence": calibrated_confidence,
                "top3_labels": ";".join(calibrated_top3_labels),
                "top3_calibrated_scores": ";".join(calibrated_top3_scores),
                "top3_raw_scores": ";".join(raw_top3_scores),
                "raw_top3_labels": ";".join(raw_top3_labels),
                "auto_accept": auto_accept,
                "review_reason": review_reason,
                "source": row.get("source", ""),
                "observation_id": row.get("observation_id", ""),
                "source_record_id": row.get("source_record_id", ""),
                "photo_id": row.get("photo_id", ""),
                "quality_grade": row.get("quality_grade", ""),
                "taxon_name": row.get("taxon_name", ""),
            }
        )
    pd.DataFrame(records).to_csv(split_path(output_dir, split, "predictions_calibrated.csv"), index=False)


def save_logits_npz(output_dir: Path, split: str, logits: np.ndarray, targets: list[int], predictions: list[int], top3: list[list[int]]) -> None:
    np.savez_compressed(
        split_path(output_dir, split, "logits.npz"),
        logits=logits.astype(np.float32),
        targets=np.asarray(targets, dtype=np.int64),
        predictions=np.asarray(predictions, dtype=np.int64),
        top3=np.asarray(top3, dtype=np.int64),
    )


def source_metrics(rows: list[dict], targets: list[int], predictions: list[int], top3: list[list[int]], split: str, output_dir: Path) -> list[dict]:
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[str(row.get("source", ""))].append(index)
    table = []
    for source, indexes in sorted(grouped.items()):
        y_true = [targets[index] for index in indexes]
        y_pred = [predictions[index] for index in indexes]
        guesses = [top3[index] for index in indexes]
        table.append(
            {
                "split": split,
                "source": source,
                "images": len(indexes),
                "accuracy": accuracy_score(y_true, y_pred),
                "top3_accuracy": top3_accuracy(y_true, guesses),
                "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            }
        )
    pd.DataFrame(table).to_csv(split_path(output_dir, split, "source_metrics.csv"), index=False)
    return table


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if total == 0:
        return None, None
    p_hat = successes / total
    denom = 1 + z**2 / total
    center = (p_hat + z**2 / (2 * total)) / denom
    margin = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * total)) / total) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def class_uncertainty_table(matrix: np.ndarray, report: dict, labels: list[str]) -> list[dict]:
    table = []
    for index, label in enumerate(labels):
        support = int(matrix[index].sum())
        correct = int(matrix[index, index])
        lower, upper = wilson_interval(correct, support)
        width = None if lower is None or upper is None else upper - lower
        values = report.get(label, {})
        table.append(
            {
                "class": label,
                "support": support,
                "correct": correct,
                "errors": support - correct,
                "precision": float(values.get("precision", 0.0)),
                "recall": float(values.get("recall", 0.0)),
                "f1_score": float(values.get("f1-score", 0.0)),
                "recall_ci95_lower": lower,
                "recall_ci95_upper": upper,
                "recall_ci95_width": width,
                "audit_note": "too few test samples" if support < 100 else ("wide interval" if width is not None and width > 0.15 else "moderate uncertainty"),
            }
        )
    return table


def bootstrap_metric_intervals(
    rows: list[dict],
    targets: list[int],
    predictions: list[int],
    class_ids: list[int],
    tail_class_ids: list[int],
    samples: int,
    seed: int,
) -> dict:
    if samples <= 0 or not rows:
        return {}
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        identifier = f"{row.get('source', '')}:{row.get('source_record_id') or row.get('observation_id') or row.get('local_path')}"
        grouped[identifier].append(index)
    groups = list(grouped.values())
    rng = np.random.default_rng(seed)
    y_true = np.asarray(targets)
    y_pred = np.asarray(predictions)
    values = defaultdict(list)
    for _ in range(samples):
        indexes = np.concatenate([groups[index] for index in rng.integers(0, len(groups), len(groups))])
        sampled_true = y_true[indexes]
        sampled_pred = y_pred[indexes]
        values["accuracy"].append(accuracy_score(sampled_true, sampled_pred))
        values["macro_f1"].append(f1_score(sampled_true, sampled_pred, labels=class_ids, average="macro", zero_division=0))
        values["macro_recall"].append(recall_score(sampled_true, sampled_pred, labels=class_ids, average="macro", zero_division=0))
        values["tail_macro_recall"].append(
            recall_score(sampled_true, sampled_pred, labels=tail_class_ids, average="macro", zero_division=0)
        )
    return {
        name: {"lower": float(np.quantile(metric_values, 0.025)), "upper": float(np.quantile(metric_values, 0.975))}
        for name, metric_values in values.items()
    }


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


def evaluate_split(model, split: str, csv_path: Path, labels: list[str], class_to_idx: dict[str, int], tail_class_ids: list[int], device: torch.device, args):
    dataset = PlantDataset(csv_path, get_transforms("test"), class_to_idx=class_to_idx)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False, pin_memory=torch.cuda.is_available())
    targets, predictions, top3, logits = predict(model, loader, device, split, args.max_batches)
    rows = dataset.rows[: len(targets)]
    class_ids = list(range(len(labels)))
    metrics = {
        "accuracy": accuracy_score(targets, predictions),
        "top3_accuracy": top3_accuracy(targets, top3),
        "macro_f1": f1_score(targets, predictions, labels=class_ids, average="macro", zero_division=0),
        "macro_recall": recall_score(targets, predictions, labels=class_ids, average="macro", zero_division=0),
        "tail_macro_recall": recall_score(targets, predictions, labels=tail_class_ids, average="macro", zero_division=0),
        "weighted_f1": f1_score(targets, predictions, average="weighted", zero_division=0),
    }
    bootstrap = bootstrap_metric_intervals(
        rows,
        targets,
        predictions,
        class_ids,
        tail_class_ids,
        args.bootstrap_samples if split != "train" else 0,
        args.seed,
    )
    report = classification_report(targets, predictions, labels=class_ids, target_names=labels, output_dict=True, zero_division=0)
    text_report = classification_report(targets, predictions, labels=class_ids, target_names=labels, zero_division=0)
    matrix = confusion_matrix(targets, predictions, labels=class_ids)

    print(f"{split} accuracy: {metrics['accuracy']:.4f}")
    print(f"{split} top3_accuracy: {metrics['top3_accuracy']:.4f}")
    print(f"{split} macro_f1: {metrics['macro_f1']:.4f}")
    print(f"{split} macro_recall: {metrics['macro_recall']:.4f}")
    print(f"{split} tail_macro_recall: {metrics['tail_macro_recall']:.4f}")
    print(f"{split} weighted_f1: {metrics['weighted_f1']:.4f}")
    print(text_report)

    save_classification_report(args.output_dir, split, report, labels)
    source_table = source_metrics(rows, targets, predictions, top3, split, args.output_dir)
    uncertainty_table = class_uncertainty_table(matrix, report, labels)
    pd.DataFrame(uncertainty_table).to_csv(split_path(args.output_dir, split, "class_uncertainty.csv"), index=False)
    save_logits_npz(args.output_dir, split, logits, targets, predictions, top3)
    return rows, targets, predictions, top3, logits, metrics, bootstrap, report, matrix, source_table, uncertainty_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs" / "efficientnet_b3_40class_v1" / "checkpoints" / "best_model.pt")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--calibration-bins", type=int, default=15)
    parser.add_argument("--target-accept-precision", type=float, default=0.95)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_batches is not None and args.max_batches <= 0:
        parser.error("--max-batches must be positive")
    if not 0 < args.target_accept_precision <= 1:
        parser.error("--target-accept-precision must be in (0, 1]")

    if args.output_dir is None:
        args.output_dir = checkpoint_run_dir(args.checkpoint)
    args.output_dir = isolated_output_dir(args.output_dir, args.max_batches)
    if args.max_batches is not None:
        print(f"smoke artifacts isolated at: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assert_no_overlap(args.splits_dir / "train.csv", args.splits_dir / "val.csv", args.splits_dir / "test.csv")
    device = resolve_device(args.device)
    model, class_to_idx = load_checkpoint(args.checkpoint, device)
    validate_checkpoint_labels(args.splits_dir, class_to_idx)
    clear_stale_evaluation_artifacts(args.output_dir)
    idx_to_class = {index: label for label, index in class_to_idx.items()}
    labels = [idx_to_class[index] for index in range(len(idx_to_class))]
    train_counts = Counter(pd.read_csv(args.splits_dir / "train.csv", usecols=["train_label"])["train_label"])
    tail_labels = sorted(label for label, count in train_counts.items() if count < 600)
    tail_class_ids = [class_to_idx[label] for label in tail_labels]
    print(f"tail classes (<600 train images): {tail_labels}")

    results = {}
    split_outputs = {}
    test_rows = test_targets = test_predictions = None
    for split in ["train", "val", "test"]:
        rows, targets, predictions, top3, logits, metrics, bootstrap, report, matrix, source_table, uncertainty_table = evaluate_split(
            model,
            split,
            args.splits_dir / f"{split}.csv",
            labels,
            class_to_idx,
            tail_class_ids,
            device,
            args,
        )
        results[split] = {
            "metrics": metrics,
            "bootstrap_ci95": bootstrap,
            "classification_report": report,
            "source_metrics": source_table,
            "class_uncertainty": uncertainty_table,
        }
        split_outputs[split] = {"rows": rows, "targets": targets, "predictions": predictions, "top3": top3, "logits": logits}
        if split == "test":
            test_rows, test_targets, test_predictions = rows, targets, predictions
            save_confusion_matrix(args.output_dir, split, matrix, labels)

    temperature = fit_temperature(split_outputs["val"]["logits"], split_outputs["val"]["targets"], device)
    val_raw_probs = softmax_np(split_outputs["val"]["logits"])
    val_calibrated_probs = softmax_np(split_outputs["val"]["logits"], temperature)
    test_raw_probs = softmax_np(split_outputs["test"]["logits"])
    test_calibrated_probs = softmax_np(split_outputs["test"]["logits"], temperature)
    calibration_before = calibration_table(test_raw_probs, split_outputs["test"]["targets"], args.calibration_bins)
    calibration_after = calibration_table(test_calibrated_probs, split_outputs["test"]["targets"], args.calibration_bins)
    val_calibration_before = calibration_table(val_raw_probs, split_outputs["val"]["targets"], args.calibration_bins)
    val_calibration_after = calibration_table(val_calibrated_probs, split_outputs["val"]["targets"], args.calibration_bins)
    save_calibration_artifacts(args.output_dir, "calibration_before", calibration_before)
    save_calibration_artifacts(args.output_dir, "calibration_after_temperature", calibration_after)

    acceptance_policy = select_acceptance_threshold(val_calibrated_probs, split_outputs["val"]["targets"], args.target_accept_precision)
    threshold = acceptance_policy["threshold"]
    save_prediction_csv(args.output_dir, "val", split_outputs["val"]["rows"], split_outputs["val"]["targets"], val_raw_probs, val_calibrated_probs, labels, threshold)
    save_prediction_csv(args.output_dir, "test", split_outputs["test"]["rows"], split_outputs["test"]["targets"], test_raw_probs, test_calibrated_probs, labels, threshold)
    checkpoint_info = {"path": str(args.checkpoint.resolve()), "sha256": file_sha256(args.checkpoint)}
    calibration_payload = {
        "checkpoint": checkpoint_info,
        "temperature": temperature,
        "validation_before": {key: value for key, value in val_calibration_before.items() if key != "bin_rows"},
        "validation_after_temperature": {key: value for key, value in val_calibration_after.items() if key != "bin_rows"},
        "test_before": {key: value for key, value in calibration_before.items() if key != "bin_rows"},
        "test_after_temperature": {key: value for key, value in calibration_after.items() if key != "bin_rows"},
        "acceptance_policy": acceptance_policy,
    }
    acceptance_payload = {**acceptance_policy, "checkpoint": checkpoint_info}
    calibration_paths = {args.output_dir / "temperature_calibration.json"}
    acceptance_paths = {args.output_dir / "acceptance_thresholds.json"}
    if args.max_batches is None:
        calibration_paths.add(args.checkpoint.parent / "temperature_calibration.json")
        acceptance_paths.add(args.checkpoint.parent / "acceptance_thresholds.json")
    for path in calibration_paths:
        path.write_text(json.dumps(calibration_payload, indent=2) + "\n")
    for path in acceptance_paths:
        path.write_text(json.dumps(acceptance_payload, indent=2) + "\n")
    results["test"]["calibration_before"] = calibration_payload["test_before"]
    results["test"]["calibration_after_temperature"] = calibration_payload["test_after_temperature"]
    results["val"]["calibration_before"] = calibration_payload["validation_before"]
    results["val"]["calibration_after_temperature"] = calibration_payload["validation_after_temperature"]
    print(f"temperature: {temperature:.4f}")
    print(f"test ECE before/after: {calibration_before['expected_calibration_error']:.4f}/{calibration_after['expected_calibration_error']:.4f}")
    if threshold is None:
        print(f"acceptance disabled: validation could not achieve precision {args.target_accept_precision:.2f}")
    else:
        print(
            "acceptance threshold: "
            f"{threshold:.4f} for target precision {args.target_accept_precision:.2f} "
            f"(val precision={acceptance_policy['validation_precision']}, coverage={acceptance_policy['validation_coverage']:.4f})"
        )

    phenology = phenology_table(test_rows, test_targets, test_predictions, idx_to_class)
    print("phenology-stratified accuracy")
    for row in phenology:
        print(row)

    payload = {"splits": results, "phenology_accuracy": phenology, "temperature_calibration": calibration_payload}
    (args.output_dir / "evaluation_report.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
