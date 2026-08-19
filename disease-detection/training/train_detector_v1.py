from __future__ import annotations

import argparse
import math
import os
from collections import Counter
from pathlib import Path

import albumentations as A
import torch
from PIL import Image
from torch.utils.data import WeightedRandomSampler
from ultralytics import YOLO
from ultralytics.data import utils as data_utils
from ultralytics.data.build import InfiniteDataLoader, seed_worker
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils.torch_utils import torch_distributed_zero_first


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "detector-v1-crop-specific" / "splits" / "data.yaml"
DEFAULT_PROJECT = ROOT / "detector-v1-crop-specific" / "runs"
IRFS_REPEAT_THRESHOLD = 0.05
MAX_IRFS_REPEAT_FACTOR = 3.0
DEFAULT_NEGATIVE_FRACTION = 0.20
MINORITY_WEIGHTS = {
    4: 2.0,  # olive_leaf_spot
    7: 3.0,  # pepper_powdery_mildew
    8: 4.0,  # pepper_phytophthora_blight
    11: 3.0,  # wheat_leaf_rust
    12: 3.0,  # wheat_stem_rust
    13: 1.5,  # wheat_stripe_rust
    14: 2.0,  # wheat_septoria_leaf_blotch
    15: 2.0,  # wheat_powdery_mildew
    16: 1.5,  # wheat_fusarium_head_blight
    17: 1.5,  # fig_leaf_spot
    18: 1.5,  # fig_rust
    20: 2.0,  # grape_powdery_mildew
    22: 1.5,  # citrus_leaf_spot
}


def check_image_read_only(image_path: str) -> tuple[str, tuple[int, int]]:
    """Run Ultralytics' image checks without its in-place JPEG repair."""
    image = Image.open(image_path)
    image.verify()
    width, height = data_utils.exif_size(image)
    assert height > 9 and width > 9, f"image size {(height, width)} <10 pixels"
    assert image.format and image.format.lower() in data_utils.IMG_FORMATS, f"invalid image format {image.format}"
    return "", (height, width)


def image_sampling_weights(
    labels: list[dict], class_weights: dict[int, float] = MINORITY_WEIGHTS
) -> list[float]:
    """Give each image the largest weight assigned to any class it contains."""
    return [
        max((class_weights.get(int(class_id), 1.0) for class_id in label["cls"].reshape(-1)), default=1.0)
        for label in labels
    ]


def irfs_class_repeat_factors(
    labels: list[dict],
    threshold: float = IRFS_REPEAT_THRESHOLD,
    max_repeat_factor: float = MAX_IRFS_REPEAT_FACTOR,
) -> dict[int, float]:
    """Calculate IRFS factors from the geometric mean of image and box frequencies."""
    if threshold <= 0:
        raise ValueError("IRFS threshold must be positive")
    if max_repeat_factor < 1:
        raise ValueError("IRFS maximum repeat factor must be at least 1")
    if not labels:
        return {}

    image_counts: Counter[int] = Counter()
    box_counts: Counter[int] = Counter()
    for label in labels:
        class_ids = [int(class_id) for class_id in label["cls"].reshape(-1)]
        image_counts.update(set(class_ids))
        box_counts.update(class_ids)

    total_boxes = sum(box_counts.values())
    if not total_boxes:
        return {}

    return {
        class_id: min(
            max(
                1.0,
                math.sqrt(
                    threshold
                    / math.sqrt((image_counts[class_id] / len(labels)) * (box_count / total_boxes))
                ),
            ),
            max_repeat_factor,
        )
        for class_id, box_count in box_counts.items()
    }


def cap_negative_sampling_weights(
    labels: list[dict],
    sampling_weights: list[float],
    max_negative_fraction: float,
) -> list[float]:
    """Scale empty-label images so their expected sampler share stays below the cap."""
    if len(labels) != len(sampling_weights):
        raise ValueError("labels and sampling weights must have the same length")
    if not 0 < max_negative_fraction < 1:
        raise ValueError("negative fraction must be between 0 and 1")

    negative_mask = [len(label["cls"].reshape(-1)) == 0 for label in labels]
    negative_weight = sum(
        weight for weight, is_negative in zip(sampling_weights, negative_mask) if is_negative
    )
    positive_weight = sum(sampling_weights) - negative_weight
    if not negative_weight:
        return list(sampling_weights)
    if not positive_weight:
        raise ValueError("cannot cap negatives when the training split has no positive images")
    if negative_weight / (positive_weight + negative_weight) <= max_negative_fraction:
        return list(sampling_weights)

    scale = (
        max_negative_fraction
        * positive_weight
        / ((1 - max_negative_fraction) * negative_weight)
    )
    return [
        weight * scale if is_negative else weight
        for weight, is_negative in zip(sampling_weights, negative_mask)
    ]


class WeightedSamplingTrainer(DetectionTrainer):
    """Use weighted replacement sampling for the training loader only."""

    def sampling_weights(self, labels: list[dict]) -> list[float]:
        raise NotImplementedError

    def samples_per_epoch(self, sampling_weights: list[float]) -> int:
        return len(sampling_weights)

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        if mode != "train":
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        if rank != -1:
            raise RuntimeError("Weighted sampling currently supports single-GPU training only")

        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode, batch_size)

        batch_size = min(batch_size, len(dataset))
        sampling_weights = self.sampling_weights(dataset.labels)
        num_samples = self.samples_per_epoch(sampling_weights)
        batches = math.ceil(num_samples / batch_size)
        workers = min(os.cpu_count() or 1, self.args.workers, 0 if batches <= 1 else batches)
        sampler_generator = torch.Generator().manual_seed(self.args.seed)
        sampler = WeightedRandomSampler(
            sampling_weights,
            num_samples=num_samples,
            replacement=True,
            generator=sampler_generator,
        )
        loader_generator = torch.Generator().manual_seed(6148914691236517205)
        return InfiniteDataLoader(
            dataset=dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=workers,
            prefetch_factor=4 if workers else None,
            pin_memory=self.device.type == "cuda",
            collate_fn=getattr(dataset, "collate_fn", None),
            worker_init_fn=seed_worker,
            generator=loader_generator,
            drop_last=bool(self.args.compile) and num_samples % batch_size != 0,
        )


class MinorityWeightedTrainer(WeightedSamplingTrainer):
    """Sample using the retained hand-written minority-class weights."""

    def sampling_weights(self, labels: list[dict]) -> list[float]:
        return image_sampling_weights(labels)


class IRFSTrainer(WeightedSamplingTrainer):
    """Repeat images using combined image-level and instance-level class rarity."""

    def sampling_weights(self, labels: list[dict]) -> list[float]:
        return image_sampling_weights(labels, irfs_class_repeat_factors(labels))

    def samples_per_epoch(self, sampling_weights: list[float]) -> int:
        return math.ceil(sum(sampling_weights))


class NegativeAwareIRFSTrainer(IRFSTrainer):
    """Apply IRFS to diseased images while capping background-only sampling."""

    max_negative_fraction = DEFAULT_NEGATIVE_FRACTION

    def sampling_weights(self, labels: list[dict]) -> list[float]:
        weights = super().sampling_weights(labels)
        capped = cap_negative_sampling_weights(
            labels,
            weights,
            self.max_negative_fraction,
        )
        negative_mask = [len(label["cls"].reshape(-1)) == 0 for label in labels]
        negative_weight = sum(
            weight for weight, is_negative in zip(capped, negative_mask) if is_negative
        )
        print(
            "negative-aware sampler: "
            f"images={len(labels)}, negatives={sum(negative_mask)}, "
            f"expected_fraction={negative_weight / sum(capped):.3f}, "
            f"samples_per_epoch={math.ceil(sum(capped))}"
        )
        return capped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO disease detector.")
    parser.add_argument(
        "--experiment",
        choices=("baseline", "oversampled", "instance_aware", "negative_aware"),
        required=True,
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--weights", help="checkpoint used to initialize a custom model YAML")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=-1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--negative-fraction",
        type=float,
        default=DEFAULT_NEGATIVE_FRACTION,
        help="maximum expected empty-label share for the negative_aware sampler",
    )
    parser.add_argument("--resume", type=Path, metavar="LAST_PT")
    return parser.parse_args()


def load_training_model(model: str, weights: str | None, resume: Path | None) -> YOLO:
    """Load a checkpoint, or initialize a custom architecture from compatible weights."""
    if resume:
        if weights:
            raise ValueError("--weights cannot be combined with --resume")
        return YOLO(str(resume.resolve()))
    if weights and Path(model).suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("--weights requires a YAML model architecture")
    detector = YOLO(model)
    if weights:
        detector.load(weights)
    return detector


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"dataset config not found: {args.data}")
    if args.resume and not args.resume.is_file():
        raise FileNotFoundError(f"resume checkpoint not found: {args.resume}")
    if not 0 < args.negative_fraction < 1:
        raise ValueError("--negative-fraction must be between 0 and 1")

    # The split files are hardlinks to canonical images, so never let the scanner rewrite malformed JPEGs in place.
    data_utils.check_image = check_image_read_only
    name = args.name or f"{Path(args.model).stem}_{args.imgsz}_{args.experiment}"
    model = load_training_model(args.model, args.weights, args.resume)
    trainers = {
        "baseline": None,
        "oversampled": MinorityWeightedTrainer,
        "instance_aware": IRFSTrainer,
        "negative_aware": NegativeAwareIRFSTrainer,
    }
    NegativeAwareIRFSTrainer.max_negative_fraction = args.negative_fraction
    model.train(
        trainer=trainers[args.experiment],
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        amp=True,
        pretrained=True,
        val=True,
        plots=True,
        save=True,
        project=str(args.project.resolve()),
        name=name,
        exist_ok=bool(args.resume),
        resume=bool(args.resume),
        hsv_h=0.01,
        hsv_s=0.25,
        hsv_v=0.20,
        degrees=7.0,
        translate=0.05,
        scale=0.20,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=15,
        augmentations=[
            A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.1, 1.0), p=0.07),
        ],
    )


if __name__ == "__main__":
    main()
