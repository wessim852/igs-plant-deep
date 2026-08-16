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
INSTANCE_WEIGHT_POWER = 0.5
MAX_INSTANCE_WEIGHT = 4.0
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


def instance_class_weights(labels: list[dict]) -> dict[int, float]:
    """Derive capped square-root inverse-frequency weights from box counts."""
    counts = Counter(int(class_id) for label in labels for class_id in label["cls"].reshape(-1))
    if not counts:
        return {}
    majority_count = max(counts.values())
    return {
        class_id: min((majority_count / count) ** INSTANCE_WEIGHT_POWER, MAX_INSTANCE_WEIGHT)
        for class_id, count in counts.items()
    }


class WeightedSamplingTrainer(DetectionTrainer):
    """Use weighted replacement sampling for the training loader only."""

    def sampling_weights(self, labels: list[dict]) -> list[float]:
        raise NotImplementedError

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        if mode != "train":
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        if rank != -1:
            raise RuntimeError("Weighted sampling currently supports single-GPU training only")

        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode, batch_size)

        batch_size = min(batch_size, len(dataset))
        batches = math.ceil(len(dataset) / batch_size)
        workers = min(os.cpu_count() or 1, self.args.workers, 0 if batches <= 1 else batches)
        sampler_generator = torch.Generator().manual_seed(self.args.seed)
        sampler = WeightedRandomSampler(
            self.sampling_weights(dataset.labels),
            num_samples=len(dataset),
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
            drop_last=bool(self.args.compile) and len(dataset) % batch_size != 0,
        )


class MinorityWeightedTrainer(WeightedSamplingTrainer):
    """Sample using the retained hand-written minority-class weights."""

    def sampling_weights(self, labels: list[dict]) -> list[float]:
        return image_sampling_weights(labels)


class InstanceAwareTrainer(WeightedSamplingTrainer):
    """Sample images using class rarity calculated from annotation instances."""

    def sampling_weights(self, labels: list[dict]) -> list[float]:
        return image_sampling_weights(labels, instance_class_weights(labels))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the crop-specific disease detector.")
    parser.add_argument("--experiment", choices=("baseline", "oversampled", "instance_aware"), required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=-1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, metavar="LAST_PT")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"dataset config not found: {args.data}")
    if args.resume and not args.resume.is_file():
        raise FileNotFoundError(f"resume checkpoint not found: {args.resume}")

    # The split files are hardlinks to canonical images, so never let the scanner rewrite malformed JPEGs in place.
    data_utils.check_image = check_image_read_only
    name = args.name or f"{Path(args.model).stem}_{args.imgsz}_{args.experiment}"
    model = YOLO(str(args.resume.resolve()) if args.resume else args.model)
    trainers = {
        "baseline": None,
        "oversampled": MinorityWeightedTrainer,
        "instance_aware": InstanceAwareTrainer,
    }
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
            A.RandomShadow(
                shadow_roi=(0.0, 0.0, 1.0, 1.0),
                num_shadows_limit=(1, 1),
                shadow_intensity_range=(0.7, 0.9),
                p=0.12,
            ),
            A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.1, 1.0), p=0.07),
        ],
    )


if __name__ == "__main__":
    main()
