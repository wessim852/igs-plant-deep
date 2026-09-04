from __future__ import annotations

import argparse
import csv
import math
import os
from collections.abc import Iterator
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Sampler
from ultralytics import YOLO
from ultralytics.data import utils as data_utils
from ultralytics.data.build import InfiniteDataLoader, seed_worker
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils.torch_utils import torch_distributed_zero_first


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "detector-v1-disease-centric-clean"
DEFAULT_DATA = DATASET_ROOT / "object-centric" / "data.yaml"
DEFAULT_PROJECT = DATASET_ROOT / "runs"
DEFAULT_HARDNESS_MANIFEST = DATASET_ROOT / "splits" / "manifests" / "hardness.csv"
DEFAULT_NEGATIVE_FRACTION = 0.10
DEFAULT_HARD_POSITIVE_FRACTION = 0.10
DEFAULT_OBJECT_CROP_FRACTION = 0.20
DEFAULT_MAX_HARD_WEIGHT = 2.0


def check_image_read_only(image_path: str) -> tuple[str, tuple[int, int]]:
    """Run Ultralytics' image checks without its in-place JPEG repair."""
    image = Image.open(image_path)
    image.verify()
    width, height = data_utils.exif_size(image)
    assert height > 9 and width > 9, f"image size {(height, width)} <10 pixels"
    assert image.format and image.format.lower() in data_utils.IMG_FORMATS, (
        f"invalid image format {image.format}"
    )
    return "", (height, width)


def hardness_sampling_weights(
    image_paths: list[str],
    manifest_path: Path | None,
    max_weight: float = DEFAULT_MAX_HARD_WEIGHT,
) -> list[float]:
    """Load non-negative hardness scores keyed by image path or sample ID."""
    if max_weight < 1:
        raise ValueError("maximum hard weight must be at least 1")
    if manifest_path is None:
        return [1.0] * len(image_paths)

    with manifest_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = set(reader.fieldnames or ())
        key_field = "image_path" if "image_path" in fields else None
        if key_field is None and "sample_id" in fields:
            key_field = "sample_id"
        if key_field is None or "hardness" not in fields:
            raise ValueError("hardness manifest requires image_path or sample_id, plus hardness")

        scores: dict[str, float] = {}
        for row in reader:
            raw_key = str(row[key_field]).strip()
            if not raw_key:
                raise ValueError("hardness manifest contains an empty image key")
            key = Path(raw_key).stem
            score = float(row["hardness"])
            if not math.isfinite(score) or score < 0:
                raise ValueError(f"invalid hardness score for {raw_key!r}: {row['hardness']!r}")
            if key in scores:
                raise ValueError(f"duplicate hardness entry: {key}")
            scores[key] = score

    weights = []
    missing_sources = []
    for path in image_paths:
        stem = Path(path).stem
        source_stem = stem.split("__object_", 1)[0]
        if stem not in scores and source_stem not in scores:
            missing_sources.append(source_stem)
            continue
        score = scores[stem] if stem in scores else scores[source_stem]
        weights.append(min(1.0 + score, max_weight))
    if missing_sources:
        raise ValueError(
            f"hardness manifest is missing {len(set(missing_sources))} source samples; "
            f"first: {sorted(set(missing_sources))[0]}"
        )
    return weights


class CoveragePreservingHardSampler(Sampler[int]):
    """Cover every full positive, then add weighted crop, hard, and negative slots."""

    def __init__(
        self,
        labels: list[dict],
        image_paths: list[str],
        hard_weights: list[float],
        hard_positive_fraction: float,
        object_crop_fraction: float,
        negative_fraction: float,
        seed: int,
    ) -> None:
        if not (len(labels) == len(image_paths) == len(hard_weights)):
            raise ValueError("labels, image paths, and hard weights must have the same length")
        if hard_positive_fraction < 0 or object_crop_fraction < 0 or negative_fraction < 0:
            raise ValueError("sampling fractions cannot be negative")
        full_fraction = 1.0 - hard_positive_fraction - object_crop_fraction - negative_fraction
        if full_fraction <= 0:
            raise ValueError("supplemental sampling fractions must sum to less than 1")

        positives = [index for index, label in enumerate(labels) if len(label["cls"].reshape(-1))]
        self.crop_indices = [
            index for index in positives if "__object_" in Path(image_paths[index]).stem
        ]
        crop_set = set(self.crop_indices)
        self.full_positive_indices = [index for index in positives if index not in crop_set]
        self.negative_indices = [
            index for index, label in enumerate(labels) if not len(label["cls"].reshape(-1))
        ]
        if not self.full_positive_indices:
            raise ValueError("coverage-preserving sampling requires at least one full positive image")

        epoch_size = math.ceil(len(self.full_positive_indices) / full_fraction)
        self.hard_positive_slots = math.floor(epoch_size * hard_positive_fraction)
        self.crop_slots = math.floor(epoch_size * object_crop_fraction)
        self.negative_slots = math.floor(epoch_size * negative_fraction)
        self.rounding_full_slots = epoch_size - (
            len(self.full_positive_indices)
            + self.hard_positive_slots
            + self.crop_slots
            + self.negative_slots
        )
        if not self.crop_indices:
            self.hard_positive_slots += self.crop_slots
            self.crop_slots = 0
        if not self.negative_indices:
            self.hard_positive_slots += self.negative_slots
            self.negative_slots = 0

        self.hard_weights = hard_weights
        self.generator = torch.Generator().manual_seed(seed)
        self.epoch_size = epoch_size

    def __len__(self) -> int:
        return self.epoch_size

    def _draw(self, indices: list[int], count: int) -> list[int]:
        if not count:
            return []
        weights = torch.tensor([self.hard_weights[index] for index in indices], dtype=torch.double)
        unique_count = min(count, len(indices))
        selected = torch.multinomial(
            weights,
            unique_count,
            replacement=False,
            generator=self.generator,
        ).tolist()
        result = [indices[position] for position in selected]
        if count > unique_count:
            repeated = torch.multinomial(
                weights,
                count - unique_count,
                replacement=True,
                generator=self.generator,
            ).tolist()
            result.extend(indices[position] for position in repeated)
        return result

    def __iter__(self) -> Iterator[int]:
        coverage_order = torch.randperm(
            len(self.full_positive_indices), generator=self.generator
        ).tolist()
        indices = [self.full_positive_indices[position] for position in coverage_order]
        indices.extend(
            self._draw(
                self.full_positive_indices,
                self.hard_positive_slots + self.rounding_full_slots,
            )
        )
        indices.extend(self._draw(self.crop_indices, self.crop_slots))
        indices.extend(self._draw(self.negative_indices, self.negative_slots))
        order = torch.randperm(len(indices), generator=self.generator).tolist()
        return iter(indices[position] for position in order)


class CoveragePreservingHardTrainer(DetectionTrainer):
    """Train with full-positive coverage plus hard, object-crop, and negative samples."""

    hard_positive_fraction = DEFAULT_HARD_POSITIVE_FRACTION
    object_crop_fraction = DEFAULT_OBJECT_CROP_FRACTION
    negative_fraction = DEFAULT_NEGATIVE_FRACTION
    max_hard_weight = DEFAULT_MAX_HARD_WEIGHT
    hardness_manifest: Path | None = None

    def build_sampler(self, dataset: object) -> Sampler[int]:
        weights = hardness_sampling_weights(
            dataset.im_files,
            self.hardness_manifest,
            self.max_hard_weight,
        )
        sampler = CoveragePreservingHardSampler(
            dataset.labels,
            dataset.im_files,
            weights,
            self.hard_positive_fraction,
            self.object_crop_fraction,
            self.negative_fraction,
            self.args.seed,
        )
        print(
            "coverage-hard sampler: "
            f"full_positives={len(sampler.full_positive_indices)}, "
            f"hard_positive_replays={sampler.hard_positive_slots + sampler.rounding_full_slots}, "
            f"object_crops={sampler.crop_slots}, negatives={sampler.negative_slots}, "
            f"samples_per_epoch={len(sampler)}, "
            f"hardness_matches={sum(weight > 1 for weight in weights)}"
        )
        return sampler

    def get_dataloader(
        self,
        dataset_path: str,
        batch_size: int = 16,
        rank: int = 0,
        mode: str = "train",
    ) -> InfiniteDataLoader:
        if mode != "train":
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        if rank != -1:
            raise RuntimeError("Coverage-hard sampling currently supports single-GPU training only")

        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode, batch_size)

        batch_size = min(batch_size, len(dataset))
        sampler = self.build_sampler(dataset)
        batches = math.ceil(len(sampler) / batch_size)
        workers = min(os.cpu_count() or 1, self.args.workers, 0 if batches <= 1 else batches)
        return InfiniteDataLoader(
            dataset=dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=workers,
            prefetch_factor=4 if workers else None,
            pin_memory=self.device.type == "cuda",
            collate_fn=getattr(dataset, "collate_fn", None),
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(6148914691236517205),
            drop_last=bool(self.args.compile) and len(sampler) % batch_size != 0,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the retained YOLO11s disease-centric coverage-hard model."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default="yolo11s_640_coverage_hard_from_pretrained")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=-1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negative-fraction", type=float, default=DEFAULT_NEGATIVE_FRACTION)
    parser.add_argument(
        "--hard-positive-fraction",
        type=float,
        default=DEFAULT_HARD_POSITIVE_FRACTION,
    )
    parser.add_argument(
        "--object-crop-fraction",
        type=float,
        default=DEFAULT_OBJECT_CROP_FRACTION,
    )
    parser.add_argument("--hardness-manifest", type=Path, default=DEFAULT_HARDNESS_MANIFEST)
    parser.add_argument("--max-hard-weight", type=float, default=DEFAULT_MAX_HARD_WEIGHT)
    parser.add_argument("--resume", type=Path, metavar="LAST_PT")
    return parser.parse_args()


def load_training_model(model: str, resume: Path | None) -> YOLO:
    return YOLO(str(resume.resolve()) if resume else model)


def main() -> None:
    import albumentations as A

    args = parse_args()
    for path, description in (
        (args.data, "dataset config"),
        (args.hardness_manifest, "hardness manifest"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{description} not found: {path}")
    if args.resume and not args.resume.is_file():
        raise FileNotFoundError(f"resume checkpoint not found: {args.resume}")
    for value, name in (
        (args.negative_fraction, "negative"),
        (args.hard_positive_fraction, "hard-positive"),
        (args.object_crop_fraction, "object-crop"),
    ):
        if not 0 <= value < 1:
            raise ValueError(f"--{name}-fraction must be between 0 and 1")
    if sum(
        (args.negative_fraction, args.hard_positive_fraction, args.object_crop_fraction)
    ) >= 1:
        raise ValueError("supplemental sampling fractions must sum to less than 1")
    if args.max_hard_weight < 1:
        raise ValueError("--max-hard-weight must be at least 1")

    data_utils.check_image = check_image_read_only
    CoveragePreservingHardTrainer.negative_fraction = args.negative_fraction
    CoveragePreservingHardTrainer.hard_positive_fraction = args.hard_positive_fraction
    CoveragePreservingHardTrainer.object_crop_fraction = args.object_crop_fraction
    CoveragePreservingHardTrainer.hardness_manifest = args.hardness_manifest
    CoveragePreservingHardTrainer.max_hard_weight = args.max_hard_weight
    model = load_training_model(args.model, args.resume)
    model.train(
        trainer=CoveragePreservingHardTrainer,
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
        name=args.name,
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
