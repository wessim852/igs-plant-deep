from __future__ import annotations

import csv
import json
import sys
import warnings
from pathlib import Path

import cv2
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset

from preprocessing import get_transforms


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data"))
from labels import CLASSES

CLASS_TO_IDX = {label: index for index, label in enumerate(CLASSES)}

Image.MAX_IMAGE_PIXELS = None
warnings.simplefilter("ignore", Image.DecompressionBombWarning)


class PlantDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        transform=None,
        verify_images: bool = True,
        class_to_idx: dict[str, int] | None = None,
        strict: bool = True,
    ):
        self.csv_path = Path(csv_path)
        self.transform = transform
        self.class_to_idx = class_to_idx or CLASS_TO_IDX
        frame = pd.read_csv(self.csv_path, low_memory=False)
        rows = frame.to_dict("records")
        self.rows = []
        rejected = []
        for row in rows:
            path = ROOT / str(row["local_path"])
            if not path.is_file():
                rejected.append(f"missing: {path}")
                continue
            if row["train_label"] not in self.class_to_idx:
                rejected.append(f"unknown label {row['train_label']!r}: {path}")
                continue
            if verify_images and not is_valid_image(path):
                rejected.append(f"corrupt: {path}")
                continue
            self.rows.append(row)
        if rejected and strict:
            preview = "; ".join(rejected[:3])
            raise RuntimeError(f"{self.csv_path} contains {len(rejected)} invalid rows: {preview}")
        for message in rejected:
            print(f"skip {message}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = ROOT / str(row["local_path"])
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"failed to read verified image: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image=image)["image"]
        target = torch.tensor(self.class_to_idx[row["train_label"]], dtype=torch.long)
        return image, target

def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, UnidentifiedImageError):
        return False


def save_label_encoder(path: Path) -> dict[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(CLASS_TO_IDX, indent=2) + "\n")
    return CLASS_TO_IDX


def assert_no_overlap(*csv_paths: Path) -> None:
    seen = {"group": {}, "sha256": {}, "phash": {}, "dup_cluster_id": {}}
    for csv_path in csv_paths:
        split = csv_path.stem
        with csv_path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                values = {
                    "group": f"{row.get('source', '')}:{row.get('source_record_id') or row.get('observation_id') or row.get('local_path')}",
                    "sha256": row.get("sha256", ""),
                    "phash": row.get("phash", ""),
                    "dup_cluster_id": row.get("dup_cluster_id", ""),
                }
                for kind, value in values.items():
                    if not value:
                        continue
                    previous = seen[kind].setdefault(value, split)
                    if previous != split:
                        raise RuntimeError(f"{kind} overlap: {value} in {previous} and {split}")


def isolated_output_dir(output_dir: Path, max_batches: int | None) -> Path:
    output_dir = Path(output_dir)
    return output_dir / "smoke" if max_batches is not None and output_dir.name != "smoke" else output_dir


def build_dataloaders(
    splits_dir: Path,
    batch_size: int,
    num_workers: int,
    output_dir: Path | None = None,
    augmentation: str = "baseline",
    seed: int = 42,
):
    splits_dir = Path(splits_dir)
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    assert_no_overlap(train_csv, val_csv, splits_dir / "test.csv")

    train_ds = PlantDataset(train_csv, get_transforms("train", augmentation))
    val_ds = PlantDataset(val_csv, get_transforms("val"))
    if output_dir:
        save_label_encoder(Path(output_dir) / "label_encoder.json")

    common = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": torch.cuda.is_available()}
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    return train_loader, val_loader, CLASS_TO_IDX
