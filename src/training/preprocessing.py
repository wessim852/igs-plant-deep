from __future__ import annotations

import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torchvision.transforms import InterpolationMode, RandAugment, RandomErasing, TrivialAugmentWide


IMAGE_SIZE = 380
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
AUGMENTATIONS = {"baseline", "trivial", "randaugment", "random-erasing"}

_TRIVIAL_AUGMENT = TrivialAugmentWide(interpolation=InterpolationMode.BILINEAR, fill=0)
_RAND_AUGMENT = RandAugment(num_ops=1, magnitude=7, interpolation=InterpolationMode.BILINEAR, fill=0)
_RANDOM_ERASING = RandomErasing(p=0.25, scale=(0.02, 0.15), ratio=(0.5, 2.0), value=0)


def _apply_trivial(image, **_kwargs):
    return np.array(_TRIVIAL_AUGMENT(Image.fromarray(image)))


def _apply_randaugment(image, **_kwargs):
    return np.array(_RAND_AUGMENT(Image.fromarray(image)))


class _ComposeWithRandomErasing:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, **kwargs):
        result = self.transform(**kwargs)
        result["image"] = _RANDOM_ERASING(result["image"])
        return result


def _pad():
    try:
        return A.PadIfNeeded(min_height=IMAGE_SIZE, min_width=IMAGE_SIZE, border_mode=0, fill=0)
    except TypeError:
        return A.PadIfNeeded(min_height=IMAGE_SIZE, min_width=IMAGE_SIZE, border_mode=0, value=0)


def get_transforms(split: str, augmentation: str = "baseline"):
    if augmentation not in AUGMENTATIONS:
        raise ValueError(f"unknown augmentation: {augmentation}")
    base = [A.LongestMaxSize(max_size=IMAGE_SIZE), _pad()]
    if split == "train":
        base.append(A.HorizontalFlip(p=0.5))
        if augmentation == "baseline":
            base.extend([A.Rotate(limit=15, p=0.3), A.RandomBrightnessContrast(p=0.3)])
        elif augmentation == "trivial":
            base.append(A.Lambda(image=_apply_trivial, p=1.0))
        elif augmentation == "randaugment":
            base.append(A.Lambda(image=_apply_randaugment, p=1.0))
    base.extend([A.Normalize(mean=MEAN, std=STD), ToTensorV2()])
    transform = A.Compose(base)
    return _ComposeWithRandomErasing(transform) if split == "train" and augmentation == "random-erasing" else transform
