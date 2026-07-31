from __future__ import annotations

import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torchvision.transforms import InterpolationMode, TrivialAugmentWide


IMAGE_SIZE = 380
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

_TRIVIAL_AUGMENT = TrivialAugmentWide(interpolation=InterpolationMode.BILINEAR, fill=0)


def _apply_trivial(image, **_kwargs):
    return np.array(_TRIVIAL_AUGMENT(Image.fromarray(image)))


def _pad():
    try:
        return A.PadIfNeeded(min_height=IMAGE_SIZE, min_width=IMAGE_SIZE, border_mode=0, fill=0)
    except TypeError:
        return A.PadIfNeeded(min_height=IMAGE_SIZE, min_width=IMAGE_SIZE, border_mode=0, value=0)


def get_transforms(split: str):
    base = [A.LongestMaxSize(max_size=IMAGE_SIZE), _pad()]
    if split == "train":
        base.extend(
            [
                A.HorizontalFlip(p=0.5),
                A.Lambda(image=_apply_trivial, p=1.0),
            ]
        )
    base.extend([A.Normalize(mean=MEAN, std=STD), ToTensorV2()])
    return A.Compose(base)
