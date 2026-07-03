from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2


IMAGE_SIZE = 380
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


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
                A.Rotate(limit=15, p=0.3),
                A.RandomBrightnessContrast(p=0.3),
                A.HueSaturationValue(p=0.2),
                A.GaussianBlur(p=0.1),
            ]
        )
    base.extend([A.Normalize(mean=MEAN, std=STD), ToTensorV2()])
    return A.Compose(base)
