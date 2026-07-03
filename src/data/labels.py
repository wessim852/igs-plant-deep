from __future__ import annotations


CLASSES = ["tomato", "potato", "pepper", "grapevine", "citrus", "olive", "wheat", "fig"]
CONFUSABLE = {"tomato", "potato", "pepper"}
SOURCE_TO_TRAIN_LABEL = {
    "tomato": "tomato",
    "potato": "potato",
    "pepper": "pepper",
    "grapevine": "grapevine",
    "lemon": "citrus",
    "orange": "citrus",
    "mandarin_clementine": "citrus",
    "olive": "olive",
    "wheat": "wheat",
    "fig": "fig",
}
PHENOLOGY_WEIGHTS = {
    "flowering": 3.0,
    "fruiting": 2.0,
    "flower_budding": 1.5,
    "no_evidence": 0.5,
}


def train_label(source_label: str) -> str:
    return SOURCE_TO_TRAIN_LABEL[source_label]


def phenology_weight(label: str, phenology: str) -> float:
    if label not in CONFUSABLE:
        return 1.0
    values = {part.strip() for part in str(phenology or "").split(",") if part.strip()}
    if not values:
        return 1.0
    return max(PHENOLOGY_WEIGHTS.get(value, 1.0) for value in values)
