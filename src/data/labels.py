from __future__ import annotations


CLASSES = [
    "tomato",
    "potato",
    "pepper",
    "grapevine",
    "citrus",
    "olive",
    "wheat",
    "fig",
    "aloe_vera",
    "apricot",
    "areca_palm",
    "basil",
    "bay_laurel",
    "bougainvillea",
    "cactus",
    "camellia_japonica",
    "chamomile",
    "damask_rose",
    "hibiscus",
    "lavender",
    "lemon_balm",
    "mint",
    "monstera",
    "mulberry",
    "oleander",
    "orchid",
    "peace_lily",
    "peperomia",
    "plum",
    "pomegranate",
    "rose",
    "rosemary",
    "rubber_plant",
    "scented_geranium",
    "snake_plant",
    "spider_plant",
    "strawberry",
    "thyme",
    "tulip",
    "zz_plant",
]
CONFUSABLE = {"tomato", "potato", "pepper"}
SOURCE_TO_TRAIN_LABEL = {
    "tomato": "tomato",
    "potato": "potato",
    "pepper": "pepper",
    "grapevine": "grapevine",
    "grape": "grapevine",
    "citrus": "citrus",
    "lemon": "citrus",
    "orange": "citrus",
    "mandarin_clementine": "citrus",
    "olive": "olive",
    "wheat": "wheat",
    "fig": "fig",
    "aloe_vera": "aloe_vera",
    "apricot": "apricot",
    "areca_palm": "areca_palm",
    "basil": "basil",
    "bay_laurel": "bay_laurel",
    "bougainvillea": "bougainvillea",
    "cactus": "cactus",
    "camellia_japonica": "camellia_japonica",
    "chamomile": "chamomile",
    "damask_rose": "damask_rose",
    "hibiscus": "hibiscus",
    "lavender": "lavender",
    "lemon_balm": "lemon_balm",
    "mint": "mint",
    "monstera": "monstera",
    "mulberry": "mulberry",
    "oleander": "oleander",
    "orchid": "orchid",
    "peace_lily": "peace_lily",
    "peperomia": "peperomia",
    "plum": "plum",
    "pomegranate": "pomegranate",
    "rose": "rose",
    "rosemary": "rosemary",
    "rubber_plant": "rubber_plant",
    "scented_geranium": "scented_geranium",
    "snake_plant": "snake_plant",
    "spider_plant": "spider_plant",
    "strawberry": "strawberry",
    "thyme": "thyme",
    "tulip": "tulip",
    "zz_plant": "zz_plant",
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
