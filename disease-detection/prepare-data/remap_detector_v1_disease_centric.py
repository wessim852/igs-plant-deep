from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import imagehash
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "detector-v1-crop-specific"
NEGATIVE_DATA_ROOT = ROOT / "disease-dataset"
OUTPUT_ROOT = ROOT / "detector-v1-disease-centric-clean"
SPLITS = ("train", "val", "test")
NEGATIVE_LABEL = "__negative__"
NEGATIVE_SPLIT_RATIOS = {"train": 0.80, "val": 0.10, "test": 0.10}
PERCEPTUAL_HASH_DISTANCE = 4
DIFFERENCE_HASH_DISTANCE = 2
PERCEPTUAL_HASH_SEGMENTS = 5
CLASSES = (
    "powdery_mildew",
    "early_blight",
    "late_blight",
    "leaf_spot",
    "bacterial_leaf_spot",
    "phytophthora_blight",
    "leaf_rust",
    "stem_rust",
    "stripe_rust",
    "septoria_leaf_blotch",
    "fusarium_head_blight",
    "downy_mildew",
)
CLASS_IDS = {label: class_id for class_id, label in enumerate(CLASSES)}
CLASS_MAP = {
    "tomato_powdery_mildew": "powdery_mildew",
    "tomato_early_blight": "early_blight",
    "tomato_late_blight": "late_blight",
    "tomato_leaf_spot": "leaf_spot",
    "olive_leaf_spot": "leaf_spot",
    "pepper_bacterial_spot": "bacterial_leaf_spot",
    "pepper_leaf_spot": "leaf_spot",
    "pepper_powdery_mildew": "powdery_mildew",
    "pepper_phytophthora_blight": "phytophthora_blight",
    "potato_early_blight": "early_blight",
    "potato_late_blight": "late_blight",
    "wheat_leaf_rust": "leaf_rust",
    "wheat_stem_rust": "stem_rust",
    "wheat_stripe_rust": "stripe_rust",
    "wheat_septoria_leaf_blotch": "septoria_leaf_blotch",
    "wheat_powdery_mildew": "powdery_mildew",
    "wheat_fusarium_head_blight": "fusarium_head_blight",
    "fig_leaf_spot": "leaf_spot",
    "fig_rust": "leaf_rust",
    "grape_leaf_spot": "leaf_spot",
    "grape_powdery_mildew": "powdery_mildew",
    "grape_downy_mildew": "downy_mildew",
    "citrus_leaf_spot": "leaf_spot",
}
SOURCE_CLASSES = tuple(CLASS_MAP)


class NegativeSample(NamedTuple):
    row: dict[str, object]
    image_source: Path
    group_keys: tuple[str, ...]
    forced_split: str | None


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def remap_annotation(text: str, path: Path, expected_class_id: int | None = None) -> str:
    output = []
    for line_number, line in enumerate(text.splitlines(), 1):
        values = line.split()
        if not values:
            continue
        if len(values) != 5:
            raise ValueError(f"{path}:{line_number}: expected a YOLO bounding box")
        old_class_id = int(values[0])
        if not 0 <= old_class_id < len(SOURCE_CLASSES):
            raise ValueError(f"{path}:{line_number}: invalid source class {old_class_id}")
        if expected_class_id is not None and old_class_id != expected_class_id:
            raise ValueError(
                f"{path}:{line_number}: expected source class {expected_class_id}, "
                f"found {old_class_id}"
            )
        source_label = SOURCE_CLASSES[old_class_id]
        output.append(
            " ".join((str(CLASS_IDS[CLASS_MAP[source_label]]), *values[1:]))
        )
    if not output:
        raise ValueError(f"empty annotation: {path}")
    return "\n".join(output) + "\n"


def transform_row(row: dict[str, str]) -> dict[str, object]:
    source_label = row["label"]
    source_class_id = int(row["class_id"])
    if not 0 <= source_class_id < len(SOURCE_CLASSES) or SOURCE_CLASSES[source_class_id] != source_label:
        raise ValueError(f"invalid source class metadata: {row['sample_id']}")
    label = CLASS_MAP[source_label]
    return {
        **row,
        "label": label,
        "class_id": CLASS_IDS[label],
        "generic_label": label,
        "generic_class_id": CLASS_IDS[label],
        "mapping_reason": f"disease-centric merge from {source_label}; {row['mapping_reason']}",
        "source_detector_label": source_label,
        "source_detector_class_id": source_class_id,
        "source_generic_label": row["generic_label"],
        "source_generic_class_id": row["generic_class_id"],
        "perceptual_hash": "",
        "difference_hash": "",
        "is_negative": False,
        "healthy_crop": "",
        "negative_provenance": "",
    }


def field_values(row: dict[str, object], field: str) -> list[str]:
    return [value for value in str(row.get(field, "")).split("|") if value]


def cross_split_values(rows: list[dict[str, object]], field: str) -> int:
    locations: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for value in field_values(row, field):
            locations[value].add(str(row["split"]))
    return sum(len(splits) > 1 for splits in locations.values())


def cross_split_negative_perceptual_pairs(rows: list[dict[str, object]]) -> int:
    negatives = [
        (
            str(row["split"]),
            int(str(row["perceptual_hash"]), 16),
            int(str(row["difference_hash"]), 16),
        )
        for row in rows
        if row.get("is_negative") is True
    ]
    # ponytail: O(n^2) is acceptable for <5k negatives; reuse the segment index if this grows.
    return sum(
        negatives[left][0] != negatives[right][0]
        and (negatives[left][1] ^ negatives[right][1]).bit_count()
        <= PERCEPTUAL_HASH_DISTANCE
        and (negatives[left][2] ^ negatives[right][2]).bit_count()
        <= DIFFERENCE_HASH_DISTANCE
        for left in range(len(negatives))
        for right in range(left)
    )


def cross_label_perceptual_hashes(rows: list[dict[str, object]]) -> int:
    positive_hashes = {
        (str(row["perceptual_hash"]), str(row["difference_hash"]))
        for row in rows
        if row.get("perceptual_hash") and row.get("is_negative") is not True
    }
    positive_index = build_perceptual_hash_index(positive_hashes)
    return sum(
        has_near_perceptual_hash(
            int(str(row["perceptual_hash"]), 16),
            int(str(row["difference_hash"]), 16),
            positive_index,
        )
        for row in rows
        if row.get("perceptual_hash") and row.get("is_negative") is True
    )


def roboflow_group(row: dict[str, object]) -> str:
    filename = Path(str(row.get("source_image", ""))).name
    parts = re.split(r"\.rf\.", filename, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return ""
    stem = re.sub(r"_(?:jpe?g|png)$", "", parts[0], flags=re.IGNORECASE)
    return f"{row.get('source_dataset', '')}:{stem.casefold()}"


def negative_group_keys(row: dict[str, object]) -> tuple[str, ...]:
    keys = {f"sha256:{row['sha256']}"}
    if row.get("source_group"):
        keys.add(f"source_group:{row['source_group']}")
    roboflow_key = roboflow_group(row)
    if roboflow_key:
        keys.add(f"roboflow:{roboflow_key}")
    return tuple(sorted(keys))


def perceptual_hash_segments(value: int) -> Iterator[tuple[int, int]]:
    for segment in range(PERCEPTUAL_HASH_SEGMENTS):
        shift = segment * 13
        width = min(13, 64 - shift)
        yield segment, (value >> shift) & ((1 << width) - 1)


def build_perceptual_hash_index(
    values: set[tuple[str, str]],
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    index: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for raw_value, raw_difference in values:
        value = int(raw_value, 16)
        difference = int(raw_difference, 16)
        for segment in perceptual_hash_segments(value):
            index[segment].append((value, difference))
    return index


def has_near_perceptual_hash(
    value: int,
    difference: int,
    index: dict[tuple[int, int], list[tuple[int, int]]],
) -> bool:
    candidates = {
        candidate
        for segment in perceptual_hash_segments(value)
        for candidate in index.get(segment, ())
    }
    return any(
        (value ^ candidate_value).bit_count() <= PERCEPTUAL_HASH_DISTANCE
        and (difference ^ candidate_difference).bit_count() <= DIFFERENCE_HASH_DISTANCE
        for candidate_value, candidate_difference in candidates
    )


def near_perceptual_pairs(samples: list[NegativeSample]) -> Iterator[tuple[int, int]]:
    index: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for sample_index, sample in enumerate(samples):
        if not sample.row.get("perceptual_hash"):
            continue
        value = int(str(sample.row["perceptual_hash"]), 16)
        difference = int(str(sample.row["difference_hash"]), 16)
        candidates = {
            candidate_index: (candidate_hash, candidate_difference)
            for segment in perceptual_hash_segments(value)
            for candidate_index, candidate_hash, candidate_difference in index[segment]
        }
        for candidate_index, (candidate_hash, candidate_difference) in candidates.items():
            if (
                (value ^ candidate_hash).bit_count() <= PERCEPTUAL_HASH_DISTANCE
                and (difference ^ candidate_difference).bit_count() <= DIFFERENCE_HASH_DISTANCE
            ):
                yield sample_index, candidate_index
        for segment in perceptual_hash_segments(value):
            index[segment].append((sample_index, value, difference))


def negative_components(samples: list[NegativeSample]) -> list[list[int]]:
    parent = list(range(len(samples)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    leaders = {}
    for index, sample in enumerate(samples):
        for key in sample.group_keys:
            if key in leaders:
                union(index, leaders[key])
            else:
                leaders[key] = index
    for left, right in near_perceptual_pairs(samples):
        union(left, right)

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(samples)):
        groups[find(index)].append(index)
    return list(groups.values())


def deduplicate_negative_samples(
    samples: list[NegativeSample],
) -> tuple[list[NegativeSample], list[dict[str, object]]]:
    kept = []
    rejected = []
    for indices in negative_components(samples):
        canonical_index = min(
            indices,
            key=lambda index: (
                samples[index].row.get("source_dataset")
                != "PlantVillage_for_object_detection",
                ".rf." in str(samples[index].row.get("source_image", "")).casefold(),
                str(samples[index].row["sample_id"]),
            ),
        )
        canonical = samples[canonical_index]
        forced_splits = {
            samples[index].forced_split for index in indices if samples[index].forced_split
        }
        if len(forced_splits) > 1:
            raise RuntimeError(
                f"duplicate healthy images are tied to multiple splits: {sorted(forced_splits)}"
            )
        duplicate_sources = []
        for index in indices:
            if index == canonical_index:
                continue
            duplicate = samples[index]
            duplicate_sources.append(
                f"{duplicate.row.get('source_dataset', '')}:{duplicate.row.get('source_image', '')}"
            )
            rejected.append(
                {
                    "crop": duplicate.row["crop"],
                    "image_path": (
                        Path(str(duplicate.row.get("original_dataset", "")))
                        / str(
                            duplicate.row.get(
                                "original_image_path", duplicate.image_source.name
                            )
                        )
                    ).as_posix(),
                    "sha256": duplicate.row["sha256"],
                    "source_dataset": duplicate.row.get("source_dataset", ""),
                    "source_image": duplicate.row.get("source_image", ""),
                    "brain_group_id": duplicate.row.get("brain_group_id", ""),
                    "linked_positive_splits": "",
                    "canonical_sample_id": canonical.row["sample_id"],
                    "reason": "perceptual duplicate of another accepted healthy sample",
                }
            )
        existing_sources = str(canonical.row.get("merged_duplicate_sources", ""))
        canonical.row["merged_duplicate_sources"] = "|".join(
            value for value in (existing_sources, *sorted(duplicate_sources)) if value
        )
        kept.append(
            NegativeSample(
                row=canonical.row,
                image_source=canonical.image_source,
                group_keys=tuple(
                    sorted({key for index in indices for key in samples[index].group_keys})
                ),
                forced_split=next(iter(forced_splits), canonical.forced_split),
            )
        )
    return kept, rejected


def crop_from_dataset_name(dataset_name: str) -> str:
    return dataset_name.removesuffix("-disease").casefold()


def healthy_negative_provenance(row: dict[str, str]) -> str | None:
    source_dataset = row.get("source_dataset", "")
    source_class = row.get("source_class", "")
    source_image = Path(row.get("source_image", "")).name
    if source_dataset == "apricot_healthy":
        return "explicit healthy-only source dataset"
    if re.search(r"(?:^|[^a-z])healthy(?:[^a-z]|$)", source_class.casefold()):
        return "explicit healthy source class"
    if source_dataset == "grape_leaf" and re.search(
        r"(?:^|[^a-z])healthy(?:[^a-z]|$)", source_image.casefold()
    ):
        return "explicit healthy source filename"
    if source_dataset == "PlantVillage_for_object_detection" and re.match(
        r"^[a-z]+he_image\b", source_image, re.IGNORECASE
    ):
        return "PlantVillage healthy class filename code"
    return None


def positive_brain_splits(source_root: Path) -> dict[str, set[str]]:
    locations: dict[str, set[str]] = defaultdict(set)
    for split in SPLITS:
        rows, _ = read_csv(source_root / "splits" / "manifests" / f"{split}.csv")
        for row in rows:
            if row.get("brain_group_id"):
                locations[row["brain_group_id"]].add(split)
    return locations


def load_negative_samples(
    data_root: Path,
    positive_hashes: set[str],
    positive_perceptual_hashes: set[tuple[str, str]],
    brain_splits: dict[str, set[str]],
) -> tuple[list[NegativeSample], list[dict[str, object]]]:
    samples = []
    rejected = []
    positive_perceptual_index = build_perceptual_hash_index(positive_perceptual_hashes)
    seen_hashes = set()
    seen_sample_ids = set()
    for dataset_root in sorted(path for path in data_root.iterdir() if path.is_dir()):
        manifest_path = dataset_root / "manifest.csv"
        if not manifest_path.is_file():
            continue
        rows, _ = read_csv(manifest_path)
        for source_row in rows:
            if source_row.get("is_negative", "").casefold() != "true":
                continue
            image_source = dataset_root / source_row["image_path"]
            label_source = dataset_root / source_row["label_path"]
            if not image_source.is_file() or not label_source.is_file():
                raise FileNotFoundError(f"missing negative image or label: {image_source}")
            if label_source.read_text(encoding="utf-8").strip():
                raise ValueError(f"negative label must be empty: {label_source}")
            sha256 = file_sha256(image_source)
            if sha256 != source_row["sha256"]:
                raise ValueError(f"image hash changed: {image_source}")
            if sha256 in positive_hashes:
                raise ValueError(f"healthy negative duplicates a diseased image: {image_source}")
            provenance = healthy_negative_provenance(source_row)
            if provenance is None:
                rejected.append(
                    {
                        "crop": crop_from_dataset_name(dataset_root.name),
                        "image_path": image_source.relative_to(data_root).as_posix(),
                        "sha256": sha256,
                        "source_dataset": source_row.get("source_dataset", ""),
                        "source_image": source_row.get("source_image", ""),
                        "brain_group_id": source_row.get("brain_group_id", ""),
                        "linked_positive_splits": "",
                        "reason": (
                            "candidate lacks explicit healthy provenance; empty or filtered "
                            "annotations are not evidence of health"
                        ),
                    }
                )
                continue
            with Image.open(image_source) as image:
                perceptual_hash = str(imagehash.phash(image))
                difference_hash = str(imagehash.dhash(image))
            if has_near_perceptual_hash(
                int(perceptual_hash, 16),
                int(difference_hash, 16),
                positive_perceptual_index,
            ):
                rejected.append(
                    {
                        "crop": crop_from_dataset_name(dataset_root.name),
                        "image_path": image_source.relative_to(data_root).as_posix(),
                        "sha256": sha256,
                        "source_dataset": source_row.get("source_dataset", ""),
                        "source_image": source_row.get("source_image", ""),
                        "brain_group_id": source_row.get("brain_group_id", ""),
                        "linked_positive_splits": "",
                        "reason": "healthy candidate is perceptually near a diseased image",
                    }
                )
                continue
            if sha256 in seen_hashes:
                raise ValueError(f"duplicate healthy negative SHA-256: {image_source}")
            seen_hashes.add(sha256)

            linked_splits = brain_splits.get(source_row.get("brain_group_id", ""), set())
            if linked_splits - {"train"}:
                rejected.append(
                    {
                        "crop": crop_from_dataset_name(dataset_root.name),
                        "image_path": image_source.relative_to(data_root).as_posix(),
                        "sha256": sha256,
                        "source_dataset": source_row.get("source_dataset", ""),
                        "source_image": source_row.get("source_image", ""),
                        "brain_group_id": source_row.get("brain_group_id", ""),
                        "linked_positive_splits": "|".join(sorted(linked_splits)),
                        "reason": (
                            "healthy candidate is Brain-linked to a diseased validation/test "
                            "sample; excluded to avoid leakage or contradictory supervision"
                        ),
                    }
                )
                continue

            sample_id = f"detector_v1_negative_{sha256[:16]}"
            if sample_id in seen_sample_ids:
                raise ValueError(f"negative sample ID collision: {sample_id}")
            seen_sample_ids.add(sample_id)
            crop = crop_from_dataset_name(dataset_root.name)
            image_path = Path("images") / f"{sample_id}{image_source.suffix.lower()}"
            label_path = Path("labels") / f"{sample_id}.txt"
            row: dict[str, object] = {
                "sample_id": sample_id,
                "image_path": image_path.as_posix(),
                "label_path": label_path.as_posix(),
                "annotation_path": label_path.as_posix(),
                "annotation_format": "YOLO background-only image (empty label)",
                "crop": crop,
                "label": NEGATIVE_LABEL,
                "class_id": -1,
                "generic_label": NEGATIVE_LABEL,
                "generic_class_id": -1,
                "original_label": "healthy",
                "original_labels": "healthy",
                "original_class_id": "",
                "original_class_ids": "",
                "mapping_reason": "verified healthy image retained as a background-only negative",
                "box_count": 0,
                "original_box_count": 0,
                "selected_original_box_count": 0,
                "dropped_other_class_boxes": 0,
                "original_dataset": dataset_root.name,
                "original_image_path": source_row["image_path"],
                "original_annotation_path": source_row["label_path"],
                "source_dataset": source_row.get("source_dataset", ""),
                "source_partition": source_row.get("source_partition", ""),
                "source_image": source_row.get("source_image", ""),
                "source_annotation": source_row.get("source_annotation", ""),
                "source_license": source_row.get("source_license", ""),
                "source_url": source_row.get("source_url", ""),
                "source_group": source_row.get("source_group", ""),
                "brain_group_id": source_row.get("brain_group_id", ""),
                "sha256": sha256,
                "source_sha256": sha256,
                "perceptual_hash": perceptual_hash,
                "difference_hash": difference_hash,
                "merged_duplicate_sources": source_row.get("merged_duplicate_sources", ""),
                "split": "",
                "split_policy": source_row.get("split_policy", "")
                or "group-aware healthy negative split required",
                "source_detector_label": "",
                "source_detector_class_id": "",
                "source_generic_label": "healthy",
                "source_generic_class_id": "",
                "is_negative": True,
                "healthy_crop": crop,
                "negative_provenance": provenance,
            }
            forced_split = source_row.get("split_policy")
            samples.append(
                NegativeSample(
                    row=row,
                    image_source=image_source,
                    group_keys=negative_group_keys({**source_row, "sha256": sha256}),
                    forced_split=forced_split if forced_split in SPLITS else None,
                )
            )
    samples, duplicate_rejections = deduplicate_negative_samples(samples)
    return samples, [*rejected, *duplicate_rejections]


def assign_negative_splits(
    samples: list[NegativeSample],
    positive_rows: list[dict[str, object]],
) -> tuple[dict[int, str], dict[int, str]]:
    groups = {min(indices): indices for indices in negative_components(samples)}
    component_by_index = {
        index: root for root, indices in groups.items() for index in indices
    }

    positive_key_splits: dict[str, set[str]] = defaultdict(set)
    positive_brain_splits: dict[str, set[str]] = defaultdict(set)
    for row in positive_rows:
        for key in negative_group_keys(row):
            positive_key_splits[key].add(str(row["split"]))
        if row.get("brain_group_id"):
            positive_brain_splits[str(row["brain_group_id"])].add(str(row["split"]))

    group_ids = {
        root: "negative_"
        + hashlib.sha256(
            "\n".join(
                sorted(str(samples[index].row["sample_id"]) for index in indices)
            ).encode()
        ).hexdigest()[:16]
        for root, indices in groups.items()
    }
    group_crop_counts = {
        root: Counter(str(samples[index].row["crop"]) for index in indices)
        for root, indices in groups.items()
    }
    total_crop_counts = Counter(
        str(sample.row["crop"]) for sample in samples
    )
    target_sizes = {
        split: len(samples) * NEGATIVE_SPLIT_RATIOS[split] for split in SPLITS
    }
    target_crop_counts = {
        split: {
            crop: count * NEGATIVE_SPLIT_RATIOS[split]
            for crop, count in total_crop_counts.items()
        }
        for split in SPLITS
    }
    assigned_sizes = Counter()
    assigned_crops = {split: Counter() for split in SPLITS}
    group_assignments = {}

    def assign(root: int, split: str) -> None:
        group_assignments[root] = split
        assigned_sizes[split] += len(groups[root])
        assigned_crops[split].update(group_crop_counts[root])

    for root, indices in groups.items():
        positive_required = set()
        for index in indices:
            for key in samples[index].group_keys:
                positive_required.update(positive_key_splits.get(key, set()))
            brain_group_id = str(samples[index].row.get("brain_group_id", ""))
            positive_required.update(positive_brain_splits.get(brain_group_id, set()))
        required = positive_required or {
            samples[index].forced_split
            for index in indices
            if samples[index].forced_split
        }
        if len(required) > 1:
            raise RuntimeError(
                f"negative group {group_ids[root]} is tied to multiple splits: {sorted(required)}"
            )
        if required:
            assign(root, required.pop())

    remaining = sorted(
        (root for root in groups if root not in group_assignments),
        key=lambda root: (-len(groups[root]), group_ids[root]),
    )
    for root in remaining:
        def score(split: str) -> float:
            total_error = sum(
                (
                    assigned_sizes[candidate]
                    + (len(groups[root]) if candidate == split else 0)
                    - target_sizes[candidate]
                )
                ** 2
                for candidate in SPLITS
            ) / max(len(samples) ** 2, 1)
            crop_error = sum(
                (
                    assigned_crops[candidate][crop]
                    + (group_crop_counts[root][crop] if candidate == split else 0)
                    - target_crop_counts[candidate][crop]
                )
                ** 2
                / max(total_crop_counts[crop] ** 2, 1)
                for candidate in SPLITS
                for crop in total_crop_counts
            )
            return total_error + crop_error

        assign(root, min(SPLITS, key=lambda split: (score(split), split)))

    assignments = {
        index: group_assignments[component_by_index[index]] for index in range(len(samples))
    }
    sample_group_ids = {
        index: group_ids[component_by_index[index]] for index in range(len(samples))
    }
    return assignments, sample_group_ids


def split_hash(rows: list[dict[str, object]]) -> str:
    payload = "".join(
        f"{row['sample_id']}\0{row['sha256']}\0{row['leakage_group_id']}\n"
        for row in sorted(rows, key=lambda item: str(item["sample_id"]))
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def transform_duplicate_audit(
    source_root: Path,
    output_root: Path,
    labels_by_filename: dict[str, str],
) -> list[dict[str, object]]:
    rows, fields = read_csv(source_root / "duplicate_audit" / "duplicate_pairs.csv")
    output = []
    images_by_class_method: dict[tuple[str, str], set[str]] = defaultdict(set)
    groups_by_class_method: dict[tuple[str, str], set[str]] = defaultdict(set)
    combined_images: dict[str, set[str]] = defaultdict(set)
    dataset_name = output_root.name.removesuffix(".building")
    for row in rows:
        left_name = Path(row["left_path"]).name
        right_name = Path(row["right_path"]).name
        left_label = labels_by_filename[left_name]
        right_label = labels_by_filename[right_name]
        transformed = {
            **row,
            "left_path": f"{dataset_name}/images/{left_name}",
            "left_classes": left_label,
            "right_path": f"{dataset_name}/images/{right_name}",
            "right_classes": right_label,
            "class_conflict": left_label != right_label,
        }
        output.append(transformed)
        method = row["method"]
        for label, name in ((left_label, left_name), (right_label, right_name)):
            images_by_class_method[label, method].add(name)
            groups_by_class_method[label, method].add(row["group_id"])
            combined_images[label].add(name)

    audit_root = output_root / "duplicate_audit"
    write_csv(audit_root / "duplicate_pairs.csv", output, fields)
    summary = [
        {
            "dataset": dataset_name,
            "class": label,
            "exact_groups": len(groups_by_class_method[label, "exact"]),
            "exact_images": len(images_by_class_method[label, "exact"]),
            "perceptual_groups": len(groups_by_class_method[label, "perceptual"]),
            "perceptual_images": len(images_by_class_method[label, "perceptual"]),
            "embedding_groups": len(groups_by_class_method[label, "embedding"]),
            "embedding_images": len(images_by_class_method[label, "embedding"]),
            "combined_duplicate_images": len(combined_images[label]),
        }
        for label in CLASSES
    ]
    write_csv(audit_root / "duplicate_summary_by_class.csv", summary, list(summary[0]))
    return output


def build_leakage_audit(
    rows: list[dict[str, object]],
    duplicate_pairs: list[dict[str, object]],
    source_split_ids: dict[str, set[str]],
    output_positive_split_ids: dict[str, set[str]],
    source_name: str,
) -> dict[str, object]:
    split_by_filename = {
        Path(str(row["split_image_path"])).name: str(row["split"])
        for row in rows
    }
    roboflow_locations: dict[str, set[str]] = defaultdict(set)
    sample_locations: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        sample_locations[str(row["sample_id"])].add(str(row["split"]))
        key = roboflow_group(row)
        if key:
            roboflow_locations[key].add(str(row["split"]))
    visual_leaks = Counter()
    for pair in duplicate_pairs:
        left = split_by_filename[Path(str(pair["left_path"])).name]
        right = split_by_filename[Path(str(pair["right_path"])).name]
        if left != right:
            visual_leaks[str(pair["method"])] += 1
    coverage = {
        split: {str(row["label"]) for row in rows if row["split"] == split}
        for split in SPLITS
    }
    checks = {
        "split_assignment_changes": sum(
            source_split_ids[split] != output_positive_split_ids[split]
            for split in SPLITS
        ),
        "cross_split_sample_ids": sum(len(parts) > 1 for parts in sample_locations.values()),
        "cross_split_sha256": cross_split_values(rows, "sha256"),
        "cross_split_source_groups": cross_split_values(rows, "source_group"),
        "cross_split_brain_groups": cross_split_values(rows, "brain_group_id"),
        "cross_split_roboflow_augmentation_groups": sum(
            len(parts) > 1 for parts in roboflow_locations.values()
        ),
        "cross_split_negative_perceptual_pairs": cross_split_negative_perceptual_pairs(rows),
        "positive_negative_perceptual_conflicts": cross_label_perceptual_hashes(rows),
        "cross_split_leakage_group_ids": cross_split_values(rows, "leakage_group_id"),
        "cross_split_visual_pairs": dict(sorted(visual_leaks.items())),
        "missing_classes": {
            split: sorted(set(CLASSES) - labels)
            for split, labels in coverage.items()
            if not set(CLASSES) <= labels
        },
        "negative_rows_with_boxes": sum(
            row.get("is_negative") is True and int(row["box_count"]) != 0
            for row in rows
        ),
    }
    scalar_failure = any(
        value
        for key, value in checks.items()
        if key not in {"cross_split_visual_pairs", "missing_classes"}
    )
    return {
        "passed": not scalar_failure and not visual_leaks and not checks["missing_classes"],
        "checks": checks,
        "images": {
            split: sum(row["split"] == split for row in rows) for split in SPLITS
        },
        "negative_images": {
            split: sum(row["split"] == split and row.get("is_negative") is True for row in rows)
            for split in SPLITS
        },
        "taxonomy": "disease-centric classes aligned with m.xlsx",
        "classes": len(CLASSES),
        "split_assignments": (
            f"diseased samples preserved from {source_name}; "
            "healthy negatives assigned with exact/perceptual/source/Brain/Roboflow grouping"
        ),
        "duplicate_evidence": (
            "positive audit reused because images are byte-identical hard links or copies; "
            "negative exact/perceptual hashes and grouping keys audited directly"
        ),
    }


def transform_mapping(source_root: Path, output_root: Path) -> int:
    rows, _ = read_csv(source_root / "label_mapping.csv")
    output = []
    for row in rows:
        source_label = row["label"]
        label = CLASS_MAP[source_label]
        output.append(
            {
                "dataset": row["dataset"],
                "crop": row["crop"],
                "original_label": row["original_label"],
                "label": label,
                "class_id": CLASS_IDS[label],
                "source_detector_label": source_label,
                "source_detector_class_id": row["class_id"],
                "source_generic_label": row["generic_label"],
                "source_generic_class_id": row["generic_class_id"],
                "mapping_reason": f"disease-centric merge from {source_label}; {row['mapping_reason']}",
            }
        )
    write_csv(output_root / "label_mapping.csv", output, list(output[0]))
    return len(output)


def transform_original_distribution(source_root: Path, output_root: Path) -> None:
    rows, _ = read_csv(source_root / "original_class_distribution.csv")
    output = []
    for row in rows:
        source_label = row["label"]
        label = CLASS_MAP[source_label]
        output.append(
            {
                "crop": row["crop"],
                "original_label": row["original_label"],
                "label": label,
                "class_id": CLASS_IDS[label],
                "source_detector_label": source_label,
                "source_detector_class_id": row["class_id"],
                "images": row["images"],
                "boxes": row["boxes"],
            }
        )
    write_csv(output_root / "original_class_distribution.csv", output, list(output[0]))


def build(source_root: Path, negative_data_root: Path, output_root: Path) -> None:
    if source_root.resolve() == output_root.resolve():
        raise ValueError("refusing to overwrite the source dataset")
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite existing {output_root}")
    building = output_root.with_name(output_root.name + ".building")
    if building.exists():
        raise FileExistsError(f"remove stale build directory: {building}")
    (building / "images").mkdir(parents=True)
    (building / "labels").mkdir()
    for split in SPLITS:
        (building / "splits" / "images" / split).mkdir(parents=True)
        (building / "splits" / "labels" / split).mkdir(parents=True)
    (building / "splits" / "manifests").mkdir()

    try:
        source_manifest, _ = read_csv(source_root / "manifest.csv")
        transformed_manifest = []
        transformed_by_id: dict[str, dict[str, object]] = {}
        for row in source_manifest:
            image_source = source_root / row["image_path"]
            label_source = source_root / row["label_path"]
            if file_sha256(image_source) != row["sha256"]:
                raise ValueError(f"image hash changed: {image_source}")
            transformed = transform_row(row)
            image_output = building / row["image_path"]
            label_output = building / row["label_path"]
            link_or_copy(image_source, image_output)
            remapped = remap_annotation(
                label_source.read_text(encoding="utf-8"),
                label_source,
                int(row["class_id"]),
            )
            if len(remapped.splitlines()) != int(row["box_count"]):
                raise ValueError(f"box count changed: {label_source}")
            label_output.write_text(remapped, encoding="utf-8")
            with Image.open(image_source) as image:
                transformed["perceptual_hash"] = str(imagehash.phash(image))
                transformed["difference_hash"] = str(imagehash.dhash(image))
            transformed_manifest.append(transformed)
            transformed_by_id[row["sample_id"]] = transformed

        positive_hashes = {str(row["sha256"]) for row in transformed_manifest}
        positive_perceptual_hashes = {
            (str(row["perceptual_hash"]), str(row["difference_hash"]))
            for row in transformed_manifest
        }
        negative_samples, rejected_negatives = load_negative_samples(
            negative_data_root,
            positive_hashes,
            positive_perceptual_hashes,
            positive_brain_splits(source_root),
        )
        for sample in negative_samples:
            row = sample.row
            image_output = building / str(row["image_path"])
            label_output = building / str(row["label_path"])
            link_or_copy(sample.image_source, image_output)
            label_output.write_text("", encoding="utf-8")
            transformed_manifest.append(row)
            transformed_by_id[str(row["sample_id"])] = row
        write_csv(
            building / "manifest.csv",
            transformed_manifest,
            list(transformed_manifest[0]),
        )

        labels_by_filename = {
            Path(str(row["image_path"])).name: str(row["label"])
            for row in transformed_manifest
        }
        duplicate_pairs = transform_duplicate_audit(source_root, building, labels_by_filename)
        transform_original_distribution(source_root, building)
        source_mappings = transform_mapping(source_root, building)

        rejected, rejected_fields = read_csv(source_root / "rejected.csv")
        write_csv(building / "rejected.csv", rejected, rejected_fields)
        write_csv(
            building / "rejected_negatives.csv",
            rejected_negatives,
            [
                "crop",
                "image_path",
                "sha256",
                "source_dataset",
                "source_image",
                "brain_group_id",
                "linked_positive_splits",
                "canonical_sample_id",
                "reason",
            ],
        )

        source_split_ids: dict[str, set[str]] = {}
        output_positive_split_ids: dict[str, set[str]] = {}
        output_split_ids: dict[str, set[str]] = {}
        split_rows: dict[str, list[dict[str, object]]] = {}
        all_split_rows = []
        split_summary = Counter()
        for split in SPLITS:
            rows, _ = read_csv(source_root / "splits" / "manifests" / f"{split}.csv")
            source_split_ids[split] = {row["sample_id"] for row in rows}
            transformed_rows = []
            for row in rows:
                transformed = {
                    **transformed_by_id[row["sample_id"]],
                    "split": split,
                    "split_policy": row["split_policy"],
                    "leakage_group_id": row["leakage_group_id"],
                    "split_image_path": row["split_image_path"],
                    "split_label_path": row["split_label_path"],
                }
                transformed_rows.append(transformed)
                all_split_rows.append(transformed)
                split_summary[split, transformed["label"], "images"] += 1
                split_summary[split, transformed["label"], "boxes"] += int(transformed["box_count"])
                link_or_copy(
                    building / str(transformed["image_path"]),
                    building / str(transformed["split_image_path"]),
                )
                link_or_copy(
                    building / str(transformed["label_path"]),
                    building / str(transformed["split_label_path"]),
                )
            split_rows[split] = transformed_rows
            output_positive_split_ids[split] = {
                str(row["sample_id"]) for row in transformed_rows
            }

        negative_assignments, negative_group_ids = assign_negative_splits(
            negative_samples,
            all_split_rows,
        )
        for index, sample in enumerate(negative_samples):
            split = negative_assignments[index]
            row = sample.row
            image_name = Path(str(row["image_path"])).name
            label_name = Path(str(row["label_path"])).name
            transformed = {
                **row,
                "split": split,
                "split_policy": (
                    "grouped healthy negative; " + str(row["split_policy"])
                ),
                "leakage_group_id": negative_group_ids[index],
                "split_image_path": f"splits/images/{split}/{image_name}",
                "split_label_path": f"splits/labels/{split}/{label_name}",
            }
            split_rows[split].append(transformed)
            all_split_rows.append(transformed)
            split_summary[split, NEGATIVE_LABEL, "images"] += 1
            link_or_copy(
                building / str(transformed["image_path"]),
                building / str(transformed["split_image_path"]),
            )
            link_or_copy(
                building / str(transformed["label_path"]),
                building / str(transformed["split_label_path"]),
            )

        for split in SPLITS:
            split_rows[split].sort(key=lambda row: str(row["sample_id"]))
            output_split_ids[split] = {
                str(row["sample_id"]) for row in split_rows[split]
            }
            write_csv(
                building / "splits" / "manifests" / f"{split}.csv",
                split_rows[split],
                list(split_rows[split][0]),
            )

        if set().union(*output_split_ids.values()) != set(transformed_by_id):
            raise RuntimeError("split manifests do not cover the full dataset exactly once")

        image_counts = Counter(str(row["label"]) for row in transformed_manifest)
        box_counts = Counter()
        for row in transformed_manifest:
            box_counts[str(row["label"])] += int(row["box_count"])
        distribution = [
            {
                "class_id": CLASS_IDS[label],
                "label": label,
                "images": image_counts[label],
                "boxes": box_counts[label],
            }
            for label in CLASSES
        ]
        write_csv(
            building / "class_distribution.csv",
            distribution,
            ["class_id", "label", "images", "boxes"],
        )
        negative_distribution = [
            {
                "crop": crop,
                "images": sum(
                    row.get("is_negative") is True and row["crop"] == crop
                    for row in transformed_manifest
                ),
                "boxes": 0,
            }
            for crop in sorted(
                {
                    str(row["crop"])
                    for row in transformed_manifest
                    if row.get("is_negative") is True
                }
            )
        ]
        write_csv(
            building / "negative_distribution.csv",
            negative_distribution,
            ["crop", "images", "boxes"],
        )
        split_distribution = [
            {
                "split": split,
                "class_id": CLASS_IDS[label],
                "label": label,
                "images": split_summary[split, label, "images"],
                "boxes": split_summary[split, label, "boxes"],
            }
            for split in SPLITS
            for label in CLASSES
        ]
        split_distribution.extend(
            {
                "split": split,
                "class_id": -1,
                "label": NEGATIVE_LABEL,
                "images": split_summary[split, NEGATIVE_LABEL, "images"],
                "boxes": 0,
            }
            for split in SPLITS
        )
        write_csv(
            building / "splits" / "split_summary.csv",
            split_distribution,
            ["split", "class_id", "label", "images", "boxes"],
        )

        source_groups, _ = read_csv(source_root / "splits" / "leakage_groups.csv")
        labels_by_group: dict[str, set[str]] = defaultdict(set)
        for row in all_split_rows:
            labels_by_group[str(row["leakage_group_id"])].add(str(row["label"]))
        group_rows = [
            {**row, "labels": "|".join(sorted(labels_by_group[row["leakage_group_id"]]))}
            for row in source_groups
        ]
        negative_group_members: dict[str, list[int]] = defaultdict(list)
        for index, group_id in negative_group_ids.items():
            negative_group_members[group_id].append(index)
        group_rows.extend(
            {
                "leakage_group_id": group_id,
                "split": negative_assignments[indices[0]],
                "images": len(indices),
                "labels": NEGATIVE_LABEL,
                "crops": "|".join(
                    sorted({str(negative_samples[index].row["crop"]) for index in indices})
                ),
            }
            for group_id, indices in sorted(negative_group_members.items())
        )
        write_csv(building / "splits" / "leakage_groups.csv", group_rows, list(group_rows[0]))

        audit = build_leakage_audit(
            all_split_rows,
            duplicate_pairs,
            source_split_ids,
            output_positive_split_ids,
            source_root.name,
        )
        if not audit["passed"]:
            raise RuntimeError(f"leakage audit failed: {audit['checks']}")
        (building / "splits" / "leakage_audit.json").write_text(
            json.dumps(audit, indent=2) + "\n",
            encoding="utf-8",
        )

        split_hashes = {split: split_hash(rows) for split, rows in split_rows.items()}
        source_hashes = json.loads(
            (source_root / "splits" / "split_hashes.json").read_text(encoding="utf-8")
        )
        positive_split_hashes = {
            split: split_hash(
                [row for row in rows if row.get("is_negative") is not True]
            )
            for split, rows in split_rows.items()
        }
        if positive_split_hashes != source_hashes:
            raise RuntimeError("frozen positive split hashes changed")
        (building / "splits" / "split_hashes.json").write_text(
            json.dumps(split_hashes, indent=2) + "\n",
            encoding="utf-8",
        )
        (building / "splits" / "positive_split_hashes.json").write_text(
            json.dumps(positive_split_hashes, indent=2) + "\n",
            encoding="utf-8",
        )
        (building / "splits" / "data.yaml").write_text(
            "\n".join(
                [
                    "train: images/train",
                    "val: images/val",
                    "test: images/test",
                    "names:",
                    *(f"  {CLASS_IDS[label]}: {label}" for label in CLASSES),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (building / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
        summary = {
            "version": output_root.name,
            "source_version": source_root.name,
            "status": "split",
            "taxonomy": "disease-centric classes aligned with m.xlsx",
            "classes": len(CLASSES),
            "images": len(transformed_manifest),
            "disease_images": len(transformed_manifest) - len(negative_samples),
            "negative_images": len(negative_samples),
            "rejected_negative_images": len(rejected_negatives),
            "negative_provenance": dict(
                sorted(
                    Counter(
                        str(sample.row["negative_provenance"])
                        for sample in negative_samples
                    ).items()
                )
            ),
            "rejected_negative_reasons": dict(
                sorted(Counter(str(row["reason"]) for row in rejected_negatives).items())
            ),
            "boxes": sum(box_counts.values()),
            "source_mappings": source_mappings,
            "split_assignments": (
                f"diseased samples preserved from {source_root.name}; "
                "healthy negatives assigned with exact/perceptual/source/Brain/Roboflow grouping"
            ),
            "class_distribution": distribution,
            "negative_distribution": negative_distribution,
        }
        (building / "build_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
        building.replace(output_root)
    except Exception:
        shutil.rmtree(building, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build disease-centric classes plus healthy background negatives."
    )
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--negative-data-root", type=Path, default=NEGATIVE_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    rows, _ = read_csv(args.source_root / "manifest.csv")
    distribution = Counter(CLASS_MAP[row["label"]] for row in rows)
    negative_counts = Counter()
    rejected_reasons = Counter()
    brain_splits = positive_brain_splits(args.source_root)
    for dataset_root in sorted(
        path for path in args.negative_data_root.iterdir() if path.is_dir()
    ):
        manifest_path = dataset_root / "manifest.csv"
        if not manifest_path.is_file():
            continue
        negative_rows, _ = read_csv(manifest_path)
        for row in negative_rows:
            if row.get("is_negative", "").casefold() != "true":
                continue
            if healthy_negative_provenance(row) is None:
                rejected_reasons["missing explicit healthy provenance"] += 1
                continue
            linked_splits = brain_splits.get(row.get("brain_group_id", ""), set())
            if linked_splits - {"train"}:
                rejected_reasons["Brain-linked to positive validation/test"] += 1
            else:
                negative_counts[crop_from_dataset_name(dataset_root.name)] += 1
    print(
        f"classes={len(distribution)}, disease_images={len(rows)}, "
        f"negative_images={sum(negative_counts.values())}, "
        f"rejected_ambiguous_negatives={sum(rejected_reasons.values())}"
    )
    for label in CLASSES:
        print(f"{CLASS_IDS[label]:2d} {label:28s} images={distribution[label]:5d}")
    for crop, count in sorted(negative_counts.items()):
        if count:
            print(f" - healthy {crop:22s} images={count:5d}")
    for reason, count in sorted(rejected_reasons.items()):
        print(f" - rejected {reason}: {count}")
    if not args.apply:
        print("dry run only; pass --apply to build")
        return
    build(
        args.source_root.resolve(),
        args.negative_data_root.resolve(),
        args.output_root.resolve(),
    )
    print(f"build complete: {args.output_root.resolve()}")


if __name__ == "__main__":
    main()
