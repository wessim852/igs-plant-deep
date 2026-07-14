from __future__ import annotations

import argparse
import csv
import hashlib
import warnings
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "metadata" / "metadata_manifest.csv"
OUTPUT = ROOT / "metadata" / "cleaned_manifest.csv"
PAIRS = ROOT / "metadata" / "near_duplicate_pairs.csv"

Image.MAX_IMAGE_PIXELS = None
warnings.simplefilter("ignore", Image.DecompressionBombWarning)


class DSU:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left, right):
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_phash_cache(path: Path) -> dict[str, tuple[str, str]]:
    if not path.exists():
        return {}
    return {
        row["local_path"]: (row.get("sha256", ""), row["phash"])
        for row in read_rows(path)
        if row.get("local_path") and row.get("phash")
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_phash(path: Path) -> str:
    with Image.open(path) as image:
        return str(imagehash.phash(image.convert("RGB")))


def hamming_int(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def try_load_embedder(device: str):
    try:
        import torch
        from torchvision.models import ResNet18_Weights, resnet18
    except Exception as error:
        print(f"embedding confirmation unavailable: {error}")
        return None

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    weights = ResNet18_Weights.DEFAULT
    try:
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        model.eval().to(resolved_device)
        return torch, model, weights.transforms(), resolved_device
    except Exception as error:
        print(f"embedding confirmation unavailable: {error}")
        return None


def phash_candidate_pairs(rows: list[dict[str, str]], threshold: int) -> list[tuple[int, int, int]]:
    if not 0 <= threshold < 64:
        raise ValueError("pHash threshold must be in [0, 63]")

    values = [int(row["phash"], 16) for row in rows]
    part_count = threshold + 1
    base_width, wider_parts = divmod(64, part_count)
    widths = [base_width + int(index < wider_parts) for index in range(part_count)]
    keys_by_row = []
    buckets = [defaultdict(list) for _ in widths]
    for index, value in enumerate(values):
        shift = 0
        keys = []
        for part, width in enumerate(widths):
            key = (value >> shift) & ((1 << width) - 1)
            keys.append(key)
            buckets[part][key].append(index)
            shift += width
        keys_by_row.append(keys)

    pairs = []
    for part, part_buckets in enumerate(buckets):
        for indexes in part_buckets.values():
            for position, left in enumerate(indexes):
                for right in indexes[position + 1 :]:
                    if any(keys_by_row[left][previous] == keys_by_row[right][previous] for previous in range(part)):
                        continue
                    distance = hamming_int(values[left], values[right])
                    if distance <= threshold:
                        pairs.append((left, right, distance))

    return sorted(pairs)


def cosine_embed_pairs(rows, pairs, embedder, threshold: float) -> set[tuple[int, int]]:
    if embedder is None:
        raise RuntimeError("embedding confirmation is unavailable; rerun with --skip-embeddings to use pHash-only deduplication")

    torch, model, transform, device = embedder
    needed = sorted({index for pair in pairs for index in pair[:2]})
    embeddings = {}
    with torch.inference_mode():
        for index in tqdm(needed, desc="resnet18 embeddings"):
            with Image.open(ROOT / rows[index]["local_path"]) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            vector = model(tensor).squeeze(0)
            embeddings[index] = vector / vector.norm()

    confirmed = set()
    for left, right, _distance in pairs:
        score = torch.dot(embeddings[left], embeddings[right]).item()
        if score >= threshold:
            confirmed.add((left, right))
    return confirmed


def select_cluster_rows(valid, clusters):
    cluster_ids = {}
    keep_indexes = set()
    conflict_indexes = set()
    for cluster_index, indexes in enumerate(sorted(clusters.values(), key=lambda ids: valid[min(ids)]["local_path"])):
        cluster_id = f"dup_{cluster_index:06d}"
        labels = {valid[index]["train_label"] for index in indexes}
        if len(labels) > 1:
            conflict_indexes.update(indexes)
        else:
            keep_indexes.add(min(indexes, key=lambda index: valid[index]["local_path"]))
        for index in indexes:
            cluster_ids[index] = cluster_id
    return cluster_ids, keep_indexes, conflict_indexes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--phash-threshold", type=int, default=6)
    parser.add_argument("--embedding-threshold", type=float, default=0.97)
    parser.add_argument("--device", default="", help="embedding device; defaults to CUDA when available, otherwise CPU")
    parser.add_argument("--skip-embeddings", action="store_true")
    args = parser.parse_args()

    rows = read_rows(args.input)
    phash_cache = read_phash_cache(args.output)
    valid = []
    skipped = []
    for row in tqdm(rows, desc="hash images"):
        path = ROOT / row["local_path"]
        try:
            sha = file_sha256(path)
            cached_sha, cached_phash = phash_cache.get(row["local_path"], ("", ""))
            phash = cached_phash if cached_sha == sha else image_phash(path)
        except (OSError, UnidentifiedImageError) as error:
            skipped.append({**row, "sha256": row.get("sha256", ""), "phash": "", "dup_cluster_id": "", "keep": "false", "rejection_reason": str(error)})
            continue
        valid.append({**row, "sha256": sha, "phash": phash})

    dsu = DSU(range(len(valid)))
    by_sha = defaultdict(list)
    for index, row in enumerate(valid):
        by_sha[row["sha256"]].append(index)

    for indexes in by_sha.values():
        for index in indexes[1:]:
            dsu.union(indexes[0], index)

    candidate_pairs = phash_candidate_pairs(valid, args.phash_threshold)

    if args.skip_embeddings:
        confirmed_pairs = {(left, right) for left, right, _distance in candidate_pairs}
    else:
        confirmed_pairs = cosine_embed_pairs(
            valid,
            candidate_pairs,
            try_load_embedder(args.device),
            args.embedding_threshold,
        )
    for left, right in confirmed_pairs:
        dsu.union(left, right)

    clusters = defaultdict(list)
    for index in range(len(valid)):
        clusters[dsu.find(index)].append(index)

    cluster_ids, keep_indexes, conflict_indexes = select_cluster_rows(valid, clusters)

    output = []
    for index, row in enumerate(valid):
        rejection_reason = "cross_label_duplicate" if index in conflict_indexes else row.get("rejection_reason", "")
        output.append(
            {
                **row,
                "dup_cluster_id": cluster_ids[index],
                "keep": str(index in keep_indexes).lower(),
                "rejection_reason": rejection_reason,
            }
        )
    output.extend(skipped)

    fieldnames = list(rows[0].keys()) + ["phash", "dup_cluster_id", "keep"]
    write_rows(args.output, output, fieldnames)
    write_rows(
        PAIRS,
        [
            {
                "left": valid[left]["local_path"],
                "right": valid[right]["local_path"],
                "left_label": valid[left]["train_label"],
                "right_label": valid[right]["train_label"],
                "hamming_distance": distance,
            }
            for left, right, distance in candidate_pairs
        ],
        ["left", "right", "left_label", "right_label", "hamming_distance"],
    )
    print(f"rows: {len(output)}")
    print(f"kept: {sum(row['keep'] == 'true' for row in output)}")
    print(f"phash_candidate_pairs: {len(candidate_pairs)}")
    print(f"confirmed_duplicate_pairs: {len(confirmed_pairs)}")
    print(f"cross_label_conflict_images: {len(conflict_indexes)}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
