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
    except Exception:
        return None

    weights = ResNet18_Weights.DEFAULT
    try:
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        model.eval().to(device)
        return torch, model, weights.transforms()
    except RuntimeError as error:
        print(f"embedding confirmation disabled: {error}")
        return None


def cosine_embed_pairs(rows, pairs, embedder, device: str, threshold: float) -> set[tuple[int, int]]:
    if embedder is None:
        return {(left, right) for left, right, _distance in pairs}

    torch, model, transform = embedder
    needed = sorted({index for pair in pairs for index in pair[:2]})
    embeddings = {}
    with torch.inference_mode():
        for index in tqdm(needed, desc="resnet18 embeddings"):
            try:
                with Image.open(ROOT / rows[index]["local_path"]) as image:
                    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
                vector = model(tensor).squeeze(0)
                embeddings[index] = vector / vector.norm()
            except RuntimeError as error:
                print(f"embedding confirmation disabled: {error}")
                return {(left, right) for left, right, _distance in pairs}

    confirmed = set()
    for left, right, _distance in pairs:
        score = torch.dot(embeddings[left], embeddings[right]).item()
        if score >= threshold:
            confirmed.add((left, right))
    return confirmed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--phash-threshold", type=int, default=6)
    parser.add_argument("--embedding-threshold", type=float, default=0.97)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-embeddings", action="store_true")
    args = parser.parse_args()

    rows = read_rows(args.input)
    valid = []
    skipped = []
    for row in tqdm(rows, desc="hash images"):
        path = ROOT / row["local_path"]
        try:
            sha = file_sha256(path)
            phash = image_phash(path)
        except (OSError, UnidentifiedImageError) as error:
            skipped.append({**row, "sha256": row.get("sha256", ""), "phash": "", "dup_cluster_id": "", "keep": "false", "rejection_reason": str(error)})
            continue
        valid.append({**row, "sha256": sha, "phash": phash})

    dsu = DSU(range(len(valid)))
    by_sha = defaultdict(list)
    by_label = defaultdict(list)
    for index, row in enumerate(valid):
        by_sha[row["sha256"]].append(index)
        by_label[row["train_label"]].append(index)

    for indexes in by_sha.values():
        for index in indexes[1:]:
            dsu.union(indexes[0], index)

    phash_ints = [int(row["phash"], 16) for row in valid]
    candidate_pairs = []
    for label, indexes in by_label.items():
        for pos, left in enumerate(tqdm(indexes, desc=f"scan duplicates: {label}")):
            for right in indexes[pos + 1 :]:
                distance = hamming_int(phash_ints[left], phash_ints[right])
                if distance <= args.phash_threshold:
                    candidate_pairs.append((left, right, distance))

    device = args.device
    embedder = None if args.skip_embeddings else try_load_embedder(device)
    confirmed_pairs = cosine_embed_pairs(valid, candidate_pairs, embedder, device, args.embedding_threshold)
    for left, right in confirmed_pairs:
        dsu.union(left, right)

    clusters = defaultdict(list)
    for index in range(len(valid)):
        clusters[dsu.find(index)].append(index)

    cluster_ids = {}
    keep_indexes = set()
    for cluster_index, indexes in enumerate(sorted(clusters.values(), key=lambda ids: valid[min(ids)]["local_path"])):
        cluster_id = f"dup_{cluster_index:06d}"
        keep_indexes.add(sorted(indexes, key=lambda idx: valid[idx]["local_path"])[0])
        for index in indexes:
            cluster_ids[index] = cluster_id

    output = []
    for index, row in enumerate(valid):
        output.append({**row, "dup_cluster_id": cluster_ids[index], "keep": str(index in keep_indexes).lower()})
    output.extend(skipped)

    fieldnames = list(rows[0].keys()) + ["phash", "dup_cluster_id", "keep"]
    write_rows(args.output, output, fieldnames)
    write_rows(PAIRS, [{"left": valid[l]["local_path"], "right": valid[r]["local_path"], "hamming_distance": d} for l, r, d in candidate_pairs], ["left", "right", "hamming_distance"])
    print(f"rows: {len(output)}")
    print(f"kept: {sum(row['keep'] == 'true' for row in output)}")
    print(f"phash_candidate_pairs: {len(candidate_pairs)}")
    print(f"confirmed_duplicate_pairs: {len(confirmed_pairs)}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
