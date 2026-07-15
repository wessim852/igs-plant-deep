from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from labels import CLASSES


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "metadata" / "cleaned_manifest.csv"
SPLITS = ROOT / "splits"
SEED = 42


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fieldnames} for row in rows)
    temporary.replace(path)


def group_id(row: dict[str, str]) -> str:
    return f"{row.get('source', '')}:{row.get('source_record_id') or row.get('observation_id') or row.get('local_path')}"


def assert_no_group_overlap(splits: dict[str, list[dict[str, str]]]) -> None:
    seen = defaultdict(set)
    for split, rows in splits.items():
        for row in rows:
            seen[group_id(row)].add(split)
    leaked = {group: parts for group, parts in seen.items() if len(parts) > 1}
    if leaked:
        group, parts = next(iter(leaked.items()))
        raise RuntimeError(f"group leakage: {group} appears in {sorted(parts)}")


def cap_class_groups(rows: list[dict[str, str]], label: str, cap: int, seed: int) -> list[dict[str, str]]:
    if cap <= 0:
        raise ValueError("class cap must be positive")
    groups = defaultdict(list)
    kept = []
    for row in rows:
        if row["train_label"] == label:
            groups[group_id(row)].append(row)
        else:
            kept.append(row)

    group_ids = sorted(groups)
    random.Random(seed).shuffle(group_ids)
    selected = 0
    for identifier in group_ids:
        group = groups[identifier]
        if selected + len(group) <= cap:
            kept.extend(group)
            selected += len(group)
    return sorted(kept, key=lambda row: row["local_path"])


def prepare_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        {
            **{key: value.replace("\r\n", " ").replace("\n", " ").replace("\r", " ") for key, value in row.items()},
            "sample_weight": "",
        }
        for row in rows
    ]


def extend_training_split(input_path: Path, output_dir: Path, source: str) -> None:
    cleaned_rows = read_rows(input_path)
    splits = {name: read_rows(output_dir / f"{name}.csv") for name in ("train", "val", "test")}
    assert_no_group_overlap(splits)

    assigned_paths = {row["local_path"] for rows in splits.values() for row in rows}
    assigned_groups = {group_id(row) for rows in splits.values() for row in rows}
    cluster_by_path = {row["local_path"]: row.get("dup_cluster_id", "") for row in cleaned_rows}
    assigned_clusters = {cluster_by_path[path] for path in assigned_paths if cluster_by_path.get(path)}

    additions = [
        row
        for row in cleaned_rows
        if row.get("keep") == "true"
        and row.get("source") == source
        and row.get("train_label") in CLASSES
        and row.get("local_path") not in assigned_paths
        and group_id(row) not in assigned_groups
        and row.get("dup_cluster_id", "") not in assigned_clusters
        and (ROOT / row.get("local_path", "")).is_file()
    ]
    if not additions:
        print("train split unchanged: no new eligible images")
        return

    additions = prepare_rows([{**row, "split": "train"} for row in additions])
    updated_train = sorted([*splits["train"], *additions], key=lambda row: row["local_path"])
    assert_no_group_overlap({"train": updated_train, "val": splits["val"], "test": splits["test"]})
    if not splits["train"]:
        raise RuntimeError("cannot extend an empty training split")
    fieldnames = list(splits["train"][0])
    fieldnames.extend(
        field
        for field in additions[0]
        if field not in fieldnames
    )
    write_rows(output_dir / "train.csv", updated_train, fieldnames)
    print(f"train split extended by {len(additions)} images")
    print(dict(sorted(Counter(row["train_label"] for row in additions).items())))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=SPLITS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--olive-train-cap", type=int, default=2000)
    parser.add_argument(
        "--extend-train-only",
        action="store_true",
        help="append new deduplicated rows to train without changing validation or test",
    )
    parser.add_argument("--extend-source", default="plantclef", help="source to append with --extend-train-only")
    args = parser.parse_args()

    if args.extend_train_only:
        extend_training_split(args.input, args.output_dir, args.extend_source)
        return

    rows = [
        row
        for row in read_rows(args.input)
        if row.get("keep") == "true" and row.get("train_label") in CLASSES and Path(ROOT / row.get("local_path", "")).exists()
    ]
    rows = sorted(rows, key=lambda row: row["local_path"])
    labels = [row["train_label"] for row in rows]
    groups = [group_id(row) for row in rows]

    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=args.seed)
    fold_by_index = {}
    for fold, (_train, test) in enumerate(splitter.split(rows, labels, groups)):
        for index in test:
            fold_by_index[index] = fold

    splits = {"train": [], "val": [], "test": []}
    for index, row in enumerate(rows):
        fold = fold_by_index[index]
        if fold == 0:
            split = "test"
        elif fold == 1:
            split = "val"
        else:
            split = "train"
        splits[split].append({**row, "split": split})

    assert_no_group_overlap(splits)
    train_rows = cap_class_groups(splits["train"], "olive", args.olive_train_cap, args.seed)
    train_rows = prepare_rows(train_rows)
    val_rows = prepare_rows(splits["val"])
    test_rows = prepare_rows(splits["test"])
    fieldnames = list(rows[0].keys()) + ["split", "sample_weight"]

    write_rows(args.output_dir / "train.csv", train_rows, fieldnames)
    write_rows(args.output_dir / "val.csv", val_rows, fieldnames)
    write_rows(args.output_dir / "test.csv", test_rows, fieldnames)

    for name, split_rows in {"train": train_rows, "val": val_rows, "test": test_rows}.items():
        print(name, len(split_rows), dict(sorted(Counter(row["train_label"] for row in split_rows).items())))


if __name__ == "__main__":
    main()
