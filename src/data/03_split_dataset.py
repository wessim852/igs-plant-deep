from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from labels import CLASSES, phenology_weight


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "metadata" / "cleaned_manifest.csv"
SPLITS = ROOT / "splits"
SEED = 42


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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


def add_train_weights(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    counts = Counter(row["train_label"] for row in rows)
    total = len(rows)
    class_weights = {label: total / (len(counts) * count) for label, count in counts.items()}
    weighted = []
    for row in rows:
        weight = class_weights[row["train_label"]] * phenology_weight(row["train_label"], row.get("phenology", ""))
        weighted.append({**row, "sample_weight": f"{weight:.8f}"})
    return weighted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=SPLITS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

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
    train_rows = add_train_weights(splits["train"])
    val_rows = [{**row, "sample_weight": ""} for row in splits["val"]]
    test_rows = [{**row, "sample_weight": ""} for row in splits["test"]]
    fieldnames = list(rows[0].keys()) + ["split", "sample_weight"]

    write_rows(args.output_dir / "train.csv", train_rows, fieldnames)
    write_rows(args.output_dir / "val.csv", val_rows, fieldnames)
    write_rows(args.output_dir / "test.csv", test_rows, fieldnames)

    for name, split_rows in {"train": train_rows, "val": val_rows, "test": test_rows}.items():
        print(name, len(split_rows), dict(sorted(Counter(row["train_label"] for row in split_rows).items())))


if __name__ == "__main__":
    main()
