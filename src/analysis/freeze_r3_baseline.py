from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = ROOT / "outputs" / "efficientnet_b3_40class_v3" / "r3_trivial"
DEFAULT_OUTPUT = ROOT / "metadata" / "r3_next_iteration" / "r3_baseline_lock.json"
SPLIT_NAMES = ("train", "val", "test")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def file_record(path: Path) -> dict[str, str | int]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": relative_path(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def split_group(row: dict[str, str]) -> str:
    identifier = row.get("source_record_id") or row.get("observation_id") or row["local_path"]
    return f"{row.get('source', '')}:{identifier}"


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def build_lock(run_dir: Path, splits_dir: Path) -> dict[str, object]:
    artifact_paths = {
        "checkpoint": run_dir / "checkpoints" / "best_model.pt",
        "checkpoint_temperature": run_dir / "checkpoints" / "temperature_calibration.json",
        "evaluation_report": run_dir / "evaluation_report.json",
        "label_encoder": run_dir / "label_encoder.json",
        "test_predictions": run_dir / "predictions_calibrated.csv",
        "validation_predictions": run_dir / "val_predictions_calibrated.csv",
    }
    split_paths = {name: splits_dir / f"{name}.csv" for name in SPLIT_NAMES}
    split_rows = {name: read_csv(path) for name, path in split_paths.items()}

    path_sets = {name: {row["local_path"] for row in rows} for name, rows in split_rows.items()}
    group_sets = {name: {split_group(row) for row in rows} for name, rows in split_rows.items()}
    for index, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[index + 1 :]:
            if path_sets[left] & path_sets[right]:
                raise RuntimeError(f"filepath leakage between {left} and {right}")
            if group_sets[left] & group_sets[right]:
                raise RuntimeError(f"observation-group leakage between {left} and {right}")

    predictions = read_csv(artifact_paths["test_predictions"])
    prediction_paths = {row["local_path"] for row in predictions}
    if len(predictions) != len(prediction_paths):
        raise RuntimeError("test prediction cache contains duplicate local_path values")
    if prediction_paths != path_sets["test"]:
        raise RuntimeError("test prediction cache does not exactly match splits/test.csv")

    report = json.loads(artifact_paths["evaluation_report"].read_text(encoding="utf-8"))
    calibration = json.loads(artifact_paths["checkpoint_temperature"].read_text(encoding="utf-8"))
    checkpoint_hash = sha256(artifact_paths["checkpoint"])
    recorded_hash = calibration.get("checkpoint", {}).get("sha256")
    if recorded_hash != checkpoint_hash:
        raise RuntimeError("checkpoint hash does not match temperature calibration metadata")

    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "run_name": run_dir.name,
        "run_directory": relative_path(run_dir),
        "artifacts": {name: file_record(path) for name, path in artifact_paths.items()},
        "splits": {
            name: {
                **file_record(split_paths[name]),
                "rows": len(split_rows[name]),
                "observation_groups": len(group_sets[name]),
                "class_counts": dict(sorted(Counter(row["train_label"] for row in split_rows[name]).items())),
            }
            for name in SPLIT_NAMES
        },
        "metrics": {
            name: report["splits"][name]["metrics"]
            for name in SPLIT_NAMES
            if name in report.get("splits", {})
        },
        "calibration": {
            "temperature": calibration["temperature"],
            "test_ece": calibration["test_after_temperature"]["expected_calibration_error"],
            "validation_ece": calibration["validation_after_temperature"]["expected_calibration_error"],
        },
        "test_predictions": {
            "rows": len(predictions),
            "correct": sum(row["correct"].lower() == "true" for row in predictions),
            "wrong": sum(row["correct"].lower() != "true" for row in predictions),
        },
        "policy": {
            "validation_and_test_are_frozen": True,
            "new_samples_must_be_staged_outside_existing_splits": True,
            "do_not_rerun_global_split_after_collection": True,
            "validation_is_for_model_selection": True,
            "test_is_for_final_candidate_evaluation_only": True,
        },
    }


def verify_lock(path: Path) -> None:
    lock = json.loads(path.read_text(encoding="utf-8"))
    records = list(lock["artifacts"].values()) + list(lock["splits"].values())
    failures = []
    for record in records:
        recorded_path = Path(record["path"])
        file_path = recorded_path if recorded_path.is_absolute() else ROOT / recorded_path
        if not file_path.is_file():
            failures.append(f"missing: {record['path']}")
        elif sha256(file_path) != record["sha256"]:
            failures.append(f"hash changed: {record['path']}")
    if failures:
        raise RuntimeError("R3 baseline verification failed:\n" + "\n".join(failures))
    print(f"R3 baseline verified: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze or verify the exact R3 model and data baseline.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.verify:
        verify_lock(args.output)
        return
    if args.output.exists() and not args.force:
        raise FileExistsError(f"lock already exists; use --verify or --force: {args.output}")

    lock = build_lock(args.run_dir, args.splits_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"R3 baseline locked: {args.output}")
    print(f"checkpoint sha256: {lock['artifacts']['checkpoint']['sha256']}")


if __name__ == "__main__":
    main()
