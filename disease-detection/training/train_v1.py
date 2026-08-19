from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "species-disease-v1" / "data.yaml"
DEFAULT_PROJECT = ROOT / "species-disease-v1" / "runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the species-specific disease detector.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default="yolo11s_1280")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=-1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, metavar="LAST_PT")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"dataset config not found: {args.data}")
    if args.resume and not args.resume.is_file():
        raise FileNotFoundError(f"resume checkpoint not found: {args.resume}")
    model = YOLO(str(args.resume.resolve()) if args.resume else args.model)
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        amp=True,
        pretrained=True,
        val=True,
        plots=True,
        save=True,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=bool(args.resume),
        resume=bool(args.resume),
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        degrees=10.0,
        translate=0.1,
        scale=0.3,
        shear=2.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=15,
    )


if __name__ == "__main__":
    main()
