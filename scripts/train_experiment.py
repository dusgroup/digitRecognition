"""Reproducible digit 1-6 experiments for the 2023111049 report.

Run from the digitRecognition repository root with the project virtualenv.
The training/validation manifests exclude every exact test-image duplicate and
split real captures by session; images/test is never used for model selection.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="YOLO yaml or pretrained .pt")
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)  # Windows spawn workers hung in this session; 0 is reproducible
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr0", type=float, default=None)
    parser.add_argument("--optimizer", default="SGD")
    parser.add_argument("--patience", type=int, default=1000)
    parser.add_argument("--data", default="../experiments/data_clean.yaml")
    args = parser.parse_args()

    model = YOLO(args.model)
    kwargs = dict(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        optimizer=args.optimizer,
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        close_mosaic=0,       # same as the original train.py
        cache=False,
        device=0,
        amp=True,
        project="runs/train",
        name=args.name,
        exist_ok=True,
        plots=True,
        save=True,
        val=True,
    )
    if args.lr0 is not None:
        kwargs["lr0"] = args.lr0
    model.train(**kwargs)
    print(f"EXPERIMENT_COMPLETE name={args.name} save_dir={model.trainer.save_dir}")


if __name__ == "__main__":
    main()
