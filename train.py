"""Train EP-Enhancer and its YOLOv8 detector jointly from scratch."""

import argparse
from pathlib import Path


MODEL_CONFIG = Path(__file__).resolve().parent / "ultralytics/cfg/models/v8/yolov8_EP.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Local YOLO detection dataset YAML")
    parser.add_argument("--device", help="Device such as cpu or 0 (default: automatic)")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=3327)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--project", type=Path, default=Path("runs/train"))
    parser.add_argument("--name", default="exp")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument(
        "--amp", dest="amp", action="store_true",
        help="Enable mixed precision on CUDA (default); the AMP check may fetch probe weights",
    )
    precision.add_argument("--no-amp", dest="amp", action="store_false", help="Use full precision and skip the AMP check")
    parser.set_defaults(amp=True)
    args = parser.parse_args()
    if not args.data.is_file() or args.data.suffix.lower() not in {".yaml", ".yml"}:
        parser.error(f"Expected a local dataset YAML file: {args.data}")

    from ultralytics import YOLO

    model = YOLO(str(MODEL_CONFIG), task="detect")
    model.train(
        data=str(args.data.resolve()),
        device=args.device,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        seed=args.seed,
        patience=args.patience,
        amp=args.amp,
        pretrained=False,
        close_mosaic=10,
        project=str(args.project.resolve()),
        name=args.name,
    )


if __name__ == "__main__":
    main()
