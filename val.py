"""Evaluate an EP-Enhancer checkpoint on a local detection dataset."""

import argparse
from functools import partial
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="Local trained EP-Enhancer .pt checkpoint")
    parser.add_argument("--data", required=True, type=Path, help="Local YOLO detection dataset YAML")
    parser.add_argument(
        "--align-classes-by-name", action="store_true",
        help="Remap ground-truth class IDs when dataset and checkpoint contain the same names in a different order",
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", help="Device such as cpu or 0 (default: automatic)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.001, help="Detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold for non-maximum suppression")
    parser.add_argument("--project", type=Path, default=Path("runs/val"))
    parser.add_argument("--name", default="exp")
    args = parser.parse_args()
    if not args.weights.is_file() or args.weights.suffix.lower() != ".pt":
        parser.error(f"Expected a local .pt checkpoint: {args.weights}")
    if not args.data.is_file() or args.data.suffix.lower() not in {".yaml", ".yml"}:
        parser.error(f"Expected a local dataset YAML file: {args.data}")

    from ultralytics import YOLO
    from ep_validation import EPDetectionValidator

    model = YOLO(str(args.weights.resolve()), task="detect")
    metrics = model.val(
        validator=partial(EPDetectionValidator, align_classes_by_name=args.align_classes_by_name),
        data=str(args.data.resolve()),
        split=args.split,
        device=args.device,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        conf=args.conf,
        iou=args.iou,
        project=str(args.project.resolve()),
        name=args.name,
    )
    print(f"mAP50 = {metrics.box.map50:.2%}  |  mAP75 = {metrics.box.map75:.2%}  |  mAP50:95 = {metrics.box.map:.2%}")


if __name__ == "__main__":
    main()
