"""Run the trained EP-Enhancer detector on a local image, video or directory."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Image, video or input directory")
    parser.add_argument("--weights", required=True, type=Path, help="Local trained EP-Enhancer .pt checkpoint")
    parser.add_argument("--device", help="Device such as cpu or 0 (default: automatic)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--project", type=Path, default=Path("runs/predict"))
    parser.add_argument("--name", default="duo")
    args = parser.parse_args()
    if not args.source.exists():
        parser.error(f"Input path does not exist: {args.source}")
    if not args.weights.is_file() or args.weights.suffix.lower() != ".pt":
        parser.error(f"Expected a local .pt checkpoint: {args.weights}")

    from ultralytics import YOLO

    model = YOLO(str(args.weights.resolve()), task="detect")
    results = model.predict(
        source=str(args.source.resolve()), stream=True, save=True,
        device=args.device, imgsz=args.imgsz, conf=args.conf,
        project=str(args.project.resolve()), name=args.name,
    )
    for result in results:
        print(f"{Path(result.path).name}: {len(result.boxes)} detections")


if __name__ == "__main__":
    main()
