from ultralytics import YOLO
from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, default="yolov8n_wider_scratch.pt")
    parser.add_argument("--source", type=str, default="face_dataset/images/val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)

    args = parser.parse_args()

    if not Path(args.model).exists():
        raise FileNotFoundError(f"{args.model} not found.")

    if not Path(args.source).exists():
        raise FileNotFoundError(f"{args.source} not found.")

    model = YOLO(args.model)

    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        save=True,
        project="runs/detect",
        name="wider_scratch_predictions"
    )

    print("\nPrediction completed.")
    print("Check output folder:")
    print("runs/detect/wider_scratch_predictions")


if __name__ == "__main__":
    main()