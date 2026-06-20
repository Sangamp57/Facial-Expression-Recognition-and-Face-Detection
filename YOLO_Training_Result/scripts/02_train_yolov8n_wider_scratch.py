from ultralytics import YOLO
from pathlib import Path
import pandas as pd
import shutil
import argparse
import torch


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", type=str, default="data_wider.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--run-name", type=str, default="wider_yolov8n_scratch")
    parser.add_argument("--output-model", type=str, default="yolov8n_wider_scratch.pt")

    args = parser.parse_args()

    data_yaml = Path(args.data)

    if not data_yaml.exists():
        raise FileNotFoundError(f"{args.data} not found.")

    if torch.cuda.is_available():
        device = 0
        print("GPU detected.")
        print("GPU name:", torch.cuda.get_device_name(0))
    else:
        device = "cpu"
        print("No GPU detected.")
        print("Training from scratch on CPU will be very slow.")

    print("\nCreating YOLOv8n model from scratch...")
    print("This does NOT use yolov8n.pt or yolov8n_100e.pt.")
    print("Model architecture: yolov8n.yaml")

    model = YOLO("yolov8n.yaml")

    print("\nStarting YOLOv8n training from scratch...\n")

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project="runs",
        name=args.run_name,
        device=device,
        workers=0,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        patience=20,
        close_mosaic=10,
        plots=True,
        pretrained=False
    )

    print("\nTraining completed.")

    candidates = list(Path("runs").rglob("best.pt"))
    if not candidates:
        raise FileNotFoundError("No best.pt found under runs/")

    best_model_path = max(candidates, key=lambda x: x.stat().st_mtime)
    print(f"Using best model: {best_model_path}")

    shutil.copy2(best_model_path, args.output_model)

    print(f"\nBest model copied to: {args.output_model}")

    print("\nValidating best model...")

    trained_model = YOLO(args.output_model)

    metrics = trained_model.val(
        data=args.data,
        imgsz=args.imgsz,
        split="val",
        device=device,
        plots=True
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)

    df = pd.DataFrame({
        "Metric": [
            "Precision",
            "Recall",
            "mAP@0.5",
            "mAP@0.5:0.95",
            "Model",
            "Dataset",
            "Training Type",
            "Epochs",
            "Image Size",
            "Batch Size"
        ],
        "Value": [
            round(precision, 4),
            round(recall, 4),
            round(map50, 4),
            round(map5095, 4),
            "YOLOv8n",
            "WIDER FACE",
            "From scratch",
            args.epochs,
            args.imgsz,
            args.batch
        ]
    })

    df.to_csv("face_detection_metrics.csv", index=False)

    print("\nFace detection metrics:")
    print(df)

    print("\nSaved outputs:")
    print(f"1. {args.output_model}")
    print("2. face_detection_metrics.csv")
    print(f"3. Best model path: {best_model_path}")


if __name__ == "__main__":
    main()
