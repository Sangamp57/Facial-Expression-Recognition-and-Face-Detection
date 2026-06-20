from ultralytics import YOLO
from pathlib import Path
import pandas as pd
import argparse
import torch


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, default="yolov8n_wider_scratch.pt")
    parser.add_argument("--data", type=str, default="data_wider.yaml")
    parser.add_argument("--imgsz", type=int, default=640)

    args = parser.parse_args()

    if not Path(args.model).exists():
        raise FileNotFoundError(f"{args.model} not found.")

    if not Path(args.data).exists():
        raise FileNotFoundError(f"{args.data} not found.")

    if torch.cuda.is_available():
        device = 0
        print("GPU detected:", torch.cuda.get_device_name(0))
    else:
        device = "cpu"
        print("No GPU detected. Using CPU.")

    model = YOLO(args.model)

    metrics = model.val(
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
            "Dataset"
        ],
        "Value": [
            round(precision, 4),
            round(recall, 4),
            round(map50, 4),
            round(map5095, 4),
            args.model,
            "WIDER FACE"
        ]
    })

    df.to_csv("face_detection_metrics.csv", index=False)

    print("\nValidation metrics:")
    print(df)
    print("\nSaved: face_detection_metrics.csv")


if __name__ == "__main__":
    main()