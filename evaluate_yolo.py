from ultralytics import YOLO
import pandas as pd
from pathlib import Path


# =========================================================
# Paths
# =========================================================
MODEL_PATH = "YOLO_Training_Result/best.pt"

# Use your real WIDER FACE data config if available
DATA_YAML = "data_wider.yaml"

# Save metrics inside YOLO_Training_Result folder
OUTPUT_CSV = "YOLO_Training_Result/face_detection_metrics.csv"


# =========================================================
# Check files
# =========================================================
if not Path(MODEL_PATH).exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}\n"
        "Make sure YOLO_Training_Result/best.pt exists."
    )

if not Path(DATA_YAML).exists():
    raise FileNotFoundError(
        f"Data YAML not found: {DATA_YAML}\n"
        "Make sure data_wider.yaml exists in the main project folder."
    )


# =========================================================
# Load and Evaluate YOLO Model
# =========================================================
print("Loading YOLO model...")
model = YOLO(MODEL_PATH)

print("Evaluating YOLO face detection model...")
metrics = model.val(
    data=DATA_YAML,
    imgsz=640,
    split="val"
)


# =========================================================
# Extract Metrics
# =========================================================
precision = metrics.box.mp
recall = metrics.box.mr
map50 = metrics.box.map50
map5095 = metrics.box.map


# =========================================================
# Save Metrics
# =========================================================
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
        round(float(precision), 4),
        round(float(recall), 4),
        round(float(map50), 4),
        round(float(map5095), 4),
        "YOLOv8n",
        "WIDER FACE",
        "From scratch",
        "100",
        "640",
        "16"
    ]
})

Path("YOLO_Training_Result").mkdir(exist_ok=True)
df.to_csv(OUTPUT_CSV, index=False)

print("\nFace detection metrics saved successfully:")
print(df)
print(f"\nSaved file: {OUTPUT_CSV}")
print("YOLO validation results folder: runs/detect/val")