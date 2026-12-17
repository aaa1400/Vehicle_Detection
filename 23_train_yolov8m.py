
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

WANDB_DIR = PROJECT_ROOT / "wandb"
WANDB_DIR.mkdir(parents=True, exist_ok=True)

os.environ["WANDB_MODE"] = "offline"
os.environ["WANDB_PROJECT"] = "vehicle-detection"
os.environ["WANDB_DIR"] = str(WANDB_DIR)

from ultralytics import YOLO

print("=" * 55)
print("YOLOv8 MEDIUM - VEHICLE DETECTION")
print("=" * 55)

model = YOLO("yolov8m.pt")

results = model.train(
    data=str(PROJECT_ROOT / "dataset" / "data.yaml"),

    epochs=30,
    patience=8,

    imgsz=320,
    batch=2,
    workers=0,
    device="cpu",

    cache=False,
    seed=42,
    deterministic=True,

    plots=True,
    save=True,
    save_period=5,

    project=str(
        PROJECT_ROOT / "runs" / "vehicle_detection"
    ),
    name="yolov8m_main",
    exist_ok=False,

    verbose=True
)

print("\nTraining completed.")
print("Results saved in:")
print(
    PROJECT_ROOT
    / "runs"
    / "vehicle_detection"
    / "yolov8m_main"
)
