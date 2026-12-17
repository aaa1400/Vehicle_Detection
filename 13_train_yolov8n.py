
import os
from pathlib import Path

# ------------------------------------------
# 1. Configure offline experiment tracking
# ------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
WANDB_DIR = PROJECT_ROOT / "wandb"

WANDB_DIR.mkdir(parents=True, exist_ok=True)

os.environ["WANDB_MODE"] = "offline"
os.environ["WANDB_PROJECT"] = "vehicle-detection"
os.environ["WANDB_DIR"] = str(WANDB_DIR)

# ------------------------------------------
# 2. Import YOLO
# ------------------------------------------

from ultralytics import YOLO

print("=" * 60)
print("YOLOv8n - MAIN TRAINING")
print("=" * 60)

print("W&B mode: OFFLINE")
print("Device: CPU")
print("Dataset: dataset/data.yaml")

# ------------------------------------------
# 3. Load pretrained model
# ------------------------------------------

model = YOLO("yolov8n.pt")

# ------------------------------------------
# 4. Train
# ------------------------------------------

results = model.train(
    data=str(PROJECT_ROOT / "dataset" / "data.yaml"),

    epochs=30,
    patience=8,

    imgsz=320,
    batch=2,

    workers=0,
    device="cpu",
    cache=False,

    optimizer="auto",
    seed=42,
    deterministic=True,

    plots=True,
    save=True,
    save_period=5,

    project=str(PROJECT_ROOT / "runs" / "vehicle_detection"),
    name="yolov8n_main",
    exist_ok=False,

    verbose=True
)

# ------------------------------------------
# 5. Display results
# ------------------------------------------

print("\n" + "=" * 60)
print("YOLOv8n TRAINING COMPLETED")
print("=" * 60)

print("Results directory:")
print(results.save_dir)

print("\nBest model:")
print(Path(results.save_dir) / "weights" / "best.pt")

print("\nLast model:")
print(Path(results.save_dir) / "weights" / "last.pt")

print("\nW&B offline logs:")
print(WANDB_DIR)
