
import os
import csv
from pathlib import Path

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_FILE = (
    PROJECT_ROOT
    / "runs"
    / "vehicle_detection"
    / "yolov8n_main"
    / "results.csv"
)

WANDB_DIR = PROJECT_ROOT / "wandb"
WANDB_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. W&B offline configuration
# --------------------------------------------------

os.environ["WANDB_MODE"] = "offline"
os.environ["WANDB_PROJECT"] = "vehicle-detection"
os.environ["WANDB_DIR"] = str(WANDB_DIR)

import wandb

# --------------------------------------------------
# 3. Read previous training results
# --------------------------------------------------

if not RESULTS_FILE.exists():
    raise FileNotFoundError(RESULTS_FILE)

with open(RESULTS_FILE, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    history = list(reader)

if not history:
    raise ValueError("No training results found.")

# --------------------------------------------------
# 4. Create historical W&B run
# --------------------------------------------------

run = wandb.init(
    project="vehicle-detection",
    name="yolov8n_main_historical",
    job_type="historical-training-log",
    dir=str(WANDB_DIR),
    config={
        "model": "YOLOv8n",
        "epochs_completed": len(history),
        "requested_epochs": 30,
        "early_stopping_patience": 8,
        "image_size": 320,
        "batch_size": 2,
        "device": "CPU",
        "train_images": 85,
        "validation_images": 18,
        "test_images": 18,
        "dataset_classes": [
            "Car",
            "Bicycle",
            "Bus",
            "Truck",
            "Motorcycle"
        ],
        "record_type": "Historical results imported from results.csv",
    },
)

# --------------------------------------------------
# 5. Log epoch metrics
# --------------------------------------------------

for epoch_data in history:
    epoch = int(epoch_data["epoch"])

    metrics = {"epoch": epoch}

    for key, value in epoch_data.items():
        if key == "epoch":
            continue

        try:
            metrics[key.strip()] = float(value)
        except (ValueError, TypeError):
            continue

    run.log(metrics, step=epoch)

# --------------------------------------------------
# 6. Finish run
# --------------------------------------------------

run.summary["epochs_logged"] = len(history)
run.summary["best_epoch_by_mAP50"] = max(
    history,
    key=lambda row: float(row["metrics/mAP50(B)"])
)["epoch"]

run.finish()

print("\nHistorical W&B logging completed.")
print("Epochs logged:", len(history))
print("W&B directory:", WANDB_DIR)