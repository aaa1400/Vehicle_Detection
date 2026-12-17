
import csv
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_YAML = PROJECT_ROOT / "dataset" / "data.yaml"

MODEL_PATHS = {
    "YOLOv8n": PROJECT_ROOT / "runs/vehicle_detection/yolov8n_main/weights/best.pt",
    "YOLOv8s": PROJECT_ROOT / "runs/vehicle_detection/yolov8s_main/weights/best.pt",
    "YOLOv8m": PROJECT_ROOT / "runs/vehicle_detection/yolov8m_main/weights/best.pt",
    "YOLOv8l": PROJECT_ROOT / "runs/vehicle_detection/yolov8l_main/weights/best.pt",
}

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "test_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

overall_rows = []
class_rows = []

print("=" * 65)
print("FINAL TEST EVALUATION - ALL YOLOv8 MODELS")
print("=" * 65)

for model_name, weights_path in MODEL_PATHS.items():

    print("\n" + "=" * 55)
    print(f"Evaluating: {model_name}")
    print("=" * 55)

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {weights_path}"
        )

    model = YOLO(str(weights_path))

    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=320,
        batch=2,
        workers=0,
        device="cpu",
        plots=True,
        project=str(OUTPUT_DIR),
        name=model_name,
        exist_ok=True,
        verbose=True
    )

    box = metrics.box

    overall_rows.append({
        "Model": model_name,
        "Precision": float(box.mp),
        "Recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
    })

    names = model.names

    for class_id, class_name in names.items():

        class_rows.append({
            "Model": model_name,
            "Class": class_name,
            "mAP50": float(box.ap50[class_id]),
            "mAP50_95": float(box.maps[class_id]),
        })

    print(f"\n{model_name} test evaluation completed.")

# Save overall comparison
overall_file = OUTPUT_DIR / "overall_test_results.csv"

with open(overall_file, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "Model",
            "Precision",
            "Recall",
            "mAP50",
            "mAP50_95"
        ]
    )
    writer.writeheader()
    writer.writerows(overall_rows)

# Save per-class comparison
class_file = OUTPUT_DIR / "per_class_test_results.csv"

with open(class_file, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "Model",
            "Class",
            "mAP50",
            "mAP50_95"
        ]
    )
    writer.writeheader()
    writer.writerows(class_rows)

print("\n" + "=" * 65)
print("FINAL TEST COMPARISON")
print("=" * 65)

for row in overall_rows:
    print(
        f"{row['Model']:10} | "
        f"P: {row['Precision']:.3f} | "
        f"R: {row['Recall']:.3f} | "
        f"mAP50: {row['mAP50']:.3f} | "
        f"mAP50-95: {row['mAP50_95']:.3f}"
    )

print("\nSaved files:")
print(overall_file)
print(class_file)

print("\nAll test evaluations completed successfully.")
