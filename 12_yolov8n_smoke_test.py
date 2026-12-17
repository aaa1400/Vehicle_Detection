
from ultralytics import YOLO

print("=" * 55)
print("YOLOv8n - ONE EPOCH SMOKE TEST")
print("=" * 55)

# Load pretrained YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# Run one training epoch to verify the pipeline
results = model.train(
    data="dataset/data.yaml",
    epochs=1,
    imgsz=320,
    batch=2,
    workers=0,
    device="cpu",
    cache=False,
    plots=False,
    project="runs/vehicle_detection",
    name="yolov8n_smoke_test"
)

print("\nSmoke test completed successfully.")
print("Training results:", results.save_dir)
