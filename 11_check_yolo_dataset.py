
from pathlib import Path
import yaml

DATA_YAML = Path("dataset/data.yaml")

print("=" * 55)
print("YOLO DATASET CONFIGURATION CHECK")
print("=" * 55)

if not DATA_YAML.exists():
    raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")

with open(DATA_YAML, "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

print("\nClasses:")
for class_id, class_name in config["names"].items():
    print(f"{class_id}: {class_name}")

print("\nImage counts:")
for split in ["train", "val", "test"]:
    image_dir = DATA_YAML.parent / config[split]
    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ]
    print(f"{split.upper():5}: {len(images)}")

print("\nDataset check completed.")
# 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