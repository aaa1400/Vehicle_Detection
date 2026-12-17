
import json
import shutil
from pathlib import Path

# --------------------------------------------------
# Paths
# --------------------------------------------------

PLAN_FILE = Path("outputs/split_plan.json")

SOURCES = {
    "Original": {
        "images": Path("dataset/images_all"),
        "labels": Path("dataset/labels_all"),
    },
    "COCO": {
        "images": Path("dataset/external_coco/images_train"),
        "labels": Path("dataset/external_coco/labels_train"),
    },
}

OUTPUT_DIR = Path("dataset")

SPLITS = ["train", "val", "test"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".bmp", ".png"}


# --------------------------------------------------
# Load split plan
# --------------------------------------------------

with open(PLAN_FILE, encoding="utf-8") as f:
    plan = json.load(f)


# --------------------------------------------------
# Safety checks
# --------------------------------------------------

for split in SPLITS:

    image_dir = OUTPUT_DIR / "images" / split
    label_dir = OUTPUT_DIR / "labels" / split

    if image_dir.exists() and any(image_dir.iterdir()):
        raise RuntimeError(
            f"Destination is not empty: {image_dir}"
        )

    if label_dir.exists() and any(label_dir.iterdir()):
        raise RuntimeError(
            f"Destination is not empty: {label_dir}"
        )


# --------------------------------------------------
# Create directories
# --------------------------------------------------

for split in SPLITS:

    (OUTPUT_DIR / "images" / split).mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT_DIR / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )


# --------------------------------------------------
# Copy images and labels
# --------------------------------------------------

total_copied = 0

for split in SPLITS:

    records = plan["splits"][split]

    print(f"\n{split.upper()}")
    print("-" * 45)

    for record in records:

        source_name = record["source"]
        filename = record["image"]
        label_filename = record["label"]

        source = SOURCES[source_name]

        image_source = source["images"] / filename
        label_source = source["labels"] / label_filename

        if not image_source.is_file():
            raise FileNotFoundError(image_source)

        if not label_source.is_file():
            raise FileNotFoundError(label_source)

        image_destination = (
            OUTPUT_DIR / "images" / split / filename
        )

        label_destination = (
            OUTPUT_DIR / "labels" / split / label_filename
        )

        if image_destination.exists() or label_destination.exists():
            raise FileExistsError(
                f"Destination already exists: {filename}"
            )

        shutil.copy2(image_source, image_destination)
        shutil.copy2(label_source, label_destination)

        total_copied += 1

    print(f"Images copied: {len(records)}")


# --------------------------------------------------
# Create YOLOv8 data.yaml
# --------------------------------------------------

yaml_content = """path: .
train: images/train
val: images/val
test: images/test

names:
  0: Car
  1: Bicycle
  2: Bus
  3: Truck
  4: Motorcycle
"""

yaml_path = OUTPUT_DIR / "data.yaml"
yaml_path.write_text(yaml_content, encoding="utf-8")


# --------------------------------------------------
# Final verification
# --------------------------------------------------

print("\nFINAL DATASET VERIFICATION")
print("=" * 50)

for split in SPLITS:

    image_dir = OUTPUT_DIR / "images" / split
    label_dir = OUTPUT_DIR / "labels" / split

    images = [
        p for p in image_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    labels = list(label_dir.glob("*.txt"))

    image_names = {
        p.stem.lower() for p in images
    }

    label_names = {
        p.stem.lower() for p in labels
    }

    missing_labels = image_names - label_names
    orphan_labels = label_names - image_names

    print(f"\n{split.upper()}")
    print(f"Images: {len(images)}")
    print(f"Labels: {len(labels)}")
    print(f"Missing labels: {len(missing_labels)}")
    print(f"Orphan labels: {len(orphan_labels)}")

    if missing_labels or orphan_labels:
        raise RuntimeError(
            f"Verification failed for {split}"
        )

print("\nTotal copied:", total_copied)
print("YAML created:", yaml_path)
print("\nYOLO DATASET BUILD COMPLETED SUCCESSFULLY.")