
import json
from collections import Counter
from pathlib import Path

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

BASE_DIR = Path("dataset/external_coco")

MANIFEST = BASE_DIR / "selected_train_images.json"
IMAGE_DIR = BASE_DIR / "images_train"
LABEL_DIR = BASE_DIR / "labels_train"

LABEL_DIR.mkdir(parents=True, exist_ok=True)

# COCO category ID -> Project class ID
CATEGORY_MAP = {
    2: 1,  # Bicycle
    3: 0,  # Car
    4: 4,  # Motorcycle
    6: 2,  # Bus
    8: 3,  # Truck
}

CLASS_NAMES = {
    0: "Car",
    1: "Bicycle",
    2: "Bus",
    3: "Truck",
    4: "Motorcycle",
}

# --------------------------------------------------
# 2. Load manifest
# --------------------------------------------------

with open(MANIFEST, encoding="utf-8") as f:
    data = json.load(f)

images = data["images"]

print("Images in manifest:", len(images))

# --------------------------------------------------
# 3. Conversion
# --------------------------------------------------

total_objects = Counter()
crowd_objects_skipped = 0
invalid_objects_skipped = 0
missing_images = []

for index, image_info in enumerate(images, start=1):

    filename = image_info["file_name"]
    image_path = IMAGE_DIR / filename

    label_path = LABEL_DIR / (
        Path(filename).stem + ".txt"
    )

    if not image_path.exists():
        missing_images.append(filename)
        continue

    image_width = image_info["width"]
    image_height = image_info["height"]

    yolo_lines = []

    for ann in image_info["annotations"]:

        category_id = ann["category_id"]

        if category_id not in CATEGORY_MAP:
            continue

        # YOLO has no standard crowd-ignore flag.
        if ann.get("iscrowd", 0) == 1:
            crowd_objects_skipped += 1
            continue

        x, y, width, height = ann["bbox"]

        if width <= 0 or height <= 0:
            invalid_objects_skipped += 1
            continue

        # Clip bounding box to image boundaries
        x1 = max(0.0, min(float(x), image_width))
        y1 = max(0.0, min(float(y), image_height))

        x2 = max(
            0.0,
            min(float(x + width), image_width)
        )

        y2 = max(
            0.0,
            min(float(y + height), image_height)
        )

        clipped_width = x2 - x1
        clipped_height = y2 - y1

        if clipped_width <= 0 or clipped_height <= 0:
            invalid_objects_skipped += 1
            continue

        # YOLO normalized center coordinates
        center_x = (x1 + x2) / 2.0 / image_width
        center_y = (y1 + y2) / 2.0 / image_height

        normalized_width = clipped_width / image_width
        normalized_height = clipped_height / image_height

        class_id = CATEGORY_MAP[category_id]

        line = (
            f"{class_id} "
            f"{center_x:.6f} "
            f"{center_y:.6f} "
            f"{normalized_width:.6f} "
            f"{normalized_height:.6f}"
        )

        yolo_lines.append(line)
        total_objects[CLASS_NAMES[class_id]] += 1

    # Save one label file per image
    label_path.write_text(
        "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
        encoding="utf-8"
    )

    print(
        f"[{index}/{len(images)}] "
        f"{filename}: {len(yolo_lines)} objects"
    )

# --------------------------------------------------
# 4. Summary
# --------------------------------------------------

print("\nCONVERSION SUMMARY")
print("=" * 50)

print("Images in manifest:", len(images))
print("Label files created:", len(list(LABEL_DIR.glob("*.txt"))))
print("Missing images:", len(missing_images))
print("Crowd annotations skipped:", crowd_objects_skipped)
print("Invalid annotations skipped:", invalid_objects_skipped)

print("\nConverted objects:")

for class_id, class_name in CLASS_NAMES.items():
    print(
        f"{class_name:12}: "
        f"{total_objects[class_name]}"
    )

if missing_images:
    print("\nMissing image files:")
    for filename in missing_images:
        print(filename)

print("\nYOLO conversion completed.")
