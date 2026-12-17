
import json
import random
from collections import defaultdict, Counter
from pathlib import Path

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ANNOTATION_FILE = Path(
    "dataset/external_coco/annotations/instances_val2017.json"
)

OUTPUT_DIR = Path("dataset/external_coco")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "selected_images.json"

SEED = 42

# COCO category ID -> project class name
TARGET_CLASSES = {
    2: "Bicycle",
    3: "Car",
    4: "Motorcycle",
    6: "Bus",
    8: "Truck",
}

# Current number of objects in our own dataset
CURRENT_COUNTS = {
    "Car": 107,
    "Bicycle": 0,
    "Bus": 0,
    "Truck": 4,
    "Motorcycle": 4,
}

# Desired total number of objects per class
TARGET_COUNTS = {
    "Car": 150,
    "Bicycle": 100,
    "Bus": 100,
    "Truck": 100,
    "Motorcycle": 100,
}

# --------------------------------------------------
# 2. Load COCO annotations
# --------------------------------------------------

print("Loading COCO annotations...")

with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

images = {
    image["id"]: image
    for image in data["images"]
}

# Count target objects in each image
image_annotations = defaultdict(list)
image_counts = defaultdict(Counter)

for ann in data["annotations"]:
    category_id = ann["category_id"]

    if category_id not in TARGET_CLASSES:
        continue

    image_id = ann["image_id"]
    class_name = TARGET_CLASSES[category_id]

    image_annotations[image_id].append(ann)
    image_counts[image_id][class_name] += 1

print(f"Available images: {len(images)}")
print(f"Images containing target classes: {len(image_counts)}")

# --------------------------------------------------
# 3. Calculate remaining object requirements
# --------------------------------------------------

deficits = {
    name: max(0, TARGET_COUNTS[name] - CURRENT_COUNTS[name])
    for name in TARGET_CLASSES.values()
}

print("\nAdditional objects needed:")

for name, count in deficits.items():
    print(f"{name:12}: {count}")

# --------------------------------------------------
# 4. Greedy image selection
# --------------------------------------------------

random.seed(SEED)

remaining_ids = list(image_counts.keys())
random.shuffle(remaining_ids)

selected_ids = []
selected_counts = Counter()

while remaining_ids:
    # Stop when all targets have been reached
    if all(
        selected_counts[name] >= deficits[name]
        for name in deficits
    ):
        break

    best_id = None
    best_score = -1

    for image_id in remaining_ids:
        score = 0

        for name, needed in deficits.items():
            remaining = max(0, needed - selected_counts[name])

            if remaining > 0:
                contribution = min(
                    image_counts[image_id][name],
                    remaining
                )

                # Give greater priority to classes with larger deficits
                score += contribution / max(needed, 1)

        if score > best_score:
            best_score = score
            best_id = image_id

    if best_id is None or best_score <= 0:
        break

    selected_ids.append(best_id)

    for name in deficits:
        selected_counts[name] += image_counts[best_id][name]

    remaining_ids.remove(best_id)

# --------------------------------------------------
# 5. Build output manifest
# --------------------------------------------------

selected_images = []

for image_id in selected_ids:
    image_info = images[image_id]

    selected_images.append({
        "id": image_id,
        "file_name": image_info["file_name"],
        "width": image_info["width"],
        "height": image_info["height"],
        "coco_url": image_info.get("coco_url"),
        "license": image_info.get("license"),
        "annotations": image_annotations[image_id],
    })

result = {
    "source": "COCO 2017 Validation",
    "seed": SEED,
    "selected_image_count": len(selected_images),
    "target_counts": TARGET_COUNTS,
    "current_counts": CURRENT_COUNTS,
    "selected_object_counts": dict(selected_counts),
    "images": selected_images,
}

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

# --------------------------------------------------
# 6. Print summary
# --------------------------------------------------

print("\nSelection completed.")
print(f"Selected images: {len(selected_images)}")
print(f"Manifest saved to: {OUTPUT_FILE}")

print("\nSelected object counts:")

for name in TARGET_CLASSES.values():
    total = selected_counts[name]
    required = deficits[name]
    final_total = CURRENT_COUNTS[name] + total

    print(
        f"{name:12} | "
        f"COCO selected: {total:4} | "
        f"Final total: {final_total:4} | "
        f"Target: {TARGET_COUNTS[name]:4}"
    )

print("\nImages selected for multiple classes are counted only once.")