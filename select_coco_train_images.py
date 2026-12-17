
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ANNOTATION_FILE = Path(
    "dataset/external_coco/annotations/instances_train2017.json"
)

OUTPUT_FILE = Path(
    "dataset/external_coco/selected_train_images.json"
)

SEED = 42

# Only CC BY images
ALLOWED_LICENSE = 4

COCO_TO_CLASS = {
    2: "Bicycle",
    3: "Car",
    4: "Motorcycle",
    6: "Bus",
    8: "Truck",
}

CURRENT_COUNTS = {
    "Car": 107,
    "Bicycle": 0,
    "Bus": 0,
    "Truck": 4,
    "Motorcycle": 4,
}

TARGET_COUNTS = {
    "Car": 150,
    "Bicycle": 100,
    "Bus": 100,
    "Truck": 100,
    "Motorcycle": 100,
}

print("Loading COCO training annotations...")

with open(ANNOTATION_FILE, encoding="utf-8") as f:
    data = json.load(f)

images = {
    image["id"]: image
    for image in data["images"]
}

image_annotations = defaultdict(list)
image_counts = defaultdict(Counter)

# Collect annotations from CC BY images only
for ann in data["annotations"]:
    category_id = ann["category_id"]

    if category_id not in COCO_TO_CLASS:
        continue

    image_id = ann["image_id"]
    image_info = images[image_id]

    if image_info["license"] != ALLOWED_LICENSE:
        continue

    class_name = COCO_TO_CLASS[category_id]

    image_annotations[image_id].append(ann)
    image_counts[image_id][class_name] += 1

print("Eligible images:", len(image_counts))

deficits = {
    name: max(0, TARGET_COUNTS[name] - CURRENT_COUNTS[name])
    for name in TARGET_COUNTS
}

print("\nAdditional objects needed:")
for name, count in deficits.items():
    print(f"{name:12}: {count}")

# Greedy selection
random.seed(SEED)

remaining_ids = list(image_counts)
random.shuffle(remaining_ids)

selected_ids = []
selected_counts = Counter()

while remaining_ids:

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
            remaining = max(
                0,
                needed - selected_counts[name]
            )

            if remaining:
                contribution = min(
                    image_counts[image_id][name],
                    remaining
                )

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

# Build manifest
selected_images = []

for image_id in selected_ids:
    info = images[image_id]

    selected_images.append({
        "id": image_id,
        "file_name": info["file_name"],
        "width": info["width"],
        "height": info["height"],
        "license": info["license"],
        "coco_url": info.get("coco_url"),
        "flickr_url": info.get("flickr_url"),
        "annotations": image_annotations[image_id],
    })

result = {
    "source": "COCO 2017 Train",
    "license": "CC BY 2.0",
    "license_url": "https://creativecommons.org/licenses/by/2.0/",
    "seed": SEED,
    "selected_image_count": len(selected_images),
    "current_counts": CURRENT_COUNTS,
    "target_counts": TARGET_COUNTS,
    "selected_object_counts": dict(selected_counts),
    "images": selected_images,
}

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print("\nSelection completed.")
print("Selected images:", len(selected_images))
print("Manifest:", OUTPUT_FILE)

print("\nFinal object counts:")

for name in TARGET_COUNTS:
    selected = selected_counts[name]
    final_count = CURRENT_COUNTS[name] + selected

    print(
        f"{name:12} | "
        f"COCO: {selected:4} | "
        f"Final: {final_count:4} | "
        f"Target: {TARGET_COUNTS[name]:4}"
    )
