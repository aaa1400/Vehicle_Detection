
import json
from collections import Counter, defaultdict

path = "dataset/external_coco/annotations/instances_train2017.json"

allowed_licenses = {4, 5}

category_names = {
    2: "Bicycle",
    3: "Car",
    4: "Motorcycle",
    6: "Bus",
    8: "Truck",
}

print("Loading COCO training annotations...")
print("This file is large; loading may take some time.")

with open(path, encoding="utf-8") as f:
    data = json.load(f)

image_info = {
    image["id"]: image
    for image in data["images"]
}

unique_images = defaultdict(set)
object_counts = Counter()

for ann in data["annotations"]:
    category_id = ann["category_id"]

    if category_id not in category_names:
        continue

    image_id = ann["image_id"]
    license_id = image_info[image_id]["license"]

    if license_id not in allowed_licenses:
        continue

    class_name = category_names[category_id]

    unique_images[license_id].add(image_id)
    object_counts[(license_id, class_name)] += 1

print("\nCOCO TRAINING LICENSE SUMMARY")
print("=" * 60)

for license_id in sorted(allowed_licenses):
    print(f"\nLicense ID: {license_id}")
    print("Unique images:", len(unique_images[license_id]))

    for class_name in category_names.values():
        print(
            f"{class_name:12}: "
            f"{object_counts[(license_id, class_name)]}"
        )

print("\nAnalysis completed.")
