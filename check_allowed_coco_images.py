
import json
from collections import Counter, defaultdict

path = "dataset/external_coco/annotations/instances_val2017.json"

with open(path, encoding="utf-8") as f:
    data = json.load(f)

allowed_licenses = {4, 5}

category_names = {
    2: "Bicycle",
    3: "Car",
    4: "Motorcycle",
    6: "Bus",
    8: "Truck",
}

image_info = {
    image["id"]: image
    for image in data["images"]
}

license_images = Counter()
license_objects = defaultdict(Counter)

for ann in data["annotations"]:
    category_id = ann["category_id"]

    if category_id not in category_names:
        continue

    image_id = ann["image_id"]
    image = image_info[image_id]
    license_id = image["license"]

    if license_id not in allowed_licenses:
        continue

    license_images[license_id] += 0
    license_objects[license_id][category_names[category_id]] += 1

    # Count each image only once per license
    license_images[license_id] += 0

# Count unique images for each allowed license
unique_images = defaultdict(set)

for ann in data["annotations"]:
    category_id = ann["category_id"]

    if category_id not in category_names:
        continue

    image_id = ann["image_id"]
    license_id = image_info[image_id]["license"]

    if license_id in allowed_licenses:
        unique_images[license_id].add(image_id)

print("ALLOWED COCO LICENSES")
print("=" * 60)

for license_id in sorted(allowed_licenses):
    print(f"\nLicense ID: {license_id}")
    print("Unique images:", len(unique_images[license_id]))
    print("Objects:", dict(license_objects[license_id]))

    for class_name in category_names.values():
        print(
            f"{class_name:12}: "
            f"{license_objects[license_id][class_name]}"
        )
