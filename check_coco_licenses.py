
import json
from collections import Counter, defaultdict

path = "dataset/external_coco/selected_images.json"

with open(path, encoding="utf-8") as f:
    data = json.load(f)

license_names = {
    1: "CC BY-NC-SA",
    2: "CC BY-NC",
    3: "CC BY-NC-ND",
    4: "CC BY",
    5: "CC BY-SA",
    6: "CC BY-ND",
    7: "No known copyright restrictions",
    8: "US Government Work",
}

class_names = {
    2: "Bicycle",
    3: "Car",
    4: "Motorcycle",
    6: "Bus",
    8: "Truck",
}

license_images = Counter()
license_objects = defaultdict(Counter)

for image in data["images"]:
    license_id = image["license"]
    license_images[license_id] += 1

    for ann in image["annotations"]:
        category_id = ann["category_id"]
        class_name = class_names.get(category_id)

        if class_name:
            license_objects[license_id][class_name] += 1

print("LICENSE SUMMARY")
print("=" * 65)

for license_id in sorted(license_images):
    print(
        f"\nLicense ID: {license_id} "
        f"| {license_names.get(license_id, 'Unknown')}"
    )
    print("Images:", license_images[license_id])
    print("Objects:", dict(license_objects[license_id]))

print("\nTOTAL SELECTED IMAGES:", sum(license_images.values()))
