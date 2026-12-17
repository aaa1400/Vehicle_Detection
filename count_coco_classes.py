import json
from collections import defaultdict

path = "dataset/external_coco/annotations/instances_val2017.json"

with open(path, encoding="utf-8") as f:
    data = json.load(f)

targets = {
    2: "Bicycle",
    3: "Car",
    4: "Motorcycle",
    6: "Bus",
    8: "Truck"
}

counts = defaultdict(int)
image_ids = defaultdict(set)

for ann in data["annotations"]:
    category_id = ann["category_id"]

    if category_id in targets:
        counts[category_id] += 1
        image_ids[category_id].add(ann["image_id"])

print(f"Total images: {len(data['images'])}")
print(f"Total annotations: {len(data['annotations'])}")
print("\nTarget class statistics:")

for category_id, name in targets.items():
    print(
        f"{name:12} | "
        f"Objects: {counts[category_id]:5} | "
        f"Images: {len(image_ids[category_id]):5}"
    )
