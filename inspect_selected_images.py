import json

path = "dataset/external_coco/selected_images.json"

with open(path, encoding="utf-8") as f:
    data = json.load(f)

print("Selected images:", len(data["images"]))
print("\nFirst 5 selected images:\n")

for image in data["images"][:5]:
    print("File:", image["file_name"])
    print("URL:", image["coco_url"])
    print("License ID:", image["license"])
    print("-" * 60)

print("\nLicense information:")

with open(
    "dataset/external_coco/annotations/instances_val2017.json",
    encoding="utf-8"
) as f:
    annotations = json.load(f)

for license_info in annotations["licenses"]:
    print(license_info)
