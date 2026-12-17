
from pathlib import Path
from collections import Counter

LABEL_DIR = Path("dataset/labels_all")

CLASS_NAMES = {
    0: "Car",
    1: "Bicycle",
    2: "Bus",
    3: "Truck",
    4: "Motorcycle",
}

object_counts = Counter()
image_counts = Counter()

total_boxes = 0
empty_files = []
invalid_lines = []

label_files = [
    p for p in LABEL_DIR.glob("*.txt")
    if p.name.lower() != "classes.txt"
]


for label_file in label_files:

    lines = label_file.read_text(encoding="utf-8").splitlines()

    if not lines:
        empty_files.append(label_file.name)
        continue

    classes_in_image = set()

    for line_number, line in enumerate(lines, start=1):

        parts = line.split()

        if len(parts) != 5:
            invalid_lines.append(
                (label_file.name, line_number, "Invalid format")
            )
            continue

        try:
            class_id = int(parts[0])
            coordinates = [float(x) for x in parts[1:]]
        except ValueError:
            invalid_lines.append(
                (label_file.name, line_number, "Non-numeric value")
            )
            continue

        if class_id not in CLASS_NAMES:
            invalid_lines.append(
                (label_file.name, line_number, "Invalid class ID")
            )
            continue

        if any(x < 0 or x > 1 for x in coordinates):
            invalid_lines.append(
                (label_file.name, line_number, "Invalid coordinates")
            )
            continue

        object_counts[class_id] += 1
        classes_in_image.add(class_id)
        total_boxes += 1

    for class_id in classes_in_image:
        image_counts[class_id] += 1

print("\nORIGINAL DATASET CLASS DISTRIBUTION")
print("-----------------------------------")

for class_id, class_name in CLASS_NAMES.items():
    print(
        f"{class_name:12}: "
        f"{object_counts[class_id]:4} objects | "
        f"{image_counts[class_id]:3} images"
    )

print("\nSUMMARY")
print("-----------------------------------")
print(f"Label files: {len(label_files)}")
print(f"Total objects: {total_boxes}")
print(f"Empty label files: {len(empty_files)}")
print(f"Invalid annotations: {len(invalid_lines)}")

if empty_files:
    print("\nEmpty files:")
    for name in empty_files:
        print(name)

if invalid_lines:
    print("\nInvalid annotations:")
    for item in invalid_lines[:20]:
        print(item)
