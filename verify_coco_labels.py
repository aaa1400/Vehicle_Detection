from pathlib import Path

LABEL_DIR = Path("dataset/external_coco/labels_train")

label_files = list(LABEL_DIR.glob("*.txt"))

total_boxes = 0
empty_files = []
invalid_lines = []

for label_file in label_files:
    lines = label_file.read_text(encoding="utf-8").splitlines()

    if not lines:
        empty_files.append(label_file.name)
        continue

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

        if class_id not in range(5):
            invalid_lines.append(
                (label_file.name, line_number, "Invalid class ID")
            )
            continue

        if any(x < 0 or x > 1 for x in coordinates):
            invalid_lines.append(
                (label_file.name, line_number, "Coordinate out of range")
            )
            continue

        total_boxes += 1

print("YOLO LABEL VERIFICATION")
print("-----------------------")
print(f"Label files: {len(label_files)}")
print(f"Valid bounding boxes: {total_boxes}")
print(f"Empty label files: {len(empty_files)}")
print(f"Invalid annotations: {len(invalid_lines)}")

if empty_files:
    print("\nEmpty files:", empty_files)

if invalid_lines:
    print("\nInvalid annotations:")
    for item in invalid_lines[:10]:
        print(item)