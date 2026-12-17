
from pathlib import Path
from collections import defaultdict
from PIL import Image
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(exist_ok=True)

SPLITS = {
    "train": 85,
    "val": 18,
    "test": 18,
}

CLASSES = {
    0: "Car",
    1: "Bicycle",
    2: "Bus",
    3: "Truck",
    4: "Motorcycle",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

report = {
    "project": "Vehicle Detection",
    "splits": {},
    "class_totals": {},
    "duplicate_images_across_splits": [],
    "warnings": [],
    "errors": [],
}

class_totals = {
    name: {"objects": 0, "images": 0}
    for name in CLASSES.values()
}

hash_locations = defaultdict(list)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_yolo_label(path):
    objects = []
    errors = []

    if not path.exists():
        return objects, ["Missing label file"]

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            parts = line.strip().split()

            if len(parts) != 5:
                errors.append(
                    f"Line {line_number}: expected 5 values"
                )
                continue

            try:
                class_id = int(parts[0])
                xc, yc, width, height = map(float, parts[1:])

            except ValueError:
                errors.append(
                    f"Line {line_number}: non-numeric value"
                )
                continue

            values = [xc, yc, width, height]

            if class_id not in CLASSES:
                errors.append(
                    f"Line {line_number}: invalid class ID {class_id}"
                )
                continue

            if not all(math.isfinite(v) for v in values):
                errors.append(
                    f"Line {line_number}: non-finite coordinate"
                )
                continue

            if not (
                0 <= xc <= 1
                and 0 <= yc <= 1
                and 0 < width <= 1
                and 0 < height <= 1
            ):
                errors.append(
                    f"Line {line_number}: coordinate outside YOLO range"
                )
                continue

            objects.append(
                (class_id, xc, yc, width, height)
            )

    return objects, errors


def box_iou(a, b):

    ax1 = a[1] - a[3] / 2
    ay1 = a[2] - a[4] / 2
    ax2 = a[1] + a[3] / 2
    ay2 = a[2] + a[4] / 2

    bx1 = b[1] - b[3] / 2
    by1 = b[2] - b[4] / 2
    bx2 = b[1] + b[3] / 2
    by2 = b[2] + b[4] / 2

    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))

    intersection = iw * ih

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


print("=" * 65)
print("FINAL VEHICLE DATASET AUDIT")
print("=" * 65)

for split, expected_count in SPLITS.items():

    print(f"\nChecking {split.upper()}")
    print("-" * 50)

    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split

    if not image_dir.exists() or not label_dir.exists():

        report["errors"].append(
            f"{split}: image or label directory missing"
        )
        continue

    images = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    labels = sorted(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = sorted(image_stems - label_stems)
    orphan_labels = sorted(label_stems - image_stems)

    stats = {
        "images": len(images),
        "expected_images": expected_count,
        "label_files": len(labels),
        "missing_labels": missing_labels,
        "orphan_labels": orphan_labels,
        "empty_labels": [],
        "invalid_label_files": [],
        "objects": 0,
        "classes": {
            name: {"objects": 0, "images": 0}
            for name in CLASSES.values()
        },
        "high_overlap_pairs": [],
        "unreadable_images": [],
    }

    for image_path in images:

        try:
            with Image.open(image_path) as image:
                image.verify()

        except Exception as error:
            stats["unreadable_images"].append(image_path.name)
            report["errors"].append(
                f"{split}/{image_path.name}: unreadable image"
            )
            continue

        image_hash = sha256_file(image_path)

        hash_locations[image_hash].append({
            "split": split,
            "filename": image_path.name,
        })

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        objects, errors = read_yolo_label(label_path)

        if errors:
            stats["invalid_label_files"].append({
                "filename": label_path.name,
                "errors": errors,
            })

        if not objects:
            stats["empty_labels"].append(label_path.name)

        stats["objects"] += len(objects)

        present_classes = set()

        for obj in objects:

            class_id = obj[0]
            class_name = CLASSES[class_id]

            stats["classes"][class_name]["objects"] += 1
            class_totals[class_name]["objects"] += 1

            present_classes.add(class_name)

            # Flag extremely small boxes for review.
            if obj[3] * obj[4] < 0.0001:
                report["warnings"].append(
                    f"Very small box: {split}/{image_path.name}"
                )

        for class_name in present_classes:
            stats["classes"][class_name]["images"] += 1
            class_totals[class_name]["images"] += 1

        # High overlap is a review flag, not an automatic error.
        for i in range(len(objects)):
            for j in range(i + 1, len(objects)):

                overlap = box_iou(objects[i], objects[j])

                if overlap >= 0.80:

                    stats["high_overlap_pairs"].append({
                        "filename": image_path.name,
                        "class_a": CLASSES[objects[i][0]],
                        "class_b": CLASSES[objects[j][0]],
                        "iou": round(overlap, 4),
                    })

    if len(images) != expected_count:
        report["errors"].append(
            f"{split}: expected {expected_count} images, "
            f"found {len(images)}"
        )

    if missing_labels:
        report["errors"].append(
            f"{split}: images without labels: {len(missing_labels)}"
        )

    if orphan_labels:
        report["errors"].append(
            f"{split}: orphan labels: {len(orphan_labels)}"
        )

    if stats["invalid_label_files"]:
        report["errors"].append(
            f"{split}: invalid label files: "
            f"{len(stats['invalid_label_files'])}"
        )

    report["splits"][split] = stats

    print(f"Images:             {len(images)}")
    print(f"Expected images:    {expected_count}")
    print(f"Label files:        {len(labels)}")
    print(f"Missing labels:     {len(missing_labels)}")
    print(f"Orphan labels:      {len(orphan_labels)}")
    print(f"Empty labels:       {len(stats['empty_labels'])}")
    print(f"Invalid label files:{len(stats['invalid_label_files'])}")
    print(f"Total objects:      {stats['objects']}")
    print(f"High overlap pairs: {len(stats['high_overlap_pairs'])}")

# --------------------------------------------------
# Cross-split exact duplicate detection
# --------------------------------------------------

for image_hash, locations in hash_locations.items():

    splits_found = {item["split"] for item in locations}

    if len(splits_found) > 1:

        report["duplicate_images_across_splits"].append(
            locations
        )

        report["errors"].append(
            "Exact duplicate image found across splits"
        )

# --------------------------------------------------
# Final class totals
# --------------------------------------------------

report["class_totals"] = class_totals

print("\n" + "=" * 65)
print("FINAL CLASS DISTRIBUTION")
print("=" * 65)

for class_name, values in class_totals.items():

    print(
        f"{class_name:12} "
        f"Objects: {values['objects']:4} | "
        f"Images: {values['images']:3}"
    )

# --------------------------------------------------
# Save report
# --------------------------------------------------

output_path = OUTPUT / "final_dataset_audit.json"

with open(output_path, "w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 65)
print("AUDIT SUMMARY")
print("=" * 65)

print(f"Errors:   {len(report['errors'])}")
print(f"Warnings: {len(report['warnings'])}")

print(
    "Cross-split duplicate groups:",
    len(report["duplicate_images_across_splits"])
)

if report["errors"]:
    print("\nDataset needs correction before final approval.")
    for error in report["errors"]:
        print("ERROR:", error)

else:
    print("\nStructural dataset checks passed.")

print(f"\nFull report saved to: {output_path}")
print("\nAudit completed.")
