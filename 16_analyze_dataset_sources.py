
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"

CLASS_NAMES = {
    0: "Car",
    1: "Bicycle",
    2: "Bus",
    3: "Truck",
    4: "Motorcycle",
}

SPLITS = ["train", "val", "test"]

def get_source(filename):
    stem = Path(filename).stem.lower()

    if stem.startswith("image"):
        return "Original"

    if stem.isdigit():
        return "COCO"

    return "Unknown"

for split in SPLITS:
    label_dir = DATASET / "labels" / split

    object_counts = defaultdict(Counter)
    image_counts = defaultdict(Counter)

    for label_file in label_dir.glob("*.txt"):
        source = get_source(label_file.name)
        seen_classes = set()

        for line in label_file.read_text(
            encoding="utf-8"
        ).splitlines():

            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                class_id = int(parts[0])
            except ValueError:
                continue

            if class_id not in CLASS_NAMES:
                continue

            object_counts[class_id][source] += 1
            seen_classes.add(class_id)

        for class_id in seen_classes:
            image_counts[class_id][source] += 1

    print("\n" + "=" * 65)
    print(f"{split.upper()} - SOURCE DISTRIBUTION")
    print("=" * 65)

    for class_id, class_name in CLASS_NAMES.items():
        print(f"\n{class_name}")

        for source in ["Original", "COCO", "Unknown"]:
            print(
                f"  {source:10s} | "
                f"Images: {image_counts[class_id][source]:3d} | "
                f"Objects: {object_counts[class_id][source]:3d}"
            )