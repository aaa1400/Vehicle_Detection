
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "dataset"

SPLITS = ["train", "val", "test"]

CLASS_NAMES = {
    0: "Car",
    1: "Bicycle",
    2: "Bus",
    3: "Truck",
    4: "Motorcycle",
}

for split in SPLITS:
    label_dir = DATASET / "labels" / split

    counts = Counter()
    images_with_class = Counter()
    empty_labels = 0
    invalid_lines = 0

    label_files = list(label_dir.glob("*.txt"))

    for label_file in label_files:
        seen_classes = set()

        lines = label_file.read_text(
            encoding="utf-8"
        ).splitlines()

        if not lines:
            empty_labels += 1
            continue

        for line in lines:
            parts = line.split()

            if len(parts) != 5:
                invalid_lines += 1
                continue

            try:
                class_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]

                if class_id not in CLASS_NAMES:
                    invalid_lines += 1
                    continue

                if not all(0 <= x <= 1 for x in coords):
                    invalid_lines += 1
                    continue

                counts[class_id] += 1
                seen_classes.add(class_id)

            except ValueError:
                invalid_lines += 1

        for class_id in seen_classes:
            images_with_class[class_id] += 1

    print("\n" + "=" * 55)
    print(f"{split.upper()} DATASET")
    print("=" * 55)

    print("Label files:", len(label_files))
    print("Empty labels:", empty_labels)
    print("Invalid lines:", invalid_lines)

    print("\nClass distribution:")

    for class_id, name in CLASS_NAMES.items():
        print(
            f"{name:12s} | "
            f"Objects: {counts[class_id]:4d} | "
            f"Images: {images_with_class[class_id]:4d}"
        )

    print("Total objects:", sum(counts.values()))