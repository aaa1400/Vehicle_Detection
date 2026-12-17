
import json
import random
from pathlib import Path
from collections import Counter

# --------------------------------------------------
# Configuration
# --------------------------------------------------

RANDOM_SEED = 42

SPLITS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

CLASS_NAMES = {
    0: "Car",
    1: "Bicycle",
    2: "Bus",
    3: "Truck",
    4: "Motorcycle",
}

SOURCES = [
    {
        "name": "Original",
        "image_dir": Path("dataset/images_all"),
        "label_dir": Path("dataset/labels_all"),
    },
    {
        "name": "COCO",
        "image_dir": Path("dataset/external_coco/images_train"),
        "label_dir": Path("dataset/external_coco/labels_train"),
    },
]

OUTPUT_FILE = Path("outputs/split_plan.json")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".bmp", ".png"}

random.seed(RANDOM_SEED)


# --------------------------------------------------
# Load and validate dataset
# --------------------------------------------------

records = []
seen_names = set()

for source in SOURCES:

    image_dir = source["image_dir"]
    label_dir = source["label_dir"]

    images = [
        p for p in image_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    for image_path in images:

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing label: {label_path}"
            )

        unique_name = image_path.name.lower()

        if unique_name in seen_names:
            raise ValueError(
                f"Duplicate image filename: {image_path.name}"
            )

        seen_names.add(unique_name)

        class_ids = set()

        for line_number, line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(),
            start=1
        ):

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(
                    f"Invalid format: {label_path}, line {line_number}"
                )

            try:
                class_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                raise ValueError(
                    f"Invalid numeric value: {label_path}, line {line_number}"
                )

            if class_id not in CLASS_NAMES:
                raise ValueError(
                    f"Invalid class ID: {label_path}, line {line_number}"
                )

            if any(x < 0 or x > 1 for x in coords):
                raise ValueError(
                    f"Invalid coordinates: {label_path}, line {line_number}"
                )

            if coords[2] <= 0 or coords[3] <= 0:
                raise ValueError(
                    f"Invalid bounding box: {label_path}, line {line_number}"
                )

            class_ids.add(class_id)

        records.append({
            "source": source["name"],
            "image": image_path.name,
            "label": label_path.name,
            "classes": sorted(class_ids),
        })


# --------------------------------------------------
# Calculate exact split sizes
# --------------------------------------------------

total_images = len(records)

raw_sizes = {
    name: total_images * ratio
    for name, ratio in SPLITS.items()
}

target_sizes = {
    name: int(value)
    for name, value in raw_sizes.items()
}

remaining = total_images - sum(target_sizes.values())

for name in sorted(
    SPLITS,
    key=lambda x: raw_sizes[x] - target_sizes[x],
    reverse=True
)[:remaining]:
    target_sizes[name] += 1


# --------------------------------------------------
# Iterative multilabel stratification
# --------------------------------------------------

split_records = {
    name: []
    for name in SPLITS
}

capacities = target_sizes.copy()

desired = {
    name: {
        class_id: sum(
            class_id in record["classes"]
            for record in records
        ) * ratio
        for class_id in CLASS_NAMES
    }
    for name, ratio in SPLITS.items()
}

remaining_records = records.copy()
random.shuffle(remaining_records)

while remaining_records:

    remaining_counts = Counter(
        class_id
        for record in remaining_records
        for class_id in record["classes"]
    )

    active_classes = [
        class_id
        for class_id, count in remaining_counts.items()
        if count > 0
    ]

    if active_classes:

        rarest_class = min(
            active_classes,
            key=lambda class_id: remaining_counts[class_id]
        )

        candidates = [
            record
            for record in remaining_records
            if rarest_class in record["classes"]
        ]

    else:
        candidates = [remaining_records[0]]

    for record in candidates:

        available = [
            name
            for name in SPLITS
            if capacities[name] > 0
        ]

        if not available:
            raise RuntimeError("No available split capacity.")

        selected_split = max(
            available,
            key=lambda name: (
                desired[name].get(rarest_class, 0)
                if active_classes else 0,
                capacities[name] / target_sizes[name],
                random.random()
            )
        )

        split_records[selected_split].append(record)
        capacities[selected_split] -= 1

        for class_id in record["classes"]:
            desired[selected_split][class_id] -= 1

        remaining_records.remove(record)


# --------------------------------------------------
# Save split plan
# --------------------------------------------------

plan = {
    "random_seed": RANDOM_SEED,
    "ratios": SPLITS,
    "target_sizes": target_sizes,
    "splits": split_records,
}

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE.write_text(
    json.dumps(plan, indent=4),
    encoding="utf-8"
)


# --------------------------------------------------
# Print report
# --------------------------------------------------

print("\nDATASET SPLIT PLAN")
print("=" * 60)

for split_name, split_data in split_records.items():

    object_counts = Counter()
    image_counts = Counter()

    for record in split_data:

        for class_id in record["classes"]:
            image_counts[class_id] += 1

        label_path = next(
            source["label_dir"] / record["label"]
            for source in SOURCES
            if source["name"] == record["source"]
        )

        for line in label_path.read_text(
            encoding="utf-8"
        ).splitlines():

            if line.strip():
                class_id = int(line.split()[0])
                object_counts[class_id] += 1

    print(f"\n{split_name.upper()}")
    print("-" * 45)
    print(f"Images: {len(split_data)}")

    for class_id, class_name in CLASS_NAMES.items():
        print(
            f"{class_name:12}: "
            f"{object_counts[class_id]:4} objects | "
            f"{image_counts[class_id]:3} images"
        )

print("\nTOTAL IMAGES:", total_images)
print("TARGET SIZES:", target_sizes)
print("SPLIT PLAN:", OUTPUT_FILE)
print("\nNo images were moved or copied.")