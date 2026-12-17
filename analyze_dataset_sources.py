
from pathlib import Path
from collections import Counter

SOURCES = {
    "Original": {
        "images": Path("dataset/images_all"),
        "labels": Path("dataset/labels_all"),
    },
    "COCO": {
        "images": Path("dataset/external_coco/images_train"),
        "labels": Path("dataset/external_coco/labels_train"),
    },
}

CLASS_NAMES = {
    0: "Car",
    1: "Bicycle",
    2: "Bus",
    3: "Truck",
    4: "Motorcycle",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".bmp", ".png"}

for source_name, paths in SOURCES.items():

    image_dir = paths["images"]
    label_dir = paths["labels"]

    images = [
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    object_counts = Counter()
    image_counts = Counter()

    total_objects = 0

    for image in images:

        label_file = label_dir / f"{image.stem}.txt"

        if not label_file.exists():
            print(f"Missing label: {image.name}")
            continue

        classes_in_image = set()

        for line in label_file.read_text(
            encoding="utf-8"
        ).splitlines():

            parts = line.split()

            if len(parts) != 5:
                continue

            class_id = int(parts[0])

            if class_id not in CLASS_NAMES:
                continue

            object_counts[class_id] += 1
            classes_in_image.add(class_id)
            total_objects += 1

        for class_id in classes_in_image:
            image_counts[class_id] += 1

    print(f"\n{source_name} DATASET")
    print("-" * 45)
    print(f"Images: {len(images)}")
    print(f"Total objects: {total_objects}")

    for class_id, class_name in CLASS_NAMES.items():
        print(
            f"{class_name:12}: "
            f"{object_counts[class_id]:4} objects | "
            f"{image_counts[class_id]:3} images"
        )
