
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont
import random
import math

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

IMAGE_DIR = ROOT / "dataset" / "images" / "train"
LABEL_DIR = ROOT / "dataset" / "labels" / "train"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Class names
# --------------------------------------------------

CLASS_NAMES = {
    0: "Car",
    1: "Bicycle",
    2: "Bus",
    3: "Truck",
    4: "Motorcycle",
}

COLORS = {
    0: "lime",
    1: "cyan",
    2: "yellow",
    3: "orange",
    4: "magenta",
}

# --------------------------------------------------
# 3. Settings
# --------------------------------------------------

RANDOM_SEED = 42
MAX_IMAGES_PER_SOURCE = 10

THUMB_WIDTH = 480
THUMB_HEIGHT = 320

random.seed(RANDOM_SEED)

# --------------------------------------------------
# 4. Load font
# --------------------------------------------------

try:
    FONT = ImageFont.truetype("arial.ttf", 18)
except OSError:
    FONT = ImageFont.load_default()

# --------------------------------------------------
# 5. Read YOLO labels
# --------------------------------------------------

def read_labels(label_path):

    objects = []

    if not label_path.exists():
        return objects

    with open(label_path, "r", encoding="utf-8") as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) != 5:
                continue

            try:
                class_id = int(parts[0])

                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])

                if class_id not in CLASS_NAMES:
                    continue

                if not all(
                    math.isfinite(v)
                    for v in [x_center, y_center, width, height]
                ):
                    continue

                if (
                    not 0 <= x_center <= 1
                    or not 0 <= y_center <= 1
                    or not 0 < width <= 1
                    or not 0 < height <= 1
                ):
                    continue

                objects.append(
                    (
                        class_id,
                        x_center,
                        y_center,
                        width,
                        height
                    )
                )

            except ValueError:
                continue

    return objects

# --------------------------------------------------
# 6. Find images and classify their source
# --------------------------------------------------

image_extensions = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

source_images = {
    "Original": [],
    "COCO": []
}

for image_path in IMAGE_DIR.iterdir():

    if image_path.suffix.lower() not in image_extensions:
        continue

    label_path = LABEL_DIR / (image_path.stem + ".txt")

    objects = read_labels(label_path)

    if not objects:
        continue

    # Original images have names such as image1, image2, ...
    if image_path.stem.lower().startswith("image"):
        source = "Original"
    else:
        source = "COCO"

    source_images[source].append(
        (image_path, objects)
    )

# --------------------------------------------------
# 7. Select representative images
# --------------------------------------------------

def select_images(images, maximum):

    selected = []
    selected_paths = set()

    # First, try to select one image for every class
    for class_id in CLASS_NAMES:

        candidates = [
            item for item in images
            if any(obj[0] == class_id for obj in item[1])
        ]

        candidates = [
            item for item in candidates
            if item[0] not in selected_paths
        ]

        if candidates and len(selected) < maximum:

            choice = random.choice(candidates)

            selected.append(choice)
            selected_paths.add(choice[0])

    # Fill remaining slots randomly
    remaining = [
        item for item in images
        if item[0] not in selected_paths
    ]

    random.shuffle(remaining)

    for item in remaining:

        if len(selected) >= maximum:
            break

        selected.append(item)

    return selected

# --------------------------------------------------
# 8. Draw bounding boxes
# --------------------------------------------------

def annotate_image(image_path, objects):

    image = Image.open(image_path).convert("RGB")

    draw = ImageDraw.Draw(image)

    image_width, image_height = image.size

    for obj in objects:

        class_id, xc, yc, w, h = obj

        x1 = (xc - w / 2) * image_width
        y1 = (yc - h / 2) * image_height

        x2 = (xc + w / 2) * image_width
        y2 = (yc + h / 2) * image_height

        color = COLORS[class_id]

        draw.rectangle(
            [x1, y1, x2, y2],
            outline=color,
            width=max(2, image_width // 300)
        )

        label = CLASS_NAMES[class_id]

        draw.text(
            (x1 + 3, max(0, y1 - 22)),
            label,
            fill=color,
            font=FONT,
            stroke_width=2,
            stroke_fill="black"
        )

    return image

# --------------------------------------------------
# 9. Create contact sheet
# --------------------------------------------------

def create_contact_sheet(source, images):

    if not images:
        print(f"No images found for {source}")
        return

    columns = 2
    cell_width = THUMB_WIDTH
    cell_height = THUMB_HEIGHT + 55

    rows = math.ceil(len(images) / columns)

    sheet = Image.new(
        "RGB",
        (columns * cell_width, rows * cell_height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for index, (image_path, objects) in enumerate(images):

        annotated = annotate_image(image_path, objects)

        annotated.thumbnail(
            (THUMB_WIDTH - 20, THUMB_HEIGHT - 20)
        )

        col = index % columns
        row = index // columns

        x = col * cell_width
        y = row * cell_height

        image_x = x + (cell_width - annotated.width) // 2
        image_y = y + 5

        sheet.paste(annotated, (image_x, image_y))

        classes = sorted(set(obj[0] for obj in objects))

        class_text = ", ".join(
            CLASS_NAMES[c] for c in classes
        )

        filename_text = image_path.name

        draw.text(
            (x + 8, y + THUMB_HEIGHT),
            filename_text,
            fill="black",
            font=FONT
        )

        draw.text(
            (x + 8, y + THUMB_HEIGHT + 25),
            f"Objects: {len(objects)} | {class_text}",
            fill="black",
            font=FONT
        )

    output_path = (
        OUTPUT_DIR /
        f"annotation_review_{source.lower()}.jpg"
    )

    sheet.save(output_path, quality=95)

    print(f"\nCreated: {output_path}")
    print(f"Images reviewed: {len(images)}")

# --------------------------------------------------
# 10. Main
# --------------------------------------------------

print("=" * 55)
print("DATASET ANNOTATION VISUAL REVIEW")
print("=" * 55)

for source, images in source_images.items():

    print(f"\n{source}")
    print("-" * 40)
    print(f"Available images: {len(images)}")

    selected = select_images(
        images,
        MAX_IMAGES_PER_SOURCE
    )

    create_contact_sheet(source, selected)

print("\nReview preparation completed.")
