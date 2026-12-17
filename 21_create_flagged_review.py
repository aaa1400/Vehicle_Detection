
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
OUTPUT = ROOT / "outputs" / "flagged_annotation_review"

OUTPUT.mkdir(parents=True, exist_ok=True)

TARGETS = [
    ("train", "000000353409.jpg"),
    ("train", "000000369504.jpg"),
    ("train", "000000488789.jpg"),
    ("val", "000000299649.jpg"),
    ("test", "000000267022.jpg"),
    ("train", "000000242673.jpg"),
]

CLASSES = {
    0: "Car",
    1: "Bicycle",
    2: "Bus",
    3: "Truck",
    4: "Motorcycle",
}

COLORS = {
    0: (0, 220, 0),
    1: (0, 220, 255),
    2: (255, 220, 0),
    3: (255, 140, 0),
    4: (230, 0, 220),
}

try:
    FONT = ImageFont.truetype("arial.ttf", 18)
except OSError:
    FONT = ImageFont.load_default()

tiles = []

for split, filename in TARGETS:

    image_path = DATASET / "images" / split / filename
    label_path = DATASET / "labels" / split / (Path(filename).stem + ".txt")

    if not image_path.exists():
        print("MISSING IMAGE:", image_path)
        continue

    if not label_path.exists():
        print("MISSING LABEL:", label_path)
        continue

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    width, height = image.size
    object_count = 0

    with open(label_path, "r", encoding="utf-8") as file:

        for line in file:
            parts = line.strip().split()

            if len(parts) != 5:
                continue

            try:
                class_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
            except ValueError:
                continue

            if class_id not in CLASSES:
                continue

            x1 = int((xc - bw / 2) * width)
            y1 = int((yc - bh / 2) * height)
            x2 = int((xc + bw / 2) * width)
            y2 = int((yc + bh / 2) * height)

            color = COLORS[class_id]
            label = CLASSES[class_id]

            draw.rectangle(
                [x1, y1, x2, y2],
                outline=color,
                width=3
            )

            text_box = draw.textbbox((0, 0), label, font=FONT)
            text_height = text_box[3] - text_box[1]

            label_y = max(0, y1 - text_height - 5)

            draw.rectangle(
                [x1, label_y, x1 + text_box[2] + 8, label_y + text_height + 5],
                fill=color
            )

            draw.text(
                (x1 + 4, label_y + 2),
                label,
                fill="black",
                font=FONT
            )

            object_count += 1

    # Save full-resolution annotated image
    individual_path = OUTPUT / filename
    image.save(individual_path)

    print(
        f"{split.upper():5} | {filename:20} | "
        f"Objects: {object_count}"
    )

    # Create thumbnail for contact sheet
    image.thumbnail((680, 430))

    tile = Image.new("RGB", (700, 490), "white")
    tile_draw = ImageDraw.Draw(tile)

    tile_draw.text(
        (10, 8),
        f"{split.upper()} | {filename} | Objects: {object_count}",
        fill="black",
        font=FONT
    )

    x = (700 - image.width) // 2
    y = 45 + (430 - image.height) // 2

    tile.paste(image, (x, y))
    tiles.append(tile)

# Create final contact sheet
columns = 2
rows = (len(tiles) + columns - 1) // columns

sheet = Image.new(
    "RGB",
    (columns * 700, rows * 490),
    (230, 230, 230)
)

for index, tile in enumerate(tiles):
    x = (index % columns) * 700
    y = (index // columns) * 490
    sheet.paste(tile, (x, y))

contact_path = OUTPUT / "flagged_annotation_contact_sheet.jpg"
sheet.save(contact_path, quality=95)

print("\nReview images saved in:")
print(OUTPUT)

print("\nContact sheet:")
print(contact_path)
