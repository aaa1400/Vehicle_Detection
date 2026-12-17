
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent

IMAGE_DIR = ROOT / "dataset" / "images" / "train"
LABEL_DIR = ROOT / "dataset" / "labels" / "train"

OUTPUT_DIR = ROOT / "outputs" / "individual_annotation_review"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "Car",
    1: "Bicycle",
    2: "Bus",
    3: "Truck",
    4: "Motorcycle",
}

COLORS = {
    0: (0, 255, 0),
    1: (0, 220, 255),
    2: (255, 230, 0),
    3: (255, 140, 0),
    4: (255, 0, 220),
}

FILES = [
    "image46.jpg",
    "000000403464.jpg",
    "000000047020.jpg",
]

try:
    FONT = ImageFont.truetype("arial.ttf", 24)
except OSError:
    FONT = ImageFont.load_default()


def export_image(filename):

    image_path = IMAGE_DIR / filename
    label_path = LABEL_DIR / (image_path.stem + ".txt")

    if not image_path.exists():
        print(f"Missing image: {filename}")
        return

    if not label_path.exists():
        print(f"Missing label: {label_path.name}")
        return

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    width, height = image.size
    object_count = 0

    with open(label_path, "r", encoding="utf-8") as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) != 5:
                print(f"Invalid label line: {filename}")
                continue

            try:
                class_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])

                if class_id not in CLASS_NAMES:
                    continue

                x1 = (xc - bw / 2) * width
                y1 = (yc - bh / 2) * height
                x2 = (xc + bw / 2) * width
                y2 = (yc + bh / 2) * height

                color = COLORS[class_id]

                draw.rectangle(
                    (x1, y1, x2, y2),
                    outline=color,
                    width=4
                )

                label = CLASS_NAMES[class_id]

                text_box = draw.textbbox(
                    (x1, max(0, y1 - 30)),
                    label,
                    font=FONT
                )

                draw.rectangle(
                    text_box,
                    fill=(0, 0, 0)
                )

                draw.text(
                    (x1, max(0, y1 - 30)),
                    label,
                    fill=color,
                    font=FONT
                )

                object_count += 1

            except (ValueError, OverflowError):
                print(f"Could not process a label in {filename}")

    output_path = OUTPUT_DIR / filename
    image.save(output_path, quality=95)

    print(f"\nImage: {filename}")
    print(f"Dimensions: {width} x {height}")
    print(f"Objects: {object_count}")
    print(f"Saved: {output_path}")


for filename in FILES:
    export_image(filename)

print("\nDetailed annotation export completed.")
