
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

# Input and output directories
IMAGE_DIR = Path("dataset/images_all")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "contact_sheet.jpg"

# Supported image formats
extensions = {".jpg", ".jpeg", ".bmp", ".png"}

# Collect images in sorted order
image_paths = sorted(
    [
        path for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in extensions
    ],
    key=lambda p: p.name.lower()
)

# Contact sheet settings
COLUMNS = 5
THUMB_WIDTH = 220
THUMB_HEIGHT = 130
LABEL_HEIGHT = 30
PADDING = 10

ROWS = math.ceil(len(image_paths) / COLUMNS)

CELL_WIDTH = THUMB_WIDTH + 2 * PADDING
CELL_HEIGHT = THUMB_HEIGHT + LABEL_HEIGHT + 2 * PADDING

SHEET_WIDTH = COLUMNS * CELL_WIDTH
SHEET_HEIGHT = ROWS * CELL_HEIGHT

# Create white background
sheet = Image.new(
    "RGB",
    (SHEET_WIDTH, SHEET_HEIGHT),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    font = ImageFont.truetype("arial.ttf", 15)
except OSError:
    font = ImageFont.load_default()

# Process images
for index, image_path in enumerate(image_paths):

    try:
        with Image.open(image_path) as image:

            image = image.convert("RGB")
            image.thumbnail((THUMB_WIDTH, THUMB_HEIGHT))

            column = index % COLUMNS
            row = index // COLUMNS

            x = column * CELL_WIDTH + PADDING
            y = row * CELL_HEIGHT + PADDING

            # Center thumbnail inside its cell
            image_x = x + (THUMB_WIDTH - image.width) // 2
            image_y = y + (THUMB_HEIGHT - image.height) // 2

            sheet.paste(image, (image_x, image_y))

            # Draw filename
            draw.text(
                (x, y + THUMB_HEIGHT + 5),
                image_path.name,
                fill="black",
                font=font
            )

    except Exception as error:
        print(f"Error processing {image_path.name}: {error}")

# Save contact sheet
sheet.save(OUTPUT_FILE, quality=90)

print("Contact sheet created successfully!")
print("Total images:", len(image_paths))
print("Columns:", COLUMNS)
print("Rows:", ROWS)
print("Output:", OUTPUT_FILE)