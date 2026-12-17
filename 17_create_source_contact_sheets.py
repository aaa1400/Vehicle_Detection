
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)

ORIGINAL_DIR = DATASET / "images_all"

SPLITS = ["train", "val", "test"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# --------------------------------------------------
# 2. Contact sheet settings
# --------------------------------------------------

COLUMNS = 5
THUMB_WIDTH = 180
THUMB_HEIGHT = 125
TEXT_HEIGHT = 30
PADDING = 12

CELL_WIDTH = THUMB_WIDTH + 2 * PADDING
CELL_HEIGHT = THUMB_HEIGHT + TEXT_HEIGHT + 2 * PADDING

FONT = ImageFont.load_default()


# --------------------------------------------------
# 3. Create contact sheet
# --------------------------------------------------

def create_contact_sheet(image_paths, output_path, title):

    image_paths = sorted(
        image_paths,
        key=lambda p: p.name.lower()
    )

    if not image_paths:
        print(f"No images found for: {title}")
        return

    rows = (len(image_paths) + COLUMNS - 1) // COLUMNS

    title_height = 55

    sheet_width = COLUMNS * CELL_WIDTH
    sheet_height = title_height + rows * CELL_HEIGHT

    sheet = Image.new(
        "RGB",
        (sheet_width, sheet_height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    draw.text(
        (PADDING, 18),
        f"{title} - {len(image_paths)} images",
        fill="black",
        font=FONT
    )

    for index, image_path in enumerate(image_paths):

        row = index // COLUMNS
        col = index % COLUMNS

        x = col * CELL_WIDTH + PADDING
        y = title_height + row * CELL_HEIGHT + PADDING

        try:
            with Image.open(image_path) as img:

                img = img.convert("RGB")
                img.thumbnail((THUMB_WIDTH, THUMB_HEIGHT))

                image_x = x + (THUMB_WIDTH - img.width) // 2
                image_y = y + (THUMB_HEIGHT - img.height) // 2

                sheet.paste(img, (image_x, image_y))

            draw.text(
                (x, y + THUMB_HEIGHT + 5),
                image_path.name,
                fill="black",
                font=FONT
            )

        except Exception as error:
            print(f"Could not read {image_path.name}: {error}")

    sheet.save(output_path, quality=92)

    print(f"\nCreated: {output_path}")
    print(f"Images: {len(image_paths)}")
    print(f"Dimensions: {sheet_width} x {sheet_height}")


# --------------------------------------------------
# 4. Collect original images
# --------------------------------------------------

original_images = [
    p for p in ORIGINAL_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
]

# --------------------------------------------------
# 5. Collect COCO images from final dataset
# --------------------------------------------------

coco_images = []

for split in SPLITS:

    image_dir = DATASET / "images" / split

    if not image_dir.exists():
        continue

    for image_path in image_dir.iterdir():

        if (
            image_path.is_file()
            and image_path.suffix.lower() in IMAGE_EXTENSIONS
            and image_path.stem.isdigit()
        ):
            coco_images.append(image_path)

# Remove duplicate paths if any
coco_images = list(set(coco_images))

# --------------------------------------------------
# 6. Generate both contact sheets
# --------------------------------------------------

create_contact_sheet(
    original_images,
    OUTPUTS / "contact_sheet_original.jpg",
    "Original Dataset"
)

create_contact_sheet(
    coco_images,
    OUTPUTS / "contact_sheet_coco.jpg",
    "COCO Dataset"
)

print("\nContact sheet generation completed.")