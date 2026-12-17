
from pathlib import Path
from PIL import Image
from collections import Counter

IMAGE_DIR = Path("dataset/images_all")

extensions = Counter()
sizes = Counter()
invalid_images = []

image_files = [
    p for p in IMAGE_DIR.iterdir()
    if p.is_file()
]

print("Total files:", len(image_files))

for image_path in image_files:
    extensions[image_path.suffix.lower()] += 1

    try:
        with Image.open(image_path) as img:
            img.verify()

        with Image.open(image_path) as img:
            sizes[img.size] += 1

    except Exception as error:
        invalid_images.append(image_path.name)
        print("Invalid:", image_path.name, error)

print("\nImage formats:")
for ext, count in extensions.items():
    print(ext, ":", count)

print("\nImage dimensions:")
for size, count in sizes.items():
    print(size, ":", count)

print("\nInvalid images:", len(invalid_images))
