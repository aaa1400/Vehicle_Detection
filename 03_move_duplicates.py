from pathlib import Path
import shutil

IMAGE_DIR = Path("dataset/images_all")
BACKUP_DIR = Path("dataset/duplicates_backup")

duplicate_files = [
    "image39.bmp",
    "image43.bmp",
    "image69.bmp",
    "image76.bmp",
    "image83.bmp",
    "image85.bmp",
]

for filename in duplicate_files:

    source = IMAGE_DIR / filename
    destination = BACKUP_DIR / filename

    if source.exists():
        shutil.move(str(source), str(destination))
        print(f"Moved: {filename}")
    else:
        print(f"Not found: {filename}")

print("\nDuplicate backup completed.")