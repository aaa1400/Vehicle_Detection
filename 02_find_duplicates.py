
from pathlib import Path
from collections import defaultdict
import hashlib

IMAGE_DIR = Path("dataset/images_all")

hash_groups = defaultdict(list)

for image_path in IMAGE_DIR.iterdir():

    if not image_path.is_file():
        continue

    sha256 = hashlib.sha256(
        image_path.read_bytes()
    ).hexdigest()

    hash_groups[sha256].append(image_path.name)

print("Duplicate groups:\n")

duplicate_count = 0

for files in hash_groups.values():

    if len(files) > 1:

        duplicate_count += len(files) - 1

        print("Identical images:")

        for filename in files:
            print("  ", filename)

        print()

print("Total duplicate groups:",
      sum(1 for x in hash_groups.values() if len(x) > 1))

print("Total extra duplicate files:",
      duplicate_count)