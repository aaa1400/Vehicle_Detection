
import json
import time
import urllib.request
from pathlib import Path
from PIL import Image

MANIFEST = Path(
    "dataset/external_coco/selected_train_images.json"
)

OUTPUT_DIR = Path(
    "dataset/external_coco/images_train"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "http://images.cocodataset.org/train2017"

with open(MANIFEST, encoding="utf-8") as f:
    data = json.load(f)

images = data["images"]

print("Images to download:", len(images))
print("Destination:", OUTPUT_DIR)

success = 0
failed = []

for index, item in enumerate(images, start=1):

    filename = item["file_name"]
    output_path = OUTPUT_DIR / filename

    # Skip already downloaded and valid images
    if output_path.exists():
        try:
            with Image.open(output_path) as img:
                img.verify()

            print(f"[{index}/{len(images)}] Already exists: {filename}")
            success += 1
            continue

        except Exception:
            output_path.unlink()

    url = f"{BASE_URL}/{filename}"

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "VehicleDetectionProject/1.0"}
    )

    downloaded = False

    for attempt in range(1, 4):
        try:
            print(
                f"[{index}/{len(images)}] "
                f"Downloading {filename} "
                f"(attempt {attempt})"
            )

            with urllib.request.urlopen(
                request,
                timeout=60
            ) as response:

                content = response.read()

            output_path.write_bytes(content)

            # Verify image integrity
            with Image.open(output_path) as img:
                img.verify()

            downloaded = True
            success += 1
            break

        except Exception as error:
            print("Download error:", error)

            if output_path.exists():
                output_path.unlink()

            if attempt < 3:
                time.sleep(2)

    if not downloaded:
        failed.append(filename)

print("\nDOWNLOAD SUMMARY")
print("=" * 40)
print("Successful:", success)
print("Failed:", len(failed))

if failed:
    print("\nFailed files:")
    for filename in failed:
        print(filename)