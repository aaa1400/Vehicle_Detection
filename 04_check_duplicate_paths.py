from pathlib import Path

IMAGE_DIR = Path("dataset/images_all")

duplicate_names = [
    "image39.bmp",
    "image43.bmp",
    "image69.bmp",
    "image76.bmp",
    "image83.bmp",
    "image85.bmp",
]

print("Current working directory:")
print(Path.cwd())

print("\nImage directory exists:")
print(IMAGE_DIR.exists())

print("\nTotal files in images_all:")

if IMAGE_DIR.exists():
    files = list(IMAGE_DIR.iterdir())
    print(len(files))

    print("\nChecking duplicate filenames:")

    for name in duplicate_names:
        matches = [
            f.name for f in files
            if f.name.lower() == name.lower()
        ]

        print(name, "->", matches)
else:
    print("Image directory not found!")