
from pathlib import Path

class_file = Path("classes.txt")

print("File exists:", class_file.exists())
print("File size:", class_file.stat().st_size)

print("\nFile content:")

content = class_file.read_text(encoding="utf-8-sig")

for index, line in enumerate(content.splitlines()):
    print(index, repr(line))