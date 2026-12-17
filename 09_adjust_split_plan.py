
import json
import shutil
from pathlib import Path

PLAN_FILE = Path("outputs/split_plan.json")
BACKUP_FILE = Path("outputs/split_plan_before_adjustment.json")

with open(PLAN_FILE, encoding="utf-8") as f:
    plan = json.load(f)

train = plan["splits"]["train"]
test = plan["splits"]["test"]

# Find the selected images
train_image = next(
    r for r in train
    if r["source"] == "COCO"
    and r["image"] == "000000017882.jpg"
)

test_image = next(
    r for r in test
    if r["source"] == "Original"
    and r["image"] == "image18.JPG"
)

# Safety checks
assert 1 in train_image["classes"], "Train image has no Bicycle"
assert 1 not in test_image["classes"], "Test image already has Bicycle"
assert 0 in train_image["classes"], "Train image has no Car"
assert 0 in test_image["classes"], "Test image has no Car"

# Preserve the original plan
if not BACKUP_FILE.exists():
    shutil.copy2(PLAN_FILE, BACKUP_FILE)

# Swap the records
train.remove(train_image)
test.remove(test_image)

train.append(test_image)
test.append(train_image)

# Save updated plan
PLAN_FILE.write_text(
    json.dumps(plan, indent=4),
    encoding="utf-8"
)

print("Split plan adjusted successfully.")
print("Backup:", BACKUP_FILE)
print("Updated plan:", PLAN_FILE)

print("\nNew image counts:")
for name, records in plan["splits"].items():
    bicycle_count = sum(
        1 for r in records if 1 in r["classes"]
    )
    print(
        f"{name.upper():5}: "
        f"{len(records)} images | "
        f"{bicycle_count} Bicycle images"
    )