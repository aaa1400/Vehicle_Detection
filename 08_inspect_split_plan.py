
import json
from pathlib import Path

with open("outputs/split_plan.json", encoding="utf-8") as f:
    plan = json.load(f)

CLASS_NAMES = {
    0: "Car",
    1: "Bicycle",
    2: "Bus",
    3: "Truck",
    4: "Motorcycle",
}

train = plan["splits"]["train"]
test = plan["splits"]["test"]

print("\nTRAIN: BICYCLE CANDIDATES")
print("=" * 60)

for record in train:
    if 1 in record["classes"]:
        names = [
            CLASS_NAMES[c] for c in record["classes"]
        ]
        print(
            f"{record['image']:22} | "
            f"{record['source']:8} | {names}"
        )

print("\nTEST: NON-BICYCLE CANDIDATES")
print("=" * 60)

for record in test:
    if 1 not in record["classes"]:
        names = [
            CLASS_NAMES[c] for c in record["classes"]
        ]
        print(
            f"{record['image']:22} | "
            f"{record['source']:8} | {names}"
        )