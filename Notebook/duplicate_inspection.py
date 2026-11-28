
import hashlib
import csv
from pathlib import Path
from collections import defaultdict

# ==========================================
# 1. PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = PROJECT_DIR / "data" / "raw" / "Training"
TEST_DIR = PROJECT_DIR / "data" / "raw" / "Testing"

OUTPUT_DIR = PROJECT_DIR / "Notebook" / "error_analysis_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ==========================================
# 2. HASH FUNCTION
# ==========================================

def get_hash(path):

    sha = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(lambda: f.read(4096), b""):
            sha.update(chunk)

    return sha.hexdigest()

# ==========================================
# 3. SCAN FILES
# ==========================================

records = []

for split, folder in [
    ("Training", TRAIN_DIR),
    ("Testing", TEST_DIR)
]:

    for class_folder in folder.iterdir():

        if not class_folder.is_dir():
            continue

        for path in class_folder.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in EXTENSIONS:
                continue

            records.append({
                "split": split,
                "class_name": class_folder.name,
                "filename": path.name,
                "path": str(path),
                "hash": get_hash(path)
            })

# ==========================================
# 4. GROUP DUPLICATES
# ==========================================

groups = defaultdict(list)

for record in records:
    groups[record["hash"]].append(record)

duplicate_groups = [
    group for group in groups.values()
    if len(group) > 1
]

# ==========================================
# 5. ANALYZE DUPLICATE GROUPS
# ==========================================

same_class_groups = 0
cross_class_groups = 0
total_duplicate_files = 0
extra_copies = 0

for group in duplicate_groups:

    classes = {r["class_name"] for r in group}

    total_duplicate_files += len(group)
    extra_copies += len(group) - 1

    if len(classes) == 1:
        same_class_groups += 1
    else:
        cross_class_groups += 1

# ==========================================
# 6. PRINT SUMMARY
# ==========================================

print("\nDUPLICATE INSPECTION SUMMARY")
print("=" * 60)

print("Total images scanned:", len(records))
print("Duplicate groups:", len(duplicate_groups))
print("Total files in duplicate groups:", total_duplicate_files)
print("Extra duplicate copies:", extra_copies)
print("Same-class duplicate groups:", same_class_groups)
print("Cross-class duplicate groups:", cross_class_groups)

# ==========================================
# 7. SAVE FULL REPORT
# ==========================================

csv_path = OUTPUT_DIR / "duplicate_groups.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "group_id",
        "split",
        "class_name",
        "filename",
        "path",
        "sha256"
    ])

    for group_id, group in enumerate(duplicate_groups, start=1):

        for record in group:

            writer.writerow([
                group_id,
                record["split"],
                record["class_name"],
                record["filename"],
                record["path"],
                record["hash"]
            ])

print("\nFull duplicate report saved:")
print(csv_path)

# ==========================================
# 8. DISPLAY CROSS-CLASS DUPLICATES
# ==========================================

print("\nCROSS-CLASS DUPLICATES")
print("=" * 60)

found = False

for group_id, group in enumerate(duplicate_groups, start=1):

    classes = {r["class_name"] for r in group}

    if len(classes) > 1:

        found = True

        print(f"\nGroup {group_id}")

        for record in group:

            print(
                f"{record['split']} | "
                f"{record['class_name']} | "
                f"{record['filename']}"
            )

if not found:
    print("No identical images found across different classes.")

# ==========================================
# 9. DISPLAY SOME SAME-CLASS DUPLICATES
# ==========================================

print("\nSAME-CLASS DUPLICATE EXAMPLES")
print("=" * 60)

shown = 0

for group_id, group in enumerate(duplicate_groups, start=1):

    classes = {r["class_name"] for r in group}

    if len(classes) == 1:

        print(f"\nGroup {group_id}")

        for record in group:

            print(
                f"{record['split']} | "
                f"{record['class_name']} | "
                f"{record['filename']}"
            )

        shown += 1

        if shown == 10:
            break

print("\nDuplicate inspection completed.")

