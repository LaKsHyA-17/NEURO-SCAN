
import hashlib
from pathlib import Path
from collections import defaultdict
import csv

# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = PROJECT_DIR / "data" / "raw" / "Training"
TEST_DIR = PROJECT_DIR / "data" / "raw" / "Testing"

OUTPUT_DIR = PROJECT_DIR / "Notebook" / "error_analysis_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# ==========================================
# 2. SHA-256 HASH FUNCTION
# ==========================================

def calculate_hash(image_path):

    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:

        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()

# ==========================================
# 3. SCAN DATASET
# ==========================================

def scan_folder(folder, split_name):

    records = []

    for class_folder in sorted(folder.iterdir()):

        if not class_folder.is_dir():
            continue

        class_name = class_folder.name

        for image_path in class_folder.rglob("*"):

            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            try:

                image_hash = calculate_hash(image_path)

                records.append({
                    "split": split_name,
                    "class_name": class_name,
                    "filename": image_path.name,
                    "path": str(image_path),
                    "hash": image_hash
                })

            except Exception as error:

                print("Failed to read:", image_path)
                print("Error:", error)

    return records

# ==========================================
# 4. SCAN TRAINING AND TESTING
# ==========================================

print("Scanning Training dataset...")

training_records = scan_folder(
    TRAIN_DIR,
    "Training"
)

print("Scanning Testing dataset...")

testing_records = scan_folder(
    TEST_DIR,
    "Testing"
)

all_records = training_records + testing_records

print("\nDATASET SUMMARY")
print("=" * 50)

print("Training images:", len(training_records))
print("Testing images :", len(testing_records))
print("Total images  :", len(all_records))

# ==========================================
# 5. GROUP BY HASH
# ==========================================

hash_groups = defaultdict(list)

for record in all_records:

    hash_groups[record["hash"]].append(record)

duplicate_groups = {
    image_hash: records
    for image_hash, records in hash_groups.items()
    if len(records) > 1
}

# ==========================================
# 6. EXACT DUPLICATES ACROSS SPLITS
# ==========================================

cross_split_duplicates = []

for image_hash, records in duplicate_groups.items():

    splits = {record["split"] for record in records}

    if len(splits) > 1:

        cross_split_duplicates.append(records)

# ==========================================
# 7. DUPLICATES WITHIN EACH SPLIT
# ==========================================

training_duplicates = []
testing_duplicates = []

for image_hash, records in duplicate_groups.items():

    splits = {record["split"] for record in records}

    if splits == {"Training"}:
        training_duplicates.append(records)

    elif splits == {"Testing"}:
        testing_duplicates.append(records)

# ==========================================
# 8. PRINT RESULTS
# ==========================================

print("\nEXACT DUPLICATE RESULTS")
print("=" * 50)

print("Duplicate hash groups (all splits):",
      len(duplicate_groups))

print("Duplicate groups within Training:",
      len(training_duplicates))

print("Duplicate groups within Testing:",
      len(testing_duplicates))

print("Duplicate groups across Training and Testing:",
      len(cross_split_duplicates))

# ==========================================
# 9. SAVE CROSS-SPLIT DUPLICATES
# ==========================================

csv_path = OUTPUT_DIR / "cross_split_exact_duplicates.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "duplicate_group",
        "split",
        "class_name",
        "filename",
        "path",
        "sha256"
    ])

    for group_number, records in enumerate(
        cross_split_duplicates,
        start=1
    ):

        for record in records:

            writer.writerow([
                group_number,
                record["split"],
                record["class_name"],
                record["filename"],
                record["path"],
                record["hash"]
            ])

print("\nCross-split duplicate report saved:")
print(csv_path)

# ==========================================
# 10. DISPLAY MATCHED FILES
# ==========================================

if cross_split_duplicates:

    print("\nCROSS-SPLIT DUPLICATES")
    print("=" * 50)

    for group_number, records in enumerate(
        cross_split_duplicates,
        start=1
    ):

        print(f"\nDuplicate group {group_number}")

        for record in records:

            print(
                f"[{record['split']}] "
                f"{record['class_name']} | "
                f"{record['filename']}"
            )

else:

    print("\nNo exact duplicates found across Training and Testing.")

print("\nDataset audit Step 1 completed.")
