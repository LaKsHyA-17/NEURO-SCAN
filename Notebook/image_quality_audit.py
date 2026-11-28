
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import csv

# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIRS = {
    "Training": PROJECT_DIR / "data" / "raw" / "Training",
    "Testing": PROJECT_DIR / "data" / "raw" / "Testing",
}

OUTPUT_DIR = PROJECT_DIR / "Notebook" / "error_analysis_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ==========================================
# 2. STORAGE
# ==========================================

records = []
corrupted_images = []

dimension_counts = Counter()
format_counts = Counter()
mode_counts = Counter()
class_counts = defaultdict(Counter)

# ==========================================
# 3. SCAN ALL IMAGES
# ==========================================

print("Starting image quality audit...\n")

for split, root in DATASET_DIRS.items():

    for class_folder in sorted(root.iterdir()):

        if not class_folder.is_dir():
            continue

        class_name = class_folder.name

        for path in class_folder.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in EXTENSIONS:
                continue

            try:

                # Verify image integrity
                with Image.open(path) as img:

                    img.verify()

                # Reopen after verify
                with Image.open(path) as img:

                    width, height = img.size
                    image_format = img.format
                    image_mode = img.mode

                dimensions = (width, height)

                dimension_counts[dimensions] += 1
                format_counts[image_format] += 1
                mode_counts[image_mode] += 1
                class_counts[split][class_name] += 1

                records.append({
                    "split": split,
                    "class_name": class_name,
                    "filename": path.name,
                    "path": str(path),
                    "width": width,
                    "height": height,
                    "format": image_format,
                    "mode": image_mode
                })

            except Exception as error:

                corrupted_images.append({
                    "split": split,
                    "class_name": class_name,
                    "filename": path.name,
                    "path": str(path),
                    "error": str(error)
                })

# ==========================================
# 4. SUMMARY
# ==========================================

print("=" * 60)
print("IMAGE QUALITY AUDIT SUMMARY")
print("=" * 60)

print("\nSuccessfully read images:", len(records))
print("Corrupted/unreadable images:", len(corrupted_images))

print("\nIMAGE DIMENSIONS")
print("-" * 40)

for dimensions, count in dimension_counts.most_common():

    print(f"{dimensions[0]} x {dimensions[1]} : {count}")

print("\nIMAGE FORMATS")
print("-" * 40)

for image_format, count in format_counts.items():

    print(f"{image_format}: {count}")

print("\nIMAGE MODES")
print("-" * 40)

for mode, count in mode_counts.items():

    print(f"{mode}: {count}")

print("\nCLASS COUNTS")
print("-" * 40)

for split, counts in class_counts.items():

    print(f"\n{split}")

    for class_name, count in sorted(counts.items()):

        print(f"{class_name}: {count}")

# ==========================================
# 5. SAVE IMAGE INVENTORY
# ==========================================

inventory_path = OUTPUT_DIR / "image_inventory.csv"

with open(inventory_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "split",
            "class_name",
            "filename",
            "path",
            "width",
            "height",
            "format",
            "mode"
        ]
    )

    writer.writeheader()
    writer.writerows(records)

# ==========================================
# 6. SAVE CORRUPTED FILE REPORT
# ==========================================

corrupted_path = OUTPUT_DIR / "corrupted_images.csv"

with open(corrupted_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "split",
            "class_name",
            "filename",
            "path",
            "error"
        ]
    )

    writer.writeheader()
    writer.writerows(corrupted_images)

# ==========================================
# 7. FINAL
# ==========================================

print("\nReports saved:")
print(inventory_path)
print(corrupted_path)

print("\nImage quality audit completed.")
