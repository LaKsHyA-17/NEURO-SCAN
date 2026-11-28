
from pathlib import Path
from PIL import Image
import imagehash
import csv
from collections import defaultdict
import time

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "raw"

OUTPUT_DIR = Path(__file__).resolve().parent / "error_analysis_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HAMMING_THRESHOLD = 5

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ==========================================
# SCAN DATASET
# ==========================================

records = []

print("Scanning dataset for near-duplicate images...")

for split in ["Training", "Testing"]:
    split_dir = DATA_ROOT / split

    if not split_dir.exists():
        print(f"WARNING: Folder not found: {split_dir}")
        continue

    for class_dir in split_dir.iterdir():
        if not class_dir.is_dir():
            continue

        for img_path in class_dir.iterdir():
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                with Image.open(img_path) as img:
                    img = img.convert("RGB")
                    phash = imagehash.phash(img)

                    records.append({
                        "split": split,
                        "class_name": class_dir.name,
                        "path": str(img_path),
                        "hash": str(phash),
                        "hash_int": int(str(phash), 16)
                    })

            except Exception as e:
                print(f"Skipped: {img_path} | {e}")

print(f"\nImages scanned: {len(records)}")

# ==========================================
# UNION-FIND STRUCTURE
# ==========================================

parent = list(range(len(records)))

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    root_a = find(a)
    root_b = find(b)

    if root_a != root_b:
        parent[root_b] = root_a

# ==========================================
# COMPARE PERCEPTUAL HASHES
# ==========================================

print("\nComparing image hashes...")
print("This may take some time on CPU.")

start_time = time.time()
similar_pairs = []

total = len(records)
comparisons = 0

for i in range(total):

    hash_i = records[i]["hash_int"]

    for j in range(i + 1, total):

        hash_j = records[j]["hash_int"]

        distance = (hash_i ^ hash_j).bit_count()
        comparisons += 1

        if distance <= HAMMING_THRESHOLD:

            union(i, j)

            similar_pairs.append({
                "image_1": records[i]["path"],
                "split_1": records[i]["split"],
                "class_1": records[i]["class_name"],
                "image_2": records[j]["path"],
                "split_2": records[j]["split"],
                "class_2": records[j]["class_name"],
                "hamming_distance": distance
            })

    if (i + 1) % 500 == 0:
        print(f"Processed {i + 1}/{total} images")

elapsed = time.time() - start_time

print(f"\nComparison completed in {elapsed:.2f} seconds")
print(f"Total comparisons: {comparisons}")
print(f"Similar pairs found: {len(similar_pairs)}")

# ==========================================
# SAVE SIMILAR PAIRS REPORT
# ==========================================

pairs_file = OUTPUT_DIR / "near_duplicate_pairs.csv"

with open(pairs_file, "w", newline="", encoding="utf-8") as f:

    if similar_pairs:
        writer = csv.DictWriter(
            f,
            fieldnames=similar_pairs[0].keys()
        )
        writer.writeheader()
        writer.writerows(similar_pairs)

print(f"\nPair report saved: {pairs_file}")

# ==========================================
# GROUP CONNECTED IMAGES
# ==========================================

groups = defaultdict(list)

for i in range(total):
    groups[find(i)].append(i)

duplicate_groups = [
    members for members in groups.values()
    if len(members) > 1
]

# ==========================================
# SAVE GROUP REPORT
# ==========================================

group_records = []

for group_number, members in enumerate(duplicate_groups, start=1):

    for index in members:

        record = records[index]

        group_records.append({
            "group_id": group_number,
            "split": record["split"],
            "class_name": record["class_name"],
            "image_path": record["path"],
            "phash": record["hash"]
        })

groups_file = OUTPUT_DIR / "near_duplicate_groups.csv"

with open(groups_file, "w", newline="", encoding="utf-8") as f:

    if group_records:
        writer = csv.DictWriter(
            f,
            fieldnames=group_records[0].keys()
        )
        writer.writeheader()
        writer.writerows(group_records)

# ==========================================
# SUMMARY
# ==========================================

cross_split_groups = 0
cross_class_groups = 0

for group in duplicate_groups:

    splits = {records[i]["split"] for i in group}
    classes = {records[i]["class_name"] for i in group}

    if len(splits) > 1:
        cross_split_groups += 1

    if len(classes) > 1:
        cross_class_groups += 1

total_grouped_images = sum(len(g) for g in duplicate_groups)
extra_copies = sum(len(g) - 1 for g in duplicate_groups)

print("\n" + "=" * 55)
print("NEAR-DUPLICATE AUDIT SUMMARY")
print("=" * 55)

print(f"Images scanned             : {total}")
print(f"Hamming distance threshold : {HAMMING_THRESHOLD}")
print(f"Similar image pairs       : {len(similar_pairs)}")
print(f"Near-duplicate groups     : {len(duplicate_groups)}")
print(f"Images in groups         : {total_grouped_images}")
print(f"Extra copies            : {extra_copies}")
print(f"Cross-split groups       : {cross_split_groups}")
print(f"Cross-class groups       : {cross_class_groups}")

print("\nReports saved:")
print(f"1. {pairs_file}")
print(f"2. {groups_file}")

print("\nNear-duplicate audit completed successfully!")
