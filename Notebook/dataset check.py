from pathlib import Path
from PIL import Image

DATASET_PATH = Path("data/raw")

classes = ["glioma", "meningioma", "pituitary", "notumor"]
splits = ["Training", "Testing"]

total_images = 0
corrupted_images = []

print("=" * 50)
print("NEURO SCAN - DATASET VALIDATION")
print("=" * 50)

for split in splits:
    print(f"\n{split} Dataset")
    print("-" * 30)

    for class_name in classes:
        folder = DATASET_PATH / split / class_name

        files = [
            file for file in folder.rglob("*")
            if file.is_file()
        ]

        valid_count = 0

        for file in files:
            try:
                with Image.open(file) as img:
                    img.verify()
                valid_count += 1

            except Exception:
                corrupted_images.append(str(file))

        total_images += valid_count

        print(f"{class_name:12} : {valid_count} valid images")

print("\n" + "=" * 50)
print(f"Total valid images: {total_images}")
print(f"Corrupted images: {len(corrupted_images)}")

if corrupted_images:
    print("\nCorrupted files:")
    for file in corrupted_images:
        print(file)
else:
    print("\nAll images passed validation!")

print("=" * 50)
