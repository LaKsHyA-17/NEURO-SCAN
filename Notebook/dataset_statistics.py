from pathlib import Path
import matplotlib.pyplot as plt

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset paths
TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "Training"
TEST_PATH = PROJECT_ROOT / "data" / "raw" / "Testing"

classes = ["glioma", "meningioma", "pituitary", "notumor"]

train_counts = []
test_counts = []

# Count training images
for class_name in classes:
    folder = TRAIN_PATH / class_name

    count = len([
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]) if folder.exists() else 0

    train_counts.append(count)

# Count testing images
for class_name in classes:
    folder = TEST_PATH / class_name

    count = len([
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]) if folder.exists() else 0

    test_counts.append(count)

# Print statistics
print("\n========== DATASET STATISTICS ==========\n")

for i, class_name in enumerate(classes):
    print(f"{class_name.capitalize():15} | Training: {train_counts[i]:5} | Testing: {test_counts[i]:5}")

print("\nTotal Training Images:", sum(train_counts))
print("Total Testing Images:", sum(test_counts))

# Plot class distribution
plt.figure(figsize=(10, 6))

plt.bar(classes, train_counts, label="Training")
plt.bar(classes, test_counts, label="Testing")

plt.xlabel("Brain Tumor Classes")
plt.ylabel("Number of Images")
plt.title("Neuro Scan - Dataset Class Distribution")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()