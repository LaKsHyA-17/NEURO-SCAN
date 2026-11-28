
import torch
import matplotlib.pyplot as plt
import pandas as pd
import math

from PIL import Image
from pathlib import Path
from collections import defaultdict

from cnn_model import BrainTumorCNN
from prepare_data import test_loader

# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

MODEL_PATH = "best_brain_tumor_cnn.pth"

OUTPUT_DIR = Path("error_analysis_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# Number of MRI images per gallery page
IMAGES_PER_PAGE = 16

# ==========================================
# 2. VERIFY DATA ORDER
# ==========================================

dataset = test_loader.dataset

if not hasattr(dataset, "images"):
    raise AttributeError("Dataset does not contain an images attribute.")

if not hasattr(test_loader, "sampler"):
    raise AttributeError("Test loader sampler could not be verified.")

print("Test sampler:", type(test_loader.sampler).__name__)

# Prevent incorrect matching between predictions and filenames
if type(test_loader.sampler).__name__ != "SequentialSampler":
    raise RuntimeError(
        "Test loader is not sequential. "
        "Cannot safely match predictions with image paths."
    )

# ==========================================
# 3. LOAD BASELINE MODEL
# ==========================================

model = BrainTumorCNN(num_classes=4).to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.eval()

print("\nBaseline model loaded successfully!")
print("Device:", DEVICE)

# ==========================================
# 4. RUN PREDICTIONS
# ==========================================

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.tolist())

print("\nTotal predictions:", len(all_predictions))
print("Total labels:", len(all_labels))
print("Dataset records:", len(dataset.images))

# ==========================================
# 5. VERIFY DATA ALIGNMENT
# ==========================================

if not (
    len(all_predictions)
    == len(all_labels)
    == len(dataset.images)
):
    raise RuntimeError(
        "Mismatch between predictions, labels and dataset records!"
    )

# ==========================================
# 6. IDENTIFY MISCLASSIFIED IMAGES
# ==========================================

misclassified = []

for i in range(len(all_labels)):

    if all_labels[i] != all_predictions[i]:

        image_path, actual_label = dataset.images[i]

        predicted_label = all_predictions[i]

        misclassified.append({
            "index": i,
            "filename": Path(image_path).name,
            "image_path": str(image_path),
            "actual_label": CLASS_NAMES[actual_label],
            "predicted_label": CLASS_NAMES[predicted_label],
            "actual_id": actual_label,
            "predicted_id": predicted_label
        })

print("\nTotal misclassified images:", len(misclassified))

# ==========================================
# 7. SAVE CSV
# ==========================================

df = pd.DataFrame(misclassified)

csv_path = OUTPUT_DIR / "misclassified_images.csv"

df.to_csv(csv_path, index=False)

print("\nCSV saved:", csv_path)

# ==========================================
# 8. GROUP ERRORS
# ==========================================

error_groups = defaultdict(list)

for item in misclassified:

    key = (
        item["actual_label"],
        item["predicted_label"]
    )

    error_groups[key].append(item)

print("\nERROR GROUP SUMMARY")
print("=" * 50)

for key, items in sorted(
    error_groups.items(),
    key=lambda x: len(x[1]),
    reverse=True
):

    print(f"{key[0]} -> {key[1]}: {len(items)} images")

# ==========================================
# 9. CREATE GALLERY PAGES
# ==========================================

def create_gallery(items, actual_name, predicted_name):

    if len(items) == 0:
        print(f"No images found for {actual_name} -> {predicted_name}")
        return

    total_pages = math.ceil(len(items) / IMAGES_PER_PAGE)

    for page in range(total_pages):

        start = page * IMAGES_PER_PAGE
        end = start + IMAGES_PER_PAGE

        page_items = items[start:end]

        fig, axes = plt.subplots(
            4, 4,
            figsize=(16, 13)
        )

        axes = axes.flatten()

        for ax, item in zip(axes, page_items):

            try:

                image = Image.open(item["image_path"]).convert("RGB")

                ax.imshow(image)

                ax.set_title(
                    f"Actual: {item['actual_label']}\n"
                    f"Predicted: {item['predicted_label']}\n"
                    f"{item['filename']}",
                    fontsize=8
                )

                ax.axis("off")

            except Exception as e:

                ax.text(
                    0.5, 0.5,
                    f"Image error\n{e}",
                    ha="center",
                    va="center"
                )

                ax.axis("off")

        # Hide unused subplots
        for ax in axes[len(page_items):]:
            ax.axis("off")

        fig.suptitle(
            f"{actual_name} incorrectly predicted as {predicted_name}\n"
            f"Page {page + 1}/{total_pages}",
            fontsize=16
        )

        fig.tight_layout()

        filename = (
            f"{actual_name.lower().replace(' ', '_')}_as_"
            f"{predicted_name.lower().replace(' ', '_')}_"
            f"page_{page + 1}.png"
        )

        save_path = OUTPUT_DIR / filename

        plt.savefig(
            save_path,
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Gallery saved:", save_path)

# ==========================================
# 10. PRIORITY ERROR GROUPS
# ==========================================

PRIORITY_GROUPS = [
    ("Glioma", "No Tumor"),
    ("Glioma", "Meningioma"),
    ("Meningioma", "No Tumor")
]

for actual_name, predicted_name in PRIORITY_GROUPS:

    items = error_groups.get(
        (actual_name, predicted_name),
        []
    )

    print(
        f"\nCreating gallery: {actual_name} -> "
        f"{predicted_name} ({len(items)} images)"
    )

    create_gallery(
        items,
        actual_name,
        predicted_name
    )

# ==========================================
# 11. COMPLETION
# ==========================================

print("\n" + "=" * 50)
print("ERROR ANALYSIS COMPLETED")
print("=" * 50)

print("Results folder:", OUTPUT_DIR.resolve())
print("Misclassified images:", len(misclassified))
print("CSV file:", csv_path.resolve())
