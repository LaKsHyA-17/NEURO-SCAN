from pathlib import Path
import random
import matplotlib.pyplot as plt
from PIL import Image

# Automatically detect project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "Training"

classes = ["glioma", "meningioma", "pituitary", "notumor"]

# Create figure with better spacing
fig, axes = plt.subplots(
    nrows=4,
    ncols=4,
    figsize=(14, 12),
    constrained_layout=True
)

fig.suptitle(
    "Neuro Scan - Brain MRI Dataset Samples",
    fontsize=18,
    fontweight="bold"
)

for row, class_name in enumerate(classes):

    folder = DATASET_PATH / class_name

    images = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ] if folder.exists() else []

    if not images:
        print(f"No images found in {class_name}")
        continue

    selected_images = random.sample(images, min(4, len(images)))

    # Label each row
    axes[row, 0].set_ylabel(
        class_name.upper(),
        fontsize=11,
        fontweight="bold",
        labelpad=12
    )

    for col in range(4):

        ax = axes[row, col]
        ax.set_xticks([])
        ax.set_yticks([])

        # Remove borders
        for spine in ax.spines.values():
            spine.set_visible(False)

        if col < len(selected_images):

            try:
                img = Image.open(selected_images[col]).convert("RGB")

                ax.imshow(img)
                ax.set_title(
                    f"Sample {col + 1}",
                    fontsize=10,
                    pad=8
                )

            except Exception as e:
                ax.text(0.5, 0.5, "Image Error", ha="center", va="center")
                print(f"Error loading image: {e}")

        else:
            ax.axis("off")

plt.show()