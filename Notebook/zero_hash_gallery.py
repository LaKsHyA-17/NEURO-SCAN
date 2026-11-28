from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / "error_analysis_results" / "zero_hash_pixel_similarity.csv"

# Show 6 pairs per page
PAIRS_PER_PAGE = 6

# --------------------------------------------------
# LOAD RESULTS
# --------------------------------------------------

df = pd.read_csv(CSV_PATH)

# Select pixel-identical pairs
confirmed = df[
    (df["pixel_equality_percent"] == 100) &
    (df["mse"] == 0) &
    (df["ssim"] == 1.0)
].copy()

# Remove repeated pair records
confirmed = confirmed.drop_duplicates(subset=["path_1", "path_2"])

print("=" * 60)
print("PIXEL-IDENTICAL CROSS-SPLIT IMAGE GALLERY")
print("=" * 60)

print(f"Pixel-identical pairs found: {len(confirmed)}")

# --------------------------------------------------
# PAGINATION
# --------------------------------------------------

page = 0

while True:

    start = page * PAIRS_PER_PAGE
    end = start + PAIRS_PER_PAGE

    batch = confirmed.iloc[start:end]

    if batch.empty:
        print("\nNo more pairs to display.")
        break

    fig, axes = plt.subplots(
        len(batch), 2,
        figsize=(10, 4 * len(batch))
    )

    if len(batch) == 1:
        axes = [axes]

    print(f"\nDisplaying pairs {start + 1} to {start + len(batch)}")

    for row_index, (_, row) in enumerate(batch.iterrows()):

        path1 = Path(row["path_1"])
        path2 = Path(row["path_2"])

        img1 = Image.open(path1).convert("RGB")
        img2 = Image.open(path2).convert("RGB")

        axes[row_index][0].imshow(img1)
        axes[row_index][0].set_title(
            f"TRAINING | {path1.name}"
        )
        axes[row_index][0].axis("off")

        axes[row_index][1].imshow(img2)
        axes[row_index][1].set_title(
            f"TESTING | {path2.name}"
        )
        axes[row_index][1].axis("off")

    plt.tight_layout()
    plt.show()

    remaining = len(confirmed) - end

    if remaining <= 0:
        print("\nAll selected pairs displayed.")
        break

    choice = input(
        f"\n{remaining} pairs remaining. "
        "Press Enter for next 6 or type q to quit: "
    )

    if choice.lower() == "q":
        break

    page += 1

print("\nGallery inspection completed.")
