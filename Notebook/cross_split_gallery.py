import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "error_analysis_results"

csv_file = RESULTS_DIR / "cross_split_near_duplicates.csv"

df = pd.read_csv(csv_file)

# Select 6 random pairs for easier visual inspection
sample = df.sample(
    n=min(6, len(df)),
    random_state=42
).reset_index(drop=True)

fig, axes = plt.subplots(
    len(sample), 2,
    figsize=(12, 5 * len(sample))
)

if len(sample) == 1:
    axes = [axes]

for i, row in sample.iterrows():

    img1 = Image.open(row["image_1"]).convert("RGB")
    img2 = Image.open(row["image_2"]).convert("RGB")

    axes[i][0].imshow(img1)
    axes[i][0].set_title(
        f"TRAIN | {row['class_1']}",
        fontsize=12
    )
    axes[i][0].axis("off")

    axes[i][1].imshow(img2)
    axes[i][1].set_title(
        f"TEST | {row['class_2']}",
        fontsize=12
    )
    axes[i][1].axis("off")

    fig.text(
        0.5,
        1 - (i + 0.5) / len(sample),
        f"Pair {i+1} | Hamming Distance: {row['hamming_distance']}",
        ha="center",
        fontsize=11
    )

plt.tight_layout()

output_file = RESULTS_DIR / "cross_split_gallery_6.png"

plt.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print(f"Gallery saved: {output_file}")
print(f"Pairs displayed: {len(sample)}")
