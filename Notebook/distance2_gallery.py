
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_PATH = (
    PROJECT_ROOT
    / "Notebook"
    / "error_analysis_results"
    / "distance2_pixel_similarity.csv"
)

# =========================================================
# CONFIGURATION
# =========================================================

TOP_N = 6

FIG_WIDTH = 20
FIG_HEIGHT = 24

# =========================================================
# LOAD REPORT
# =========================================================

if not REPORT_PATH.exists():
    raise FileNotFoundError(f"Report not found:\n{REPORT_PATH}")

df = pd.read_csv(REPORT_PATH)

# Sort highest SSIM first
df = df.sort_values("ssim", ascending=False).head(TOP_N)

print("=" * 80)
print("DISTANCE-2 MRI NEAR-DUPLICATE VISUAL GALLERY")
print("=" * 80)
print(f"Report loaded       : {REPORT_PATH}")
print(f"Pairs displayed     : {len(df)}")
print("Sorting             : SSIM descending")

# =========================================================
# FIGURE
# =========================================================

fig, axes = plt.subplots(
    nrows=len(df),
    ncols=2,
    figsize=(FIG_WIDTH, FIG_HEIGHT)
)

fig.suptitle(
    "Distance-2 MRI Near-Duplicate Comparison",
    fontsize=20,
    fontweight="bold",
    y=0.995
)

# Handle single-row case
if len(df) == 1:
    axes = axes.reshape(1, 2)

# =========================================================
# DISPLAY PAIRS
# =========================================================

for row_idx, (_, row) in enumerate(df.iterrows()):

    ax_train = axes[row_idx, 0]
    ax_test = axes[row_idx, 1]

    # -----------------------------------------------------
    # IMAGE PATHS
    # -----------------------------------------------------

    train_path = Path(row["path_1"])
    test_path = Path(row["path_2"])

    # -----------------------------------------------------
    # LOAD IMAGES
    # -----------------------------------------------------

    try:
        train_img = Image.open(train_path).convert("RGB")
        test_img = Image.open(test_path).convert("RGB")

    except Exception as e:
        print(f"\nImage loading error at pair {row_idx + 1}: {e}")
        ax_train.text(
            0.5, 0.5,
            "Training image unavailable",
            ha="center",
            va="center"
        )

        ax_test.text(
            0.5, 0.5,
            "Testing image unavailable",
            ha="center",
            va="center"
        )

        continue

    # -----------------------------------------------------
    # TRAINING IMAGE
    # -----------------------------------------------------

    ax_train.imshow(train_img, cmap="gray")

    ax_train.set_title(
        f"TRAINING\n"
        f"{train_path.name}\n"
        f"Class: {row['class_1']}",
        fontsize=10,
        pad=10
    )

    ax_train.axis("off")

    # -----------------------------------------------------
    # TESTING IMAGE
    # -----------------------------------------------------

    ax_test.imshow(test_img, cmap="gray")

    ax_test.set_title(
        f"TESTING\n"
        f"{test_path.name}\n"
        f"Class: {row['class_2']}",
        fontsize=10,
        pad=10
    )

    ax_test.axis("off")

    # -----------------------------------------------------
    # METRICS
    # -----------------------------------------------------

    metrics_text = (
        f"PAIR {row_idx + 1}\n\n"
        f"SSIM: {row['ssim']:.4f}\n"
        f"Pixel Equality: {row['pixel_equality_percent']:.2f}%\n"
        f"Hamming Distance: {row['hamming_distance']}\n"
        f"MSE: {row['mse']:.2f}"
    )

    fig.text(
        0.5,
        0.88 - row_idx * 0.14,
        metrics_text,
        ha="center",
        va="center",
        fontsize=10,
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            edgecolor="gray"
        )
    )

# =========================================================
# LAYOUT
# =========================================================

plt.tight_layout(pad=2.0)

# =========================================================
# SHOW
# =========================================================

plt.show()
