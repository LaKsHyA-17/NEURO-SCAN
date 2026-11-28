
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


# ==========================================================
# PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = (
    PROJECT_ROOT
    / "Notebook"
    / "error_analysis_results"
    / "cross_split_near_duplicates.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "Notebook"
    / "error_analysis_results"
    / "distance2_pixel_similarity.csv"
)

IMAGE_SIZE = (256, 256)


# ==========================================================
# IMAGE PROCESSING
# ==========================================================

def load_image(path):
    image = Image.open(path).convert("L")
    image = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


def calculate_similarity(image1, image2):

    difference = np.abs(
        image1.astype(np.int16) - image2.astype(np.int16)
    )

    pixel_equality = np.mean(difference == 0) * 100

    mse = np.mean(
        (image1.astype(np.float32) -
         image2.astype(np.float32)) ** 2
    )

    ssim = structural_similarity(
        image1,
        image2,
        data_range=255
    )

    return pixel_equality, mse, ssim


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 60)
    print("PHASH DISTANCE-2 PIXEL SIMILARITY AUDIT")
    print("=" * 60)

    df = pd.read_csv(INPUT_CSV)

    # Only distance-2 pairs
    pairs = df[df["hamming_distance"] == 2].copy()

    print(f"Total candidate pairs: {len(df)}")
    print(f"Distance-2 pairs: {len(pairs)}")

    results = []

    for index, row in pairs.iterrows():

        path1 = Path(row["image_1"])
        path2 = Path(row["image_2"])

        try:

            image1 = load_image(path1)
            image2 = load_image(path2)

            pixel_eq, mse, ssim = calculate_similarity(
                image1, image2
            )

            results.append({
                "path_1": str(path1),
                "path_2": str(path2),
                "class_1": row["class_1"],
                "class_2": row["class_2"],
                "hamming_distance": row["hamming_distance"],
                "pixel_equality_percent": pixel_eq,
                "mse": mse,
                "ssim": ssim
            })

        except Exception as e:

            results.append({
                "path_1": str(path1),
                "path_2": str(path2),
                "class_1": row.get("class_1"),
                "class_2": row.get("class_2"),
                "hamming_distance": row["hamming_distance"],
                "pixel_equality_percent": np.nan,
                "mse": np.nan,
                "ssim": np.nan,
                "error": str(e)
            })

        if len(results) % 50 == 0:
            print(f"Processed: {len(results)}/{len(pairs)}")

    result_df = pd.DataFrame(results)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_CSV, index=False)

    # ======================================================
    # SUMMARY
    # ======================================================

    valid = result_df.dropna(subset=["ssim"])

    print("\n" + "=" * 60)
    print("DISTANCE-2 AUDIT SUMMARY")
    print("=" * 60)

    print(f"Pairs processed: {len(result_df)}")
    print(f"Successfully analyzed: {len(valid)}")
    print(f"Failed: {len(result_df) - len(valid)}")

    if not valid.empty:

        print("\nPixel Equality:")
        print(f"Mean: {valid['pixel_equality_percent'].mean():.2f}%")
        print(f"Maximum: {valid['pixel_equality_percent'].max():.2f}%")

        print("\nMSE:")
        print(f"Mean: {valid['mse'].mean():.2f}")
        print(f"Minimum: {valid['mse'].min():.2f}")

        print("\nSSIM:")
        print(f"Mean: {valid['ssim'].mean():.4f}")
        print(f"Maximum: {valid['ssim'].max():.4f}")
        print(f"SSIM >= 0.95: {(valid['ssim'] >= 0.95).sum()}")
        print(f"SSIM >= 0.99: {(valid['ssim'] >= 0.99).sum()}")

    print(f"\nReport saved to:\n{OUTPUT_CSV}")
    print("\nAudit complete.")


if __name__ == "__main__":
    main()

