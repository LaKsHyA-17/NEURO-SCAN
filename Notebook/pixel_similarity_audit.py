from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


# ==========================================================
# PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = PROJECT_ROOT / "Notebook" / "error_analysis_results" / "cross_split_near_duplicates.csv"

OUTPUT_CSV = PROJECT_ROOT / "Notebook" / "error_analysis_results" / "zero_hash_pixel_similarity.csv"

IMAGE_SIZE = (256, 256)


# ==========================================================
# IMAGE PROCESSING
# ==========================================================

def load_image(path):
    """
    Load MRI image, convert to grayscale,
    resize to 256x256 and return a NumPy array.
    """

    image = Image.open(path).convert("L")
    image = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)

    return np.asarray(image, dtype=np.uint8)


def calculate_similarity(image1, image2):
    """
    Calculate:
    1. Pixel equality percentage
    2. Mean Squared Error (MSE)
    3. Structural Similarity Index (SSIM)
    """

    # Pixel-wise absolute difference
    difference = np.abs(
        image1.astype(np.int16) - image2.astype(np.int16)
    )

    # Percentage of exactly matching pixels
    pixel_equality = np.mean(difference == 0) * 100

    # Mean Squared Error
    mse = np.mean(
        (image1.astype(np.float32) - image2.astype(np.float32)) ** 2
    )

    # Structural Similarity
    ssim = structural_similarity(
        image1,
        image2,
        data_range=255
    )

    return pixel_equality, mse, ssim


# ==========================================================
# MAIN AUDIT
# ==========================================================

def main():

    print("=" * 60)
    print("ZERO-HASH PIXEL SIMILARITY AUDIT")
    print("=" * 60)

    # Read pair report
    df = pd.read_csv(INPUT_CSV)

    # Keep only distance 0 pairs
    zero_pairs = df[df["hamming_distance"] == 0].copy()

    print(f"\nTotal candidate pairs: {len(df)}")
    print(f"Zero-distance pairs: {len(zero_pairs)}")

    results = []

    for index, row in zero_pairs.iterrows():

        path1 = Path(row["image_1"])
        path2 = Path(row["image_2"])

        try:

            image1 = load_image(path1)
            image2 = load_image(path2)

            pixel_eq, mse, ssim = calculate_similarity(
                image1,
                image2
            )

            results.append({
                "path_1": str(path1),
                "path_2": str(path2),
                "hamming_distance": row["hamming_distance"],
                "pixel_equality_percent": pixel_eq,
                "mse": mse,
                "ssim": ssim
            })

        except Exception as e:

            results.append({
                "path_1": str(path1),
                "path_2": str(path2),
                "hamming_distance": row["hamming_distance"],
                "pixel_equality_percent": np.nan,
                "mse": np.nan,
                "ssim": np.nan,
                "error": str(e)
            })

        if len(results) % 50 == 0:
            print(f"Processed: {len(results)}/{len(zero_pairs)}")

    # Convert results to DataFrame
    result_df = pd.DataFrame(results)

    # Create output directory if needed
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Save report
    result_df.to_csv(OUTPUT_CSV, index=False)

    # ======================================================
    # SUMMARY
    # ======================================================

    valid = result_df.dropna(subset=["ssim"])

    print("\n" + "=" * 60)
    print("AUDIT SUMMARY")
    print("=" * 60)

    print(f"Pairs processed: {len(result_df)}")
    print(f"Successfully analyzed: {len(valid)}")
    print(f"Failed: {len(result_df) - len(valid)}")

    if len(valid) > 0:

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