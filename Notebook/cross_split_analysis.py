import pandas as pd
from pathlib import Path

# Define paths
results_dir = Path("Notebook") / "error_analysis_results"

input_file = results_dir / "near_duplicate_pairs.csv"
output_file = results_dir / "cross_split_near_duplicates.csv"

# Load near-duplicate pairs
df = pd.read_csv(input_file)

# Filter pairs where images belong to different splits
cross_split = df[df["split_1"] != df["split_2"]].copy()

# Save the filtered results
cross_split.to_csv(output_file, index=False)

# Summary
print("=" * 60)
print("CROSS-SPLIT NEAR-DUPLICATE ANALYSIS")
print("=" * 60)

print(f"Total near-duplicate pairs : {len(df)}")
print(f"Cross-split pairs         : {len(cross_split)}")
print(f"Training-Testing matches   : {len(cross_split)}")

print("\nClass combinations:")
print(cross_split.groupby(["class_1", "class_2"]).size())

print("\nHamming distance distribution:")
print(cross_split["hamming_distance"].value_counts().sort_index())

print(f"\nReport saved to: {output_file.resolve()}")