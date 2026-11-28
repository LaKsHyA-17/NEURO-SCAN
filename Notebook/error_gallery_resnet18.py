from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "resnet18_clean"
PRED_CSV = OUT / "test_predictions.csv"
PER_PAGE, COLS = 8, 4

df = pd.read_csv(PRED_CSV)
df["correct"] = df["true"] == df["pred"]

print(f"Test images: {len(df)} | correct: {df.correct.sum()} | wrong: {(~df.correct).sum()}")
print(f"Mean confidence when correct: {df[df.correct].confidence.mean():.3f}")
print(f"Mean confidence when wrong:   {df[~df.correct].confidence.mean():.3f}")

err = df[~df.correct].sort_values("confidence", ascending=False).reset_index(drop=True)
err.insert(0, "rank", err.index + 1)
err["tumor_missed"] = (err["true"] != "notumor") & (err["pred"] == "notumor")
err["false_alarm"] = (err["true"] == "notumor") & (err["pred"] != "notumor")
err["review_note"] = ""  # fill in by hand: e.g. ambiguous / possible mislabel / real miss
err.to_csv(OUT / "misclassified.csv", index=False)

print("\nError pairs (true -> pred):")
print(err.groupby(["true", "pred"]).size().sort_values(ascending=False).to_string())
print(f"\nTumor predicted as No Tumor: {int(err.tumor_missed.sum())}")
print(f"High-confidence errors (>= 0.90): {(err.confidence >= 0.90).sum()}")

pages = (len(err) + PER_PAGE - 1) // PER_PAGE
rows = PER_PAGE // COLS
for pg in range(pages):
    chunk = err.iloc[pg * PER_PAGE:(pg + 1) * PER_PAGE]
    fig, axes = plt.subplots(rows, COLS, figsize=(20, 6 * rows))
    axes = axes.flatten()
    for ax in axes:
        ax.axis("off")
    for ax, (_, r) in zip(axes, chunk.iterrows()):
        ax.imshow(Image.open(r["path"]).convert("L"), cmap="gray")
        color = "red" if r["tumor_missed"] else "black"
        ax.set_title(
            f"#{r['rank']}  {Path(r['path']).name}\n"
            f"true: {r['true']}  |  pred: {r['pred']} ({r['confidence']:.1%})",
            fontsize=11, color=color,
        )
    fig.suptitle("Misclassified test images, most confident first (red = tumor predicted as No Tumor)", fontsize=14)
    fig.tight_layout()
    path = OUT / f"error_gallery_page{pg + 1}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("Saved", path)