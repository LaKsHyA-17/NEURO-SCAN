import hashlib, shutil
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
import imagehash
from skimage.metrics import structural_similarity as ssim
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(r"C:\Users\laksh_suhwwir\OneDrive\Desktop\LSN\#Neuro Scan#")
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "leakage_resistant_v1"
EXTS = {".jpg", ".jpeg", ".png"}

rows = []
for split in ["Training", "Testing"]:
    for p in (RAW / split).rglob("*"):
        if p.suffix.lower() in EXTS:
            rows.append((str(p), p.parent.name, split))
df = pd.DataFrame(rows, columns=["path", "label", "orig_split"])

def load_gray(path, size=256):
    return np.asarray(Image.open(path).convert("L").resize((size, size)), dtype=np.uint8)

grays, bits, sha = [], [], []
for path in df.path:
    g = load_gray(path)
    grays.append(g)
    sha.append(hashlib.sha1(g.tobytes()).hexdigest())
    h = imagehash.phash(Image.fromarray(g))
    bits.append(h.hash.flatten().astype(np.uint8))
bits = np.array(bits)
n = len(df)

parent = list(range(n))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

# exact matches
first = {}
for i, s in enumerate(sha):
    if s in first: union(first[s], i)
    else: first[s] = i

# near matches verified by SSIM
links = 0
for i in range(n):
    d = (bits[i] != bits[i+1:]).sum(1)
    for j in np.where(d <= 2)[0] + i + 1:
        if find(i) == find(j): continue
        if ssim(grays[i], grays[j]) >= 0.95:
            union(i, j); links += 1

df["group"] = [find(i) for i in range(n)]

# flag groups with mixed labels
nl = df.groupby("group").label.nunique()
bad = nl[nl > 1].index
df["excluded_mixed_label"] = df.group.isin(bad)
keep = df[~df.excluded_mixed_label].reset_index(drop=True)

# group-aware stratified split (~14% test, ~14% val, ~72% train)
sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
keep["split"] = "train"
for k, (_, idx) in enumerate(sgkf.split(keep, keep.label, keep.group)):
    if k == 0: keep.loc[idx, "split"] = "test"
    elif k == 1: keep.loc[idx, "split"] = "validation"

# verify no group crosses splits
assert (keep.groupby("group").split.nunique() == 1).all()

for _, r in keep.iterrows():
    dst = OUT / r.split / r.label
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(r.path, dst / Path(r.path).name)

OUT.mkdir(parents=True, exist_ok=True)
keep.to_csv(OUT / "manifest.csv", index=False)
df[df.excluded_mixed_label].to_csv(OUT / "excluded_mixed_label.csv", index=False)
print("Total:", n, "| SSIM-verified links:", links, "| groups:", df.group.nunique())
print("Mixed-label groups excluded:", len(bad))
print(keep.groupby(["split", "label"]).size().unstack())