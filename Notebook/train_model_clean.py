import copy, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix
from cnn_model import BrainTumorCNN  # same architecture as the baseline

ROOT = Path(r"C:\Users\laksh_suhwwir\OneDrive\Desktop\LSN\#Neuro Scan#")
DATA = ROOT / "data" / "processed" / "leakage_resistant_v1"
OUT = ROOT / "results" / "baseline_clean"
OUT.mkdir(parents=True, exist_ok=True)
MODEL_PATH = ROOT / "models" / "baseline_clean.pth"
MODEL_PATH.parent.mkdir(exist_ok=True)

torch.manual_seed(42)
device = torch.device("cpu")

# CHECK: copy the transform from your original train_model.py if it differs
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

train_ds = datasets.ImageFolder(DATA / "train", tf)
val_ds = datasets.ImageFolder(DATA / "validation", tf)
test_ds = datasets.ImageFolder(DATA / "test", tf)
classes = train_ds.classes
print("Classes:", classes)

train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=32)
test_dl = DataLoader(test_ds, batch_size=32)

model = BrainTumorCNN().to(device)
crit = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.001)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3)

def run(dl, train=False):
    model.train(train)
    loss_sum, correct, n = 0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = crit(out, y)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return loss_sum / n, correct / n

best, best_w, wait, hist = 1e9, None, 0, []
for ep in range(50):
    t = time.time()
    tl, ta = run(train_dl, True)
    vl, va = run(val_dl)
    sched.step(vl)
    hist.append([ep+1, tl, ta, vl, va])
    print(f"Ep {ep+1} train {tl:.3f}/{ta:.3f} val {vl:.3f}/{va:.3f} ({time.time()-t:.0f}s)")
    if vl < best:
        best, best_w, wait = vl, copy.deepcopy(model.state_dict()), 0
    else:
        wait += 1
        if wait >= 7:
            print("Early stopping"); break

model.load_state_dict(best_w)
torch.save(best_w, MODEL_PATH)
pd.DataFrame(hist, columns=["epoch","train_loss","train_acc","val_loss","val_acc"]).to_csv(OUT/"history.csv", index=False)

# FINAL TEST: run once only
model.eval(); preds, labels = [], []
with torch.no_grad():
    for x, y in test_dl:
        preds += model(x).argmax(1).tolist(); labels += y.tolist()

report = classification_report(labels, preds, target_names=classes, digits=4)
cm = confusion_matrix(labels, preds)
print(report); print(cm)
(OUT/"classification_report.txt").write_text(report)
pd.DataFrame(cm, index=classes, columns=classes).to_csv(OUT/"confusion_matrix.csv")

plt.figure(figsize=(6,5)); plt.imshow(cm, cmap="Blues"); plt.colorbar()
plt.xticks(range(4), classes, rotation=30); plt.yticks(range(4), classes)
for i in range(4):
    for j in range(4):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout()
plt.savefig(OUT/"confusion_matrix.png", dpi=150)