import copy
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parent.parent

# Find the leakage-safe split folder automatically (the one that has train/validation/test)
candidates = [p for p in (ROOT / "data" / "processed").glob("leakage*")
              if (p / "train").is_dir() and (p / "validation").is_dir() and (p / "test").is_dir()]
if not candidates:
    raise SystemExit("No folder like data/processed/leakage*/ with train, validation and test was found.")
DATA = candidates[0]
print("Using data folder:", DATA)

OUT = ROOT / "results" / "resnet18_clean"
MODEL_PATH = ROOT / "models" / "resnet18_clean.pth"
OUT.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
BATCH = 32

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def run_epoch(model, loader, loss_fn, opt=None):
    train = opt is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def main():
    train_ds = datasets.ImageFolder(DATA / "train", train_tf)
    val_ds = datasets.ImageFolder(DATA / "validation", eval_tf)
    test_ds = datasets.ImageFolder(DATA / "test", eval_tf)
    classes = train_ds.classes
    print("Classes:", classes)
    print("Images - train:", len(train_ds), "val:", len(val_ds), "test:", len(test_ds))

    train_dl = DataLoader(train_ds, BATCH, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, BATCH, num_workers=0)
    test_dl = DataLoader(test_ds, BATCH, num_workers=0)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, len(classes)))
    loss_fn = nn.CrossEntropyLoss()

    best, best_w, hist = float("inf"), copy.deepcopy(model.state_dict()), []

    def phase(name, epochs, lr, params, patience):
        nonlocal best, best_w
        opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
        wait = 0
        for ep in range(epochs):
            t = time.time()
            tl, ta = run_epoch(model, train_dl, loss_fn, opt)
            vl, va = run_epoch(model, val_dl, loss_fn)
            sched.step(vl)
            hist.append([name, ep + 1, tl, ta, vl, va])
            print(f"{name} Ep {ep+1} train {tl:.3f}/{ta:.3f} val {vl:.3f}/{va:.3f} ({time.time()-t:.0f}s)")
            if vl < best:
                best, best_w, wait = vl, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= patience:
                    print("Early stopping")
                    break

    # Phase 1: train only the new classifier head
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    phase("head", 5, 1e-3, model.fc.parameters(), patience=3)

    # Phase 2: also fine-tune the last residual block (layer4)
    model.load_state_dict(best_w)
    for p in model.layer4.parameters():
        p.requires_grad = True
    params = list(model.layer4.parameters()) + list(model.fc.parameters())
    phase("finetune", 20, 1e-4, params, patience=5)

    model.load_state_dict(best_w)
    torch.save(best_w, MODEL_PATH)
    pd.DataFrame(hist, columns=["phase", "epoch", "train_loss", "train_acc", "val_loss", "val_acc"]).to_csv(
        OUT / "history.csv", index=False)

    # FINAL TEST: run once only
    model.eval()
    preds, labels, confs = [], [], []
    with torch.no_grad():
        for x, y in test_dl:
            prob = torch.softmax(model(x), 1)
            conf, pred = prob.max(1)
            preds += pred.tolist()
            labels += y.tolist()
            confs += conf.tolist()

    report = classification_report(labels, preds, target_names=classes, digits=4)
    cm = confusion_matrix(labels, preds)
    print(report)
    print(cm)
    (OUT / "classification_report.txt").write_text(report)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(OUT / "confusion_matrix.csv")
    pd.DataFrame({
        "path": [s[0] for s in test_ds.samples],
        "true": [classes[i] for i in labels],
        "pred": [classes[i] for i in preds],
        "confidence": confs,
    }).to_csv(OUT / "test_predictions.csv", index=False)


if __name__ == "__main__":
    main() 