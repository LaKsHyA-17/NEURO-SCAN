from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "resnet18_clean"
MODEL_PATH = ROOT / "models" / "resnet18_clean.pth"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# Same architecture as training
model = models.resnet18(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, len(CLASSES)))
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

acts, grads = [], []


def fwd_hook(module, inp, out):
    acts.append(out)
    out.register_hook(lambda g: grads.append(g))


model.layer4[-1].register_forward_hook(fwd_hook)


def gradcam(path):
    """Heatmap for the class the model predicted, plus that class and its confidence."""
    acts.clear()
    grads.clear()
    img = Image.open(path).convert("RGB")
    x = tf(img).unsqueeze(0)
    model.zero_grad()
    logits = model(x)
    prob = torch.softmax(logits, 1)[0]
    cls = int(prob.argmax())
    logits[0, cls].backward()
    a, g = acts[0].detach(), grads[0].detach()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    gray = np.array(img.resize((224, 224)).convert("L"))
    return gray, cam, CLASSES[cls], float(prob[cls])


def make_figure(rows_df, title, filename):
    fig, axes = plt.subplots(4, 4, figsize=(16, 17))
    for ax in axes.flatten():
        ax.axis("off")
    for i, (_, r) in enumerate(rows_df.iterrows()):
        row, col = i // 2, (i % 2) * 2
        gray, cam, pred, conf = gradcam(r["path"])
        axes[row, col].imshow(gray, cmap="gray")
        axes[row, col].set_title(Path(r["path"]).name, fontsize=9)
        axes[row, col + 1].imshow(gray, cmap="gray")
        axes[row, col + 1].imshow(cam, cmap="jet", alpha=0.4)
        axes[row, col + 1].set_title(f"true: {r['true']} | pred: {pred} ({conf:.0%})", fontsize=9)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=110)
    plt.close(fig)
    print("Saved", OUT / filename)


pred_df = pd.read_csv(OUT / "test_predictions.csv")
errors = pd.read_csv(OUT / "misclassified.csv").head(8)  # most confident mistakes
correct = pred_df[pred_df.true == pred_df.pred].groupby("true").sample(2, random_state=0)

make_figure(errors, "Grad-CAM: most confident errors (heatmap = evidence for the predicted class)",
            "gradcam_errors.png")
make_figure(correct, "Grad-CAM: correct predictions (2 per class)", "gradcam_correct.png")
