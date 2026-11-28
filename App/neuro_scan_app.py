from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

HERE = Path(__file__).resolve().parent
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}
LOW_CONF = 0.90  # placeholder threshold; choose it from validation data
IMG_WIDTH = 380  # display width of the two images in pixels

# Find the trained model next to this script, or one folder up
_candidates = [
    HERE / "models" / "resnet18_clean.pth",
    HERE.parent / "models" / "resnet18_clean.pth",
]
MODEL_PATH = next((p for p in _candidates if p.exists()), _candidates[0])

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, len(CLASSES)),
    )
    state = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def predict_with_cam(model, img):
    acts, grads = [], []

    def fwd_hook(module, inp, out):
        acts.append(out)
        out.register_hook(lambda g: grads.append(g))

    handle = model.layer4[-1].register_forward_hook(fwd_hook)
    try:
        x = tf(img).unsqueeze(0)
        model.zero_grad()
        logits = model(x)
        prob = torch.softmax(logits, 1)[0].detach().numpy()
        cls = int(prob.argmax())
        logits[0, cls].backward()
    finally:
        handle.remove()

    a = acts[0].detach()
    g = grads[0].detach()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(
        cam, size=(224, 224), mode="bilinear", align_corners=False
    )[0, 0].numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    gray = np.array(img.resize((224, 224)).convert("L"))
    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    base = np.stack([gray] * 3, axis=-1)
    overlay = (0.6 * base + 0.4 * heat).astype(np.uint8)
    return prob, cls, gray, overlay


st.set_page_config(page_title="Neuro Scan", layout="wide")
st.title("Neuro Scan: Brain MRI Classification")
st.warning(
    "Educational research project. This is NOT a medical device and "
    "must not be used for diagnosis or any medical decision."
)
st.caption("Do not upload real patient data.")

if not MODEL_PATH.exists():
    st.error(f"Model file not found. Looked in: {[str(p) for p in _candidates]}")
    st.stop()

model = load_model()
file = st.file_uploader(
    "Upload a brain MRI image (JPG or PNG)", type=["jpg", "jpeg", "png"]
)

if file is not None:
    try:
        img = Image.open(file).convert("RGB")
    except Exception:
        st.error("Could not read this file as an image.")
        st.stop()

    prob, cls, gray, overlay = predict_with_cam(model, img)
    conf = float(prob[cls])

    st.subheader(f"Prediction: {LABELS[CLASSES[cls]]} ({conf:.1%})")
    if conf < LOW_CONF:
        st.info(
            "Low confidence. The model is unsure about this image, "
            "so treat the result with extra caution."
        )

    c1, c2, c3 = st.columns([1, 1, 1.2])
    c1.markdown("**Uploaded MRI**")
    c1.image(gray, width=IMG_WIDTH, clamp=True)
    c2.markdown("**Grad-CAM overlay**")
    c2.image(overlay, width=IMG_WIDTH)
    c2.caption(
        "Warm areas influenced the predicted class most. "
        "This is a coarse visual aid, not a tumor outline."
    )

    names = [LABELS[c] for c in CLASSES]
    c3.markdown("**Class probabilities**")
    c3.bar_chart(pd.DataFrame({"Probability": prob}, index=names), height=300)
    c3.table(
        pd.DataFrame({"Probability": [f"{p:.1%}" for p in prob]}, index=names)
    )
else:
    st.info("Upload an MRI image to see the prediction.")

st.caption(
    "Model: ResNet18 fine-tuned on a leakage-resistant split of a public "
    "4-class brain MRI dataset. Trained and tested on 2D slices; results may "
    "not transfer to other scanners or clinical settings. "
    "Confidence values are not calibrated probabilities."
)