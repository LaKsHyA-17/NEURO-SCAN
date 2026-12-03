from pathlib import Path
from io import BytesIO

import torch
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "resnet18_clean.pth"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

app = FastAPI(title="Neuro Scan API")

# Allows your deployed Vercel frontend to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://neuro-scan-one.vercel.app",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = models.resnet18(weights=None)
in_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(in_features, len(CLASSES)),
)

state = torch.load(MODEL_PATH, map_location="cpu")
model.load_state_dict(state)
model.eval()


@app.get("/")
def health_check():
    return {"status": "Neuro Scan API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image.",
        )

    try:
        image_bytes = await file.read()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded image.",
        )

    input_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        predicted_index = int(probabilities.argmax())

    predicted_class = CLASSES[predicted_index]

    return {
        "class_name": LABELS[predicted_class],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            LABELS[class_name]: float(probabilities[index])
            for index, class_name in enumerate(CLASSES)
        },
    }