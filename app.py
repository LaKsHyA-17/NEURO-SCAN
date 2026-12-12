from pathlib import Path
from io import BytesIO
import os

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from torchvision import models, transforms


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "resnet18_clean.pth"

DEVICE = torch.device("cpu")

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary",
]

LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}


# --------------------------------------------------
# 2. IMAGE PREPROCESSING
# --------------------------------------------------

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


# --------------------------------------------------
# 3. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Neuro Scan API",
    description="Brain MRI Tumor Classification using ResNet18",
    version="1.0.0",
)


# --------------------------------------------------
# 4. CORS CONFIGURATION
# --------------------------------------------------

frontend_origins = [
    origin.strip()
    for origin in os.getenv("FRONTEND_ORIGIN", "").split(",")
    if origin.strip()
]

allowed_origins = [
    "http://localhost:3000",
    "https://neuro-scan-one.vercel.app",
    *frontend_origins,
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(set(allowed_origins)),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 5. LOAD TRAINED RESNET18 MODEL
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found at: {MODEL_PATH}"
    )

model = models.resnet18(weights=None)

in_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(in_features, len(CLASSES)),
)

state = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True,
)

model.load_state_dict(state)
model.to(DEVICE)
model.eval()


# --------------------------------------------------
# 6. HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "project": "Neuro Scan",
        "status": "API is running",
        "model": "ResNet18",
        "classes": [
            "Glioma",
            "Meningioma",
            "No Tumor",
            "Pituitary",
        ],
        "prediction_endpoint": "/predict",
        "documentation": "/docs",
    }


# --------------------------------------------------
# 7. HEALTH CHECK ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(DEVICE),
    }


# --------------------------------------------------
# 8. MRI PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Validate file type
    if file.content_type not in [
        "image/jpeg",
        "image/png",
    ]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image.",
        )

    # Read uploaded image
    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

    except HTTPException:
        raise

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded image.",
        )

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file.",
        )

    # Preprocess image
    input_tensor = transform(image).unsqueeze(0)
    input_tensor = input_tensor.to(DEVICE)

    # Perform prediction
    try:
        with torch.inference_mode():

            logits = model(input_tensor)

            probabilities = torch.softmax(
                logits,
                dim=1,
            )[0]

            predicted_index = int(
                probabilities.argmax().item()
            )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        )

    # Get predicted class
    predicted_class = CLASSES[predicted_index]

    confidence = float(
        probabilities[predicted_index].item()
    )

    # Prepare class probabilities
    class_probabilities = {
        LABELS[class_name]: float(
            probabilities[index].item()
        )
        for index, class_name in enumerate(CLASSES)
    }

    # Return prediction
    return {
        "success": True,
        "project": "Neuro Scan",
        "model": "ResNet18",
        "class_name": LABELS[predicted_class],
        "confidence": confidence,
        "confidence_percentage": round(
            confidence * 100, 2
        ),
        "probabilities": class_probabilities,
    }


# --------------------------------------------------
# 9. AVAILABLE CLASSES ENDPOINT
# --------------------------------------------------

@app.get("/classes")
def get_classes():
    return {
        "classes": [
            LABELS[class_name]
            for class_name in CLASSES
        ]
    }
