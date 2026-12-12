from pathlib import Path
from io import BytesIO
import os

import torch
import torch.nn as nn

from PIL import Image, UnidentifiedImageError

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from torchvision import models, transforms


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "resnet18_clean.pth"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary"
}


# ==========================================
# 2. IMAGE PREPROCESSING
# ==========================================

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


# ==========================================
# 3. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Neuro Scan API",
    description="Brain MRI Tumor Classification using ResNet18",
    version="1.0.0"
)


# ==========================================
# 4. CORS CONFIGURATION
# ==========================================

# Set FRONTEND_ORIGIN in Render environment variables
# to your actual deployed Vercel frontend URL.

frontend_origin = os.getenv(
    "FRONTEND_ORIGIN",
    "https://neuro-scan-one.vercel.app"
)

allowed_origins = [
    frontend_origin,
    "http://localhost:3000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"]
)


# ==========================================
# 5. LOAD TRAINED RESNET18 MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found at: {MODEL_PATH}"
    )

model = models.resnet18(weights=None)

in_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(in_features, len(CLASSES))
)

# Load trained model weights
state = torch.load(
    MODEL_PATH,
    map_location="cpu"
)

model.load_state_dict(state)

model.eval()

DEVICE = torch.device("cpu")

model.to(DEVICE)

print("Neuro Scan ResNet18 model loaded successfully!")


# ==========================================
# 6. ROOT ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "project": "Neuro Scan",
        "message": "Brain MRI Tumor Classification API",
        "status": "Running",
        "model": "ResNet18",
        "classes": [
            "Glioma",
            "Meningioma",
            "No Tumor",
            "Pituitary"
        ]
    }


# ==========================================
# 7. HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(DEVICE)
    }


# ==========================================
# 8. MODEL INFORMATION ENDPOINT
# ==========================================

@app.get("/model-info")
def model_info():

    return {
        "model_name": "ResNet18",
        "input_size": "224x224",
        "framework": "PyTorch",
        "device": str(DEVICE),
        "classes": [
            "Glioma",
            "Meningioma",
            "No Tumor",
            "Pituitary"
        ]
    }


# ==========================================
# 9. PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Check file type
    if file.content_type not in [
        "image/jpeg",
        "image/png"
    ]:

        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image."
        )

    # Read uploaded image
    try:

        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        # Limit upload size to 10 MB
        if len(image_bytes) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image size must be less than 10 MB."
            )

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

    except HTTPException:
        raise

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded image."
        )

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    # Preprocess image
    input_tensor = transform(image).unsqueeze(0)

    input_tensor = input_tensor.to(DEVICE)

    # Run model prediction
    try:

        with torch.no_grad():

            logits = model(input_tensor)

            probabilities = torch.softmax(
                logits,
                dim=1
            )[0]

            predicted_index = int(
                probabilities.argmax().item()
            )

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

        # Return prediction result
        return {
            "success": True,
            "filename": file.filename,
            "class_name": LABELS[predicted_class],
            "confidence": confidence,
            "probabilities": class_probabilities,
            "model": "ResNet18"
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


# ==========================================
# 10. AVAILABLE CLASSES ENDPOINT
# ==========================================

@app.get("/classes")
def get_classes():

    return {
        "classes": [
            "Glioma",
            "Meningioma",
            "No Tumor",
            "Pituitary"
        ]
    }
