import os
from pathlib import Path
from io import BytesIO

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from torchvision import models, transforms


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_NAME = "Neuro Scan"

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "resnet18_clean.pth"

DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


# ============================================================
# 2. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Neuro Scan API",
    description="Brain MRI Tumor Classification using ResNet18",
    version="1.0.0"
)


# ============================================================
# 3. CORS CONFIGURATION - FIXED
# ============================================================

allowed_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",

    # Known Vercel production domains
    "https://neuro-scan.vercel.app",
    "https://neuro-scan-b0nkk69e1-lex-i1.vercel.app",
]

# Accept Vercel preview and deployment domains.
allowed_origin_regex = r"https://[a-zA-Z0-9-]+\.vercel\.app"

# Optional additional frontend origins from environment.
frontend_origin = os.getenv("FRONTEND_ORIGIN", "")

if frontend_origin:
    extra_origins = [
        origin.strip().rstrip("/")
        for origin in frontend_origin.split(",")
        if origin.strip()
    ]

    allowed_origins.extend(extra_origins)

# Remove duplicate origins.
allowed_origins = list(set(allowed_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=allowed_origin_regex,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 4. IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ============================================================
# 5. LOAD RESNET18 MODEL
# ============================================================

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model weights not found: {MODEL_PATH}"
        )

    print("Loading Neuro Scan ResNet18 model...")

    model = models.resnet18(weights=None)

    # Recreate the classifier used during training.
    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, len(CLASS_NAMES))
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    # Support common checkpoint formats.
    if isinstance(checkpoint, dict):

        if "state_dict" in checkpoint:

            state_dict = checkpoint["state_dict"]

        elif "model_state_dict" in checkpoint:

            state_dict = checkpoint["model_state_dict"]

        else:

            state_dict = checkpoint

    else:

        state_dict = checkpoint

    # Remove DataParallel prefixes if present.
    cleaned_state_dict = {}

    for key, value in state_dict.items():

        new_key = key

        if new_key.startswith("module."):

            new_key = new_key.replace("module.", "", 1)

        cleaned_state_dict[new_key] = value

    model.load_state_dict(cleaned_state_dict)

    model.to(DEVICE)

    model.eval()

    print("Neuro Scan model loaded successfully!")

    return model


# ============================================================
# 6. INITIALIZE MODEL
# ============================================================

model = None

model_loading_error = None

try:

    model = load_model()

except Exception as error:

    model_loading_error = str(error)

    print("MODEL LOADING ERROR:", model_loading_error)


# ============================================================
# 7. ROOT ENDPOINT
# ============================================================

@app.get("/")
async def home():

    return {
        "project": PROJECT_NAME,
        "status": "API is running",
        "model": "ResNet18",
        "classes": CLASS_NAMES,
        "prediction_endpoint": "/predict",
        "documentation": "/docs"
    }


# ============================================================
# 8. HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
async def health():

    return {
        "status": "healthy" if model is not None else "unhealthy",
        "project": PROJECT_NAME,
        "model_loaded": model is not None,
        "device": str(DEVICE)
    }


# ============================================================
# 9. MODEL INFORMATION ENDPOINT
# ============================================================

@app.get("/model-info")
async def model_info():

    return {
        "model": "ResNet18",
        "framework": "PyTorch",
        "input_size": "224x224",
        "number_of_classes": len(CLASS_NAMES),
        "classes": CLASS_NAMES,
        "device": str(DEVICE),
        "model_loaded": model is not None
    }


# ============================================================
# 10. CLASS INFORMATION ENDPOINT
# ============================================================

@app.get("/classes")
async def get_classes():

    return {
        "classes": CLASS_NAMES,
        "total_classes": len(CLASS_NAMES)
    }


# ============================================================
# 11. MRI PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Check whether model loaded successfully.
    if model is None:

        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {model_loading_error}"
        )

    # Validate filename.
    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="No filename provided."
        )

    # Validate file extension.
    allowed_extensions = [".jpg", ".jpeg", ".png"]

    extension = Path(file.filename).suffix.lower()

    if extension not in allowed_extensions:

        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are supported."
        )

    try:

        # Read uploaded image.
        image_bytes = await file.read()

        # Validate file size.
        if len(image_bytes) > MAX_FILE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="File size exceeds the 10 MB limit."
            )

        if len(image_bytes) == 0:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # Open image safely.
        image = Image.open(BytesIO(image_bytes))

        image = image.convert("RGB")

        # Apply preprocessing.
        image_tensor = transform(image)

        # Add batch dimension.
        image_tensor = image_tensor.unsqueeze(0)

        image_tensor = image_tensor.to(DEVICE)

        # Perform prediction.
        with torch.inference_mode():

            outputs = model(image_tensor)

            probabilities = F.softmax(outputs, dim=1)

            confidence, predicted_class = torch.max(
                probabilities,
                dim=1
            )

        # Extract prediction.
        predicted_index = predicted_class.item()

        predicted_name = CLASS_NAMES[predicted_index]

        confidence_value = confidence.item() * 100

        # Extract all class probabilities.
        probability_values = probabilities[0].tolist()

        class_probabilities = {

            CLASS_NAMES[index]: round(
                probability_values[index] * 100,
                2
            )

            for index in range(len(CLASS_NAMES))

        }

        return {
            "success": True,
            "filename": file.filename,
            "class_name": predicted_name,
            "confidence": round(confidence_value, 2),
            "probabilities": class_probabilities,
            "model": "ResNet18"
        }

    except HTTPException:

        raise

    except UnidentifiedImageError:

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    except Exception as error:

        print("PREDICTION ERROR:", str(error))

        raise HTTPException(
            status_code=500,
            detail="An error occurred during MRI image prediction."
        )

    finally:

        await file.close()


# ============================================================
# 12. APPLICATION STARTUP
# ============================================================

@app.on_event("startup")
async def startup_event():

    print("----------------------------------------")
    print("       NEURO SCAN API STARTED")
    print("----------------------------------------")

    print(
        "Model:",
        "Loaded" if model is not None else "Not Loaded"
    )

    print("Device:", DEVICE)

    print("Allowed origins:", allowed_origins)

    print("Vercel origin regex:", allowed_origin_regex)

    print("----------------------------------------")