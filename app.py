
import io
import os
from pathlib import Path

import torch
import torch.nn as nn

from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "resnet18_clean.pth"

DEVICE = torch.device("cpu")

PROJECT_NAME = "Neuro Scan"

MODEL_NAME = "ResNet18"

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
# 3. CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "https://neuro-scan-one.vercel.app",
        "https://neuro-scan-n2tovcmrz-lex-i1.vercel.app",
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],

    # Allows other Vercel preview and deployment domains.
    allow_origin_regex=r"https://.*\.vercel\.app",

    allow_credentials=True,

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
# 5. RESNET18 MODEL ARCHITECTURE
# ============================================================

def create_model():

    model = models.resnet18(weights=None)

    input_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(input_features, 4)
    )

    return model


# ============================================================
# 6. LOAD TRAINED MODEL
# ============================================================

model = None


def load_model():

    global model

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model weights not found: {MODEL_PATH}"
        )

    loaded_model = create_model()

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    # Support either a direct state dictionary or a
    # checkpoint containing the state dictionary.
    if isinstance(checkpoint, dict):

        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        else:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    # Handle weights saved using DataParallel.
    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith("module."):
            key = key.replace("module.", "", 1)

        cleaned_state_dict[key] = value

    loaded_model.load_state_dict(
        cleaned_state_dict,
        strict=True
    )

    loaded_model.to(DEVICE)

    loaded_model.eval()

    model = loaded_model

    print("====================================")
    print("NEURO SCAN MODEL LOADED SUCCESSFULLY")
    print("Architecture: ResNet18")
    print("Device:", DEVICE)
    print("Classes:", CLASS_NAMES)
    print("====================================")


# Load model when the application starts.
try:

    load_model()

except Exception as error:

    print("MODEL LOADING ERROR:", str(error))

    raise RuntimeError(
        "Unable to load Neuro Scan model. "
        "Check models/resnet18_clean.pth."
    ) from error


# ============================================================
# 7. HOME ROUTE
# ============================================================

@app.get("/")
async def home():

    return {
        "success": True,
        "project": PROJECT_NAME,
        "message": "Neuro Scan API is running.",
        "model": MODEL_NAME,
        "documentation": "/docs",
        "health": "/health"
    }


# ============================================================
# 8. HEALTH CHECK
# ============================================================

@app.get("/health")
async def health_check():

    return {
        "success": True,
        "status": "healthy",
        "project": PROJECT_NAME,
        "model_loaded": model is not None,
        "device": str(DEVICE)
    }


# ============================================================
# 9. MODEL INFORMATION
# ============================================================

@app.get("/model-info")
async def model_info():

    return {
        "project": PROJECT_NAME,
        "model": MODEL_NAME,
        "architecture": "ResNet18",
        "input_size": "224x224",
        "number_of_classes": len(CLASS_NAMES),
        "classes": CLASS_NAMES,
        "device": str(DEVICE)
    }


# ============================================================
# 10. GET CLASS NAMES
# ============================================================

@app.get("/classes")
async def get_classes():

    return {
        "success": True,
        "classes": CLASS_NAMES,
        "total_classes": len(CLASS_NAMES)
    }


# ============================================================
# 11. MRI PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Check whether model is available.
    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available."
        )

    # Validate filename.
    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="No filename provided."
        )

    # Validate image extension.
    extension = Path(file.filename).suffix.lower()

    if extension not in [".jpg", ".jpeg", ".png"]:

        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG images are supported."
        )

    try:

        # Read uploaded image.
        image_bytes = await file.read()

        # Validate file size.
        if len(image_bytes) == 0:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if len(image_bytes) > MAX_FILE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="Image size must be less than 10 MB."
            )

        # Open image safely.
        image = Image.open(
            io.BytesIO(image_bytes)
        )

        # Convert image to RGB.
        image = image.convert("RGB")

        # Apply preprocessing.
        image_tensor = transform(image)

        # Add batch dimension.
        image_tensor = image_tensor.unsqueeze(0)

        image_tensor = image_tensor.to(DEVICE)

        # Perform prediction.
        with torch.inference_mode():

            outputs = model(image_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, predicted_index = torch.max(
                probabilities,
                dim=1
            )

        # Extract prediction.
        predicted_index = predicted_index.item()

        confidence_value = confidence.item()

        predicted_class = CLASS_NAMES[predicted_index]

        # Convert probabilities into JSON-compatible values.
        probability_values = probabilities[0].tolist()

        class_probabilities = {
            CLASS_NAMES[index]: float(probability_values[index])
            for index in range(len(CLASS_NAMES))
        }

        # Return result.
        return {
            "success": True,

            "project": PROJECT_NAME,

            "model": MODEL_NAME,

            "filename": file.filename,

            "class_name": predicted_class,

            "confidence": float(confidence_value),

            "confidence_percentage": round(
                confidence_value * 100,
                2
            ),

            "probabilities": class_probabilities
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
            detail="An error occurred while processing the MRI image."
        )

    finally:

        await file.close()


# ============================================================
# 12. APPLICATION STARTUP MESSAGE
# ============================================================

@app.on_event("startup")
async def startup_event():

    print("====================================")
    print("NEURO SCAN API STARTED")
    print("====================================")
    print("Model:", MODEL_NAME)
    print("Classes:", CLASS_NAMES)
    print("Device:", DEVICE)
    print("====================================")


# ============================================================
# 13. RUN LOCALLY
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000))
    )