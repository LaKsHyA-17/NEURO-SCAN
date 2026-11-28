
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from cnn_model import BrainTumorCNN
from prepare_data import test_loader

# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

MODEL_PATH = "best_brain_tumor_cnn.pth"

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

model = BrainTumorCNN(num_classes=4).to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.eval()

print("Model loaded successfully!")
print("Device:", DEVICE)

# ==========================================
# 3. MODEL EVALUATION
# ==========================================

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.tolist())

# ==========================================
# 4. CALCULATE METRICS
# ==========================================

accuracy = accuracy_score(all_labels, all_predictions)

precision = precision_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

# ==========================================
# 5. PRINT RESULTS
# ==========================================

print("\n" + "=" * 50)
print("        NEURO SCAN - TEST RESULTS")
print("=" * 50)

print(f"Total Test Images : {len(all_labels)}")
print(f"Test Accuracy    : {accuracy * 100:.2f}%")
print(f"Precision        : {precision * 100:.2f}%")
print(f"Recall           : {recall * 100:.2f}%")
print(f"F1 Score         : {f1 * 100:.2f}%")

# ==========================================
# 6. CLASSIFICATION REPORT
# ==========================================

print("\nCLASSIFICATION REPORT")
print("-" * 50)

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )
)

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1, 2, 3]
)

print("\nCONFUSION MATRIX")
print("-" * 50)

print("Rows = Actual | Columns = Predicted")
print("Class order:", CLASS_NAMES)

print(cm)

print("\nEvaluation completed successfully!")
