
import torch
import torch.nn as nn
import torch.optim as optim
import csv

from cnn_model import BrainTumorCNN
from prepare_data import train_loader, val_loader

# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 5
LEARNING_RATE = 0.001
PATIENCE = 7

MODEL_PATH = "best_brain_tumor_cnn.pth"
HISTORY_PATH = "training_history.csv"

print("=" * 45)
print("       NEURO SCAN - CNN TRAINING")
print("=" * 45)

print("Device:", DEVICE)
print("Epochs:", EPOCHS)
print("Learning Rate:", LEARNING_RATE)

# ==========================================
# 2. CREATE MODEL
# ==========================================

model = BrainTumorCNN(num_classes=4).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Automatically reduce learning rate when validation loss stops improving
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)

# ==========================================
# 3. TRAINING FUNCTION
# ==========================================

def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = total_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy

# ==========================================
# 4. VALIDATION FUNCTION
# ==========================================

def validate(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    epoch_loss = total_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy

# ==========================================
# 5. TRAINING LOOP
# ==========================================

best_val_accuracy = 0.0
best_val_loss = float("inf")

epochs_without_improvement = 0

history = []

for epoch in range(EPOCHS):

    # --------------------------
    # Training
    # --------------------------

    train_loss, train_accuracy = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        DEVICE
    )

    # --------------------------
    # Validation
    # --------------------------

    val_loss, val_accuracy = validate(
        model,
        val_loader,
        criterion,
        DEVICE
    )

    # --------------------------
    # Learning Rate Adjustment
    # --------------------------

    scheduler.step(val_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    # --------------------------
    # Display Results
    # --------------------------

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    print(f"Training Loss      : {train_loss:.4f}")
    print(f"Training Accuracy  : {train_accuracy * 100:.2f}%")

    print(f"Validation Loss    : {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")

    print(f"Learning Rate     : {current_lr:.6f}")

    # --------------------------
    # Store Training History
    # --------------------------

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "learning_rate": current_lr
    })

    # --------------------------
    # Save Best Model
    # --------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_val_loss = val_loss

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("Best model saved!")

    else:

        epochs_without_improvement += 1

        print(
            f"No improvement: "
            f"{epochs_without_improvement}/{PATIENCE}"
        )

    # --------------------------
    # Early Stopping
    # --------------------------

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered!")
        print("Validation accuracy did not improve.")
        break

# ==========================================
# 6. SAVE TRAINING HISTORY
# ==========================================

with open(HISTORY_PATH, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
            "learning_rate"
        ]
    )

    writer.writeheader()
    writer.writerows(history)

# ==========================================
# 7. TRAINING COMPLETED
# ==========================================

print("\n" + "=" * 45)
print("          TRAINING COMPLETE")
print("=" * 45)

print(f"Best Validation Accuracy: {best_val_accuracy * 100:.2f}%")
print(f"Best Validation Loss    : {best_val_loss:.4f}")
print(f"Epochs Completed       : {len(history)}")

print(f"\nModel saved as: {MODEL_PATH}")
print(f"History saved as: {HISTORY_PATH}")

print("\nNeuro Scan CNN training finished successfully!")




