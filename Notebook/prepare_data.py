
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from preprocessing import BrainMRIDataset, TRAIN_DIR, TEST_DIR

# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
BATCH_SIZE = 32
VALIDATION_RATIO = 0.20

random.seed(SEED)
torch.manual_seed(SEED)

# ==========================================
# 2. LOAD DATASETS
# ==========================================

train_dataset = BrainMRIDataset(
    TRAIN_DIR,
    transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
)

test_dataset = BrainMRIDataset(
    TEST_DIR,
    transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
)

# ==========================================
# 3. STRATIFIED TRAIN / VALIDATION SPLIT
# ==========================================

class_indices = {i: [] for i in range(4)}

for index, (_, label) in enumerate(train_dataset.images):
    class_indices[label].append(index)

train_indices = []
val_indices = []

for label, indices in class_indices.items():

    random.shuffle(indices)

    split_point = int(len(indices) * (1 - VALIDATION_RATIO))

    train_indices.extend(indices[:split_point])
    val_indices.extend(indices[split_point:])

# Shuffle the final indices
random.shuffle(train_indices)
random.shuffle(val_indices)

train_subset = Subset(train_dataset, train_indices)
val_subset = Subset(train_dataset, val_indices)

# ==========================================
# 4. CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ==========================================
# 5. DISPLAY RESULTS
# ==========================================

print("\n========== DATA SPLIT RESULTS ==========")

print("Training images:", len(train_subset))
print("Validation images:", len(val_subset))
print("Testing images:", len(test_dataset))

print("\nClass-wise split:")

for label, indices in class_indices.items():
    train_count = sum(
        1 for i in train_indices
        if train_dataset.images[i][1] == label
    )
    val_count = sum(
        1 for i in val_indices
        if train_dataset.images[i][1] == label
    )

    print(
        f"Class {label}: "
        f"Training={train_count}, "
        f"Validation={val_count}"
    )

# ==========================================
# 6. CHECK BATCH
# ==========================================

images, labels = next(iter(train_loader))

print("\nBatch shape:", images.shape)
print("Labels shape:", labels.shape)
print("\nData preparation completed successfully!")
