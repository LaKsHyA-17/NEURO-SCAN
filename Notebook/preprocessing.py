from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ==========================================
# 1. PROJECT PATH
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = PROJECT_ROOT / "data" / "raw" / "Training"
TEST_DIR = PROJECT_ROOT / "data" / "raw" / "Testing"

# ==========================================
# 2. CLASS LABELS
# ==========================================

classes = ["glioma", "meningioma", "notumor", "pituitary"]

class_to_idx = {
    class_name: idx
    for idx, class_name in enumerate(classes)
}

print("Class mapping:", class_to_idx)

# ==========================================
# 3. IMAGE TRANSFORMATIONS
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ==========================================
# 4. CUSTOM DATASET CLASS
# ==========================================

class BrainMRIDataset(Dataset):

    def __init__(self, root_dir, transform=None):

        self.root_dir = Path(root_dir)
        self.transform = transform

        self.images = []

        for class_name in classes:

            class_folder = self.root_dir / class_name

            if not class_folder.exists():
                raise FileNotFoundError(
                    f"Missing class folder: {class_folder}"
                )

            for image_path in class_folder.iterdir():

                if image_path.suffix.lower() in [
                    ".jpg", ".jpeg", ".png", ".bmp"
                ]:

                    self.images.append(
                        (image_path, class_to_idx[class_name])
                    )

        print(
            f"Loaded {len(self.images)} images from "
            f"{self.root_dir.name}"
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_path, label = self.images[index]

        # Open MRI image
        image = Image.open(image_path).convert("RGB")

        # Apply transformations
        if self.transform:
            image = self.transform(image)

        return image, label


# ==========================================
# 5. CREATE DATASETS
# ==========================================

train_dataset = BrainMRIDataset(
    root_dir=TRAIN_DIR,
    transform=transform
)

test_dataset = BrainMRIDataset(
    root_dir=TEST_DIR,
    transform=transform
)

# ==========================================
# 6. CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

# ==========================================
# 7. CHECK A BATCH
# ==========================================

images, labels = next(iter(train_loader))

print("\n========== PREPROCESSING RESULTS ==========")

print("Batch image shape:", images.shape)
print("Batch label shape:", labels.shape)

print("Image data type:", images.dtype)
print("Minimum pixel value:", images.min().item())
print("Maximum pixel value:", images.max().item())

print("Sample labels:", labels[:10].tolist())

print("\nPreprocessing completed successfully!")