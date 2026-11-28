
import torch
import torch.nn as nn

# ==========================================
# NEURO SCAN - CNN MODEL
# ==========================================

class BrainTumorCNN(nn.Module):

    def __init__(self, num_classes=4):

        super(BrainTumorCNN, self).__init__()

        # Feature extraction layers
        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Reduce feature map size
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

        # Classification layers
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x


# ==========================================
# TEST THE MODEL
# ==========================================

if __name__ == "__main__":

    model = BrainTumorCNN(num_classes=4)

    # Create a dummy batch of 32 MRI images
    dummy_input = torch.randn(32, 3, 224, 224)

    # Pass images through the model
    output = model(dummy_input)

    print("========== CNN MODEL TEST ==========")

    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)

    print("Total parameters:",
          sum(p.numel() for p in model.parameters()))

    print("\nModel created successfully!")
