import torch
import torch.nn as nn
from torchvision import models

class DeepfakeDetector(nn.Module):
    def __init__(self, pretrained=True):
        super(DeepfakeDetector, self).__init__()
        # Load a pre-trained ResNet50 model
        self.base_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        
        # Freeze early layers to retain generic image features and speed up training
        for param in list(self.base_model.parameters())[:-30]:  # Fine-tune only the last few layers
            param.requires_grad = False

        # Replace the final classification layer (originally 1000 classes for ImageNet)
        # We need a single output for Binary Classification (Real = 0, Fake = 1)
        num_features = self.base_model.fc.in_features
        self.base_model.fc = nn.Sequential(
            nn.Dropout(0.5), # Add dropout to prevent overfitting
            nn.Linear(num_features, 1),
            nn.Sigmoid() # Output a probability between 0 and 1
        )

    def forward(self, x):
        return self.base_model(x)

if __name__ == "__main__":
    # Quick test to instantiate the model
    model = DeepfakeDetector()
    print("Model architecture loaded successfully.")
    
    # Check output shape with a dummy tensor (Batch Size=1, 3 Channels, 224x224 Resolution)
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    print(f"Test input shape: {dummy_input.shape}")
    print(f"Test output shape: {output.shape} (Probability of being fake)")
