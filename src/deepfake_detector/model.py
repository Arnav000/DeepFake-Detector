from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

DEFAULT_CHECKPOINT = Path("best_deepfake_model.pth")

# Which ResNet50 children are trained for each setting. Everything else is frozen.
TRAINABLE = {
    "head": ("fc",),
    "layer4": ("layer4", "fc"),
    "all": ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"),
}


class DeepfakeDetector(nn.Module):
    """ResNet50 with a single-logit head. `trainable` picks which part of the network is fine-tuned."""

    def __init__(self, pretrained=True, trainable="layer4"):
        super().__init__()
        if trainable not in TRAINABLE:
            raise ValueError(f"trainable must be one of {tuple(TRAINABLE)}, got {trainable!r}")
        self.trainable = TRAINABLE[trainable]
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.base_model = models.resnet50(weights=weights)
        self.base_model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.base_model.fc.in_features, 1),
        )
        for name, module in self.base_model.named_children():
            module.requires_grad_(name in self.trainable)

    def train(self, mode=True):
        # Frozen layers stay in eval mode so their BatchNorm statistics don't drift during training.
        super().train(mode)
        if mode:
            for name, module in self.base_model.named_children():
                if name not in self.trainable:
                    module.eval()
        return self

    def forward(self, x):
        return self.base_model(x)

    def param_groups(self, head_lr, backbone_lr):
        backbone = []
        for name, module in self.base_model.named_children():
            if name in self.trainable and name != "fc":
                backbone.extend(module.parameters())
        groups = [{"params": list(self.base_model.fc.parameters()), "lr": head_lr}]
        if backbone:
            groups.append({"params": backbone, "lr": backbone_lr})
        return groups


def save_checkpoint(model, class_names, path=DEFAULT_CHECKPOINT, temperature=1.0, config=None):
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": list(class_names),
            "temperature": float(temperature),
            "config": config or {},
        },
        path,
    )


def load_checkpoint(path=DEFAULT_CHECKPOINT, device="cpu"):
    """Return (model in eval mode, info dict with class_names, temperature and config).

    Raises FileNotFoundError, or ValueError for checkpoints from before labels were fixed.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "class_names" not in checkpoint:
        raise ValueError(
            f"{path} was saved by an older version of train.py, whose labels may be reversed. "
            "Retrain to produce a new checkpoint."
        )
    model = DeepfakeDetector(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    info = {
        "class_names": checkpoint["class_names"],
        "temperature": checkpoint.get("temperature", 1.0),
        "config": checkpoint.get("config", {}),
    }
    return model, info
