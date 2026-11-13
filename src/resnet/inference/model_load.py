import logging
import os

import torch
from torch import nn
from torchvision import models
from torchvision.models import ResNet18_Weights

logger = logging.getLogger(__name__)

HUB_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


def load_hub_model() -> tuple[nn.Module, list[str]]:
    """Loads pretrained ResNet18 from torch hub, with its ImageNet labels."""
    torch.hub.set_dir(os.environ["TORCH_HUB_DIR"])
    model = torch.hub.load(
        repo_or_dir="pytorch/vision",
        model="resnet18",
        weights=f"ResNet18_Weights.{HUB_WEIGHTS.name}",
    )
    model.eval()
    return model, list(HUB_WEIGHTS.meta["categories"])


def load_trained_model(path: str) -> tuple[nn.Module, list[str]]:
    """Loads a ResNet18 checkpoint saved by `Trainer.save_model`, with its labels."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, classes


def load_model() -> tuple[nn.Module, list[str]]:
    """Loads the trained model at TRAINED_MODEL_FILE if set, else the hub model."""
    path = os.environ.get("TRAINED_MODEL_FILE")
    if path:
        logger.info("Loading trained model from %s", path)
        return load_trained_model(path)
    logger.info("Loading pretrained hub model")
    return load_hub_model()
