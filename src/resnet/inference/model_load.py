import logging
import os

import torch
from torch import nn
from torchvision import models
from torchvision.models import ResNet18_Weights

from resnet.common.config import Dataset

logger = logging.getLogger(__name__)

HUB_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1

LoadedModel = tuple[nn.Module, list[str], Dataset]


def load_hub_model() -> LoadedModel:
    """Loads pretrained ResNet18 from torch hub, with its labels and dataset."""
    torch.hub.set_dir(os.environ["TORCH_HUB_DIR"])
    model = torch.hub.load(
        repo_or_dir="pytorch/vision",
        model="resnet18",
        weights=f"ResNet18_Weights.{HUB_WEIGHTS.name}",
    )
    model.eval()
    return model, list(HUB_WEIGHTS.meta["categories"]), Dataset.IMAGENET1K


def load_trained_model(path: str) -> LoadedModel:
    """Loads a ResNet18 model file saved by `Trainer.save_model`.

    Returns the model with the labels and dataset stored alongside it.
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)
    classes = saved["classes"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, classes, Dataset(saved["dataset"])


def load_model() -> LoadedModel:
    """Loads the trained model at TRAINED_MODEL_FILE if set, else the hub model."""
    path = os.environ.get("TRAINED_MODEL_FILE")
    if path:
        logger.info("Loading trained model from %s", path)
        return load_trained_model(path)
    logger.info("Loading pretrained hub model")
    return load_hub_model()
