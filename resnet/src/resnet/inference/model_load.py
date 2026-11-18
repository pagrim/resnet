import io
import logging
import os
from urllib.parse import urlparse

import boto3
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


def load_trained_model(uri: str) -> LoadedModel:
    """Loads a ResNet18 model saved by `Trainer.save_model` from S3.

    The S3 client is configured from the environment, e.g.
    `AWS_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.

    Args:
        uri: S3 URI of the model, e.g. `s3://ml-model/resnet18_cifar.pt`.

    Returns:
        The model with the labels and dataset stored alongside it.

    Raises:
        ValueError: If `uri` is not an `s3://bucket/key` URI.
    """
    parsed = urlparse(uri)
    bucket, key = parsed.netloc, parsed.path.lstrip("/")
    if parsed.scheme != "s3" or not bucket or not key:
        raise ValueError(f"Expected an s3://bucket/key URI, got {uri!r}")
    response = boto3.client("s3").get_object(Bucket=bucket, Key=key)
    saved = torch.load(
        io.BytesIO(response["Body"].read()), map_location="cpu", weights_only=True
    )
    classes = saved["classes"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, classes, Dataset(saved["dataset"])


def load_model() -> LoadedModel:
    """Loads the trained model at TRAINED_MODEL_URI if set, else the hub model."""
    uri = os.environ.get("TRAINED_MODEL_URI")
    if uri:
        logger.info("Loading trained model from %s", uri)
        return load_trained_model(uri)
    logger.info("Loading pretrained hub model")
    return load_hub_model()
