import logging
from typing import BinaryIO

import torch
from PIL import Image
from torchvision import transforms

from resnet.common.config import Dataset

logger = logging.getLogger(__name__)


class InferenceTransform:
    """Turns an image file into a model input batch of shape (1, C, H, W)."""

    def __init__(self, transform: transforms.Compose):
        self.transform = transform

    def to_input(self, bio: BinaryIO) -> torch.Tensor:
        img = Image.open(bio).convert("RGB")
        input_batch = self.transform(img).unsqueeze(0)
        logger.info("Input of shape %s", input_batch.shape)
        return input_batch


class ImageNet1KTransform(InferenceTransform):
    """Preprocessing expected by the torchvision ImageNet-1K pretrained weights."""

    def __init__(self):
        super().__init__(
            transforms.Compose(
                [
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )
        )


class Cifar10Transform(InferenceTransform):
    """Preprocessing matching CifarTrainer: 32x32 images, ToTensor only."""

    def __init__(self):
        super().__init__(
            transforms.Compose(
                [
                    transforms.Resize(32),
                    transforms.CenterCrop(32),
                    transforms.ToTensor(),
                ]
            )
        )


TRANSFORMS: dict[Dataset, type[InferenceTransform]] = {
    Dataset.IMAGENET1K: ImageNet1KTransform,
    Dataset.CIFAR10: Cifar10Transform,
}
