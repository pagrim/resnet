import logging
from typing import BinaryIO

from PIL import Image
from torchvision import transforms

transform = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

logger = logging.getLogger(__name__)


def transform_to_input(bio: BinaryIO):
    img = Image.open(bio).convert("RGB")
    tsr = transform(img)
    input_batch = tsr.unsqueeze(0)
    logger.info("Input of shape %s", input_batch.shape)
    return input_batch
