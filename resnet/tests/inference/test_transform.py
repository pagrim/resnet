import torch

from resnet.common.config import Dataset
from resnet.inference.transform import (
    TRANSFORMS,
    Cifar10Transform,
    ImageNet1KTransform,
)


def test_imagenet1k_transform_shape(test_image):
    model_input = ImageNet1KTransform().to_input(test_image)
    assert model_input.shape == torch.Size([1, 3, 224, 224])


def test_cifar10_transform_shape(test_image):
    model_input = Cifar10Transform().to_input(test_image)
    assert model_input.shape == torch.Size([1, 3, 32, 32])


def test_every_dataset_has_a_transform():
    assert set(TRANSFORMS) == set(Dataset)
