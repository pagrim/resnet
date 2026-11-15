import os
from unittest.mock import patch

import pytest
import torch

from resnet.inference.transform import (
    Cifar10Transform,
    ImageNet1KTransform,
    load_transform,
    transform_to_input,
)


def test_transform(test_image):
    model_input = transform_to_input(test_image)
    assert model_input.shape == torch.Size([1, 3, 224, 224])


def test_imagenet1k_transform_shape(test_image):
    model_input = ImageNet1KTransform().to_input(test_image)
    assert model_input.shape == torch.Size([1, 3, 224, 224])


def test_cifar10_transform_shape(test_image):
    model_input = Cifar10Transform().to_input(test_image)
    assert model_input.shape == torch.Size([1, 3, 32, 32])


@pytest.mark.parametrize(
    "dataset, expected_cls",
    [("imagenet1k", ImageNet1KTransform), ("cifar10", Cifar10Transform)],
)
def test_load_transform_picks_class_from_env(dataset, expected_cls):
    with patch.dict(os.environ, {"MODEL_DATASET": dataset}):
        assert isinstance(load_transform(), expected_cls)


def test_load_transform_rejects_unknown_dataset():
    with (
        patch.dict(os.environ, {"MODEL_DATASET": "mnist"}),
        pytest.raises(ValueError, match="mnist"),
    ):
        load_transform()


def test_load_transform_rejects_unset_env():
    # patch.dict restores os.environ afterwards, so popping inside is safe
    with patch.dict(os.environ):
        os.environ.pop("MODEL_DATASET", None)
        with pytest.raises(ValueError, match="None"):
            load_transform()
