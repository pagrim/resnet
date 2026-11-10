import torch

from resnet.inference.transform import transform_to_input


def test_transform(test_image):
    model_input = transform_to_input(test_image)
    assert model_input.shape == torch.Size([1, 3, 224, 224])
