import pytest
import torch

from resnet.inference.predict import calculate_prediction


@pytest.fixture
def test_labels():
    return ["cat", "dog", "bear", "lizard", "sealion"]


def test_calculate_prediction(test_labels):
    mock_probs = torch.tensor([0.1, 0.2, 0.4, 0.1, 0.2])
    mock_output = mock_probs.unsqueeze(0)
    predicted_category = calculate_prediction(mock_output, test_labels)
    assert predicted_category == "bear"
