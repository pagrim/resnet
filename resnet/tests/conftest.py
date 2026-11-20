import os
from pathlib import Path

import pytest


@pytest.fixture
def test_url():
    return "https://github.com/pytorch/hub/raw/master/images/dog.jpg"


@pytest.fixture(autouse=True)
def torch_hub_dir():
    os.environ["TORCH_HUB_DIR"] = "src/torch_models"


# Local fixture with the image above
@pytest.fixture
def test_image():
    f = open(Path(__file__).parent / "resources" / "dog.jpg", "rb")
    yield f
    f.close()
