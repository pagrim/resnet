import os
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app
from resnet.inference.transform import DATASET_ENV_VAR


@patch.dict(os.environ, {DATASET_ENV_VAR: "imagenet1k"})
def test_predict(test_url):

    assert getattr(app.state, "model", "missing") == "missing"
    assert getattr(app.state, "labels", "missing") == "missing"

    with TestClient(app) as client:
        assert app.state.model is not None and app.state.labels is not None
        response = client.post("/predict", json={"image_url": test_url})

        assert response.status_code == 200
        assert isinstance(response.json(), dict)
        assert isinstance(response.json().get("prediction"), str)

    assert app.state.model is None and app.state.labels is None
