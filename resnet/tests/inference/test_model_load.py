import os
from unittest.mock import patch

from resnet.inference import model_load
from resnet.inference.model_load import HUB_WEIGHTS, load_model, load_trained_model
from resnet.training.trainer import Trainer
from torchvision import models

from resnet.common.config import Dataset


def test_hub_labels_cover_imagenet():
    assert len(HUB_WEIGHTS.meta["categories"]) == 1000


def test_load_trained_model_round_trip(tmp_path):
    classes = ["cat", "dog", "frog"]
    model = models.resnet18(weights=None)
    model.fc = model.fc.__class__(model.fc.in_features, len(classes))
    trainer = Trainer(epochs=1, learning_rate=0.1, seed=0, batch_size=1)
    with patch("resnet.training.trainer.boto3.client") as client:
        trainer.save_model(model, classes, Dataset.CIFAR10, "model.pt")
    path = tmp_path / "model.pt"
    path.write_bytes(client.return_value.put_object.call_args.kwargs["Body"])

    loaded, labels, dataset = load_trained_model(str(path))

    assert labels == classes
    assert dataset is Dataset.CIFAR10
    assert loaded.fc.out_features == len(classes)
    assert not loaded.training


def test_load_model_uses_trained_file_when_env_set():
    with (
        patch.dict(os.environ, {"TRAINED_MODEL_FILE": "/models/model.pt"}),
        patch.object(
            model_load, "load_trained_model", return_value="trained"
        ) as trained,
        patch.object(model_load, "load_hub_model") as hub,
    ):
        assert load_model() == "trained"
    trained.assert_called_once_with("/models/model.pt")
    hub.assert_not_called()


def test_load_model_uses_hub_when_env_unset():
    with (
        # patch.dict restores os.environ afterwards, so popping inside is safe
        patch.dict(os.environ),
        patch.object(model_load, "load_trained_model") as trained,
        patch.object(model_load, "load_hub_model", return_value="hub") as hub,
    ):
        os.environ.pop("TRAINED_MODEL_FILE", None)
        assert load_model() == "hub"
    hub.assert_called_once_with()
    trained.assert_not_called()
