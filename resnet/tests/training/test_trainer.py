import io
import logging
import random
from unittest.mock import Mock, call, patch

import numpy as np
import pytest
import torch
from resnet.training.trainer import MODEL_BUCKET, Trainer
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from resnet.common.config import Dataset


@pytest.fixture(autouse=True)
def restore_cudnn_flags():
    deterministic = torch.backends.cudnn.deterministic
    benchmark = torch.backends.cudnn.benchmark
    yield
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark


@pytest.fixture
def test_trainer():
    return Trainer(epochs=2, learning_rate=0.1, seed=0, batch_size=4)


@pytest.fixture
def test_loader():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(16, 3, generator=g)
    y = torch.randint(0, 2, (16,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=4)


@pytest.fixture
def test_model(test_trainer):
    return nn.Linear(3, 2).to(test_trainer.device)


@pytest.fixture
def criterion():
    return nn.CrossEntropyLoss()


def snapshot_params(model):
    return [param.detach().clone() for param in model.parameters()]


def params_equal(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def draw():
    return torch.rand(1).item(), np.random.rand(), random.random()


def test_same_seed_reproduces_random_streams():
    Trainer(epochs=1, learning_rate=0.1, seed=123, batch_size=1)
    first = draw()
    Trainer(epochs=1, learning_rate=0.1, seed=123, batch_size=1)
    assert draw() == first


def test_set_seed_configures_cudnn_for_determinism(test_trainer):
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is True


def test_train_epoch_returns_mean_batch_loss(
    test_trainer, test_model, test_loader, criterion
):
    with torch.no_grad():
        expected = np.mean(
            [
                criterion(
                    test_model(x.to(test_trainer.device)), y.to(test_trainer.device)
                ).item()
                for x, y in test_loader
            ]
        )
    loss = test_trainer.train_epoch(test_model, test_loader, Mock(), criterion)
    assert isinstance(loss, float)
    assert loss == pytest.approx(expected)


def test_train_epoch_updates_parameters(
    test_trainer, test_model, test_loader, criterion
):
    before = snapshot_params(test_model)
    optimizer = torch.optim.SGD(test_model.parameters(), lr=0.1)
    test_trainer.train_epoch(test_model, test_loader, optimizer, criterion)
    assert not params_equal(before, snapshot_params(test_model))


def test_train_epoch_sets_train_mode_and_steps_per_batch(
    test_trainer, test_model, test_loader, criterion
):
    wrapped = Mock(wraps=test_model.eval())
    optimizer = Mock()
    test_trainer.train_epoch(wrapped, test_loader, optimizer, criterion)
    wrapped.train.assert_called_once()
    assert optimizer.mock_calls == [call.zero_grad(), call.step()] * len(test_loader)


def test_validate_epoch_uses_eval_mode_without_grad(
    test_trainer, test_model, test_loader, criterion
):
    before = snapshot_params(test_model)
    mock_model = Mock(wraps=test_model.train())
    mock_criterion = Mock(wraps=criterion)
    test_trainer.validate_epoch(mock_model, test_loader, mock_criterion)
    mock_model.eval.assert_called_once()
    assert not any(
        call_arg.args[0].requires_grad for call_arg in mock_criterion.call_args_list
    )
    assert params_equal(before, snapshot_params(test_model))


def test_run_trains_then_validates_each_epoch(
    test_trainer, test_model, test_loader, criterion
):
    optimizer = Mock()
    manager = Mock()
    with (
        patch.object(test_trainer, "train_epoch", return_value=1.0) as train,
        patch.object(test_trainer, "validate_epoch", return_value=2.0) as validate,
    ):
        manager.attach_mock(train, "train_epoch")
        manager.attach_mock(validate, "validate_epoch")
        test_trainer.run(test_model, optimizer, criterion, test_loader, test_loader)
    expected = [
        call.train_epoch(test_model, test_loader, optimizer, criterion),
        call.validate_epoch(test_model, test_loader, criterion),
    ] * test_trainer.epochs
    assert manager.mock_calls == expected


def test_run_logs_each_epoch(test_trainer, test_model, test_loader, criterion, caplog):
    with (
        patch.object(test_trainer, "train_epoch", return_value=1.0),
        patch.object(test_trainer, "validate_epoch", return_value=2.0),
        caplog.at_level(logging.INFO, logger="resnet.training.trainer"),
    ):
        test_trainer.run(test_model, Mock(), criterion, test_loader, test_loader)
    assert [r.getMessage() for r in caplog.records] == [
        "Epoch 1/2 - train loss: 1.000, val loss: 2.000",
        "Epoch 2/2 - train loss: 1.000, val loss: 2.000",
    ]


def test_save_model_uploads_classes_dataset_and_state_dict(test_trainer, test_model):
    with patch("resnet.training.trainer.boto3.client") as client:
        uri = test_trainer.save_model(
            test_model, ["a", "b"], Dataset.CIFAR10, "model.pt"
        )
    assert uri == f"s3://{MODEL_BUCKET}/model.pt"
    client.assert_called_once_with("s3")
    put_object = client.return_value.put_object
    put_object.assert_called_once()
    kwargs = put_object.call_args.kwargs
    assert kwargs["Bucket"] == MODEL_BUCKET == "ml-model"
    assert kwargs["Key"] == "model.pt"
    saved = torch.load(io.BytesIO(kwargs["Body"]), weights_only=True)
    assert saved["classes"] == ["a", "b"]
    assert saved["dataset"] == "cifar10"
    loaded = nn.Linear(3, 2)
    loaded.load_state_dict(saved["state_dict"])
    assert params_equal(snapshot_params(test_model), snapshot_params(loaded))
