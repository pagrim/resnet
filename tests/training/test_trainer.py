import logging
import random
from unittest.mock import Mock, call, patch

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from resnet.training.trainer import Trainer


@pytest.fixture(autouse=True)
def restore_cudnn_flags():
    deterministic = torch.backends.cudnn.deterministic
    benchmark = torch.backends.cudnn.benchmark
    yield
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark


@pytest.fixture
def trainer():
    return Trainer(epochs=2, learning_rate=0.1, seed=0, batch_size=4)


@pytest.fixture
def loader():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(16, 3, generator=g)
    y = torch.randint(0, 2, (16,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=4)


@pytest.fixture
def model(trainer):
    return nn.Linear(3, 2).to(trainer.device)


@pytest.fixture
def criterion():
    return nn.CrossEntropyLoss()


def snapshot(model):
    return [p.detach().clone() for p in model.parameters()]


def params_equal(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def draw():
    return torch.rand(1).item(), np.random.rand(), random.random()


def test_same_seed_reproduces_random_streams():
    Trainer(epochs=1, learning_rate=0.1, seed=123, batch_size=1)
    first = draw()
    Trainer(epochs=1, learning_rate=0.1, seed=123, batch_size=1)
    assert draw() == first


def test_set_seed_configures_cudnn_for_determinism(trainer):
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is True


def test_train_epoch_returns_mean_batch_loss(trainer, model, loader, criterion):
    with torch.no_grad():
        expected = np.mean(
            [
                criterion(model(x.to(trainer.device)), y.to(trainer.device)).item()
                for x, y in loader
            ]
        )
    loss = trainer.train_epoch(model, loader, Mock(), criterion)
    assert isinstance(loss, float)
    assert loss == pytest.approx(expected)


def test_train_epoch_updates_parameters(trainer, model, loader, criterion):
    before = snapshot(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer.train_epoch(model, loader, optimizer, criterion)
    assert not params_equal(before, snapshot(model))


def test_train_epoch_sets_train_mode_and_steps_per_batch(
    trainer, model, loader, criterion
):
    wrapped = Mock(wraps=model.eval())
    optimizer = Mock()
    trainer.train_epoch(wrapped, loader, optimizer, criterion)
    wrapped.train.assert_called_once()
    assert optimizer.mock_calls == [call.zero_grad(), call.step()] * len(loader)


def test_validate_epoch_uses_eval_mode_without_grad(trainer, model, loader, criterion):
    before = snapshot(model)
    wrapped = Mock(wraps=model.train())
    spy_criterion = Mock(wraps=criterion)
    trainer.validate_epoch(wrapped, loader, spy_criterion)
    wrapped.eval.assert_called_once()
    assert not any(c.args[0].requires_grad for c in spy_criterion.call_args_list)
    assert params_equal(before, snapshot(model))


def test_run_trains_then_validates_each_epoch(trainer, model, loader, criterion):
    optimizer = Mock()
    manager = Mock()
    with (
        patch.object(trainer, "train_epoch", return_value=1.0) as train,
        patch.object(trainer, "validate_epoch", return_value=2.0) as validate,
    ):
        manager.attach_mock(train, "train_epoch")
        manager.attach_mock(validate, "validate_epoch")
        trainer.run(model, optimizer, criterion, loader, loader)
    expected = [
        call.train_epoch(model, loader, optimizer, criterion),
        call.validate_epoch(model, loader, criterion),
    ] * trainer.epochs
    assert manager.mock_calls == expected


def test_run_logs_each_epoch(trainer, model, loader, criterion, caplog):
    with (
        patch.object(trainer, "train_epoch", return_value=1.0),
        patch.object(trainer, "validate_epoch", return_value=2.0),
        caplog.at_level(logging.INFO, logger="resnet.training.trainer"),
    ):
        trainer.run(model, Mock(), criterion, loader, loader)
    assert [r.getMessage() for r in caplog.records] == [
        "Epoch 1/2 - train loss: 1.000, val loss: 2.000",
        "Epoch 2/2 - train loss: 1.000, val loss: 2.000",
    ]
