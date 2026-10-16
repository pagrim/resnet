import io
import logging
import re
from unittest.mock import patch

import pytest

from resnet.training.train import add_file_handler


@pytest.fixture
def log_stream():
    return io.StringIO()


@pytest.fixture
def mock_file_handler(log_stream, caplog):
    # pytest attaches handlers to the root logger before train.py is imported,
    # so its basicConfig call is a no-op and the root logger stays at WARNING.
    caplog.set_level(logging.DEBUG)
    root = logging.getLogger()
    before = set(root.handlers)
    with patch(
        "resnet.training.train.logging.FileHandler",
        side_effect=lambda path: logging.StreamHandler(log_stream),
    ) as mock_cls:
        add_file_handler()
    (handler,) = set(root.handlers) - before
    yield mock_cls
    root.removeHandler(handler)


def test_add_file_handler_uses_timestamped_log_path(mock_file_handler):
    (path,) = mock_file_handler.call_args.args
    assert re.fullmatch(r"training_logs/training_\d{8}_\d{6}\.log", path)


def test_file_handler_writes_all_levels(mock_file_handler, log_stream):
    logger = logging.getLogger("resnet.training.train")
    logger.debug("debug message")
    logger.info("info message")
    logger.warning("warning message")
    logger.error("error message")
    logger.critical("critical message")
    levels = re.findall(r"\] (\w+): \w+ message", log_stream.getvalue())
    assert levels == ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def test_file_handler_captures_other_loggers(mock_file_handler, log_stream):
    logging.getLogger("resnet.training.trainer").debug("from trainer")
    assert "[resnet.training.trainer] DEBUG: from trainer" in log_stream.getvalue()
