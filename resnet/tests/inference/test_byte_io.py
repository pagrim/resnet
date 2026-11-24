from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from requests.exceptions import ConnectionError, Timeout
from resnet.inference.byte_io import HEADERS, build_bytes_io

URL = "https://example.com/dog.jpg"


def _response(status_code: int, content: bytes = b"img") -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.content = content
    return response


@patch("resnet.inference.byte_io.requests.get")
def test_sends_browser_headers_and_timeout(mock_get):
    mock_get.return_value = _response(200, b"bytes")

    bio = build_bytes_io(URL)

    assert bio.read() == b"bytes"
    _, kwargs = mock_get.call_args
    assert kwargs["headers"] == HEADERS
    assert "python-requests" not in kwargs["headers"]["User-Agent"]
    assert kwargs["timeout"] > 0


@pytest.mark.parametrize(
    ("upstream_status", "expected_status"),
    [(404, 404), (403, 502), (500, 502)],
)
@patch("resnet.inference.byte_io.requests.get")
def test_upstream_status_mapping(mock_get, upstream_status, expected_status):
    mock_get.return_value = _response(upstream_status)

    with pytest.raises(HTTPException) as exc_info:
        build_bytes_io(URL)

    assert exc_info.value.status_code == expected_status
    if expected_status == 502:
        assert str(upstream_status) in exc_info.value.detail


@patch("resnet.inference.byte_io.requests.get")
def test_empty_content_is_502(mock_get):
    mock_get.return_value = _response(200, b"")

    with pytest.raises(HTTPException) as exc_info:
        build_bytes_io(URL)

    assert exc_info.value.status_code == 502


@pytest.mark.parametrize("error", [ConnectionError("boom"), Timeout("slow")])
@patch("resnet.inference.byte_io.requests.get")
def test_connection_errors_are_502(mock_get, error):
    mock_get.side_effect = error

    with pytest.raises(HTTPException) as exc_info:
        build_bytes_io(URL)

    assert exc_info.value.status_code == 502


def test_missing_schema_is_400():
    with pytest.raises(HTTPException) as exc_info:
        build_bytes_io("not-a-url")

    assert exc_info.value.status_code == 400
