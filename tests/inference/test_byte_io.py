from resnet.inference.byte_io import fetch_labels


def test_fetch_labels():
    labels = fetch_labels()
    assert len(labels) == 1000
