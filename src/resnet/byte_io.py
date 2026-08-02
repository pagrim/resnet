from io import BytesIO

import requests
from fastapi import HTTPException
from requests.exceptions import ConnectionError, MissingSchema


def build_bytes_io(image_url: str):
    try:
        response = requests.get(image_url)
    except MissingSchema as ms:
        raise HTTPException(
            400,
            f"Image url caused missing schema error: {ms}",
        )
    except ConnectionError as ce:
        raise HTTPException(
            404,
            f"Image url caused connection error: {ce}",
        )
    if response.status_code != 200 or not response.content:
        raise HTTPException(404, f"Unable to locate image at url {image_url}")
    img_bytes_io = BytesIO(response.content)
    return img_bytes_io


LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"


def fetch_labels():
    label_bytes = requests.get(LABELS_URL).content
    bio = BytesIO(label_bytes)
    labels = [s.strip().decode() for s in bio.readlines()]
    return labels
