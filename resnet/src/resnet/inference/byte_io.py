from io import BytesIO

import requests
from fastapi import HTTPException
from requests.exceptions import ConnectionError, MissingSchema, Timeout

# User agents not represting a browser are blocked by many wesbites
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/*,*/*;q=0.8",
}
TIMEOUT_SECONDS = 10


def build_bytes_io(image_url: str):
    try:
        response = requests.get(image_url, headers=HEADERS, timeout=TIMEOUT_SECONDS)
    except MissingSchema as ms:
        raise HTTPException(
            400,
            f"Image url caused missing schema error: {ms}",
        )
    except (ConnectionError, Timeout) as ce:
        raise HTTPException(
            502,
            f"Image url caused connection error: {ce}",
        )
    if response.status_code == 404:
        raise HTTPException(404, f"Image not found at url {image_url}")
    if response.status_code != 200 or not response.content:
        raise HTTPException(
            502,
            f"Image site host returned {response.status_code} fetching image at url {image_url}",
        )
    img_bytes_io = BytesIO(response.content)
    return img_bytes_io
