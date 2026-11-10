import logging
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, Request, Response
from pydantic import BaseModel

from resnet.inference.byte_io import build_bytes_io, fetch_labels
from resnet.inference.predict import calculate_prediction
from resnet.inference.transform import transform_to_input

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)


def load_model():
    torch.hub.set_dir(os.environ["TORCH_HUB_DIR"])
    model = torch.hub.load(
        repo_or_dir="pytorch/vision",
        model="resnet18",
        weights="ResNet18_Weights.IMAGENET1K_V1",
    )
    model.eval()
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    app.state.labels = fetch_labels()
    logger.info("Started application, loaded model and labels")
    yield
    app.state.model = None
    app.state.labels = None
    logger.info("Finished application")


app = FastAPI(lifespan=lifespan)


class PredictionRequest(BaseModel):
    image_url: str


class PredictionResponse(BaseModel):
    prediction: str


@app.post("/predict")
def predict(request: PredictionRequest, fast_api_request: Request):
    image_url = request.image_url
    logger.info("Received image_url: %s", image_url)
    bio = build_bytes_io(image_url)
    model = fast_api_request.app.state.model
    model_input = transform_to_input(bio)
    output = model(model_input)
    logger.debug("Output shape: %s", output.shape)
    labels = fast_api_request.app.state.labels
    predicted_category = calculate_prediction(output, labels)
    return PredictionResponse(prediction=predicted_category)


@app.get("/health")
def health():
    return Response(content="ok", status_code=200)
