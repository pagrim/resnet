import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from pydantic import BaseModel

from resnet.inference.byte_io import build_bytes_io
from resnet.inference.model_load import load_model
from resnet.inference.predict import calculate_prediction
from resnet.inference.transform import TRANSFORMS

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.labels, dataset = load_model()
    app.state.transform = TRANSFORMS[dataset]()
    logger.info(
        "Started application, loaded model, labels & transformation for dataset %s",
        dataset,
    )
    yield
    app.state.model = None
    app.state.labels = None
    app.state.transform = None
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
    model_input = app.state.transform.to_input(bio=bio)
    output = model(model_input)
    logger.debug("Output shape: %s", output.shape)
    labels = fast_api_request.app.state.labels
    predicted_category = calculate_prediction(output, labels)
    return PredictionResponse(prediction=predicted_category)


@app.get("/health")
def health():
    return Response(content="ok", status_code=200)
