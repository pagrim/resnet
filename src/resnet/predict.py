import logging

import torch

logger = logging.getLogger(__name__)


def calculate_prediction(output, labels):
    logger.debug("Output shape: %s", output.shape)
    probs = torch.nn.functional.softmax(output[0], dim=0)
    logger.debug("Probs shape %s", probs.shape)
    max_idx = torch.argmax(probs)
    logger.debug("Max index: %d", max_idx)
    predicted_category = str(labels[max_idx])
    return predicted_category
