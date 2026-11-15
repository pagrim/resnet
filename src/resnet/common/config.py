from enum import StrEnum


class Dataset(StrEnum):
    """Datasets a served model can be trained on. Picks labels and preprocessing."""

    IMAGENET1K = "imagenet1k"
    CIFAR10 = "cifar10"
