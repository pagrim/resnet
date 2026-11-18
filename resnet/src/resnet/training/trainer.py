"""Training utilities for image classification models."""

import io
import logging
import random

import boto3
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

from resnet.common.config import Dataset

logger = logging.getLogger(__name__)

MODEL_BUCKET = "ml-model"


class Trainer:
    """Generic training loop for PyTorch classification models.

    Handles device selection, seeding, and running training and validation
    epochs. Subclasses provide dataset-specific data loading.

    Attributes:
        epochs: Number of epochs to train for.
        learning_rate: Learning rate for the optimizer.
        seed: Random seed used for reproducibility.
        batch_size: Number of samples per batch.
        device: Device on which training runs (CUDA if available, else CPU).
    """

    def __init__(self, epochs: int, learning_rate: float, seed: int, batch_size: int):
        """Initializes the trainer and seeds all random number generators.

        Args:
            epochs: Number of epochs to train for.
            learning_rate: Learning rate for the optimizer.
            seed: Random seed used for reproducibility.
            batch_size: Number of samples per batch.
        """
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.seed = seed
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._set_seed()

    def _set_seed(self):
        """Seeds PyTorch, CUDA, NumPy and Python random number generators."""
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True
        np.random.seed(self.seed)
        random.seed(self.seed)

    def train_epoch(self, model, loader, optimizer, criterion) -> float:
        """Trains the model for a single epoch.

        Args:
            model: The model to train.
            loader: DataLoader yielding `(images, labels)` training batches.
            optimizer: Optimizer used to update the model parameters.
            criterion: Loss function comparing model outputs to labels.

        Returns:
            The average training loss per batch over the epoch.
        """
        model.train()
        running_loss = 0.0
        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        return running_loss / len(loader)

    def validate_epoch(self, model, loader, criterion) -> float:
        """Evaluates the model on the validation set without updating weights.

        Args:
            model: The model to evaluate.
            loader: DataLoader yielding `(images, labels)` validation batches.
            criterion: Loss function comparing model outputs to labels.

        Returns:
            The average validation loss per batch.
        """
        model.eval()
        running_loss = 0.0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_loss += loss.item()
        return running_loss / len(loader)

    def run(self, model, optimizer, criterion, train_loader, valid_loader):
        """Runs the full training loop, logging losses after each epoch.

        Args:
            model: The model to train.
            optimizer: Optimizer used to update the model parameters.
            criterion: Loss function comparing model outputs to labels.
            train_loader: DataLoader for the training set.
            valid_loader: DataLoader for the validation set.

        Returns:
            The trained model.
        """
        for epoch in range(self.epochs):
            train_loss = self.train_epoch(model, train_loader, optimizer, criterion)
            valid_loss = self.validate_epoch(model, valid_loader, criterion)
            logger.info(
                "Epoch %d/%d - train loss: %.3f, val loss: %.3f",
                epoch + 1,
                self.epochs,
                train_loss,
                valid_loss,
            )
        return model

    def save_model(
        self,
        model,
        classes: list[str],
        dataset: Dataset,
        key: str,
    ) -> str:
        """Uploads the model's state dict, class names and dataset to `MODEL_BUCKET`.

        The S3 client is configured from the environment, e.g.
        `AWS_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.

        Args:
            model: The model to save.
            classes: Class names, indexed by the model's output position.
            dataset: The dataset the model was trained on.
            key: Object key to write in the bucket, e.g. `resnet18_cifar.pt`.

        Returns:
            The S3 URI the model was written to.
        """
        buffer = io.BytesIO()
        # Store the dataset as a plain string: weights_only loading rejects enums.
        torch.save(
            {
                "classes": classes,
                "dataset": dataset.value,
                "state_dict": model.state_dict(),
            },
            buffer,
        )
        boto3.client("s3").put_object(
            Bucket=MODEL_BUCKET, Key=key, Body=buffer.getvalue()
        )
        uri = f"s3://{MODEL_BUCKET}/{key}"
        logger.info("Saved model to %s", uri)
        return uri


class CifarTrainer(Trainer):
    """Trainer for the CIFAR-10 dataset.

    Attributes:
        DATASET: The dataset this trainer trains on.
        NUM_CLASSES: Number of classes in CIFAR-10.
    """

    DATASET = Dataset.CIFAR10
    NUM_CLASSES = 10

    def load_data(self, data_dir: str = "data") -> tuple[DataLoader, DataLoader]:
        """Loads CIFAR-10, downloading it if needed.

        Args:
            data_dir: Directory where the dataset is stored or downloaded to.

        Returns:
            A `(train_loader, valid_loader)` tuple. The training loader
            shuffles its data; the validation loader does not.
        """
        train_dataset = datasets.CIFAR10(
            root=data_dir, train=True, download=True, transform=ToTensor()
        )
        valid_dataset = datasets.CIFAR10(
            root=data_dir, train=False, download=True, transform=ToTensor()
        )
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )
        valid_loader = DataLoader(
            valid_dataset, batch_size=self.batch_size, shuffle=False
        )
        return train_loader, valid_loader
