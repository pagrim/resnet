import logging
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

logger = logging.getLogger(__name__)


class Trainer:
    def __init__(self, epochs: int, learning_rate: float, seed: int, batch_size: int):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.seed = seed
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._set_seed()

    def _set_seed(self):
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True
        np.random.seed(self.seed)
        random.seed(self.seed)

    def train_epoch(self, model, loader, optimizer, criterion) -> float:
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


class CifarTrainer(Trainer):
    NUM_CLASSES = 10

    def load_data(self, data_dir: str = "data") -> tuple[DataLoader, DataLoader]:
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
