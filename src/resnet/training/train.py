import logging
from datetime import datetime

from torch import nn, optim
from torchvision import models
from tzlocal import get_localzone

from resnet.training.args import parse_args
from resnet.training.trainer import CifarTrainer

logger = logging.getLogger(__name__)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[console_handler],
)

TRAINERS = {"cifar": CifarTrainer}


def add_file_handler() -> None:
    """Sends all log levels from all loggers to training_<timestamp>.log."""
    zone = get_localzone()
    timestamp = datetime.now(tz=zone).strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(f"training_logs/training_{timestamp}.log")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    )
    logging.getLogger().addHandler(file_handler)


def main(argv: list[str] | None = None):
    add_file_handler()
    args = parse_args(argv)
    trainer_cls = TRAINERS[args.trainer]
    trainer = trainer_cls(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    train_loader, valid_loader = trainer.load_data()

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, trainer.NUM_CLASSES)
    model = model.to(trainer.device)

    optimizer = optim.SGD(model.parameters(), lr=trainer.learning_rate)
    criterion = nn.CrossEntropyLoss()

    logger.info("Training ResNet18 on CIFAR10 for %d epochs", trainer.epochs)
    trainer.run(model, optimizer, criterion, train_loader, valid_loader)
    training_completion_time = datetime.now(tz=get_localzone()).strftime("%Y%m%d%H%M%S")
    logger.info(f"Training complete at {training_completion_time}")
    trainer.save_model(
        model,
        train_loader.dataset.classes,
        trainer.DATASET,
        args.output_dir,
        f"resnet18_{args.trainer}_{training_completion_time}.pt",
    )


if __name__ == "__main__":
    main()
