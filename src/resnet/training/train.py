import logging

from torch import nn, optim
from torchvision import models

from resnet.training.args import parse_args
from resnet.training.trainer import CifarTrainer

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

TRAINERS = {"cifar": CifarTrainer}


def main():
    args = parse_args()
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
    logger.info("Training complete")
    trainer.save_model(model, args.output_dir, f"resnet18_{args.trainer}.pt")


if __name__ == "__main__":
    main()
