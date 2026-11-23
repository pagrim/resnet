"""Submit a ResNet training job to the cluster's Kubeflow Trainer.

Submit options (image, runtime, resources) are parsed here. All other flags
are training flags: they are checked with the training parser and passed
unchanged to `resnet.training.train.main` in the pod.

The runtime (image, PVC mounts, default resources) is defined in the
ml-infra repo's `ml-chart/templates/training-runtime.yaml`.

Usage:
    uv run python scripts/submit_training.py --cpu 4 --epochs 2 --batch-size 128
"""

import argparse

from kubeflow.trainer import CustomTrainer, KubernetesBackendConfig, TrainerClient
from resnet.training.args import parse_args as parse_training_args

NAMESPACE = "training"


def train_resnet(argv: list[str]):
    """Runs training inside the TrainJob pod.

    The SDK sends only this function's source to the pod, so imports must be
    inside it and the `resnet` package must already be in the image.
    """
    from resnet.common.config import Dataset
    from resnet.training.trainer import Trainer
    from torchvision import models

    classes = ["cat", "dog", "frog"]
    model = models.resnet18(weights=None)
    trainer = Trainer(epochs=1, learning_rate=0.1, seed=0, batch_size=1)
    trainer.save_model(model, classes, Dataset.CIFAR10, "model.pt")


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """Splits the command line into submit options and training flags.

    Returns:
        A `(submit_args, training_argv)` tuple.
    """
    parser = argparse.ArgumentParser(
        description="Submit a ResNet TrainJob",
        epilog="Any other flags are training flags; see "
        "`python -m resnet.training.train --help`.",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Override the runtime's training image",
    )
    parser.add_argument("--runtime", type=str, default="resnet-torch")
    parser.add_argument("--cpu", type=str, help="Override the runtime's CPU request")
    parser.add_argument(
        "--memory", type=str, help="Override the runtime's memory request"
    )
    parser.add_argument(
        "--no-follow",
        action="store_true",
        help="Submit the job and exit without streaming its logs",
    )
    submit_args, training_argv = parser.parse_known_args(argv)

    # Fail here on bad training flags instead of in the pod.
    parse_training_args(training_argv)
    return submit_args, training_argv


def main():
    args, training_argv = parse_args()
    resources = {k: v for k, v in {"cpu": args.cpu, "memory": args.memory}.items() if v}
    client = TrainerClient(backend_config=KubernetesBackendConfig(namespace=NAMESPACE))

    job_name = client.train(
        runtime=client.get_runtime(args.runtime),
        trainer=CustomTrainer(
            func=train_resnet,
            func_args={"argv": training_argv},
            image=args.image,
            num_nodes=1,
            resources_per_node=resources or None,
        ),
    )
    print(f"Submitted TrainJob: {job_name}")

    if args.no_follow:
        return

    for line in client.get_job_logs(job_name, follow=True):
        print(line, end="" if line.endswith("\n") else "\n")


if __name__ == "__main__":
    main()
