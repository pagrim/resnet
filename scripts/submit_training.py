"""Submit a ResNet training job to the cluster's Kubeflow Trainer.

Submit options (image, runtime, resources) are parsed here. All other flags
are training flags: they are checked with the training parser and passed
unchanged to `resnet.training.train.main` in the pod.

Usage:
    uv run python scripts/submit_training.py --cpu 4 --epochs 2 --batch-size 128
"""

import argparse

from kubeflow.trainer import CustomTrainer, TrainerClient

from resnet.training.args import parse_args as parse_training_args


def train_resnet(argv: list[str]):
    """Runs training inside the TrainJob pod.

    The SDK sends only this function's source to the pod, so imports must be
    inside it and the `resnet` package must already be in the image.
    """
    from resnet.training.train import main

    main(argv)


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
    parser.add_argument("--image", type=str, default="resnet-training:local")
    parser.add_argument("--runtime", type=str, default="torch-distributed")
    parser.add_argument("--cpu", type=str, default="2")
    parser.add_argument("--memory", type=str, default="4Gi")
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
    client = TrainerClient()

    job_name = client.train(
        runtime=client.get_runtime(args.runtime),
        trainer=CustomTrainer(
            func=train_resnet,
            func_args={"argv": training_argv},
            image=args.image,
            num_nodes=1,
            resources_per_node={"cpu": args.cpu, "memory": args.memory},
        ),
    )
    print(f"Submitted TrainJob: {job_name}")

    if args.no_follow:
        return

    for line in client.get_job_logs(job_name, follow=True):
        print(line, end="" if line.endswith("\n") else "\n")


if __name__ == "__main__":
    main()
