"""Submit a ResNet training job to the cluster's Kubeflow Trainer.

Submit options (image, runtime, resources) are parsed here. All other flags
are training flags: they are checked with the training parser and passed
unchanged to `resnet.training.train.main` in the pod.

Usage:
    uv run python scripts/submit_training.py --cpu 4 --epochs 2 --batch-size 128
"""

import argparse

from kubeflow.trainer import CustomTrainer, KubernetesBackendConfig, TrainerClient
from kubeflow.trainer.options import (
    ContainerPatch,
    JobSetSpecPatch,
    JobSetTemplatePatch,
    JobSpecPatch,
    JobTemplatePatch,
    PodSpecPatch,
    PodTemplatePatch,
    ReplicatedJobPatch,
    RuntimePatch,
    TrainingRuntimeSpecPatch,
)

from resnet.training.args import parse_args as parse_training_args

NAMESPACE = "training"
PVC_NAME = "resnet-training"
# Dirs that train.py writes to, relative to the image's /app working dir.
PERSISTED_DIRS = ("data", "models", "training_logs")
# UID/GID of the `app` user in Dockerfile.training.
APP_GID = 1000


def train_resnet(argv: list[str]):
    """Runs training inside the TrainJob pod.

    The SDK sends only this function's source to the pod, so imports must be
    inside it and the `resnet` package must already be in the image.
    """
    from resnet.training.train import main

    main(argv)


def _volume_name(dir_name: str) -> str:
    """Volume names must be DNS labels, so underscores become dashes."""
    return f"training-mount-{dir_name.replace('_', '-')}"


def pvc_patch(claim_name: str) -> RuntimePatch:
    """Mounts the PVC into the trainer pods at the dirs train.py writes to.

    Each dir gets its own volume (all on the same claim) and a subPath.
    Mount names must be unique because the TrainJob CRD keys volumeMounts
    by name. fsGroup lets the image's non-root user write to the volume.
    """
    pod = PodSpecPatch(
        volumes=[
            {
                "name": _volume_name(d),
                "persistentVolumeClaim": {"claimName": claim_name},
            }
            for d in PERSISTED_DIRS
        ],
        security_context={"fsGroup": APP_GID},
        containers=[
            ContainerPatch(
                # Container name from the torch-distributed runtime.
                name="node",
                volume_mounts=[
                    {
                        "name": _volume_name(d),
                        "mountPath": f"/app/{d}",
                        "subPath": d,
                    }
                    for d in PERSISTED_DIRS
                ],
            )
        ],
    )
    node = ReplicatedJobPatch(
        name="node",
        template=JobTemplatePatch(
            spec=JobSpecPatch(template=PodTemplatePatch(spec=pod))
        ),
    )
    return RuntimePatch(
        training_runtime_spec=TrainingRuntimeSpecPatch(
            template=JobSetTemplatePatch(spec=JobSetSpecPatch(replicated_jobs=[node]))
        )
    )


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
    client = TrainerClient(backend_config=KubernetesBackendConfig(namespace=NAMESPACE))

    job_name = client.train(
        runtime=client.get_runtime(args.runtime),
        trainer=CustomTrainer(
            func=train_resnet,
            func_args={"argv": training_argv},
            image=args.image,
            num_nodes=1,
            resources_per_node={"cpu": args.cpu, "memory": args.memory},
        ),
        options=[pvc_patch(PVC_NAME)],
    )
    print(f"Submitted TrainJob: {job_name}")

    if args.no_follow:
        return

    for line in client.get_job_logs(job_name, follow=True):
        print(line, end="" if line.endswith("\n") else "\n")


if __name__ == "__main__":
    main()
