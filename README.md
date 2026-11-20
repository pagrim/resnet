# resnet

## Summary

This project serves and trains ResNet18 image classifiers:

- **Inference**: a FastAPI service that classifies an image from a URL using the pretrained ImageNet ResNet18 from `torchvision`.
- **Training**: a pipeline that trains ResNet18 from scratch on CIFAR-10. It runs locally, in Docker, or as a job on Kubeflow Trainer in a Kubernetes cluster.

## Project layout

The repo holds two uv projects:

- `resnet/`: the `resnet` package. It contains everything that goes into the Docker images, and nothing else:
  - `src/resnet/inference/`: the FastAPI app (`app.py`), image download, preprocessing and prediction
  - `src/resnet/training/`: the training entrypoint, flags and trainer classes
  - `tests/`: the pytest suite
  - `Dockerfile.inference`, `Dockerfile.training`: the images, built with `resnet/` as the build context
  - `pyproject.toml`, `uv.lock`: the image dependencies
- The repo root: local tooling. Its `pyproject.toml` installs `resnet` (editable) plus the Kubeflow SDK and pre-commit.
  - `scripts/`: submitting training jobs to Kubeflow Trainer and fetching their logs
  - `Taskfile.yml`: the tasks below
  - `.github/workflows/`: CI that builds and pushes the images

Each project has its own `uv.lock`. Commands run from the repo root use the root project, which includes `resnet`.

## Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- [Task](https://taskfile.dev/)
- Docker, for building and running the images
- For training on Kubernetes: [minikube](https://minikube.sigs.k8s.io/) with [Kubeflow Trainer](https://www.kubeflow.org/docs/components/trainer/) installed, and the ml-infra chart deployed

## Setup

Install the dependencies and the pre-commit hooks:

```sh
uv sync                        # root project: resnet + scripts + dev tools
(cd resnet && uv sync)         # resnet project, used by `task test`
task install-precommit-hooks
```

Run `task` to list every available task with its description.

## Inference

### Running locally

```sh
task start-dev
```

This starts the FastAPI dev server on `localhost:8000`. On startup the app downloads the ResNet18 ImageNet weights into `TORCH_HUB_DIR`, which the task sets to `resnet/src/torch_models`. It also downloads the ImageNet class labels.

### API

`POST /predict` takes the URL of an image and returns the predicted ImageNet class. To send a request to the local server:

```sh
IMG_URL=https://example.com/dog.jpg task send-local-request
```

`GET /health` returns `ok` when the service is up.

### Docker

```sh
task docker-build-inference   # builds resnet-inference:local
task docker-serve             # serves the image on port 8000
```
The images are built tagged as `local` which also means the kubernetes cluster will expect them to be available locally and not try to pull them.

## Training

Training fits ResNet18 (no pretrained weights) on CIFAR-10 with SGD and cross-entropy loss. It uses CUDA when available and falls back to the CPU otherwise.

### Training flags

To list the training flags:

```sh
uv run python -m resnet.training.train --help
```

### Outputs

Paths are relative to the working directory:

- `data/`: the CIFAR-10 dataset, downloaded on the first run
- `models/resnet18_cifar.pt`: the trained model's state dict
- `training_logs/training_<timestamp>.log`: the full debug log of the run (the console only shows `INFO` and above)

### Running locally

```sh
task train-minimal
```

This runs a 2-epoch training. To set the flags yourself, run the module directly:

```sh
uv run python -m resnet.training.train --epochs 5 --batch-size 128
```

### Docker

```sh
task docker-build-training   # builds resnet-training:local
task docker-train            # runs a 2-epoch training in the image
```

`task docker-train` mounts `./models` and `./training_logs` into the container, so the model and logs stay on your machine after the container exits.

## Training on Kubernetes (Kubeflow Trainer)

### Cluster requirements

The ml-infra repo's `ml-chart` sets these up:

- A `training` namespace
- A PersistentVolumeClaim named `training-pvc` in that namespace
- The `resnet-torch` training runtime (`ml-chart/templates/training-runtime.yaml`). It sets the default image and resources, and mounts the PVC's `data`, `models` and `training_logs` subdirectories into the training pod, so the dataset, model and logs are kept after the pod exits.

### Loading the images

Build the images, then load them into minikube:

```sh
task docker-build-training
task docker-build-inference
task minikube-load-images
```

### Submitting a job

```sh
task submit-training -- --cpu 4 --epochs 2 --batch-size 128
```

The submit script reads its own options (image, runtime, resources) and passes every other flag to training unchanged. It checks the training flags before submitting, so bad flags fail locally instead of in the pod. To list the submit options:

```sh
task submit-training -- --help
```

For the training flags, see [Training flags](#training-flags).

The script prints the TrainJob name and then streams the job's logs unless you pass `--no-follow`.

### Fetching logs

```sh
JOB_ID=<job name> task fetch-training-logs
```

## Testing

```sh
task test
```

The tests run in the `resnet` project, from the `resnet/` directory.

## CI

`.github/workflows/build-push-images.yaml` builds both images and pushes them to `ghcr.io/<owner>/resnet-inference` and `ghcr.io/<owner>/resnet-training`. It runs on pull requests and pushes to `main` that change `resnet/` or the workflow.

- Images are tagged with the short hash of the `resnet/` git tree (`git rev-parse --short HEAD:resnet`). The tag only changes when the image contents change, and the build is skipped if that tag already exists.
- On `main`, `latest` is pointed at the image for the current tree hash.
