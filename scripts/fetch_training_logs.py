import sys

from kubeflow.trainer import KubernetesBackendConfig, TrainerClient


def get_trainer_client(namespace: str):
    return TrainerClient(backend_config=KubernetesBackendConfig(namespace=namespace))


def fetch_job_logs(trainer_client: TrainerClient, job_name: str):
    return trainer_client.get_job_logs(name=job_name, follow=True)


if __name__ == "__main__":
    job_name = sys.argv[1]
    trainer_client = get_trainer_client("training")
    job_logs = fetch_job_logs(job_name=job_name, trainer_client=trainer_client)
    print("\n".join(job_logs))
