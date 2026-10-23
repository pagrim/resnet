import sys

from kubeflow.trainer import KubernetesBackendConfig, TrainerClient


def fetch_job_logs(job_name: str, namespace: str):
    trainer_client = TrainerClient(
        backend_config=KubernetesBackendConfig(namespace=namespace)
    )
    return trainer_client.get_job_logs(name=job_name)


if __name__ == "__main__":
    job_name, namespace = sys.argv[1], "training"
    job_logs = fetch_job_logs(job_name=job_name, namespace=namespace)
    print("\n".join(job_logs))
