from pathlib import Path
from typing import Any

import mlflow


class MlflowTracker:
    """MLflow implementation of ExperimentTracker."""

    def __init__(self, tracking_uri: str) -> None:
        mlflow.set_tracking_uri(tracking_uri)

    def start_run(self, experiment_name: str, run_name: str | None = None) -> None:
        """Create or select experiment and start an MLflow run."""
        mlflow.set_experiment(experiment_name)
        mlflow.start_run(run_name=run_name)

    def log_params(self, params: dict[str, Any]) -> None:
        """Log flat parameter dictionary to active MLflow run."""
        mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log metric dictionary to active MLflow run."""
        mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, local_path: Path) -> None:
        """Upload local file as an artifact to active MLflow run."""
        mlflow.log_artifact(str(local_path))

    def end_run(self) -> None:
        """End active MLflow run."""
        mlflow.end_run()
