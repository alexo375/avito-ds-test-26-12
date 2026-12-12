from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import urlopen

import mlflow


class MlflowTracker:
    """MLflow implementation of ExperimentTracker."""

    def __init__(self, tracking_uri: str) -> None:
        self._tracking_uri = tracking_uri
        self.run_id: str | None = None

    def start_run(self, experiment_name: str, run_name: str | None = None) -> None:
        """Create or select experiment and start an MLflow run."""
        try:
            if urlsplit(self._tracking_uri).scheme in {"http", "https"}:
                with urlopen(f"{self._tracking_uri.rstrip('/')}/health", timeout=5):
                    pass
            mlflow.set_tracking_uri(self._tracking_uri)
            mlflow.set_experiment(experiment_name)
            run = mlflow.start_run(run_name=run_name)
            self.run_id = run.info.run_id
        except Exception as error:
            raise RuntimeError(
                f"Could not start an MLflow run at {self._tracking_uri}. "
                "Check MLFLOW_TRACKING_URI and the tracking server."
            ) from error

    def log_params(self, params: dict[str, Any]) -> None:
        """Log flat parameter dictionary to active MLflow run."""
        mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log metric dictionary to active MLflow run."""
        mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, local_path: Path) -> None:
        """Upload local file as an artifact to active MLflow run."""
        mlflow.log_artifact(str(local_path))

    def end_run(self, *, failed: bool = False) -> None:
        """End active MLflow run."""
        mlflow.end_run(status="FAILED" if failed else "FINISHED")
