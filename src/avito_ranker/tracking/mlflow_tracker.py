from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import urlopen

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


class MlflowTracker:
    """MLflow implementation of ExperimentTracker."""

    def __init__(self, tracking_uri: str) -> None:
        self._tracking_uri = tracking_uri
        self.run_id: str | None = None
        self._client = MlflowClient(tracking_uri=tracking_uri)
        self._active_run_id: str | None = None

    def start_run(self, experiment_name: str, run_name: str | None = None) -> None:
        """Create or select experiment and start an MLflow run."""
        if self._active_run_id is not None:
            raise RuntimeError("This tracker already has an active run")
        self.run_id = None
        try:
            if urlsplit(self._tracking_uri).scheme in {"http", "https"}:
                with urlopen(f"{self._tracking_uri.rstrip('/')}/health", timeout=5):
                    pass
            experiment = self._client.get_experiment_by_name(experiment_name)
            if experiment is None:
                try:
                    experiment_id = self._client.create_experiment(experiment_name)
                except MlflowException as error:
                    if error.error_code != "RESOURCE_ALREADY_EXISTS":
                        raise
                    experiment = self._client.get_experiment_by_name(experiment_name)
                    if experiment is None:
                        raise
                    experiment_id = experiment.experiment_id
            else:
                experiment_id = experiment.experiment_id
            run = self._client.create_run(experiment_id, run_name=run_name)
            self.run_id = self._active_run_id = run.info.run_id
        except Exception as error:
            raise RuntimeError(
                f"Could not start an MLflow run at {self._tracking_uri}. "
                "Check MLFLOW_TRACKING_URI and the tracking server."
            ) from error

    def log_params(self, params: dict[str, Any]) -> None:
        """Log flat parameter dictionary to active MLflow run."""
        run_id = self._require_active_run()
        for name, value in params.items():
            self._client.log_param(run_id, name, value)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log metric dictionary to active MLflow run."""
        run_id = self._require_active_run()
        for name, value in metrics.items():
            self._client.log_metric(run_id, name, value, step=step)

    def log_artifact(self, local_path: Path) -> None:
        """Upload local file as an artifact to active MLflow run."""
        self._client.log_artifact(self._require_active_run(), str(local_path))

    def end_run(self, *, failed: bool = False) -> None:
        """End active MLflow run."""
        run_id = self._require_active_run()
        self._client.set_terminated(run_id, status="FAILED" if failed else "FINISHED")
        self._active_run_id = None

    def _require_active_run(self) -> str:
        if self._active_run_id is None:
            raise RuntimeError("Start a run before logging or terminating it")
        return self._active_run_id

    @contextmanager
    def run(self, experiment_name: str, run_name: str | None = None) -> Iterator[None]:
        """Close the run with the status of the tracked operation."""
        self.start_run(experiment_name, run_name)
        try:
            yield
        except BaseException as error:
            try:
                self.end_run(failed=True)
            except Exception as tracking_error:
                error.add_note(f"Could not mark the tracking run as failed: {tracking_error}")
            raise
        else:
            self.end_run()
