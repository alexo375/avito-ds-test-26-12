from pathlib import Path
from typing import Any


class NullTracker:
    """No-op ExperimentTracker for unit tests and dry runs."""

    def start_run(self, experiment_name: str, run_name: str | None = None) -> None:
        """No-op."""

    def log_params(self, params: dict[str, Any]) -> None:
        """No-op."""

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """No-op."""

    def log_artifact(self, local_path: Path) -> None:
        """No-op."""

    def end_run(self, *, failed: bool = False) -> None:
        """No-op."""
