from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray


class ExperimentTracker(Protocol):
    """Port for experiment tracking backends."""

    def start_run(self, experiment_name: str, run_name: str | None = None) -> None: ...

    def log_params(self, params: dict[str, Any]) -> None: ...

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...

    def log_artifact(self, local_path: Path) -> None: ...

    def end_run(self) -> None: ...


class ExperimentAdapter(Protocol):
    """Port for model-specific training, inference, and artifact serialization."""

    def get_params(self) -> dict[str, Any]: ...

    def fit(
        self,
        x_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
        train_groups: NDArray[np.int64],
        x_val: NDArray[np.float64] | None = None,
        y_val: NDArray[np.float64] | None = None,
        val_groups: NDArray[np.int64] | None = None,
    ) -> None: ...

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]: ...

    def save_artifacts(self, output_dir: Path) -> list[Path]: ...
