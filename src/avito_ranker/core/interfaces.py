from pathlib import Path
from typing import Any, Protocol, Self

import numpy as np
from numpy.typing import NDArray


class ExperimentTracker(Protocol):
    """Port for experiment tracking backends."""

    def start_run(self, experiment_name: str, run_name: str | None = None) -> None: ...

    def log_params(self, params: dict[str, Any]) -> None: ...

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...

    def log_artifact(self, local_path: Path) -> None: ...

    def end_run(self, *, failed: bool = False) -> None: ...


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

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float] | None: ...

    def save_artifacts(self, output_dir: Path) -> list[Path]: ...


class FeatureView(Protocol):
    """Port for modular feature groups with canonical fit/transform/fit_transform."""

    @property
    def name(self) -> str: ...

    @property
    def output_cols(self) -> list[str]: ...

    def fit(self, df: Any) -> Self: ...

    def transform(self, df: Any) -> Any: ...

    def fit_transform(self, df: Any) -> Any: ...
