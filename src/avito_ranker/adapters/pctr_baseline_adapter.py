from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


class PctrBaselineAdapter:
    """Zero-training baseline that ranks items by the first feature column (pctr)."""

    def __init__(self, pctr_col_index: int = 0) -> None:
        self._pctr_col_index = pctr_col_index

    def get_params(self) -> dict[str, Any]:
        """Return adapter parameters."""
        return {"adapter": "pctr_baseline", "pctr_col_index": self._pctr_col_index}

    def fit(
        self,
        x_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
        train_groups: NDArray[np.int64],
        x_val: NDArray[np.float64] | None = None,
        y_val: NDArray[np.float64] | None = None,
        val_groups: NDArray[np.int64] | None = None,
    ) -> None:
        """No-op for zero-training baseline."""

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return pctr column as ranking score."""
        return np.asarray(x[:, self._pctr_col_index], dtype=np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float] | None:
        """No feature importance for zero-training baseline."""
        return None

    def save_artifacts(self, output_dir: Path) -> list[Path]:
        """No model weights to save."""
        return []
