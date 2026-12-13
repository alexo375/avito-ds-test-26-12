import pickle
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class LinearRankerAdapter:
    """Pointwise linear baseline using SimpleImputer, StandardScaler, and Ridge."""

    def __init__(self, alpha: float = 1.0) -> None:
        self._alpha = alpha
        self._pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=alpha)),
            ]
        )

    def get_params(self) -> dict[str, Any]:
        """Return adapter parameters."""
        return {"adapter": "linear_ridge", "alpha": self._alpha}

    def fit(
        self,
        x_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
        train_groups: NDArray[np.int64],
        x_val: NDArray[np.float64] | None = None,
        y_val: NDArray[np.float64] | None = None,
        val_groups: NDArray[np.int64] | None = None,
    ) -> None:
        """Fit Ridge regression on numeric features."""
        self._pipeline.fit(x_train, y_train)

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict continuous relevance scores."""
        return np.asarray(self._pipeline.predict(x), dtype=np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float] | None:
        """Return absolute Ridge coefficients sorted descending."""
        coefs = np.abs(self._pipeline.named_steps["regressor"].coef_)
        pairs = sorted(zip(feature_names, coefs.tolist(), strict=True), key=lambda p: -p[1])
        return {k: float(v) for k, v in pairs}

    def save_artifacts(self, output_dir: Path) -> list[Path]:
        """Serialize fitted sklearn pipeline to output_dir."""
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "linear_ranker.pkl"
        with model_path.open("wb") as file:
            pickle.dump(self._pipeline, file)
        return [model_path]
