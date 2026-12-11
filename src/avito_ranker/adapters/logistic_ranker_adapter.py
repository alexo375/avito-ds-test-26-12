import pickle
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class LogisticRankerAdapter:
    """Pointwise LogisticRegression baseline on binary target > 0 with optional target weights."""

    def __init__(
        self, c: float = 1.0, max_iter: int = 500, use_target_weights: bool = True
    ) -> None:
        self._c = c
        self._max_iter = max_iter
        self._use_target_weights = use_target_weights
        self._pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(C=c, max_iter=max_iter)),
            ]
        )

    def get_params(self) -> dict[str, Any]:
        """Return adapter parameters."""
        return {
            "adapter": "logistic_regression",
            "C": self._c,
            "max_iter": self._max_iter,
            "use_target_weights": self._use_target_weights,
        }

    def fit(
        self,
        x_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
        train_groups: NDArray[np.int64],
        x_val: NDArray[np.float64] | None = None,
        y_val: NDArray[np.float64] | None = None,
        val_groups: NDArray[np.int64] | None = None,
    ) -> None:
        """Fit logistic regression on binary (target > 0) labels."""
        y_bin = (y_train > 0).astype(np.int64)
        sample_weight = np.where(y_train > 0, y_train, 1.0) if self._use_target_weights else None
        self._pipeline.fit(x_train, y_bin, classifier__sample_weight=sample_weight)

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return positive-class probability as ranking score."""
        probs = self._pipeline.predict_proba(x)[:, 1]
        return np.asarray(probs, dtype=np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float] | None:
        """Return absolute LogisticRegression coefficients sorted descending."""
        coefs = np.abs(self._pipeline.named_steps["classifier"].coef_[0])
        pairs = sorted(zip(feature_names, coefs.tolist(), strict=True), key=lambda p: -p[1])
        return {k: float(v) for k, v in pairs}

    def save_artifacts(self, output_dir: Path) -> list[Path]:
        """Serialize fitted sklearn pipeline to output_dir."""
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "logistic_ranker.pkl"
        with model_path.open("wb") as file:
            pickle.dump(self._pipeline, file)
        return [model_path]
