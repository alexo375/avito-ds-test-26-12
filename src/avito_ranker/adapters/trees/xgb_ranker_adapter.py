from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from numpy.typing import NDArray


class XgbRankerAdapter:
    """XGBoost ranking adapter supporting rank:ndcg and rank:pairwise."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "objective": "rank:ndcg",
            "eval_metric": "ndcg@10",
            "learning_rate": 0.05,
            "max_depth": 6,
            "n_estimators": 1000,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
            "early_stopping_rounds": 50,
        }
        self._params = {**defaults, **(params or {})}
        self._model = xgb.XGBRanker(**self._params)

    def get_params(self) -> dict[str, Any]:
        """Return adapter parameters."""
        return {"adapter": "xgb_ranker", **self._params}

    def fit(
        self,
        x_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
        train_groups: NDArray[np.int64],
        x_val: NDArray[np.float64] | None = None,
        y_val: NDArray[np.float64] | None = None,
        val_groups: NDArray[np.int64] | None = None,
    ) -> None:
        """Fit XGBRanker with group sizes."""
        has_validation = x_val is not None and y_val is not None and val_groups is not None
        self._model.set_params(
            early_stopping_rounds=self._params["early_stopping_rounds"] if has_validation else None
        )
        if has_validation:
            self._model.fit(
                x_train,
                y_train,
                group=train_groups,
                eval_set=[(x_val, y_val)],
                eval_group=[val_groups],
                verbose=False,
            )
        else:
            self._model.fit(x_train, y_train, group=train_groups, verbose=False)

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict ranking scores."""
        return np.asarray(self._model.predict(x), dtype=np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float] | None:
        """Return XGBoost feature importances sorted descending."""
        imps = self._model.feature_importances_
        pairs = sorted(zip(feature_names, imps.tolist(), strict=True), key=lambda p: -p[1])
        return {k: float(v) for k, v in pairs}

    def save_artifacts(self, output_dir: Path) -> list[Path]:
        """Save XGBoost model in json format."""
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "xgb_ranker.json"
        self._model.save_model(str(model_path))
        return [model_path]
