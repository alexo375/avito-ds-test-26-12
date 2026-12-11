from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from numpy.typing import NDArray


class LgbRankerAdapter:
    """LightGBM ranking adapter supporting lambdarank and rank_xendcg."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [10],
            "learning_rate": 0.05,
            "num_leaves": 63,
            "n_estimators": 1000,
            "min_child_samples": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        self._params = {**defaults, **(params or {})}
        self._model = lgb.LGBMRanker(**self._params)

    def get_params(self) -> dict[str, Any]:
        """Return adapter parameters."""
        return {"adapter": "lgbm_ranker", **self._params}

    def fit(
        self,
        x_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
        train_groups: NDArray[np.int64],
        x_val: NDArray[np.float64] | None = None,
        y_val: NDArray[np.float64] | None = None,
        val_groups: NDArray[np.int64] | None = None,
    ) -> None:
        """Fit LGBMRanker with optional early stopping on validation groups."""
        if x_val is not None and y_val is not None and val_groups is not None:
            self._model.fit(
                x_train,
                y_train,
                group=train_groups,
                eval_set=[(x_val, y_val)],
                eval_group=[val_groups],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
        else:
            self._model.fit(x_train, y_train, group=train_groups)

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict ranking scores."""
        return np.asarray(self._model.predict(x), dtype=np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float] | None:
        """Return LightGBM feature importances sorted descending."""
        imps = self._model.feature_importances_
        pairs = sorted(zip(feature_names, imps.tolist(), strict=True), key=lambda p: -p[1])
        return {k: float(v) for k, v in pairs}

    def save_artifacts(self, output_dir: Path) -> list[Path]:
        """Save LightGBM booster to text file."""
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "lgbm_ranker.txt"
        self._model.booster_.save_model(str(model_path))
        return [model_path]
