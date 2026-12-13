from pathlib import Path
from typing import Any

import numpy as np
from catboost import CatBoostRanker, Pool
from numpy.typing import NDArray


class CatBoostRankerAdapter:
    """CatBoost ranking adapter supporting YetiRank, QuerySoftMax, and RMSE."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "loss_function": "YetiRank",
            "eval_metric": "NDCG:top=10",
            "iterations": 1000,
            "learning_rate": 0.05,
            "depth": 6,
            "random_seed": 42,
            "verbose": 100,
        }
        self._params = {**defaults, **(params or {})}
        self._model = CatBoostRanker(**self._params)

    def get_params(self) -> dict[str, Any]:
        """Return adapter parameters."""
        return {"adapter": "catboost_ranker", **self._params}

    def fit(
        self,
        x_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
        train_groups: NDArray[np.int64],
        x_val: NDArray[np.float64] | None = None,
        y_val: NDArray[np.float64] | None = None,
        val_groups: NDArray[np.int64] | None = None,
    ) -> None:
        """Fit CatBoostRanker using group_id arrays derived from group sizes."""
        train_pool = Pool(
            data=x_train,
            label=y_train,
            group_id=self._expand_group_ids(train_groups),
        )
        if x_val is not None and y_val is not None and val_groups is not None:
            val_pool = Pool(
                data=x_val,
                label=y_val,
                group_id=self._expand_group_ids(val_groups),
            )
            self._model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=50)
        else:
            self._model.fit(train_pool)

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict ranking scores."""
        return np.asarray(self._model.predict(x), dtype=np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float] | None:
        """Return CatBoost feature importances sorted descending."""
        imps = self._model.get_feature_importance(type="PredictionValuesChange")
        pairs = sorted(zip(feature_names, imps.tolist(), strict=True), key=lambda p: -p[1])
        return {k: float(v) for k, v in pairs}

    def save_artifacts(self, output_dir: Path) -> list[Path]:
        """Save CatBoost model in cbm format."""
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "catboost_ranker.cbm"
        self._model.save_model(str(model_path))
        return [model_path]

    @staticmethod
    def _expand_group_ids(group_sizes: NDArray[np.int64]) -> NDArray[np.int64]:
        return np.repeat(np.arange(len(group_sizes), dtype=np.int64), group_sizes)
