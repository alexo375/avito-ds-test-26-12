from typing import Any

import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestClassifier

from avito_ranker.analysis.stacking.rank_stacking import RankStacking


class ForestStacker:
    """Predict actions from within-search model ranks with a random forest."""

    def __init__(self, models: list[str], params: dict[str, Any]) -> None:
        self._features = RankStacking(models)
        self._model = RandomForestClassifier(**params)

    def fit(self, predictions: dict[str, pl.DataFrame]) -> None:
        """Fit binary action prediction, weighting positives by target strength."""
        frame = self._features.features(predictions)
        target = frame["target"].to_numpy()
        if not np.isin(target, [0, 1, 3]).all():
            raise ValueError("Expected targets 0, 1 or 3")
        values = frame.select(pl.exclude("search_id", "item_id", "target")).to_numpy()
        self._model.fit(values, (target > 0).astype(np.int32), sample_weight=np.maximum(target, 1))

    def predict(self, predictions: dict[str, pl.DataFrame]) -> pl.DataFrame:
        """Return candidate keys, targets and predicted action probabilities."""
        frame = self._features.features(predictions)
        values = frame.select(pl.exclude("search_id", "item_id", "target")).to_numpy()
        return frame.select("search_id", "item_id", "target").with_columns(
            pl.Series("score", self._model.predict_proba(values)[:, 1])
        )
