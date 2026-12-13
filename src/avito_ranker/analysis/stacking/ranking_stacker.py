from typing import Any

import numpy as np
import polars as pl

from avito_ranker.adapters.trees.lgbm_ranker_adapter import LgbRankerAdapter
from avito_ranker.analysis.stacking.rank_stacking import RankStacking


class RankingStacker:
    """Train a grouped LightGBM ranker on aligned within-search model ranks."""

    def __init__(self, models: list[str], params: dict[str, Any]) -> None:
        self._features = RankStacking(models)
        self._adapter = LgbRankerAdapter(params)

    def fit(self, predictions: dict[str, pl.DataFrame]) -> None:
        """Fit grouped rankings without using validation labels or early stopping."""
        frame = self._features.features(predictions)
        if not frame["target"].is_in([0, 1, 3]).all():
            raise ValueError("Expected targets 0, 1 or 3")
        groups = frame["search_id"].rle().struct.field("len").to_numpy().astype(np.int64)
        self._adapter.fit(
            frame.select(pl.exclude("search_id", "item_id", "target")).to_numpy(),
            frame["target"].to_numpy().astype(np.float64),
            groups,
        )

    def predict(self, predictions: dict[str, pl.DataFrame]) -> pl.DataFrame:
        """Return candidate keys, targets and LightGBM scores."""
        frame = self._features.features(predictions)
        values = frame.select(pl.exclude("search_id", "item_id", "target")).to_numpy()
        return frame.select("search_id", "item_id", "target").with_columns(
            pl.Series("score", self._adapter.predict(values))
        )
