from pathlib import Path

import polars as pl

from avito_ranker.core.experiment_config import FeatureConfig
from avito_ranker.core.interfaces import FeatureView
from avito_ranker.features.bayesian_target_encoding_view import BayesianTargetEncodingView
from avito_ranker.features.category_price_feature_view import CategoryPriceFeatureView
from avito_ranker.features.normalized_text_feature_view import NormalizedTextFeatureView
from avito_ranker.features.number_match_feature_view import NumberMatchFeatureView
from avito_ranker.features.search_group_feature_view import SearchGroupFeatureView
from avito_ranker.features.text_stats_feature_view import TextStatsFeatureView
from avito_ranker.features.tfidf_similarity_feature_view import TfidfSimilarityFeatureView
from avito_ranker.features.user_history_feature_view import UserHistoryFeatureView


class FeatureStore:
    """Orchestrates FeatureViews for train/val/test feature generation."""

    def __init__(
        self, config: FeatureConfig, seed: int = 42, cache_dir: Path = Path("data/cache")
    ) -> None:
        self._config = config
        self._views: list[FeatureView] = self._build_views(config, seed, cache_dir)

    @property
    def feature_cols(self) -> list[str]:
        """Return ordered list of all active numeric, categorical, and generated feature columns."""
        cols = list(self._config.numeric_cols) + list(self._config.categorical_cols)
        for view in self._views:
            cols.extend(view.output_cols)
        return cols

    def fit_transform(self, train_df: pl.DataFrame) -> pl.DataFrame:
        """Fit stateful views and transform train_df without target leakage."""
        out = train_df
        for view in self._views:
            out = view.fit_transform(out)
        return out

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Transform validation or test DataFrame using fitted views."""
        out = df
        for view in self._views:
            out = view.transform(out)
        return out

    @staticmethod
    def _build_views(config: FeatureConfig, seed: int, cache_dir: Path) -> list[FeatureView]:
        registry: dict[str, FeatureView] = {
            "search_group": SearchGroupFeatureView(),
            "text_stats": TextStatsFeatureView(),
            "normalized_text": NormalizedTextFeatureView(),
            "number_match": NumberMatchFeatureView(),
            "tfidf_sim": TfidfSimilarityFeatureView(),
            "user_history": UserHistoryFeatureView(),
            "category_price": CategoryPriceFeatureView(),
            "bayesian_te": BayesianTargetEncodingView(
                smoothing=config.te_smoothing,
                n_folds=config.te_folds,
                seed=seed,
            ),
        }
        views: list[FeatureView] = []
        for name in config.views:
            if name not in registry:
                raise ValueError(f"Unknown feature view: {name}")
            views.append(registry[name])
        return views
