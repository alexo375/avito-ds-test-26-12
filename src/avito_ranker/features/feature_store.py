from collections.abc import Callable
from pathlib import Path

import polars as pl

from avito_ranker.core.experiment_config import FeatureConfig
from avito_ranker.core.interfaces import FeatureView
from avito_ranker.features.clustering.cluster_feature_view import ClusterFeatureView
from avito_ranker.features.clustering.embedding_cluster_feature_view import (
    EmbeddingClusterFeatureView,
)
from avito_ranker.features.embeddings.embedder_feature_view import EmbedderFeatureView
from avito_ranker.features.embeddings.embedding_cache_identity import embedding_cache_identity
from avito_ranker.features.embeddings.embedding_group_feature_view import EmbeddingGroupFeatureView
from avito_ranker.features.tabular.bayesian_target_encoding_view import BayesianTargetEncodingView
from avito_ranker.features.tabular.category_price_feature_view import CategoryPriceFeatureView
from avito_ranker.features.tabular.search_group_feature_view import SearchGroupFeatureView
from avito_ranker.features.tabular.user_history_feature_view import UserHistoryFeatureView
from avito_ranker.features.text.normalized_text_feature_view import NormalizedTextFeatureView
from avito_ranker.features.text.number_match_feature_view import NumberMatchFeatureView
from avito_ranker.features.text.text_stats_feature_view import TextStatsFeatureView
from avito_ranker.features.text.tfidf_similarity_feature_view import TfidfSimilarityFeatureView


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

    def set_cache_dir(self, cache_dir: Path) -> None:
        """Set the local embedding cache directory for subsequent transformations."""
        for view in self._views:
            if isinstance(view, (EmbedderFeatureView, EmbeddingClusterFeatureView)):
                view.set_cache_dir(cache_dir)

    @staticmethod
    def _build_views(config: FeatureConfig, seed: int, cache_dir: Path) -> list[FeatureView]:
        registry: dict[str, Callable[[], FeatureView]] = {
            "search_group": lambda: SearchGroupFeatureView(),
            "text_stats": lambda: TextStatsFeatureView(),
            "normalized_text": lambda: NormalizedTextFeatureView(),
            "number_match": lambda: NumberMatchFeatureView(),
            "tfidf_sim": lambda: TfidfSimilarityFeatureView(),
            "user_history": lambda: UserHistoryFeatureView(),
            "category_price": lambda: CategoryPriceFeatureView(),
            "cluster": lambda: ClusterFeatureView(
                k_list=tuple(config.cluster_k_list),
                n_components=config.cluster_n_components,
                max_features=config.cluster_max_features,
                seed=seed,
            ),
            "embedder": lambda: EmbedderFeatureView(
                model_name=config.embedder_model,
                batch_size=config.embedder_batch_size,
                cache_dir=cache_dir,
                revision=config.embedder_revision,
                device=config.embedder_device,
                query_prefix=config.embedder_query_prefix,
                title_prefix=config.embedder_title_prefix,
                chunk_rows=config.embedder_chunk_rows,
            ),
            "embedding_group": lambda: EmbeddingGroupFeatureView(config.embedder_model),
            "bayesian_te": lambda: BayesianTargetEncodingView(
                smoothing=config.te_smoothing,
                n_folds=config.te_folds,
                seed=seed,
            ),
        }
        if "embedding_group" in config.views and (
            "embedder" not in config.views
            or config.views.index("embedding_group") < config.views.index("embedder")
        ):
            raise ValueError("embedding_group requires embedder before it")
        if "embedding_cluster" in config.views:
            if not config.embedder_revision or config.embedder_title_prefix is None:
                raise ValueError(
                    "Embedding clustering requires a pinned encoder and explicit prefix"
                )
            if len(config.cluster_k_list) != 1:
                raise ValueError("Embedding clustering requires exactly one cluster count")
            identity = embedding_cache_identity(
                config.embedder_model, config.embedder_revision, config.embedder_title_prefix
            )
            registry["embedding_cluster"] = lambda: EmbeddingClusterFeatureView(
                cache_dir / "title_embeddings.sqlite", identity, config.cluster_k_list[0], seed
            )
        views: list[FeatureView] = []
        for name in config.views:
            if name not in registry:
                raise ValueError(f"Unknown feature view: {name}")
            views.append(registry[name]())
        return views
