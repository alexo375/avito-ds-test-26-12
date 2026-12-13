from pathlib import Path
from typing import Self

import numpy as np
import polars as pl
from sklearn.cluster import MiniBatchKMeans

from avito_ranker.features.embeddings.title_embedding_cache import TitleEmbeddingCache


class EmbeddingClusterFeatureView:
    """Fit title-vector clusters on training titles and transform known titles."""

    def __init__(self, path: Path, identity: dict[str, str], k: int, seed: int = 42) -> None:
        if k < 2:
            raise ValueError("Cluster count must be at least two")
        self.path = path
        self.identity = identity
        self.k = k
        self.seed = seed
        self.model: MiniBatchKMeans | None = None

    @property
    def name(self) -> str:
        return "embedding_cluster"

    @property
    def output_cols(self) -> list[str]:
        return [f"embedding_cluster_k{self.k}", f"embedding_cluster_distance_k{self.k}"]

    def set_cache_dir(self, cache_dir: Path) -> None:
        self.path = cache_dir / "title_embeddings.sqlite"

    def fit(self, df: pl.DataFrame) -> Self:
        """Fit centers using only unique titles from the supplied training frame."""
        titles = df["title"].fill_null("").unique().sort().shuffle(seed=self.seed)
        if len(titles) < self.k:
            raise ValueError("Not enough unique training titles")
        cache = TitleEmbeddingCache(self.path, self.identity)
        model = MiniBatchKMeans(
            n_clusters=self.k, random_state=self.seed, batch_size=max(1024, self.k), n_init=3
        )
        for _, vectors in cache.batches(titles, chunk_size=max(4096, self.k)):
            model.partial_fit(vectors)
        self.model = model
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Add nearest-cluster ID and distance; every title must already be cached."""
        if self.model is None:
            raise RuntimeError("Embedding clusters must be fitted first")
        cache = TitleEmbeddingCache(self.path, self.identity)
        labels, distances = [], []
        for _, vectors in cache.batches(df["title"]):
            transformed = self.model.transform(vectors)
            closest = np.argmin(transformed, axis=1)
            labels.extend(closest.astype(float).tolist())
            distances.extend(transformed[np.arange(len(closest)), closest].tolist())
        return df.with_columns(
            pl.Series(self.output_cols[0], labels, dtype=pl.Float64),
            pl.Series(self.output_cols[1], distances, dtype=pl.Float64),
        )

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return self.fit(df).transform(df)
