from pathlib import Path

import numpy as np
import polars as pl
import pytest

from avito_ranker.features.clustering.embedding_cluster_feature_view import (
    EmbeddingClusterFeatureView,
)
from avito_ranker.features.embeddings.title_embedding_cache import TitleEmbeddingCache


class Encoder:
    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        return np.array([[float(len(text)), float(sum(map(ord, text)) % 100)] for text in texts])


def test_fits_train_titles_and_requires_cached_validation_titles(tmp_path: Path) -> None:
    identity = {"model": "sample", "revision": "v1", "prefix": ""}
    path = tmp_path / "cache.sqlite"
    cache = TitleEmbeddingCache(path, identity)
    cache.encode_missing(
        pl.Series(["alpha", "beta", "gamma", "test"]),
        Encoder(),
        prefix="",
        batch_size=2,
        chunk_size=2,
    )
    view = EmbeddingClusterFeatureView(path, identity, k=2)
    view.fit(pl.DataFrame({"title": ["alpha", "beta", "gamma", "alpha"]}))
    result = view.transform(pl.DataFrame({"title": ["test", "alpha"]}))
    assert result.height == 2
    assert result["embedding_cluster_distance_k2"].is_finite().all()
    with pytest.raises(ValueError, match="missing"):
        view.transform(pl.DataFrame({"title": ["uncached"]}))
