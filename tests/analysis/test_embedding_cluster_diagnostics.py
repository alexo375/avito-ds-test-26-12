from pathlib import Path

import numpy as np
import polars as pl
import pytest

from avito_ranker.analysis.clustering.embedding_cluster_diagnostics import (
    EmbeddingClusterDiagnostics,
)
from avito_ranker.features.embeddings.title_embedding_cache import TitleEmbeddingCache


class Encoder:
    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        return np.array([[len(t), sum(map(ord, t)) % 100] for t in texts], dtype=np.float32)


def test_diagnostics_uses_only_training_searches_with_actions(tmp_path: Path) -> None:
    frame = pl.DataFrame(
        {
            "day": [1, 1, 1, 1, 1, 2],
            "search_id": ["a", "a", "b", "b", "c", "v"],
            "target": [1, 0, 3, 0, 0, 1],
            "title": ["alpha", "beta", "gamma", "delta", "ignored", "future"],
        }
    )
    cache = TitleEmbeddingCache(
        tmp_path / "cache.db", {"model": "test", "revision": "v1", "prefix": ""}
    )
    cache.encode_missing(frame["title"], Encoder(), prefix="", batch_size=2, chunk_size=2)
    metrics, examples = EmbeddingClusterDiagnostics(cache).inspect(
        frame, 2, [2], sample_size=4, silhouette_size=4
    )
    assert metrics["заголовки"].to_list() == [4]
    assert examples["заголовки"].sum() == 4
    assert "future" not in str(examples["примеры"].to_list())
    assert "ignored" not in str(examples["примеры"].to_list())
    with pytest.raises(ValueError):
        EmbeddingClusterDiagnostics(cache).inspect(frame, 2, [5], sample_size=4)
