from pathlib import Path

import numpy as np
import polars as pl
import pytest

from avito_ranker.features.embeddings.title_embedding_cache import TitleEmbeddingCache


class Encoder:
    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        self.calls += 1
        return np.array([[float(len(text)), float(sum(map(ord, text)))] for text in texts])


def test_cache_reuses_unique_titles_and_checks_identity(tmp_path: Path) -> None:
    encoder = Encoder()
    path = tmp_path / "cache.db"
    cache = TitleEmbeddingCache(path, {"model": "model", "revision": "pinned", "prefix": ""})
    titles = pl.Series(["two", "one", "one"])
    assert cache.encode_missing(titles, encoder, prefix="", batch_size=2, chunk_size=1) == (0, 2)
    calls = encoder.calls
    assert cache.encode_missing(titles, encoder, prefix="", batch_size=2, chunk_size=1) == (2, 0)
    assert encoder.calls == calls
    batches = list(cache.batches(pl.Series(["one", "two", "one"]), chunk_size=2))
    assert [name for names, _ in batches for name in names] == ["one", "two", "one"]
    assert np.array_equal(batches[0][1][0], batches[1][1][0])
    with pytest.raises(ValueError, match="missing"):
        list(cache.batches(pl.Series(["not cached"])))
    with pytest.raises(ValueError, match="identity"):
        TitleEmbeddingCache(path, {"model": "different", "revision": "pinned", "prefix": ""})


def test_interrupted_encoding_keeps_only_completed_chunks(tmp_path: Path) -> None:
    class InterruptedEncoder(Encoder):
        def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
            if self.calls == 1:
                raise KeyboardInterrupt
            return super().encode(texts, **kwargs)

    path = tmp_path / "cache.db"
    cache = TitleEmbeddingCache(path, {"model": "model", "revision": "pinned", "prefix": ""})
    titles = pl.Series(["a", "b", "c"])
    with pytest.raises(KeyboardInterrupt):
        cache.encode_missing(titles, InterruptedEncoder(), prefix="", batch_size=1, chunk_size=1)
    encoder = Encoder()
    assert cache.encode_missing(titles, encoder, prefix="", batch_size=1, chunk_size=1) == (1, 2)
    assert encoder.calls == 2
