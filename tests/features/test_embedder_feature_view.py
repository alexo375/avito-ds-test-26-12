import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from avito_ranker.features.embeddings.embedder_feature_view import EmbedderFeatureView


def test_embedder_cache_tracks_the_order_and_content_of_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoded: list[list[str]] = []

    class TestEncoder:
        def __init__(
            self, _model_name: str, *, device: str, revision: str, local_files_only: bool
        ) -> None:
            assert device == "cpu"
            assert revision == "revision-1"
            assert local_files_only

        def encode(
            self,
            texts: list[str],
            *,
            batch_size: int,
            normalize_embeddings: bool,
            show_progress_bar: bool,
        ) -> NDArray[np.float32]:
            encoded.append(texts)
            return np.array([[1.0, float(len(text))] for text in texts], dtype=np.float32)

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=TestEncoder)
    )
    view = EmbedderFeatureView(
        model_name="test-encoder", cache_dir=tmp_path, device="cpu", revision="revision-1"
    )
    texts = pl.DataFrame({"query": ["q", "q"], "title": ["a", "bbb"]})
    dot_col = view.output_cols[1]

    assert view.transform(texts)[dot_col].to_list() == [2.0, 4.0]
    assert encoded == [["q"], ["a", "bbb"]]
    assert view.transform(texts)[dot_col].to_list() == [2.0, 4.0]
    assert len(encoded) == 2
    assert view.transform(texts.reverse())[dot_col].to_list() == [4.0, 2.0]
    changed = texts.with_columns(pl.Series("title", ["aa", "bbb"]))
    assert view.transform(changed)[dot_col].to_list() == [3.0, 4.0]


def test_cached_chunks_resume_after_interruption_and_respect_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    fail = True

    class TestEncoder:
        def __init__(
            self, _model_name: str, *, device: str, revision: str, local_files_only: bool
        ) -> None:
            pass

        def encode(
            self,
            texts: list[str],
            *,
            batch_size: int,
            normalize_embeddings: bool,
            show_progress_bar: bool,
        ) -> NDArray[np.float32]:
            calls.append(texts)
            if fail and len(calls) == 3:
                raise RuntimeError("interrupted")
            return np.array([[1.0, float(len(text))] for text in texts], dtype=np.float32)

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=TestEncoder)
    )
    frame = pl.DataFrame({"query": ["q1", "q2", "q3"], "title": ["t1", "t2", "t3"]})
    view = EmbedderFeatureView(
        model_name="test", cache_dir=tmp_path, device="cpu", revision="r1", chunk_rows=2
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        view.transform(frame)
    assert len(list(tmp_path.glob("*.parquet"))) == 1
    fail = False
    calls.clear()
    resumed = view.transform(frame)
    assert calls == [["q3"], ["t3"]]
    assert resumed.height == 3
    restored = pickle.loads(pickle.dumps(view))
    assert restored._model is None
    assert (
        restored.transform(frame)
        .select(restored.output_cols)
        .equals(resumed.select(view.output_cols))
    )
    calls.clear()
    EmbedderFeatureView(
        model_name="test", cache_dir=tmp_path, device="cpu", revision="r2", chunk_rows=2
    ).transform(frame)
    assert len(calls) == 4
    calls.clear()
    EmbedderFeatureView(
        model_name="test",
        cache_dir=tmp_path,
        device="cpu",
        revision="r1",
        chunk_rows=2,
        query_prefix="changed: ",
    ).transform(frame)
    assert len(calls) == 4


def test_e5_uses_query_and_passage_prefixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoded: list[list[str]] = []

    class TestEncoder:
        def __init__(self, _model_name: str, *, device: str, local_files_only: bool) -> None:
            pass

        def encode(
            self,
            texts: list[str],
            *,
            batch_size: int,
            normalize_embeddings: bool,
            show_progress_bar: bool,
        ) -> NDArray[np.float32]:
            encoded.append(texts)
            return np.ones((len(texts), 2), dtype=np.float32)

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=TestEncoder)
    )
    view = EmbedderFeatureView(model_name="intfloat/multilingual-e5-small", cache_dir=tmp_path)
    result = view.transform(pl.DataFrame({"query": ["телефон"], "title": ["смартфон"]}))
    assert encoded == [["query: телефон"], ["passage: смартфон"]]
    assert result[view.output_cols[0]][0] == pytest.approx(1.0)
    assert result[view.output_cols[1]][0] == pytest.approx(2.0)


def test_missing_local_model_falls_back_to_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[bool] = []

    class TestEncoder:
        def __init__(
            self, _model_name: str, *, device: str, revision: str, local_files_only: bool
        ) -> None:
            attempts.append(local_files_only)
            if local_files_only:
                raise OSError("not cached")

        def encode(
            self,
            texts: list[str],
            *,
            batch_size: int,
            normalize_embeddings: bool,
            show_progress_bar: bool,
        ) -> NDArray[np.float32]:
            return np.ones((len(texts), 2), dtype=np.float32)

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=TestEncoder)
    )
    EmbedderFeatureView(model_name="test", cache_dir=tmp_path, revision="r1").transform(
        pl.DataFrame({"query": ["q"], "title": ["t"]})
    )
    assert attempts == [True, False]
