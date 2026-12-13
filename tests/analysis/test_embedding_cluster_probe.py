from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker.analysis.clustering.embedding_cluster_probe import EmbeddingClusterProbe


class SampleEncoder:
    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        return np.array([[float(len(text)), float(sum(map(ord, text)) % 100)] for text in texts])


def test_probe_saves_only_distinct_past_titles(tmp_path: Path) -> None:
    frame = pl.DataFrame(
        {"day": [0, 0, 1, 1, 3], "title": ["one", "one", "two", "three", "future"]}
    )
    path = tmp_path / "vectors.parquet"
    metrics, groups = EmbeddingClusterProbe(SampleEncoder()).run(
        frame,
        day=3,
        sample_size=3,
        batch_size=2,
        prefix="",
        k_values=[2],
        output_path=path,
    )
    assert metrics["уникальные заголовки"].to_list() == [3]
    assert set(pl.read_parquet(path)["title"]) == {"one", "two", "three"}
    assert groups["заголовки"].sum() == 3
