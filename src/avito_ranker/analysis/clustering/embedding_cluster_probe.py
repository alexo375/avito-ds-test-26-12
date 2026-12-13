from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import polars as pl
from sklearn.cluster import MiniBatchKMeans


class EmbeddingClusterProbe:
    """Encode a bounded sample of distinct training titles and inspect vector clusters."""

    def __init__(self, encoder: Any, seed: int = 42) -> None:
        self.encoder = encoder
        self.seed = seed

    def run(
        self,
        frame: pl.DataFrame,
        day: int,
        sample_size: int,
        batch_size: int,
        prefix: str,
        k_values: list[int],
        output_path: Path,
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Save sampled embeddings and return timing and representative cluster titles."""
        titles = (
            frame.filter(pl.col("day") < day)
            .select(pl.col("title").fill_null(""))
            .filter(pl.col("title").str.strip_chars() != "")
            .unique()
            .sort("title")
        )
        if sample_size < 1 or batch_size < 1 or not k_values or min(k_values) < 2:
            raise ValueError("Invalid sample size, batch size or cluster counts")
        count = titles.height
        if count <= max(k_values):
            raise ValueError("Not enough training titles for requested cluster counts")
        selected = titles.sample(n=min(sample_size, count), seed=self.seed, shuffle=True)
        if selected.height <= max(k_values):
            raise ValueError("Sample must contain more titles than clusters")
        started = perf_counter()
        vectors = np.asarray(
            self.encoder.encode(
                [prefix + value for value in selected["title"]],
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
            ),
            dtype=np.float32,
        )
        elapsed = perf_counter() - started
        if (
            vectors.ndim != 2
            or vectors.shape[0] != selected.height
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Encoder returned invalid embeddings")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        selected.with_columns(pl.Series("embedding", vectors.tolist())).write_parquet(output_path)
        groups = []
        for k in k_values:
            model = MiniBatchKMeans(n_clusters=k, random_state=self.seed, batch_size=1024, n_init=3)
            labels = model.fit_predict(vectors)
            distances = model.transform(vectors)[np.arange(len(labels)), labels]
            groups.append(
                selected.with_columns(
                    pl.Series("кластер", labels), pl.Series("расстояние", distances)
                )
                .sort(["кластер", "расстояние", "title"])
                .group_by("кластер", maintain_order=True)
                .agg(pl.len().alias("заголовки"), pl.col("title").head(5).alias("примеры"))
                .with_columns(pl.lit(k).alias("k"))
            )
        summary = pl.DataFrame(
            [
                {
                    "уникальные заголовки": count,
                    "выборка": selected.height,
                    "размер вектора": vectors.shape[1],
                    "секунды инференса": elapsed,
                    "текстов в секунду": selected.height / elapsed,
                    "оценка ГиБ float32": count * vectors.shape[1] * 4 / 1024**3,
                }
            ]
        )
        return summary, pl.concat(groups)
