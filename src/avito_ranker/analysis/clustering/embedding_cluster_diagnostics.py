import numpy as np
import polars as pl
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score

from avito_ranker.features.embeddings.title_embedding_cache import TitleEmbeddingCache


class EmbeddingClusterDiagnostics:
    """Inspect clusters of cached vectors for a sample of training titles."""

    def __init__(self, cache: TitleEmbeddingCache, seed: int = 42) -> None:
        self.cache = cache
        self.seed = seed

    def inspect(
        self,
        frame: pl.DataFrame,
        day: int,
        k_values: list[int],
        sample_size: int = 5000,
        silhouette_size: int = 1000,
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Fit sample-only clusters and return metrics, cluster sizes and central titles."""
        if not k_values or min(k_values) < 2 or sample_size <= max(k_values) or silhouette_size < 2:
            raise ValueError("Invalid cluster counts or sample size")
        candidates = (
            frame.filter(pl.col("day") < day)
            .filter(pl.col("target").max().over("search_id") > 0)
            .select(pl.col("title").fill_null(""))
            .unique()
            .sort("title")
        )
        if candidates.height <= max(k_values):
            raise ValueError("Not enough distinct training titles")
        selected = candidates.sample(
            n=min(sample_size, candidates.height), seed=self.seed, shuffle=True
        )
        batches = list(self.cache.batches(selected["title"]))
        vectors = np.concatenate([part for _, part in batches])
        sample = np.random.default_rng(self.seed).choice(
            len(vectors), size=min(silhouette_size, len(vectors)), replace=False
        )
        metrics, examples = [], []
        for k in k_values:
            model = MiniBatchKMeans(
                n_clusters=k, random_state=self.seed, batch_size=max(1024, k), n_init=3
            )
            for start in range(0, len(vectors), max(4096, k)):
                model.partial_fit(vectors[start : start + max(4096, k)])
            distances = model.transform(vectors)
            labels = np.argmin(distances, axis=1)
            silhouette_labels = labels[sample]
            n_labels = np.unique(silhouette_labels).size
            silhouette = (
                float(silhouette_score(vectors[sample], silhouette_labels))
                if 1 < n_labels < len(sample)
                else None
            )
            minimum = distances[np.arange(len(labels)), labels]
            sizes = np.bincount(labels, minlength=k)
            metrics.append(
                {
                    "k": k,
                    "заголовки": len(vectors),
                    "средний квадрат расстояния": float(np.mean(minimum**2)),
                    "silhouette": silhouette,
                    "максимальная доля кластера": float(sizes.max() / len(vectors)),
                    "пустые кластеры": int((sizes == 0).sum()),
                }
            )
            annotated = selected.with_columns(
                pl.Series("кластер", labels), pl.Series("расстояние", minimum)
            )
            examples.append(
                annotated.sort(["кластер", "расстояние", "title"])
                .group_by("кластер", maintain_order=True)
                .agg(pl.len().alias("заголовки"), pl.col("title").head(5).alias("примеры"))
                .with_columns(pl.lit(k).alias("k"))
            )
        return pl.DataFrame(metrics), pl.concat(examples)
