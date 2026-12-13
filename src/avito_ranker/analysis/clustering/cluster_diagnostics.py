import numpy as np
import polars as pl
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score


class ClusterDiagnostics:
    """Explore title clusters on a deterministic sample of training titles."""

    def __init__(
        self, seed: int = 42, max_titles: int = 20000, silhouette_size: int = 1500
    ) -> None:
        self.seed = seed
        self.max_titles = max_titles
        self.silhouette_size = silhouette_size

    def inspect(
        self,
        frame: pl.DataFrame,
        day: int,
        k_values: list[int],
        n_components: int,
        max_features: int,
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Fit sample-only representations and return diagnostics and representative titles."""
        titles = (
            frame.filter(pl.col("day") < day)
            .select(pl.col("title").fill_null(""))
            .unique()
            .sort("title")
        )
        titles = titles.filter(pl.col("title").str.strip_chars() != "")
        if titles.height > self.max_titles:
            titles = titles.sample(n=self.max_titles, seed=self.seed, shuffle=True)
        if titles.height < max(k_values) + 1:
            raise ValueError("Not enough distinct nonempty training titles for requested clusters")
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        matrix = vectorizer.fit_transform(titles["title"].to_list())
        components = min(n_components, matrix.shape[1] - 1, matrix.shape[0] - 1)
        if components < 1:
            raise ValueError("Not enough text features for SVD")
        projection = TruncatedSVD(n_components=components, random_state=self.seed).fit_transform(
            matrix
        )
        rng = np.random.default_rng(self.seed)
        sample = rng.choice(
            titles.height, size=min(self.silhouette_size, titles.height), replace=False
        )
        summaries, examples = [], []
        for k in k_values:
            model = MiniBatchKMeans(n_clusters=k, random_state=self.seed, batch_size=4096, n_init=3)
            labels = model.fit_predict(projection)
            sampled_labels = labels[sample]
            distinct = np.unique(sampled_labels).size
            silhouette = (
                float(silhouette_score(projection[sample], sampled_labels))
                if 1 < distinct < len(sample)
                else None
            )
            distances = model.transform(projection)
            summaries.append(
                {
                    "k": k,
                    "заголовки": titles.height,
                    "inertia на заголовок": float(model.inertia_ / titles.height),
                    "silhouette": silhouette,
                }
            )
            annotated = titles.with_columns(
                pl.Series("кластер", labels),
                pl.Series("расстояние", distances[np.arange(titles.height), labels]),
            )
            examples.append(
                annotated.sort(["кластер", "расстояние", "title"])
                .group_by("кластер", maintain_order=True)
                .agg(pl.len().alias("заголовки"), pl.col("title").head(5).alias("примеры"))
                .with_columns(pl.lit(k).alias("k"))
            )
        return pl.DataFrame(summaries), pl.concat(examples)
