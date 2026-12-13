from typing import Self

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


class ClusterFeatureView:
    """Multi-scale TF-IDF + SVD + MiniBatchKMeans cluster IDs and centroid distances."""

    def __init__(
        self,
        k_list: tuple[int, ...] = (3, 8),
        n_components: int = 32,
        max_features: int = 30000,
        seed: int = 42,
    ) -> None:
        if not k_list or any(k < 2 for k in k_list) or len(set(k_list)) != len(k_list):
            raise ValueError("Cluster counts must be distinct integers of at least two")
        self._k_list = k_list
        self._seed = seed
        self._vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self._svd = TruncatedSVD(n_components=n_components, random_state=seed)
        self._models: dict[int, MiniBatchKMeans] = {}
        self._fitted = False

    @property
    def name(self) -> str:
        return "cluster"

    @property
    def output_cols(self) -> list[str]:
        cols: list[str] = []
        for k in self._k_list:
            cols.extend([f"title_cluster_k{k}", f"title_dist_k{k}"])
        return cols

    def fit(self, df: pl.DataFrame) -> Self:
        """Fit TF-IDF, SVD, and MiniBatchKMeans models on unique titles."""
        titles = df["title"].fill_null("").unique().sort().to_list()
        x_tfidf = self._vec.fit_transform(titles)
        n_comp = min(self._svd.n_components, max(1, x_tfidf.shape[1] - 1), max(1, len(titles) - 1))
        if n_comp != self._svd.n_components:
            self._svd = TruncatedSVD(n_components=n_comp, random_state=self._seed)
        x_svd = self._svd.fit_transform(x_tfidf)

        self._models = {}
        for k in self._k_list:
            actual_k = min(k, len(titles))
            km = MiniBatchKMeans(
                n_clusters=actual_k, random_state=self._seed, batch_size=4096, n_init=3
            )
            km.fit(x_svd)
            self._models[k] = km
        self._fitted = True
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Assign cluster IDs and distances to nearest centroid."""
        if not self._fitted:
            raise RuntimeError("ClusterFeatureView must be fitted before transform.")

        titles = df["title"].fill_null("").to_list()
        x_svd = self._svd.transform(self._vec.transform(titles))
        new_cols: list[pl.Series] = []
        for k in self._k_list:
            dists: NDArray[np.float64] = self._models[k].transform(x_svd)
            labels = np.argmin(dists, axis=1).astype(np.float64)
            min_dist = np.min(dists, axis=1).astype(np.float64)
            new_cols.append(pl.Series(f"title_cluster_k{k}", labels))
            new_cols.append(pl.Series(f"title_dist_k{k}", min_dist))
        return df.with_columns(new_cols)

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Fit on df and transform."""
        return self.fit(df).transform(df)
