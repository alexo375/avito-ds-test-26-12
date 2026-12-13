from typing import Self

import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfSimilarityFeatureView:
    """Computes char & word n-gram TF-IDF cosine similarity and within-search stats."""

    def __init__(self, max_features: int = 50000, batch_size: int = 100000) -> None:
        self._max_features = max_features
        self._batch_size = batch_size
        self._char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self._word_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self._fitted = False

    @property
    def name(self) -> str:
        return "tfidf_sim"

    @property
    def output_cols(self) -> list[str]:
        return [
            "qt_tfidf_char_cos",
            "qt_tfidf_word_cos",
            "qt_tfidf_char_rank_desc",
            "qt_tfidf_char_zscore",
            "qt_tfidf_char_diff_max",
            "pctr_x_tfidf_char_cos",
        ]

    def fit(self, df: pl.DataFrame) -> Self:
        """Fit char and word n-gram TF-IDF vocabularies on unique query and title texts."""
        queries = df["query"].fill_null("").unique().to_list()
        titles = df["title"].fill_null("").unique().to_list()
        corpus = queries + titles
        self._char_vec.fit(corpus)
        self._word_vec.fit(corpus)
        self._fitted = True
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Compute row-wise cosine similarities and within-search_id relative stats."""
        if not self._fitted:
            raise RuntimeError("TfidfSimilarityFeatureView must be fitted before transform.")

        queries = df["query"].fill_null("").to_list()
        titles = df["title"].fill_null("").to_list()
        n = len(queries)
        char_scores = np.empty(n, dtype=np.float64)
        word_scores = np.empty(n, dtype=np.float64)

        for start in range(0, n, self._batch_size):
            end = min(start + self._batch_size, n)
            q_c = self._char_vec.transform(queries[start:end])
            t_c = self._char_vec.transform(titles[start:end])
            char_scores[start:end] = np.asarray(q_c.multiply(t_c).sum(axis=1)).ravel()

            q_w = self._word_vec.transform(queries[start:end])
            t_w = self._word_vec.transform(titles[start:end])
            word_scores[start:end] = np.asarray(q_w.multiply(t_w).sum(axis=1)).ravel()

        staged = df.with_columns(
            pl.Series("qt_tfidf_char_cos", char_scores),
            pl.Series("qt_tfidf_word_cos", word_scores),
        )
        mean_c = pl.col("qt_tfidf_char_cos").mean().over("search_id")
        std_c = pl.col("qt_tfidf_char_cos").std().over("search_id").fill_null(1.0)
        safe_std = pl.when(std_c > 1e-9).then(std_c).otherwise(1.0)
        max_c = pl.col("qt_tfidf_char_cos").max().over("search_id")

        return staged.with_columns(
            pl.col("qt_tfidf_char_cos")
            .rank(method="average", descending=True)
            .over("search_id")
            .cast(pl.Float64)
            .alias("qt_tfidf_char_rank_desc"),
            ((pl.col("qt_tfidf_char_cos") - mean_c) / safe_std)
            .fill_null(0.0)
            .alias("qt_tfidf_char_zscore"),
            (max_c - pl.col("qt_tfidf_char_cos")).fill_null(0.0).alias("qt_tfidf_char_diff_max"),
            (pl.col("pctr").fill_null(0.0) * pl.col("qt_tfidf_char_cos"))
            .cast(pl.Float64)
            .alias("pctr_x_tfidf_char_cos"),
        )

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Fit on df and transform."""
        return self.fit(df).transform(df)
