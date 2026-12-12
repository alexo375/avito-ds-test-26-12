from typing import Self

import polars as pl


class NormalizedTextFeatureView:
    """Measure overlap after extracting case-insensitive alphanumeric tokens."""

    @property
    def name(self) -> str:
        return "normalized_text"

    @property
    def output_cols(self) -> list[str]:
        return ["norm_query_coverage", "norm_title_coverage", "norm_jaccard"]

    def fit(self, df: pl.DataFrame) -> Self:
        """Return the stateless view."""
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Add set-based token overlap features; empty sets yield zero."""
        query = pl.col("query").fill_null("").str.to_lowercase().str.extract_all(r"[\p{L}\p{N}]+")
        title = pl.col("title").fill_null("").str.to_lowercase().str.extract_all(r"[\p{L}\p{N}]+")
        staged = df.with_columns(
            query.list.unique().alias("_norm_q"), title.list.unique().alias("_norm_t")
        )
        q, t = pl.col("_norm_q"), pl.col("_norm_t")
        overlap = q.list.set_intersection(t).list.len()
        union = q.list.set_union(t).list.len().clip(lower_bound=1)
        return staged.with_columns(
            (overlap / q.list.len().clip(lower_bound=1)).alias("norm_query_coverage"),
            (overlap / t.list.len().clip(lower_bound=1)).alias("norm_title_coverage"),
            (overlap / union).alias("norm_jaccard"),
        ).drop("_norm_q", "_norm_t")

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Add normalized overlap features."""
        return self.transform(df)
