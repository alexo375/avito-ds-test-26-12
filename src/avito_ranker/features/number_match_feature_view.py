from typing import Self

import polars as pl


class NumberMatchFeatureView:
    """Compare digit sequences in a query and a title."""

    @property
    def name(self) -> str:
        return "number_match"

    @property
    def output_cols(self) -> list[str]:
        return ["query_has_number", "query_number_coverage", "query_numbers_all_match"]

    def fit(self, df: pl.DataFrame) -> Self:
        """Return the stateless view."""
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Add digit sequence overlap features; missing query numbers yield zero."""
        q = pl.col("query").fill_null("").str.extract_all(r"[0-9]+").list.unique()
        t = pl.col("title").fill_null("").str.extract_all(r"[0-9]+").list.unique()
        staged = df.with_columns(q.alias("_num_q"), t.alias("_num_t"))
        query, title = pl.col("_num_q"), pl.col("_num_t")
        count = query.list.len()
        overlap = query.list.set_intersection(title).list.len()
        return staged.with_columns(
            (count > 0).cast(pl.Float64).alias("query_has_number"),
            (overlap / count.clip(lower_bound=1)).alias("query_number_coverage"),
            ((count > 0) & (overlap == count)).cast(pl.Float64).alias("query_numbers_all_match"),
        ).drop("_num_q", "_num_t")

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Add number matching features."""
        return self.transform(df)
