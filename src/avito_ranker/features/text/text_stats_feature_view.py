from typing import Self

import polars as pl


class TextStatsFeatureView:
    """Computes lexical overlap, length, and [скрыто] marker features for query and title."""

    @property
    def name(self) -> str:
        return "text_stats"

    @property
    def output_cols(self) -> list[str]:
        return [
            "query_char_len",
            "title_char_len",
            "query_word_len",
            "title_word_len",
            "title_to_query_len_ratio",
            "query_has_hidden",
            "title_has_hidden",
            "qt_overlap_tokens",
            "qt_query_coverage",
            "qt_jaccard",
            "qt_exact_substring",
        ]

    def fit(self, df: pl.DataFrame) -> Self:
        """Stateless view: no-op."""
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Add lexical and marker features for query and title."""
        q_clean = pl.col("query").fill_null("").str.to_lowercase()
        t_clean = pl.col("title").fill_null("").str.to_lowercase()

        staged = df.with_columns(
            q_clean.alias("_q_low"),
            t_clean.alias("_t_low"),
            q_clean.str.split(" ")
            .list.eval(pl.element().filter(pl.element() != ""))
            .alias("_q_toks"),
            t_clean.str.split(" ")
            .list.eval(pl.element().filter(pl.element() != ""))
            .alias("_t_toks"),
        )
        overlap = pl.col("_q_toks").list.set_intersection(pl.col("_t_toks")).list.len()
        union = pl.col("_q_toks").list.set_union(pl.col("_t_toks")).list.len().clip(lower_bound=1)
        q_len = pl.col("_q_toks").list.len().clip(lower_bound=1)

        return staged.with_columns(
            pl.col("_q_low").str.len_chars().cast(pl.Float64).alias("query_char_len"),
            pl.col("_t_low").str.len_chars().cast(pl.Float64).alias("title_char_len"),
            pl.col("_q_toks").list.len().cast(pl.Float64).alias("query_word_len"),
            pl.col("_t_toks").list.len().cast(pl.Float64).alias("title_word_len"),
            (
                pl.col("_t_low").str.len_chars()
                / pl.col("_q_low").str.len_chars().clip(lower_bound=1)
            )
            .cast(pl.Float64)
            .alias("title_to_query_len_ratio"),
            pl.col("_q_low").str.contains(r"\[скрыто\]").cast(pl.Float64).alias("query_has_hidden"),
            pl.col("_t_low").str.contains(r"\[скрыто\]").cast(pl.Float64).alias("title_has_hidden"),
            overlap.cast(pl.Float64).alias("qt_overlap_tokens"),
            (overlap / q_len).cast(pl.Float64).alias("qt_query_coverage"),
            (overlap / union).cast(pl.Float64).alias("qt_jaccard"),
            (
                (pl.col("_q_low").str.strip_chars().str.len_chars() > 0)
                & pl.col("_t_low").str.contains(pl.col("_q_low"), literal=True)
            )
            .cast(pl.Float64)
            .alias("qt_exact_substring"),
        ).drop(["_q_low", "_t_low", "_q_toks", "_t_toks"])

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Stateless fit_transform."""
        return self.fit(df).transform(df)
