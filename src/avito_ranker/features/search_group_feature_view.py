from typing import Self

import polars as pl


class SearchGroupFeatureView:
    """Computes within-search_id ranks, z-scores, and median deltas."""

    _COLS = ("pctr", "price", "item_age_days", "user_views_7d", "user_logcat_views_7d")

    @property
    def name(self) -> str:
        return "search_group"

    @property
    def output_cols(self) -> list[str]:
        cols = [
            "search_size",
            "pctr_diff_max",
            "pctr_ratio_max",
            "pctr_rank_pct",
            "is_max_pctr_in_search",
            "price_ratio_min",
            "price_ratio_median",
            "is_min_price_in_search",
            "is_newest_in_search",
        ]
        for c in self._COLS:
            cols.extend([f"{c}_rank_desc", f"{c}_zscore", f"{c}_diff_median"])
        return cols

    def fit(self, df: pl.DataFrame) -> Self:
        """Stateless view: no-op."""
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Add within-search_id group features."""
        max_pctr = pl.col("pctr").max().over("search_id")
        min_price = pl.col("price").min().over("search_id")
        med_price = pl.col("price").median().over("search_id")
        min_age = pl.col("item_age_days").min().over("search_id")
        s_len = pl.len().over("search_id").cast(pl.Float64)
        exprs: list[pl.Expr] = [
            s_len.alias("search_size"),
            (max_pctr - pl.col("pctr")).fill_null(0.0).alias("pctr_diff_max"),
            (pl.col("pctr") / (max_pctr + 1e-6)).fill_null(0.0).alias("pctr_ratio_max"),
            (
                pl.col("pctr").rank(method="average", descending=True).over("search_id") / s_len
            )
            .cast(pl.Float64)
            .alias("pctr_rank_pct"),
            (pl.col("pctr") >= max_pctr - 1e-9).cast(pl.Float64).alias("is_max_pctr_in_search"),
            ((pl.col("price") + 1.0) / (min_price + 1.0)).fill_null(1.0).alias("price_ratio_min"),
            ((pl.col("price") + 1.0) / (med_price + 1.0))
            .fill_null(1.0)
            .alias("price_ratio_median"),
            (pl.col("price") <= min_price + 1e-9).cast(pl.Float64).alias("is_min_price_in_search"),
            (pl.col("item_age_days") <= min_age + 1e-9)
            .cast(pl.Float64)
            .alias("is_newest_in_search"),
        ]
        for col in self._COLS:
            mean_expr = pl.col(col).mean().over("search_id")
            std_expr = pl.col(col).std().over("search_id").fill_null(1.0)
            safe_std = pl.when(std_expr > 1e-9).then(std_expr).otherwise(1.0)
            med_expr = pl.col(col).median().over("search_id")

            exprs.extend(
                [
                    pl.col(col)
                    .rank(method="average", descending=True)
                    .over("search_id")
                    .cast(pl.Float64)
                    .alias(f"{col}_rank_desc"),
                    ((pl.col(col) - mean_expr) / safe_std).fill_null(0.0).alias(f"{col}_zscore"),
                    (pl.col(col) - med_expr).fill_null(0.0).alias(f"{col}_diff_median"),
                ]
            )
        return df.with_columns(exprs)

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Stateless fit_transform."""
        return self.fit(df).transform(df)
