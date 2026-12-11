from typing import Self

import polars as pl


class UserHistoryFeatureView:
    """Computes user history ratios and missingness indicators."""

    @property
    def name(self) -> str:
        return "user_history"

    @property
    def output_cols(self) -> list[str]:
        return [
            "user_item_view_ratio",
            "user_logcat_view_ratio",
            "has_item_hours_since_view",
            "has_logcat_hours_since_view",
            "log1p_price",
            "user_views_7d_log1p",
            "user_logcat_views_7d_log1p",
            "pctr_x_logcat_share",
        ]

    def fit(self, df: pl.DataFrame) -> Self:
        """Stateless view: no-op."""
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Add user history interaction ratios and price log transform."""
        safe_views = pl.col("user_views_7d").fill_null(0.0).clip(lower_bound=1.0)
        return df.with_columns(
            (pl.col("user_item_views_7d").fill_null(0.0) / safe_views)
            .cast(pl.Float64)
            .alias("user_item_view_ratio"),
            (pl.col("user_logcat_views_7d").fill_null(0.0) / safe_views)
            .cast(pl.Float64)
            .alias("user_logcat_view_ratio"),
            pl.col("user_item_hours_since_view")
            .is_not_null()
            .cast(pl.Float64)
            .alias("has_item_hours_since_view"),
            pl.col("user_logcat_hours_since_view")
            .is_not_null()
            .cast(pl.Float64)
            .alias("has_logcat_hours_since_view"),
            pl.col("price").fill_null(0.0).clip(lower_bound=0.0).log1p().alias("log1p_price"),
            pl.col("user_views_7d")
            .fill_null(0.0)
            .clip(lower_bound=0.0)
            .log1p()
            .alias("user_views_7d_log1p"),
            pl.col("user_logcat_views_7d")
            .fill_null(0.0)
            .clip(lower_bound=0.0)
            .log1p()
            .alias("user_logcat_views_7d_log1p"),
            (pl.col("pctr").fill_null(0.0) * pl.col("user_logcat_view_share_7d").fill_null(0.0))
            .cast(pl.Float64)
            .alias("pctr_x_logcat_share"),
        )

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Stateless fit_transform."""
        return self.fit(df).transform(df)
