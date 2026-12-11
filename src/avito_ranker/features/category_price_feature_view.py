from typing import Self

import polars as pl


class CategoryPriceFeatureView:
    """Computes price ratios relative to category and (category, location_id) train medians."""

    def __init__(self) -> None:
        self._global_median: float = 1.0
        self._cat_medians: pl.DataFrame | None = None
        self._cat_loc_medians: pl.DataFrame | None = None

    @property
    def name(self) -> str:
        return "category_price"

    @property
    def output_cols(self) -> list[str]:
        return ["price_vs_cat_median", "price_vs_cat_loc_median"]

    def fit(self, df: pl.DataFrame) -> Self:
        """Compute median prices per category and (category, location_id) on train."""
        med = df.select(pl.col("price").median()).item()
        self._global_median = float(med) if med and med > 0 else 1.0

        self._cat_medians = df.group_by("category").agg(
            pl.col("price").median().alias("_cat_med_price")
        )
        self._cat_loc_medians = df.group_by(["category", "location_id"]).agg(
            pl.col("price").median().alias("_cat_loc_med_price")
        )
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Join fitted median prices and compute log-ratios."""
        if self._cat_medians is None or self._cat_loc_medians is None:
            raise RuntimeError("CategoryPriceFeatureView must be fitted before transform.")

        out = (
            df.join(self._cat_medians, on="category", how="left")
            .join(self._cat_loc_medians, on=["category", "location_id"], how="left")
            .with_columns(
                (
                    (pl.col("price").fill_null(self._global_median) + 1.0)
                    / (pl.col("_cat_med_price").fill_null(self._global_median) + 1.0)
                )
                .log()
                .cast(pl.Float64)
                .alias("price_vs_cat_median"),
                (
                    (pl.col("price").fill_null(self._global_median) + 1.0)
                    / (pl.col("_cat_loc_med_price").fill_null(self._global_median) + 1.0)
                )
                .log()
                .cast(pl.Float64)
                .alias("price_vs_cat_loc_median"),
            )
            .drop(["_cat_med_price", "_cat_loc_med_price"])
        )
        return out

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Fit on df and transform."""
        return self.fit(df).transform(df)
