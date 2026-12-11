import polars as pl


class TimeGroupSplitter:
    """Splits a DataFrame by day without leaking search_id groups across splits."""

    def __init__(self, val_days: int, sample_fraction: float = 1.0, seed: int = 42) -> None:
        self._val_days = val_days
        self._sample_fraction = sample_fraction
        self._seed = seed

    def sample_searches(self, df: pl.DataFrame) -> pl.DataFrame:
        """Subsample whole search_id sessions when sample_fraction < 1.0."""
        if self._sample_fraction >= 1.0:
            return df
        unique_searches = df.select("search_id").unique().sort("search_id")
        sampled = unique_searches.sample(
            fraction=self._sample_fraction,
            seed=self._seed,
            shuffle=True,
        )
        return df.join(sampled, on="search_id", how="inner")

    def split(self, df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Return (train_df, val_df) where val_df holds the last val_days days."""
        max_day = df.select(pl.col("day").max()).item()
        if max_day is None:
            raise ValueError("Cannot split an empty DataFrame.")
        val_start_day = int(max_day) - self._val_days + 1
        train_df = df.filter(pl.col("day") < val_start_day)
        val_df = df.filter(pl.col("day") >= val_start_day)
        return train_df, val_df
