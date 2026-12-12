import polars as pl


class TimeGroupSplitter:
    """Splits a DataFrame by day without leaking search_id groups across splits."""

    def __init__(self, val_days: int, sample_fraction: float = 1.0, seed: int = 42) -> None:
        if val_days < 1:
            raise ValueError("val_days must be at least 1")
        if not 0 < sample_fraction <= 1:
            raise ValueError("sample_fraction must be in (0, 1]")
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
        if train_df.is_empty() or val_df.is_empty():
            raise ValueError("Temporal split must have both training and validation rows")
        overlap = (
            train_df.select("search_id")
            .unique()
            .join(val_df.select("search_id").unique(), on="search_id", how="inner")
        )
        if not overlap.is_empty():
            raise ValueError("A search_id occurs in both training and validation periods")
        return train_df, val_df
