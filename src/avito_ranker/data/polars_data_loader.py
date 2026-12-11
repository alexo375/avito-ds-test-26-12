from pathlib import Path

import polars as pl


class PolarsDataLoader:
    """Loads compressed train/test datasets and sample submission using Polars."""

    def load_frame(self, path: Path) -> pl.DataFrame:
        """Read a CSV or gzipped CSV into a Polars DataFrame."""
        return pl.read_csv(
            path,
            schema_overrides={
                "search_id": pl.String,
                "item_id": pl.String,
            },
        )
