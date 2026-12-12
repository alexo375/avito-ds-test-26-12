from pathlib import Path

import polars as pl

from avito_ranker.data.polars_data_loader import PolarsDataLoader


class FrameDataLoader(PolarsDataLoader):
    """Provide an in-memory frame to a pipeline expecting a data loader."""

    def __init__(self, frame: pl.DataFrame) -> None:
        self._frame = frame

    def load_frame(self, path: Path) -> pl.DataFrame:
        """Return the supplied frame regardless of the configured path."""
        return self._frame
