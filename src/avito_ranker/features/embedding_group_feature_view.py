from typing import Self

import polars as pl


class EmbeddingGroupFeatureView:
    """Derive query-relative features from an existing cosine similarity column."""

    def __init__(self, model_name: str) -> None:
        self._column = f"emb_{model_name.split('/')[-1].replace('-', '_')}_cos"

    @property
    def name(self) -> str:
        return "embedding_group"

    @property
    def output_cols(self) -> list[str]:
        return [f"{self._column}_{suffix}" for suffix in ("rank_pct", "diff_mean", "diff_max")]

    def fit(self, df: pl.DataFrame) -> Self:
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        col = pl.col(self._column)
        group = "search_id"
        return df.with_columns(
            (col.rank(method="average", descending=True).over(group) / pl.len().over(group)).alias(
                self.output_cols[0]
            ),
            (col - col.mean().over(group)).alias(self.output_cols[1]),
            (col - col.max().over(group)).alias(self.output_cols[2]),
        )

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return self.transform(df)
