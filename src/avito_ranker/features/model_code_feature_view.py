from typing import Self

import polars as pl


class ModelCodeFeatureView:
    """Compare mixed letter-and-digit tokens between query and title."""

    @property
    def name(self) -> str:
        return "model_code"

    @property
    def output_cols(self) -> list[str]:
        return ["model_code_match", "model_code_conflict", "model_code_missing_from_title"]

    def fit(self, df: pl.DataFrame) -> Self:
        return self

    @staticmethod
    def _codes(column: str) -> pl.Expr:
        token = pl.element()
        return (
            pl.col(column)
            .fill_null("")
            .str.to_lowercase()
            .str.extract_all(r"[\p{L}0-9]+(?:-[\p{L}0-9]+)*")
            .list.eval(token.filter(token.str.contains(r"\p{L}") & token.str.contains(r"[0-9]")))
        )

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Set all flags to zero for queries without a mixed token."""
        query = self._codes("query")
        title = self._codes("title")
        has_query_code = query.list.len() > 0
        has_title_code = title.list.len() > 0
        matches = query.list.set_intersection(title).list.len() > 0
        return df.with_columns(
            matches.cast(pl.Float64).alias("model_code_match"),
            (has_query_code & has_title_code & ~matches)
            .cast(pl.Float64)
            .alias("model_code_conflict"),
            (has_query_code & ~has_title_code)
            .cast(pl.Float64)
            .alias("model_code_missing_from_title"),
        )

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return self.transform(df)
