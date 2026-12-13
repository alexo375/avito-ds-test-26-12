import numpy as np
import polars as pl

from avito_ranker.core.interfaces import ExperimentAdapter


class TopKReranker:
    """Train a second-stage ranker and reorder only the first k candidates."""

    def __init__(
        self,
        adapter: ExperimentAdapter,
        features: list[str],
        depth: int = 20,
        mlp_weight: float = 1.0,
    ) -> None:
        if depth < 2:
            raise ValueError("Reranking depth must be at least two")
        if not 0 <= mlp_weight <= 1:
            raise ValueError("Reranker weight must be between zero and one")
        self._adapter = adapter
        self._features = ["base_rank", "base_score", "base_rank_fraction", *features]
        self._raw_features = features
        self._depth = depth
        self._mlp_weight = mlp_weight

    @staticmethod
    def _ranked(predictions: pl.DataFrame) -> pl.DataFrame:
        return (
            predictions.select(
                "search_id", "item_id", "target", pl.col("score").alias("base_score")
            )
            .sort(["search_id", "base_score", "item_id"], descending=[False, True, False])
            .with_columns(pl.col("item_id").cum_count().over("search_id").alias("base_rank"))
            .with_columns(
                (pl.col("base_rank") / pl.len().over("search_id")).alias("base_rank_fraction")
            )
        )

    def _attach(self, frame: pl.DataFrame, raw: pl.DataFrame) -> pl.DataFrame:
        keys = ["search_id", "item_id"]
        rows = frame.join(
            raw.select(*keys, *self._raw_features).with_columns(pl.lit(True).alias("_present")),
            on=keys,
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        if rows["_present"].null_count():
            raise ValueError("Reranker candidates are missing raw features")
        return rows

    def fit(self, predictions: pl.DataFrame, raw: pl.DataFrame) -> None:
        """Fit on groups with at least two different relevance labels in the prefix."""
        ranked = self._ranked(predictions)
        prefix = ranked.filter(pl.col("base_rank") <= self._depth)
        useful = prefix.filter(pl.col("target").n_unique().over("search_id") > 1)
        if useful.is_empty():
            raise ValueError("No eligible training queries for reranking")
        rows = self._attach(useful, raw)
        self._adapter.fit(
            rows.select(self._features).to_numpy().astype(np.float64),
            rows["target"].to_numpy().astype(np.float64),
            rows["search_id"].rle().struct.field("len").to_numpy().astype(np.int64),
        )

    def predict(self, predictions: pl.DataFrame, raw: pl.DataFrame) -> pl.DataFrame:
        """Return full slates with deterministic ordering and an untouched tail."""
        ranked = self._ranked(predictions)
        rows = self._attach(ranked.filter(pl.col("base_rank") <= self._depth), raw)
        scores = self._adapter.predict(rows.select(self._features).to_numpy().astype(np.float64))
        if not np.isfinite(scores).all():
            raise ValueError("Reranker scores must be finite")
        front = (
            rows.with_columns(pl.Series("_score", scores))
            .sort(["search_id", "_score", "base_rank"], descending=[False, True, False])
            .with_columns(pl.col("item_id").cum_count().over("search_id").alias("mlp_rank"))
            .with_columns(
                (
                    (1 - self._mlp_weight) * pl.col("base_rank")
                    + self._mlp_weight * pl.col("mlp_rank")
                ).alias("mixed_rank")
            )
            .sort(["search_id", "mixed_rank", "base_rank"])
            .with_columns(pl.col("item_id").cum_count().over("search_id").alias("base_rank"))
        )
        columns = ["search_id", "item_id", "target", "base_rank"]
        return pl.concat(
            [
                front.select(columns),
                ranked.filter(pl.col("base_rank") > self._depth).select(columns),
            ]
        ).select(
            "search_id", "item_id", "target", (-pl.col("base_rank").cast(pl.Int64)).alias("score")
        )
