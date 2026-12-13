import polars as pl

from avito_ranker.analysis.ranking.ranking_comparison import RankingComparison


class ModelDiversity:
    """Compare per-search NDCG differences against a reference ranking."""

    def __init__(self, comparison: RankingComparison) -> None:
        self._comparison = comparison

    def per_search(
        self, predictions: dict[str, pl.DataFrame], baseline: str
    ) -> pl.DataFrame:
        """Return paired per-search differences for models on identical candidates."""
        results = {name: (0.0, 0.0, frame) for name, frame in predictions.items()}
        self._comparison.validate_candidates(results, baseline)
        reference = self._comparison.query_scores(predictions[baseline]).rename(
            {"ndcg": "база"}
        )
        tables = []
        for name, frame in predictions.items():
            if name == baseline:
                continue
            scores = self._comparison.query_scores(frame).join(
                reference, on="search_id", how="inner", validate="1:1"
            )
            tables.append(scores.with_columns(
                pl.lit(name).alias("модель"),
                (pl.col("ndcg") - pl.col("база")).alias("разница"),
            ))
        if not tables:
            raise ValueError("At least one comparison model is required")
        return pl.concat(tables)

    @staticmethod
    def summary(differences: pl.DataFrame) -> pl.DataFrame:
        """Summarize query-level wins, ties, losses and their mean NDCG difference."""
        tolerance = 1e-12
        return differences.group_by("модель").agg(
            pl.len().alias("выдачи с действием"),
            (pl.col("разница") > tolerance).mean().alias("доля выигрышей"),
            (pl.col("разница").abs() <= tolerance).mean().alias("доля ничьих"),
            (pl.col("разница") < -tolerance).mean().alias("доля проигрышей"),
            pl.col("разница").mean().alias("средняя разница NDCG"),
        ).sort("средняя разница NDCG", descending=True)
