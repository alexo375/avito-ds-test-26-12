import numpy as np
import polars as pl

from avito_ranker.analysis.ranking.ranking_comparison import RankingComparison


class QuerySliceAnalysis:
    """Compare paired query-level ranking quality across observable query slices."""

    def __init__(self, comparison: RankingComparison) -> None:
        self._comparison = comparison

    def per_search(
        self, reference: pl.DataFrame, alternative: pl.DataFrame, raw: pl.DataFrame
    ) -> pl.DataFrame:
        """Return scores and query attributes for identical, positive-action searches."""
        self._comparison.validate_candidates(
            {"reference": (0.0, 0.0, reference), "alternative": (0.0, 0.0, alternative)},
            "reference",
        )
        queries = raw.select("search_id", "query").unique()
        if queries.group_by("search_id").len().filter(pl.col("len") > 1).height:
            raise ValueError("A search has more than one query")
        query = pl.col("query").fill_null("")
        queries = queries.with_columns(
            query.str.contains(r"[0-9]").alias("с цифрами"),
            query.str.extract_all(r"\S+").list.len().alias("слов"),
        ).with_columns(
            pl.when(pl.col("слов") <= 1)
            .then(pl.lit("0-1"))
            .when(pl.col("слов") == 2)
            .then(pl.lit("2"))
            .otherwise(pl.lit("3+"))
            .alias("длина запроса")
        )
        base = self._comparison.query_scores(reference).rename({"ndcg": "E5"})
        other = self._comparison.query_scores(alternative).rename({"ndcg": "BGE"})
        scores = base.join(other, on="search_id", how="inner", validate="1:1")
        missing = scores.join(queries, on="search_id", how="anti")
        if not missing.is_empty():
            raise ValueError("Queries are missing for some predictions")
        return scores.join(queries, on="search_id", how="left", validate="1:1").with_columns(
            (pl.col("BGE") - pl.col("E5")).alias("разница")
        )

    def slices(self, scores: pl.DataFrame, dimension: str) -> pl.DataFrame:
        """Return mean paired difference and percentile bootstrap interval per slice."""
        if dimension not in {"с цифрами", "длина запроса"}:
            raise ValueError("Unknown query slice")
        rng = np.random.default_rng(self._comparison.seed)
        rows = []
        for segment in scores[dimension].unique().sort().to_list():
            values = scores.filter(pl.col(dimension) == segment)["разница"].to_numpy()
            if not len(values):
                continue
            sample = rng.integers(len(values), size=(self._comparison.samples, len(values)))
            low, high = np.quantile(values[sample].mean(axis=1), [0.025, 0.975])
            rows.append(
                {
                    "признак": dimension,
                    "сегмент": str(segment),
                    "выдачи с действием": len(values),
                    "Δ NDCG@10": float(values.mean()),
                    "нижняя граница 95%": float(low),
                    "верхняя граница 95%": float(high),
                    "BGE лучше": float((values > 1e-12).mean()),
                    "E5 лучше": float((values < -1e-12).mean()),
                }
            )
        return pl.DataFrame(rows)

    @staticmethod
    def examples(scores: pl.DataFrame, limit: int = 3) -> pl.DataFrame:
        """Return the largest positive and negative per-query NDCG changes."""
        if limit < 1:
            raise ValueError("Example limit must be positive")
        columns = ["search_id", "query", "E5", "BGE", "разница"]
        wins = scores.filter(pl.col("разница") > 1e-12).sort(
            ["разница", "search_id"], descending=[True, False]
        )
        losses = scores.filter(pl.col("разница") < -1e-12).sort(["разница", "search_id"])
        return pl.concat(
            [
                wins.head(limit).select(columns).with_columns(pl.lit("BGE лучше").alias("исход")),
                losses.head(limit).select(columns).with_columns(pl.lit("E5 лучше").alias("исход")),
            ]
        )
