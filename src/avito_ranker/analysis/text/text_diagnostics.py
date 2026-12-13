import polars as pl

from avito_ranker.analysis.ranking.ranking_comparison import RankingComparison
from avito_ranker.features.text.normalized_text_feature_view import NormalizedTextFeatureView
from avito_ranker.features.text.text_stats_feature_view import TextStatsFeatureView


class TextDiagnostics:
    """Inspect changes in lexical features and ranking quality by query type."""

    def __init__(self, comparison: RankingComparison) -> None:
        self._comparison = comparison

    def changed_examples(self, frame: pl.DataFrame, day: int, limit: int = 12) -> pl.DataFrame:
        """Return one example per query with the largest coverage changes on the chosen day."""
        candidates = frame.filter(pl.col("day") == day).select(
            "search_id", "query", "title", "target"
        )
        candidates = TextStatsFeatureView().transform(candidates)
        candidates = NormalizedTextFeatureView().transform(candidates)
        return (
            candidates.with_columns(
                (pl.col("norm_query_coverage") - pl.col("qt_query_coverage")).alias("Δ покрытия")
            )
            .filter(pl.col("Δ покрытия").abs() > 1e-9)
            .with_columns(pl.col("Δ покрытия").abs().alias("_abs_delta"))
            .sort("_abs_delta", "query", "title", descending=[True, False, False])
            .unique(subset="query", keep="first", maintain_order=True)
            .head(limit)
            .select(
                "search_id",
                "query",
                "title",
                "target",
                "qt_query_coverage",
                "norm_query_coverage",
                "Δ покрытия",
            )
        )

    def compare_by_number(
        self,
        frame: pl.DataFrame,
        day: int,
        results: dict[str, tuple[float, float, pl.DataFrame]],
        baseline: str,
    ) -> pl.DataFrame:
        """Compare paired predictions by query number presence for one validation day."""
        self._comparison.validate_candidates(results, baseline)
        queries = frame.filter(pl.col("day") == day).select("search_id", "query").unique()
        if queries.group_by("search_id").len().filter(pl.col("len") > 1).height:
            raise ValueError("A search_id has multiple queries on the selected day")
        reference_ids = results[baseline][2].select("search_id").unique()
        if not reference_ids.join(queries, on="search_id", how="anti").is_empty():
            raise ValueError("Predictions contain searches missing from the selected day")
        queries = queries.with_columns(
            pl.col("query").fill_null("").str.contains(r"[0-9]").alias("запрос с числами")
        )
        tables = []
        for has_number in (False, True):
            ids = queries.filter(pl.col("запрос с числами") == has_number).select("search_id")
            selected = {}
            for label, (_, elapsed, predictions) in results.items():
                part = predictions.join(ids, on="search_id", how="semi")
                scores = self._comparison.query_scores(part)
                if scores.is_empty():
                    continue
                selected[label] = (float(scores["ndcg"].to_numpy().mean()), elapsed, part)
            if baseline in selected:
                tables.append(
                    self._comparison.compare(selected, baseline)
                    .drop("секунды")
                    .with_columns(pl.lit(has_number).alias("запрос с числами"))
                )
        if not tables:
            raise ValueError("No queries with a positive target in the selected segments")
        return pl.concat(tables).sort(["запрос с числами", "NDCG@10"], descending=[False, True])
