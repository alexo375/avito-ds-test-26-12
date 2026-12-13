import numpy as np
import polars as pl


class RankingComparison:
    """Compare ranking predictions with a paired query-level bootstrap."""

    def __init__(self, seed: int = 42, samples: int = 1000, k: int = 10) -> None:
        self.seed = seed
        self.samples = samples
        self.k = k

    def query_scores(self, predictions: pl.DataFrame) -> pl.DataFrame:
        """Return NDCG for queries with at least one positive label."""
        discount = 1 / np.log2(np.arange(2, self.k + 2))
        by_query = (
            predictions.sort(["search_id", "score", "item_id"], descending=[False, True, False])
            .group_by("search_id")
            .agg(
                pl.col("target").head(self.k).alias("ranked"),
                pl.col("target").sort(descending=True).head(self.k).alias("ideal"),
            )
            .filter(pl.col("ideal").list.first() > 0)
            .sort("search_id")
        )
        ndcg = [
            np.dot(ranked, discount[: len(ranked)]) / np.dot(ideal, discount[: len(ideal)])
            for ranked, ideal in by_query.select("ranked", "ideal").iter_rows()
        ]
        return by_query.select("search_id").with_columns(pl.Series("ndcg", ndcg))

    @staticmethod
    def validate_candidates(
        results: dict[str, tuple[float, float, pl.DataFrame]], baseline: str
    ) -> None:
        """Reject predictions whose candidate keys or labels differ from the baseline."""
        keys = ["search_id", "item_id", "target"]
        reference = results[baseline][2].select(keys).sort(keys)
        for label, (_, _, predictions) in results.items():
            if not predictions.select(keys).sort(keys).equals(reference):
                raise ValueError(f"{label}: candidates or labels differ from {baseline}")

    def compare(
        self, results: dict[str, tuple[float, float, pl.DataFrame]], baseline: str
    ) -> pl.DataFrame:
        """Return scores and paired intervals; reject different candidates or labels."""
        self.validate_candidates(results, baseline)
        reference_predictions = results[baseline][2]
        reference = self.query_scores(reference_predictions)
        if reference.is_empty():
            raise ValueError("No queries with a positive target")
        rng = np.random.default_rng(self.seed)
        indices = rng.integers(
            reference.height, size=(self.samples, reference.height), dtype=np.int32
        )
        metric_column = f"NDCG@{self.k}"
        rows = []
        for label, (_, elapsed, predictions) in results.items():
            scores = self.query_scores(predictions)
            delta = scores["ndcg"].to_numpy() - reference["ndcg"].to_numpy()
            low, high = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
            rows.append(
                {
                    "модель": label,
                    metric_column: round(float(scores["ndcg"].to_numpy().mean()), 5),
                    f"Δ к {baseline}": round(float(delta.mean()), 5),
                    "95% интервал Δ": f"[{low:+.5f}, {high:+.5f}]",
                    "выдачи с действием": scores.height,
                    "секунды": round(elapsed, 1),
                }
            )
        return pl.DataFrame(rows).sort(metric_column, descending=True)
