from typing import Any

import polars as pl

from avito_ranker.adapters.mlp_ranker_adapter import MlpRankerAdapter
from avito_ranker.analysis.ranking.ranking_comparison import RankingComparison
from avito_ranker.pipeline.neural.top_k_reranker import TopKReranker


class FixedRerankerEvaluation:
    """Fit for the configured epochs and evaluate the final model once."""

    def __init__(self, settings: dict[str, Any], comparison: RankingComparison) -> None:
        self.settings = settings
        self.comparison = comparison

    def run(
        self, train: pl.DataFrame, valid: pl.DataFrame, raw: pl.DataFrame, *, mlp_weight: float
    ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        """Return training loss, final predictions and paired validation comparison."""
        if not train.select("search_id").unique().join(
            valid.select("search_id").unique(), on="search_id", how="inner"
        ).is_empty():
            raise ValueError("Training and validation searches must be disjoint")
        adapter = MlpRankerAdapter(self.settings["model"]["params"])
        reranker = TopKReranker(
            adapter, self.settings["features"], self.settings["depth"], mlp_weight
        )
        reranker.fit(train, raw)
        predictions = reranker.predict(valid, raw)
        base_score = float(self.comparison.query_scores(valid)["ndcg"].to_numpy().mean())
        score = float(self.comparison.query_scores(predictions)["ndcg"].to_numpy().mean())
        report = self.comparison.compare(
            {"CatBoost + E5": (base_score, 0.0, valid),
             "CatBoost + E5 / ListNet 80/20": (score, 0.0, predictions)},
            "CatBoost + E5",
        ).drop("секунды")
        return pl.DataFrame(adapter.training_history), predictions, report
