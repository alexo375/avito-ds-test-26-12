from typing import Any

import polars as pl

from avito_ranker.adapters.mlp_ranker_adapter import MlpRankerAdapter
from avito_ranker.analysis.ranking.ranking_comparison import RankingComparison
from avito_ranker.pipeline.neural.top_k_reranker import TopKReranker


class TopKRerankerStudy:
    """Measure full-slate NDCG after every MLP epoch and keep its best development predictions."""

    def __init__(
        self, settings: dict[str, Any], comparison: RankingComparison, *, mlp_weight: float = 1.0
    ) -> None:
        self._settings = settings
        self._comparison = comparison
        self._mlp_weight = mlp_weight

    def run(
        self, train: pl.DataFrame, valid: pl.DataFrame, raw: pl.DataFrame
    ) -> tuple[pl.DataFrame, pl.DataFrame, int]:
        """Return the learning curves, best development predictions and selected epoch."""
        history: list[dict[str, float]] = []
        best_score = float("-inf")
        best_epoch = 0
        best_predictions = valid

        def evaluate(epoch: int) -> None:
            nonlocal best_score, best_epoch, best_predictions
            training = reranker.predict(train, raw)
            validation = reranker.predict(valid, raw)
            train_ndcg = float(self._comparison.query_scores(training)["ndcg"].to_numpy().mean())
            valid_ndcg = float(self._comparison.query_scores(validation)["ndcg"].to_numpy().mean())
            history.append(
                {
                    **adapter.training_history[-1],
                    "train_ndcg_at_10": train_ndcg,
                    "val_ndcg_at_10": valid_ndcg,
                }
            )
            if valid_ndcg > best_score:
                best_score, best_epoch, best_predictions = valid_ndcg, epoch, validation

        adapter = MlpRankerAdapter(self._settings["model"]["params"], on_epoch=evaluate)
        reranker = TopKReranker(
            adapter, self._settings["features"], self._settings["depth"], self._mlp_weight
        )
        reranker.fit(train, raw)
        return pl.DataFrame(history), best_predictions, best_epoch
