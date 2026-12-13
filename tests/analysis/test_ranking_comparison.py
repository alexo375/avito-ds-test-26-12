import numpy as np
import polars as pl
import pytest

from avito_ranker.analysis.ranking.ranking_comparison import RankingComparison
from avito_ranker.core.ndcg_evaluator import NdcgEvaluator


def test_comparison_matches_evaluator_and_checks_candidate_labels() -> None:
    frame = pl.DataFrame(
        {
            "search_id": ["a", "a", "b", "b"],
            "item_id": ["i2", "i1", "i3", "i4"],
            "target": [3, 0, 0, 1],
            "score": [0.5, 0.5, 0.8, 0.1],
        }
    )
    score = NdcgEvaluator().evaluate(
        frame["search_id"].to_numpy().astype(np.str_),
        frame["item_id"].to_numpy().astype(np.str_),
        frame["target"].to_numpy().astype(np.float64),
        frame["score"].to_numpy().astype(np.float64),
    )
    comparison = RankingComparison(seed=42, samples=20)
    assert comparison.query_scores(frame)["ndcg"].mean() == pytest.approx(score)
    result = comparison.compare(
        {"base": (score, 1.0, frame), "same": (score, 2.0, frame.reverse())}, "base"
    )
    assert result["Δ к base"].to_list() == [0.0, 0.0]
    altered = frame.with_columns(
        pl.when(pl.col("item_id") == "i2").then(1).otherwise(pl.col("target")).alias("target")
    )
    with pytest.raises(ValueError, match="candidates or labels differ"):
        comparison.compare({"base": (score, 1.0, frame), "other": (score, 1.0, altered)}, "base")
